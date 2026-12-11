"""VISION - biometric proximity lock & workspace privacy defender (entry point).

Threads
    GUI thread      Qt event loop, overlays, AppController (all UI work happens here)
    VisionEngine    webcam + InsightFace state machine (emits Qt signals)
    TrayIcon        pystray message loop (emits Qt signals)
    keyboard hook   global hotkeys (emit Qt signals; emergency kill also arms a hard-exit deadline)
    SessionMonitor  Windows lock/unlock notifications

Usage
    pythonw main.py              run silently in the system tray
    python  main.py --kill       stop a running instance (fail-safe), force-terminating if needed
    python  main.py --start-disabled
"""
from __future__ import annotations

import sys

sys.coinit_flags = 2  # COINIT_APARTMENTTHREADED: must be set before pythoncom/comtypes are imported

import argparse
import atexit
import logging
import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional

from core import win_utils
from core.config_loader import (
    APP_DIR,
    APP_NAME,
    CONFIG_PATH,
    KILL_REQUEST_PATH,
    PID_PATH,
    SINGLE_INSTANCE_MUTEX,
    VisionConfig,
    ensure_data_dirs,
    load_config,
)
from core.logging_setup import configure_logging, set_log_level

LOGGER = logging.getLogger("vision.main")

KILL_WAIT_SECONDS = 4.0
KILL_WATCH_INTERVAL_MS = 500
SIGNAL_PUMP_INTERVAL_MS = 250
ENROLL_LAUNCH_DELAY_MS = 1500
ENGINE_STOP_TIMEOUT_SECONDS = 1.5
CURTAIN_WATCHDOG_INTERVAL_MS = 500
CURTAIN_WATCHDOG_SECONDS = 3.0
KNOWN_IMAGE_PREFIXES = ("python", "vision")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"{APP_NAME} biometric proximity lock")
    parser.add_argument("--kill", action="store_true", help="Fail-safe: stop the running instance (force if needed)")
    parser.add_argument("--start-disabled", action="store_true", help="Start with monitoring turned off")
    return parser.parse_args()


# --------------------------------------------------------------------------- --kill

def run_kill_command() -> int:
    pid = _read_pid_file()
    if pid is None or not win_utils.is_process_alive(pid):
        print(f"No running {APP_NAME} instance found.")
        _remove_file(PID_PATH)
        _remove_file(KILL_REQUEST_PATH)
        return 0

    print(f"Asking {APP_NAME} (PID {pid}) to shut down...")
    try:
        KILL_REQUEST_PATH.write_text(str(time.time()), encoding="utf-8")
    except OSError as error:
        print(f"Could not write kill request ({error}); forcing termination.")
    if win_utils.wait_for_process_exit(pid, KILL_WAIT_SECONDS):
        print(f"{APP_NAME} stopped cleanly. Webcam, hooks and overlays released.")
        _remove_file(KILL_REQUEST_PATH)
        return 0

    image_name = win_utils.get_process_image_name(pid).lower()
    if image_name and not image_name.startswith(KNOWN_IMAGE_PREFIXES):
        print(f"PID {pid} now belongs to '{image_name}', not {APP_NAME}. Not killing it.")
        _remove_file(PID_PATH)
        return 1
    if win_utils.terminate_process(pid):
        print(f"{APP_NAME} force-terminated. Windows released the webcam, keyboard hooks and overlays.")
        _remove_file(PID_PATH)
        _remove_file(KILL_REQUEST_PATH)
        return 0
    print("Could not terminate the process. Use Task Manager -> end 'pythonw.exe'.")
    return 2


def _read_pid_file() -> Optional[int]:
    try:
        return int(PID_PATH.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _remove_file(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _resolve_console_python() -> str:
    executable = Path(sys.executable)
    if executable.name.lower() == "pythonw.exe":
        console_python = executable.with_name("python.exe")
        if console_python.exists():
            return str(console_python)
    return str(executable)


# --------------------------------------------------------------------------- app

def run_application(start_disabled: bool) -> int:
    from PySide6.QtCore import QObject, Qt, QTimer, Slot
    from PySide6.QtWidgets import QApplication

    from core.app_signals import AppSignals, EngineSignals
    from core.failsafe import FailSafe
    from core.hotkeys import HotkeyManager
    from core.input_guard import InputGuard
    from core.session_monitor import SessionMonitor
    from core.tray_icon import TrayController
    from overlay import OverlayManager
    from vision_engine import VisionEngine

    queued = Qt.ConnectionType.QueuedConnection

    class AppController(QObject):
        """Lives on the GUI thread; every cross-thread request ends up in one of these slots."""

        def __init__(self, app: QApplication, config: VisionConfig) -> None:
            super().__init__()
            self._app = app
            self._config = config
            self._shutting_down = False
            self._enrollment_process: Optional[subprocess.Popen] = None
            self._enabled_before_enrollment = False
            self._not_enrolled_notified = False

            self.app_signals = AppSignals()
            self.engine_signals = EngineSignals()
            self.failsafe = FailSafe(config.kill_hard_timeout_seconds)
            self.overlay = OverlayManager(config.overlay)
            self.session_monitor = SessionMonitor()
            self.input_guard = InputGuard()
            self.engine = VisionEngine(config, self.engine_signals, self.session_monitor, self.input_guard)
            self.tray = TrayController(self.app_signals, config.hotkeys)
            self.hotkeys = HotkeyManager(
                config.hotkeys,
                on_toggle=self.app_signals.toggle_requested.emit,
                on_panic=self.app_signals.panic_requested.emit,
                on_kill=lambda: self.request_emergency_kill("hotkey"),
            )
            self._connect_signals()
            self._register_cleanups()

            self._kill_watch_timer = QTimer(self)
            self._kill_watch_timer.setInterval(KILL_WATCH_INTERVAL_MS)
            self._kill_watch_timer.timeout.connect(self._check_kill_request)
            self._signal_pump_timer = QTimer(self)
            self._signal_pump_timer.setInterval(SIGNAL_PUMP_INTERVAL_MS)
            self._signal_pump_timer.timeout.connect(lambda: None)
            self._curtain_input_seen_at: Optional[float] = None
            self._curtain_watchdog = QTimer(self)
            self._curtain_watchdog.setInterval(CURTAIN_WATCHDOG_INTERVAL_MS)
            self._curtain_watchdog.timeout.connect(self._check_curtain_watchdog)

        def start(self) -> None:
            self.session_monitor.start()
            self.session_monitor.wait_until_ready()
            self.tray.start()
            hotkey_errors = self.hotkeys.register()
            self.engine.start()
            self._kill_watch_timer.start()
            self._signal_pump_timer.start()
            hotkeys = self._config.hotkeys
            message = f"Toggle {hotkeys.toggle} | Panic {hotkeys.panic_lock} | Kill {hotkeys.emergency_kill}"
            if hotkey_errors:
                message = "Some hotkeys failed: " + "; ".join(hotkey_errors)
            QTimer.singleShot(1200, lambda: self.tray.notify(f"{APP_NAME} running", message))

        def request_emergency_kill(self, source: str) -> None:
            self.failsafe.trigger_emergency(source, lambda: self.app_signals.kill_requested.emit(source))

        def _connect_signals(self) -> None:
            engine_signals = self.engine_signals
            engine_signals.state_changed.connect(self.on_engine_state_changed, queued)
            engine_signals.shields_updated.connect(self.overlay.update_shields, queued)
            engine_signals.shields_cleared.connect(self.overlay.clear_shields, queued)
            engine_signals.hud_message.connect(self.overlay.show_hud, queued)
            engine_signals.hud_cleared.connect(self.overlay.hide_hud, queued)
            engine_signals.curtain_shown.connect(self.on_curtain_shown, queued)
            engine_signals.curtain_hidden.connect(self.on_curtain_hidden, queued)
            engine_signals.notification.connect(self.on_notification, queued)
            engine_signals.auto_disabled.connect(self.on_auto_disabled, queued)

            app_signals = self.app_signals
            app_signals.toggle_requested.connect(self.toggle_monitoring, queued)
            app_signals.panic_requested.connect(self.panic_lock, queued)
            app_signals.kill_requested.connect(self.on_kill_requested, queued)
            app_signals.exit_requested.connect(self.shutdown, queued)
            app_signals.enroll_requested.connect(self.launch_enrollment, queued)
            app_signals.reload_config_requested.connect(self.reload_config, queued)
            app_signals.enrollment_finished.connect(self.on_enrollment_finished, queued)

        def _register_cleanups(self) -> None:
            self.failsafe.add_cleanup("pid-file", lambda: _remove_file(PID_PATH))
            self.failsafe.add_cleanup("session-monitor", self.session_monitor.stop)
            self.failsafe.add_cleanup("tray", self.tray.stop)
            self.failsafe.add_cleanup("engine-camera", lambda: self.engine.stop(ENGINE_STOP_TIMEOUT_SECONDS))
            self.failsafe.add_cleanup("keyboard-hooks", HotkeyManager.unhook_everything)
            self.failsafe.add_cleanup("hotkeys", self.hotkeys.unregister_all)
            self.failsafe.add_cleanup("input-guard", self.input_guard.disarm)

        # ------------------------------------------------------------ slots

        @Slot(str, str)
        def on_engine_state_changed(self, state: str, detail: str) -> None:
            self.tray.set_state(state, detail, self.engine.is_enabled())
            if state == "NOT_ENROLLED" and not self._not_enrolled_notified:
                self._not_enrolled_notified = True
                self.tray.notify(APP_NAME, "No face enrolled yet. Right-click the tray icon -> Run face enrollment.")

        @Slot()
        def on_curtain_shown(self) -> None:
            self.overlay.show_curtain()
            self._curtain_input_seen_at = None
            self._curtain_watchdog.start()

        @Slot()
        def on_curtain_hidden(self) -> None:
            self._curtain_watchdog.stop()
            self._curtain_input_seen_at = None
            self.overlay.hide_curtain()

        def _curtain_watchdog_seconds(self) -> float:
            config = self._config
            liveness_budget = config.liveness.window_seconds if config.enable_liveness_blink_check else 0.0
            return config.soft_lock_input_grace_seconds + liveness_budget + CURTAIN_WATCHDOG_SECONDS

        @Slot()
        def _check_curtain_watchdog(self) -> None:
            """Fail-safe: input while the curtain is up must end in a Windows lock even if the engine is stuck."""
            engine_dead = not self.engine.is_alive()
            if self._curtain_input_seen_at is None and self.input_guard.input_detected():
                self._curtain_input_seen_at = time.monotonic()
            input_unhandled = (
                self._curtain_input_seen_at is not None
                and time.monotonic() - self._curtain_input_seen_at >= self._curtain_watchdog_seconds()
            )
            if not engine_dead and not input_unhandled:
                return
            LOGGER.critical("Curtain watchdog: engine %s - locking Windows directly", "dead" if engine_dead else "unresponsive")
            self._curtain_watchdog.stop()
            self.input_guard.disarm()
            self.overlay.hide_curtain()
            win_utils.lock_workstation()

        @Slot(str, str)
        def on_notification(self, title: str, message: str) -> None:
            self.tray.notify(title, message)

        @Slot(str)
        def on_auto_disabled(self, message: str) -> None:
            self.overlay.hide_all()
            self.tray.notify(f"{APP_NAME} paused (fail-safe)", message)

        @Slot()
        def toggle_monitoring(self) -> None:
            if self._shutting_down:
                return
            enabled = not self.engine.is_enabled()
            self.engine.set_enabled(enabled)
            if not enabled:
                self.overlay.hide_all()
            status = "enabled - camera on" if enabled else "paused - camera off"
            self.overlay.show_hud(f"{APP_NAME} {status}", "ok" if enabled else "warning", 2000)
            self.tray.notify(APP_NAME, f"Monitoring {status}")
            LOGGER.info("Monitoring %s", "enabled" if enabled else "disabled")

        @Slot()
        def panic_lock(self) -> None:
            LOGGER.warning("PANIC LOCK")
            self._curtain_watchdog.stop()
            self.input_guard.disarm()
            self.overlay.hide_all()
            if self._config.minimize_on_panic:
                win_utils.minimize_all_windows()
            if self._config.mute_on_panic:
                win_utils.mute_system_audio()
            win_utils.lock_workstation()
            self.engine.request_panic_lock()

        @Slot(str)
        def on_kill_requested(self, source: str) -> None:
            self.failsafe.trigger_emergency(source, lambda: None)  # no-op if already armed; guarantees the hard-exit deadline
            self._shutdown_now(f"emergency kill ({source})")

        @Slot()
        def shutdown(self) -> None:
            self._shutdown_now("user exit")

        @Slot()
        def launch_enrollment(self) -> None:
            if self._enrollment_process is not None and self._enrollment_process.poll() is None:
                self.tray.notify(APP_NAME, "Enrollment is already running.")
                return
            self._enabled_before_enrollment = self.engine.is_enabled()
            self.engine.set_enabled(False)
            self.overlay.hide_all()
            self.tray.notify(APP_NAME, "Releasing camera and starting enrollment...")
            QTimer.singleShot(ENROLL_LAUNCH_DELAY_MS, self._start_enrollment_process)

        def _start_enrollment_process(self) -> None:
            command = [_resolve_console_python(), str(APP_DIR / "enroll.py"), "--pause-on-exit"]
            try:
                process = subprocess.Popen(
                    command, cwd=str(APP_DIR), creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
                )
            except OSError as error:
                LOGGER.error("Could not start enrollment: %s", error)
                self.tray.notify(APP_NAME, f"Could not start enrollment: {error}")
                self.engine.set_enabled(self._enabled_before_enrollment)
                return
            self._enrollment_process = process
            threading.Thread(
                target=lambda: self.app_signals.enrollment_finished.emit(process.wait()),
                name="EnrollmentWatcher",
                daemon=True,
            ).start()

        @Slot(int)
        def on_enrollment_finished(self, exit_code: int) -> None:
            self._enrollment_process = None
            self.engine.reload_identity()
            if exit_code == 0:
                self.tray.notify(APP_NAME, "Enrollment saved. Identity reloaded.")
            else:
                self.tray.notify(APP_NAME, f"Enrollment exited with code {exit_code}. Previous identity kept.")
            if self._enabled_before_enrollment:
                self.engine.set_enabled(True)

        @Slot()
        def reload_config(self) -> None:
            new_config = load_config()
            set_log_level(new_config.log_level)
            self.engine.update_config(new_config)
            self.overlay.apply_config(new_config.overlay)
            self.tray.set_hotkeys(new_config.hotkeys)
            errors = self.hotkeys.update_config(new_config.hotkeys)
            self._config = new_config
            note = " (hotkey errors: " + "; ".join(errors) + ")" if errors else ""
            self.tray.notify(APP_NAME, f"Config reloaded{note}. Camera/model changes apply after restart.")
            LOGGER.info("Config reloaded from %s", CONFIG_PATH)

        # ------------------------------------------------------------ shutdown

        @Slot()
        def _check_kill_request(self) -> None:
            if not KILL_REQUEST_PATH.exists():
                return
            _remove_file(KILL_REQUEST_PATH)
            self.request_emergency_kill("cli")

        def _shutdown_now(self, reason: str) -> None:
            if self._shutting_down:
                return
            self._shutting_down = True
            LOGGER.warning("Shutting down: %s", reason)
            self._kill_watch_timer.stop()
            self._curtain_watchdog.stop()
            self.input_guard.disarm()
            self.overlay.hide_all()
            self.hotkeys.unregister_all()
            HotkeyManager.unhook_everything()
            self.failsafe.run_cleanup()
            self._app.quit()

    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setQuitOnLastWindowClosed(False)

    config = load_config()
    if start_disabled:
        from dataclasses import replace

        config = replace(config, start_enabled=False)
    set_log_level(config.log_level)

    controller = AppController(app, config)
    atexit.register(controller.failsafe.run_cleanup)
    signal.signal(signal.SIGINT, lambda *_args: controller.app_signals.exit_requested.emit())
    controller.start()
    LOGGER.info("%s started (PID %d)", APP_NAME, os.getpid())
    exit_code = app.exec()
    controller.failsafe.run_cleanup()
    return exit_code


def main() -> int:
    arguments = parse_arguments()
    if os.name != "nt":
        print(f"{APP_NAME} runs on Windows only.")
        return 1
    ensure_data_dirs()
    if arguments.kill:
        return run_kill_command()

    configure_logging(load_config().log_level)
    instance_lock = win_utils.acquire_single_instance(SINGLE_INSTANCE_MUTEX)
    if not instance_lock.acquired:
        LOGGER.error("%s is already running. Use the tray icon, or 'python main.py --kill'.", APP_NAME)
        print(f"{APP_NAME} is already running.")
        return 1
    _remove_file(KILL_REQUEST_PATH)
    try:
        PID_PATH.write_text(str(os.getpid()), encoding="utf-8")
    except OSError as error:
        LOGGER.warning("Could not write PID file: %s", error)
    try:
        return run_application(arguments.start_disabled)
    finally:
        _remove_file(PID_PATH)
        instance_lock.release()
        logging.shutdown()


if __name__ == "__main__":
    sys.exit(main())
