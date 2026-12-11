"""Windows session lock/unlock tracking via WTSRegisterSessionNotification.

A hidden window on its own thread receives WM_WTSSESSION_CHANGE. If registration
fails for any reason, lock state falls back to polling the input desktop.
"""
from __future__ import annotations

import logging
import threading
from typing import Optional

from core import win_utils

LOGGER = logging.getLogger("vision.session")

WM_WTSSESSION_CHANGE = 0x02B1
WTS_SESSION_LOCK = 0x7
WTS_SESSION_UNLOCK = 0x8
WINDOW_CLASS_NAME = "VISIONSessionMonitorWindow"

try:
    import win32api
    import win32con
    import win32gui
    import win32ts

    PYWIN32_AVAILABLE = True
except ImportError:
    PYWIN32_AVAILABLE = False


class SessionMonitor(threading.Thread):
    def __init__(self) -> None:
        super().__init__(name="SessionMonitor", daemon=True)
        self._hwnd: Optional[int] = None
        self._ready = threading.Event()
        self._changed = threading.Event()
        self._state_lock = threading.Lock()
        self._registered = False
        self._locked = False

    @property
    def uses_notifications(self) -> bool:
        return self._registered

    def run(self) -> None:
        if not PYWIN32_AVAILABLE:
            LOGGER.warning("pywin32 missing - using desktop polling for lock detection")
            self._ready.set()
            return
        try:
            self._create_notification_window()
        except Exception as error:
            LOGGER.warning("Session notifications unavailable (%s) - using desktop polling", error)
            self._ready.set()
            return
        self._ready.set()
        try:
            win32gui.PumpMessages()
        finally:
            self._unregister()

    def wait_until_ready(self, timeout: float = 3.0) -> bool:
        return self._ready.wait(timeout)

    def is_locked(self) -> bool:
        if self._registered:
            with self._state_lock:
                return self._locked
        return win_utils.is_input_desktop_locked()

    def wait_for_change(self, timeout: float) -> bool:
        fired = self._changed.wait(timeout)
        self._changed.clear()
        return fired

    def stop(self) -> None:
        if not self._hwnd or not PYWIN32_AVAILABLE:
            return
        try:
            win32gui.PostMessage(self._hwnd, win32con.WM_CLOSE, 0, 0)
        except Exception:
            pass

    def _create_notification_window(self) -> None:
        instance = win32api.GetModuleHandle(None)
        window_class = win32gui.WNDCLASS()
        window_class.lpszClassName = WINDOW_CLASS_NAME
        window_class.lpfnWndProc = self._window_procedure
        window_class.hInstance = instance
        class_atom = win32gui.RegisterClass(window_class)
        self._hwnd = win32gui.CreateWindow(
            class_atom, "VISION Session Monitor", 0, 0, 0, 0, 0, 0, 0, instance, None
        )
        win32ts.WTSRegisterSessionNotification(self._hwnd, win32ts.NOTIFY_FOR_THIS_SESSION)
        self._registered = True
        LOGGER.info("Listening for Windows lock/unlock notifications")

    def _unregister(self) -> None:
        if not self._registered or not self._hwnd:
            return
        try:
            win32ts.WTSUnRegisterSessionNotification(self._hwnd)
        except Exception:
            pass
        self._registered = False

    def _window_procedure(self, hwnd: int, message: int, wparam: int, lparam: int) -> int:
        if message == WM_WTSSESSION_CHANGE:
            self._handle_session_change(wparam)
            return 0
        if message == win32con.WM_CLOSE:
            self._unregister()
            win32gui.DestroyWindow(hwnd)
            return 0
        if message == win32con.WM_DESTROY:
            win32gui.PostQuitMessage(0)
            return 0
        return win32gui.DefWindowProc(hwnd, message, wparam, lparam)

    def _handle_session_change(self, event_code: int) -> None:
        if event_code not in (WTS_SESSION_LOCK, WTS_SESSION_UNLOCK):
            return
        with self._state_lock:
            self._locked = event_code == WTS_SESSION_LOCK
        LOGGER.info("Session %s", "LOCKED" if event_code == WTS_SESSION_LOCK else "UNLOCKED")
        self._changed.set()
