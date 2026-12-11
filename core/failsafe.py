"""Fail-safe shutdown: ordered cleanup that runs exactly once, plus a hard-exit deadline.

If the graceful Qt shutdown hangs (stuck camera driver, deadlock), the deadline
thread forces os._exit. Windows then frees the webcam handle, removes every
keyboard hook and destroys every overlay window owned by the process, so you can
never be locked out of your own desktop.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Callable

LOGGER = logging.getLogger("vision.failsafe")

CLEANUP_STEP_TIMEOUT_SECONDS = 2.0


class FailSafe:
    def __init__(self, hard_timeout_seconds: float) -> None:
        self._hard_timeout = hard_timeout_seconds
        self._cleanups: list[tuple[str, Callable[[], None]]] = []
        self._lock = threading.Lock()
        self._cleaned = False
        self._emergency_triggered = False

    def add_cleanup(self, name: str, action: Callable[[], None]) -> None:
        self._cleanups.append((name, action))

    def run_cleanup(self) -> None:
        with self._lock:
            if self._cleaned:
                return
            self._cleaned = True
        for name, action in reversed(self._cleanups):
            self._run_step_with_timeout(name, action)
        LOGGER.info("Cleanup finished")

    def trigger_emergency(self, source: str, request_graceful_shutdown: Callable[[], None]) -> None:
        with self._lock:
            if self._emergency_triggered:
                return
            self._emergency_triggered = True
        LOGGER.critical("EMERGENCY KILL requested via %s", source)
        threading.Thread(target=self._force_exit_after_deadline, name="FailSafeDeadline", daemon=True).start()
        try:
            request_graceful_shutdown()
        except Exception:
            LOGGER.exception("Graceful shutdown request failed")

    def _force_exit_after_deadline(self) -> None:
        time.sleep(self._hard_timeout)
        LOGGER.critical("Graceful shutdown exceeded %.1fs - forcing process exit", self._hard_timeout)
        self.run_cleanup()
        logging.shutdown()
        os._exit(0)

    @staticmethod
    def _run_step_with_timeout(name: str, action: Callable[[], None]) -> None:
        def guarded() -> None:
            try:
                action()
            except Exception:
                LOGGER.exception("Cleanup step '%s' failed", name)

        worker = threading.Thread(target=guarded, name=f"Cleanup-{name}", daemon=True)
        worker.start()
        worker.join(CLEANUP_STEP_TIMEOUT_SECONDS)
        if worker.is_alive():
            LOGGER.warning("Cleanup step '%s' timed out", name)
