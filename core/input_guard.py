"""Input guard for the smart soft-lock.

While armed it:
  * installs a native low-level keyboard hook (WH_KEYBOARD_LL) that swallows every
    physical keystroke, so nobody can type into your apps while the curtain is up,
  * records that a key was pressed, and
  * watches GetLastInputInfo for mouse activity.

The vision engine turns "input while you're away" into a real Windows lock.
Ctrl+Alt+Del can never be hooked, the Windows lock screen is a separate secure
desktop the hook cannot touch, and the hook dies with the process, so this can
never lock you out.
"""
from __future__ import annotations

import ctypes
import logging
import os
import threading
import time
from ctypes import wintypes
from typing import Optional

from core import win_utils

LOGGER = logging.getLogger("vision.inputguard")

WH_KEYBOARD_LL = 13
HC_ACTION = 0
LLKHF_INJECTED = 0x10
WM_QUIT = 0x0012
PM_NOREMOVE = 0x0000
HOOK_READY_TIMEOUT_SECONDS = 2.0

if os.name == "nt":
    LRESULT = ctypes.c_ssize_t
    HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)
    USER32 = ctypes.WinDLL("user32", use_last_error=True)
    KERNEL32 = ctypes.WinDLL("kernel32", use_last_error=True)
    USER32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD]
    USER32.SetWindowsHookExW.restype = ctypes.c_void_p
    USER32.CallNextHookEx.argtypes = [ctypes.c_void_p, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
    USER32.CallNextHookEx.restype = LRESULT
    USER32.UnhookWindowsHookEx.argtypes = [ctypes.c_void_p]
    USER32.UnhookWindowsHookEx.restype = wintypes.BOOL
    USER32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
    USER32.GetMessageW.restype = wintypes.BOOL
    USER32.PeekMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT]
    USER32.PeekMessageW.restype = wintypes.BOOL
    USER32.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    USER32.PostThreadMessageW.restype = wintypes.BOOL
    KERNEL32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    KERNEL32.GetModuleHandleW.restype = wintypes.HMODULE
    KERNEL32.GetCurrentThreadId.restype = wintypes.DWORD

    class KBDLLHOOKSTRUCT(ctypes.Structure):
        _fields_ = [
            ("vkCode", wintypes.DWORD),
            ("scanCode", wintypes.DWORD),
            ("flags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ctypes.c_size_t),
        ]
else:
    USER32 = None
    KERNEL32 = None


class _KeyboardBlockerThread(threading.Thread):
    def __init__(self, guard: "InputGuard") -> None:
        super().__init__(name="KeyboardBlocker", daemon=True)
        self._guard = guard
        self._thread_id = 0
        self._hook_handle: Optional[int] = None
        self._ready = threading.Event()
        self._procedure = HOOKPROC(self._hook_procedure)

    @property
    def installed(self) -> bool:
        return bool(self._hook_handle)

    def run(self) -> None:
        self._thread_id = KERNEL32.GetCurrentThreadId()
        message = wintypes.MSG()
        USER32.PeekMessageW(ctypes.byref(message), None, 0, 0, PM_NOREMOVE)
        self._hook_handle = USER32.SetWindowsHookExW(WH_KEYBOARD_LL, self._procedure, KERNEL32.GetModuleHandleW(None), 0)
        if not self._hook_handle:
            LOGGER.error("SetWindowsHookEx failed (error %s) - keystrokes will not be blocked", ctypes.get_last_error())
        self._ready.set()
        try:
            while USER32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
                pass
        finally:
            if self._hook_handle:
                USER32.UnhookWindowsHookEx(self._hook_handle)
                self._hook_handle = None

    def wait_until_ready(self) -> None:
        self._ready.wait(HOOK_READY_TIMEOUT_SECONDS)

    def stop(self) -> None:
        if self._thread_id:
            USER32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
        self.join(1.0)

    def _hook_procedure(self, code: int, wparam: int, lparam: int) -> int:
        if code == HC_ACTION:
            info = ctypes.cast(lparam, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
            if not info.flags & LLKHF_INJECTED:
                self._guard.note_key_press()
                return 1
        return USER32.CallNextHookEx(None, code, wparam, lparam)


class InputGuard:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._armed = False
        self._armed_at = 0.0
        self._baseline_input_tick: Optional[int] = None
        self._key_pressed_at: Optional[float] = None
        self._blocker: Optional[_KeyboardBlockerThread] = None

    @property
    def armed(self) -> bool:
        return self._armed

    def arm(self, block_keyboard: bool = True) -> None:
        with self._lock:
            if self._armed:
                return
            self._armed = True
            self._armed_at = time.monotonic()
            self._key_pressed_at = None
            self._baseline_input_tick = win_utils.get_last_input_tick()
        if block_keyboard and USER32 is not None:
            blocker = _KeyboardBlockerThread(self)
            blocker.start()
            blocker.wait_until_ready()
            self._blocker = blocker
        LOGGER.info("Input guard armed (keyboard blocked: %s)", bool(self._blocker and self._blocker.installed))

    def disarm(self) -> None:
        with self._lock:
            if not self._armed:
                return
            self._armed = False
            blocker = self._blocker
            self._blocker = None
        if blocker is not None:
            blocker.stop()
        LOGGER.info("Input guard disarmed")

    def note_key_press(self) -> None:
        if self._key_pressed_at is None:
            self._key_pressed_at = time.monotonic()

    def input_detected(self) -> bool:
        if not self._armed:
            return False
        if self._key_pressed_at is not None:
            return True
        current_tick = win_utils.get_last_input_tick()
        return current_tick is not None and self._baseline_input_tick is not None and current_tick != self._baseline_input_tick

    def seconds_since_first_input(self) -> Optional[float]:
        if not self._armed or self._key_pressed_at is None:
            return None
        return time.monotonic() - self._key_pressed_at
