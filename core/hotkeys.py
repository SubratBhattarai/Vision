"""Global hotkeys via the native Win32 RegisterHotKey API (with a `keyboard`-library fallback).

RegisterHotKey is handled by Windows itself, so it works no matter which window has
focus and needs no low-level hook. A dedicated thread owns the registrations and pumps
WM_HOTKEY messages; callbacks only emit Qt signals. If a combo is already taken by
another program, VISION falls back to the `keyboard` library for that combo and
reports the clash.
"""
from __future__ import annotations

import ctypes
import logging
import os
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass
from typing import Callable, Optional

from core.config_loader import HotkeyConfig

LOGGER = logging.getLogger("vision.hotkeys")

DEBOUNCE_SECONDS = 0.6
READY_TIMEOUT_SECONDS = 3.0
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
PM_NOREMOVE = 0x0000
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000
ERROR_HOTKEY_ALREADY_REGISTERED = 1409

MODIFIER_FLAGS = {
    "ctrl": MOD_CONTROL, "control": MOD_CONTROL,
    "alt": MOD_ALT,
    "shift": MOD_SHIFT,
    "win": MOD_WIN, "windows": MOD_WIN, "super": MOD_WIN,
}
NAMED_KEYS = {
    "space": 0x20, "enter": 0x0D, "return": 0x0D, "tab": 0x09, "esc": 0x1B, "escape": 0x1B,
    "backspace": 0x08, "insert": 0x2D, "delete": 0x2E, "del": 0x2E, "home": 0x24, "end": 0x23,
    "pageup": 0x21, "page up": 0x21, "pagedown": 0x22, "page down": 0x22, "pause": 0x13,
    "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28, "printscreen": 0x2C,
    ";": 0xBA, "=": 0xBB, ",": 0xBC, "-": 0xBD, ".": 0xBE, "/": 0xBF, "`": 0xC0,
    "[": 0xDB, "\\": 0xDC, "]": 0xDD, "'": 0xDE,
}

if os.name == "nt":
    USER32 = ctypes.WinDLL("user32", use_last_error=True)
    KERNEL32 = ctypes.WinDLL("kernel32", use_last_error=True)
    USER32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
    USER32.RegisterHotKey.restype = wintypes.BOOL
    USER32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
    USER32.UnregisterHotKey.restype = wintypes.BOOL
    USER32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
    USER32.GetMessageW.restype = wintypes.BOOL
    USER32.PeekMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT]
    USER32.PeekMessageW.restype = wintypes.BOOL
    USER32.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    USER32.PostThreadMessageW.restype = wintypes.BOOL
    KERNEL32.GetCurrentThreadId.restype = wintypes.DWORD
else:
    USER32 = None
    KERNEL32 = None


@dataclass(frozen=True)
class HotkeyBinding:
    name: str
    combo: str
    callback: Callable[[], None]


def parse_hotkey(combo: str) -> Optional[tuple[int, int]]:
    """'ctrl+alt+s' -> (modifier flags, virtual-key code); None if unparseable."""
    modifiers = 0
    virtual_key: Optional[int] = None
    for raw_part in combo.lower().replace(" ", "").split("+"):
        part = raw_part.strip()
        if not part:
            continue
        if part in MODIFIER_FLAGS:
            modifiers |= MODIFIER_FLAGS[part]
            continue
        if virtual_key is not None:
            return None
        virtual_key = _virtual_key_for(part)
        if virtual_key is None:
            return None
    if virtual_key is None:
        return None
    return modifiers, virtual_key


def _virtual_key_for(key_name: str) -> Optional[int]:
    if len(key_name) == 1 and key_name.isalnum():
        return ord(key_name.upper())
    if key_name.startswith("f") and key_name[1:].isdigit() and 1 <= int(key_name[1:]) <= 24:
        return 0x70 + int(key_name[1:]) - 1
    return NAMED_KEYS.get(key_name)


class _NativeHotkeyThread(threading.Thread):
    """Owns RegisterHotKey registrations; WM_HOTKEY is delivered to this thread's queue."""

    def __init__(self, bindings: list[HotkeyBinding]) -> None:
        super().__init__(name="NativeHotkeys", daemon=True)
        self._bindings = bindings
        self._callbacks: dict[int, Callable[[], None]] = {}
        self._registered_ids: list[int] = []
        self._thread_id = 0
        self._ready = threading.Event()
        self.failed: dict[str, str] = {}

    def run(self) -> None:
        self._thread_id = KERNEL32.GetCurrentThreadId()
        message = wintypes.MSG()
        USER32.PeekMessageW(ctypes.byref(message), None, 0, 0, PM_NOREMOVE)
        self._register_all()
        self._ready.set()
        try:
            while USER32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
                if message.message != WM_HOTKEY:
                    continue
                callback = self._callbacks.get(int(message.wParam))
                if callback is not None:
                    callback()
        finally:
            for hotkey_id in self._registered_ids:
                USER32.UnregisterHotKey(None, hotkey_id)

    def wait_until_ready(self) -> None:
        self._ready.wait(READY_TIMEOUT_SECONDS)

    def stop(self) -> None:
        if self._thread_id:
            USER32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
        self.join(1.0)

    def _register_all(self) -> None:
        for hotkey_id, binding in enumerate(self._bindings, start=1):
            parsed = parse_hotkey(binding.combo)
            if parsed is None:
                self.failed[binding.name] = f"cannot parse '{binding.combo}'"
                continue
            modifiers, virtual_key = parsed
            if USER32.RegisterHotKey(None, hotkey_id, modifiers | MOD_NOREPEAT, virtual_key):
                self._callbacks[hotkey_id] = binding.callback
                self._registered_ids.append(hotkey_id)
                LOGGER.info("Hotkey %-15s -> %s (native)", binding.name, binding.combo)
                continue
            error_code = ctypes.get_last_error()
            reason = (
                "already used by another program"
                if error_code == ERROR_HOTKEY_ALREADY_REGISTERED
                else f"RegisterHotKey error {error_code}"
            )
            self.failed[binding.name] = reason
            LOGGER.warning("Hotkey %s (%s) not registered natively: %s", binding.name, binding.combo, reason)


class HotkeyManager:
    def __init__(
        self,
        config: HotkeyConfig,
        on_toggle: Callable[[], None],
        on_panic: Callable[[], None],
        on_kill: Callable[[], None],
    ) -> None:
        self._config = config
        self._on_toggle = on_toggle
        self._on_panic = on_panic
        self._on_kill = on_kill
        self._native_thread: Optional[_NativeHotkeyThread] = None
        self._fallback_handles: list[object] = []
        self._last_fired: dict[str, float] = {}
        self._lock = threading.Lock()

    def register(self) -> list[str]:
        self.unregister_all()
        bindings = [
            HotkeyBinding("toggle", self._config.toggle, self._debounced("toggle", self._on_toggle)),
            HotkeyBinding("panic_lock", self._config.panic_lock, self._debounced("panic_lock", self._on_panic)),
            HotkeyBinding("emergency_kill", self._config.emergency_kill, self._debounced("emergency_kill", self._on_kill)),
        ]
        if USER32 is None:
            return ["hotkeys are only supported on Windows"]

        self._native_thread = _NativeHotkeyThread(bindings)
        self._native_thread.start()
        self._native_thread.wait_until_ready()

        errors: list[str] = []
        for binding in bindings:
            reason = self._native_thread.failed.get(binding.name)
            if reason is None:
                continue
            if self._register_fallback(binding):
                errors.append(f"{binding.combo} {reason} (using fallback hook)")
            else:
                errors.append(f"{binding.combo}: {reason}")
        return errors

    def update_config(self, config: HotkeyConfig) -> list[str]:
        self._config = config
        return self.register()

    def unregister_all(self) -> None:
        if self._native_thread is not None:
            self._native_thread.stop()
            self._native_thread = None
        if not self._fallback_handles:
            return
        try:
            import keyboard

            for handle in self._fallback_handles:
                try:
                    keyboard.remove_hotkey(handle)
                except (KeyError, ValueError):
                    pass
        except Exception as error:
            LOGGER.debug("Fallback hotkey removal error: %s", error)
        self._fallback_handles.clear()

    @staticmethod
    def unhook_everything() -> None:
        """Fail-safe: drop any fallback keyboard hooks this process installed."""
        try:
            import keyboard

            keyboard.unhook_all()
        except Exception as error:
            LOGGER.debug("keyboard.unhook_all error: %s", error)

    def _register_fallback(self, binding: HotkeyBinding) -> bool:
        try:
            import keyboard

            handle = keyboard.add_hotkey(binding.combo, binding.callback, suppress=False)
        except Exception as error:
            LOGGER.error("Fallback hotkey %s failed: %s", binding.combo, error)
            return False
        self._fallback_handles.append(handle)
        LOGGER.info("Hotkey %-15s -> %s (fallback hook)", binding.name, binding.combo)
        return True

    def _debounced(self, name: str, callback: Callable[[], None]) -> Callable[[], None]:
        def wrapper() -> None:
            now = time.monotonic()
            with self._lock:
                if now - self._last_fired.get(name, 0.0) < DEBOUNCE_SECONDS:
                    return
                self._last_fired[name] = now
            LOGGER.info("Hotkey fired: %s", name)
            try:
                callback()
            except Exception:
                LOGGER.exception("Hotkey callback %s failed", name)

        return wrapper
