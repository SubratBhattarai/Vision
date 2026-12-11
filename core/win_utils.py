"""Safe wrappers around the Windows APIs VISION depends on.

Every public function swallows OS errors and returns a neutral value, so a
transient UAC prompt, a secure-desktop switch (Winlogon) or a missing optional
package can never crash the background daemon.
"""
from __future__ import annotations

import ctypes
import logging
import os
import threading
from ctypes import wintypes
from dataclasses import dataclass
from typing import Iterable, Optional

LOGGER = logging.getLogger("vision.win")

IS_WINDOWS = os.name == "nt"

try:
    import pywintypes
    import win32gui
    import win32process

    PYWIN32_AVAILABLE = True
except ImportError:  # non-Windows or broken pywin32 install
    PYWIN32_AVAILABLE = False

VK_MEDIA_PLAY_PAUSE = 0xB3
VK_VOLUME_MUTE = 0xAD
KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
DWMWA_EXTENDED_FRAME_BOUNDS = 9
DWMWA_CLOAKED = 14
DESKTOP_SWITCHDESKTOP = 0x0100
PROCESS_TERMINATE = 0x0001
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
SYNCHRONIZE = 0x00100000
WAIT_OBJECT_0 = 0x00000000
ERROR_ALREADY_EXISTS = 183
HWND_TOPMOST = -1
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOACTIVATE = 0x0010
GWL_EXSTYLE = -20
GWL_STYLE = -16
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_LAYERED = 0x00080000
WS_EX_NOACTIVATE = 0x08000000
WS_MINIMIZEBOX = 0x00020000
SW_SHOWMINNOACTIVE = 7
MIN_SENSITIVE_WINDOW_EDGE_PX = 48
PROCESS_NAME_CACHE_LIMIT = 512
AUDIO_PEAK_THRESHOLD = 0.01

if IS_WINDOWS:
    USER32 = ctypes.WinDLL("user32", use_last_error=True)
    KERNEL32 = ctypes.WinDLL("kernel32", use_last_error=True)
    try:
        DWMAPI = ctypes.WinDLL("dwmapi")
    except OSError:
        DWMAPI = None
else:
    USER32 = None
    KERNEL32 = None
    DWMAPI = None

_COM_STATE = threading.local()
_PROCESS_NAME_CACHE: dict[int, str] = {}
_PROCESS_NAME_LOCK = threading.Lock()


class LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]


def _configure_prototypes() -> None:
    if not IS_WINDOWS:
        return
    USER32.LockWorkStation.restype = wintypes.BOOL
    USER32.keybd_event.argtypes = [ctypes.c_ubyte, ctypes.c_ubyte, wintypes.DWORD, ctypes.c_size_t]
    USER32.keybd_event.restype = None
    USER32.OpenInputDesktop.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    USER32.OpenInputDesktop.restype = wintypes.HANDLE
    USER32.SwitchDesktop.argtypes = [wintypes.HANDLE]
    USER32.SwitchDesktop.restype = wintypes.BOOL
    USER32.CloseDesktop.argtypes = [wintypes.HANDLE]
    USER32.CloseDesktop.restype = wintypes.BOOL
    USER32.SetWindowPos.argtypes = [
        wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT,
    ]
    USER32.SetWindowPos.restype = wintypes.BOOL
    KERNEL32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    KERNEL32.OpenProcess.restype = wintypes.HANDLE
    KERNEL32.CloseHandle.argtypes = [wintypes.HANDLE]
    KERNEL32.CloseHandle.restype = wintypes.BOOL
    KERNEL32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD),
    ]
    KERNEL32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    KERNEL32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    KERNEL32.WaitForSingleObject.restype = wintypes.DWORD
    KERNEL32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    KERNEL32.TerminateProcess.restype = wintypes.BOOL
    KERNEL32.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    KERNEL32.CreateMutexW.restype = wintypes.HANDLE
    KERNEL32.ReleaseMutex.argtypes = [wintypes.HANDLE]
    KERNEL32.ReleaseMutex.restype = wintypes.BOOL
    USER32.GetLastInputInfo.argtypes = [ctypes.POINTER(LASTINPUTINFO)]
    USER32.GetLastInputInfo.restype = wintypes.BOOL
    if DWMAPI is not None:
        DWMAPI.DwmGetWindowAttribute.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
        DWMAPI.DwmGetWindowAttribute.restype = ctypes.c_long


_configure_prototypes()


@dataclass(frozen=True)
class SensitiveWindow:
    hwnd: int
    title: str
    matched_rule: str
    rect: tuple[int, int, int, int]


@dataclass
class SingleInstanceLock:
    handle: Optional[int]
    acquired: bool

    def release(self) -> None:
        if not self.handle or KERNEL32 is None:
            return
        try:
            KERNEL32.ReleaseMutex(self.handle)
            KERNEL32.CloseHandle(self.handle)
        except OSError:
            pass
        self.handle = None


# --------------------------------------------------------------------------- COM

def ensure_com_initialized() -> None:
    """Initialise COM once per thread (needed for Shell + Core Audio calls)."""
    if getattr(_COM_STATE, "initialized", False):
        return
    _COM_STATE.initialized = True
    try:
        import pythoncom

        pythoncom.CoInitialize()
    except Exception as error:  # already initialised in another apartment mode is fine
        LOGGER.debug("CoInitialize skipped: %s", error)


# ------------------------------------------------------------------ lock & input

def lock_workstation() -> bool:
    if USER32 is None:
        return False
    try:
        locked = bool(USER32.LockWorkStation())
    except OSError as error:
        LOGGER.error("LockWorkStation raised: %s", error)
        return False
    if not locked:
        LOGGER.error("LockWorkStation failed (error %s) - it may be disabled by policy", ctypes.get_last_error())
    return locked


def is_input_desktop_locked() -> bool:
    """Fallback lock detection: the input desktop is unreachable while Winlogon owns it."""
    if USER32 is None:
        return False
    try:
        desktop = USER32.OpenInputDesktop(0, False, DESKTOP_SWITCHDESKTOP)
        if not desktop:
            return True
        try:
            return not USER32.SwitchDesktop(desktop)
        finally:
            USER32.CloseDesktop(desktop)
    except OSError:
        return False


def get_last_input_tick() -> Optional[int]:
    """Tick count (ms) of the last keyboard/mouse input in this session, or None."""
    if USER32 is None:
        return None
    info = LASTINPUTINFO()
    info.cbSize = ctypes.sizeof(LASTINPUTINFO)
    try:
        if not USER32.GetLastInputInfo(ctypes.byref(info)):
            return None
    except OSError:
        return None
    return int(info.dwTime)


def send_media_play_pause() -> bool:
    return _send_virtual_key(VK_MEDIA_PLAY_PAUSE)


def _send_virtual_key(virtual_key: int) -> bool:
    if USER32 is None:
        return False
    try:
        USER32.keybd_event(virtual_key, 0, KEYEVENTF_EXTENDEDKEY, 0)
        USER32.keybd_event(virtual_key, 0, KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP, 0)
    except OSError as error:
        LOGGER.warning("keybd_event failed for VK 0x%X: %s", virtual_key, error)
        return False
    return True


# --------------------------------------------------------------------- windows

def minimize_all_windows() -> bool:
    if _minimize_all_via_shell():
        return True
    return _minimize_all_via_enumeration()


def _minimize_all_via_shell() -> bool:
    try:
        ensure_com_initialized()
        import win32com.client

        win32com.client.Dispatch("Shell.Application").MinimizeAll()
    except Exception as error:
        LOGGER.debug("Shell.MinimizeAll failed, falling back to enumeration: %s", error)
        return False
    return True


def _minimize_all_via_enumeration() -> bool:
    if not PYWIN32_AVAILABLE:
        return False
    own_pid = os.getpid()

    def minimize_callback(hwnd: int, _context: object) -> bool:
        try:
            if not win32gui.IsWindowVisible(hwnd) or win32gui.IsIconic(hwnd):
                return True
            if not win32gui.GetWindowLong(hwnd, GWL_STYLE) & WS_MINIMIZEBOX:
                return True
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            if pid != own_pid:
                win32gui.ShowWindow(hwnd, SW_SHOWMINNOACTIVE)
        except pywintypes.error:
            pass
        return True

    try:
        win32gui.EnumWindows(minimize_callback, None)
    except pywintypes.error as error:
        LOGGER.warning("EnumWindows failed while minimizing: %s", error)
        return False
    return True


def enumerate_sensitive_windows(
    keywords: Iterable[str], process_names: Iterable[str] = ()
) -> list[SensitiveWindow]:
    if not PYWIN32_AVAILABLE:
        return []
    lowered_keywords = [keyword.lower() for keyword in keywords if keyword]
    lowered_processes = {name.lower() for name in process_names if name}
    own_pid = os.getpid()
    results: list[SensitiveWindow] = []

    def enumerate_callback(hwnd: int, _context: object) -> bool:
        try:
            match = _match_sensitive_window(hwnd, own_pid, lowered_keywords, lowered_processes)
        except (pywintypes.error, OSError):
            match = None
        if match is not None:
            results.append(match)
        return True

    try:
        win32gui.EnumWindows(enumerate_callback, None)
    except pywintypes.error as error:
        LOGGER.debug("EnumWindows failed (secure desktop?): %s", error)
    return results


def _match_sensitive_window(
    hwnd: int, own_pid: int, keywords: list[str], process_names: set[str]
) -> Optional[SensitiveWindow]:
    if not win32gui.IsWindowVisible(hwnd) or win32gui.IsIconic(hwnd):
        return None
    title = win32gui.GetWindowText(hwnd)
    if not title or is_window_cloaked(hwnd):
        return None
    _, pid = win32process.GetWindowThreadProcessId(hwnd)
    if pid == own_pid:
        return None
    lowered_title = title.lower()
    matched_rule = next((keyword for keyword in keywords if keyword in lowered_title), None)
    if matched_rule is None and process_names:
        image_name = get_process_image_name(pid).lower()
        matched_rule = image_name if image_name in process_names else None
    if matched_rule is None:
        return None
    rect = get_window_bounds(hwnd)
    if rect is None:
        return None
    left, top, right, bottom = rect
    if right - left < MIN_SENSITIVE_WINDOW_EDGE_PX or bottom - top < MIN_SENSITIVE_WINDOW_EDGE_PX:
        return None
    return SensitiveWindow(hwnd=hwnd, title=title, matched_rule=matched_rule, rect=rect)


def get_window_bounds(hwnd: int) -> Optional[tuple[int, int, int, int]]:
    """Visible window bounds (DWM frame without invisible resize borders), falling back to GetWindowRect."""
    if DWMAPI is not None:
        rect = wintypes.RECT()
        try:
            result = DWMAPI.DwmGetWindowAttribute(
                hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(rect), ctypes.sizeof(rect)
            )
            if result == 0:
                return rect.left, rect.top, rect.right, rect.bottom
        except OSError:
            pass
    if not PYWIN32_AVAILABLE:
        return None
    try:
        left, top, right, bottom = win32gui.GetWindowRect(hwnd)
    except pywintypes.error:
        return None
    return left, top, right, bottom


def is_window_cloaked(hwnd: int) -> bool:
    """True for windows hidden by DWM (other virtual desktops, suspended UWP apps)."""
    if DWMAPI is None:
        return False
    cloaked = wintypes.DWORD(0)
    try:
        result = DWMAPI.DwmGetWindowAttribute(hwnd, DWMWA_CLOAKED, ctypes.byref(cloaked), ctypes.sizeof(cloaked))
    except OSError:
        return False
    return result == 0 and cloaked.value != 0


def force_topmost(hwnd: int) -> None:
    if USER32 is None:
        return
    try:
        USER32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)
    except OSError:
        pass


def make_window_click_through(hwnd: int) -> None:
    """Belt-and-braces: Qt already sets these, but re-applying guarantees input passes through."""
    if not PYWIN32_AVAILABLE:
        return
    try:
        style = win32gui.GetWindowLong(hwnd, GWL_EXSTYLE)
        wanted = style | WS_EX_TRANSPARENT | WS_EX_LAYERED | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
        if wanted != style:
            win32gui.SetWindowLong(hwnd, GWL_EXSTYLE, wanted)
    except pywintypes.error as error:
        LOGGER.debug("Could not set click-through styles: %s", error)


# -------------------------------------------------------------------- processes

def get_process_image_name(pid: int) -> str:
    if KERNEL32 is None or pid <= 0:
        return ""
    with _PROCESS_NAME_LOCK:
        cached = _PROCESS_NAME_CACHE.get(pid)
    if cached is not None:
        return cached
    name = _query_process_image_name(pid)
    with _PROCESS_NAME_LOCK:
        if len(_PROCESS_NAME_CACHE) >= PROCESS_NAME_CACHE_LIMIT:
            _PROCESS_NAME_CACHE.clear()
        _PROCESS_NAME_CACHE[pid] = name
    return name


def _query_process_image_name(pid: int) -> str:
    try:
        handle = KERNEL32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    except OSError:
        return ""
    if not handle:
        return ""
    try:
        size = wintypes.DWORD(1024)
        buffer = ctypes.create_unicode_buffer(size.value)
        if KERNEL32.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size)):
            return os.path.basename(buffer.value)
        return ""
    except OSError:
        return ""
    finally:
        KERNEL32.CloseHandle(handle)


def is_process_alive(pid: int) -> bool:
    if KERNEL32 is None or pid <= 0:
        return False
    try:
        handle = KERNEL32.OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    except OSError:
        return False
    if not handle:
        return False
    try:
        return KERNEL32.WaitForSingleObject(handle, 0) != WAIT_OBJECT_0
    finally:
        KERNEL32.CloseHandle(handle)


def wait_for_process_exit(pid: int, timeout_seconds: float) -> bool:
    if KERNEL32 is None or pid <= 0:
        return True
    try:
        handle = KERNEL32.OpenProcess(SYNCHRONIZE, False, pid)
    except OSError:
        return True
    if not handle:
        return True
    try:
        return KERNEL32.WaitForSingleObject(handle, int(timeout_seconds * 1000)) == WAIT_OBJECT_0
    finally:
        KERNEL32.CloseHandle(handle)


def terminate_process(pid: int) -> bool:
    if KERNEL32 is None or pid <= 0:
        return False
    try:
        handle = KERNEL32.OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE, False, pid)
    except OSError:
        return False
    if not handle:
        return False
    try:
        if not KERNEL32.TerminateProcess(handle, 1):
            return False
        return KERNEL32.WaitForSingleObject(handle, 3000) == WAIT_OBJECT_0
    finally:
        KERNEL32.CloseHandle(handle)


def acquire_single_instance(mutex_name: str) -> SingleInstanceLock:
    if KERNEL32 is None:
        return SingleInstanceLock(handle=None, acquired=True)
    try:
        handle = KERNEL32.CreateMutexW(None, False, mutex_name)
        last_error = ctypes.get_last_error()
    except OSError:
        return SingleInstanceLock(handle=None, acquired=True)
    if not handle:
        return SingleInstanceLock(handle=None, acquired=True)
    if last_error == ERROR_ALREADY_EXISTS:
        KERNEL32.CloseHandle(handle)
        return SingleInstanceLock(handle=None, acquired=False)
    return SingleInstanceLock(handle=handle, acquired=True)


# ------------------------------------------------------------------------ audio

def _get_speaker_device():
    from pycaw.pycaw import AudioUtilities

    speakers = AudioUtilities.GetSpeakers()
    return getattr(speakers, "_dev", speakers)


def _activate_audio_interface(interface_type):
    try:
        ensure_com_initialized()
        from comtypes import CLSCTX_ALL

        device = _get_speaker_device()
        raw_interface = device.Activate(interface_type._iid_, CLSCTX_ALL, None)
        return ctypes.cast(raw_interface, ctypes.POINTER(interface_type))
    except Exception as error:
        LOGGER.debug("Core Audio interface unavailable: %s", error)
        return None


def mute_system_audio() -> bool:
    """Hard mute via Core Audio (pycaw). Falls back to the mute media key, which toggles."""
    try:
        from pycaw.pycaw import IAudioEndpointVolume
    except ImportError:
        IAudioEndpointVolume = None
    if IAudioEndpointVolume is not None:
        endpoint = _activate_audio_interface(IAudioEndpointVolume)
        if endpoint is not None:
            try:
                endpoint.SetMute(1, None)
                return True
            except Exception as error:
                LOGGER.debug("SetMute failed: %s", error)
    LOGGER.info("pycaw unavailable - sending the mute key (toggle)")
    return _send_virtual_key(VK_VOLUME_MUTE)


def is_audio_playing(threshold: float = AUDIO_PEAK_THRESHOLD) -> Optional[bool]:
    """True/False from the speaker peak meter, or None when it can't be read."""
    try:
        from pycaw.pycaw import IAudioMeterInformation
    except ImportError:
        return None
    meter = _activate_audio_interface(IAudioMeterInformation)
    if meter is None:
        return None
    try:
        return float(meter.GetPeakValue()) > threshold
    except Exception as error:
        LOGGER.debug("GetPeakValue failed: %s", error)
        return None
