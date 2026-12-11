"""Qt signal hubs. Created on the GUI thread; any thread may emit, slots always run on the GUI thread."""
from __future__ import annotations

from PySide6.QtCore import QObject, Signal


class AppSignals(QObject):
    """Requests coming from the tray thread, the keyboard-hook thread or the CLI kill watcher."""

    toggle_requested = Signal()
    panic_requested = Signal()
    kill_requested = Signal(str)
    exit_requested = Signal()
    enroll_requested = Signal()
    reload_config_requested = Signal()
    enrollment_finished = Signal(int)


class EngineSignals(QObject):
    """Events coming from the vision worker thread."""

    state_changed = Signal(str, str)
    shields_updated = Signal(object)
    shields_cleared = Signal()
    hud_message = Signal(str, str, int)
    hud_cleared = Signal()
    curtain_shown = Signal()
    curtain_hidden = Signal()
    notification = Signal(str, str)
    auto_disabled = Signal(str)
