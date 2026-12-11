"""System tray icon (pystray) with colour-coded state: green = monitoring, yellow = paused, red = alert/locked."""
from __future__ import annotations

import logging
import os
import threading
from functools import lru_cache
from typing import Optional

import pystray
from PIL import Image, ImageDraw, ImageFont

from core.app_signals import AppSignals
from core.config_loader import APP_NAME, CONFIG_PATH, LOGS_DIR, HotkeyConfig

LOGGER = logging.getLogger("vision.tray")

ICON_SIZE = 64
TRAY_TITLE_LIMIT = 120
COLOR_GREEN = (34, 197, 94)
COLOR_YELLOW = (234, 179, 8)
COLOR_RED = (239, 68, 68)
ICON_BACKGROUND = (11, 15, 23, 255)

STATE_COLORS = {
    "ACTIVE": COLOR_GREEN,
    "STARTING": COLOR_YELLOW,
    "DISABLED": COLOR_YELLOW,
    "NOT_ENROLLED": COLOR_YELLOW,
    "ERROR": COLOR_YELLOW,
    "SHOULDER_SURF": COLOR_RED,
    "GRACE_PERIOD": COLOR_RED,
    "SOFT_LOCKED": COLOR_RED,
    "LOCKED": COLOR_RED,
}
STATE_LABELS = {
    "ACTIVE": "Monitoring",
    "STARTING": "Starting",
    "DISABLED": "Paused",
    "NOT_ENROLLED": "Not enrolled",
    "ERROR": "Error",
    "SHOULDER_SURF": "Shoulder surfer!",
    "GRACE_PERIOD": "You're away",
    "SOFT_LOCKED": "Away - face unlock armed",
    "LOCKED": "Locked",
}


@lru_cache(maxsize=8)
def build_tray_image(color: tuple[int, int, int]) -> Image.Image:
    image = Image.new("RGBA", (ICON_SIZE, ICON_SIZE), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse((3, 3, ICON_SIZE - 3, ICON_SIZE - 3), fill=ICON_BACKGROUND, outline=color + (255,), width=6)
    font = _load_font(int(ICON_SIZE * 0.5))
    left, top, right, bottom = draw.textbbox((0, 0), "V", font=font)
    text_x = (ICON_SIZE - (right - left)) / 2 - left
    text_y = (ICON_SIZE - (bottom - top)) / 2 - top
    draw.text((text_x, text_y), "V", font=font, fill=color + (255,))
    return image


def _load_font(size: int) -> ImageFont.ImageFont:
    for font_name in ("segoeuib.ttf", "arialbd.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(font_name, size)
        except OSError:
            continue
    return ImageFont.load_default()


class TrayController:
    def __init__(self, signals: AppSignals, hotkeys: HotkeyConfig) -> None:
        self._signals = signals
        self._hotkeys = hotkeys
        self._state = "STARTING"
        self._detail = ""
        self._enabled = True
        self._thread: Optional[threading.Thread] = None
        self._icon = pystray.Icon(
            APP_NAME,
            icon=build_tray_image(STATE_COLORS["STARTING"]),
            title=f"{APP_NAME} - starting",
            menu=self._build_menu(),
        )

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run_icon, name="TrayIcon", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        try:
            self._icon.stop()
        except Exception as error:
            LOGGER.debug("Tray stop error: %s", error)

    def set_hotkeys(self, hotkeys: HotkeyConfig) -> None:
        self._hotkeys = hotkeys
        self._refresh_menu()

    def set_state(self, state: str, detail: str, enabled: bool) -> None:
        self._state = state
        self._detail = detail
        self._enabled = enabled
        color = STATE_COLORS.get(state, COLOR_YELLOW)
        title = f"{APP_NAME} - {STATE_LABELS.get(state, state)}"
        if detail:
            title = f"{title}: {detail}"
        try:
            self._icon.icon = build_tray_image(color)
            self._icon.title = title[:TRAY_TITLE_LIMIT]
        except Exception as error:
            LOGGER.debug("Tray update error: %s", error)
        self._refresh_menu()

    def notify(self, title: str, message: str) -> None:
        try:
            self._icon.notify(message, title)
        except Exception as error:
            LOGGER.debug("Tray notification failed: %s", error)

    def _run_icon(self) -> None:
        try:
            self._icon.run()
        except Exception:
            LOGGER.exception("Tray icon loop crashed")

    def _refresh_menu(self) -> None:
        try:
            self._icon.update_menu()
        except Exception:
            pass

    def _build_menu(self) -> pystray.Menu:
        return pystray.Menu(
            pystray.MenuItem(lambda _item: f"{APP_NAME} - {STATE_LABELS.get(self._state, self._state)}", None, enabled=False),
            pystray.MenuItem(lambda _item: self._detail or " ", None, enabled=False, visible=lambda _item: bool(self._detail)),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                lambda _item: f"{'Disable' if self._enabled else 'Enable'} monitoring  ({self._hotkeys.toggle})",
                self._on_toggle,
                checked=lambda _item: self._enabled,
            ),
            pystray.MenuItem(lambda _item: f"Panic lock now  ({self._hotkeys.panic_lock})", self._on_panic),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Run face enrollment...", self._on_enroll),
            pystray.MenuItem("Reload config", self._on_reload),
            pystray.MenuItem("Open config.json", self._on_open_config),
            pystray.MenuItem("Open logs folder", self._on_open_logs),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(lambda _item: f"Emergency kill  ({self._hotkeys.emergency_kill})", self._on_kill),
            pystray.MenuItem("Exit VISION", self._on_exit),
        )

    def _on_toggle(self, _icon, _item) -> None:
        self._signals.toggle_requested.emit()

    def _on_panic(self, _icon, _item) -> None:
        self._signals.panic_requested.emit()

    def _on_enroll(self, _icon, _item) -> None:
        self._signals.enroll_requested.emit()

    def _on_reload(self, _icon, _item) -> None:
        self._signals.reload_config_requested.emit()

    def _on_kill(self, _icon, _item) -> None:
        self._signals.kill_requested.emit("tray")

    def _on_exit(self, _icon, _item) -> None:
        self._signals.exit_requested.emit()

    @staticmethod
    def _on_open_config(_icon, _item) -> None:
        _open_path(str(CONFIG_PATH))

    @staticmethod
    def _on_open_logs(_icon, _item) -> None:
        _open_path(str(LOGS_DIR))


def _open_path(path: str) -> None:
    try:
        os.startfile(path)  # type: ignore[attr-defined]
    except (OSError, AttributeError) as error:
        LOGGER.warning("Could not open %s: %s", path, error)
