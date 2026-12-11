"""VISION overlay: click-through dark-HUD privacy shields and a corner warning pill (PySide6).

Every window here is borderless, always-on-top, never takes focus and is
transparent for input (Qt.WindowTransparentForInput + WS_EX_TRANSPARENT), so the
shields can never trap your mouse or keyboard. Shields that stop receiving
updates expire on their own (dead-man timer) in case the vision worker dies.
"""
from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np
from PySide6.QtCore import QDateTime, QEasingCurve, QObject, QPoint, QPropertyAnimation, QRect, QRectF, Qt, QTimer, Slot
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QGuiApplication,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import QWidget

from core import win_utils
from core.config_loader import OverlayConfig
from core.win_utils import SensitiveWindow

LOGGER = logging.getLogger("vision.overlay")

SHIELD_WINDOW_TITLE = "VISION Privacy Shield"
HUD_WINDOW_TITLE = "VISION HUD"
CURTAIN_WINDOW_TITLE = "VISION Away Curtain"
CURTAIN_FLAGS = (
    Qt.WindowType.FramelessWindowHint
    | Qt.WindowType.WindowStaysOnTopHint
    | Qt.WindowType.Tool
    | Qt.WindowType.NoDropShadowWindowHint
)
OVERLAY_FLAGS = (
    Qt.WindowType.FramelessWindowHint
    | Qt.WindowType.WindowStaysOnTopHint
    | Qt.WindowType.Tool
    | Qt.WindowType.WindowTransparentForInput
    | Qt.WindowType.WindowDoesNotAcceptFocus
    | Qt.WindowType.NoDropShadowWindowHint
)
ACCENT_CYAN = QColor(56, 189, 248)
HUD_LEVEL_COLORS = {
    "info": QColor(56, 189, 248),
    "ok": QColor(34, 197, 94),
    "warning": QColor(234, 179, 8),
    "danger": QColor(239, 68, 68),
}
NOISE_TEXTURE_SIZE = 128
NOISE_MAX_ALPHA = 16
GRID_SPACING_PX = 28
HUD_HEIGHT_PX = 40
HUD_MARGIN_PX = 22
HUD_FADE_MS = 220
HUD_OPACITY = 0.97
STALE_CHECK_INTERVAL_MS = 1000
CURTAIN_CLOCK_INTERVAL_MS = 1000

_NOISE_PIXMAP: Optional[QPixmap] = None


def _get_noise_pixmap() -> QPixmap:
    """Subtle film-grain texture that gives the shield its frosted look (built once, after QApplication)."""
    global _NOISE_PIXMAP
    if _NOISE_PIXMAP is not None:
        return _NOISE_PIXMAP
    generator = np.random.default_rng(7)
    pixels = np.zeros((NOISE_TEXTURE_SIZE, NOISE_TEXTURE_SIZE, 4), dtype=np.uint8)
    pixels[..., :3] = 255
    pixels[..., 3] = generator.integers(0, NOISE_MAX_ALPHA, size=(NOISE_TEXTURE_SIZE, NOISE_TEXTURE_SIZE), dtype=np.uint8)
    image = QImage(
        pixels.data, NOISE_TEXTURE_SIZE, NOISE_TEXTURE_SIZE, NOISE_TEXTURE_SIZE * 4, QImage.Format.Format_RGBA8888
    ).copy()
    _NOISE_PIXMAP = QPixmap.fromImage(image)
    return _NOISE_PIXMAP


def physical_rect_to_logical(rect: tuple[int, int, int, int]) -> QRect:
    """Convert a Win32 physical-pixel rect into Qt logical coordinates on mixed-DPI setups.

    Qt 6 keeps each screen's top-left at its native position and scales sizes by the
    screen's devicePixelRatio, so: logical = origin + (physical - origin) / dpr.
    """
    left, top, right, bottom = rect
    center_x, center_y = (left + right) // 2, (top + bottom) // 2
    screen = _find_screen_for_physical_point(center_x, center_y)
    if screen is None:
        return QRect(left, top, right - left, bottom - top)
    ratio = screen.devicePixelRatio() or 1.0
    origin = screen.geometry().topLeft()

    def to_logical(x: int, y: int) -> QPoint:
        return QPoint(round(origin.x() + (x - origin.x()) / ratio), round(origin.y() + (y - origin.y()) / ratio))

    top_left = to_logical(left, top)
    bottom_right = to_logical(right, bottom)
    return QRect(top_left.x(), top_left.y(), bottom_right.x() - top_left.x(), bottom_right.y() - top_left.y())


def _find_screen_for_physical_point(x: int, y: int):
    for screen in QGuiApplication.screens():
        geometry = screen.geometry()
        ratio = screen.devicePixelRatio() or 1.0
        native_width = geometry.width() * ratio
        native_height = geometry.height() * ratio
        if geometry.x() <= x < geometry.x() + native_width and geometry.y() <= y < geometry.y() + native_height:
            return screen
    return QGuiApplication.primaryScreen()


class ShieldWindow(QWidget):
    """Dark frosted panel placed exactly over one sensitive window."""

    def __init__(self, opacity: float, corner_radius: int) -> None:
        super().__init__(None, OVERLAY_FLAGS)
        self.setWindowTitle(SHIELD_WINDOW_TITLE)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._opacity = opacity
        self._corner_radius = corner_radius
        self.last_refreshed = time.monotonic()

    def apply_style(self, opacity: float, corner_radius: int) -> None:
        self._opacity = opacity
        self._corner_radius = corner_radius
        self.update()

    def reveal(self) -> None:
        if self.isVisible():
            return
        self.show()
        hwnd = int(self.winId())
        win_utils.make_window_click_through(hwnd)
        win_utils.force_topmost(hwnd)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        area = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        path = QPainterPath()
        path.addRoundedRect(area, self._corner_radius, self._corner_radius)

        alpha = int(255 * self._opacity)
        gradient = QLinearGradient(area.topLeft(), area.bottomRight())
        gradient.setColorAt(0.0, QColor(8, 12, 20, alpha))
        gradient.setColorAt(0.55, QColor(13, 19, 32, alpha))
        gradient.setColorAt(1.0, QColor(18, 26, 44, alpha))
        painter.fillPath(path, gradient)

        painter.save()
        painter.setClipPath(path)
        painter.drawTiledPixmap(area.toRect(), _get_noise_pixmap())
        self._paint_grid(painter, area)
        painter.restore()

        painter.setPen(QPen(QColor(ACCENT_CYAN.red(), ACCENT_CYAN.green(), ACCENT_CYAN.blue(), 150), 1.5))
        painter.drawPath(path)
        self._paint_corner_brackets(painter, area)
        self._paint_emblem(painter, area)
        painter.end()

    @staticmethod
    def _paint_grid(painter: QPainter, area: QRectF) -> None:
        painter.setPen(QPen(QColor(56, 189, 248, 14), 1))
        x = area.left()
        while x < area.right():
            painter.drawLine(int(x), int(area.top()), int(x), int(area.bottom()))
            x += GRID_SPACING_PX
        y = area.top()
        while y < area.bottom():
            painter.drawLine(int(area.left()), int(y), int(area.right()), int(y))
            y += GRID_SPACING_PX

    @staticmethod
    def _paint_corner_brackets(painter: QPainter, area: QRectF) -> None:
        length = max(12.0, min(area.width(), area.height()) * 0.06)
        inset = 10.0
        painter.setPen(QPen(ACCENT_CYAN, 2.5))
        left, top, right, bottom = area.left() + inset, area.top() + inset, area.right() - inset, area.bottom() - inset
        for x, y, dx, dy in ((left, top, 1, 1), (right, top, -1, 1), (left, bottom, 1, -1), (right, bottom, -1, -1)):
            painter.drawLine(int(x), int(y), int(x + dx * length), int(y))
            painter.drawLine(int(x), int(y), int(x), int(y + dy * length))

    @staticmethod
    def _paint_emblem(painter: QPainter, area: QRectF) -> None:
        emblem_size = max(28.0, min(96.0, min(area.width(), area.height()) * 0.16))
        center_x = area.center().x()
        center_y = area.center().y() - emblem_size * 0.35

        shield = QPainterPath()
        half = emblem_size / 2
        shield.moveTo(center_x, center_y - half)
        shield.lineTo(center_x + half * 0.85, center_y - half * 0.6)
        shield.lineTo(center_x + half * 0.75, center_y + half * 0.25)
        shield.quadTo(center_x + half * 0.45, center_y + half * 0.8, center_x, center_y + half)
        shield.quadTo(center_x - half * 0.45, center_y + half * 0.8, center_x - half * 0.75, center_y + half * 0.25)
        shield.lineTo(center_x - half * 0.85, center_y - half * 0.6)
        shield.closeSubpath()
        painter.fillPath(shield, QColor(56, 189, 248, 40))
        painter.setPen(QPen(ACCENT_CYAN, 2.2))
        painter.drawPath(shield)

        eye_width = half * 0.9
        eye_rect = QRectF(center_x - eye_width / 2, center_y - half * 0.18, eye_width, half * 0.42)
        painter.drawEllipse(eye_rect)
        painter.drawLine(int(eye_rect.left()), int(eye_rect.bottom() + 3), int(eye_rect.right()), int(eye_rect.top() - 3))

        if area.height() < emblem_size * 2.2 or area.width() < 220:
            return
        title_font = QFont("Segoe UI", 12, QFont.Weight.Bold)
        title_font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 3.0)
        painter.setFont(title_font)
        painter.setPen(QColor(226, 232, 240))
        title_rect = QRectF(area.left(), center_y + half + 12, area.width(), 26)
        painter.drawText(title_rect, Qt.AlignmentFlag.AlignCenter, "PRIVACY SHIELD")

        subtitle_font = QFont("Segoe UI", 9)
        painter.setFont(subtitle_font)
        painter.setPen(QColor(148, 163, 184))
        subtitle_rect = QRectF(area.left(), title_rect.bottom() + 2, area.width(), 20)
        painter.drawText(subtitle_rect, Qt.AlignmentFlag.AlignCenter, "Content hidden - someone else is looking at your screen")


class HudPill(QWidget):
    """Small rounded status pill in a screen corner (shoulder-surf warning, grace countdown, toggles)."""

    def __init__(self, position: str) -> None:
        super().__init__(None, OVERLAY_FLAGS)
        self.setWindowTitle(HUD_WINDOW_TITLE)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._position = position
        self._text = ""
        self._level = "info"
        self._font = QFont("Segoe UI", 10, QFont.Weight.DemiBold)
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self.dismiss)
        self._fade = QPropertyAnimation(self, b"windowOpacity", self)
        self._fade.setDuration(HUD_FADE_MS)
        self._fade.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._fade.finished.connect(self._on_fade_finished)

    def set_position(self, position: str) -> None:
        self._position = position
        if self.isVisible():
            self._reposition()

    def show_message(self, text: str, level: str, timeout_ms: int) -> None:
        self._text = text
        self._level = level if level in HUD_LEVEL_COLORS else "info"
        metrics = QFontMetrics(self._font)
        self.resize(metrics.horizontalAdvance(text) + 62, HUD_HEIGHT_PX)
        self._reposition()
        self.update()
        if not self.isVisible() or self._fade.endValue() == 0.0:
            self._fade_to(HUD_OPACITY, start_hidden=not self.isVisible())
        if timeout_ms > 0:
            self._hide_timer.start(timeout_ms)
        else:
            self._hide_timer.stop()

    @Slot()
    def dismiss(self) -> None:
        self._hide_timer.stop()
        if self.isVisible():
            self._fade_to(0.0, start_hidden=False)

    def hide_now(self) -> None:
        self._hide_timer.stop()
        self._fade.stop()
        self.hide()

    def _fade_to(self, target: float, start_hidden: bool) -> None:
        self._fade.stop()
        if start_hidden:
            self.setWindowOpacity(0.0)
            self.show()
            hwnd = int(self.winId())
            win_utils.make_window_click_through(hwnd)
            win_utils.force_topmost(hwnd)
        self._fade.setStartValue(self.windowOpacity())
        self._fade.setEndValue(target)
        self._fade.start()

    @Slot()
    def _on_fade_finished(self) -> None:
        if self._fade.endValue() == 0.0:
            self.hide()

    def _reposition(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        available = screen.availableGeometry()
        width, height = self.width(), self.height()
        positions = {
            "top-right": (available.right() - width - HUD_MARGIN_PX, available.top() + HUD_MARGIN_PX),
            "top-left": (available.left() + HUD_MARGIN_PX, available.top() + HUD_MARGIN_PX),
            "top-center": (available.center().x() - width // 2, available.top() + HUD_MARGIN_PX),
            "bottom-right": (available.right() - width - HUD_MARGIN_PX, available.bottom() - height - HUD_MARGIN_PX),
            "bottom-left": (available.left() + HUD_MARGIN_PX, available.bottom() - height - HUD_MARGIN_PX),
        }
        x, y = positions.get(self._position, positions["top-right"])
        self.move(x, y)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        area = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        radius = area.height() / 2
        accent = HUD_LEVEL_COLORS[self._level]

        pill = QPainterPath()
        pill.addRoundedRect(area, radius, radius)
        painter.fillPath(pill, QColor(10, 14, 22, 235))
        painter.setPen(QPen(QColor(accent.red(), accent.green(), accent.blue(), 170), 1.4))
        painter.drawPath(pill)

        dot_center = QPoint(int(area.left() + 22), int(area.center().y()))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(accent.red(), accent.green(), accent.blue(), 60))
        painter.drawEllipse(dot_center, 9, 9)
        painter.setBrush(accent)
        painter.drawEllipse(dot_center, 5, 5)

        painter.setFont(self._font)
        painter.setPen(QColor(241, 245, 249))
        text_rect = QRectF(area.left() + 40, area.top(), area.width() - 52, area.height())
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self._text)
        painter.end()


class PrivacyCurtain(QWidget):
    """Opaque full-screen 'away' curtain for one monitor. It is NOT click-through: it swallows mouse clicks."""

    def __init__(self) -> None:
        super().__init__(None, CURTAIN_FLAGS)
        self.setWindowTitle(CURTAIN_WINDOW_TITLE)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setCursor(Qt.CursorShape.BlankCursor)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        area = QRectF(self.rect())
        gradient = QLinearGradient(area.topLeft(), area.bottomRight())
        gradient.setColorAt(0.0, QColor(5, 8, 14))
        gradient.setColorAt(1.0, QColor(12, 18, 32))
        painter.fillRect(area, gradient)
        painter.drawTiledPixmap(area.toRect(), _get_noise_pixmap())
        ShieldWindow._paint_grid(painter, area)

        center_x = area.center().x()
        top = area.center().y() - 150

        clock_font = QFont("Segoe UI Light", 64)
        painter.setFont(clock_font)
        painter.setPen(QColor(226, 232, 240))
        painter.drawText(QRectF(area.left(), top, area.width(), 90), Qt.AlignmentFlag.AlignCenter,
                         QDateTime.currentDateTime().toString("h:mm"))
        date_font = QFont("Segoe UI", 13)
        painter.setFont(date_font)
        painter.setPen(QColor(148, 163, 184))
        painter.drawText(QRectF(area.left(), top + 92, area.width(), 26), Qt.AlignmentFlag.AlignCenter,
                         QDateTime.currentDateTime().toString("dddd, MMMM d"))

        ring_radius = 34
        ring_center = QPoint(int(center_x), int(top + 175))
        painter.setPen(QPen(ACCENT_CYAN, 2.5))
        painter.setBrush(QColor(56, 189, 248, 30))
        painter.drawEllipse(ring_center, ring_radius, ring_radius)
        eye = QRectF(ring_center.x() - 18, ring_center.y() - 8, 36, 16)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(eye)
        painter.setBrush(ACCENT_CYAN)
        painter.drawEllipse(QPoint(ring_center.x(), ring_center.y()), 4, 4)

        title_font = QFont("Segoe UI", 14, QFont.Weight.Bold)
        title_font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 3.0)
        painter.setFont(title_font)
        painter.setPen(QColor(226, 232, 240))
        painter.drawText(QRectF(area.left(), top + 222, area.width(), 30), Qt.AlignmentFlag.AlignCenter, "VISION · AWAY")
        hint_font = QFont("Segoe UI", 11)
        painter.setFont(hint_font)
        painter.setPen(QColor(148, 163, 184))
        painter.drawText(QRectF(area.left(), top + 256, area.width(), 24), Qt.AlignmentFlag.AlignCenter,
                         "Look at the camera to unlock")
        painter.setPen(QColor(100, 116, 139))
        painter.drawText(QRectF(area.left(), top + 282, area.width(), 24), Qt.AlignmentFlag.AlignCenter,
                         "Keyboard or mouse use, an unknown face, or a long absence locks Windows")
        painter.end()


class OverlayManager(QObject):
    """Owns every overlay window. All methods must run on the GUI thread (they are wired as queued slots)."""

    def __init__(self, config: OverlayConfig) -> None:
        super().__init__()
        self._config = config
        self._shields: dict[int, ShieldWindow] = {}
        self._hud = HudPill(config.hud_position)
        self._topmost_timer = QTimer(self)
        self._topmost_timer.setInterval(config.keep_on_top_interval_ms)
        self._topmost_timer.timeout.connect(self._reassert_topmost)
        self._stale_timer = QTimer(self)
        self._stale_timer.setInterval(STALE_CHECK_INTERVAL_MS)
        self._stale_timer.timeout.connect(self._expire_stale_shields)
        self._curtains: list[PrivacyCurtain] = []
        self._curtain_clock = QTimer(self)
        self._curtain_clock.setInterval(CURTAIN_CLOCK_INTERVAL_MS)
        self._curtain_clock.timeout.connect(self._refresh_curtains)

    @property
    def shields_visible(self) -> bool:
        return bool(self._shields)

    @property
    def curtain_visible(self) -> bool:
        return bool(self._curtains)

    @Slot()
    def show_curtain(self) -> None:
        if self._curtains:
            return
        self.clear_shields()
        self._hud.hide_now()
        for screen in QGuiApplication.screens():
            curtain = PrivacyCurtain()
            curtain.setGeometry(screen.geometry())
            curtain.show()
            curtain.raise_()
            win_utils.force_topmost(int(curtain.winId()))
            self._curtains.append(curtain)
        self._curtain_clock.start()
        if not self._topmost_timer.isActive():
            self._topmost_timer.start()
        LOGGER.info("Away curtain shown on %d screen(s)", len(self._curtains))

    @Slot()
    def hide_curtain(self) -> None:
        if not self._curtains:
            return
        for curtain in self._curtains:
            curtain.hide()
            curtain.deleteLater()
        self._curtains.clear()
        self._curtain_clock.stop()
        self._sync_timers()
        LOGGER.info("Away curtain hidden")

    def apply_config(self, config: OverlayConfig) -> None:
        self._config = config
        self._topmost_timer.setInterval(config.keep_on_top_interval_ms)
        self._hud.set_position(config.hud_position)
        for shield in self._shields.values():
            shield.apply_style(config.shield_opacity, config.shield_corner_radius)
        if not config.show_hud:
            self._hud.hide_now()

    @Slot(object)
    def update_shields(self, windows: list[SensitiveWindow]) -> None:
        now = time.monotonic()
        seen: set[int] = set()
        for window in windows:
            geometry = physical_rect_to_logical(window.rect)
            if geometry.width() <= 0 or geometry.height() <= 0:
                continue
            shield = self._shields.get(window.hwnd)
            if shield is None:
                shield = ShieldWindow(self._config.shield_opacity, self._config.shield_corner_radius)
                self._shields[window.hwnd] = shield
            if shield.geometry() != geometry:
                shield.setGeometry(geometry)
            shield.last_refreshed = now
            shield.reveal()
            seen.add(window.hwnd)
        for hwnd in [hwnd for hwnd in self._shields if hwnd not in seen]:
            self._destroy_shield(hwnd)
        self._sync_timers()

    @Slot()
    def clear_shields(self) -> None:
        for hwnd in list(self._shields):
            self._destroy_shield(hwnd)
        self._sync_timers()

    @Slot(str, str, int)
    def show_hud(self, text: str, level: str, timeout_ms: int) -> None:
        if not self._config.show_hud:
            return
        self._hud.show_message(text, level, timeout_ms)

    @Slot()
    def hide_hud(self) -> None:
        self._hud.dismiss()

    def hide_all(self) -> None:
        """Fail-safe restore: remove every shield, the curtain and the HUD immediately."""
        self.clear_shields()
        self.hide_curtain()
        self._hud.hide_now()

    def _destroy_shield(self, hwnd: int) -> None:
        shield = self._shields.pop(hwnd, None)
        if shield is None:
            return
        shield.hide()
        shield.deleteLater()

    def _sync_timers(self) -> None:
        if self._curtains and not self._topmost_timer.isActive():
            self._topmost_timer.start()
        if self._shields:
            if not self._topmost_timer.isActive():
                self._topmost_timer.start()
            if not self._stale_timer.isActive():
                self._stale_timer.start()
            return
        if not self._curtains:
            self._topmost_timer.stop()
        self._stale_timer.stop()

    @Slot()
    def _reassert_topmost(self) -> None:
        for shield in self._shields.values():
            win_utils.force_topmost(int(shield.winId()))
        for curtain in self._curtains:
            win_utils.force_topmost(int(curtain.winId()))
        if self._hud.isVisible():
            win_utils.force_topmost(int(self._hud.winId()))

    @Slot()
    def _refresh_curtains(self) -> None:
        for curtain in self._curtains:
            curtain.update()

    @Slot()
    def _expire_stale_shields(self) -> None:
        deadline = time.monotonic() - self._config.shield_stale_timeout_ms / 1000.0
        stale = [hwnd for hwnd, shield in self._shields.items() if shield.last_refreshed < deadline]
        for hwnd in stale:
            LOGGER.info("Shield for hwnd %s expired (no refresh)", hwnd)
            self._destroy_shield(hwnd)
        if stale:
            self._sync_timers()
