"""Configuration loading, validation and project paths for VISION.

The config file is never trusted blindly: every value is coerced and clamped to a
safe range, and a broken JSON file falls back to defaults instead of crashing.
"""
from __future__ import annotations

import copy
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("vision.config")

APP_NAME = "VISION"
APP_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = APP_DIR / "data"
MODELS_DIR = DATA_DIR / "models"
LOGS_DIR = DATA_DIR / "logs"
CONFIG_PATH = APP_DIR / "config.json"
EMBEDDING_PATH = DATA_DIR / "authorized_embedding.npy"
EMBEDDING_SAMPLES_PATH = DATA_DIR / "authorized_embedding_samples.npy"
EMBEDDING_BACKUP_PATH = DATA_DIR / "authorized_embedding.backup.npy"
ENROLLMENT_META_PATH = DATA_DIR / "enrollment_meta.json"
PID_PATH = DATA_DIR / "vision.pid"
KILL_REQUEST_PATH = DATA_DIR / "kill.request"

INSIGHTFACE_MODEL_NAME = "buffalo_sc"
INSIGHTFACE_MODEL_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip"
SINGLE_INSTANCE_MUTEX = "Local\\VISION_SingleInstance_Mutex"

MATCH_MODES = ("mean", "best_of_samples")
CAMERA_BACKENDS = ("dshow", "msmf", "any")
EXECUTION_PROVIDERS = ("auto", "cuda", "directml", "cpu")
LOCKED_CAMERA_MODES = ("release", "motion")
HUD_POSITIONS = ("top-right", "top-left", "top-center", "bottom-right", "bottom-left")
LOG_LEVELS = ("debug", "info", "warning", "error")
LOCK_MODES = ("smart", "windows")

DEFAULT_CONFIG: dict[str, Any] = {
    "similarity_threshold": 0.42,
    "match_mode": "mean",
    "absence_grace_seconds": 5.0,
    "absence_confirm_frames": 2,
    "media_pause_after_seconds": 2.0,
    "pause_media_on_grace": True,
    "media_pause_requires_audio": True,
    "shoulder_surf_delay_seconds": 1.0,
    "shield_hide_delay_seconds": 1.5,
    "shield_during_grace": True,
    "sensitive_window_keywords": [
        "Terminal", "PowerShell", "Command Prompt", "cmd.exe", "Code", "Visual Studio",
        "Bank", "Private", "InPrivate", "Incognito", "Password", "Bitwarden", "KeePass",
        "1Password", "Outlook", "Gmail", "Mail", "WhatsApp", "Messenger", "Slack", "Teams", "Discord",
    ],
    "sensitive_process_names": [
        "WindowsTerminal.exe", "KeePassXC.exe", "KeePass.exe", "1Password.exe", "Bitwarden.exe",
    ],
    "enable_liveness_blink_check": False,
    "liveness": {
        "window_seconds": 4.0,
        "burst_fps": 15.0,
        "ear_closed_ratio": 0.72,
        "min_closed_frames": 1,
        "accept_micro_movement": False,
        "micro_movement_threshold": 0.006,
        "recheck_interval_seconds": 0.0,
    },
    "active_fps": 2.0,
    "alert_fps": 5.0,
    "grace_fps": 10.0,
    "camera_index": 0,
    "camera_backend": "dshow",
    "camera_width": 640,
    "camera_height": 480,
    "detection_size": 640,
    "min_detection_score": 0.55,
    "min_face_size_px": 48,
    "execution_provider": "auto",
    "arming_delay_seconds": 3.0,
    "post_unlock_cooldown_seconds": 20.0,
    "max_auto_locks_without_recognition": 3,
    "lock_mode": "smart",
    "soft_lock_max_seconds": 120.0,
    "soft_lock_stranger_seconds": 1.5,
    "soft_lock_input_grace_seconds": 1.0,
    "locked_camera_mode": "release",
    "locked_motion_fps": 1.0,
    "start_enabled": True,
    "minimize_on_panic": True,
    "mute_on_panic": True,
    "kill_hard_timeout_seconds": 2.5,
    "log_level": "INFO",
    "hotkeys": {
        "toggle": "ctrl+alt+s",
        "panic_lock": "ctrl+alt+shift+l",
        "emergency_kill": "ctrl+alt+shift+k",
    },
    "overlay": {
        "shield_opacity": 0.95,
        "shield_corner_radius": 10,
        "shield_stale_timeout_ms": 8000,
        "show_hud": True,
        "hud_position": "top-right",
        "keep_on_top_interval_ms": 750,
    },
}


@dataclass(frozen=True)
class HotkeyConfig:
    toggle: str
    panic_lock: str
    emergency_kill: str


@dataclass(frozen=True)
class OverlayConfig:
    shield_opacity: float
    shield_corner_radius: int
    shield_stale_timeout_ms: int
    show_hud: bool
    hud_position: str
    keep_on_top_interval_ms: int


@dataclass(frozen=True)
class LivenessConfig:
    window_seconds: float
    burst_fps: float
    ear_closed_ratio: float
    min_closed_frames: int
    accept_micro_movement: bool
    micro_movement_threshold: float
    recheck_interval_seconds: float


@dataclass(frozen=True)
class VisionConfig:
    similarity_threshold: float
    match_mode: str
    absence_grace_seconds: float
    absence_confirm_frames: int
    media_pause_after_seconds: float
    pause_media_on_grace: bool
    media_pause_requires_audio: bool
    shoulder_surf_delay_seconds: float
    shield_hide_delay_seconds: float
    shield_during_grace: bool
    sensitive_window_keywords: tuple[str, ...]
    sensitive_process_names: tuple[str, ...]
    enable_liveness_blink_check: bool
    liveness: LivenessConfig
    active_fps: float
    alert_fps: float
    grace_fps: float
    camera_index: int
    camera_backend: str
    camera_width: int
    camera_height: int
    detection_size: int
    min_detection_score: float
    min_face_size_px: int
    execution_provider: str
    arming_delay_seconds: float
    post_unlock_cooldown_seconds: float
    max_auto_locks_without_recognition: int
    lock_mode: str
    soft_lock_max_seconds: float
    soft_lock_stranger_seconds: float
    soft_lock_input_grace_seconds: float
    locked_camera_mode: str
    locked_motion_fps: float
    start_enabled: bool
    minimize_on_panic: bool
    mute_on_panic: bool
    kill_hard_timeout_seconds: float
    log_level: str
    hotkeys: HotkeyConfig
    overlay: OverlayConfig


def ensure_data_dirs() -> None:
    for directory in (DATA_DIR, MODELS_DIR, LOGS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def load_config(path: Path = CONFIG_PATH) -> VisionConfig:
    raw = _read_raw_config(path)
    merged = _deep_merge(copy.deepcopy(DEFAULT_CONFIG), raw)
    return _build_config(merged)


def write_default_config(path: Path = CONFIG_PATH) -> None:
    path.write_text(json.dumps(DEFAULT_CONFIG, indent=2), encoding="utf-8")


def update_config_value(key: str, value: Any, path: Path = CONFIG_PATH) -> bool:
    raw = _read_raw_config(path)
    raw[key] = value
    try:
        path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    except OSError as error:
        LOGGER.error("Could not write %s: %s", path, error)
        return False
    return True


def _read_raw_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        LOGGER.info("No config found, writing defaults to %s", path)
        try:
            write_default_config(path)
        except OSError as error:
            LOGGER.error("Could not write default config: %s", error)
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        LOGGER.error("config.json is unreadable (%s); using built-in defaults", error)
        return {}
    if not isinstance(data, dict):
        LOGGER.error("config.json must contain a JSON object; using built-in defaults")
        return {}
    return data


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = _deep_merge(base[key], value)
            continue
        base[key] = value
    return base


def _coerce_float(value: Any, default: float, minimum: float, maximum: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        LOGGER.warning("Invalid number %r in config; using %s", value, default)
        number = float(default)
    return max(minimum, min(maximum, number))


def _coerce_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    return int(round(_coerce_float(value, default, minimum, maximum)))


def _coerce_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return default


def _coerce_choice(value: Any, default: str, choices: tuple[str, ...]) -> str:
    text = str(value).strip().lower()
    if text in choices:
        return text
    LOGGER.warning("Invalid option %r in config (allowed: %s); using %s", value, ", ".join(choices), default)
    return default


def _coerce_string_list(value: Any, default: list[str]) -> tuple[str, ...]:
    if not isinstance(value, list):
        return tuple(default)
    return tuple(str(item).strip() for item in value if str(item).strip())


def _coerce_hotkey(value: Any, default: str) -> str:
    text = str(value).strip().lower()
    return text if text else default


def _build_config(raw: dict[str, Any]) -> VisionConfig:
    defaults = DEFAULT_CONFIG
    liveness_raw = raw["liveness"] if isinstance(raw.get("liveness"), dict) else {}
    liveness_defaults = defaults["liveness"]
    hotkeys_raw = raw["hotkeys"] if isinstance(raw.get("hotkeys"), dict) else {}
    hotkey_defaults = defaults["hotkeys"]
    overlay_raw = raw["overlay"] if isinstance(raw.get("overlay"), dict) else {}
    overlay_defaults = defaults["overlay"]

    liveness = LivenessConfig(
        window_seconds=_coerce_float(liveness_raw.get("window_seconds"), liveness_defaults["window_seconds"], 1.0, 15.0),
        burst_fps=_coerce_float(liveness_raw.get("burst_fps"), liveness_defaults["burst_fps"], 5.0, 30.0),
        ear_closed_ratio=_coerce_float(liveness_raw.get("ear_closed_ratio"), liveness_defaults["ear_closed_ratio"], 0.4, 0.95),
        min_closed_frames=_coerce_int(liveness_raw.get("min_closed_frames"), liveness_defaults["min_closed_frames"], 1, 5),
        accept_micro_movement=_coerce_bool(liveness_raw.get("accept_micro_movement"), liveness_defaults["accept_micro_movement"]),
        micro_movement_threshold=_coerce_float(
            liveness_raw.get("micro_movement_threshold"), liveness_defaults["micro_movement_threshold"], 0.0005, 0.1
        ),
        recheck_interval_seconds=_coerce_float(
            liveness_raw.get("recheck_interval_seconds"), liveness_defaults["recheck_interval_seconds"], 0.0, 86400.0
        ),
    )
    hotkeys = HotkeyConfig(
        toggle=_coerce_hotkey(hotkeys_raw.get("toggle"), hotkey_defaults["toggle"]),
        panic_lock=_coerce_hotkey(hotkeys_raw.get("panic_lock"), hotkey_defaults["panic_lock"]),
        emergency_kill=_coerce_hotkey(hotkeys_raw.get("emergency_kill"), hotkey_defaults["emergency_kill"]),
    )
    overlay = OverlayConfig(
        shield_opacity=_coerce_float(overlay_raw.get("shield_opacity"), overlay_defaults["shield_opacity"], 0.6, 1.0),
        shield_corner_radius=_coerce_int(overlay_raw.get("shield_corner_radius"), overlay_defaults["shield_corner_radius"], 0, 40),
        shield_stale_timeout_ms=_coerce_int(
            overlay_raw.get("shield_stale_timeout_ms"), overlay_defaults["shield_stale_timeout_ms"], 2000, 60000
        ),
        show_hud=_coerce_bool(overlay_raw.get("show_hud"), overlay_defaults["show_hud"]),
        hud_position=_coerce_choice(overlay_raw.get("hud_position"), overlay_defaults["hud_position"], HUD_POSITIONS),
        keep_on_top_interval_ms=_coerce_int(
            overlay_raw.get("keep_on_top_interval_ms"), overlay_defaults["keep_on_top_interval_ms"], 200, 5000
        ),
    )

    return VisionConfig(
        similarity_threshold=_coerce_float(raw.get("similarity_threshold"), defaults["similarity_threshold"], 0.15, 0.95),
        match_mode=_coerce_choice(raw.get("match_mode"), defaults["match_mode"], MATCH_MODES),
        absence_grace_seconds=_coerce_float(raw.get("absence_grace_seconds"), defaults["absence_grace_seconds"], 1.0, 300.0),
        absence_confirm_frames=_coerce_int(raw.get("absence_confirm_frames"), defaults["absence_confirm_frames"], 1, 20),
        media_pause_after_seconds=_coerce_float(
            raw.get("media_pause_after_seconds"), defaults["media_pause_after_seconds"], 0.0, 300.0
        ),
        pause_media_on_grace=_coerce_bool(raw.get("pause_media_on_grace"), defaults["pause_media_on_grace"]),
        media_pause_requires_audio=_coerce_bool(raw.get("media_pause_requires_audio"), defaults["media_pause_requires_audio"]),
        shoulder_surf_delay_seconds=_coerce_float(
            raw.get("shoulder_surf_delay_seconds"), defaults["shoulder_surf_delay_seconds"], 0.0, 60.0
        ),
        shield_hide_delay_seconds=_coerce_float(raw.get("shield_hide_delay_seconds"), defaults["shield_hide_delay_seconds"], 0.0, 60.0),
        shield_during_grace=_coerce_bool(raw.get("shield_during_grace"), defaults["shield_during_grace"]),
        sensitive_window_keywords=_coerce_string_list(raw.get("sensitive_window_keywords"), defaults["sensitive_window_keywords"]),
        sensitive_process_names=_coerce_string_list(raw.get("sensitive_process_names"), defaults["sensitive_process_names"]),
        enable_liveness_blink_check=_coerce_bool(raw.get("enable_liveness_blink_check"), defaults["enable_liveness_blink_check"]),
        liveness=liveness,
        active_fps=_coerce_float(raw.get("active_fps"), defaults["active_fps"], 0.5, 15.0),
        alert_fps=_coerce_float(raw.get("alert_fps"), defaults["alert_fps"], 1.0, 20.0),
        grace_fps=_coerce_float(raw.get("grace_fps"), defaults["grace_fps"], 1.0, 30.0),
        camera_index=_coerce_int(raw.get("camera_index"), defaults["camera_index"], 0, 16),
        camera_backend=_coerce_choice(raw.get("camera_backend"), defaults["camera_backend"], CAMERA_BACKENDS),
        camera_width=_coerce_int(raw.get("camera_width"), defaults["camera_width"], 160, 3840),
        camera_height=_coerce_int(raw.get("camera_height"), defaults["camera_height"], 120, 2160),
        detection_size=_coerce_int(raw.get("detection_size"), defaults["detection_size"], 160, 1280) // 32 * 32,
        min_detection_score=_coerce_float(raw.get("min_detection_score"), defaults["min_detection_score"], 0.2, 0.99),
        min_face_size_px=_coerce_int(raw.get("min_face_size_px"), defaults["min_face_size_px"], 16, 1000),
        execution_provider=_coerce_choice(raw.get("execution_provider"), defaults["execution_provider"], EXECUTION_PROVIDERS),
        arming_delay_seconds=_coerce_float(raw.get("arming_delay_seconds"), defaults["arming_delay_seconds"], 0.0, 120.0),
        post_unlock_cooldown_seconds=_coerce_float(
            raw.get("post_unlock_cooldown_seconds"), defaults["post_unlock_cooldown_seconds"], 0.0, 600.0
        ),
        max_auto_locks_without_recognition=_coerce_int(
            raw.get("max_auto_locks_without_recognition"), defaults["max_auto_locks_without_recognition"], 0, 50
        ),
        lock_mode=_coerce_choice(raw.get("lock_mode"), defaults["lock_mode"], LOCK_MODES),
        soft_lock_max_seconds=_coerce_float(raw.get("soft_lock_max_seconds"), defaults["soft_lock_max_seconds"], 0.0, 3600.0),
        soft_lock_stranger_seconds=_coerce_float(
            raw.get("soft_lock_stranger_seconds"), defaults["soft_lock_stranger_seconds"], 0.0, 30.0
        ),
        soft_lock_input_grace_seconds=_coerce_float(
            raw.get("soft_lock_input_grace_seconds"), defaults["soft_lock_input_grace_seconds"], 0.0, 5.0
        ),
        locked_camera_mode=_coerce_choice(raw.get("locked_camera_mode"), defaults["locked_camera_mode"], LOCKED_CAMERA_MODES),
        locked_motion_fps=_coerce_float(raw.get("locked_motion_fps"), defaults["locked_motion_fps"], 0.2, 5.0),
        start_enabled=_coerce_bool(raw.get("start_enabled"), defaults["start_enabled"]),
        minimize_on_panic=_coerce_bool(raw.get("minimize_on_panic"), defaults["minimize_on_panic"]),
        mute_on_panic=_coerce_bool(raw.get("mute_on_panic"), defaults["mute_on_panic"]),
        kill_hard_timeout_seconds=_coerce_float(raw.get("kill_hard_timeout_seconds"), defaults["kill_hard_timeout_seconds"], 0.5, 15.0),
        log_level=_coerce_choice(raw.get("log_level"), defaults["log_level"].lower(), LOG_LEVELS).upper(),
        hotkeys=hotkeys,
        overlay=overlay,
    )
