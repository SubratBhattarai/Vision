"""VISION vision engine: the background state machine that owns the webcam.

States
    ACTIVE         ~2 FPS. Authorized face verified by cosine similarity, faces counted.
    SHOULDER_SURF  Authorized face + extra face(s) for > shoulder_surf_delay_seconds -> shields up.
    GRACE_PERIOD   Authorized face missing. ~10 FPS. Media paused at 2 s, resumed on return.
    SOFT_LOCKED    (lock_mode "smart") Grace expired: full-screen curtain + keyboard blocked.
                   Your face -> instant unlock, no password. Keyboard/mouse use, an unknown
                   face, or soft_lock_max_seconds -> escalate to a real Windows lock.
    LOCKED         Windows lock (or panic). LockWorkStation, camera released, wait for unlock.
    DISABLED / NOT_ENROLLED / ERROR / STARTING are idle states that never auto-lock.

Fail-safes: no lock while the camera is unavailable, a cooldown after every unlock, and
automatic pause after repeated locks without ever recognising you (lighting change, bad
enrollment), so a bug can't trap you in a lock loop.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, replace
from enum import Enum
from typing import Optional

import cv2
import numpy as np

from core import win_utils
from core.app_signals import EngineSignals
from core.camera import CameraStream
from core.config_loader import EMBEDDING_PATH, VisionConfig
from core.face_backend import FaceBackend, FaceBackendError, IdentityMatcher
from core.input_guard import InputGuard
from core.liveness import LivenessChecker
from core.session_monitor import SessionMonitor

LOGGER = logging.getLogger("vision.engine")

LOCK_CONFIRM_TIMEOUT_SECONDS = 6.0
LOCK_POLL_SECONDS = 0.2
UNLOCK_POLL_SECONDS = 1.0
NOT_ENROLLED_POLL_SECONDS = 5.0
CAMERA_RETRY_MAX_SECONDS = 15.0
MAX_CONSECUTIVE_READ_FAILURES = 5
LOW_FPS_FLUSH_THRESHOLD = 5.0
LOW_FPS_FLUSH_GRABS = 2
MOTION_FRAME_SIZE = (160, 120)
MOTION_PIXEL_THRESHOLD = 8.0
HUD_PERSISTENT = 0
HUD_SHORT_MS = 2500


class EngineState(str, Enum):
    STARTING = "STARTING"
    DISABLED = "DISABLED"
    NOT_ENROLLED = "NOT_ENROLLED"
    ERROR = "ERROR"
    ACTIVE = "ACTIVE"
    SHOULDER_SURF = "SHOULDER_SURF"
    GRACE_PERIOD = "GRACE_PERIOD"
    SOFT_LOCKED = "SOFT_LOCKED"
    LOCKED = "LOCKED"


MONITORING_STATES = {EngineState.ACTIVE, EngineState.SHOULDER_SURF, EngineState.GRACE_PERIOD, EngineState.SOFT_LOCKED}


@dataclass(frozen=True)
class FrameObservation:
    authorized: bool
    best_similarity: float
    total_faces: int
    stranger_faces: int
    authorized_bbox: Optional[tuple[int, int, int, int]]


class VisionEngine(threading.Thread):
    def __init__(
        self, config: VisionConfig, signals: EngineSignals, session_monitor: SessionMonitor, input_guard: InputGuard
    ) -> None:
        super().__init__(name="VisionEngine", daemon=True)
        self._config = config
        self._signals = signals
        self._session = session_monitor
        self._input_guard = input_guard
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._enabled = threading.Event()
        self._panic_event = threading.Event()
        self._reload_identity_event = threading.Event()
        if config.start_enabled:
            self._enabled.set()

        self._backend = FaceBackend(config.execution_provider, config.detection_size, config.min_detection_score)
        self._liveness = LivenessChecker(config.liveness)
        self._camera: Optional[CameraStream] = None
        self._matcher: Optional[IdentityMatcher] = None

        self._state = EngineState.STARTING
        self._state_detail = ""
        self._camera_failures = 0
        self._read_failures = 0
        self._miss_streak = 0
        self._surf_since: Optional[float] = None
        self._stranger_gone_since: Optional[float] = None
        self._grace_started_at: Optional[float] = None
        self._media_pause_attempted = False
        self._media_paused_by_us = False
        self._shields_active = False
        self._last_shield_count: Optional[int] = None
        self._last_hud_second: Optional[int] = None
        self._live_verified = False
        self._last_live_check_at = 0.0
        self._lock_allowed_after = time.monotonic() + config.arming_delay_seconds
        self._auto_locks_without_recognition = 0
        self._motion_events_while_locked = 0
        self._soft_started_at: Optional[float] = None
        self._soft_stranger_since: Optional[float] = None
        self._soft_input_at: Optional[float] = None

    # ------------------------------------------------------------------ public API (any thread)

    @property
    def state(self) -> EngineState:
        return self._state

    def is_enabled(self) -> bool:
        return self._enabled.is_set()

    def set_enabled(self, enabled: bool) -> None:
        if enabled:
            self._lock_allowed_after = time.monotonic() + self._config.arming_delay_seconds
            self._enabled.set()
        else:
            self._enabled.clear()
        self._wake_event.set()

    def request_panic_lock(self) -> None:
        self._panic_event.set()
        self._wake_event.set()

    def reload_identity(self) -> None:
        self._reload_identity_event.set()
        self._wake_event.set()

    def update_config(self, config: VisionConfig) -> None:
        self._config = config
        self._liveness.update_config(config.liveness)
        self._wake_event.set()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout)
            if self.is_alive():
                LOGGER.warning("Vision engine did not stop within %.1fs", timeout)

    # ------------------------------------------------------------------ thread body

    def run(self) -> None:
        win_utils.ensure_com_initialized()
        try:
            if self._load_models():
                self._load_identity()
                self._main_loop()
        except Exception:
            LOGGER.exception("Vision engine crashed")
            self._set_state(EngineState.ERROR, "Engine crashed - see logs. Auto-lock is OFF.")
        finally:
            self._exit_soft_lock()
            self._release_camera()
            self._clear_shields()
            self._liveness.close()
            LOGGER.info("Vision engine stopped")

    def _main_loop(self) -> None:
        while not self._stop_event.is_set():
            if self._panic_event.is_set():
                self._panic_event.clear()
                self._handle_locked_standby("Panic lock", lock_requested_by_engine=False)
                continue
            if self._reload_identity_event.is_set():
                self._reload_identity_event.clear()
                self._load_identity()
            if not self._enabled.is_set():
                self._idle_disabled()
                continue
            if self._matcher is None:
                self._idle_not_enrolled()
                continue
            if self._session.is_locked():
                self._handle_locked_standby("Windows session locked", lock_requested_by_engine=False)
                continue
            if not self._ensure_camera():
                continue
            self._run_monitoring_tick()

    def _load_models(self) -> bool:
        self._set_state(EngineState.STARTING, "Loading face models...")
        try:
            provider = self._backend.load()
        except FaceBackendError as error:
            LOGGER.error("%s", error)
            self._set_state(EngineState.ERROR, "Face models failed to load - see logs")
            self._signals.notification.emit("VISION error", str(error)[:240])
            return False
        if self._config.enable_liveness_blink_check and not self._liveness.load():
            self._signals.notification.emit("VISION", "Liveness check unavailable (MediaPipe failed). Running without it.")
        LOGGER.info("Inference running on %s", provider)
        return True

    def _load_identity(self) -> None:
        self._matcher = IdentityMatcher.load_from_disk(self._config.match_mode)
        if self._matcher is None:
            LOGGER.warning("No enrollment found at %s", EMBEDDING_PATH)

    # ------------------------------------------------------------------ idle states

    def _idle_disabled(self) -> None:
        self._release_camera()
        self._reset_tracking()
        self._set_state(EngineState.DISABLED, "Monitoring off - camera released")
        self._wait_for_wake(None)

    def _idle_not_enrolled(self) -> None:
        self._release_camera()
        self._reset_tracking()
        self._set_state(EngineState.NOT_ENROLLED, "Run enrollment (tray menu or enroll.bat)")
        self._wait_for_wake(NOT_ENROLLED_POLL_SECONDS)
        if EMBEDDING_PATH.exists():
            self._load_identity()

    def _ensure_camera(self) -> bool:
        if self._camera is not None and self._camera.is_open:
            return True
        config = self._config
        self._camera = CameraStream(config.camera_index, config.camera_backend, config.camera_width, config.camera_height)
        if self._camera.open():
            self._camera_failures = 0
            self._read_failures = 0
            if self._state not in MONITORING_STATES:
                self._set_state(EngineState.ACTIVE, "Monitoring")
            return True
        self._camera = None
        self._camera_failures += 1
        self._clear_shields()
        self._set_state(EngineState.ERROR, f"Camera {config.camera_index} unavailable - retrying (auto-lock paused)")
        self._wait_for_wake(min(CAMERA_RETRY_MAX_SECONDS, 2.0 * self._camera_failures))
        return False

    # ------------------------------------------------------------------ monitoring

    def _run_monitoring_tick(self) -> None:
        tick_started = time.monotonic()
        fps = self._current_fps()
        flush = LOW_FPS_FLUSH_GRABS if fps <= LOW_FPS_FLUSH_THRESHOLD else 0
        frame = self._camera.read_latest(flush_grabs=flush) if self._camera else None
        if frame is None:
            self._handle_read_failure()
            return
        self._read_failures = 0

        observation = self._analyze_frame(frame)
        observation = self._apply_liveness(observation)
        self._advance_state_machine(observation)

        elapsed = time.monotonic() - tick_started
        self._wait_for_wake(max(0.0, 1.0 / self._current_fps() - elapsed))

    def _handle_read_failure(self) -> None:
        self._read_failures += 1
        if self._read_failures >= MAX_CONSECUTIVE_READ_FAILURES:
            LOGGER.warning("Camera stopped delivering frames - reopening")
            self._release_camera()
            self._read_failures = 0
        self._wait_for_wake(0.5)

    def _current_fps(self) -> float:
        config = self._config
        if self._state == EngineState.GRACE_PERIOD:
            return config.grace_fps
        if self._state in (EngineState.SHOULDER_SURF, EngineState.SOFT_LOCKED) or self._surf_since is not None:
            return config.alert_fps
        return config.active_fps

    def _analyze_frame(self, frame: np.ndarray) -> FrameObservation:
        config = self._config
        faces = [face for face in self._backend.detect(frame) if face.size >= config.min_face_size_px]
        best_similarity = -1.0
        best_face = None
        for face in faces:
            if face.embedding is None or self._matcher is None:
                continue
            similarity = self._matcher.similarity(face.embedding)
            if similarity > best_similarity:
                best_similarity, best_face = similarity, face
        authorized = best_face is not None and best_similarity >= config.similarity_threshold
        total_faces = len(faces)
        stranger_faces = total_faces - (1 if authorized else 0)
        LOGGER.debug("faces=%d best_sim=%.3f authorized=%s", total_faces, best_similarity, authorized)
        return FrameObservation(
            authorized=authorized,
            best_similarity=best_similarity,
            total_faces=total_faces,
            stranger_faces=stranger_faces,
            authorized_bbox=best_face.bbox if authorized and best_face else None,
        )

    def _apply_liveness(self, observation: FrameObservation) -> FrameObservation:
        config = self._config
        if not config.enable_liveness_blink_check or not observation.authorized:
            return observation
        if not self._liveness.available and not self._liveness.load():
            return observation
        now = time.monotonic()
        recheck_interval = config.liveness.recheck_interval_seconds
        recheck_due = recheck_interval > 0 and now - self._last_live_check_at >= recheck_interval
        if self._live_verified and not recheck_due:
            return observation

        self._signals.hud_message.emit("Liveness check - please blink", "info", HUD_PERSISTENT)
        result = self._liveness.verify(
            read_frame=lambda: self._camera.read_latest() if self._camera else None,
            initial_bbox=observation.authorized_bbox,
            should_abort=lambda: self._stop_event.is_set() or self._panic_event.is_set() or not self._enabled.is_set(),
        )
        self._last_live_check_at = time.monotonic()
        LOGGER.info("Liveness: passed=%s (%s, frames=%d, micro=%.4f)", result.passed, result.reason, result.frames_analyzed, result.micro_movement_score)
        if result.passed:
            self._live_verified = True
            self._signals.hud_message.emit("Liveness confirmed", "ok", HUD_SHORT_MS)
            return observation
        self._live_verified = False
        self._signals.hud_message.emit("Liveness failed - treating face as unverified", "danger", HUD_SHORT_MS)
        return replace(observation, authorized=False, stranger_faces=observation.total_faces, authorized_bbox=None)

    def _advance_state_machine(self, observation: FrameObservation) -> None:
        now = time.monotonic()
        if self._state not in MONITORING_STATES:
            self._set_state(EngineState.ACTIVE, "Monitoring")
        if observation.authorized:
            self._miss_streak = 0
            self._auto_locks_without_recognition = 0
            self._lock_allowed_after = 0.0
        else:
            self._miss_streak += 1
        absence_confirmed = not observation.authorized and self._miss_streak >= self._config.absence_confirm_frames

        if self._state == EngineState.SOFT_LOCKED:
            self._tick_soft_lock(observation, now)
            return
        if self._state == EngineState.GRACE_PERIOD:
            self._tick_grace(observation, now)
            return
        if absence_confirmed:
            self._enter_grace(observation, now)
            return
        if self._state == EngineState.SHOULDER_SURF:
            self._tick_shoulder_surf(observation, now)
            return
        self._tick_active(observation, now)

    def _tick_active(self, observation: FrameObservation, now: float) -> None:
        if observation.authorized and observation.stranger_faces > 0:
            if self._surf_since is None:
                self._surf_since = now
                return
            if now - self._surf_since >= self._config.shoulder_surf_delay_seconds:
                self._enter_shoulder_surf(observation)
            return
        self._surf_since = None

    def _enter_shoulder_surf(self, observation: FrameObservation) -> None:
        self._stranger_gone_since = None
        self._set_state(EngineState.SHOULDER_SURF, f"{observation.stranger_faces} extra face(s) watching")
        LOGGER.warning("Shoulder surfing detected (%d extra face(s))", observation.stranger_faces)
        self._refresh_shields()

    def _tick_shoulder_surf(self, observation: FrameObservation, now: float) -> None:
        if observation.stranger_faces > 0:
            self._stranger_gone_since = None
            self._refresh_shields()
            return
        if self._stranger_gone_since is None:
            self._stranger_gone_since = now
        if now - self._stranger_gone_since < self._config.shield_hide_delay_seconds:
            self._refresh_shields()
            return
        self._clear_shields()
        self._surf_since = None
        self._stranger_gone_since = None
        self._signals.hud_message.emit("All clear", "ok", HUD_SHORT_MS)
        self._set_state(EngineState.ACTIVE, "Secondary face left")

    def _enter_grace(self, observation: FrameObservation, now: float) -> None:
        self._grace_started_at = now
        self._media_pause_attempted = False
        self._media_paused_by_us = False
        self._live_verified = False
        self._surf_since = None
        self._last_hud_second = None
        self._set_state(EngineState.GRACE_PERIOD, "Authorized face not visible")
        if self._config.shield_during_grace and observation.total_faces > 0:
            self._refresh_shields()
        self._update_grace_hud(now)

    def _tick_grace(self, observation: FrameObservation, now: float) -> None:
        config = self._config
        if observation.authorized:
            self._exit_grace(observation, now)
            return
        elapsed = now - (self._grace_started_at or now)
        if config.pause_media_on_grace and not self._media_pause_attempted and elapsed >= config.media_pause_after_seconds:
            self._pause_media()
        if config.shield_during_grace and observation.total_faces > 0:
            self._refresh_shields()
        if elapsed < config.absence_grace_seconds:
            self._update_grace_hud(now)
            return
        if now < self._lock_allowed_after:
            remaining = int(self._lock_allowed_after - now) + 1
            self._emit_hud_once(f"Not recognized - lock held {remaining}s (safety window)", "warning", -remaining)
            return
        if config.lock_mode == "smart":
            self._enter_soft_lock(now)
            return
        self._perform_auto_lock("Away timeout")

    def _exit_grace(self, observation: FrameObservation, now: float) -> None:
        self._resume_media_if_paused()
        self._grace_started_at = None
        self._last_hud_second = None
        if observation.stranger_faces > 0 and self._shields_active:
            self._stranger_gone_since = None
            self._set_state(EngineState.SHOULDER_SURF, f"{observation.stranger_faces} extra face(s) watching")
            self._refresh_shields()
            return
        self._clear_shields()
        self._surf_since = now if observation.stranger_faces > 0 else None
        self._signals.hud_message.emit("Welcome back", "ok", HUD_SHORT_MS)
        self._set_state(EngineState.ACTIVE, "Authorized face returned")

    def _update_grace_hud(self, now: float) -> None:
        if self._grace_started_at is None:
            return
        remaining = max(0, int(self._config.absence_grace_seconds - (now - self._grace_started_at)) + 1)
        action = "screen locks" if self._config.lock_mode == "smart" else "locking"
        self._emit_hud_once(f"You're away - {action} in {remaining}s", "danger", remaining)

    def _emit_hud_once(self, text: str, level: str, second_key: int) -> None:
        if self._last_hud_second == second_key:
            return
        self._last_hud_second = second_key
        self._signals.hud_message.emit(text, level, HUD_PERSISTENT)

    # ------------------------------------------------------------------ media

    def _pause_media(self) -> None:
        self._media_pause_attempted = True
        if self._config.media_pause_requires_audio and win_utils.is_audio_playing() is False:
            LOGGER.debug("No audio playing - media key not sent")
            return
        if win_utils.send_media_play_pause():
            self._media_paused_by_us = True
            LOGGER.info("Media paused (grace period)")

    def _resume_media_if_paused(self) -> None:
        if not self._media_paused_by_us:
            return
        self._media_paused_by_us = False
        if win_utils.send_media_play_pause():
            LOGGER.info("Media resumed")

    # ------------------------------------------------------------------ shields

    def _refresh_shields(self) -> None:
        config = self._config
        windows = win_utils.enumerate_sensitive_windows(config.sensitive_window_keywords, config.sensitive_process_names)
        self._signals.shields_updated.emit(windows)
        self._shields_active = True
        if self._last_shield_count == len(windows):
            return
        self._last_shield_count = len(windows)
        message = (
            f"Shoulder surfer detected - {len(windows)} window(s) shielded"
            if windows
            else "Someone else is looking at your screen"
        )
        self._signals.hud_message.emit(message, "warning", HUD_PERSISTENT)

    def _clear_shields(self) -> None:
        if not self._shields_active:
            return
        self._shields_active = False
        self._last_shield_count = None
        self._signals.shields_cleared.emit()
        self._signals.hud_cleared.emit()

    # ------------------------------------------------------------------ smart soft-lock

    def _enter_soft_lock(self, now: float) -> None:
        self._clear_shields()
        self._signals.hud_cleared.emit()
        self._soft_started_at = now
        self._soft_stranger_since = None
        self._soft_input_at = None
        self._input_guard.arm(block_keyboard=True)
        self._signals.curtain_shown.emit()
        self._set_state(EngineState.SOFT_LOCKED, "Look at the camera to unlock")
        LOGGER.warning("Soft lock engaged (face unlock armed)")

    def _tick_soft_lock(self, observation: FrameObservation, now: float) -> None:
        config = self._config
        if self._soft_input_at is None and self._input_guard.input_detected():
            self._soft_input_at = now
            LOGGER.warning("Keyboard/mouse input while soft-locked")
        if observation.authorized:
            self._exit_soft_lock()
            self._resume_media_if_paused()
            self._grace_started_at = None
            self._signals.hud_message.emit("Welcome back - unlocked by face", "ok", HUD_SHORT_MS)
            self._set_state(EngineState.ACTIVE, "Unlocked by face")
            return
        if self._soft_input_at is not None and now - self._soft_input_at >= config.soft_lock_input_grace_seconds:
            self._escalate_soft_lock("Keyboard/mouse used while you were away")
            return
        if observation.stranger_faces > 0:
            if self._soft_stranger_since is None:
                self._soft_stranger_since = now
            if now - self._soft_stranger_since >= config.soft_lock_stranger_seconds:
                self._escalate_soft_lock("Unrecognized face at the screen")
                return
        else:
            self._soft_stranger_since = None
        started = self._soft_started_at or now
        if config.soft_lock_max_seconds > 0 and now - started >= config.soft_lock_max_seconds:
            self._escalate_soft_lock("Away longer than soft_lock_max_seconds")

    def _escalate_soft_lock(self, reason: str) -> None:
        LOGGER.warning("Soft lock -> Windows lock: %s", reason)
        self._exit_soft_lock()
        self._perform_auto_lock(reason)

    def _exit_soft_lock(self) -> None:
        if self._soft_started_at is None and not self._input_guard.armed:
            return
        self._soft_started_at = None
        self._soft_stranger_since = None
        self._soft_input_at = None
        self._input_guard.disarm()
        self._signals.curtain_hidden.emit()

    # ------------------------------------------------------------------ locking

    def _perform_auto_lock(self, reason: str) -> None:
        self._auto_locks_without_recognition += 1
        LOGGER.warning("Locking workstation: %s (#%d without recognition)", reason, self._auto_locks_without_recognition)
        self._clear_shields()
        self._signals.hud_cleared.emit()
        if not win_utils.lock_workstation():
            self._enabled.clear()
            self._set_state(EngineState.ERROR, "LockWorkStation failed - monitoring paused")
            self._signals.notification.emit("VISION", "Windows refused to lock (policy?). Monitoring paused.")
            return
        self._media_paused_by_us = False
        self._handle_locked_standby(reason, lock_requested_by_engine=True)

    def _handle_locked_standby(self, reason: str, lock_requested_by_engine: bool) -> None:
        config = self._config
        self._exit_soft_lock()
        self._set_state(EngineState.LOCKED, reason)
        self._clear_shields()
        self._signals.hud_cleared.emit()
        self._grace_started_at = None
        self._surf_since = None
        self._live_verified = False
        self._motion_events_while_locked = 0
        if config.locked_camera_mode == "release" or not self._enabled.is_set():
            self._release_camera()

        if not self._wait_until_session_locked():
            LOGGER.warning("Session never reported LOCKED after: %s", reason)
            if lock_requested_by_engine:
                self._enabled.clear()
                self._signals.notification.emit("VISION", "Windows did not lock. Monitoring paused to avoid a loop.")
            return
        if not self._wait_until_session_unlocked():
            return

        self._release_camera_if_motion_mode()
        self._lock_allowed_after = time.monotonic() + config.post_unlock_cooldown_seconds
        self._miss_streak = 0
        if self._motion_events_while_locked:
            self._signals.notification.emit("VISION", f"Motion detected {self._motion_events_while_locked} time(s) while locked.")
        limit = config.max_auto_locks_without_recognition
        if limit > 0 and self._auto_locks_without_recognition >= limit:
            self._auto_locks_without_recognition = 0
            self._enabled.clear()
            message = (
                f"Locked {limit} times without recognizing you, so monitoring was paused. "
                f"Re-run enrollment or lower similarity_threshold, then press {config.hotkeys.toggle}."
            )
            LOGGER.warning(message)
            self._signals.auto_disabled.emit(message)
            return
        if self._enabled.is_set():
            self._set_state(EngineState.ACTIVE, "Unlocked - monitoring resumed")

    def _wait_until_session_locked(self) -> bool:
        deadline = time.monotonic() + LOCK_CONFIRM_TIMEOUT_SECONDS
        while not self._stop_event.is_set():
            if self._session.is_locked():
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(LOCK_POLL_SECONDS)
        return False

    def _wait_until_session_unlocked(self) -> bool:
        motion_mode = self._config.locked_camera_mode == "motion" and self._enabled.is_set()
        previous_gray: Optional[np.ndarray] = None
        while not self._stop_event.is_set():
            self._panic_event.clear()
            if not self._session.is_locked():
                return True
            wait_seconds = UNLOCK_POLL_SECONDS
            if motion_mode:
                previous_gray = self._poll_motion_while_locked(previous_gray)
                wait_seconds = 1.0 / self._config.locked_motion_fps
            self._session.wait_for_change(wait_seconds)
        return False

    def _poll_motion_while_locked(self, previous_gray: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if not self._ensure_camera_quiet():
            return previous_gray
        frame = self._camera.read_latest(flush_grabs=1) if self._camera else None
        if frame is None:
            return previous_gray
        gray = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(frame, MOTION_FRAME_SIZE), cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if previous_gray is not None and float(cv2.absdiff(gray, previous_gray).mean()) > MOTION_PIXEL_THRESHOLD:
            self._motion_events_while_locked += 1
            LOGGER.info("Motion detected at locked workstation")
        return gray

    def _ensure_camera_quiet(self) -> bool:
        if self._camera is not None and self._camera.is_open:
            return True
        config = self._config
        self._camera = CameraStream(config.camera_index, config.camera_backend, 320, 240)
        if self._camera.open():
            return True
        self._camera = None
        return False

    def _release_camera_if_motion_mode(self) -> None:
        if self._config.locked_camera_mode == "motion":
            self._release_camera()

    # ------------------------------------------------------------------ helpers

    def _release_camera(self) -> None:
        camera = self._camera
        self._camera = None
        if camera is not None:
            camera.release()

    def _reset_tracking(self) -> None:
        self._exit_soft_lock()
        self._resume_media_if_paused()
        self._clear_shields()
        self._miss_streak = 0
        self._surf_since = None
        self._stranger_gone_since = None
        self._grace_started_at = None
        self._live_verified = False
        self._last_hud_second = None

    def _wait_for_wake(self, timeout: Optional[float]) -> None:
        self._wake_event.wait(timeout)
        self._wake_event.clear()

    def _set_state(self, state: EngineState, detail: str) -> None:
        if state == self._state and detail == self._state_detail:
            return
        self._state = state
        self._state_detail = detail
        LOGGER.info("State -> %s (%s)", state.value, detail)
        self._signals.state_changed.emit(state.value, detail)
