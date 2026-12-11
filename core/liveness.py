"""Optional anti-spoofing: MediaPipe Face Mesh Eye-Aspect-Ratio blink + micro-movement check.

A printed photo or a still image on a phone cannot blink. During a short burst
capture (~15 FPS) the checker looks for an open -> closed -> open eye sequence.
Micro-movement (non-rigid landmark motion) can optionally count as a pass too.
A replayed *video* of the user can still pass; see README for limitations.
"""
from __future__ import annotations

import logging
import shutil
import time
import urllib.request
from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np

from core.config_loader import MODELS_DIR, LivenessConfig

LOGGER = logging.getLogger("vision.liveness")

LEFT_EYE_INDICES = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_INDICES = (362, 385, 387, 263, 373, 380)
LEFT_EYE_OUTER = 33
RIGHT_EYE_OUTER = 263
BASELINE_MIN_FRAMES = 4
BASELINE_PERCENTILE = 80
CROP_MARGIN_RATIO = 0.6
MICRO_MOVEMENT_MIN_FRAMES = 8
EPSILON = 1e-6
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
FACE_LANDMARKER_PATH = MODELS_DIR / "face_landmarker.task"
DOWNLOAD_TIMEOUT_SECONDS = 60

FrameReader = Callable[[], Optional[np.ndarray]]
AbortCheck = Callable[[], bool]
BoundingBox = tuple[int, int, int, int]
NormalizedPoints = list[tuple[float, float]]


class LegacyFaceMeshSource:
    """mediapipe <= 0.10.21: mp.solutions.face_mesh (468 landmarks)."""

    def __init__(self) -> None:
        import mediapipe as mp

        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, max_num_faces=1, refine_landmarks=False, min_detection_confidence=0.5
        )

    def find_landmarks(self, rgb: np.ndarray) -> Optional[NormalizedPoints]:
        result = self._mesh.process(rgb)
        if not result.multi_face_landmarks:
            return None
        return [(point.x, point.y) for point in result.multi_face_landmarks[0].landmark]

    def close(self) -> None:
        self._mesh.close()


class TasksFaceLandmarkerSource:
    """mediapipe >= 0.10.30 / 1.x: Tasks API FaceLandmarker (478 landmarks, same first 468 topology)."""

    def __init__(self) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        model_bytes = _ensure_face_landmarker_model().read_bytes()
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model_bytes),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
        )
        self._image_class = mp.Image
        self._srgb_format = mp.ImageFormat.SRGB
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def find_landmarks(self, rgb: np.ndarray) -> Optional[NormalizedPoints]:
        image = self._image_class(image_format=self._srgb_format, data=np.ascontiguousarray(rgb))
        result = self._landmarker.detect(image)
        if not result.face_landmarks:
            return None
        return [(point.x, point.y) for point in result.face_landmarks[0]]

    def close(self) -> None:
        self._landmarker.close()


def _ensure_face_landmarker_model():
    if FACE_LANDMARKER_PATH.exists() and FACE_LANDMARKER_PATH.stat().st_size > 0:
        return FACE_LANDMARKER_PATH
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    partial_path = FACE_LANDMARKER_PATH.with_suffix(".part")
    LOGGER.info("Downloading MediaPipe face landmarker model (one-time, ~4 MB)")
    try:
        with urllib.request.urlopen(FACE_LANDMARKER_URL, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response, open(partial_path, "wb") as output:
            shutil.copyfileobj(response, output)
        partial_path.replace(FACE_LANDMARKER_PATH)
    finally:
        partial_path.unlink(missing_ok=True)
    return FACE_LANDMARKER_PATH


def create_landmark_source():
    try:
        return LegacyFaceMeshSource()
    except AttributeError:
        LOGGER.info("mediapipe.solutions not available - using the Tasks FaceLandmarker API")
    return TasksFaceLandmarkerSource()


@dataclass(frozen=True)
class LivenessResult:
    passed: bool
    reason: str
    blink_detected: bool
    micro_movement_score: float
    frames_analyzed: int


class LivenessChecker:
    def __init__(self, config: LivenessConfig) -> None:
        self._config = config
        self._mesh = None

    @property
    def available(self) -> bool:
        return self._mesh is not None

    def update_config(self, config: LivenessConfig) -> None:
        self._config = config

    def load(self) -> bool:
        if self._mesh is not None:
            return True
        try:
            self._mesh = create_landmark_source()
        except Exception as error:
            LOGGER.warning("MediaPipe landmarks unavailable (%s) - liveness check disabled", error)
            self._mesh = None
            return False
        LOGGER.info("MediaPipe %s ready for liveness checks", type(self._mesh).__name__)
        return True

    def close(self) -> None:
        if self._mesh is None:
            return
        try:
            self._mesh.close()
        except Exception:
            pass
        self._mesh = None

    def verify(self, read_frame: FrameReader, initial_bbox: Optional[BoundingBox], should_abort: AbortCheck) -> LivenessResult:
        if self._mesh is None:
            return LivenessResult(True, "liveness unavailable - skipped", False, 0.0, 0)

        config = self._config
        frame_period = 1.0 / config.burst_fps
        deadline = time.monotonic() + config.window_seconds
        crop_box = initial_bbox
        ear_history: list[float] = []
        shape_history: list[np.ndarray] = []
        closed_run = 0
        blink_detected = False

        while time.monotonic() < deadline and not blink_detected:
            if should_abort():
                return LivenessResult(False, "aborted", False, 0.0, len(ear_history))
            frame_started = time.monotonic()
            frame = read_frame()
            landmarks = None
            if frame is not None:
                landmarks, crop_box = self._extract_landmarks(frame, crop_box)
            if landmarks is not None:
                ear = (_eye_aspect_ratio(landmarks, LEFT_EYE_INDICES) + _eye_aspect_ratio(landmarks, RIGHT_EYE_INDICES)) / 2.0
                ear_history.append(ear)
                normalized_shape = _normalize_shape(landmarks)
                if normalized_shape is not None:
                    shape_history.append(normalized_shape)
                blink_detected, closed_run = self._update_blink_state(ear, ear_history, closed_run)
            remaining = frame_period - (time.monotonic() - frame_started)
            if remaining > 0:
                time.sleep(remaining)

        micro_score = _micro_movement_score(shape_history)
        frames = len(ear_history)
        if blink_detected:
            return LivenessResult(True, "blink detected", True, micro_score, frames)
        if config.accept_micro_movement and frames >= MICRO_MOVEMENT_MIN_FRAMES and micro_score >= config.micro_movement_threshold:
            return LivenessResult(True, "micro-movement detected", False, micro_score, frames)
        if frames == 0:
            return LivenessResult(False, "no face landmarks found", False, micro_score, frames)
        return LivenessResult(False, "no blink detected", False, micro_score, frames)

    def _update_blink_state(self, ear: float, ear_history: list[float], closed_run: int) -> tuple[bool, int]:
        if len(ear_history) < BASELINE_MIN_FRAMES:
            return False, closed_run
        baseline = float(np.percentile(ear_history, BASELINE_PERCENTILE))
        is_closed = ear < baseline * self._config.ear_closed_ratio
        if is_closed:
            return False, closed_run + 1
        blink_completed = closed_run >= self._config.min_closed_frames
        return blink_completed, 0

    def _extract_landmarks(self, frame: np.ndarray, crop_box: Optional[BoundingBox]) -> tuple[Optional[np.ndarray], Optional[BoundingBox]]:
        frame_height, frame_width = frame.shape[:2]
        x1, y1, x2, y2 = _expand_box(crop_box, frame_width, frame_height) if crop_box else (0, 0, frame_width, frame_height)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            crop, x1, y1 = frame, 0, 0
        try:
            normalized_points = self._mesh.find_landmarks(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        except Exception as error:
            LOGGER.debug("Face landmarks failed on frame: %s", error)
            return None, crop_box
        if not normalized_points:
            return None, crop_box
        crop_height, crop_width = crop.shape[:2]
        landmarks = np.array(
            [(x * crop_width + x1, y * crop_height + y1) for x, y in normalized_points], dtype=np.float32
        )
        new_box = (
            int(landmarks[:, 0].min()),
            int(landmarks[:, 1].min()),
            int(landmarks[:, 0].max()),
            int(landmarks[:, 1].max()),
        )
        return landmarks, new_box


def _expand_box(box: BoundingBox, frame_width: int, frame_height: int) -> BoundingBox:
    x1, y1, x2, y2 = box
    margin_x = int((x2 - x1) * CROP_MARGIN_RATIO)
    margin_y = int((y2 - y1) * CROP_MARGIN_RATIO)
    return (
        max(0, x1 - margin_x),
        max(0, y1 - margin_y),
        min(frame_width, x2 + margin_x),
        min(frame_height, y2 + margin_y),
    )


def _eye_aspect_ratio(landmarks: np.ndarray, indices: tuple[int, ...]) -> float:
    p1, p2, p3, p4, p5, p6 = (landmarks[index] for index in indices)
    vertical = float(np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5))
    horizontal = float(np.linalg.norm(p1 - p4))
    return vertical / (2.0 * horizontal) if horizontal > EPSILON else 0.0


def _normalize_shape(landmarks: np.ndarray) -> Optional[np.ndarray]:
    """Remove translation, scale and in-plane rotation so only non-rigid motion remains."""
    eye_vector = landmarks[RIGHT_EYE_OUTER] - landmarks[LEFT_EYE_OUTER]
    eye_distance = float(np.linalg.norm(eye_vector))
    if eye_distance < EPSILON:
        return None
    angle = float(np.arctan2(eye_vector[1], eye_vector[0]))
    cos_angle, sin_angle = np.cos(-angle), np.sin(-angle)
    rotation = np.array([[cos_angle, -sin_angle], [sin_angle, cos_angle]], dtype=np.float32)
    centered = landmarks - landmarks.mean(axis=0)
    return (centered @ rotation.T) / eye_distance


def _micro_movement_score(shapes: list[np.ndarray]) -> float:
    if len(shapes) < 2:
        return 0.0
    stacked = np.stack(shapes)
    return float(np.linalg.norm(stacked.std(axis=0), axis=1).mean())
