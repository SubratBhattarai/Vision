"""Face detection + recognition with the InsightFace buffalo_sc models, run directly on ONNX Runtime.

No `insightface` pip package (and therefore no C++ compiler) is needed. This module
re-implements the two pieces VISION uses:

    det_500m.onnx   SCRFD-500M face detector (boxes + 5 facial keypoints)
    w600k_mbf.onnx  MobileFaceNet ArcFace recognizer (512-d embedding)

Pre/post-processing (letterbox, anchor decoding, NMS, Umeyama 5-point alignment to the
ArcFace template) matches insightface 0.7.3, so embeddings are identical.
Execution provider fallback: CUDA -> DirectML -> CPU.
"""
from __future__ import annotations

import logging
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from core.config_loader import (
    EMBEDDING_PATH,
    EMBEDDING_SAMPLES_PATH,
    INSIGHTFACE_MODEL_NAME,
    INSIGHTFACE_MODEL_URL,
    MODELS_DIR,
)

LOGGER = logging.getLogger("vision.face")

CPU_PROVIDER = "CPUExecutionProvider"
CUDA_PROVIDER = "CUDAExecutionProvider"
DIRECTML_PROVIDER = "DmlExecutionProvider"
PROVIDER_LABELS = {CUDA_PROVIDER: "CUDA GPU", DIRECTML_PROVIDER: "DirectML GPU", CPU_PROVIDER: "CPU"}
EMBEDDING_EPSILON = 1e-9

DETECTOR_PREFIX = "det"
NMS_IOU_THRESHOLD = 0.4
DETECTOR_MEAN = 127.5
DETECTOR_STD = 128.0
RECOGNIZER_SIZE = 112
ARCFACE_TEMPLATE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)
DOWNLOAD_CHUNK_BYTES = 1 << 16
DOWNLOAD_TIMEOUT_SECONDS = 60
SCRFD_LAYOUTS = {
    6: (3, (8, 16, 32), 2, False),
    9: (3, (8, 16, 32), 2, True),
    10: (5, (8, 16, 32, 64, 128), 1, False),
    15: (5, (8, 16, 32, 64, 128), 1, True),
}


class FaceBackendError(RuntimeError):
    """Raised when the face models cannot be downloaded or initialised on any execution provider."""


@dataclass(frozen=True)
class DetectedFace:
    bbox: tuple[int, int, int, int]
    score: float
    embedding: Optional[np.ndarray]

    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]

    @property
    def size(self) -> int:
        return min(self.width, self.height)

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    flat = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(flat))
    return flat / norm if norm > EMBEDDING_EPSILON else flat


def resolve_provider_candidates(preference: str, available: list[str]) -> list[list[str]]:
    if preference == "cpu":
        return [[CPU_PROVIDER]]
    candidates: list[list[str]] = []
    if preference in ("auto", "cuda") and CUDA_PROVIDER in available:
        candidates.append([CUDA_PROVIDER, CPU_PROVIDER])
    if preference in ("auto", "directml") and DIRECTML_PROVIDER in available:
        candidates.append([DIRECTML_PROVIDER, CPU_PROVIDER])
    if preference in ("cuda", "directml") and not candidates:
        LOGGER.warning("Requested provider '%s' is not installed - using CPU", preference)
    candidates.append([CPU_PROVIDER])
    return candidates


# --------------------------------------------------------------------------- model files

def ensure_model_files() -> tuple[Path, Path]:
    """Return (detector, recognizer) paths, downloading buffalo_sc once if needed."""
    model_dir = MODELS_DIR / INSIGHTFACE_MODEL_NAME
    detector, recognizer = _find_model_files(model_dir)
    if detector and recognizer:
        return detector, recognizer
    _download_model_pack(model_dir)
    detector, recognizer = _find_model_files(model_dir)
    if not detector or not recognizer:
        raise FaceBackendError(f"Model pack is incomplete. Extract {INSIGHTFACE_MODEL_URL} into {model_dir}.")
    return detector, recognizer


def _find_model_files(model_dir: Path) -> tuple[Optional[Path], Optional[Path]]:
    if not model_dir.is_dir():
        return None, None
    onnx_files = sorted(model_dir.glob("*.onnx"))
    detector = next((path for path in onnx_files if path.name.lower().startswith(DETECTOR_PREFIX)), None)
    recognizer = next((path for path in onnx_files if path != detector), None)
    return detector, recognizer


def _download_model_pack(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    archive_path = MODELS_DIR / f"{INSIGHTFACE_MODEL_NAME}.zip"
    partial_path = archive_path.with_suffix(".zip.part")
    LOGGER.info("Downloading %s (one-time, ~15 MB)", INSIGHTFACE_MODEL_URL)
    print(f"Downloading face models (one-time, ~15 MB) from {INSIGHTFACE_MODEL_URL} ...", flush=True)
    try:
        with urllib.request.urlopen(INSIGHTFACE_MODEL_URL, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response, open(partial_path, "wb") as output:
            shutil.copyfileobj(response, output, DOWNLOAD_CHUNK_BYTES)
        partial_path.replace(archive_path)
        _extract_onnx_members(archive_path, model_dir)
    except (OSError, zipfile.BadZipFile) as error:
        raise FaceBackendError(
            f"Model download failed ({error}). Download {INSIGHTFACE_MODEL_URL} manually and extract "
            f"det_500m.onnx and w600k_mbf.onnx into {model_dir}."
        ) from error
    finally:
        partial_path.unlink(missing_ok=True)
    archive_path.unlink(missing_ok=True)
    LOGGER.info("Models extracted to %s", model_dir)


def _extract_onnx_members(archive_path: Path, model_dir: Path) -> None:
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            file_name = Path(member.filename).name
            if member.is_dir() or not file_name.lower().endswith(".onnx"):
                continue
            with archive.open(member) as source, open(model_dir / file_name, "wb") as target:
                shutil.copyfileobj(source, target, DOWNLOAD_CHUNK_BYTES)


# --------------------------------------------------------------------------- SCRFD detector

class ScrfdDetector:
    def __init__(self, model_path: Path, providers: list[str], input_size: int, score_threshold: float) -> None:
        import onnxruntime

        self.session = onnxruntime.InferenceSession(str(model_path), providers=providers)
        model_input = self.session.get_inputs()[0]
        self._input_name = model_input.name
        height, width = model_input.shape[2], model_input.shape[3]
        self._input_size = (width, height) if isinstance(width, int) and isinstance(height, int) else (input_size, input_size)
        self._output_names = [output.name for output in self.session.get_outputs()]
        layout = SCRFD_LAYOUTS.get(len(self._output_names))
        if layout is None or not layout[3]:
            raise FaceBackendError(f"{model_path.name} is not a supported SCRFD detector with keypoints")
        self._feature_maps, self._strides, self._anchors_per_cell, _ = layout
        self._score_threshold = score_threshold
        self._center_cache: dict[tuple[int, int, int], np.ndarray] = {}

    def detect(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (boxes Nx5 [x1,y1,x2,y2,score], keypoints Nx5x2) in original image pixels."""
        input_width, input_height = self._input_size
        image_height, image_width = image.shape[:2]
        if image_height / image_width > input_height / input_width:
            new_height, new_width = input_height, int(input_height * image_width / image_height)
        else:
            new_width, new_height = input_width, int(input_width * image_height / image_width)
        scale = new_height / image_height
        canvas = np.zeros((input_height, input_width, 3), dtype=np.uint8)
        canvas[:new_height, :new_width] = cv2.resize(image, (new_width, new_height))
        blob = cv2.dnn.blobFromImage(
            canvas, 1.0 / DETECTOR_STD, (input_width, input_height), (DETECTOR_MEAN,) * 3, swapRB=True
        )
        outputs = self.session.run(self._output_names, {self._input_name: blob})

        all_scores: list[np.ndarray] = []
        all_boxes: list[np.ndarray] = []
        all_keypoints: list[np.ndarray] = []
        for level, stride in enumerate(self._strides):
            scores = _drop_batch(outputs[level]).reshape(-1)
            keep = np.where(scores >= self._score_threshold)[0]
            if keep.size == 0:
                continue
            distances = _drop_batch(outputs[level + self._feature_maps]).reshape(-1, 4) * stride
            keypoint_offsets = _drop_batch(outputs[level + self._feature_maps * 2]).reshape(-1, 10) * stride
            centers = self._anchor_centers(input_height // stride, input_width // stride, stride)
            all_scores.append(scores[keep])
            all_boxes.append(_distance_to_box(centers[keep], distances[keep]))
            all_keypoints.append(_distance_to_keypoints(centers[keep], keypoint_offsets[keep]))

        if not all_scores:
            return np.zeros((0, 5), dtype=np.float32), np.zeros((0, 5, 2), dtype=np.float32)
        scores = np.concatenate(all_scores)
        boxes = np.concatenate(all_boxes) / scale
        keypoints = np.concatenate(all_keypoints) / scale
        order = scores.argsort()[::-1]
        boxes, scores, keypoints = boxes[order], scores[order], keypoints[order]
        keep = _non_max_suppression(boxes, scores, NMS_IOU_THRESHOLD)
        detections = np.hstack([boxes[keep], scores[keep, None]]).astype(np.float32)
        return detections, keypoints[keep].reshape(-1, 5, 2).astype(np.float32)

    def _anchor_centers(self, height: int, width: int, stride: int) -> np.ndarray:
        key = (height, width, stride)
        cached = self._center_cache.get(key)
        if cached is not None:
            return cached
        grid = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
        centers = (grid * stride).reshape(-1, 2)
        if self._anchors_per_cell > 1:
            centers = np.stack([centers] * self._anchors_per_cell, axis=1).reshape(-1, 2)
        self._center_cache[key] = centers
        return centers


def _drop_batch(array: np.ndarray) -> np.ndarray:
    return array[0] if array.ndim == 3 else array


def _distance_to_box(centers: np.ndarray, distances: np.ndarray) -> np.ndarray:
    return np.stack(
        [
            centers[:, 0] - distances[:, 0],
            centers[:, 1] - distances[:, 1],
            centers[:, 0] + distances[:, 2],
            centers[:, 1] + distances[:, 3],
        ],
        axis=-1,
    )


def _distance_to_keypoints(centers: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    keypoints = np.empty_like(offsets)
    keypoints[:, 0::2] = centers[:, 0:1] + offsets[:, 0::2]
    keypoints[:, 1::2] = centers[:, 1:2] + offsets[:, 1::2]
    return keypoints


def _non_max_suppression(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        best = order[0]
        keep.append(int(best))
        rest = order[1:]
        overlap_width = np.maximum(0.0, np.minimum(x2[best], x2[rest]) - np.maximum(x1[best], x1[rest]) + 1)
        overlap_height = np.maximum(0.0, np.minimum(y2[best], y2[rest]) - np.maximum(y1[best], y1[rest]) + 1)
        intersection = overlap_width * overlap_height
        iou = intersection / (areas[best] + areas[rest] - intersection)
        order = rest[iou <= iou_threshold]
    return np.array(keep, dtype=np.int64)


# --------------------------------------------------------------------------- ArcFace recognizer

class ArcFaceRecognizer:
    def __init__(self, model_path: Path, providers: list[str]) -> None:
        import onnxruntime

        self.session = onnxruntime.InferenceSession(str(model_path), providers=providers)
        self._input_name = self.session.get_inputs()[0].name
        self._input_mean, self._input_std = _detect_input_normalization(model_path)

    def embed(self, image: np.ndarray, keypoints: np.ndarray) -> Optional[np.ndarray]:
        matrix = estimate_similarity_transform(keypoints, ARCFACE_TEMPLATE)
        if matrix is None:
            return None
        aligned = cv2.warpAffine(image, matrix, (RECOGNIZER_SIZE, RECOGNIZER_SIZE), borderValue=0.0)
        blob = cv2.dnn.blobFromImage(
            aligned, 1.0 / self._input_std, (RECOGNIZER_SIZE, RECOGNIZER_SIZE), (self._input_mean,) * 3, swapRB=True
        )
        embedding = self.session.run(None, {self._input_name: blob})[0][0]
        return normalize_vector(embedding)


def _detect_input_normalization(model_path: Path) -> tuple[float, float]:
    """Same heuristic as insightface: MXNet-exported models embed Sub/Mul nodes and take raw pixels."""
    try:
        import onnx

        graph = onnx.load(str(model_path)).graph
    except Exception:
        return 127.5, 127.5
    names = [node.name for node in graph.node[:8]]
    has_subtract = any(name.startswith(("Sub", "_minus")) for name in names)
    has_multiply = any(name.startswith(("Mul", "_mul")) for name in names)
    return (0.0, 1.0) if has_subtract and has_multiply else (127.5, 127.5)


def estimate_similarity_transform(source: np.ndarray, target: np.ndarray) -> Optional[np.ndarray]:
    """Umeyama least-squares similarity transform (rotation + uniform scale + translation), 2x3."""
    source = np.asarray(source, dtype=np.float64).reshape(-1, 2)
    target = np.asarray(target, dtype=np.float64).reshape(-1, 2)
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    source_centered, target_centered = source - source_mean, target - target_mean
    covariance = target_centered.T @ source_centered / len(source)
    u_matrix, singular_values, vt_matrix = np.linalg.svd(covariance)
    signs = np.ones(2)
    if np.linalg.det(covariance) < 0:
        signs[-1] = -1.0
    rotation = u_matrix @ np.diag(signs) @ vt_matrix
    source_variance = (source_centered ** 2).sum() / len(source)
    if source_variance < EMBEDDING_EPSILON:
        return None
    scale = float((singular_values * signs).sum() / source_variance)
    translation = target_mean - scale * rotation @ source_mean
    return np.hstack([scale * rotation, translation[:, None]]).astype(np.float32)


# --------------------------------------------------------------------------- public backend

class FaceBackend:
    def __init__(self, execution_provider: str, detection_size: int, min_detection_score: float) -> None:
        self._preference = execution_provider
        self._detection_size = detection_size
        self._min_detection_score = min_detection_score
        self._detector: Optional[ScrfdDetector] = None
        self._recognizer: Optional[ArcFaceRecognizer] = None
        self.provider_label = "not loaded"

    @property
    def is_loaded(self) -> bool:
        return self._detector is not None and self._recognizer is not None

    def load(self) -> str:
        try:
            import onnxruntime
        except ImportError as error:
            raise FaceBackendError(f"onnxruntime is missing ({error}). Run setup.bat first.") from error

        detector_path, recognizer_path = ensure_model_files()
        available = onnxruntime.get_available_providers()
        LOGGER.info("ONNX Runtime providers available: %s", available)
        last_error: Optional[Exception] = None

        for providers in resolve_provider_candidates(self._preference, available):
            try:
                detector = ScrfdDetector(detector_path, providers, self._detection_size, self._min_detection_score)
                recognizer = ArcFaceRecognizer(recognizer_path, providers)
                warmup = np.zeros((self._detection_size, self._detection_size, 3), dtype=np.uint8)
                detector.detect(warmup)
                recognizer.embed(warmup, ARCFACE_TEMPLATE)
            except Exception as error:
                last_error = error
                LOGGER.warning("Provider %s failed (%s) - falling back", providers[0], error)
                continue
            self._detector, self._recognizer = detector, recognizer
            self.provider_label = _describe_active_provider(detector.session, providers[0])
            LOGGER.info("Face models %s ready on %s", INSIGHTFACE_MODEL_NAME, self.provider_label)
            return self.provider_label

        raise FaceBackendError(f"Could not initialise the face models on any provider: {last_error}")

    def detect(self, frame_bgr: np.ndarray) -> list[DetectedFace]:
        if self._detector is None or self._recognizer is None:
            return []
        try:
            detections, keypoints = self._detector.detect(frame_bgr)
        except Exception as error:
            LOGGER.warning("Face detection failed on a frame: %s", error)
            return []
        faces: list[DetectedFace] = []
        for detection, face_keypoints in zip(detections, keypoints):
            x1, y1, x2, y2, score = (float(value) for value in detection)
            try:
                embedding = self._recognizer.embed(frame_bgr, face_keypoints)
            except Exception as error:
                LOGGER.debug("Embedding failed for a face: %s", error)
                embedding = None
            faces.append(DetectedFace(bbox=(int(x1), int(y1), int(x2), int(y2)), score=score, embedding=embedding))
        return faces


def _describe_active_provider(session, requested: str) -> str:
    try:
        active = session.get_providers()[0]
    except (AttributeError, IndexError):
        active = requested
    if requested != CPU_PROVIDER and active == CPU_PROVIDER:
        return f"CPU ({PROVIDER_LABELS.get(requested, requested)} unavailable)"
    return PROVIDER_LABELS.get(active, active)


class IdentityMatcher:
    def __init__(self, mean_embedding: np.ndarray, samples: Optional[np.ndarray], match_mode: str) -> None:
        self._mean = normalize_vector(mean_embedding)
        self._samples = None if samples is None else np.stack([normalize_vector(sample) for sample in samples])
        self._match_mode = match_mode

    @classmethod
    def load_from_disk(cls, match_mode: str) -> Optional["IdentityMatcher"]:
        if not EMBEDDING_PATH.exists():
            return None
        try:
            mean_embedding = np.load(EMBEDDING_PATH)
        except (OSError, ValueError) as error:
            LOGGER.error("Could not read %s: %s", EMBEDDING_PATH, error)
            return None
        samples: Optional[np.ndarray] = None
        if EMBEDDING_SAMPLES_PATH.exists():
            try:
                samples = np.load(EMBEDDING_SAMPLES_PATH)
            except (OSError, ValueError):
                samples = None
        LOGGER.info("Loaded authorized identity (%s)", EMBEDDING_PATH.name)
        return cls(mean_embedding, samples, match_mode)

    def similarity(self, embedding: np.ndarray) -> float:
        vector = normalize_vector(embedding)
        if vector.shape != self._mean.shape:
            return -1.0
        score = float(np.dot(self._mean, vector))
        if self._match_mode == "best_of_samples" and self._samples is not None:
            score = max(score, float(np.max(self._samples @ vector)))
        return score
