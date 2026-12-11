"""VISION enrollment: capture 15 face samples across 4 poses in ~10 s and save the averaged embedding.

Poses: center -> left -> right -> looking down at the keyboard. Each sample is an
L2-normalised ArcFace embedding (InsightFace buffalo_sc models on ONNX Runtime); outliers are dropped, the rest
are averaged, re-normalised and saved to data/authorized_embedding.npy.

    python enroll.py                     live preview window (OpenCV)
    python enroll.py --no-preview        console prompts only
    python enroll.py --apply-threshold   also write the suggested threshold into config.json
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import cv2
import numpy as np

from core.camera import CameraStream
from core.config_loader import (
    APP_NAME,
    EMBEDDING_BACKUP_PATH,
    EMBEDDING_PATH,
    EMBEDDING_SAMPLES_PATH,
    ENROLLMENT_META_PATH,
    INSIGHTFACE_MODEL_NAME,
    ensure_data_dirs,
    load_config,
    update_config_value,
)
from core.face_backend import DetectedFace, FaceBackend, FaceBackendError, normalize_vector
from core.logging_setup import configure_logging

LOGGER = logging.getLogger("vision.enroll")

POSES = (
    ("CENTER", "Look straight at the camera"),
    ("LEFT", "Turn your head slightly LEFT"),
    ("RIGHT", "Turn your head slightly RIGHT"),
    ("DOWN", "Look DOWN at your keyboard"),
)
WINDOW_NAME = f"{APP_NAME} Enrollment  (ESC = cancel)"
ENROLL_MIN_FACE_PX = 80
ENROLL_MIN_SCORE = 0.6
OUTLIER_SIMILARITY = 0.30
MIN_SAMPLE_FRACTION = 0.6
MAX_EXTRA_SECONDS_PER_SAMPLE = 2.0
THRESHOLD_FLOOR = 0.30
THRESHOLD_CEILING = 0.55
THRESHOLD_MARGIN = 0.25
COLOR_ACCENT = (248, 189, 56)
COLOR_OK = (94, 197, 34)
COLOR_WARN = (8, 179, 234)
COLOR_TEXT = (240, 240, 240)
KEY_ESCAPE = 27


class EnrollmentCancelled(Exception):
    """Raised when the user presses ESC/Q in the preview window."""


@dataclass(frozen=True)
class EnrollmentStats:
    kept: int
    dropped: int
    mean_similarity: float
    min_similarity: float
    suggested_threshold: float


class PreviewWindow:
    """OpenCV preview that silently degrades to console-only if the GUI backend is missing."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        if not enabled:
            return
        try:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW_NAME, 800, 600)
        except cv2.error as error:
            print(f"Preview unavailable ({error.__class__.__name__}); continuing with console prompts.")
            self.enabled = False

    def show(self, frame: np.ndarray, face: Optional[DetectedFace], headline: str, subline: str, progress: float) -> None:
        if not self.enabled:
            return
        display = cv2.flip(frame, 1)
        height, width = display.shape[:2]
        if face is not None:
            x1, y1, x2, y2 = face.bbox
            color = COLOR_OK if face.size >= ENROLL_MIN_FACE_PX else COLOR_WARN
            cv2.rectangle(display, (width - x2, y1), (width - x1, y2), color, 2)
        cv2.rectangle(display, (0, 0), (width, 78), (20, 14, 10), -1)
        cv2.putText(display, headline, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.85, COLOR_ACCENT, 2, cv2.LINE_AA)
        cv2.putText(display, subline, (16, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TEXT, 1, cv2.LINE_AA)
        bar_width = int((width - 32) * max(0.0, min(1.0, progress)))
        cv2.rectangle(display, (16, height - 24), (width - 16, height - 12), (60, 60, 60), -1)
        cv2.rectangle(display, (16, height - 24), (16 + bar_width, height - 12), COLOR_ACCENT, -1)
        try:
            cv2.imshow(WINDOW_NAME, display)
            key = cv2.waitKey(1) & 0xFF
        except cv2.error:
            self.enabled = False
            return
        if key in (KEY_ESCAPE, ord("q"), ord("Q")):
            raise EnrollmentCancelled()

    def close(self) -> None:
        if not self.enabled:
            return
        try:
            cv2.destroyAllWindows()
            cv2.waitKey(1)
        except cv2.error:
            pass


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"{APP_NAME} face enrollment")
    parser.add_argument("--samples", type=int, default=15, help="Number of samples to capture (default 15)")
    parser.add_argument("--duration", type=float, default=10.0, help="Capture duration in seconds (default 10)")
    parser.add_argument("--countdown", type=float, default=3.0, help="Seconds before capture starts")
    parser.add_argument("--camera", type=int, default=None, help="Camera index (default: config.json)")
    parser.add_argument("--no-preview", action="store_true", help="Console prompts only, no video window")
    parser.add_argument("--apply-threshold", action="store_true", help="Write the suggested threshold to config.json")
    parser.add_argument("--pause-on-exit", action="store_true", help="Wait for Enter before closing (used by the tray)")
    return parser.parse_args()


def pick_primary_face(faces: list[DetectedFace]) -> Optional[DetectedFace]:
    candidates = [face for face in faces if face.embedding is not None]
    return max(candidates, key=lambda face: face.area) if candidates else None


def pose_for_sample(sample_index: int, total_samples: int) -> tuple[str, str]:
    pose_index = min(len(POSES) - 1, sample_index * len(POSES) // max(1, total_samples))
    return POSES[pose_index]


def run_countdown(camera: CameraStream, backend: FaceBackend, preview: PreviewWindow, seconds: float) -> None:
    print(f"\nGet ready - capture starts in {seconds:.0f}s. Sit where you normally work.")
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        frame = camera.read_latest()
        if frame is None:
            continue
        remaining = deadline - time.monotonic()
        face = pick_primary_face(backend.detect(frame)) if preview.enabled else None
        preview.show(frame, face, f"Starting in {remaining:.1f}s", "First pose: look straight at the camera", 0.0)


def capture_samples(
    camera: CameraStream, backend: FaceBackend, preview: PreviewWindow, total_samples: int, duration: float
) -> list[np.ndarray]:
    interval = duration / total_samples
    samples: list[np.ndarray] = []
    announced_pose = ""
    start = time.monotonic()

    for sample_index in range(total_samples):
        pose_name, pose_prompt = pose_for_sample(sample_index, total_samples)
        if pose_name != announced_pose:
            announced_pose = pose_name
            print(f"  -> {pose_name}: {pose_prompt}")
        target_time = start + sample_index * interval
        give_up_time = target_time + interval + MAX_EXTRA_SECONDS_PER_SAMPLE
        captured = False

        while not captured and time.monotonic() < give_up_time:
            frame = camera.read_latest()
            if frame is None:
                continue
            face = pick_primary_face(backend.detect(frame))
            progress = len(samples) / total_samples
            subline = f"Sample {len(samples) + 1}/{total_samples}"
            if face is None:
                preview.show(frame, None, pose_prompt, f"{subline} - no face found, move into view", progress)
                continue
            if face.size < ENROLL_MIN_FACE_PX or face.score < ENROLL_MIN_SCORE:
                preview.show(frame, face, pose_prompt, f"{subline} - move closer / improve lighting", progress)
                continue
            preview.show(frame, face, pose_prompt, subline, progress)
            if time.monotonic() < target_time:
                continue
            samples.append(face.embedding)
            captured = True
            print(f"     captured {len(samples):2d}/{total_samples}  (score {face.score:.2f}, face {face.size}px)")

        if not captured:
            print(f"     skipped sample {sample_index + 1} (no usable face)")
    return samples


def compute_identity(samples: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, EnrollmentStats]:
    stacked = np.stack([normalize_vector(sample) for sample in samples])
    mean = normalize_vector(stacked.mean(axis=0))
    similarities = stacked @ mean
    keep_mask = similarities >= OUTLIER_SIMILARITY
    kept = stacked[keep_mask] if keep_mask.sum() >= 3 else stacked
    mean = normalize_vector(kept.mean(axis=0))
    kept_similarities = kept @ mean
    suggested = float(np.clip(np.percentile(kept_similarities, 10) - THRESHOLD_MARGIN, THRESHOLD_FLOOR, THRESHOLD_CEILING))
    stats = EnrollmentStats(
        kept=int(kept.shape[0]),
        dropped=int(stacked.shape[0] - kept.shape[0]),
        mean_similarity=float(kept_similarities.mean()),
        min_similarity=float(kept_similarities.min()),
        suggested_threshold=round(suggested, 2),
    )
    return mean, kept, stats


def save_identity(mean: np.ndarray, samples: np.ndarray, stats: EnrollmentStats, provider: str) -> None:
    if EMBEDDING_PATH.exists():
        shutil.copy2(EMBEDDING_PATH, EMBEDDING_BACKUP_PATH)
        print(f"Previous enrollment backed up to {EMBEDDING_BACKUP_PATH.name}")
    np.save(EMBEDDING_PATH, mean.astype(np.float32))
    np.save(EMBEDDING_SAMPLES_PATH, samples.astype(np.float32))
    metadata = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "model": INSIGHTFACE_MODEL_NAME,
        "provider": provider,
        "samples_kept": stats.kept,
        "samples_dropped": stats.dropped,
        "mean_self_similarity": round(stats.mean_similarity, 4),
        "min_self_similarity": round(stats.min_similarity, 4),
        "suggested_threshold": stats.suggested_threshold,
    }
    ENROLLMENT_META_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def run_enrollment(arguments: argparse.Namespace) -> int:
    config = load_config()
    total_samples = max(5, arguments.samples)
    camera_index = config.camera_index if arguments.camera is None else arguments.camera

    print(f"=== {APP_NAME} face enrollment ===")
    print("Loading face models (first run downloads ~15 MB to data/models)...")
    backend = FaceBackend(config.execution_provider, config.detection_size, config.min_detection_score)
    try:
        provider = backend.load()
    except FaceBackendError as error:
        print(f"ERROR: {error}")
        return 3
    print(f"Inference device: {provider}")

    camera = CameraStream(camera_index, config.camera_backend, config.camera_width, config.camera_height)
    if not camera.open():
        print(f"ERROR: could not open camera {camera_index}.")
        print(f"If {APP_NAME} is running, disable monitoring first ({config.hotkeys.toggle}) or close other camera apps.")
        return 2

    preview = PreviewWindow(enabled=not arguments.no_preview)
    try:
        run_countdown(camera, backend, preview, arguments.countdown)
        print("Capturing - follow the prompts:")
        samples = capture_samples(camera, backend, preview, total_samples, arguments.duration)
    except EnrollmentCancelled:
        print("\nEnrollment cancelled. Nothing was saved.")
        return 1
    finally:
        camera.release()
        preview.close()

    minimum_required = max(3, int(total_samples * MIN_SAMPLE_FRACTION))
    if len(samples) < minimum_required:
        print(f"\nOnly {len(samples)} usable samples (need {minimum_required}). Improve lighting and try again.")
        return 4

    mean, kept, stats = compute_identity(samples)
    save_identity(mean, kept, stats, provider)
    print("\nEnrollment saved:")
    print(f"  samples kept / dropped : {stats.kept} / {stats.dropped}")
    print(f"  self-similarity mean   : {stats.mean_similarity:.3f}  (min {stats.min_similarity:.3f})")
    print(f"  current threshold      : {config.similarity_threshold:.2f}")
    print(f"  suggested threshold    : {stats.suggested_threshold:.2f}")
    if arguments.apply_threshold:
        if update_config_value("similarity_threshold", stats.suggested_threshold):
            print("  -> written to config.json (reload config from the tray to apply)")
    else:
        print("  (run with --apply-threshold to write it into config.json)")
    return 0


def main() -> int:
    arguments = parse_arguments()
    ensure_data_dirs()
    configure_logging("WARNING")
    exit_code = 1
    try:
        exit_code = run_enrollment(arguments)
    except KeyboardInterrupt:
        print("\nEnrollment interrupted. Nothing was saved.")
    if arguments.pause_on_exit:
        try:
            input("\nPress Enter to close this window...")
        except EOFError:
            pass
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
