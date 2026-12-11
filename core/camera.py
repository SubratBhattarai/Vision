"""Thin OpenCV webcam wrapper that always hands back the freshest frame."""
from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np

LOGGER = logging.getLogger("vision.camera")

BACKEND_FLAGS = {
    "dshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
    "any": cv2.CAP_ANY,
}
WARMUP_FRAMES = 5


class CameraStream:
    def __init__(self, index: int, backend: str = "dshow", width: int = 640, height: int = 480) -> None:
        self._index = index
        self._backend = backend
        self._width = width
        self._height = height
        self._capture: Optional[cv2.VideoCapture] = None

    @property
    def is_open(self) -> bool:
        return self._capture is not None

    def open(self) -> bool:
        self.release()
        capture = self._create_capture(BACKEND_FLAGS.get(self._backend, cv2.CAP_ANY))
        if capture is None and self._backend != "any":
            LOGGER.info("Backend %s failed, retrying camera %d with CAP_ANY", self._backend, self._index)
            capture = self._create_capture(cv2.CAP_ANY)
        if capture is None:
            LOGGER.error("Camera %d could not be opened (in use by another app?)", self._index)
            return False
        self._capture = capture
        LOGGER.info("Camera %d opened", self._index)
        return True

    def read_latest(self, flush_grabs: int = 0) -> Optional[np.ndarray]:
        capture = self._capture
        if capture is None:
            return None
        try:
            for _ in range(flush_grabs):
                capture.grab()
            ok, frame = capture.read()
        except cv2.error as error:
            LOGGER.warning("Camera read error: %s", error)
            return None
        if not ok or frame is None:
            return None
        return frame

    def release(self) -> None:
        capture = self._capture
        self._capture = None
        if capture is None:
            return
        try:
            capture.release()
            LOGGER.info("Camera %d released", self._index)
        except cv2.error as error:
            LOGGER.warning("Camera release error: %s", error)

    def _create_capture(self, api_preference: int) -> Optional[cv2.VideoCapture]:
        try:
            capture = cv2.VideoCapture(self._index, api_preference)
        except cv2.error as error:
            LOGGER.warning("VideoCapture raised: %s", error)
            return None
        if not capture.isOpened():
            capture.release()
            return None
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        for _ in range(WARMUP_FRAMES):
            capture.read()
        ok, frame = capture.read()
        if not ok or frame is None:
            capture.release()
            return None
        return capture
