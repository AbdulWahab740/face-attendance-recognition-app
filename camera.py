"""Reusable OpenCV webcam capture module for SmartAttend AI."""

from __future__ import annotations

import logging
import sys
from typing import Any

import cv2
import numpy as np

from config import CameraConfig

logger = logging.getLogger(__name__)


class CameraError(RuntimeError):
    """Base exception for webcam capture errors."""


class CameraUnavailableError(CameraError):
    """Raised when the configured webcam cannot be opened (missing or busy)."""


class CameraDisconnectedError(CameraError):
    """Raised when a frame cannot be read from an open webcam."""


class CameraCapture:
    """Manages OpenCV webcam lifecycle and 640x480 frame acquisition."""

    def __init__(self, config: CameraConfig | None = None) -> None:
        self.config = config or CameraConfig()
        self._cap: Any = None

    @property
    def is_open(self) -> bool:
        """Return True if the underlying VideoCapture is open."""
        return bool(self._cap is not None and self._cap.isOpened())

    def open(self) -> None:
        """Open the configured webcam device."""
        if self.is_open:
            return

        logger.info("Opening camera device index %d...", self.config.device_index)
        if sys.platform.startswith("win"):
            cap = cv2.VideoCapture(self.config.device_index, cv2.CAP_DSHOW)
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                cap = cv2.VideoCapture(self.config.device_index)
        else:
            cap = cv2.VideoCapture(self.config.device_index)

        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            raise CameraUnavailableError(
                f"Unable to open camera at index {self.config.device_index}. "
                "Ensure a webcam is connected and not in use by another application."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.frame_height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap
        logger.info(
            "Camera opened (target %dx%d).",
            self.config.frame_width,
            self.config.frame_height,
        )

    def read_frame(self) -> np.ndarray:
        """Capture a frame and resize it to the configured processing resolution."""
        if not self.is_open:
            raise CameraDisconnectedError("Camera is not open.")

        ok, frame = self._cap.read()
        if not ok or frame is None or frame.size == 0:
            raise CameraDisconnectedError(
                f"Failed to read frame from camera index {self.config.device_index}. "
                "The camera may have been disconnected."
            )

        target_w = self.config.frame_width
        target_h = self.config.frame_height
        h, w = frame.shape[:2]
        if w != target_w or h != target_h:
            frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)

        if self.config.flip_horizontal:
            frame = cv2.flip(frame, 1)

        return frame

    def release(self) -> None:
        """Release the webcam device cleanly."""
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None
                logger.info("Camera released.")

    def __enter__(self) -> CameraCapture:
        self.open()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.release()
