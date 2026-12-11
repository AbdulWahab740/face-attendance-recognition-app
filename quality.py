"""Image-quality validation for SmartAttend AI."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence

import cv2
import numpy as np

from config import QualityConfig


class QualityStatus(str, Enum):
    """Possible outcomes of frame image-quality validation."""

    OK = "OK"
    NO_FACE = "NO_FACE"
    MULTIPLE_FACES = "MULTIPLE_FACES"
    FACE_TOO_SMALL = "FACE_TOO_SMALL"
    FACE_CLIPPED = "FACE_CLIPPED"
    TOO_BLURRY = "TOO_BLURRY"
    TOO_DARK = "TOO_DARK"
    TOO_BRIGHT = "TOO_BRIGHT"


@dataclass(frozen=True)
class QualityResult:
    """Structured result from evaluating a camera frame."""

    is_acceptable: bool
    status: QualityStatus
    face_count: int
    sharpness: float
    brightness: float
    face_width: int
    face_height: int
    message: str


class QualityChecker:
    """Validates whether a frame contains a single, clear, well-lit face."""

    def __init__(self, config: QualityConfig | None = None) -> None:
        self.config = config or QualityConfig()

    def evaluate(
        self,
        frame: np.ndarray,
        face_boxes: Sequence[tuple[int, int, int, int]],
    ) -> QualityResult:
        """Evaluate image quality for a BGR frame and detected (x1, y1, x2, y2) face boxes."""
        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty or None.")

        face_count = len(face_boxes)
        if face_count == 0:
            return QualityResult(
                is_acceptable=False,
                status=QualityStatus.NO_FACE,
                face_count=0,
                sharpness=0.0,
                brightness=0.0,
                face_width=0,
                face_height=0,
                message="No face detected",
            )

        if face_count > 1:
            return QualityResult(
                is_acceptable=False,
                status=QualityStatus.MULTIPLE_FACES,
                face_count=face_count,
                sharpness=0.0,
                brightness=0.0,
                face_width=0,
                face_height=0,
                message="Multiple faces detected",
            )

        frame_h, frame_w = frame.shape[:2]
        raw_x1, raw_y1, raw_x2, raw_y2 = face_boxes[0]

        x1 = max(0, int(raw_x1))
        y1 = max(0, int(raw_y1))
        x2 = min(frame_w, int(raw_x2))
        y2 = min(frame_h, int(raw_y2))

        face_width = max(0, x2 - x1)
        face_height = max(0, y2 - y1)

        if face_width == 0 or face_height == 0:
            return QualityResult(
                is_acceptable=False,
                status=QualityStatus.FACE_CLIPPED,
                face_count=1,
                sharpness=0.0,
                brightness=0.0,
                face_width=face_width,
                face_height=face_height,
                message="Face not sufficiently visible",
            )

        min_size = self.config.min_face_size_px
        if face_width < min_size or face_height < min_size:
            return QualityResult(
                is_acceptable=False,
                status=QualityStatus.FACE_TOO_SMALL,
                face_count=1,
                sharpness=0.0,
                brightness=0.0,
                face_width=face_width,
                face_height=face_height,
                message="Move closer to the camera",
            )

        roi = frame[y1:y2, x1:x2]
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi

        brightness = float(np.mean(gray_roi))
        sharpness = float(cv2.Laplacian(gray_roi, cv2.CV_64F).var())

        if brightness < self.config.min_brightness:
            return QualityResult(
                is_acceptable=False,
                status=QualityStatus.TOO_DARK,
                face_count=1,
                sharpness=sharpness,
                brightness=brightness,
                face_width=face_width,
                face_height=face_height,
                message="Lighting too dark",
            )

        if brightness > self.config.max_brightness:
            return QualityResult(
                is_acceptable=False,
                status=QualityStatus.TOO_BRIGHT,
                face_count=1,
                sharpness=sharpness,
                brightness=brightness,
                face_width=face_width,
                face_height=face_height,
                message="Lighting too bright",
            )

        if sharpness < self.config.min_laplacian_var:
            return QualityResult(
                is_acceptable=False,
                status=QualityStatus.TOO_BLURRY,
                face_count=1,
                sharpness=sharpness,
                brightness=brightness,
                face_width=face_width,
                face_height=face_height,
                message="Image too blurry",
            )

        return QualityResult(
            is_acceptable=True,
            status=QualityStatus.OK,
            face_count=1,
            sharpness=sharpness,
            brightness=brightness,
            face_width=face_width,
            face_height=face_height,
            message="Face quality OK (not recognized)",
        )


class TemporaryFaceDetector:
    """Temporary OpenCV Haar cascade detector used only for Phase 2 quality testing."""

    def __init__(self) -> None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._cascade = cv2.CascadeClassifier(cascade_path)
        if self._cascade.empty():
            raise RuntimeError(f"Failed to load Haar cascade from {cascade_path}")

    def detect(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Return detected face bounding boxes as (x1, y1, x2, y2)."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = self._cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
        )
        return [(int(x), int(y), int(x + w), int(y + h)) for (x, y, w, h) in rects]
