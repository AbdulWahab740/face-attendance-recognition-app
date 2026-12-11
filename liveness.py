"""MediaPipe Face Landmarker liveness measurements (head yaw & eye blink)."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config import FACE_LANDMARKER_MODEL_PATH, LivenessConfig

logger = logging.getLogger(__name__)


class LivenessInitializationError(RuntimeError):
    """Raised when MediaPipe Face Landmarker cannot be initialized."""


class HeadDirection(str, Enum):
    """Discrete head orientation states."""

    CENTER = "CENTER"
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class LivenessMeasurement:
    """Structured head-pose and blink measurements for a single frame."""

    face_tracked: bool
    yaw_deg: float | None
    head_direction: HeadDirection
    blink_left: float | None
    blink_right: float | None
    is_blinking: bool


def extract_yaw_degrees(transform_matrix: np.ndarray) -> float:
    """Extract horizontal head yaw (in degrees) from a 4x4 facial transformation matrix."""
    mat = np.asarray(transform_matrix, dtype=np.float64)
    if mat.shape != (4, 4):
        raise ValueError(f"Expected 4x4 transformation matrix, got {mat.shape}.")
    # Standard right-handed camera coordinates: yaw around Y axis.
    yaw_rad = math.atan2(float(mat[0, 2]), float(mat[2, 2]))
    yaw_deg = math.degrees(yaw_rad)
    if not math.isfinite(yaw_deg):
        raise ValueError("Computed non-finite yaw angle.")
    return yaw_deg


def classify_head_direction(
    yaw_deg: float | None,
    yaw_threshold_deg: float,
    center_tolerance_deg: float,
) -> HeadDirection:
    """Classify smoothed yaw angle into LEFT, RIGHT, CENTER, or UNKNOWN."""
    if yaw_deg is None or not math.isfinite(yaw_deg):
        return HeadDirection.UNKNOWN
    if yaw_deg <= -yaw_threshold_deg:
        return HeadDirection.LEFT
    if yaw_deg >= yaw_threshold_deg:
        return HeadDirection.RIGHT
    if abs(yaw_deg) <= center_tolerance_deg:
        return HeadDirection.CENTER
    return HeadDirection.UNKNOWN


class LivenessDetector:
    """Extracts head yaw and eye-blink blendshapes via MediaPipe Face Landmarker Tasks API."""

    def __init__(
        self,
        config: LivenessConfig | None = None,
        model_path: Path = FACE_LANDMARKER_MODEL_PATH,
    ) -> None:
        self.config = config or LivenessConfig()
        self.model_path = model_path
        self._landmarker: Any = None
        self._initialized = False
        self._smooth_yaw: float | None = None
        self._smooth_blink_left: float | None = None
        self._smooth_blink_right: float | None = None

    @property
    def is_initialized(self) -> bool:
        """Return True if the MediaPipe Face Landmarker is initialized."""
        return self._initialized and self._landmarker is not None

    def reset_smoothing(self) -> None:
        """Reset exponential moving average state after face loss."""
        self._smooth_yaw = None
        self._smooth_blink_left = None
        self._smooth_blink_right = None

    def initialize(self) -> None:
        """Initialize the MediaPipe Face Landmarker Tasks API."""
        if self.is_initialized:
            return

        if not self.model_path.exists():
            raise LivenessInitializationError(
                f"MediaPipe Face Landmarker model asset not found at '{self.model_path}'. "
                "Download 'face_landmarker.task' from Google MediaPipe Models and place it there."
            )

        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
        except ImportError as exc:
            raise LivenessInitializationError(
                "MediaPipe is not installed. Install it in your Python 3.10/3.11 "
                "virtual environment (`pip install mediapipe`)."
            ) from exc

        try:
            options = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(self.model_path)),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
            self._mp = mp
            self._landmarker = vision.FaceLandmarker.create_from_options(options)
            self._initialized = True
            logger.info("MediaPipe Face Landmarker initialized from %s", self.model_path)
        except Exception as exc:
            self._landmarker = None
            self._initialized = False
            raise LivenessInitializationError(
                f"Failed to initialize MediaPipe Face Landmarker: {exc}"
            ) from exc

    def _ema(self, prev: float | None, current: float) -> float:
        alpha = self.config.smoothing_alpha
        if prev is None:
            return current
        return alpha * current + (1.0 - alpha) * prev

    def process_result(self, result: Any) -> LivenessMeasurement:
        """Convert a MediaPipe FaceLandmarkerResult into a structured LivenessMeasurement."""
        landmarks = getattr(result, "face_landmarks", None) or []
        matrices = getattr(result, "facial_transformation_matrixes", None) or []
        blendshapes_list = getattr(result, "face_blendshapes", None) or []

        if not landmarks or not matrices:
            self.reset_smoothing()
            return LivenessMeasurement(
                face_tracked=False,
                yaw_deg=None,
                head_direction=HeadDirection.UNKNOWN,
                blink_left=None,
                blink_right=None,
                is_blinking=False,
            )

        try:
            raw_yaw = extract_yaw_degrees(matrices[0])
        except ValueError:
            self.reset_smoothing()
            return LivenessMeasurement(
                face_tracked=False,
                yaw_deg=None,
                head_direction=HeadDirection.UNKNOWN,
                blink_left=None,
                blink_right=None,
                is_blinking=False,
            )

        self._smooth_yaw = self._ema(self._smooth_yaw, raw_yaw)
        direction = classify_head_direction(
            self._smooth_yaw,
            yaw_threshold_deg=self.config.yaw_threshold_deg,
            center_tolerance_deg=self.config.center_yaw_tolerance_deg,
        )

        blink_left: float | None = None
        blink_right: float | None = None
        if blendshapes_list:
            score_map = {
                getattr(cat, "category_name", ""): float(getattr(cat, "score", 0.0))
                for cat in blendshapes_list[0]
            }
            if "eyeBlinkLeft" in score_map:
                self._smooth_blink_left = self._ema(self._smooth_blink_left, score_map["eyeBlinkLeft"])
                blink_left = self._smooth_blink_left
            if "eyeBlinkRight" in score_map:
                self._smooth_blink_right = self._ema(self._smooth_blink_right, score_map["eyeBlinkRight"])
                blink_right = self._smooth_blink_right

        is_blinking = bool(
            blink_left is not None
            and blink_right is not None
            and blink_left >= self.config.blink_threshold
            and blink_right >= self.config.blink_threshold
        )

        return LivenessMeasurement(
            face_tracked=True,
            yaw_deg=self._smooth_yaw,
            head_direction=direction,
            blink_left=blink_left,
            blink_right=blink_right,
            is_blinking=is_blinking,
        )

    def process_frame(self, frame: np.ndarray) -> LivenessMeasurement:
        """Process a BGR frame and return structured liveness measurements."""
        if not self.is_initialized:
            raise LivenessInitializationError(
                "LivenessDetector is not initialized. Call initialize() first."
            )
        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty or None.")

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._landmarker.detect(mp_image)
        return self.process_result(result)

    def close(self) -> None:
        """Release MediaPipe resources."""
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            finally:
                self._landmarker = None
                self._initialized = False
                self.reset_smoothing()
