"""Centralized configuration for SmartAttend AI."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path


BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
MODELS_DIR: Path = DATA_DIR / "models"
DB_PATH: Path = DATA_DIR / "smartattend.db"
FACE_LANDMARKER_MODEL_PATH: Path = MODELS_DIR / "face_landmarker.task"


@dataclass(frozen=True)
class CameraConfig:
    """Webcam capture configuration."""

    device_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    flip_horizontal: bool = True


@dataclass(frozen=True)
class QualityConfig:
    """Image-quality validation thresholds."""

    min_face_size_px: int = 100
    min_laplacian_var: float = 30.0
    min_brightness: float = 35.0
    max_brightness: float = 215.0


@dataclass(frozen=True)
class RecognitionConfig:
    """InsightFace recognition and voting configuration."""

    model_name: str = "buffalo_l"
    onnx_providers: tuple[str, ...] = ("CPUExecutionProvider",)
    similarity_threshold: float = 0.45
    second_best_margin: float = 0.08
    consecutive_votes_required: int = 5
    reverify_interval_frames: int = 5
    reverify_max_failures: int = 2


@dataclass(frozen=True)
class LivenessConfig:
    """MediaPipe liveness and active challenge thresholds."""

    yaw_threshold_deg: float = 14.0
    center_yaw_tolerance_deg: float = 10.0
    blink_threshold: float = 0.30
    smoothing_alpha: float = 0.5
    min_actions: int = 2
    max_actions: int = 3
    action_timeout_sec: float = 7.0
    hold_frames_required: int = 2
    max_face_lost_frames: int = 3


@dataclass(frozen=True)
class HardwareConfig:
    """ESP32 serial communication configuration."""

    serial_port: str = "COM3"
    baud_rate: int = 115200
    timeout_sec: float = 1.0


@dataclass(frozen=True)
class EnrollmentConfig:
    """Student enrollment capture configuration."""

    target_samples: int = 4
    min_samples: int = 3
    max_samples: int = 10
    min_sample_interval_sec: float = 0.6


@dataclass(frozen=True)
class AppConfig:
    """Top-level application configuration."""

    log_level: str = "INFO"
    default_session_id: str = "SESSION_01"
    camera: CameraConfig = CameraConfig()
    quality: QualityConfig = QualityConfig()
    recognition: RecognitionConfig = RecognitionConfig()
    liveness: LivenessConfig = LivenessConfig()
    hardware: HardwareConfig = HardwareConfig()
    enrollment: EnrollmentConfig = EnrollmentConfig()


DEFAULT_CONFIG = AppConfig()


def ensure_directories() -> None:
    """Create required local data and model directories if missing."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def setup_logging(level: str = DEFAULT_CONFIG.log_level) -> None:
    """Configure application-wide logging format and level."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
