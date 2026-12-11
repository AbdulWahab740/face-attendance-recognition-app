"""Unit tests for Phase 5 MediaPipe liveness measurements."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from config import LivenessConfig
from liveness import (
    HeadDirection,
    LivenessDetector,
    LivenessInitializationError,
    classify_head_direction,
    extract_yaw_degrees,
)


def _yaw_matrix(deg: float) -> np.ndarray:
    rad = math.radians(deg)
    mat = np.eye(4, dtype=np.float64)
    mat[0, 0] = math.cos(rad)
    mat[0, 2] = math.sin(rad)
    mat[2, 0] = -math.sin(rad)
    mat[2, 2] = math.cos(rad)
    return mat


def test_extract_yaw_and_classify_directions() -> None:
    assert np.isclose(extract_yaw_degrees(_yaw_matrix(0.0)), 0.0, atol=1e-5)
    assert np.isclose(extract_yaw_degrees(_yaw_matrix(-25.0)), -25.0, atol=1e-5)
    assert np.isclose(extract_yaw_degrees(_yaw_matrix(25.0)), 25.0, atol=1e-5)

    assert classify_head_direction(0.0, 20.0, 8.0) == HeadDirection.CENTER
    assert classify_head_direction(-22.0, 20.0, 8.0) == HeadDirection.LEFT
    assert classify_head_direction(22.0, 20.0, 8.0) == HeadDirection.RIGHT
    assert classify_head_direction(12.0, 20.0, 8.0) == HeadDirection.UNKNOWN


def test_process_result_handles_face_loss_and_blinks() -> None:
    detector = LivenessDetector(LivenessConfig(smoothing_alpha=1.0, blink_threshold=0.5))

    # Face lost
    empty_res = SimpleNamespace(
        face_landmarks=[],
        facial_transformation_matrixes=[],
        face_blendshapes=[],
    )
    m_lost = detector.process_result(empty_res)
    assert m_lost.face_tracked is False
    assert m_lost.head_direction == HeadDirection.UNKNOWN
    assert m_lost.is_blinking is False

    # Face tracked, looking center, blinking
    blink_cats = [
        SimpleNamespace(category_name="eyeBlinkLeft", score=0.75),
        SimpleNamespace(category_name="eyeBlinkRight", score=0.80),
    ]
    tracked_res = SimpleNamespace(
        face_landmarks=[[SimpleNamespace(x=0.5, y=0.5, z=0.0)]],
        facial_transformation_matrixes=[_yaw_matrix(0.0)],
        face_blendshapes=[blink_cats],
    )
    m_blink = detector.process_result(tracked_res)
    assert m_blink.face_tracked is True
    assert m_blink.head_direction == HeadDirection.CENTER
    assert m_blink.blink_left == pytest.approx(0.75)
    assert m_blink.blink_right == pytest.approx(0.80)
    assert m_blink.is_blinking is True


def test_missing_model_asset_raises(tmp_path: Path) -> None:
    detector = LivenessDetector(model_path=tmp_path / "missing.task")
    with pytest.raises(LivenessInitializationError):
        detector.initialize()
