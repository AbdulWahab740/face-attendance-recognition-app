"""Unit tests for Phase 2 camera capture and image-quality validation."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from camera import CameraCapture, CameraDisconnectedError, CameraUnavailableError
from config import CameraConfig, QualityConfig
from quality import QualityChecker, QualityStatus


def _make_textured_frame(
    width: int = 640,
    height: int = 480,
    brightness: int = 128,
) -> np.ndarray:
    """Create a synthetic sharp BGR frame with high-frequency checkerboard texture."""
    y_idx, x_idx = np.indices((height, width))
    pattern = ((x_idx // 4 + y_idx // 4) % 2) * 40 - 20
    channel = np.clip(brightness + pattern, 0, 255).astype(np.uint8)
    return np.stack([channel, channel, channel], axis=-1)


def test_quality_no_face() -> None:
    checker = QualityChecker(QualityConfig())
    frame = _make_textured_frame()
    result = checker.evaluate(frame, face_boxes=[])
    assert not result.is_acceptable
    assert result.status == QualityStatus.NO_FACE
    assert result.face_count == 0


def test_quality_multiple_faces() -> None:
    checker = QualityChecker(QualityConfig())
    frame = _make_textured_frame()
    result = checker.evaluate(frame, face_boxes=[(50, 50, 200, 200), (250, 50, 400, 200)])
    assert not result.is_acceptable
    assert result.status == QualityStatus.MULTIPLE_FACES
    assert result.face_count == 2


def test_quality_face_too_small() -> None:
    checker = QualityChecker(QualityConfig(min_face_size_px=100))
    frame = _make_textured_frame()
    result = checker.evaluate(frame, face_boxes=[(100, 100, 160, 160)])
    assert not result.is_acceptable
    assert result.status == QualityStatus.FACE_TOO_SMALL


def test_quality_too_dark_and_too_bright() -> None:
    checker = QualityChecker(QualityConfig(min_brightness=50.0, max_brightness=210.0))

    dark_frame = np.full((480, 640, 3), 20, dtype=np.uint8)
    dark_res = checker.evaluate(dark_frame, face_boxes=[(100, 100, 260, 260)])
    assert not dark_res.is_acceptable
    assert dark_res.status == QualityStatus.TOO_DARK

    bright_frame = np.full((480, 640, 3), 240, dtype=np.uint8)
    bright_res = checker.evaluate(bright_frame, face_boxes=[(100, 100, 260, 260)])
    assert not bright_res.is_acceptable
    assert bright_res.status == QualityStatus.TOO_BRIGHT


def test_quality_blurry_vs_sharp() -> None:
    checker = QualityChecker(QualityConfig(min_laplacian_var=80.0))
    sharp_frame = _make_textured_frame(brightness=128)
    sharp_res = checker.evaluate(sharp_frame, face_boxes=[(100, 100, 260, 260)])
    assert sharp_res.is_acceptable
    assert sharp_res.status == QualityStatus.OK
    assert sharp_res.sharpness >= 80.0

    blurry_frame = cv2.GaussianBlur(sharp_frame, (31, 31), 0)
    blurry_res = checker.evaluate(blurry_frame, face_boxes=[(100, 100, 260, 260)])
    assert not blurry_res.is_acceptable
    assert blurry_res.status == QualityStatus.TOO_BLURRY


def test_camera_startup_shutdown_and_resize() -> None:
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    # Return a 1280x720 frame to verify resizing to 640x480
    mock_cap.read.return_value = (True, np.zeros((720, 1280, 3), dtype=np.uint8))

    with patch("camera.cv2.VideoCapture", return_value=mock_cap):
        with CameraCapture(CameraConfig(device_index=0, frame_width=640, frame_height=480)) as cam:
            assert cam.is_open
            frame = cam.read_frame()
            assert frame.shape == (480, 640, 3)

    mock_cap.release.assert_called_once()


def test_camera_unavailable_and_disconnect() -> None:
    closed_cap = MagicMock()
    closed_cap.isOpened.return_value = False
    with patch("camera.cv2.VideoCapture", return_value=closed_cap):
        cam = CameraCapture(CameraConfig(device_index=0))
        with pytest.raises(CameraUnavailableError):
            cam.open()

    open_cap = MagicMock()
    open_cap.isOpened.return_value = True
    open_cap.read.return_value = (False, None)
    with patch("camera.cv2.VideoCapture", return_value=open_cap):
        with CameraCapture(CameraConfig(device_index=0)) as cam:
            with pytest.raises(CameraDisconnectedError):
                cam.read_frame()
    open_cap.release.assert_called_once()
