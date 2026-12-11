"""Unit tests for Phase 3 InsightFace wrapper and student enrollment."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from config import AppConfig, EnrollmentConfig, QualityConfig, RecognitionConfig
from database import DatabaseManager
from detector_recognizer import (
    FaceDetectionResult,
    FaceDetectorRecognizer,
    ModelInitializationError,
    normalize_embedding,
)
from enroll import enroll_student


def _sharp_frame() -> np.ndarray:
    y_idx, x_idx = np.indices((480, 640))
    pattern = ((x_idx // 4 + y_idx // 4) % 2) * 40 - 20
    channel = np.clip(128 + pattern, 0, 255).astype(np.uint8)
    return np.stack([channel, channel, channel], axis=-1)


def test_normalize_embedding_unit_length() -> None:
    raw = np.full(512, 3.0, dtype=np.float32)
    normed = normalize_embedding(raw)
    assert normed.shape == (512,)
    assert np.isclose(np.linalg.norm(normed), 1.0, atol=1e-6)

    with pytest.raises(ValueError):
        normalize_embedding(np.zeros(512, dtype=np.float32))


def test_uninitialized_recognizer_raises() -> None:
    rec = FaceDetectorRecognizer(RecognitionConfig())
    with pytest.raises(ModelInitializationError):
        rec.get_embedding(_sharp_frame())


def test_get_embedding_single_vs_multiple_faces() -> None:
    rec = FaceDetectorRecognizer(RecognitionConfig())
    mock_app = MagicMock()
    rec._app = mock_app
    rec._initialized = True

    emb = np.ones(512, dtype=np.float32)
    face1 = SimpleNamespace(bbox=[10, 20, 200, 220], det_score=0.98, normed_embedding=emb)
    face2 = SimpleNamespace(bbox=[250, 20, 420, 220], det_score=0.95, normed_embedding=emb)

    mock_app.get.return_value = [face1]
    res = rec.get_embedding(_sharp_frame())
    assert res is not None
    assert res.bbox == (10, 20, 200, 220)
    assert np.isclose(np.linalg.norm(res.embedding), 1.0, atol=1e-6)

    mock_app.get.return_value = [face1, face2]
    assert rec.get_embedding(_sharp_frame()) is None


def test_enroll_student_skips_poor_quality_and_saves_embeddings(tmp_path: Path) -> None:
    db_file = tmp_path / "enroll_test.db"
    cfg = AppConfig(
        quality=QualityConfig(min_face_size_px=100, min_laplacian_var=50.0),
        enrollment=EnrollmentConfig(target_samples=5, min_sample_interval_sec=0.0),
    )

    good_frame = _sharp_frame()
    dark_frame = np.full((480, 640, 3), 10, dtype=np.uint8)

    mock_cam = MagicMock()
    mock_cam.__enter__.return_value = mock_cam
    mock_cam.__exit__.return_value = None
    # Frame 1: dark (SPACE pressed -> skipped), Frame 2: good (no SPACE -> not auto-captured),
    # Frames 3..7: good + SPACE pressed -> 5 samples saved
    mock_cam.read_frame.side_effect = [dark_frame] + [good_frame] * 6

    mock_rec = MagicMock()
    unit_emb = normalize_embedding(np.arange(1, 513, dtype=np.float32))
    mock_rec.get_all_faces.return_value = [
        FaceDetectionResult(bbox=(100, 100, 280, 280), confidence=0.99, embedding=unit_emb)
    ]

    with (
        patch("enroll.DatabaseManager", return_value=DatabaseManager(db_file)),
        patch("enroll.FaceDetectorRecognizer", return_value=mock_rec),
        patch("enroll.CameraCapture", return_value=mock_cam),
        patch("enroll.cv2.imshow"),
        patch("enroll.cv2.waitKey", side_effect=[ord(" "), 255] + [ord(" ")] * 5),
        patch("enroll.cv2.destroyAllWindows"),
    ):
        ok = enroll_student("STU100", "Test Student", config=cfg, target_samples=5)
        assert ok is True

        # Duplicate ID must be rejected
        dup_ok = enroll_student("STU100", "Duplicate", config=cfg, target_samples=5)
        assert dup_ok is False

    with DatabaseManager(db_file) as verify_db:
        loaded = verify_db.get_all_embeddings()
        assert "STU100" in loaded
        name, vecs = loaded["STU100"]
        assert name == "Test Student"
        assert len(vecs) == 5
