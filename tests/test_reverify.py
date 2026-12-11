"""Unit tests for Phase 7 periodic identity re-verification during liveness."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np

from config import RecognitionConfig
from detector_recognizer import (
    FaceDetectionResult,
    FaceDetectorRecognizer,
    IdentityReverifier,
)


def _basis_vec(index: int) -> np.ndarray:
    vec = np.zeros(512, dtype=np.float32)
    vec[index] = 1.0
    return vec


def _dummy_frame() -> np.ndarray:
    return np.zeros((480, 640, 3), dtype=np.uint8)


def _make_reverifier(
    mock_faces_side_effect: list[list[FaceDetectionResult]],
    interval: int = 2,
    max_failures: int = 2,
) -> IdentityReverifier:
    rec = FaceDetectorRecognizer(RecognitionConfig(similarity_threshold=0.45, second_best_margin=0.08))
    rec._app = MagicMock()
    rec._initialized = True
    rec.get_all_faces = MagicMock(side_effect=mock_faces_side_effect)  # type: ignore[method-assign]
    enrolled = {
        "S001": ("Alice", [_basis_vec(0)]),
        "S002": ("Bob", [_basis_vec(1)]),
    }
    return IdentityReverifier(
        expected_student_id="S001",
        recognizer=rec,
        enrolled_embeddings=enrolled,
        interval_frames=interval,
        max_failures=max_failures,
    )


def test_same_person_passes_reverification() -> None:
    alice = FaceDetectionResult(bbox=(50, 50, 200, 200), confidence=0.99, embedding=_basis_vec(0))
    rev = _make_reverifier([[alice], [alice]], interval=2, max_failures=2)

    assert rev.check_frame(_dummy_frame()).ok is True  # frame 1 skipped
    res2 = rev.check_frame(_dummy_frame())  # frame 2 checked -> Alice
    assert res2.checked_this_frame is True
    assert res2.ok is True


def test_takeover_by_another_enrolled_student_fails_immediately() -> None:
    bob = FaceDetectionResult(bbox=(50, 50, 200, 200), confidence=0.99, embedding=_basis_vec(1))
    rev = _make_reverifier([[bob]], interval=1, max_failures=3)

    res = rev.check_frame(_dummy_frame())
    assert res.ok is False
    assert "Identity changed" in res.reason


def test_unknown_person_and_face_disappear_fail_after_tolerance() -> None:
    unknown = FaceDetectionResult(bbox=(50, 50, 200, 200), confidence=0.99, embedding=_basis_vec(10))
    rev = _make_reverifier([[unknown], [unknown]], interval=1, max_failures=2)
    assert rev.check_frame(_dummy_frame()).ok is True  # 1st miss within tolerance
    res2 = rev.check_frame(_dummy_frame())
    assert res2.ok is False  # 2nd miss exceeds tolerance

    rev_lost = _make_reverifier([[], []], interval=1, max_failures=2)
    assert rev_lost.check_frame(_dummy_frame()).ok is True
    res_lost = rev_lost.check_frame(_dummy_frame())
    assert res_lost.ok is False
    assert "disappeared" in res_lost.reason.lower()


def test_recognizer_error_is_not_silently_skipped() -> None:
    rec = FaceDetectorRecognizer(RecognitionConfig())
    rec.get_all_faces = MagicMock(side_effect=RuntimeError("ONNX failure"))  # type: ignore[method-assign]
    rev = IdentityReverifier(
        expected_student_id="S001",
        recognizer=rec,
        enrolled_embeddings={"S001": ("Alice", [_basis_vec(0)])},
        interval_frames=1,
        max_failures=2,
    )
    res = rev.check_frame(_dummy_frame())
    assert res.ok is False
    assert "error" in res.reason.lower()
