"""End-to-end integration tests for Phase 9 AttendanceSessionRunner."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from challenge import ChallengeAction
from config import AppConfig, LivenessConfig, QualityConfig, RecognitionConfig
from database import DatabaseManager
from detector_recognizer import FaceDetectionResult, FaceDetectorRecognizer
from liveness import HeadDirection, LivenessMeasurement
from main import AppStage, AttendanceSessionRunner


def _sharp_frame() -> np.ndarray:
    y_idx, x_idx = np.indices((480, 640))
    pattern = ((x_idx // 4 + y_idx // 4) % 2) * 40 - 20
    channel = np.clip(128 + pattern, 0, 255).astype(np.uint8)
    return np.stack([channel, channel, channel], axis=-1)


def _basis_vec(index: int) -> np.ndarray:
    vec = np.zeros(512, dtype=np.float32)
    vec[index] = 1.0
    return vec


def _meas(direction: HeadDirection = HeadDirection.CENTER, blinking: bool = False) -> LivenessMeasurement:
    return LivenessMeasurement(
        face_tracked=True,
        yaw_deg=0.0,
        head_direction=direction,
        blink_left=0.8 if blinking else 0.05,
        blink_right=0.8 if blinking else 0.05,
        is_blinking=blinking,
    )


def test_end_to_end_attendance_and_duplicate_prevention(tmp_path: Path) -> None:
    db_file = tmp_path / "e2e.db"
    cfg = AppConfig(
        quality=QualityConfig(min_face_size_px=100, min_laplacian_var=50.0),
        recognition=RecognitionConfig(
            similarity_threshold=0.45,
            second_best_margin=0.08,
            consecutive_votes_required=3,
            reverify_interval_frames=2,
            reverify_max_failures=2,
        ),
        liveness=LivenessConfig(hold_frames_required=2, action_timeout_sec=10.0),
    )

    with DatabaseManager(db_file) as db:
        db.add_student("S001", "Alice", [_basis_vec(0)])
        rec = FaceDetectorRecognizer(cfg.recognition)
        rec._app = MagicMock()
        rec._initialized = True
        alice_face = FaceDetectionResult(bbox=(100, 100, 280, 280), confidence=0.99, embedding=_basis_vec(0))
        rec.get_all_faces = MagicMock(return_value=[alice_face])  # type: ignore[method-assign]

        liveness_det = MagicMock()
        hardware = MagicMock()
        hardware.is_connected = True

        runner = AttendanceSessionRunner(
            session_id="CS101",
            db=db,
            recognizer=rec,
            liveness_detector=liveness_det,
            hardware=hardware,
            config=cfg,
            cooldown_sec=0.0,
        )

        frame = _sharp_frame()
        # 3 consecutive frames verify identity and start challenge
        for _ in range(2):
            out = runner.process_frame(frame)
            assert out.stage == AppStage.WAITING_FOR_IDENTITY
        out = runner.process_frame(frame)
        assert out.stage == AppStage.LIVENESS_CHALLENGE

        # Force deterministic sequence for test
        runner.challenge.start([ChallengeAction.TURN_LEFT, ChallengeAction.BLINK])
        liveness_det.process_frame.side_effect = [
            _meas(HeadDirection.LEFT),
            _meas(HeadDirection.LEFT),
            _meas(HeadDirection.CENTER),
            _meas(HeadDirection.CENTER),
            _meas(HeadDirection.CENTER, blinking=True),
            _meas(HeadDirection.CENTER, blinking=True),
        ]

        for _ in range(6):
            out = runner.process_frame(frame)

        assert out.stage == AppStage.COOLDOWN
        assert "PASS" in out.status_text
        hardware.send_ok.assert_called_once()
        assert len(db.get_attendance("CS101")) == 1
        assert db.record_attendance("S001", "CS101", "PASS") is False


def test_end_to_end_identity_takeover_fails_and_sends_fail(tmp_path: Path) -> None:
    db_file = tmp_path / "e2e_fail.db"
    cfg = AppConfig(
        quality=QualityConfig(min_face_size_px=100, min_laplacian_var=50.0),
        recognition=RecognitionConfig(
            consecutive_votes_required=2,
            reverify_interval_frames=1,
            reverify_max_failures=1,
        ),
        liveness=LivenessConfig(hold_frames_required=2),
    )

    with DatabaseManager(db_file) as db:
        db.add_student("S001", "Alice", [_basis_vec(0)])
        db.add_student("S002", "Bob", [_basis_vec(1)])
        rec = FaceDetectorRecognizer(cfg.recognition)
        rec._app = MagicMock()
        rec._initialized = True
        alice_face = FaceDetectionResult(bbox=(100, 100, 280, 280), confidence=0.99, embedding=_basis_vec(0))
        bob_face = FaceDetectionResult(bbox=(100, 100, 280, 280), confidence=0.99, embedding=_basis_vec(1))
        rec.get_all_faces = MagicMock(side_effect=[[alice_face], [alice_face], [bob_face]])  # type: ignore[method-assign]

        liveness_det = MagicMock()
        liveness_det.process_frame.return_value = _meas(HeadDirection.CENTER)
        hardware = MagicMock()

        runner = AttendanceSessionRunner(
            session_id="CS101",
            db=db,
            recognizer=rec,
            liveness_detector=liveness_det,
            hardware=hardware,
            config=cfg,
            cooldown_sec=0.0,
        )

        frame = _sharp_frame()
        runner.process_frame(frame)
        runner.process_frame(frame)  # Verified Alice, enters challenge
        out = runner.process_frame(frame)  # Bob appears -> re-verification fails

        assert out.stage == AppStage.COOLDOWN
        assert "FAIL" in out.status_text
        hardware.send_fail.assert_called_once()
        assert len(db.get_attendance("CS101")) == 0
