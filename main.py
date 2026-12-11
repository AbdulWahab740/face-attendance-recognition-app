"""Application entry point and end-to-end attendance workflow for SmartAttend AI."""

from __future__ import annotations

import argparse
import importlib
import logging
import sys
import time
from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np

from camera import CameraCapture, CameraDisconnectedError, CameraUnavailableError
from challenge import ChallengeState, LivenessChallenge
from config import DEFAULT_CONFIG, AppConfig, ensure_directories, setup_logging
from database import DatabaseError, DatabaseManager
from detector_recognizer import (
    FaceDetectorRecognizer,
    IdentityReverifier,
    IdentityVerifier,
    ModelInitializationError,
    RecognitionStatus,
)
from hardware import HardwareController
from liveness import LivenessDetector, LivenessInitializationError
from quality import QualityChecker, QualityStatus, TemporaryFaceDetector

logger = logging.getLogger(__name__)

INTERNAL_MODULES: tuple[str, ...] = (
    "config",
    "camera",
    "quality",
    "detector_recognizer",
    "liveness",
    "challenge",
    "database",
    "hardware",
    "enroll",
    "evaluate",
)

EXTERNAL_DEPENDENCIES: tuple[tuple[str, str], ...] = (
    ("cv2", "opencv-python"),
    ("numpy", "numpy"),
    ("insightface", "insightface"),
    ("onnxruntime", "onnxruntime"),
    ("mediapipe", "mediapipe"),
    ("serial", "pyserial"),
)


class AppStage(str, Enum):
    """High-level states of the integrated attendance pipeline."""

    WAITING_FOR_IDENTITY = "WAITING_FOR_IDENTITY"
    LIVENESS_CHALLENGE = "LIVENESS_CHALLENGE"
    COOLDOWN = "COOLDOWN"


@dataclass(frozen=True)
class PipelineFrameOutput:
    """UI rendering state produced for a single processed frame."""

    stage: AppStage
    status_text: str
    sub_text: str
    color_bgr: tuple[int, int, int]
    boxes: list[tuple[int, int, int, int]]


class AttendanceSessionRunner:
    """Coordinates recognition, randomized liveness, re-verification, DB, and ESP32."""

    def __init__(
        self,
        session_id: str,
        db: DatabaseManager,
        recognizer: FaceDetectorRecognizer,
        liveness_detector: LivenessDetector,
        hardware: HardwareController,
        config: AppConfig = DEFAULT_CONFIG,
        cooldown_sec: float = 2.5,
    ) -> None:
        self.session_id = session_id
        self.db = db
        self.recognizer = recognizer
        self.liveness_detector = liveness_detector
        self.hardware = hardware
        self.config = config
        self.cooldown_sec = cooldown_sec

        self.enrolled = self.db.get_all_embeddings()
        self.quality_checker = QualityChecker(config.quality)
        self.verifier = IdentityVerifier(config.recognition.consecutive_votes_required)
        self.challenge = LivenessChallenge(config.liveness)

        self.stage = AppStage.WAITING_FOR_IDENTITY
        self._active_student_id: str | None = None
        self._active_student_name: str | None = None
        self._reverifier: IdentityReverifier | None = None
        self._cooldown_until: float = 0.0
        self._cooldown_text: str = ""
        self._cooldown_color: tuple[int, int, int] = (0, 200, 0)

    def _enter_cooldown(self, text: str, color_bgr: tuple[int, int, int]) -> PipelineFrameOutput:
        self.stage = AppStage.COOLDOWN
        self._cooldown_until = time.monotonic() + self.cooldown_sec
        self._cooldown_text = text
        self._cooldown_color = color_bgr
        self._active_student_id = None
        self._active_student_name = None
        self._reverifier = None
        self.verifier.reset()
        self.challenge.reset()
        return PipelineFrameOutput(
            stage=self.stage,
            status_text=text,
            sub_text="Returning to waiting state...",
            color_bgr=color_bgr,
            boxes=[],
        )

    def process_frame(self, frame: np.ndarray) -> PipelineFrameOutput:
        """Process one BGR frame through the end-to-end attendance state machine."""
        if self.stage == AppStage.COOLDOWN:
            if time.monotonic() < self._cooldown_until:
                return PipelineFrameOutput(
                    stage=self.stage,
                    status_text=self._cooldown_text,
                    sub_text="Please step aside for next student",
                    color_bgr=self._cooldown_color,
                    boxes=[],
                )
            self.stage = AppStage.WAITING_FOR_IDENTITY

        if self.stage == AppStage.WAITING_FOR_IDENTITY:
            faces = self.recognizer.get_all_faces(frame)
            boxes = [f.bbox for f in faces]
            q_res = self.quality_checker.evaluate(frame, boxes)

            if not q_res.is_acceptable:
                self.verifier.reset()
                if q_res.status == QualityStatus.NO_FACE:
                    msg = RecognitionStatus.NO_FACE.value
                elif q_res.status == QualityStatus.MULTIPLE_FACES:
                    msg = RecognitionStatus.MULTIPLE_FACES.value
                else:
                    msg = f"{RecognitionStatus.POOR_QUALITY.value}: {q_res.message}"
                return PipelineFrameOutput(
                    stage=self.stage,
                    status_text=msg,
                    sub_text=f"Session: {self.session_id}",
                    color_bgr=(0, 0, 255),
                    boxes=boxes,
                )

            match = self.recognizer.match_embedding(faces[0].embedding, self.enrolled)
            decision = self.verifier.update(match)
            if not decision.verified:
                if decision.status == RecognitionStatus.VERIFYING.value:
                    return PipelineFrameOutput(
                        stage=self.stage,
                        status_text=f"Verifying identity ({decision.votes}/{decision.required_votes})",
                        sub_text="Hold still",
                        color_bgr=(0, 200, 255),
                        boxes=boxes,
                    )
                return PipelineFrameOutput(
                    stage=self.stage,
                    status_text=f"{decision.status} (score={decision.score:.2f})",
                    sub_text=f"Session: {self.session_id}",
                    color_bgr=(0, 0, 255),
                    boxes=boxes,
                )

            # Identity verified -> start randomized active liveness challenge
            self._active_student_id = decision.student_id
            self._active_student_name = decision.student_name
            self._reverifier = IdentityReverifier(
                expected_student_id=decision.student_id or "",
                recognizer=self.recognizer,
                enrolled_embeddings=self.enrolled,
                interval_frames=self.config.recognition.reverify_interval_frames,
                max_failures=self.config.recognition.reverify_max_failures,
            )
            ch_status = self.challenge.start()
            self.stage = AppStage.LIVENESS_CHALLENGE
            return PipelineFrameOutput(
                stage=self.stage,
                status_text=f"Hello {self._active_student_name} ({self._active_student_id})",
                sub_text=f"{ch_status.message} ({ch_status.remaining_sec:.1f}s)",
                color_bgr=(0, 200, 255),
                boxes=boxes,
            )

        # Stage == LIVENESS_CHALLENGE
        assert self._reverifier is not None and self._active_student_id is not None
        measurement = self.liveness_detector.process_frame(frame)
        ch_status = self.challenge.update(measurement)

        force_reverify = ch_status.state == ChallengeState.SUCCESS
        reverify = self._reverifier.check_frame(frame, force=force_reverify)

        if not reverify.ok:
            logger.warning(
                "Attempt failed for student=%s during liveness: %s",
                self._active_student_id,
                reverify.reason,
            )
            self.hardware.send_fail()
            return self._enter_cooldown(f"FAIL: {reverify.reason}", (0, 0, 255))

        if ch_status.state in (ChallengeState.FAILED, ChallengeState.TIMEOUT):
            logger.warning(
                "Liveness failed for student=%s: %s",
                self._active_student_id,
                ch_status.message,
            )
            self.hardware.send_fail()
            return self._enter_cooldown(f"FAIL: {ch_status.message}", (0, 0, 255))

        if ch_status.state == ChallengeState.SUCCESS:
            recorded = self.db.record_attendance(
                student_id=self._active_student_id,
                session_id=self.session_id,
                liveness_result="PASS",
            )
            self.hardware.send_ok()
            if recorded:
                msg = f"PASS: Attendance marked for {self._active_student_name} ({self._active_student_id})"
            else:
                msg = f"ALREADY MARKED: {self._active_student_name} ({self._active_student_id})"
            return self._enter_cooldown(msg, (0, 200, 0))

        yaw_txt = f"{measurement.yaw_deg:.1f}deg" if measurement.yaw_deg is not None else "N/A"
        bl_txt = f"{measurement.blink_left:.2f}" if measurement.blink_left is not None else "N/A"
        br_txt = f"{measurement.blink_right:.2f}" if measurement.blink_right is not None else "N/A"
        return PipelineFrameOutput(
            stage=self.stage,
            status_text=f"Student: {self._active_student_name} ({self._active_student_id})",
            sub_text=f"{ch_status.message} ({ch_status.remaining_sec:.1f}s) | Yaw:{yaw_txt} Blink:{bl_txt}/{br_txt}",
            color_bgr=(0, 200, 255),
            boxes=[],
        )


def run_health_check() -> bool:
    """Verify Python version, local directories, internal modules, and external dependencies."""
    ensure_directories()

    py_ver = sys.version_info
    logger.info("Python version: %d.%d.%d", py_ver.major, py_ver.minor, py_ver.micro)
    if (py_ver.major, py_ver.minor) not in ((3, 10), (3, 11)):
        logger.warning(
            "Recommended Python version is 3.10 or 3.11; currently running %d.%d.",
            py_ver.major,
            py_ver.minor,
        )

    all_ok = True

    for module_name in INTERNAL_MODULES:
        try:
            importlib.import_module(module_name)
            logger.info("Internal module OK: %s", module_name)
        except Exception as exc:
            logger.error("Internal module FAILED: %s (%s)", module_name, exc)
            all_ok = False

    for import_name, package_name in EXTERNAL_DEPENDENCIES:
        try:
            importlib.import_module(import_name)
            logger.info("Dependency OK: %s (%s)", package_name, import_name)
        except Exception as exc:
            logger.warning(
                "Dependency MISSING or failed to import: %s (%s) -> %s",
                package_name,
                import_name,
                exc,
            )
            all_ok = False

    if all_ok:
        logger.info("Health check passed: all modules and dependencies are available.")
    else:
        logger.warning("Health check incomplete: one or more dependencies are missing.")

    return all_ok


def run_quality_preview() -> int:
    """Run live webcam preview with Phase 2 image-quality checks (no recognition)."""
    checker = QualityChecker(DEFAULT_CONFIG.quality)
    detector = TemporaryFaceDetector()

    try:
        with CameraCapture(DEFAULT_CONFIG.camera) as cam:
            logger.info("Camera preview started. Press 'q' or ESC to quit.")
            while True:
                frame = cam.read_frame()
                boxes = detector.detect(frame)
                result = checker.evaluate(frame, boxes)

                display = frame.copy()
                box_color = (0, 200, 0) if result.is_acceptable else (0, 0, 255)
                for x1, y1, x2, y2 in boxes:
                    cv2.rectangle(display, (x1, y1), (x2, y2), box_color, 2)

                cv2.putText(display, "PREVIEW MODE - QUALITY CHECK ONLY", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
                cv2.putText(display, f"Status: {result.message}", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.65, box_color, 2)
                cv2.imshow("SmartAttend AI - Quality Preview", display)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
    except (CameraUnavailableError, CameraDisconnectedError) as exc:
        logger.error("Preview error: %s", exc)
        return 1
    except KeyboardInterrupt:
        logger.info("Preview interrupted by user.")
    finally:
        cv2.destroyAllWindows()
    return 0


def run_recognition_mode() -> int:
    """Run Phase 4 live identity verification (no liveness challenge or attendance)."""
    db = DatabaseManager()
    recognizer = FaceDetectorRecognizer(DEFAULT_CONFIG.recognition)
    checker = QualityChecker(DEFAULT_CONFIG.quality)
    verifier = IdentityVerifier(DEFAULT_CONFIG.recognition.consecutive_votes_required)

    try:
        db.connect()
        db.initialize_schema()
        enrolled = db.get_all_embeddings()
        recognizer.initialize()

        with CameraCapture(DEFAULT_CONFIG.camera) as cam:
            logger.info("Identity verification started. Press 'q' or ESC to quit.")
            while True:
                t_start = time.perf_counter()
                frame = cam.read_frame()
                faces = recognizer.get_all_faces(frame)
                boxes = [face.bbox for face in faces]
                q_res = checker.evaluate(frame, boxes)

                color = (0, 0, 255)
                if not q_res.is_acceptable:
                    verifier.reset()
                    status_text = q_res.message
                else:
                    match = recognizer.match_embedding(faces[0].embedding, enrolled)
                    decision = verifier.update(match)
                    if decision.verified:
                        status_text = f"{decision.status}: {decision.student_id} - {decision.student_name}"
                        color = (0, 200, 0)
                    elif decision.status == RecognitionStatus.VERIFYING.value:
                        status_text = f"{decision.status} ({decision.votes}/{decision.required_votes})"
                        color = (0, 200, 255)
                    else:
                        status_text = f"{decision.status} (score={decision.score:.2f})"

                latency_ms = (time.perf_counter() - t_start) * 1000.0
                display = frame.copy()
                for x1, y1, x2, y2 in boxes:
                    cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                cv2.putText(display, status_text, (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                cv2.putText(display, f"Latency: {latency_ms:.1f} ms", (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.imshow("SmartAttend AI - Identity Verification", display)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
    except (ModelInitializationError, CameraUnavailableError, CameraDisconnectedError, DatabaseError) as exc:
        logger.error("Recognition mode failed: %s", exc)
        return 1
    except KeyboardInterrupt:
        logger.info("Recognition mode interrupted by user.")
    finally:
        cv2.destroyAllWindows()
        db.close()
    return 0


def run_liveness_diagnostic() -> int:
    """Run Phase 5 MediaPipe liveness diagnostic mode."""
    detector = LivenessDetector(DEFAULT_CONFIG.liveness)
    try:
        detector.initialize()
        with CameraCapture(DEFAULT_CONFIG.camera) as cam:
            logger.info("Liveness diagnostic started. Press 'q' or ESC to quit.")
            while True:
                frame = cam.read_frame()
                m = detector.process_frame(frame)
                display = frame.copy()
                color = (0, 200, 0) if m.face_tracked else (0, 0, 255)
                yaw_str = f"{m.yaw_deg:.1f} deg" if m.yaw_deg is not None else "N/A"
                bl_str = f"{m.blink_left:.2f}" if m.blink_left is not None else "N/A"
                br_str = f"{m.blink_right:.2f}" if m.blink_right is not None else "N/A"
                cv2.putText(display, f"Tracked: {m.face_tracked} | Dir: {m.head_direction.value} | Yaw: {yaw_str}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                cv2.putText(display, f"Blink L/R: {bl_str}/{br_str} | Blinking: {m.is_blinking}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                cv2.imshow("SmartAttend AI - Liveness Diagnostic", display)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
    except (LivenessInitializationError, CameraUnavailableError, CameraDisconnectedError) as exc:
        logger.error("Liveness diagnostic failed: %s", exc)
        return 1
    except KeyboardInterrupt:
        logger.info("Liveness diagnostic interrupted by user.")
    finally:
        detector.close()
        cv2.destroyAllWindows()
    return 0


def run_attendance_app(session_id: str) -> int:
    """Run the complete integrated SmartAttend AI attendance system."""
    ensure_directories()
    db = DatabaseManager()
    recognizer = FaceDetectorRecognizer(DEFAULT_CONFIG.recognition)
    liveness_detector = LivenessDetector(DEFAULT_CONFIG.liveness)
    hardware = HardwareController(DEFAULT_CONFIG.hardware)

    try:
        db.connect()
        db.initialize_schema()
        recognizer.initialize()
        liveness_detector.initialize()
        hardware.connect()

        runner = AttendanceSessionRunner(
            session_id=session_id,
            db=db,
            recognizer=recognizer,
            liveness_detector=liveness_detector,
            hardware=hardware,
            config=DEFAULT_CONFIG,
        )

        with CameraCapture(DEFAULT_CONFIG.camera) as cam:
            logger.info("SmartAttend AI running (session=%s). Press 'q' or ESC to quit.", session_id)
            while True:
                frame = cam.read_frame()
                out = runner.process_frame(frame)

                display = frame.copy()
                for x1, y1, x2, y2 in out.boxes:
                    cv2.rectangle(display, (x1, y1), (x2, y2), out.color_bgr, 2)

                hw_state = "ESP32: CONNECTED" if hardware.is_connected else "ESP32: DISCONNECTED"
                cv2.putText(display, f"SmartAttend AI | Session: {session_id} | {hw_state}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                cv2.putText(display, out.status_text, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, out.color_bgr, 2)
                cv2.putText(display, out.sub_text, (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

                cv2.imshow("SmartAttend AI", display)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
    except (
        ModelInitializationError,
        LivenessInitializationError,
        CameraUnavailableError,
        CameraDisconnectedError,
        DatabaseError,
    ) as exc:
        logger.error("Application stopped due to error: %s", exc)
        return 1
    except KeyboardInterrupt:
        logger.info("Application interrupted by user.")
    finally:
        cv2.destroyAllWindows()
        liveness_detector.close()
        hardware.disconnect()
        db.close()

    return 0


def view_attendance_records(session_id: str | None) -> int:
    """Print attendance records from SQLite."""
    db = DatabaseManager()
    try:
        db.connect()
        db.initialize_schema()
        records = db.get_attendance(session_id=session_id)
        if not records:
            print("No attendance records found.")
            return 0
        print(f"{'ID':<5} {'Student ID':<14} {'Session':<14} {'Timestamp':<26} {'Liveness'}")
        print("-" * 72)
        for rec in records:
            print(f"{rec.id:<5} {rec.student_id:<14} {rec.session_id:<14} {rec.timestamp:<26} {rec.liveness_result}")
        return 0
    except DatabaseError as exc:
        logger.error("Failed to view attendance: %s", exc)
        return 1
    finally:
        db.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="SmartAttend AI")
    parser.add_argument("--health-check", action="store_true", help="Verify environment and dependencies.")
    parser.add_argument("--preview", action="store_true", help="Run Phase 2 quality preview mode.")
    parser.add_argument("--recognize", action="store_true", help="Run Phase 4 recognition-only mode.")
    parser.add_argument("--liveness-diag", action="store_true", help="Run Phase 5 liveness diagnostic mode.")
    parser.add_argument("--view-attendance", action="store_true", help="Print recorded attendance rows.")
    parser.add_argument("--session", default=DEFAULT_CONFIG.default_session_id, help="Attendance session ID.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run SmartAttend AI."""
    setup_logging()
    args = parse_args(argv)

    if args.health_check:
        return 0 if run_health_check() else 1
    if args.preview:
        return run_quality_preview()
    if args.recognize:
        return run_recognition_mode()
    if args.liveness_diag:
        return run_liveness_diagnostic()
    if args.view_attendance:
        return view_attendance_records(args.session)

    return run_attendance_app(args.session)


if __name__ == "__main__":
    raise SystemExit(main())
