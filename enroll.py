"""Student enrollment workflow for SmartAttend AI."""

from __future__ import annotations

import logging
import time

import cv2
import numpy as np

from camera import CameraCapture, CameraDisconnectedError, CameraUnavailableError
from config import DEFAULT_CONFIG, AppConfig, setup_logging
from database import DatabaseError, DatabaseManager, DuplicateStudentError
from detector_recognizer import FaceDetectorRecognizer, ModelInitializationError
from quality import QualityChecker

logger = logging.getLogger(__name__)

POSE_PROMPTS: tuple[str, ...] = (
    "Look straight at the camera",
    "Turn head slightly LEFT",
    "Turn head slightly RIGHT",
    "Tilt head slightly UP",
    "Tilt head slightly DOWN",
    "Change lighting/angle slightly",
    "Look straight at the camera",
)


def enroll_student(
    student_id: str,
    name: str,
    config: AppConfig = DEFAULT_CONFIG,
    target_samples: int | None = None,
) -> bool:
    """Capture quality-checked webcam samples and store ArcFace embeddings in SQLite.

    Original face photographs are never saved permanently.
    """
    clean_id = student_id.strip()
    clean_name = name.strip()
    if not clean_id or not clean_name:
        logger.error("Both student ID and name are required.")
        return False

    desired_samples = target_samples or config.enrollment.target_samples
    if not (config.enrollment.min_samples <= desired_samples <= config.enrollment.max_samples):
        raise ValueError(
            f"target_samples must be between {config.enrollment.min_samples} "
            f"and {config.enrollment.max_samples}."
        )

    db = DatabaseManager()
    recognizer = FaceDetectorRecognizer(config.recognition)
    quality_checker = QualityChecker(config.quality)

    try:
        db.connect()
        db.initialize_schema()

        if db.student_exists(clean_id):
            logger.error("Enrollment rejected: student ID '%s' already exists.", clean_id)
            return False

        recognizer.initialize()

        collected_embeddings: list[np.ndarray] = []
        last_capture_time = 0.0

        with CameraCapture(config.camera) as cam:
            logger.info(
                "Starting enrollment for '%s' (%s). Target samples: %d. Press 'q' to cancel.",
                clean_id,
                clean_name,
                desired_samples,
            )
            while len(collected_embeddings) < desired_samples:
                frame = cam.read_frame()
                faces = recognizer.get_all_faces(frame)
                boxes = [face.bbox for face in faces]
                q_res = quality_checker.evaluate(frame, boxes)

                now = time.monotonic()
                prompt_idx = min(len(collected_embeddings), len(POSE_PROMPTS) - 1)
                pose_hint = POSE_PROMPTS[prompt_idx]

                captured_this_frame = False
                if (
                    q_res.is_acceptable
                    and len(faces) == 1
                    and (now - last_capture_time) >= config.enrollment.min_sample_interval_sec
                ):
                    collected_embeddings.append(faces[0].embedding)
                    last_capture_time = now
                    captured_this_frame = True
                    logger.info(
                        "Captured sample %d/%d for student '%s'.",
                        len(collected_embeddings),
                        desired_samples,
                        clean_id,
                    )

                display = frame.copy()
                color = (0, 200, 0) if q_res.is_acceptable else (0, 0, 255)
                for x1, y1, x2, y2 in boxes:
                    cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)

                cv2.putText(
                    display,
                    f"Enrolling: {clean_id} - {clean_name}",
                    (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2,
                )
                cv2.putText(
                    display,
                    f"Progress: {len(collected_embeddings)}/{desired_samples} | {pose_hint}",
                    (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                )
                status_text = "Sample captured!" if captured_this_frame else q_res.message
                cv2.putText(
                    display,
                    f"Quality: {status_text}",
                    (10, 85),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )

                cv2.imshow("SmartAttend AI - Student Enrollment", display)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    logger.warning("Enrollment cancelled by operator.")
                    return False

        if len(collected_embeddings) < config.enrollment.min_samples:
            logger.error("Enrollment failed: insufficient samples collected.")
            return False

        db.add_student(clean_id, clean_name, collected_embeddings)
        logger.info(
            "Enrollment SUCCESS: student '%s' (%s) saved with %d embeddings.",
            clean_id,
            clean_name,
            len(collected_embeddings),
        )
        return True

    except (DuplicateStudentError, ModelInitializationError, CameraUnavailableError, CameraDisconnectedError, DatabaseError) as exc:
        logger.error("Enrollment failed: %s", exc)
        return False
    finally:
        cv2.destroyAllWindows()
        db.close()


def main() -> int:
    """Interactive CLI for enrolling a student."""
    setup_logging()
    print("=== SmartAttend AI — Student Enrollment ===")
    student_id = input("Enter Student ID: ").strip()
    name = input("Enter Student Name: ").strip()

    success = enroll_student(student_id=student_id, name=name)
    if success:
        print(f"Enrollment succeeded for {student_id} ({name}).")
        return 0
    print(f"Enrollment failed for {student_id} ({name}). Check logs above.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
