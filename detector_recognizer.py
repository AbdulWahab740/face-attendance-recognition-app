"""InsightFace detection and ArcFace embedding extraction for SmartAttend AI.

Note: InsightFace pretrained models (including ``buffalo_l``) are subject to
non-commercial research-use licensing restrictions. This module is intended for
academic prototype use only.
"""

from __future__ import annotations

import logging
import os
import sys
from types import ModuleType
from pathlib import Path
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Sequence

import numpy as np

from config import RecognitionConfig

logger = logging.getLogger(__name__)


class ModelInitializationError(RuntimeError):
    """Raised when InsightFace cannot be imported, downloaded, or initialized."""


def _prepare_vercel_scikit_image_compat() -> None:
    """Provide InsightFace's small alignment dependency without scikit-image.

    InsightFace's face alignment path only needs a 2D similarity transform.
    Supplying that operation with NumPy avoids bundling scikit-image and SciPy
    into the constrained Vercel function.
    """
    if not os.getenv("VERCEL"):
        return

    class SimilarityTransform:
        def __init__(self, scale=None, rotation=None, translation=None):
            self.params = np.eye(3, dtype=np.float64)
            if scale is not None:
                self.params[:2, :2] *= float(scale)
            if rotation is not None:
                angle = float(rotation)
                c, s = np.cos(angle), np.sin(angle)
                self.params[:2, :2] = [[c, -s], [s, c]] @ self.params[:2, :2]
            if translation is not None:
                self.params[:2, 2] = np.asarray(translation, dtype=np.float64)

        def estimate(self, source, destination):
            src = np.asarray(source, dtype=np.float64)
            dst = np.asarray(destination, dtype=np.float64)
            if src.ndim != 2 or src.shape[1] != 2 or src.shape != dst.shape or len(src) < 2:
                raise ValueError("Similarity transform needs matching Nx2 point arrays.")
            src_mean, dst_mean = src.mean(axis=0), dst.mean(axis=0)
            src_centered, dst_centered = src - src_mean, dst - dst_mean
            denom = float(np.sum(src_centered * src_centered))
            if denom <= 0.0:
                raise ValueError("Cannot estimate transform from identical source points.")
            real = float(np.sum(src_centered * dst_centered)) / denom
            imag = float(np.sum(src_centered[:, 0] * dst_centered[:, 1] - src_centered[:, 1] * dst_centered[:, 0])) / denom
            linear = np.asarray([[real, -imag], [imag, real]], dtype=np.float64)
            self.params = np.eye(3, dtype=np.float64)
            self.params[:2, :2] = linear
            self.params[:2, 2] = dst_mean - linear @ src_mean
            return True

        def __add__(self, other):
            combined = SimilarityTransform()
            combined.params = other.params @ self.params
            return combined

    transform_module = ModuleType("skimage.transform")
    transform_module.SimilarityTransform = SimilarityTransform
    skimage_module = ModuleType("skimage")
    skimage_module.transform = transform_module
    sys.modules["skimage.transform"] = transform_module
    sys.modules["skimage"] = skimage_module


class RecognitionStatus(str, Enum):
    """Clear status messages for the identity-verification stage."""

    NO_ENROLLED_STUDENTS = "No enrolled students"
    NO_FACE = "No face detected"
    MULTIPLE_FACES = "Multiple faces detected"
    POOR_QUALITY = "Poor image quality"
    UNKNOWN = "Unknown person"
    AMBIGUOUS = "Ambiguous match"
    VERIFYING = "Verifying identity"
    VERIFIED = "Identity verified"


@dataclass(frozen=True)
class FaceDetectionResult:
    """Structured output for a single detected face."""

    bbox: tuple[int, int, int, int]
    confidence: float
    embedding: np.ndarray


@dataclass(frozen=True)
class RecognitionMatch:
    """Result of comparing a face embedding against enrolled students."""

    student_id: str | None
    student_name: str | None
    score: float
    second_best_score: float
    is_match: bool
    status: str


@dataclass(frozen=True)
class IdentityDecision:
    """Result of multi-frame consecutive voting for identity verification."""

    verified: bool
    student_id: str | None
    student_name: str | None
    votes: int
    required_votes: int
    status: str
    score: float


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two L2-normalized 1D embedding vectors."""
    a = normalize_embedding(vec_a)
    b = normalize_embedding(vec_b)
    return float(np.dot(a, b))


def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    """Return an L2-normalized 1D float32 ArcFace embedding vector."""
    vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
    if vec.size == 0:
        raise ValueError("Embedding vector is empty.")
    norm = float(np.linalg.norm(vec))
    if norm <= 0.0 or not np.isfinite(norm):
        raise ValueError("Embedding vector has invalid zero or non-finite norm.")
    return vec / norm


class FaceDetectorRecognizer:
    """Wrapper around InsightFace buffalo_l for face detection and recognition."""

    def __init__(self, config: RecognitionConfig | None = None) -> None:
        self.config = config or RecognitionConfig()
        self._app: Any = None
        self._initialized = False

    @property
    def is_initialized(self) -> bool:
        """Return True when the InsightFace pipeline is ready."""
        return self._initialized and self._app is not None

    def initialize(self) -> None:
        """Load the InsightFace buffalo_l pipeline on CPU."""
        if self.is_initialized:
            return

        try:
            _prepare_vercel_scikit_image_compat()
            from insightface.app import FaceAnalysis
        except ImportError as exc:
            raise ModelInitializationError(
                "InsightFace is not installed. Install it in your Python 3.10/3.11 "
                "virtual environment (`pip install insightface onnxruntime`)."
            ) from exc

        try:
            logger.info(
                "Initializing InsightFace '%s' with providers=%s...",
                self.config.model_name,
                self.config.onnx_providers,
            )
            app = FaceAnalysis(
                name=self.config.model_name,
                root=os.getenv(
                    "INSIGHTFACE_HOME",
                    "/tmp/.insightface" if os.getenv("VERCEL") else str(Path.home() / ".insightface"),
                ),
                providers=list(self.config.onnx_providers),
                allowed_modules=["detection", "recognition"],
            )
            # ctx_id=-1 selects CPU execution in InsightFace; 320x320 speeds up CPU detection.
            app.prepare(ctx_id=-1, det_size=(320, 320))
            self._app = app
            self._initialized = True
            logger.info("InsightFace '%s' initialized successfully.", self.config.model_name)
        except Exception as exc:
            self._app = None
            self._initialized = False
            raise ModelInitializationError(
                f"Failed to initialize InsightFace model '{self.config.model_name}': {exc}. "
                "Ensure the model files can be downloaded and extracted under INSIGHTFACE_HOME."
            ) from exc

    def get_all_faces(self, frame: np.ndarray) -> list[FaceDetectionResult]:
        """Detect all faces in a BGR frame and return normalized 512-d embeddings."""
        if not self.is_initialized:
            raise ModelInitializationError(
                "FaceDetectorRecognizer is not initialized. Call initialize() first."
            )
        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty or None.")

        raw_faces = self._app.get(frame)
        results: list[FaceDetectionResult] = []
        for face in raw_faces:
            bbox_raw = face.bbox
            bbox = (
                int(round(float(bbox_raw[0]))),
                int(round(float(bbox_raw[1]))),
                int(round(float(bbox_raw[2]))),
                int(round(float(bbox_raw[3]))),
            )
            confidence = float(getattr(face, "det_score", 0.0))
            raw_emb = getattr(face, "normed_embedding", None)
            if raw_emb is None:
                raw_emb = getattr(face, "embedding", None)
            if raw_emb is None:
                logger.warning("Detected face without embedding; skipping.")
                continue
            embedding = normalize_embedding(raw_emb)
            results.append(
                FaceDetectionResult(
                    bbox=bbox,
                    confidence=confidence,
                    embedding=embedding,
                )
            )
        return results

    def get_embedding(self, frame: np.ndarray) -> FaceDetectionResult | None:
        """Detect a single face and return its bounding box, confidence, and embedding.

        Returns None if no face or multiple faces are detected.
        """
        faces = self.get_all_faces(frame)
        if len(faces) == 0:
            return None
        if len(faces) > 1:
            logger.warning("Multiple faces (%d) detected in get_embedding(); returning None.", len(faces))
            return None
        return faces[0]

    def match_embedding(
        self,
        embedding: np.ndarray,
        enrolled_embeddings: Mapping[str, tuple[str, Sequence[np.ndarray]]],
    ) -> RecognitionMatch:
        """Compare a candidate embedding against enrolled student embeddings."""
        if not enrolled_embeddings:
            return RecognitionMatch(
                student_id=None,
                student_name=None,
                score=0.0,
                second_best_score=0.0,
                is_match=False,
                status=RecognitionStatus.NO_ENROLLED_STUDENTS.value,
            )

        candidate = normalize_embedding(embedding)
        scored_students: list[tuple[float, str, str]] = []

        for student_id, (student_name, stored_vecs) in enrolled_embeddings.items():
            if not stored_vecs:
                continue
            best_for_student = max(float(np.dot(candidate, normalize_embedding(v))) for v in stored_vecs)
            scored_students.append((best_for_student, student_id, student_name))

        if not scored_students:
            return RecognitionMatch(
                student_id=None,
                student_name=None,
                score=0.0,
                second_best_score=0.0,
                is_match=False,
                status=RecognitionStatus.NO_ENROLLED_STUDENTS.value,
            )

        scored_students.sort(key=lambda item: item[0], reverse=True)
        best_score, best_id, best_name = scored_students[0]
        second_best_score = scored_students[1][0] if len(scored_students) > 1 else 0.0

        if best_score < self.config.similarity_threshold:
            return RecognitionMatch(
                student_id=None,
                student_name=None,
                score=best_score,
                second_best_score=second_best_score,
                is_match=False,
                status=RecognitionStatus.UNKNOWN.value,
            )

        if len(scored_students) > 1 and (best_score - second_best_score) < self.config.second_best_margin:
            return RecognitionMatch(
                student_id=None,
                student_name=None,
                score=best_score,
                second_best_score=second_best_score,
                is_match=False,
                status=RecognitionStatus.AMBIGUOUS.value,
            )

        return RecognitionMatch(
            student_id=best_id,
            student_name=best_name,
            score=best_score,
            second_best_score=second_best_score,
            is_match=True,
            status=RecognitionStatus.VERIFYING.value,
        )


class IdentityVerifier:
    """Requires N consecutive matching frames before accepting a student's identity."""

    def __init__(self, required_votes: int = 5) -> None:
        if required_votes < 1:
            raise ValueError("required_votes must be >= 1.")
        self.required_votes = required_votes
        self._candidate_id: str | None = None
        self._streak: int = 0

    def reset(self) -> None:
        """Clear any in-progress vote streak."""
        self._candidate_id = None
        self._streak = 0

    def update(self, match: RecognitionMatch) -> IdentityDecision:
        """Update consecutive-frame voting with the latest single-frame match."""
        if not match.is_match or match.student_id is None:
            self.reset()
            return IdentityDecision(
                verified=False,
                student_id=None,
                student_name=None,
                votes=0,
                required_votes=self.required_votes,
                status=match.status,
                score=match.score,
            )

        if match.student_id == self._candidate_id:
            self._streak += 1
        else:
            self._candidate_id = match.student_id
            self._streak = 1

        if self._streak >= self.required_votes:
            return IdentityDecision(
                verified=True,
                student_id=match.student_id,
                student_name=match.student_name,
                votes=self._streak,
                required_votes=self.required_votes,
                status=RecognitionStatus.VERIFIED.value,
                score=match.score,
            )

        return IdentityDecision(
            verified=False,
            student_id=None,
            student_name=None,
            votes=self._streak,
            required_votes=self.required_votes,
            status=RecognitionStatus.VERIFYING.value,
            score=match.score,
        )


@dataclass(frozen=True)
class ReverifyResult:
    """Result of periodic identity re-verification during active liveness."""

    ok: bool
    reason: str
    checked_this_frame: bool


class IdentityReverifier:
    """Periodically re-verifies that the same enrolled student stays in front of the camera."""

    def __init__(
        self,
        expected_student_id: str,
        recognizer: FaceDetectorRecognizer,
        enrolled_embeddings: Mapping[str, tuple[str, Sequence[np.ndarray]]],
        interval_frames: int = 5,
        max_failures: int = 2,
    ) -> None:
        if interval_frames < 1:
            raise ValueError("interval_frames must be >= 1.")
        if max_failures < 1:
            raise ValueError("max_failures must be >= 1.")
        self.expected_student_id = expected_student_id
        self.recognizer = recognizer
        self.enrolled_embeddings = enrolled_embeddings
        self.interval_frames = interval_frames
        self.max_failures = max_failures
        self._frame_count = 0
        self._consecutive_failures = 0

    def check_frame(self, frame: np.ndarray, force: bool = False) -> ReverifyResult:
        """Run identity re-verification on interval frames or when forced."""
        self._frame_count += 1
        if not force and (self._frame_count % self.interval_frames) != 0:
            return ReverifyResult(ok=True, reason="Skipped (interval)", checked_this_frame=False)

        try:
            faces = self.recognizer.get_all_faces(frame)
        except Exception as exc:
            logger.error("Identity re-verification error: %s", exc)
            return ReverifyResult(
                ok=False,
                reason=f"Re-verification error: {exc}",
                checked_this_frame=True,
            )

        if len(faces) == 0:
            self._consecutive_failures += 1
            if self._consecutive_failures >= self.max_failures:
                return ReverifyResult(
                    ok=False,
                    reason="Face disappeared during identity re-verification",
                    checked_this_frame=True,
                )
            return ReverifyResult(
                ok=True,
                reason="Temporary face absence within tolerance",
                checked_this_frame=True,
            )

        if len(faces) > 1:
            return ReverifyResult(
                ok=False,
                reason="Multiple faces detected during challenge",
                checked_this_frame=True,
            )

        match = self.recognizer.match_embedding(faces[0].embedding, self.enrolled_embeddings)
        if match.is_match and match.student_id == self.expected_student_id:
            self._consecutive_failures = 0
            return ReverifyResult(ok=True, reason="Identity confirmed", checked_this_frame=True)

        if match.is_match and match.student_id != self.expected_student_id:
            return ReverifyResult(
                ok=False,
                reason=f"Identity changed during challenge (detected {match.student_id})",
                checked_this_frame=True,
            )

        self._consecutive_failures += 1
        if self._consecutive_failures >= self.max_failures:
            return ReverifyResult(
                ok=False,
                reason=f"Identity re-verification failed ({match.status})",
                checked_this_frame=True,
            )
        return ReverifyResult(
            ok=True,
            reason=f"Transient re-verification miss ({match.status})",
            checked_this_frame=True,
        )
