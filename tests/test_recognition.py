"""Unit tests for Phase 4 cosine similarity matching and consecutive-frame voting."""

from __future__ import annotations

import numpy as np

from config import RecognitionConfig
from detector_recognizer import (
    FaceDetectorRecognizer,
    IdentityVerifier,
    RecognitionStatus,
    cosine_similarity,
    normalize_embedding,
)


def _basis_vec(index: int) -> np.ndarray:
    vec = np.zeros(512, dtype=np.float32)
    vec[index] = 1.0
    return vec


def test_cosine_similarity_bounds() -> None:
    v1 = _basis_vec(0)
    v2 = _basis_vec(1)
    assert np.isclose(cosine_similarity(v1, v1), 1.0, atol=1e-6)
    assert np.isclose(cosine_similarity(v1, v2), 0.0, atol=1e-6)
    assert np.isclose(cosine_similarity(v1, -v1), -1.0, atol=1e-6)


def test_match_embedding_genuine_unknown_and_ambiguous() -> None:
    rec = FaceDetectorRecognizer(
        RecognitionConfig(similarity_threshold=0.45, second_best_margin=0.08)
    )
    enrolled = {
        "S001": ("Alice", [_basis_vec(0)]),
        "S002": ("Bob", [_basis_vec(1)]),
    }

    # Genuine Alice (slight noise)
    alice_probe = normalize_embedding(_basis_vec(0) + 0.1 * _basis_vec(2))
    match_alice = rec.match_embedding(alice_probe, enrolled)
    assert match_alice.is_match is True
    assert match_alice.student_id == "S001"
    assert match_alice.score > 0.9

    # Unknown person (orthogonal to both)
    unknown_probe = _basis_vec(10)
    match_unknown = rec.match_embedding(unknown_probe, enrolled)
    assert match_unknown.is_match is False
    assert match_unknown.student_id is None
    assert match_unknown.status == RecognitionStatus.UNKNOWN.value

    # Ambiguous match (halfway between Alice and Bob -> margin ~ 0.0)
    ambiguous_probe = normalize_embedding(_basis_vec(0) + _basis_vec(1))
    match_ambig = rec.match_embedding(ambiguous_probe, enrolled)
    assert match_ambig.is_match is False
    assert match_ambig.student_id is None
    assert match_ambig.status == RecognitionStatus.AMBIGUOUS.value


def test_identity_verifier_consecutive_voting_and_reset() -> None:
    rec = FaceDetectorRecognizer(RecognitionConfig(similarity_threshold=0.45, second_best_margin=0.08))
    enrolled = {
        "S001": ("Alice", [_basis_vec(0)]),
        "S002": ("Bob", [_basis_vec(1)]),
    }
    verifier = IdentityVerifier(required_votes=5)

    # First 4 frames: verifying, ID/name hidden
    for i in range(1, 5):
        decision = verifier.update(rec.match_embedding(_basis_vec(0), enrolled))
        assert decision.verified is False
        assert decision.student_id is None
        assert decision.student_name is None
        assert decision.votes == i
        assert decision.status == RecognitionStatus.VERIFYING.value

    # 5th consecutive frame: verified, ID/name revealed
    final = verifier.update(rec.match_embedding(_basis_vec(0), enrolled))
    assert final.verified is True
    assert final.student_id == "S001"
    assert final.student_name == "Alice"
    assert final.votes == 5
    assert final.status == RecognitionStatus.VERIFIED.value

    # Switching to Bob resets streak to 1
    switch = verifier.update(rec.match_embedding(_basis_vec(1), enrolled))
    assert switch.verified is False
    assert switch.votes == 1

    # Unknown frame resets streak to 0
    unk = verifier.update(rec.match_embedding(_basis_vec(9), enrolled))
    assert unk.verified is False
    assert unk.votes == 0


def test_match_embedding_empty_database() -> None:
    rec = FaceDetectorRecognizer(RecognitionConfig())
    match = rec.match_embedding(_basis_vec(0), {})
    assert match.is_match is False
    assert match.status == RecognitionStatus.NO_ENROLLED_STUDENTS.value
