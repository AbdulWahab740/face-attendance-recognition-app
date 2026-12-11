"""Unit tests for Phase 3 SQLite student and embedding storage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from database import DatabaseError, DatabaseManager, DuplicateStudentError


def _unit_vec(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=512).astype(np.float32)
    return vec / np.linalg.norm(vec)


def test_add_student_and_reload_after_restart(tmp_path: Path) -> None:
    db_file = tmp_path / "test_smartattend.db"
    embeddings = [_unit_vec(i) for i in range(5)]

    with DatabaseManager(db_file) as db:
        db.add_student("S001", "Alice Smith", embeddings)
        assert db.student_exists("S001")
        record = db.get_student("S001")
        assert record is not None
        assert record.name == "Alice Smith"

    # Re-open database to verify persistence across restart
    with DatabaseManager(db_file) as db2:
        loaded = db2.get_all_embeddings()
        assert "S001" in loaded
        name, loaded_vecs = loaded["S001"]
        assert name == "Alice Smith"
        assert len(loaded_vecs) == 5
        for orig, restored in zip(embeddings, loaded_vecs):
            assert restored.shape == (512,)
            assert restored.dtype == np.float32
            assert np.allclose(orig, restored, atol=1e-6)


def test_duplicate_student_id_rejected(tmp_path: Path) -> None:
    db_file = tmp_path / "test_dup.db"
    with DatabaseManager(db_file) as db:
        db.add_student("S002", "Bob", [_unit_vec(10)])
        with pytest.raises(DuplicateStudentError):
            db.add_student("S002", "Bob Duplicate", [_unit_vec(11)])


def test_invalid_embedding_dimension_rejected(tmp_path: Path) -> None:
    db_file = tmp_path / "test_invalid_emb.db"
    with DatabaseManager(db_file) as db:
        bad_vec = np.ones(128, dtype=np.float32)
        with pytest.raises(ValueError, match="512-d"):
            db.add_student("S003", "Charlie", [bad_vec])


def test_attendance_insert_duplicate_and_validation(tmp_path: Path) -> None:
    db_file = tmp_path / "test_att.db"
    with DatabaseManager(db_file) as db:
        db.add_student("S010", "Diana", [_unit_vec(20)])

        # First attendance succeeds
        assert db.record_attendance("S010", "CS101_L1", "PASS") is True
        # Duplicate in same session returns False without raising
        assert db.record_attendance("S010", "CS101_L1", "PASS") is False
        # Different session succeeds
        assert db.record_attendance("S010", "CS101_L2", "PASS") is True

        records = db.get_attendance("CS101_L1")
        assert len(records) == 1
        assert records[0].student_id == "S010"
        assert records[0].liveness_result == "PASS"

        # Invalid student ID rejected
        with pytest.raises(DatabaseError, match="unknown student ID"):
            db.record_attendance("UNKNOWN_999", "CS101_L1", "PASS")

        # Non-PASS liveness rejected
        with pytest.raises(ValueError, match="PASS"):
            db.record_attendance("S010", "CS101_L3", "FAIL")


def test_embedding_nan_zero_norm_and_student_deletion(tmp_path: Path) -> None:
    db_file = tmp_path / "test_cleanup.db"
    with DatabaseManager(db_file) as db:
        nan_vec = np.full(512, np.nan, dtype=np.float32)
        with pytest.raises(ValueError, match="NaN"):
            db.add_student("S020", "NanStudent", [nan_vec])

        zero_vec = np.zeros(512, dtype=np.float32)
        with pytest.raises(ValueError, match="zero norm"):
            db.add_student("S021", "ZeroStudent", [zero_vec])

        # Unnormalized valid vector is normalized on save
        raw_vec = np.full(512, 5.0, dtype=np.float32)
        db.add_student("S022", "ValidStudent", [raw_vec])
        assert len(db.list_students()) == 1
        _, loaded = db.get_all_embeddings()["S022"]
        assert np.isclose(np.linalg.norm(loaded[0]), 1.0, atol=1e-6)

        # Delete removes student and cascades embeddings
        assert db.delete_student("S022") is True
        assert db.delete_student("S022") is False
        assert db.list_students() == []
        assert db.get_all_embeddings() == {}
