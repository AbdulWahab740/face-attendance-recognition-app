"""SQLite persistence for students, face embeddings, and attendance."""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np

from config import DB_PATH

logger = logging.getLogger(__name__)


class DatabaseError(RuntimeError):
    """Base exception for SQLite persistence errors."""


class DuplicateStudentError(DatabaseError):
    """Raised when attempting to enroll an already-registered student ID."""


@dataclass(frozen=True)
class StudentRecord:
    """Enrolled student metadata."""

    student_id: str
    name: str
    created_at: str


@dataclass(frozen=True)
class AttendanceRecord:
    """Recorded attendance entry."""

    id: int
    student_id: str
    session_id: str
    timestamp: str
    liveness_result: str


@dataclass(frozen=True)
class AccountRecord:
    """Password-hash and role record; the hash is never returned by the API."""

    email: str
    password_hash: str
    role: str
    student_id: str | None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DatabaseManager:
    """Manages SQLite connections and parameterized queries."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self._conn: sqlite3.Connection | None = None

    def connect(self) -> None:
        """Open a connection to the SQLite database."""
        if self._conn is not None:
            return
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.db_path))
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            self._conn = conn
            logger.info("Connected to SQLite database at %s", self.db_path)
        except sqlite3.Error as exc:
            raise DatabaseError(f"Failed to connect to SQLite database '{self.db_path}': {exc}") from exc

    def close(self) -> None:
        """Close the SQLite connection if open."""
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None
                logger.info("SQLite connection closed.")

    def __enter__(self) -> DatabaseManager:
        self.connect()
        self.initialize_schema()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise DatabaseError("Database is not connected. Call connect() first.")
        return self._conn

    def initialize_schema(self) -> None:
        """Create required student and embedding tables if they do not exist."""
        conn = self._require_conn()
        try:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS students (
                        id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS attendance_sessions (
                        session_id TEXT PRIMARY KEY,
                        state_json TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS embeddings (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        student_id TEXT NOT NULL,
                        embedding BLOB NOT NULL,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (student_id) REFERENCES students (id) ON DELETE CASCADE
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS attendance (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        student_id TEXT NOT NULL,
                        session_id TEXT NOT NULL,
                        timestamp TEXT NOT NULL,
                        liveness_result TEXT NOT NULL,
                        FOREIGN KEY (student_id) REFERENCES students (id) ON DELETE CASCADE,
                        UNIQUE (student_id, session_id)
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS app_accounts (
                        email TEXT PRIMARY KEY COLLATE NOCASE,
                        password_hash TEXT NOT NULL,
                        role TEXT NOT NULL CHECK (role IN ('admin', 'student')),
                        student_id TEXT UNIQUE,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (student_id) REFERENCES students (id) ON DELETE CASCADE,
                        CHECK ((role = 'admin' AND student_id IS NULL) OR
                               (role = 'student' AND student_id IS NOT NULL))
                    );
                    """
                )
        except sqlite3.Error as exc:
            raise DatabaseError(f"Failed to initialize database schema: {exc}") from exc

    def student_exists(self, student_id: str) -> bool:
        """Return True if a student ID is already enrolled."""
        conn = self._require_conn()
        row = conn.execute(
            "SELECT 1 FROM students WHERE id = ? LIMIT 1;",
            (student_id.strip(),),
        ).fetchone()
        return row is not None

    def get_student(self, student_id: str) -> StudentRecord | None:
        """Fetch a student record by ID, or None if not found."""
        conn = self._require_conn()
        row = conn.execute(
            "SELECT id, name, created_at FROM students WHERE id = ?;",
            (student_id.strip(),),
        ).fetchone()
        if row is None:
            return None
        return StudentRecord(
            student_id=str(row["id"]),
            name=str(row["name"]),
            created_at=str(row["created_at"]),
        )

    def get_account(self, email: str) -> AccountRecord | None:
        row = self._require_conn().execute(
            "SELECT email, password_hash, role, student_id FROM app_accounts WHERE email = ? COLLATE NOCASE;",
            (email.strip().casefold(),),
        ).fetchone()
        if row is None:
            return None
        return AccountRecord(str(row["email"]), str(row["password_hash"]), str(row["role"]), row["student_id"])

    def create_account(self, email: str, password_hash: str, role: str, student_id: str | None = None) -> None:
        if role not in {"admin", "student"} or (role == "student") != (student_id is not None):
            raise ValueError("Invalid account role or student link.")
        try:
            with self._require_conn():
                self._require_conn().execute(
                    "INSERT INTO app_accounts (email, password_hash, role, student_id, created_at) VALUES (?, ?, ?, ?, ?);",
                    (email.strip().casefold(), password_hash, role, student_id, _utc_now_iso()),
                )
        except sqlite3.IntegrityError as exc:
            raise DuplicateStudentError("An account already exists for this email or student ID.") from exc
        except sqlite3.Error as exc:
            raise DatabaseError(f"Failed to create account: {exc}") from exc

    def get_student_attendance(self, student_id: str, session_id: str | None = None) -> list[AttendanceRecord]:
        conn = self._require_conn()
        if session_id is None:
            rows = conn.execute(
                "SELECT id, student_id, session_id, timestamp, liveness_result FROM attendance WHERE student_id = ? ORDER BY id DESC;",
                (student_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, student_id, session_id, timestamp, liveness_result FROM attendance WHERE student_id = ? AND session_id = ? ORDER BY id DESC;",
                (student_id, session_id.strip()),
            ).fetchall()
        return [AttendanceRecord(int(r["id"]), str(r["student_id"]), str(r["session_id"]), str(r["timestamp"]), str(r["liveness_result"])) for r in rows]

    def add_student(
        self,
        student_id: str,
        name: str,
        embeddings: Sequence[np.ndarray],
    ) -> None:
        """Store a new student and their 512-d float32 face embeddings in a transaction."""
        clean_id = student_id.strip()
        clean_name = name.strip()
        if not clean_id:
            raise ValueError("Student ID cannot be empty.")
        if not clean_name:
            raise ValueError("Student name cannot be empty.")
        if not embeddings:
            raise ValueError("At least one face embedding is required for enrollment.")

        conn = self._require_conn()
        if self.student_exists(clean_id):
            raise DuplicateStudentError(f"Student ID '{clean_id}' is already enrolled.")

        serialized: list[bytes] = []
        for emb in embeddings:
            vec = np.asarray(emb, dtype=np.float32).reshape(-1)
            if vec.size != 512:
                raise ValueError(f"Expected 512-d embedding, got shape {vec.shape}.")
            if not np.all(np.isfinite(vec)):
                raise ValueError("Embedding contains NaN or infinite values.")
            norm = float(np.linalg.norm(vec))
            if norm <= 0.0:
                raise ValueError("Embedding vector cannot have zero norm.")
            normalized = (vec / norm).astype(np.float32)
            serialized.append(normalized.tobytes())

        now = _utc_now_iso()
        try:
            with conn:
                conn.execute(
                    "INSERT INTO students (id, name, created_at) VALUES (?, ?, ?);",
                    (clean_id, clean_name, now),
                )
                conn.executemany(
                    "INSERT INTO embeddings (student_id, embedding, created_at) VALUES (?, ?, ?);",
                    [(clean_id, blob, now) for blob in serialized],
                )
            logger.info("Saved student '%s' with %d embeddings.", clean_id, len(serialized))
        except sqlite3.IntegrityError as exc:
            raise DuplicateStudentError(f"Student ID '{clean_id}' is already enrolled.") from exc
        except sqlite3.Error as exc:
            raise DatabaseError(f"Failed to store student '{clean_id}': {exc}") from exc

    def get_all_embeddings(self) -> dict[str, tuple[str, list[np.ndarray]]]:
        """Load all enrolled students and their stored embeddings."""
        conn = self._require_conn()
        try:
            rows = conn.execute(
                """
                SELECT s.id AS student_id, s.name AS name, e.embedding AS embedding
                FROM students s
                JOIN embeddings e ON s.id = e.student_id
                ORDER BY s.id, e.id;
                """
            ).fetchall()
        except sqlite3.Error as exc:
            raise DatabaseError(f"Failed to load enrolled embeddings: {exc}") from exc

        enrolled: dict[str, tuple[str, list[np.ndarray]]] = {}
        for row in rows:
            sid = str(row["student_id"])
            name = str(row["name"])
            vec = np.frombuffer(row["embedding"], dtype=np.float32).copy()
            if vec.size != 512 or not np.all(np.isfinite(vec)):
                logger.warning("Skipping corrupt embedding for student '%s'.", sid)
                continue
            norm = float(np.linalg.norm(vec))
            if norm <= 0.0:
                logger.warning("Skipping zero-norm embedding for student '%s'.", sid)
                continue
            vec = (vec / norm).astype(np.float32)
            if sid not in enrolled:
                enrolled[sid] = (name, [vec])
            else:
                enrolled[sid][1].append(vec)
        return enrolled

    def list_students(self) -> list[StudentRecord]:
        """Return all enrolled student metadata ordered by ID."""
        conn = self._require_conn()
        rows = conn.execute(
            "SELECT id, name, created_at FROM students ORDER BY id;"
        ).fetchall()
        return [
            StudentRecord(
                student_id=str(row["id"]),
                name=str(row["name"]),
                created_at=str(row["created_at"]),
            )
            for row in rows
        ]

    def delete_student(self, student_id: str) -> bool:
        """Delete a student and cascade-delete their embeddings and attendance."""
        clean_id = student_id.strip()
        conn = self._require_conn()
        try:
            with conn:
                cursor = conn.execute("DELETE FROM students WHERE id = ?;", (clean_id,))
            deleted = cursor.rowcount > 0
            if deleted:
                logger.info("Deleted student '%s' and associated records.", clean_id)
            return deleted
        except sqlite3.Error as exc:
            raise DatabaseError(f"Failed to delete student '{clean_id}': {exc}") from exc

    def record_attendance(self, student_id: str, session_id: str, liveness_result: str) -> bool:
        """Insert an attendance record if not already present for the session.

        Returns True if recorded, False if duplicate attendance already exists.
        """
        clean_id = student_id.strip()
        clean_session = session_id.strip()
        clean_liveness = liveness_result.strip().upper()
        if not clean_id or not clean_session:
            raise ValueError("student_id and session_id cannot be empty.")
        if clean_liveness not in {"PASS", "DEMO_CAPTURE"}:
            raise ValueError("Attendance requires a PASS result or the explicit DEMO_CAPTURE mode.")

        conn = self._require_conn()
        if not self.student_exists(clean_id):
            raise DatabaseError(f"Cannot record attendance: unknown student ID '{clean_id}'.")

        now = _utc_now_iso()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO attendance (student_id, session_id, timestamp, liveness_result)
                    VALUES (?, ?, ?, ?);
                    """,
                    (clean_id, clean_session, now, clean_liveness),
                )
            logger.info("Attendance recorded: student=%s, session=%s", clean_id, clean_session)
            return True
        except sqlite3.IntegrityError:
            logger.info(
                "Duplicate attendance ignored: student=%s already marked for session=%s.",
                clean_id,
                clean_session,
            )
            return False
        except sqlite3.Error as exc:
            raise DatabaseError(f"Failed to record attendance: {exc}") from exc

    def get_attendance(self, session_id: str | None = None) -> list[AttendanceRecord]:
        """Retrieve attendance records, optionally filtered by session_id."""
        conn = self._require_conn()
        try:
            if session_id is not None:
                rows = conn.execute(
                    """
                    SELECT id, student_id, session_id, timestamp, liveness_result
                    FROM attendance
                    WHERE session_id = ?
                    ORDER BY id DESC;
                    """,
                    (session_id.strip(),),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, student_id, session_id, timestamp, liveness_result
                    FROM attendance
                    ORDER BY id DESC;
                    """
                ).fetchall()
        except sqlite3.Error as exc:
            raise DatabaseError(f"Failed to query attendance records: {exc}") from exc

        return [
            AttendanceRecord(
                id=int(row["id"]),
                student_id=str(row["student_id"]),
                session_id=str(row["session_id"]),
                timestamp=str(row["timestamp"]),
                liveness_result=str(row["liveness_result"]),
            )
            for row in rows
        ]

    def get_session_state(self, session_id: str) -> dict | None:
        conn = self._require_conn()
        row = conn.execute(
            "SELECT state_json FROM attendance_sessions WHERE session_id = ?;",
            (session_id.strip(),),
        ).fetchone()
        if row is None:
            return None
        import json
        return json.loads(str(row["state_json"]))

    def save_session_state(self, session_id: str, state: dict) -> None:
        import json
        conn = self._require_conn()
        try:
            with conn:
                conn.execute(
                    """INSERT INTO attendance_sessions (session_id, state_json, updated_at)
                    VALUES (?, ?, ?) ON CONFLICT(session_id) DO UPDATE SET
                    state_json = excluded.state_json, updated_at = excluded.updated_at;""",
                    (session_id.strip(), json.dumps(state), _utc_now_iso()),
                )
        except sqlite3.Error as exc:
            raise DatabaseError(f"Failed to save attendance session: {exc}") from exc

    def delete_session_state(self, session_id: str) -> None:
        conn = self._require_conn()
        with conn:
            conn.execute("DELETE FROM attendance_sessions WHERE session_id = ?;", (session_id.strip(),))
