"""Supabase Postgres adapter used by Vercel deployments."""

from __future__ import annotations

import base64
import logging
from datetime import datetime, timezone
from typing import Sequence

import numpy as np
from supabase import Client, create_client

from database import AccountRecord, AttendanceRecord, DatabaseError, DuplicateStudentError, StudentRecord

logger = logging.getLogger(__name__)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class SupabaseDatabaseManager:
    """Same persistence interface as DatabaseManager, backed by Supabase REST/Postgres."""

    def __init__(self, url: str, service_role_key: str) -> None:
        self.client: Client = create_client(url, service_role_key)

    def connect(self) -> None:
        # Supabase REST connections are opened on demand by its client.
        return

    def close(self) -> None:
        return

    def initialize_schema(self) -> None:
        # Tables are created once by running supabase_schema.sql in the Supabase SQL editor.
        self.client.table("students").select("id").limit(1).execute()
        self.client.table("app_accounts").select("email").limit(1).execute()

    def get_account(self, email: str) -> AccountRecord | None:
        rows = self.client.table("app_accounts").select(
            "email,password_hash,role,student_id"
        ).eq("email", email.strip().casefold()).limit(1).execute().data
        if not rows:
            return None
        row = rows[0]
        return AccountRecord(str(row["email"]), str(row["password_hash"]), str(row["role"]), row.get("student_id"))

    def create_account(self, email: str, password_hash: str, role: str, student_id: str | None = None) -> None:
        if role not in {"admin", "student"} or (role == "student") != (student_id is not None):
            raise ValueError("Invalid account role or student link.")
        try:
            self.client.table("app_accounts").insert({
                "email": email.strip().casefold(),
                "password_hash": password_hash,
                "role": role,
                "student_id": student_id,
            }).execute()
        except Exception as exc:
            if "23505" in str(exc):
                raise DuplicateStudentError("An account already exists for this email or student ID.") from exc
            raise DatabaseError(f"Failed to create account: {exc}") from exc

    def student_exists(self, student_id: str) -> bool:
        rows = self.client.table("students").select("id").eq("id", student_id.strip()).limit(1).execute().data
        return bool(rows)

    def get_student(self, student_id: str) -> StudentRecord | None:
        rows = self.client.table("students").select("id,name,created_at").eq("id", student_id.strip()).limit(1).execute().data
        if not rows:
            return None
        row = rows[0]
        return StudentRecord(str(row["id"]), str(row["name"]), str(row["created_at"]))

    def add_student(self, student_id: str, name: str, embeddings: Sequence[np.ndarray]) -> None:
        clean_id, clean_name = student_id.strip(), name.strip()
        if not clean_id or not clean_name or not embeddings:
            raise ValueError("Student ID, name, and at least one embedding are required.")
        if self.student_exists(clean_id):
            raise DuplicateStudentError(f"Student ID '{clean_id}' is already enrolled.")
        now = _now()
        vectors = []
        for embedding in embeddings:
            vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(vec))
            if vec.size != 512 or not np.all(np.isfinite(vec)) or norm <= 0:
                raise ValueError("Every embedding must be a finite, nonzero 512-d vector.")
            vectors.append(base64.b64encode((vec / norm).astype(np.float32).tobytes()).decode("ascii"))
        inserted_student = False
        try:
            self.client.table("students").insert({"id": clean_id, "name": clean_name, "created_at": now}).execute()
            inserted_student = True
            self.client.table("embeddings").insert([
                {"student_id": clean_id, "embedding": vector, "created_at": now} for vector in vectors
            ]).execute()
        except Exception as exc:
            # Avoid leaving a student row behind if inserting the embedding batch fails.
            if inserted_student:
                try:
                    self.client.table("students").delete().eq("id", clean_id).execute()
                except Exception:
                    pass
            if "23505" in str(exc):
                raise DuplicateStudentError(f"Student ID '{clean_id}' is already enrolled.") from exc
            raise DatabaseError(f"Failed to enroll student: {exc}") from exc

    def get_all_embeddings(self) -> dict[str, tuple[str, list[np.ndarray]]]:
        students = self.client.table("students").select("id,name").execute().data or []
        names = {str(row["id"]): str(row["name"]) for row in students}
        rows = self.client.table("embeddings").select("student_id,embedding").execute().data or []
        result: dict[str, tuple[str, list[np.ndarray]]] = {}
        for row in rows:
            student_id = str(row["student_id"])
            try:
                vec = np.frombuffer(base64.b64decode(row["embedding"]), dtype=np.float32).copy()
                norm = float(np.linalg.norm(vec))
                if student_id not in names or vec.size != 512 or not np.all(np.isfinite(vec)) or norm <= 0:
                    continue
                result.setdefault(student_id, (names[student_id], []))[1].append((vec / norm).astype(np.float32))
            except (ValueError, TypeError):
                logger.warning("Skipping invalid stored embedding for student %s", student_id)
        return result

    def list_students(self) -> list[StudentRecord]:
        rows = self.client.table("students").select("id,name,created_at").order("id").execute().data or []
        return [StudentRecord(str(r["id"]), str(r["name"]), str(r["created_at"])) for r in rows]

    def delete_student(self, student_id: str) -> bool:
        rows = self.client.table("students").delete().eq("id", student_id.strip()).execute().data
        return bool(rows)

    def record_attendance(self, student_id: str, session_id: str, liveness_result: str) -> bool:
        clean_result = liveness_result.strip().upper()
        if clean_result not in {"PASS", "DEMO_CAPTURE"}:
            raise ValueError("Attendance requires a PASS result or the explicit DEMO_CAPTURE mode.")
        if not self.student_exists(student_id):
            raise DatabaseError(f"Cannot record attendance: unknown student ID '{student_id}'.")
        try:
            self.client.table("attendance").insert({
                "student_id": student_id.strip(), "session_id": session_id.strip(),
                "timestamp": _now(), "liveness_result": clean_result,
            }).execute()
            return True
        except Exception as exc:
            if "23505" in str(exc):
                return False
            raise DatabaseError(f"Failed to record attendance: {exc}") from exc

    def get_attendance(self, session_id: str | None = None) -> list[AttendanceRecord]:
        query = self.client.table("attendance").select("id,student_id,session_id,timestamp,liveness_result").order("id", desc=True)
        if session_id is not None:
            query = query.eq("session_id", session_id.strip())
        rows = query.execute().data or []
        return [AttendanceRecord(int(r["id"]), str(r["student_id"]), str(r["session_id"]), str(r["timestamp"]), str(r["liveness_result"])) for r in rows]

    def get_student_attendance(self, student_id: str, session_id: str | None = None) -> list[AttendanceRecord]:
        query = self.client.table("attendance").select(
            "id,student_id,session_id,timestamp,liveness_result"
        ).eq("student_id", student_id).order("id", desc=True)
        if session_id is not None:
            query = query.eq("session_id", session_id.strip())
        rows = query.execute().data or []
        return [AttendanceRecord(int(r["id"]), str(r["student_id"]), str(r["session_id"]), str(r["timestamp"]), str(r["liveness_result"])) for r in rows]

    def get_session_state(self, session_id: str) -> dict | None:
        rows = self.client.table("attendance_sessions").select("state").eq("session_id", session_id).limit(1).execute().data
        return rows[0]["state"] if rows else None

    def save_session_state(self, session_id: str, state: dict) -> None:
        self.client.table("attendance_sessions").upsert({
            "session_id": session_id, "state": state, "updated_at": _now(),
        }, on_conflict="session_id").execute()

    def delete_session_state(self, session_id: str) -> None:
        self.client.table("attendance_sessions").delete().eq("session_id", session_id).execute()
