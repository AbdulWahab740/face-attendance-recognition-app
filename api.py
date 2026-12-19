"""FastAPI interface for the mobile SmartAttend client.

Run with ``uvicorn api:app --host 0.0.0.0 --port 8000``. The phone sends JPEG/PNG
frames; inference and attendance persistence remain on this server.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field
from starlette.responses import HTMLResponse, JSONResponse

from config import DEFAULT_CONFIG, ensure_directories
from database import DatabaseError, DatabaseManager, DuplicateStudentError
from detector_recognizer import FaceDetectorRecognizer, ModelInitializationError
from liveness import LivenessDetector, LivenessInitializationError
from main import AttendanceSessionRunner
from quality import QualityChecker

logger = logging.getLogger(__name__)


class StudentIn(BaseModel):
    student_id: str = Field(min_length=1, max_length=100)
    name: str = Field(min_length=1, max_length=200)


class StudentOut(StudentIn):
    created_at: str


class AttendanceOut(BaseModel):
    id: int
    student_id: str
    session_id: str
    timestamp: str
    liveness_result: str


class FrameOut(BaseModel):
    session_id: str
    stage: str
    status: str
    instruction: str


class DemoCaptureOut(BaseModel):
    session_id: str
    status: str
    student_id: str
    student_name: str
    similarity: float
    liveness_result: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_directories()
    supabase_url = os.getenv("SUPABASE_URL")
    supabase_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    if os.getenv("VERCEL") and not (supabase_url and supabase_key):
        raise RuntimeError("Set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY in Vercel project settings.")
    if supabase_url and supabase_key:
        from supabase_database import SupabaseDatabaseManager
        db = SupabaseDatabaseManager(supabase_url, supabase_key)
    else:
        db = DatabaseManager()
    db.connect()
    db.initialize_schema()
    recognizer = FaceDetectorRecognizer(DEFAULT_CONFIG.recognition)
    liveness = LivenessDetector(DEFAULT_CONFIG.liveness)
    try:
        recognizer.initialize()
        try:
            liveness.initialize()
        except LivenessInitializationError as exc:
            if not os.getenv("VERCEL"):
                raise
            # Vercel's serverless runtime does not include MediaPipe's libEGL
            # system dependency. The temporary one-photo demo does not need it.
            logger.warning("Liveness is unavailable in this Vercel deployment: %s", exc)
            liveness = None
        app.state.db = db
        app.state.recognizer = recognizer
        app.state.liveness = liveness
        yield
    finally:
        if liveness is not None:
            liveness.close()
        db.close()


app = FastAPI(title="Face Attendance Recognition API", version="1.0.0", lifespan=lifespan)


@app.get("/demo", response_class=HTMLResponse, include_in_schema=False)
async def demo_page():
    """Temporary browser camera UI for enrollment and attendance demonstrations."""
    page = Path(__file__).with_name("demo.html")
    if not page.exists():
        raise HTTPException(404, "The demo page is not present in this deployment.")
    return HTMLResponse(page.read_text(encoding="utf-8"))


def _db() -> DatabaseManager:
    return app.state.db


async def _read_image(image: UploadFile) -> np.ndarray:
    if image.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(415, "Upload a JPEG, PNG, or WebP image.")
    # Vercel Hobby's request payload limit is 4.5 MB including multipart overhead.
    raw = await image.read(4 * 1024 * 1024 + 1)
    if len(raw) > 4 * 1024 * 1024:
        raise HTTPException(413, "Image must be 4 MB or smaller.")
    frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        raise HTTPException(400, "Could not decode the uploaded image.")
    h, w = frame.shape[:2]
    if max(h, w) > 1280:
        scale = 1280 / max(h, w)
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return frame


@app.get("/health")
async def health():
    liveness = getattr(app.state, "liveness", None)
    return {
        "status": "ok",
        "recognition_model": "ready",
        "liveness_model": "ready" if liveness and liveness.is_initialized else "unavailable",
    }


@app.get("/students", response_model=list[StudentOut])
async def list_students():
    return [StudentOut(student_id=s.student_id, name=s.name, created_at=s.created_at) for s in _db().list_students()]


@app.post("/students", response_model=StudentOut, status_code=201)
async def enroll_student(
    student_id: Annotated[str, Form(min_length=1, max_length=100)],
    name: Annotated[str, Form(min_length=1, max_length=200)],
    images: Annotated[list[UploadFile], File(min_length=3, max_length=10)],
):
    db = _db()
    if db.student_exists(student_id.strip()):
        raise HTTPException(409, "Student ID is already enrolled.")
    recognizer: FaceDetectorRecognizer = app.state.recognizer
    quality = QualityChecker(DEFAULT_CONFIG.quality)
    embeddings = []
    for image in images:
        frame = await _read_image(image)
        faces = recognizer.get_all_faces(frame)
        if len(faces) != 1:
            raise HTTPException(422, f"Each enrollment image must contain exactly one face ({image.filename}).")
        quality_result = quality.evaluate(frame, [faces[0].bbox])
        if not quality_result.is_acceptable:
            raise HTTPException(422, f"Enrollment image rejected ({image.filename}): {quality_result.message}.")
        embeddings.append(faces[0].embedding)
    try:
        db.add_student(student_id, name, embeddings)
    except DuplicateStudentError as exc:
        raise HTTPException(409, str(exc)) from exc
    student = db.get_student(student_id)
    return StudentOut(student_id=student.student_id, name=student.name, created_at=student.created_at)


@app.delete("/students/{student_id}", status_code=204)
async def delete_student(student_id: str):
    if not _db().delete_student(student_id):
        raise HTTPException(404, "Student not found.")


@app.get("/attendance", response_model=list[AttendanceOut])
async def attendance(session_id: str | None = None):
    return [AttendanceOut(**vars(r)) for r in _db().get_attendance(session_id)]


@app.post("/demo/attendance/capture", response_model=DemoCaptureOut)
async def demo_capture_attendance(
    request: Request,
    session_id: Annotated[str, Form(min_length=1, max_length=100)],
    image: Annotated[UploadFile, File()],
):
    """One-photo recognition for the local demo UI; does not perform liveness checks."""
    if os.getenv("VERCEL") and os.getenv("ENABLE_DEMO_CAPTURE", "").lower() != "true":
        raise HTTPException(404, "One-photo demo attendance is disabled on this deployment.")
    clean_session = session_id.strip()
    frame = await _read_image(image)
    faces = app.state.recognizer.get_all_faces(frame)
    if len(faces) != 1:
        raise HTTPException(422, "Capture must contain exactly one face.")
    quality_result = QualityChecker(DEFAULT_CONFIG.quality).evaluate(frame, [faces[0].bbox])
    if not quality_result.is_acceptable:
        raise HTTPException(422, f"Image rejected: {quality_result.message}.")
    match = app.state.recognizer.match_embedding(faces[0].embedding, _db().get_all_embeddings())
    if not match.is_match or not match.student_id or not match.student_name:
        raise HTTPException(422, f"No confident student match: {match.status} (score={match.score:.2f}).")
    recorded = _db().record_attendance(match.student_id, clean_session, "DEMO_CAPTURE")
    status = "DEMO CAPTURE RECORDED" if recorded else "ALREADY MARKED"
    return DemoCaptureOut(
        session_id=clean_session,
        status=status,
        student_id=match.student_id,
        student_name=match.student_name,
        similarity=match.score,
        liveness_result="DEMO_CAPTURE",
    )


@app.post("/attendance/{session_id}/frame", response_model=FrameOut)
async def process_attendance_frame(session_id: str, image: Annotated[UploadFile, File()]):
    liveness = getattr(app.state, "liveness", None)
    if liveness is None or not liveness.is_initialized:
        raise HTTPException(
            503,
            "Liveness checks are unavailable on this deployment. Use the temporary one-photo demo flow.",
        )
    clean_session = session_id.strip()
    if not clean_session or len(clean_session) > 100:
        raise HTTPException(422, "Session ID must be between 1 and 100 characters.")
    frame = await _read_image(image)
    runner = AttendanceSessionRunner(
        session_id=clean_session,
        db=_db(),
        recognizer=app.state.recognizer,
        liveness_detector=liveness,
        config=DEFAULT_CONFIG,
    )
    saved_state = _db().get_session_state(clean_session)
    if saved_state:
        runner.restore_state(saved_state)
    output = runner.process_frame(frame)
    _db().save_session_state(clean_session, runner.export_state())
    return FrameOut(session_id=clean_session, stage=output.stage.value, status=output.status_text, instruction=output.sub_text)


@app.delete("/attendance/{session_id}/state", status_code=204)
async def reset_attendance_session(session_id: str):
    """Reset one in-memory verification flow; recorded attendance is retained."""
    _db().delete_session_state(session_id)


@app.exception_handler(ModelInitializationError)
async def model_error_handler(request: Request, exc: ModelInitializationError):
    return JSONResponse(status_code=503, content={"detail": f"Recognition model unavailable: {exc}"})
