"""FastAPI interface for the mobile SmartAttend client.

Run with ``uvicorn api:app --host 0.0.0.0 --port 8000``. The phone sends JPEG/PNG
frames; inference and attendance persistence remain on this server.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass
import logging
import os
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.responses import HTMLResponse, JSONResponse

from config import DEFAULT_CONFIG, ensure_directories
from auth import (
    AuthenticationError,
    create_access_token,
    decode_access_token,
    hash_password,
    normalize_email,
    verify_password,
)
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


class LoginIn(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=1024)


class AuthUserOut(BaseModel):
    email: str
    role: str
    student_id: str | None = None


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: AuthUserOut


@dataclass(frozen=True)
class CurrentUser:
    email: str
    role: str
    student_id: str | None


bearer_scheme = HTTPBearer(auto_error=False)


def current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> CurrentUser:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(401, "Sign in to continue.", headers={"WWW-Authenticate": "Bearer"})
    try:
        claims = decode_access_token(credentials.credentials)
    except AuthenticationError as exc:
        raise HTTPException(401, str(exc), headers={"WWW-Authenticate": "Bearer"}) from exc
    account = _db().get_account(str(claims["sub"]))
    if (
        account is None
        or account.role != claims.get("role")
        or account.student_id != claims.get("student_id")
    ):
        raise HTTPException(401, "Account is no longer available. Sign in again.", headers={"WWW-Authenticate": "Bearer"})
    return CurrentUser(account.email, account.role, account.student_id)


def admin_user(user: CurrentUser = Depends(current_user)) -> CurrentUser:
    if user.role != "admin":
        raise HTTPException(403, "Admin access is required.")
    return user


def student_user(user: CurrentUser = Depends(current_user)) -> CurrentUser:
    if user.role != "student" or user.student_id is None:
        raise HTTPException(403, "Student access is required.")
    return user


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
    if len(os.getenv("AUTH_SECRET", "")) < 32:
        db.close()
        raise RuntimeError("Set AUTH_SECRET to a random value of at least 32 characters.")
    admin_email = os.getenv("ADMIN_EMAIL", "").strip()
    admin_password = os.getenv("ADMIN_PASSWORD", "")
    if os.getenv("VERCEL"):
        missing = [
            key for key, value in (
                ("AUTH_SECRET", os.getenv("AUTH_SECRET", "")),
                ("ADMIN_EMAIL", admin_email),
                ("ADMIN_PASSWORD", admin_password),
            ) if not value
        ]
        if missing:
            db.close()
            raise RuntimeError("Set these Vercel environment variables before deploying: " + ", ".join(missing))
    if admin_email or admin_password:
        if not (admin_email and admin_password):
            db.close()
            raise RuntimeError("Set both ADMIN_EMAIL and ADMIN_PASSWORD to provision the admin account.")
        try:
            normalized_admin_email = normalize_email(admin_email)
            existing_admin = db.get_account(normalized_admin_email)
            if existing_admin is None:
                db.create_account(normalized_admin_email, hash_password(admin_password), "admin")
            elif existing_admin.role != "admin":
                db.close()
                raise RuntimeError("ADMIN_EMAIL is already linked to a student account.")
        except AuthenticationError as exc:
            db.close()
            raise RuntimeError(f"Invalid admin configuration: {exc}") from exc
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


async def _enrollment_embeddings(images: list[UploadFile]) -> list[np.ndarray]:
    recognizer: FaceDetectorRecognizer = app.state.recognizer
    quality = QualityChecker(DEFAULT_CONFIG.quality)
    embeddings: list[np.ndarray] = []
    for image in images:
        frame = await _read_image(image)
        faces = recognizer.get_all_faces(frame)
        if len(faces) != 1:
            raise HTTPException(422, f"Each enrollment image must contain exactly one face ({image.filename}).")
        quality_result = quality.evaluate(frame, [faces[0].bbox])
        if not quality_result.is_acceptable:
            raise HTTPException(422, f"Enrollment image rejected ({image.filename}): {quality_result.message}.")
        embeddings.append(faces[0].embedding)
    return embeddings


def _token_for_account(account) -> TokenOut:
    try:
        token, expires_in = create_access_token(account.email, account.role, account.student_id)
    except AuthenticationError as exc:
        raise HTTPException(503, str(exc)) from exc
    return TokenOut(
        access_token=token,
        expires_in=expires_in,
        user=AuthUserOut(email=account.email, role=account.role, student_id=account.student_id),
    )


def _create_enrolled_account(
    email: str,
    password_hash: str,
    student_id: str,
    name: str,
    embeddings: list[np.ndarray],
) -> None:
    db = _db()
    if db.get_account(email) is not None:
        raise HTTPException(409, "An account already exists for this email.")
    if db.student_exists(student_id):
        raise HTTPException(409, "Student ID is already registered.")
    student_created = False
    try:
        db.add_student(student_id, name, embeddings)
        student_created = True
        db.create_account(email, password_hash, "student", student_id)
    except DuplicateStudentError as exc:
        if student_created:
            db.delete_student(student_id)
        raise HTTPException(409, str(exc)) from exc
    except Exception:
        if student_created:
            db.delete_student(student_id)
        raise


@app.post("/auth/register", response_model=TokenOut, status_code=201)
async def register_student(
    student_id: Annotated[str, Form(min_length=1, max_length=100)],
    name: Annotated[str, Form(min_length=1, max_length=200)],
    email: Annotated[str, Form(min_length=3, max_length=254)],
    password: Annotated[str, Form(min_length=12, max_length=1024)],
    images: Annotated[list[UploadFile], File(min_length=3, max_length=10)],
):
    try:
        clean_email = normalize_email(email)
        password_hash = hash_password(password)
    except AuthenticationError as exc:
        raise HTTPException(422, str(exc)) from exc
    clean_id, clean_name = student_id.strip(), name.strip()
    if not clean_id or not clean_name:
        raise HTTPException(422, "Student ID and name must not be blank.")
    embeddings = await _enrollment_embeddings(images)
    _create_enrolled_account(clean_email, password_hash, clean_id, clean_name, embeddings)
    return _token_for_account(_db().get_account(clean_email))


@app.post("/auth/login", response_model=TokenOut)
async def login(credentials: LoginIn):
    try:
        email = normalize_email(credentials.email)
    except AuthenticationError:
        email = credentials.email.strip().casefold()
    account = _db().get_account(email)
    if account is None or not verify_password(credentials.password, account.password_hash):
        raise HTTPException(401, "Email or password is incorrect.", headers={"WWW-Authenticate": "Bearer"})
    return _token_for_account(account)


@app.get("/auth/me", response_model=AuthUserOut)
async def get_current_account(user: CurrentUser = Depends(current_user)):
    return AuthUserOut(email=user.email, role=user.role, student_id=user.student_id)


@app.get("/health")
async def health():
    liveness = getattr(app.state, "liveness", None)
    return {
        "status": "ok",
        "recognition_model": "ready",
        "liveness_model": "ready" if liveness and liveness.is_initialized else "unavailable",
    }


@app.get("/students", response_model=list[StudentOut])
async def list_students(_user: CurrentUser = Depends(admin_user)):
    return [StudentOut(student_id=s.student_id, name=s.name, created_at=s.created_at) for s in _db().list_students()]


@app.get("/students/me", response_model=StudentOut)
async def get_my_student_profile(user: CurrentUser = Depends(student_user)):
    student = _db().get_student(user.student_id)
    if student is None:
        raise HTTPException(404, "Student profile not found.")
    return StudentOut(student_id=student.student_id, name=student.name, created_at=student.created_at)


@app.get("/students/me/attendance", response_model=list[AttendanceOut])
async def get_my_attendance(session_id: str | None = None, user: CurrentUser = Depends(student_user)):
    return [AttendanceOut(**vars(r)) for r in _db().get_student_attendance(user.student_id, session_id)]


@app.post("/students", response_model=StudentOut, status_code=201)
async def enroll_student(
    student_id: Annotated[str, Form(min_length=1, max_length=100)],
    name: Annotated[str, Form(min_length=1, max_length=200)],
    email: Annotated[str, Form(min_length=3, max_length=254)],
    password: Annotated[str, Form(min_length=12, max_length=1024)],
    images: Annotated[list[UploadFile], File(min_length=3, max_length=10)],
    _user: CurrentUser = Depends(admin_user),
):
    try:
        clean_email = normalize_email(email)
        password_hash = hash_password(password)
    except AuthenticationError as exc:
        raise HTTPException(422, str(exc)) from exc
    clean_id, clean_name = student_id.strip(), name.strip()
    if not clean_id or not clean_name:
        raise HTTPException(422, "Student ID and name must not be blank.")
    embeddings = await _enrollment_embeddings(images)
    _create_enrolled_account(clean_email, password_hash, clean_id, clean_name, embeddings)
    student = _db().get_student(clean_id)
    return StudentOut(student_id=student.student_id, name=student.name, created_at=student.created_at)


@app.delete("/students/{student_id}", status_code=204)
async def delete_student(student_id: str, _user: CurrentUser = Depends(admin_user)):
    if not _db().delete_student(student_id):
        raise HTTPException(404, "Student not found.")


@app.get("/attendance", response_model=list[AttendanceOut])
async def attendance(session_id: str | None = None, _user: CurrentUser = Depends(admin_user)):
    return [AttendanceOut(**vars(r)) for r in _db().get_attendance(session_id)]


@app.post("/demo/attendance/capture", response_model=DemoCaptureOut)
async def demo_capture_attendance(
    request: Request,
    session_id: Annotated[str, Form(min_length=1, max_length=100)],
    image: Annotated[UploadFile, File()],
    user: CurrentUser = Depends(current_user),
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
    if user.role == "student" and match.student_id != user.student_id:
        raise HTTPException(403, "The captured face does not match the signed-in student account.")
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
async def process_attendance_frame(
    session_id: str,
    image: Annotated[UploadFile, File()],
    user: CurrentUser = Depends(current_user),
):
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
        expected_student_id=user.student_id if user.role == "student" else None,
    )
    state_key = f"{clean_session}:{user.student_id}" if user.role == "student" else clean_session
    saved_state = _db().get_session_state(state_key)
    if saved_state:
        runner.restore_state(saved_state)
    output = runner.process_frame(frame)
    _db().save_session_state(state_key, runner.export_state())
    return FrameOut(session_id=clean_session, stage=output.stage.value, status=output.status_text, instruction=output.sub_text)


@app.delete("/attendance/{session_id}/state", status_code=204)
async def reset_attendance_session(session_id: str, user: CurrentUser = Depends(current_user)):
    """Reset one in-memory verification flow; recorded attendance is retained."""
    state_key = f"{session_id}:{user.student_id}" if user.role == "student" else session_id
    _db().delete_session_state(state_key)


@app.exception_handler(ModelInitializationError)
async def model_error_handler(request: Request, exc: ModelInitializationError):
    return JSONResponse(status_code=503, content={"detail": f"Recognition model unavailable: {exc}"})
