# face-attendance-recognition-app

FastAPI backend for the Face Attendance Recognition mobile app. It uses InsightFace recognition, MediaPipe active liveness challenges, and SQLite attendance storage. The mobile client sends camera frames to the API; it does not need a local webcam or desktop UI.

## Run

Use Python 3.10 or 3.11. Install dependencies and start the server:

```powershell
python -m pip install -r requirements.txt
uvicorn api:app --host 0.0.0.0 --port 8000
```

The server initializes InsightFace and MediaPipe models at startup. Place `face_landmarker.task` at `data/models/face_landmarker.task`. Open `http://localhost:8000/docs` for interactive API documentation. For phone testing, use the computer's LAN IP instead of `localhost` and allow port 8000 through the local firewall.

## API

- `GET /health` — backend/model readiness.
- `GET /students` — list enrolled students.
- `POST /students` — multipart form fields `student_id`, `name`, and 3–10 `images` (JPEG, PNG, or WebP) to enroll; only face embeddings are stored.
- `DELETE /students/{student_id}` — remove a student and linked records.
- `GET /attendance?session_id=...` — query attendance, optionally by session.
- `POST /attendance/{session_id}/frame` — multipart `image` frame. Send frames continuously; the response includes `stage`, `status`, and the current liveness `instruction`.
- `DELETE /attendance/{session_id}/state` — reset an in-progress in-memory verification flow.

Attendance session state is in memory, so run one server process/worker for now. Student embeddings and attendance are stored in `data/smartattend.db`. The recognition model is intended for academic/non-commercial research use; check its license before deployment.
