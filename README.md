# face-attendance-recognition-app

FastAPI backend for the Face Attendance Recognition mobile app. It uses InsightFace recognition, MediaPipe active liveness challenges, and SQLite attendance storage. The mobile client sends camera frames to the API; it does not need a local webcam or desktop UI.

## Run

## Local development

Use Python 3.10, 3.11, or 3.12. Install dependencies and start locally with SQLite:

```powershell
python -m pip install -r requirements.txt
uvicorn api:app --host 0.0.0.0 --port 8000
```

For a temporary camera demo, open `http://127.0.0.1:8000/demo`. Allow camera access, register a student with at least three captured samples, then click **Capture image & mark attendance** for a one-photo identity check. This test shortcut skips active liveness and stores the result as `DEMO_CAPTURE`; the full multi-frame liveness endpoint remains available for the mobile flow. The browser camera works on `localhost` or an HTTPS URL.

Local development initializes InsightFace and MediaPipe at startup. The `data/models/face_landmarker.task` asset is included in this project. Open `http://localhost:8000/docs` for interactive API documentation. For phone testing, use the computer's LAN IP instead of `localhost` and allow port 8000 through the local firewall.

## Deploy to Vercel Hobby with Supabase

Vercel's filesystem and function memory are temporary, so the deployed app uses Supabase Postgres for students, embeddings, attendance, and session state. SQLite remains the local-development default.

On Vercel, MediaPipe liveness is unavailable because the serverless runtime does not provide `libEGL.so.1`. The service starts without liveness so the temporary `/demo` one-photo recognition flow works; `POST /attendance/{session_id}/frame` returns `503` there. Local deployments retain the full liveness flow.

1. Create a Supabase project and run [`supabase_schema.sql`](supabase_schema.sql) once in its SQL Editor.
2. In Vercel, import the GitHub repository and deploy from the project root. The Python entrypoint and runtime are set in `pyproject.toml`; `vercel.json` sets the Hobby maximum function duration and excludes local/test files.
3. Add these Vercel environment variables for Production (and Preview if needed):

   - `SUPABASE_URL` — Project URL from Supabase API settings.
   - `SUPABASE_SERVICE_ROLE_KEY` — server-only service role key. Never put this key in the mobile app.
   - `ENABLE_DEMO_CAPTURE=true` enables the temporary one-photo attendance demo on Vercel.

4. Deploy, wait for model initialization, then confirm `GET /health` responds and open `/docs`.

Compress each camera frame to under 4 MB. Enrollment submits multiple images in one request, so keep their combined multipart request below Vercel's 4.5 MB Hobby payload limit. The Vercel Hobby plan includes 4 active CPU-hours per month; CPU-based recognition is suitable for a small course demo, not sustained traffic. Supabase Free includes a 500 MB Postgres database and may pause projects after a week of low activity; restore it from the dashboard before a later demo if needed.

## API

- `GET /health` — backend/model readiness.
- `GET /students` — list enrolled students.
- `POST /students` — multipart form fields `student_id`, `name`, and 3–10 `images` (JPEG, PNG, or WebP) to enroll; only face embeddings are stored.
- `DELETE /students/{student_id}` — remove a student and linked records.
- `GET /attendance?session_id=...` — query attendance, optionally by session.
- `POST /attendance/{session_id}/frame` — multipart `image` frame. Send frames continuously; the response includes `stage`, `status`, and the current liveness `instruction`.
- `DELETE /attendance/{session_id}/state` — reset an in-progress in-memory verification flow.

Attendance session state is in memory, so run one server process/worker for now. Student embeddings and attendance are stored in `data/smartattend.db`. The recognition model is intended for academic/non-commercial research use; check its license before deployment.
