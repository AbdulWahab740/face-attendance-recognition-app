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

1. Create a Supabase project and run [`supabase_schema.sql`](supabase_schema.sql) in its SQL Editor. Re-run the updated script when adding authentication; it creates the `app_accounts` table and retains existing student/attendance rows. Old student records have no login accounts and need admin deletion/re-enrollment under `buffalo_sc`; deleting a student also removes linked attendance history.
2. In Vercel, import the GitHub repository and deploy from the project root. The Python entrypoint and runtime are set in `pyproject.toml`; `vercel.json` sets the Hobby maximum function duration and excludes local/test files.
3. Add these Vercel environment variables for Production (and Preview if needed):

   - `SUPABASE_URL` — Project URL from Supabase API settings.
   - `SUPABASE_SERVICE_ROLE_KEY` — server-only service role key. Never put this key in the mobile app.
   - `AUTH_SECRET` — random secret string with at least 32 characters, used to sign access tokens.
   - `ADMIN_EMAIL` and `ADMIN_PASSWORD` — provisions the first admin account. Use a password with at least 12 characters.
   - `ENABLE_DEMO_CAPTURE=true` enables the temporary one-photo attendance demo on Vercel.

4. Deploy, wait for model initialization, then confirm `GET /health` responds and open `/docs`.

Compress each camera frame to under 4 MB. Enrollment submits multiple images in one request, so keep their combined multipart request below Vercel's 4.5 MB Hobby payload limit. The Vercel Hobby plan includes 4 active CPU-hours per month; CPU-based recognition is suitable for a small course demo, not sustained traffic. Supabase Free includes a 500 MB Postgres database and may pause projects after a week of low activity; restore it from the dashboard before a later demo if needed.

## API

- `GET /health` — backend/model readiness.
- `POST /auth/register` — student self-signup with multipart fields `student_id`, `name`, `email`, `password`, and 3–10 `images`; returns a bearer token.
- `POST /auth/login` and `GET /auth/me` — login and identify the current role.
- `GET /students`, `POST /students`, `DELETE /students/{student_id}` — admin-only student management. Student images are used to create embeddings and are not stored.
- `GET /students/me` and `GET /students/me/attendance` — current student profile and own attendance only.
- `GET /attendance?session_id=...` — admin-only attendance query, optionally by session.
- `POST /demo/attendance/capture` — authenticated one-photo demo attendance (liveness skipped).
- `POST /attendance/{session_id}/frame` — authenticated multi-frame flow on hosts where MediaPipe liveness is available.
- `DELETE /attendance/{session_id}/state` — reset an in-progress in-memory verification flow.

Send the token from login/signup as `Authorization: Bearer <access_token>` on protected routes. Set `AUTH_SECRET` locally too; use `ADMIN_EMAIL` and `ADMIN_PASSWORD` to provision a local admin account.

Student accounts, embeddings, and attendance are stored in the configured database (`data/smartattend.db` locally, Supabase on Vercel). Attendance-flow state is also persisted between frame requests. The recognition model is intended for academic/non-commercial research use; check its license before deployment.
