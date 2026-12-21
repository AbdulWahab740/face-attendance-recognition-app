# Face Attendance Mobile App: Developer Guide

## 1. What the app does

The mobile app is the camera and user interface. It captures account/student details and photos, sends them to the FastAPI backend, and displays the result. The backend performs face detection/recognition and saves records to Supabase on Vercel (SQLite locally). The app must never contain the Supabase service-role key or run recognition locally.

Set the deployed `API_BASE_URL` to `https://abdulwahab740-face-attendance-recog.vercel.app`. Local development can use `http://<computer-LAN-IP>:8000` when the phone and computer share a network. Use HTTPS for the deployed API.

## 2. Screens to build

| Screen | Purpose and main actions |
| --- | --- |
| **Welcome / Login** | One login form for all users; the backend determines whether the account is admin or student. Do not let a user choose or submit their own role. Include a link to student sign-up. |
| **Student Sign-up** | Let a new student create their own account and enroll their face with ID, name, email, password, and 3–5 photos. The server assigns the `student` role. No public admin sign-up. |
| **Admin Dashboard** | Show student count and recent attendance. Admin can manage students and start attendance using a manually entered/selected session ID. The present API has no summary endpoint, so counts can be calculated from list responses for the demo. |
| **Student Home** | Show the signed-in student's attendance and a **Mark Attendance** action. Students can view only their own history. |
| **Start Attendance** | Enter or choose a `session_id` (for example, a class plus date). There is no session-create/list endpoint, so the app owns this selection for now. Keep the same ID for everyone in one class meeting. |
| **Attendance Camera** | Request camera permission, show a face guide and capture preview. On the current Vercel demo, take one clear still photo and submit it once to `POST /demo/attendance/capture`. Show the returned name and status. Do not continuously upload video frames in demo mode. |
| **Attendance Result** | Show marked/already-marked, student name/ID, session, and similarity (for demo capture). Provide **Scan next student** and **History** actions. |
| **Attendance History** | Load attendance filtered by `session_id`; admin sees the class/session records and students see only their own records. The current API does not yet enforce this access split. |
| **Admin: Manage Students** | Admin can list, add, and delete enrolled students. Confirm before deletion because it also removes that student's attendance records. |
| **Student: Face Enrollment** | Collect the signed-in student's details and capture 3–5 usable still photos (the API accepts 3–10). Recommend center, slight left, and slight right views. Preview/retry photos before submission. Blink is an attendance liveness action, not an enrollment requirement. |

For enrollment, the backend currently checks that each photo contains exactly one face and passes image-quality checks. It does not enforce a specific left/center/right pose. The backend stores face embeddings and student details, not the submitted image files.

## 3. Current Vercel limitation

The current Vercel serverless runtime does not provide `libEGL.so.1`, which MediaPipe needs for blink/head-turn liveness. The backend now starts without liveness so the one-photo demo can run. On Vercel, `GET /health` reports `"liveness_model":"unavailable"`, and the multi-frame endpoint below returns HTTP `503`.

For the semester demo on Vercel, use `POST /demo/attendance/capture`. This shortcut recognizes one photo but **does not verify liveness**, so describe it as a demo flow. This route now requires a signed-in admin or student; student accounts can only mark attendance when the recognized face matches that student's account. The full liveness flow is available when the backend runs in a compatible environment with MediaPipe initialized; the mobile app can switch to it when that deployment is ready.

Vercel project environment variables required by the backend:

- `SUPABASE_URL`
- `SUPABASE_SERVICE_ROLE_KEY` (backend only; never ship to the app)
- `AUTH_SECRET` (random secret of at least 32 characters for signing access tokens)
- `ADMIN_EMAIL` and `ADMIN_PASSWORD` (provision the first admin; password must be at least 12 characters)
- `ENABLE_DEMO_CAPTURE=true` (enables the demo capture endpoint)

Before deploying the new auth code, run the updated `supabase_schema.sql` in Supabase SQL Editor to create the private `app_accounts` table. Existing student/attendance data is retained. Add the auth/admin variables in Vercel and redeploy; startup will fail if required Vercel auth settings or the account table are missing.

## 4. API contract

All routes are relative to `API_BASE_URL`. Protected routes require `Authorization: Bearer <access_token>`. Image routes use `multipart/form-data`. Upload JPEG, PNG, or WebP; keep every image below 4 MB. Vercel's total request limit is about 4.5 MB including multipart data, so compress enrollment images and keep the entire request under that limit (roughly 500-800 KB per photo is a practical target).

### Health

`GET /health`

Example response:

```json
{
  "status": "ok",
  "recognition_model": "ready",
  "liveness_model": "unavailable"
}
```

Use this to show backend availability and choose the supported attendance flow. Do not assume liveness is ready just because the API is online.

### Student signup and login

`POST /auth/register` is public and accepts multipart fields `student_id`, `name`, `email`, `password`, and `images` (repeat `images` 3-10 times). Password must be at least 12 characters. Signup creates the student's profile, face embeddings, and student account, then returns an access token (`201 Created`). The server always assigns the `student` role.

Email ownership is not verified yet; there is no OTP/email service. For the semester demo, tell students to use their own address. Add verification or admin approval if the system is used beyond the demo.

`POST /auth/login` accepts JSON:

```json
{"email":"student@example.edu","password":"example-password"}
```

Success returns:

```json
{
  "access_token": "<signed-token>",
  "token_type": "bearer",
  "expires_in": 43200,
  "user": {"email":"student@example.edu","role":"student","student_id":"2023-uam-1977"}
}
```

Store the token using the mobile platform's secure credential storage and send it as a Bearer token on protected calls. Tokens expire after 12 hours; ask the user to log in again on `401`. There is no server-side logout endpoint: logging out means deleting the token from the device. `GET /auth/me` returns `{email, role, student_id}`. Use the returned role to select admin/student navigation; the API also enforces permissions.

### Admin student management

`POST /students` is admin-only and accepts multipart fields `student_id`, `name`, `email`, `password` (minimum 12 characters), and `images` (repeat 3-10 times). It creates the student profile, login account, and face embeddings.

- `GET /students` is admin-only; returns an array of `{student_id, name, created_at}`.
- `GET /students/me` is student-only; returns the signed-in student's profile.
- `GET /students/me/attendance?session_id=...` is student-only; returns only the signed-in student's attendance, optionally filtered by session.
- `DELETE /students/{student_id}` is admin-only; returns `204 No Content` on success or `404` if missing. Deletion also removes that student's account, embeddings, and attendance.

### Demo attendance: current Vercel flow

`POST /demo/attendance/capture` requires a Bearer token and multipart fields `session_id` (1-100 characters) and `image` (one captured photo). A student can mark attendance only when the recognized face matches their own account; an admin can scan any enrolled student.

Example response (`200 OK`):

```json
{
  "session_id": "BSCS-7thC-2026-12-19",
  "status": "DEMO CAPTURE RECORDED",
  "student_id": "2023-uam-1977",
  "student_name": "Student Name",
  "similarity": 0.72,
  "liveness_result": "DEMO_CAPTURE"
}
```

`status` can also be `ALREADY MARKED` if that student already has attendance for the same session. Prevent repeated submissions while a request is in progress and display the server response if a duplicate is returned.

### Full multi-frame attendance: liveness-capable host only

`POST /attendance/{session_id}/frame` requires a Bearer token and multipart field `image` (one frame per request). A student is matched only against their own enrollment; an admin can scan any enrolled student. Send frames only while the user is on the attendance screen. Display the newest `status` and `instruction` values returned by the backend.

Example response (`200 OK`):

```json
{
  "session_id": "BSCS-7thC-2026-12-19",
  "stage": "LIVENESS_CHALLENGE",
  "status": "Student: Student Name (2023-uam-1977)",
  "instruction": "Turn your head left ..."
}
```

Stop sending frames when the flow finishes or the user leaves the camera screen. On the current Vercel deployment this route returns `503`; use the one-photo demo route instead. `DELETE /attendance/{session_id}/state` resets an in-progress flow (`204 No Content`) without deleting recorded attendance. Students can reset only their own flow; admins reset the class flow.

### Attendance history

- `GET /attendance` and `GET /attendance?session_id=<encoded-session-id>` are admin-only.
- Students use `GET /students/me/attendance` and cannot request another student's ID.

Each record is `{id, student_id, session_id, timestamp, liveness_result}`. Attendance is unique per student and session.

## 5. UI states and error handling

- Show loading while an API request is in progress and block duplicate button taps.
- `401`: credentials are incorrect or the token expired; show login again.
- `403`: role cannot access that action, or the recognized face does not match the signed-in student.
- `409`: email or student ID is already registered; offer login or a different ID.
- `413`: image/request is too large; recompress the photo and retry.
- `415`: unsupported image format; send JPEG, PNG, or WebP.
- `422`: face count, quality, or recognition check failed; show the backend's `detail` and let the user retake the photo.
- `404` from demo capture: `ENABLE_DEMO_CAPTURE` is not enabled on the Vercel deployment.
- `503` from multi-frame attendance: liveness is unavailable on Vercel; direct the user to the demo capture flow.
- Network/5xx errors: keep the captured data available for retry, show a concise message, and do not claim attendance was recorded until the API confirms it.

## 6. Roles and remaining scope

The backend code implements student self-signup/login and admin login. Public signup always creates a student role; an admin account is provisioned from server environment variables and cannot be created by choosing "admin" in the app. Admins can list, enroll, and delete students and view class attendance. Students can view their own profile/history and can only mark attendance when the recognized face matches their account.

Before deploying the updated backend, run the updated `supabase_schema.sql` in Supabase SQL Editor to add the private `app_accounts` table. Existing student/attendance rows remain, but old student rows have no login account; they must be removed by the admin and re-enrolled under the current `buffalo_sc` model before those students can sign in. Deleting those old rows also deletes their linked attendance history. Configure `AUTH_SECRET`, `ADMIN_EMAIL`, and `ADMIN_PASSWORD` in Vercel, in addition to the Supabase variables. API docs for the deployed routes are at `https://abdulwahab740-face-attendance-recog.vercel.app/docs` after deployment.

There is still no student-edit endpoint, class/session management endpoint, dashboard-statistics endpoint, or password-reset flow. Keep session ID selection in the app until session management is added.
