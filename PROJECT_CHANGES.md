# Face Attendance App - Mobile Developer Handoff

## Backend connection

**API base URL:** `https://abdulwahab740-face-attendance-recog.vercel.app`

All routes below are relative to this URL. The authentication routes described here are implemented in the project code and will be available on the live URL after the updated backend is deployed. Interactive API docs are at `<API_BASE_URL>/docs`.

Send protected requests with:

```http
Authorization: Bearer <access_token>
```

Store the token in the mobile platform's secure storage. It expires after 12 hours. On logout, remove it from the device; there is no logout endpoint.

## Screens and user flows

### 1. Login

Use one login screen for both roles. Ask for email and password, then call `POST /auth/login`. Do not provide a role selector: the API determines the role and returns it in `user.role`.

```json
{
  "email": "student@example.edu",
  "password": "student-password"
}
```

On success, save the token securely and navigate according to the returned role:

```json
{
  "access_token": "<signed-token>",
  "token_type": "bearer",
  "expires_in": 43200,
  "user": {
    "email": "student@example.edu",
    "role": "student",
    "student_id": "2023-uam-1977"
  }
}
```

If the role is `admin`, open the admin dashboard. If it is `student`, open the student home screen.

### 2. Student sign-up and face enrollment

Allow a new student to create their own account. Collect student ID, name, email, password, and 3-10 face photos. A practical first-time flow captures three or more clear views: center, slight left, and slight right. These angles are recommendations; the API checks face count and image quality but does not enforce pose angles. Blink is an attendance liveness action, not an enrollment requirement.

Submit multipart form data to `POST /auth/register`:

| Field | Value |
| --- | --- |
| `student_id` | Student ID, 1-100 characters |
| `name` | Student's display name, 1-200 characters |
| `email` | Student email |
| `password` | At least 12 characters |
| `images` | Repeat this field 3-10 times, one image per photo |

The response is the same token structure as login (`201 Created`). Save the token and navigate to the student home screen. Signup always creates a student account; the client must never send a role.

### 3. Admin dashboard

The admin dashboard should provide:

- Student count and recent attendance. There is no summary endpoint, so calculate these from `GET /students` and `GET /attendance` for now.
- Navigation to student management, attendance camera, and attendance history.
- A session/class ID field when starting an attendance scan. Session IDs are currently supplied by the app; there is no create/list session API. Use one stable ID for the whole class meeting, such as `BSCS-7thC-2026-12-21`.

The first admin account is provisioned by the backend environment configuration. There is no public admin signup screen.

### 4. Admin student management

Show students from `GET /students`. Provide an add-student form and a delete action with a confirmation dialog.

For admin enrollment, send multipart form data to `POST /students` with `student_id`, `name`, `email`, `password`, and 3-10 repeated `images` fields. This creates the student's profile, login account, and face embeddings. Password must be at least 12 characters.

`DELETE /students/{student_id}` deletes the student account, face embeddings, and attendance history. Explain the impact before confirming.

### 5. Student home and profile

Use `GET /auth/me` to restore the signed-in account and `GET /students/me` to load the student's profile. Students must not be shown the admin-wide student list or class-wide attendance endpoint.

### 6. Attendance camera and result

On the current Vercel setup, use the one-photo demo flow:

1. Ask for camera permission and show a clear face guide.
2. Let the student select/enter a session ID.
3. Capture one still image, show a preview, and let the user retake it.
4. Submit one request to `POST /demo/attendance/capture` with multipart fields `session_id` and `image`.
5. Display the response name, student ID, status, similarity, and result type. Do not claim success until the server confirms it.

Example successful response:

```json
{
  "session_id": "BSCS-7thC-2026-12-21",
  "status": "DEMO CAPTURE RECORDED",
  "student_id": "2023-uam-1977",
  "student_name": "Student Name",
  "similarity": 0.72,
  "liveness_result": "DEMO_CAPTURE"
}
```

`status` can be `ALREADY MARKED` when the student already has attendance for that session. Students can only mark attendance if the recognized face matches their signed-in account. Admins can scan any enrolled student.

### 7. Attendance history

- Admin: `GET /attendance` for all records, or `GET /attendance?session_id=<encoded-id>` for one session.
- Student: `GET /students/me/attendance`, optionally with `?session_id=<encoded-id>`. This always returns the signed-in student's records; do not send a student ID to request someone else's attendance.

Each item contains `id`, `student_id`, `session_id`, `timestamp`, and `liveness_result`. Values include `DEMO_CAPTURE` for the one-photo demo and `PASS` for a successful full liveness flow.

## Full liveness flow (not available on current Vercel deployment)

The backend also has `POST /attendance/{session_id}/frame`, which accepts one multipart `image` frame per call and returns `session_id`, `stage`, `status`, and `instruction`. In a liveness-capable environment, keep sending frames only while the attendance screen is active and display the latest backend text as camera guidance. Stop when the user leaves the screen or the flow completes. `DELETE /attendance/{session_id}/state` resets an in-progress flow without deleting recorded attendance.

On the current Vercel runtime, `/health` reports `liveness_model: unavailable` and the frame route returns `503`. Use the one-photo route there; it skips blink/head-turn verification. The app should check `/health` before offering a liveness flow.

## Upload and error handling

- Supported formats: JPEG, PNG, WebP. Each image must be under 4 MB.
- Vercel's request limit is about 4.5 MB total, including multipart overhead. Compress enrollment photos to roughly 500-800 KB each and keep the complete request below that limit.
- `401`: bad credentials or expired token. Return to login.
- `403`: role not allowed, or recognized face does not match the signed-in student.
- `404` from demo capture: demo capture is disabled in backend configuration.
- `409`: email or student ID is already registered. Offer login or a different ID.
- `413`: request/image too large. Recompress and retry.
- `415`: unsupported image format.
- `422`: face count, quality, or recognition failed. Show the backend's `detail` and offer a retake.
- `503` from the frame route on Vercel: liveness is unavailable; use one-photo attendance.

Disable submit buttons while a request is pending to avoid duplicate requests. Preserve the screen and let users retry after network failures.

## Current product gaps

There is no email verification, password reset, student profile editing, session management, or dashboard summary API. Student email ownership is not verified, so the current signup flow is suitable for a semester demo only. The repository's existing `/demo` HTML page predates authentication and does not attach bearer tokens; update it if that page will remain in use instead of the new mobile client.
