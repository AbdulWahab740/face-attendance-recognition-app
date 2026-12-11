# SmartAttend AI

**Facial Recognition Attendance System with Randomized Active Liveness Detection and Identity Re-Verification**

An academic classroom prototype built with Python (3.10 / 3.11), OpenCV, InsightFace (`buffalo_l`), MediaPipe Face Landmarker, SQLite, PySerial, and ESP32.

---

## 1. System Architecture

1. **Webcam Capture (`camera.py`):** Captures frames via OpenCV (`640×480` processing resolution) with clean startup, disconnect handling, and resource release.
2. **Image-Quality Gate (`quality.py`):** Rejects frames with 0 or >1 faces, small bounding boxes, poor brightness, or excessive blur (Laplacian variance) before recognition.
3. **Face Detection & ArcFace Recognition (`detector_recognizer.py`):** Uses InsightFace `buffalo_l` (ONNX Runtime CPU) to extract L2-normalized 512-d embeddings. Identity verification requires passing a cosine similarity threshold (`0.45`), best-vs-second-best margin (`0.08`), and 5 consecutive-frame votes.
4. **MediaPipe Liveness Measurement (`liveness.py`):** Uses MediaPipe Face Landmarker Tasks API (`face_landmarker.task`) with facial transformation matrices (head yaw) and `eyeBlinkLeft` / `eyeBlinkRight` blendshapes.
5. **Randomized Active Liveness Challenge (`challenge.py`):** State machine (`IDLE` → `WAITING_FOR_ACTION` → `WAITING_FOR_CENTER` → `SUCCESS` / `FAILED` / `TIMEOUT`) generating 2–3 non-repeating actions (`TURN_LEFT`, `TURN_RIGHT`, `BLINK`) with a 4-second per-action timeout.
6. **Periodic Identity Re-Verification (`detector_recognizer.py` + `main.py`):** Re-computes ArcFace embeddings every N frames during the challenge (and at completion) to ensure the same verified student completes the challenge.
7. **SQLite Persistence (`database.py`):** Stores student metadata, 512-d float32 embedding BLOBs (never permanent face photos), and attendance records with a `UNIQUE(student_id, session_id)` constraint.
8. **ESP32 Hardware Feedback (`hardware.py` + `esp32/smartattend_esp32.ino`):** Sends `OK\n` or `FAIL\n` over USB serial at 115200 baud; operates gracefully if the ESP32 is disconnected.

---

## 2. Windows PowerShell Setup & Run Instructions

> **Prerequisites:**
> - **Python 3.10 or 3.11 (64-bit)** from [python.org](https://www.python.org/downloads/windows/).
> - **Microsoft C++ Build Tools** (*Desktop development with C++*) if `insightface` compiles C++ extensions on Windows.
> - Download MediaPipe's `face_landmarker.task` model asset and place it at `data/models/face_landmarker.task`.

```powershell
cd "C:\Users\user\AI project"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py --health-check
```

### Running the Application

- **Enroll a student:** `python enroll.py`
- **Run full attendance system:** `python main.py --session CS101_L1`
- **View recorded attendance:** `python main.py --view-attendance --session CS101_L1`
- **Diagnostic modes:** `--preview` (quality only), `--recognize` (recognition only), `--liveness-diag` (MediaPipe yaw/blink only)
- **Run evaluation on a trial CSV:** `python evaluate.py path/to/trials.csv`
- **Run automated unit tests:** `python -m pytest -v`

---

## 3. ESP32 Hardware Wiring Guide

Flash [esp32/smartattend_esp32.ino](esp32/smartattend_esp32.ino) to your ESP32 using Arduino IDE (115200 baud, close Serial Monitor before running Python), then connect over USB:

| ESP32 Pin | Component | Notes |
| :--- | :--- | :--- |
| `GPIO 25` | Green LED (+) | Series **220–330 Ω** current-limiting resistor to GND |
| `GPIO 26` | Red LED (+) | Series **220–330 Ω** current-limiting resistor to GND |
| `GPIO 27` | Active Buzzer (+) | Negative leg to GND |
| `GND` | Common Ground | Shared ground for LEDs and buzzer |

Configure the COM port in [config.py](config.py) (`HardwareConfig.serial_port`, e.g., `"COM3"`).

---

## 4. SQLite Database Schema

Stored locally at `data/smartattend.db` (excluded from Git):

- **`students`**: `id TEXT PRIMARY KEY`, `name TEXT NOT NULL`, `created_at TEXT NOT NULL`
- **`embeddings`**: `id INTEGER PRIMARY KEY AUTOINCREMENT`, `student_id TEXT NOT NULL`, `embedding BLOB NOT NULL` (512-d `float32`), `created_at TEXT NOT NULL`
- **`attendance`**: `id INTEGER PRIMARY KEY AUTOINCREMENT`, `student_id TEXT NOT NULL`, `session_id TEXT NOT NULL`, `timestamp TEXT NOT NULL`, `liveness_result TEXT NOT NULL`, `UNIQUE (student_id, session_id)`

---

## 5. Volunteer Testing Plan & Report Template

### Protocol (15–20 Volunteers, Written Consent)
- Obtain written informed consent from all participants; delete enrollment/test DB after evaluation.
- Collect ≥20 attempts per attack type where feasible:
  1. Genuine students (varied lighting & distances)
  2. Unknown people & look-alikes
  3. Printed photograph
  4. Photograph on phone screen
  5. Pre-recorded video on phone screen
  6. Replayed video attempting a newly randomized challenge sequence

### Test Report Template

| Scenario | Attempts | Accepted | Rejected | Timeout | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Genuine (normal lighting) | | | | | |
| Genuine (low/bright lighting) | | | | | |
| Unknown / Look-alike | | | | | |
| Printed photo | | | | | |
| Phone photo | | | | | |
| Phone video / Replay | | | | | |

---

## 6. Known Limitations

- **Academic classroom prototype:** Randomized head turns and blinks deter printed photos and simple static/replay attacks, but are **not** deepfake-proof or suitable for high-security authentication.
- **CPU inference latency:** Running InsightFace `buffalo_l` on CPU can reduce frame rate on older laptops; re-verification is throttled every 5 frames by default.
- **Calibration required:** Default thresholds (`similarity_threshold=0.45`, `yaw_threshold_deg=20.0`, `blink_threshold=0.50`) are starting values and must be calibrated with your webcam and participants.
- **InsightFace license:** `buffalo_l` is restricted to non-commercial research use.
