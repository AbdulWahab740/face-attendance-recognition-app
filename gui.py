"""Tkinter + Pillow desktop frontend for SmartAttend AI.

Runs heavy models (InsightFace buffalo_l and MediaPipe Face Landmarker) in a
background worker thread while rendering the 640x480 camera feed and status
updates smoothly on the Tkinter main thread.
"""

from __future__ import annotations

import logging
import threading
import tkinter as tk
from dataclasses import dataclass, field
from tkinter import messagebox, ttk
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageTk

from camera import CameraCapture
from config import DEFAULT_CONFIG, CameraConfig, ensure_directories, setup_logging
from database import DatabaseManager
from detector_recognizer import FaceDetectorRecognizer
from enroll import POSE_PROMPTS
from hardware import HardwareController
from liveness import LivenessDetector
from main import AttendanceSessionRunner
from quality import QualityChecker, TemporaryFaceDetector

logger = logging.getLogger(__name__)


CAMERA_OPTIONS: dict[str, int] = {
    "Laptop Camera (0)": 0,
    "Phone Camera (1)": 1,
    "External Camera (2)": 2,
}


@dataclass
class SharedUIState:
    """Thread-safe snapshot shared between the camera, AI worker, and Tkinter UI."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    raw_frame: np.ndarray | None = None
    raw_seq: int = 0
    display_rgb: np.ndarray | None = None
    display_seq: int = 0
    mode: str = "IDLE"  # IDLE | ATTENDANCE | ENROLL
    status_text: str = "Initializing models..."
    sub_text: str = "Please wait"
    status_color: str = "#facc15"
    models_ready: bool = False
    esp32_connected: bool = False
    enroll_done: bool = False
    enroll_error: str = ""
    refresh_tables: bool = False
    overlay_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)
    overlay_bgr: tuple[int, int, int] = (0, 200, 0)


class SmartAttendGUI:
    """Desktop GUI for SmartAttend AI."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("SmartAttend AI — Attendance & Liveness System")
        self.root.configure(bg="#111827")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.state = SharedUIState()
        self._stop_event = threading.Event()
        self._capture_requested = threading.Event()
        self._mode_lock = threading.Lock()
        self._target_mode = "IDLE"
        self._session_id = DEFAULT_CONFIG.default_session_id
        self._enroll_id = ""
        self._enroll_name = ""
        self._camera_index = DEFAULT_CONFIG.camera.device_index
        self._camera_switch_requested = threading.Event()

        self._photo_ref: ImageTk.PhotoImage | None = None
        self._last_rendered_seq: int = -1
        self._build_ui()

        self._cam_worker = threading.Thread(target=self._camera_worker, daemon=True)
        self._worker = threading.Thread(target=self._vision_worker, daemon=True)
        self._cam_worker.start()
        self._worker.start()
        self.root.after(20, self._poll_ui)

    def _build_ui(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TNotebook", background="#1f2937", borderwidth=0)
        style.configure("TNotebook.Tab", background="#374151", foreground="#f9fafb", padding=[10, 4])
        style.map("TNotebook.Tab", background=[("selected", "#2563eb")])
        style.configure("Treeview", background="#1f2937", foreground="#f9fafb", fieldbackground="#1f2937", rowheight=24)
        style.configure("Treeview.Heading", background="#374151", foreground="#f9fafb")

        container = tk.Frame(self.root, bg="#111827", padx=12, pady=12)
        container.pack(fill=tk.BOTH, expand=True)

        # Left: Camera Feed & Status
        left = tk.Frame(container, bg="#1f2937", padx=10, pady=10)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=False)

        top_bar = tk.Frame(left, bg="#1f2937")
        top_bar.pack(fill=tk.X, pady=(0, 6))

        self.lbl_banner = tk.Label(
            top_bar,
            text="SmartAttend AI",
            font=("Segoe UI", 13, "bold"),
            fg="#f9fafb",
            bg="#1f2937",
            anchor="w",
        )
        self.lbl_banner.pack(side=tk.LEFT)

        tk.Label(top_bar, text="Camera:", fg="#d1d5db", bg="#1f2937").pack(side=tk.RIGHT, padx=(8, 4))
        default_label = next(
            (lbl for lbl, idx in CAMERA_OPTIONS.items() if idx == DEFAULT_CONFIG.camera.device_index),
            "Laptop Camera (0)",
        )
        self.var_cam = tk.StringVar(value=default_label)
        self.cmb_cam = ttk.Combobox(
            top_bar,
            textvariable=self.var_cam,
            values=tuple(CAMERA_OPTIONS.keys()),
            width=18,
            state="readonly",
        )
        self.cmb_cam.pack(side=tk.RIGHT)
        self.cmb_cam.bind("<<ComboboxSelected>>", lambda _e: self._switch_camera())

        self.lbl_video = tk.Label(left, bg="#000000", width=640, height=480)
        self.lbl_video.pack()

        self.lbl_status = tk.Label(
            left,
            text="Initializing models...",
            font=("Segoe UI", 11, "bold"),
            fg="#facc15",
            bg="#1f2937",
            anchor="w",
        )
        self.lbl_status.pack(fill=tk.X, pady=(8, 2))

        self.lbl_sub = tk.Label(
            left,
            text="Please wait",
            font=("Segoe UI", 10),
            fg="#d1d5db",
            bg="#1f2937",
            anchor="w",
        )
        self.lbl_sub.pack(fill=tk.X)

        self.lbl_hw = tk.Label(
            left,
            text="Models: Loading... | ESP32: Checking...",
            font=("Segoe UI", 9),
            fg="#9ca3af",
            bg="#1f2937",
            anchor="w",
        )
        self.lbl_hw.pack(fill=tk.X, pady=(4, 0))

        # Right: Clear Step-by-Step Tabs (Insert New Face | Verify Against Database | Records)
        right = tk.Frame(container, bg="#111827", padx=12)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        notebook = ttk.Notebook(right)
        notebook.pack(fill=tk.BOTH, expand=True)

        tab_verify = tk.Frame(notebook, bg="#1f2937", padx=12, pady=12)
        tab_enroll = tk.Frame(notebook, bg="#1f2937", padx=12, pady=12)
        tab_records = tk.Frame(notebook, bg="#1f2937", padx=12, pady=12)
        notebook.add(tab_enroll, text="1. Insert New Face")
        notebook.add(tab_verify, text="2. Verify Against Database")
        notebook.add(tab_records, text="3. Saved Students & Attendance")

        # --- TAB 1: INSERT NEW FACE ---
        tk.Label(
            tab_enroll,
            text="Insert New Student Face into Database",
            font=("Segoe UI", 11, "bold"),
            fg="#f9fafb",
            bg="#1f2937",
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 8))

        tk.Label(
            tab_enroll,
            text="Stores 4 pose-guided 512-d ArcFace embeddings locally (no photos saved).",
            font=("Segoe UI", 9),
            fg="#9ca3af",
            bg="#1f2937",
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 10))

        row_id = tk.Frame(tab_enroll, bg="#1f2937")
        row_id.pack(fill=tk.X, pady=4)
        tk.Label(row_id, text="Student ID:", width=12, anchor="w", fg="#e5e7eb", bg="#1f2937").pack(side=tk.LEFT)
        self.ent_id = tk.Entry(row_id, bg="#374151", fg="#f9fafb", insertbackground="#f9fafb")
        self.ent_id.pack(side=tk.LEFT, fill=tk.X, expand=True)

        row_name = tk.Frame(tab_enroll, bg="#1f2937")
        row_name.pack(fill=tk.X, pady=4)
        tk.Label(row_name, text="Full Name:", width=12, anchor="w", fg="#e5e7eb", bg="#1f2937").pack(side=tk.LEFT)
        self.ent_name = tk.Entry(row_name, bg="#374151", fg="#f9fafb", insertbackground="#f9fafb")
        self.ent_name.pack(side=tk.LEFT, fill=tk.X, expand=True)

        row_enr_btns = tk.Frame(tab_enroll, bg="#1f2937")
        row_enr_btns.pack(fill=tk.X, pady=(10, 6))
        tk.Button(
            row_enr_btns,
            text="Start Insert Face",
            bg="#2563eb",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            command=self._start_enrollment,
            padx=12,
            pady=6,
        ).pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(
            row_enr_btns,
            text="Capture Sample (SPACE)",
            bg="#d97706",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            command=self._trigger_capture,
            padx=12,
            pady=6,
        ).pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(
            row_enr_btns,
            text="Cancel",
            bg="#4b5563",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            command=self._stop_mode,
            padx=10,
            pady=6,
        ).pack(side=tk.LEFT)

        self.lbl_enroll_count = tk.Label(
            tab_enroll,
            text="Currently enrolled in database: 0 students",
            font=("Segoe UI", 9, "bold"),
            fg="#60a5fa",
            bg="#1f2937",
            anchor="w",
        )
        self.lbl_enroll_count.pack(fill=tk.X, pady=(10, 0))

        # --- TAB 2: VERIFY AGAINST DATABASE ---
        tk.Label(
            tab_verify,
            text="Verify Face Against Existing Database",
            font=("Segoe UI", 11, "bold"),
            fg="#f9fafb",
            bg="#1f2937",
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 8))

        tk.Label(
            tab_verify,
            text="Matches live face against enrolled students, runs active liveness + re-verification, and marks attendance.",
            font=("Segoe UI", 9),
            fg="#9ca3af",
            bg="#1f2937",
            anchor="w",
            wraplength=420,
            justify="left",
        ).pack(fill=tk.X, pady=(0, 10))

        row_sess = tk.Frame(tab_verify, bg="#1f2937")
        row_sess.pack(fill=tk.X, pady=(0, 10))
        tk.Label(row_sess, text="Session ID:", width=12, anchor="w", fg="#e5e7eb", bg="#1f2937").pack(side=tk.LEFT)
        self.ent_session = tk.Entry(row_sess, bg="#374151", fg="#f9fafb", insertbackground="#f9fafb")
        self.ent_session.insert(0, DEFAULT_CONFIG.default_session_id)
        self.ent_session.pack(side=tk.LEFT, fill=tk.X, expand=True)

        row_btns = tk.Frame(tab_verify, bg="#1f2937")
        row_btns.pack(fill=tk.X)
        self.btn_start_att = tk.Button(
            row_btns,
            text="Start Verify & Attendance",
            bg="#16a34a",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            command=self._start_attendance,
            padx=12,
            pady=6,
        )
        self.btn_start_att.pack(side=tk.LEFT, padx=(0, 8))
        self.btn_stop = tk.Button(
            row_btns,
            text="Stop / Idle",
            bg="#4b5563",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            command=self._stop_mode,
            padx=12,
            pady=6,
        )
        self.btn_stop.pack(side=tk.LEFT)

        self.root.bind("<space>", lambda _e: self._trigger_capture())

        # --- TAB 3: SAVED STUDENTS & ATTENDANCE ---
        tk.Label(tab_records, text="Attendance Records", fg="#f9fafb", bg="#1f2937", font=("Segoe UI", 10, "bold"), anchor="w").pack(fill=tk.X)
        self.tree_att = ttk.Treeview(tab_records, columns=("id", "student", "session", "time", "liveness"), show="headings", height=7)
        for col, title, w in (("id", "ID", 36), ("student", "Student", 85), ("session", "Session", 90), ("time", "Timestamp", 155), ("liveness", "Result", 60)):
            self.tree_att.heading(col, text=title)
            self.tree_att.column(col, width=w, anchor="w")
        self.tree_att.pack(fill=tk.BOTH, expand=True, pady=(4, 10))

        tk.Label(tab_records, text="Enrolled Students in Database", fg="#f9fafb", bg="#1f2937", font=("Segoe UI", 10, "bold"), anchor="w").pack(fill=tk.X)
        self.tree_stu = ttk.Treeview(tab_records, columns=("id", "name", "created"), show="headings", height=6)
        for col, title, w in (("id", "Student ID", 100), ("name", "Name", 160), ("created", "Created At", 160)):
            self.tree_stu.heading(col, text=title)
            self.tree_stu.column(col, width=w, anchor="w")
        self.tree_stu.pack(fill=tk.BOTH, expand=True, pady=(4, 6))

        stu_btns = tk.Frame(tab_records, bg="#1f2937")
        stu_btns.pack(fill=tk.X)
        tk.Button(stu_btns, text="Delete Selected Student", bg="#dc2626", fg="white", command=self._delete_selected_student).pack(side=tk.LEFT)
        tk.Button(stu_btns, text="Refresh All", bg="#374151", fg="white", command=self._refresh_tables).pack(side=tk.RIGHT)

        self._refresh_tables()

    def _start_attendance(self) -> None:
        sess = self.ent_session.get().strip() or DEFAULT_CONFIG.default_session_id
        with self._mode_lock:
            self._session_id = sess
            self._target_mode = "ATTENDANCE"

    def _stop_mode(self) -> None:
        with self._mode_lock:
            self._target_mode = "IDLE"

    def _switch_camera(self) -> None:
        idx = CAMERA_OPTIONS.get(self.var_cam.get())
        if idx is None:
            return
        with self._mode_lock:
            self._camera_index = idx
        self._camera_switch_requested.set()

    def _start_enrollment(self) -> None:
        sid = self.ent_id.get().strip()
        name = self.ent_name.get().strip()
        if not sid or not name:
            messagebox.showwarning("Missing Info", "Please enter both Student ID and Name.")
            return
        with self._mode_lock:
            self._enroll_id = sid
            self._enroll_name = name
            self._target_mode = "ENROLL"

    def _trigger_capture(self) -> None:
        with self._mode_lock:
            if self._target_mode == "ENROLL":
                self._capture_requested.set()

    def _refresh_tables(self) -> None:
        for item in self.tree_att.get_children():
            self.tree_att.delete(item)
        for item in self.tree_stu.get_children():
            self.tree_stu.delete(item)

        db = DatabaseManager()
        try:
            db.connect()
            db.initialize_schema()
            for rec in db.get_attendance():
                self.tree_att.insert("", tk.END, values=(rec.id, rec.student_id, rec.session_id, rec.timestamp, rec.liveness_result))
            students = db.list_students()
            for stu in students:
                self.tree_stu.insert("", tk.END, values=(stu.student_id, stu.name, stu.created_at))
            self.lbl_enroll_count.configure(
                text=f"Currently enrolled in database: {len(students)} student(s)"
            )
        except Exception as exc:
            logger.error("Failed to refresh UI tables: %s", exc)
        finally:
            db.close()

    def _delete_selected_student(self) -> None:
        sel = self.tree_stu.selection()
        if not sel:
            return
        student_id = str(self.tree_stu.item(sel[0], "values")[0])
        if not messagebox.askyesno("Confirm Delete", f"Delete student '{student_id}' and all associated records?"):
            return
        db = DatabaseManager()
        try:
            db.connect()
            db.delete_student(student_id)
        finally:
            db.close()
        self._refresh_tables()

    def _camera_worker(self) -> None:
        """Continuously read 640x480 frames at full camera FPS without AI blocking."""
        seq = 0
        while not self._stop_event.is_set():
            with self._mode_lock:
                cam_idx = self._camera_index
            self._camera_switch_requested.clear()

            cam_cfg = CameraConfig(
                device_index=cam_idx,
                frame_width=DEFAULT_CONFIG.camera.frame_width,
                frame_height=DEFAULT_CONFIG.camera.frame_height,
                flip_horizontal=DEFAULT_CONFIG.camera.flip_horizontal,
            )
            try:
                with CameraCapture(cam_cfg) as cam:
                    while not self._stop_event.is_set() and not self._camera_switch_requested.is_set():
                        frame = cam.read_frame()
                        seq += 1
                        with self.state.lock:
                            self.state.raw_frame = frame
                            self.state.raw_seq = seq
                            boxes = list(self.state.overlay_boxes)
                            color_bgr = self.state.overlay_bgr

                        display = frame.copy()
                        for x1, y1, x2, y2 in boxes:
                            cv2.rectangle(display, (x1, y1), (x2, y2), color_bgr, 2)
                        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)

                        with self.state.lock:
                            self.state.display_rgb = rgb
                            self.state.display_seq = seq
            except Exception as exc:
                logger.error("Camera %d error: %s", cam_idx, exc)
                with self.state.lock:
                    self.state.status_text = f"Camera {cam_idx} unavailable"
                    self.state.sub_text = str(exc)
                    self.state.status_color = "#ef4444"
                self._camera_switch_requested.wait(1.0)

    def _vision_worker(self) -> None:
        ensure_directories()
        db = DatabaseManager()
        recognizer = FaceDetectorRecognizer(DEFAULT_CONFIG.recognition)
        liveness_detector = LivenessDetector(DEFAULT_CONFIG.liveness)
        hardware = HardwareController(DEFAULT_CONFIG.hardware)
        quality_checker = QualityChecker(DEFAULT_CONFIG.quality)
        fast_detector = TemporaryFaceDetector()

        try:
            db.connect()
            db.initialize_schema()
            recognizer.initialize()
            liveness_detector.initialize()
            hw_ok = hardware.connect()

            with self.state.lock:
                self.state.models_ready = True
                self.state.esp32_connected = hw_ok
                self.state.status_text = "Ready (Idle)"
                self.state.sub_text = "Click 'Start Insert Face' or 'Start Verify & Attendance'"
                self.state.status_color = "#22c55e"

            runner: AttendanceSessionRunner | None = None
            active_mode = "IDLE"
            enroll_embeddings: list[np.ndarray] = []
            active_enroll_id = ""
            active_enroll_name = ""
            last_processed_seq = -1

            while not self._stop_event.is_set():
                with self.state.lock:
                    frame = self.state.raw_frame
                    seq = self.state.raw_seq

                if frame is None or seq == last_processed_seq:
                    self._stop_event.wait(0.01)
                    continue
                last_processed_seq = seq

                with self._mode_lock:
                    desired_mode = self._target_mode
                    desired_session = self._session_id
                    desired_eid = self._enroll_id
                    desired_ename = self._enroll_name

                # Handle mode transitions
                if desired_mode != active_mode or (
                    desired_mode == "ATTENDANCE" and runner is not None and runner.session_id != desired_session
                ):
                    active_mode = desired_mode
                    runner = None
                    enroll_embeddings = []
                    self._capture_requested.clear()

                    if active_mode == "ATTENDANCE":
                        runner = AttendanceSessionRunner(
                            session_id=desired_session,
                            db=db,
                            recognizer=recognizer,
                            liveness_detector=liveness_detector,
                            hardware=hardware,
                            config=DEFAULT_CONFIG,
                        )
                    elif active_mode == "ENROLL":
                        if db.student_exists(desired_eid):
                            with self.state.lock:
                                self.state.enroll_error = f"Student ID '{desired_eid}' already exists."
                            with self._mode_lock:
                                self._target_mode = "IDLE"
                            active_mode = "IDLE"
                        else:
                            active_enroll_id = desired_eid
                            active_enroll_name = desired_ename

                status_text = "Ready (Idle)"
                sub_text = "Select Insert New Face or Verify Against Database"
                status_color = "#9ca3af"
                overlay_boxes: list[tuple[int, int, int, int]] = []
                overlay_bgr = (0, 200, 0)
                refresh = False

                if active_mode == "ATTENDANCE" and runner is not None:
                    out = runner.process_frame(frame)
                    overlay_boxes = out.boxes
                    overlay_bgr = out.color_bgr
                    status_text = out.status_text
                    sub_text = out.sub_text
                    b, g, r = out.color_bgr
                    status_color = f"#{r:02x}{g:02x}{b:02x}"
                    if "PASS: Attendance marked" in out.status_text:
                        refresh = True

                elif active_mode == "ENROLL":
                    capture_now = self._capture_requested.is_set()
                    if capture_now:
                        self._capture_requested.clear()
                        faces = recognizer.get_all_faces(frame)
                        boxes = [f.bbox for f in faces]
                        q_res = quality_checker.evaluate(frame, boxes)
                        overlay_boxes = boxes
                        overlay_bgr = (0, 200, 0) if q_res.is_acceptable else (0, 0, 255)
                        q_ok = q_res.is_acceptable
                        q_msg = q_res.message

                        if q_res.is_acceptable and len(faces) == 1:
                            enroll_embeddings.append(faces[0].embedding)
                            if len(enroll_embeddings) >= DEFAULT_CONFIG.enrollment.target_samples:
                                db.add_student(active_enroll_id, active_enroll_name, enroll_embeddings)
                                refresh = True
                                with self.state.lock:
                                    self.state.enroll_done = True
                                with self._mode_lock:
                                    self._target_mode = "IDLE"
                                active_mode = "IDLE"
                    else:
                        # Downscale 2x for fast Haar detection (~8ms)
                        small = cv2.resize(frame, (320, 240))
                        small_boxes = fast_detector.detect(small)
                        boxes = [(x1 * 2, y1 * 2, x2 * 2, y2 * 2) for (x1, y1, x2, y2) in small_boxes]
                        q_res = quality_checker.evaluate(frame, boxes)
                        overlay_boxes = boxes
                        overlay_bgr = (0, 200, 0) if q_res.is_acceptable else (0, 0, 255)
                        q_ok = q_res.is_acceptable
                        q_msg = q_res.message

                    target = DEFAULT_CONFIG.enrollment.target_samples
                    pose = POSE_PROMPTS[min(len(enroll_embeddings), len(POSE_PROMPTS) - 1)]
                    status_text = f"Enrolling {active_enroll_id}: {len(enroll_embeddings)}/{target}"
                    sub_text = f"{pose} | {q_msg}"
                    status_color = "#22c55e" if q_ok else "#ef4444"

                with self.state.lock:
                    self.state.mode = active_mode
                    self.state.status_text = status_text
                    self.state.sub_text = sub_text
                    self.state.status_color = status_color
                    self.state.overlay_boxes = overlay_boxes
                    self.state.overlay_bgr = overlay_bgr
                    self.state.esp32_connected = hardware.is_connected
                    if refresh:
                        self.state.refresh_tables = True

        except Exception as exc:
            logger.error("Vision worker stopped with error: %s", exc)
            with self.state.lock:
                self.state.status_text = f"Error: {exc}"
                self.state.sub_text = "Check logs for details"
                self.state.status_color = "#ef4444"
        finally:
            liveness_detector.close()
            hardware.disconnect()
            db.close()

    def _poll_ui(self) -> None:
        if self._stop_event.is_set():
            return

        with self.state.lock:
            display_rgb = self.state.display_rgb
            display_seq = self.state.display_seq
            status_text = self.state.status_text
            sub_text = self.state.sub_text
            status_color = self.state.status_color
            models_ready = self.state.models_ready
            esp32_ok = self.state.esp32_connected
            refresh = self.state.refresh_tables
            enroll_done = self.state.enroll_done
            enroll_err = self.state.enroll_error
            self.state.refresh_tables = False
            self.state.enroll_done = False
            self.state.enroll_error = ""

        if display_rgb is not None and display_seq != self._last_rendered_seq:
            self._last_rendered_seq = display_seq
            img = Image.fromarray(display_rgb)
            self._photo_ref = ImageTk.PhotoImage(image=img)
            self.lbl_video.configure(image=self._photo_ref)

        self.lbl_status.configure(text=status_text, fg=status_color)
        self.lbl_sub.configure(text=sub_text)
        m_txt = "Ready" if models_ready else "Loading..."
        e_txt = "Connected" if esp32_ok else "Disconnected"
        self.lbl_hw.configure(text=f"Models: {m_txt} | ESP32: {e_txt}")

        if refresh:
            self._refresh_tables()
        if enroll_done:
            messagebox.showinfo("Enrollment Complete", "Student embeddings saved successfully.")
        if enroll_err:
            messagebox.showerror("Enrollment Error", enroll_err)

        self.root.after(15, self._poll_ui)

    def _on_close(self) -> None:
        self._stop_event.set()
        if self._cam_worker.is_alive():
            self._cam_worker.join(timeout=2.0)
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)
        self.root.destroy()


def main() -> int:
    """Launch the SmartAttend AI desktop GUI."""
    setup_logging()
    root = tk.Tk()
    SmartAttendGUI(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
