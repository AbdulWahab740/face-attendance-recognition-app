"""Unified launcher script to run SmartAttend AI as a whole."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from config import DEFAULT_CONFIG, setup_logging
from database import DatabaseManager
from enroll import enroll_student
from evaluate import run_evaluation
from gui import main as launch_gui
from main import (
    run_attendance_app,
    run_health_check,
    run_liveness_diagnostic,
    run_quality_preview,
    run_recognition_mode,
    view_attendance_records,
)


def _prompt(text: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    value = input(f"{text}{suffix}: ").strip()
    return value or default


def _list_students_cli() -> None:
    db = DatabaseManager()
    try:
        db.connect()
        db.initialize_schema()
        students = db.list_students()
        if not students:
            print("No enrolled students found.")
            return
        print(f"{'Student ID':<14} {'Name':<28} {'Enrolled At'}")
        print("-" * 64)
        for s in students:
            print(f"{s.student_id:<14} {s.name:<28} {s.created_at}")
    finally:
        db.close()


def _delete_student_cli() -> None:
    student_id = _prompt("Enter Student ID to delete")
    if not student_id:
        print("Cancelled.")
        return
    confirm = _prompt(f"Delete '{student_id}' and all embeddings/attendance? (yes/no)", "no")
    if confirm.lower() != "yes":
        print("Cancelled.")
        return
    db = DatabaseManager()
    try:
        db.connect()
        db.initialize_schema()
        if db.delete_student(student_id):
            print(f"Deleted student '{student_id}'.")
        else:
            print(f"Student '{student_id}' not found.")
    finally:
        db.close()


def _run_tests_cli() -> None:
    subprocess.run([sys.executable, "-m", "pytest", "-v"], check=False)


def main() -> int:
    """Interactive whole-system launcher for SmartAttend AI."""
    setup_logging()
    session_id = DEFAULT_CONFIG.default_session_id

    while True:
        print("\n=== SmartAttend AI — Unified Launcher ===")
        print(f"Active Session ID: {session_id}")
        print("1. Launch Desktop GUI (Recommended)")
        print("2. Run Environment Health Check")
        print("3. Enroll New Student (CLI + Webcam)")
        print("4. Start Attendance System (CLI + OpenCV)")
        print("5. View Attendance Records")
        print("6. List Enrolled Students")
        print("7. Delete Enrolled Student")
        print("8. Change Active Session ID")
        print("9. Diagnostic Modes (Quality Preview / Recognition / Liveness)")
        print("10. Run Evaluation on CSV")
        print("11. Run Automated Unit Tests (pytest)")
        print("0. Exit")

        choice = input("Select an option: ").strip()

        if choice == "1":
            launch_gui()
        elif choice == "2":
            run_health_check()
        elif choice == "3":
            sid = _prompt("Enter Student ID")
            name = _prompt("Enter Student Name")
            if sid and name:
                ok = enroll_student(student_id=sid, name=name)
                print("Enrollment succeeded." if ok else "Enrollment failed.")
            else:
                print("Student ID and Name are required.")
        elif choice == "4":
            run_attendance_app(session_id)
        elif choice == "5":
            filter_session = _prompt("Session ID (leave blank for all)", session_id)
            view_attendance_records(filter_session or None)
        elif choice == "6":
            _list_students_cli()
        elif choice == "7":
            _delete_student_cli()
        elif choice == "8":
            session_id = _prompt("Enter new Session ID", session_id)
        elif choice == "9":
            print("  a) Quality Preview")
            print("  b) Recognition Only")
            print("  c) Liveness Diagnostic")
            sub = input("Choose diagnostic (a/b/c): ").strip().lower()
            if sub == "a":
                run_quality_preview()
            elif sub == "b":
                run_recognition_mode()
            elif sub == "c":
                run_liveness_diagnostic()
        elif choice == "10":
            csv_path = _prompt("Path to evaluation CSV")
            if csv_path:
                try:
                    metrics = run_evaluation(Path(csv_path))
                    print(metrics)
                except Exception as exc:
                    print(f"Evaluation failed: {exc}")
        elif choice == "11":
            _run_tests_cli()
        elif choice == "0":
            print("Goodbye.")
            return 0
        else:
            print("Invalid option. Please choose 0-11.")


if __name__ == "__main__":
    raise SystemExit(main())
