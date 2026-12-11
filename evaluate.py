"""Evaluation metrics and CSV protocol runner for SmartAttend AI."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping


@dataclass(frozen=True)
class EvaluationMetrics:
    """Summary metrics computed from verification and liveness trials."""

    total_trials: int
    genuine_trials: int
    impostor_trials: int
    spoof_trials: int
    far: float | None
    frr: float | None
    apcer: float | None
    bpcer: float | None
    avg_verification_time_sec: float | None
    challenge_timeout_rate: float | None


def _parse_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "pass"}


def compute_metrics(rows: Iterable[Mapping[str, str]]) -> EvaluationMetrics:
    """Compute FAR, FRR, APCER, BPCER, latency, and timeout rate from trial rows."""
    total = 0
    genuine_total = 0
    genuine_rejected = 0
    impostor_total = 0
    impostor_accepted = 0
    spoof_total = 0
    spoof_accepted = 0
    timeout_count = 0
    challenge_total = 0
    times: list[float] = []

    for row in rows:
        total += 1
        trial_type = row.get("trial_type", "").strip().lower()
        accepted = _parse_bool(row.get("accepted", "false"))
        timed_out = _parse_bool(row.get("timed_out", "false"))
        ran_challenge = _parse_bool(row.get("ran_challenge", "true"))

        time_raw = row.get("verification_time_sec", "").strip()
        if time_raw:
            times.append(float(time_raw))

        if ran_challenge:
            challenge_total += 1
            if timed_out:
                timeout_count += 1

        if trial_type == "genuine":
            genuine_total += 1
            if not accepted:
                genuine_rejected += 1
        elif trial_type == "impostor":
            impostor_total += 1
            if accepted:
                impostor_accepted += 1
        elif trial_type == "spoof":
            spoof_total += 1
            if accepted:
                spoof_accepted += 1
        else:
            raise ValueError(f"Unsupported trial_type '{trial_type}' in evaluation CSV.")

    far = (impostor_accepted / impostor_total) if impostor_total > 0 else None
    frr = (genuine_rejected / genuine_total) if genuine_total > 0 else None
    apcer = (spoof_accepted / spoof_total) if spoof_total > 0 else None
    bpcer = frr  # Bona fide trials correspond to genuine live attempts.
    avg_time = (sum(times) / len(times)) if times else None
    timeout_rate = (timeout_count / challenge_total) if challenge_total > 0 else None

    return EvaluationMetrics(
        total_trials=total,
        genuine_trials=genuine_total,
        impostor_trials=impostor_total,
        spoof_trials=spoof_total,
        far=far,
        frr=frr,
        apcer=apcer,
        bpcer=bpcer,
        avg_verification_time_sec=avg_time,
        challenge_timeout_rate=timeout_rate,
    )


def run_evaluation(results_path: Path) -> EvaluationMetrics:
    """Load a CSV trial log and compute biometric and liveness evaluation metrics."""
    if not results_path.exists():
        raise FileNotFoundError(f"Evaluation file not found: {results_path}")
    with results_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return compute_metrics(reader)


def _fmt_rate(val: float | None) -> str:
    return f"{val * 100:.2f}%" if val is not None else "N/A (no trials)"


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for computing evaluation metrics from a trial CSV."""
    parser = argparse.ArgumentParser(description="SmartAttend AI Evaluation")
    parser.add_argument("csv_path", type=Path, help="Path to recorded trial CSV file.")
    args = parser.parse_args(argv)

    metrics = run_evaluation(args.csv_path)
    print("=== SmartAttend AI Evaluation Summary ===")
    print(f"Total trials:            {metrics.total_trials}")
    print(f"Genuine / Impostor / Spoof: {metrics.genuine_trials} / {metrics.impostor_trials} / {metrics.spoof_trials}")
    print(f"FAR:                     {_fmt_rate(metrics.far)}")
    print(f"FRR:                     {_fmt_rate(metrics.frr)}")
    print(f"APCER:                   {_fmt_rate(metrics.apcer)}")
    print(f"BPCER:                   {_fmt_rate(metrics.bpcer)}")
    print(
        "Avg verification time:   "
        + (f"{metrics.avg_verification_time_sec:.2f}s" if metrics.avg_verification_time_sec is not None else "N/A")
    )
    print(f"Challenge timeout rate:  {_fmt_rate(metrics.challenge_timeout_rate)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
