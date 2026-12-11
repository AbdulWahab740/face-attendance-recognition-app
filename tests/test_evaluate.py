"""Unit tests for Phase 10 evaluation metric calculations."""

from __future__ import annotations

from pathlib import Path

import pytest

from evaluate import run_evaluation


def test_run_evaluation_metrics_on_synthetic_csv(tmp_path: Path) -> None:
    csv_file = tmp_path / "trials.csv"
    csv_file.write_text(
        "trial_type,accepted,timed_out,ran_challenge,verification_time_sec\n"
        "genuine,true,false,true,3.0\n"
        "genuine,false,true,true,5.0\n"
        "impostor,false,false,false,1.0\n"
        "impostor,true,false,true,4.0\n"
        "spoof,false,false,true,2.0\n"
        "spoof,true,false,true,3.0\n",
        encoding="utf-8",
    )

    m = run_evaluation(csv_file)
    assert m.total_trials == 6
    assert m.genuine_trials == 2
    assert m.impostor_trials == 2
    assert m.spoof_trials == 2
    assert m.frr == pytest.approx(0.5)
    assert m.far == pytest.approx(0.5)
    assert m.apcer == pytest.approx(0.5)
    assert m.bpcer == pytest.approx(0.5)
    assert m.avg_verification_time_sec == pytest.approx(3.0)
    # 5 challenges ran, 1 timed out -> 0.2
    assert m.challenge_timeout_rate == pytest.approx(0.2)
