"""Unit tests for Phase 6 randomized active liveness challenge state machine."""

from __future__ import annotations

import random

from challenge import (
    ChallengeAction,
    ChallengeState,
    LivenessChallenge,
    generate_challenge_sequence,
)
from config import LivenessConfig
from liveness import HeadDirection, LivenessMeasurement


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _meas(
    direction: HeadDirection = HeadDirection.CENTER,
    blinking: bool = False,
    tracked: bool = True,
) -> LivenessMeasurement:
    return LivenessMeasurement(
        face_tracked=tracked,
        yaw_deg=0.0,
        head_direction=direction,
        blink_left=0.8 if blinking else 0.05,
        blink_right=0.8 if blinking else 0.05,
        is_blinking=blinking,
    )


def test_random_sequence_no_consecutive_duplicates() -> None:
    rng = random.Random(42)
    for _ in range(50):
        seq = generate_challenge_sequence(min_actions=2, max_actions=3, rng=rng)
        assert 2 <= len(seq) <= 3
        for i in range(1, len(seq)):
            assert seq[i] != seq[i - 1]


def test_correct_sequence_with_return_to_center() -> None:
    clock = FakeClock()
    cfg = LivenessConfig(hold_frames_required=3, action_timeout_sec=4.0)
    ch = LivenessChallenge(config=cfg, time_fn=clock)

    status = ch.start([ChallengeAction.TURN_LEFT, ChallengeAction.TURN_RIGHT, ChallengeAction.BLINK])
    assert status.state == ChallengeState.WAITING_FOR_ACTION
    assert status.current_action == ChallengeAction.TURN_LEFT
    assert "Step 1 of 3" in status.message

    # Hold LEFT for 3 frames -> transitions to WAITING_FOR_CENTER
    for _ in range(3):
        status = ch.update(_meas(HeadDirection.LEFT))
    assert status.state == ChallengeState.WAITING_FOR_CENTER

    # Must return to CENTER for 3 frames before TURN_RIGHT starts
    for _ in range(3):
        status = ch.update(_meas(HeadDirection.CENTER))
    assert status.state == ChallengeState.WAITING_FOR_ACTION
    assert status.current_action == ChallengeAction.TURN_RIGHT
    assert "Step 2 of 3" in status.message

    # Hold RIGHT for 3 frames -> WAITING_FOR_CENTER
    for _ in range(3):
        status = ch.update(_meas(HeadDirection.RIGHT))
    assert status.state == ChallengeState.WAITING_FOR_CENTER

    # Return to CENTER -> Step 3 (BLINK)
    for _ in range(3):
        status = ch.update(_meas(HeadDirection.CENTER))
    assert status.state == ChallengeState.WAITING_FOR_ACTION
    assert status.current_action == ChallengeAction.BLINK

    # Blink for 2 frames -> SUCCESS
    for _ in range(2):
        status = ch.update(_meas(HeadDirection.CENTER, blinking=True))
    assert status.state == ChallengeState.SUCCESS
    assert status.current_action is None


def test_wrong_action_fails() -> None:
    clock = FakeClock()
    cfg = LivenessConfig(hold_frames_required=3, action_timeout_sec=4.0)
    ch = LivenessChallenge(config=cfg, time_fn=clock)
    ch.start([ChallengeAction.TURN_LEFT, ChallengeAction.BLINK])

    for _ in range(3):
        status = ch.update(_meas(HeadDirection.RIGHT))
    assert status.state == ChallengeState.FAILED


def test_timeout_fails() -> None:
    clock = FakeClock()
    cfg = LivenessConfig(hold_frames_required=3, action_timeout_sec=4.0)
    ch = LivenessChallenge(config=cfg, time_fn=clock)
    ch.start([ChallengeAction.BLINK, ChallengeAction.TURN_LEFT])

    clock.advance(4.1)
    status = ch.update(_meas(HeadDirection.CENTER))
    assert status.state == ChallengeState.TIMEOUT


def test_face_lost_fails_and_reset_recovers() -> None:
    clock = FakeClock()
    ch = LivenessChallenge(config=LivenessConfig(max_face_lost_frames=3), time_fn=clock)
    ch.start([ChallengeAction.TURN_LEFT, ChallengeAction.BLINK])

    for _ in range(3):
        status = ch.update(_meas(tracked=False))
    assert status.state == ChallengeState.FAILED

    ch.reset()
    assert ch.state == ChallengeState.IDLE
