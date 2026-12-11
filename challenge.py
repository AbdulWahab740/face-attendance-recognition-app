"""Randomized active liveness challenge state machine for SmartAttend AI."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable

from config import LivenessConfig
from liveness import HeadDirection, LivenessMeasurement


class ChallengeAction(str, Enum):
    """Supported active liveness actions."""

    TURN_LEFT = "TURN_LEFT"
    TURN_RIGHT = "TURN_RIGHT"
    BLINK = "BLINK"


class ChallengeState(str, Enum):
    """States of the active liveness challenge state machine."""

    IDLE = "IDLE"
    WAITING_FOR_ACTION = "WAITING_FOR_ACTION"
    WAITING_FOR_CENTER = "WAITING_FOR_CENTER"
    ACTION_CONFIRMED = "ACTION_CONFIRMED"
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    TIMEOUT = "TIMEOUT"


@dataclass(frozen=True)
class ChallengeStatus:
    """Current progress snapshot of the active liveness challenge."""

    state: ChallengeState
    current_action: ChallengeAction | None
    step_index: int
    total_steps: int
    message: str
    remaining_sec: float


def generate_challenge_sequence(
    min_actions: int = 2,
    max_actions: int = 3,
    rng: random.Random | None = None,
) -> list[ChallengeAction]:
    """Generate a random sequence of 2-3 actions with no consecutive duplicates."""
    if min_actions < 1 or max_actions < min_actions:
        raise ValueError("Invalid action count bounds.")

    generator = rng or random.Random()
    length = generator.randint(min_actions, max_actions)
    all_actions = list(ChallengeAction)
    sequence: list[ChallengeAction] = []

    for _ in range(length):
        choices = [a for a in all_actions if not sequence or a != sequence[-1]]
        sequence.append(generator.choice(choices))

    return sequence


ACTION_INSTRUCTIONS: dict[ChallengeAction, str] = {
    ChallengeAction.TURN_LEFT: "Turn head LEFT",
    ChallengeAction.TURN_RIGHT: "Turn head RIGHT",
    ChallengeAction.BLINK: "BLINK both eyes",
}


class LivenessChallenge:
    """State machine managing randomized active liveness challenges."""

    def __init__(
        self,
        config: LivenessConfig | None = None,
        rng: random.Random | None = None,
        time_fn: Callable[[], float] | None = None,
    ) -> None:
        self.config = config or LivenessConfig()
        self._rng = rng or random.Random()
        self._time_fn = time_fn or time.monotonic

        self.state: ChallengeState = ChallengeState.IDLE
        self._sequence: list[ChallengeAction] = []
        self._step_index: int = 0
        self._step_start_time: float = 0.0
        self._action_hold_count: int = 0
        self._wrong_hold_count: int = 0
        self._center_hold_count: int = 0
        self._face_lost_count: int = 0
        self._failure_reason: str = ""

    @property
    def sequence_length(self) -> int:
        """Return total number of actions in the active challenge."""
        return len(self._sequence)

    def _current_action(self) -> ChallengeAction | None:
        if 0 <= self._step_index < len(self._sequence):
            return self._sequence[self._step_index]
        return None

    def _remaining_time(self) -> float:
        if self.state in (ChallengeState.IDLE, ChallengeState.SUCCESS, ChallengeState.FAILED, ChallengeState.TIMEOUT):
            return 0.0
        elapsed = self._time_fn() - self._step_start_time
        return max(0.0, self.config.action_timeout_sec - elapsed)

    def _build_status(self, message: str) -> ChallengeStatus:
        return ChallengeStatus(
            state=self.state,
            current_action=self._current_action() if self.state != ChallengeState.SUCCESS else None,
            step_index=min(self._step_index + 1, len(self._sequence)) if self._sequence else 0,
            total_steps=len(self._sequence),
            message=message,
            remaining_sec=self._remaining_time(),
        )

    def start(self, sequence: list[ChallengeAction] | None = None) -> ChallengeStatus:
        """Generate a new randomized challenge sequence (or use provided one) and begin."""
        if sequence is not None:
            if not sequence:
                raise ValueError("Challenge sequence cannot be empty.")
            for idx in range(1, len(sequence)):
                if sequence[idx] == sequence[idx - 1]:
                    raise ValueError("Challenge sequence cannot have consecutive duplicate actions.")
            self._sequence = list(sequence)
        else:
            self._sequence = generate_challenge_sequence(
                min_actions=self.config.min_actions,
                max_actions=self.config.max_actions,
                rng=self._rng,
            )

        self._step_index = 0
        self._action_hold_count = 0
        self._wrong_hold_count = 0
        self._center_hold_count = 0
        self._face_lost_count = 0
        self._failure_reason = ""
        self._step_start_time = self._time_fn()
        self.state = ChallengeState.WAITING_FOR_ACTION

        action = self._sequence[0]
        return self._build_status(
            f"Step 1 of {len(self._sequence)}: {ACTION_INSTRUCTIONS[action]}"
        )

    def reset(self) -> None:
        """Reset the challenge back to IDLE."""
        self.state = ChallengeState.IDLE
        self._sequence = []
        self._step_index = 0
        self._action_hold_count = 0
        self._wrong_hold_count = 0
        self._center_hold_count = 0
        self._face_lost_count = 0
        self._failure_reason = ""

    def _fail(self, reason: str, state: ChallengeState = ChallengeState.FAILED) -> ChallengeStatus:
        self.state = state
        self._failure_reason = reason
        return self._build_status(reason)

    def _advance_after_action(self, completed_action: ChallengeAction) -> ChallengeStatus:
        self.state = ChallengeState.ACTION_CONFIRMED
        self._action_hold_count = 0
        self._wrong_hold_count = 0
        self._center_hold_count = 0

        is_last = (self._step_index + 1) >= len(self._sequence)
        if is_last:
            self.state = ChallengeState.SUCCESS
            return self._build_status("Liveness challenge passed")

        # Require returning to center between head turns (or before next head turn).
        if completed_action in (ChallengeAction.TURN_LEFT, ChallengeAction.TURN_RIGHT):
            self.state = ChallengeState.WAITING_FOR_CENTER
            self._step_start_time = self._time_fn()
            return self._build_status("Return head to CENTER")

        self._step_index += 1
        self.state = ChallengeState.WAITING_FOR_ACTION
        self._step_start_time = self._time_fn()
        next_action = self._sequence[self._step_index]
        return self._build_status(
            f"Step {self._step_index + 1} of {len(self._sequence)}: {ACTION_INSTRUCTIONS[next_action]}"
        )

    def update(self, measurement: LivenessMeasurement) -> ChallengeStatus:
        """Advance the state machine using the latest liveness measurement."""
        if self.state in (ChallengeState.IDLE, ChallengeState.SUCCESS, ChallengeState.FAILED, ChallengeState.TIMEOUT):
            msg = self._failure_reason or ("Liveness challenge passed" if self.state == ChallengeState.SUCCESS else "Idle")
            return self._build_status(msg)

        if not measurement.face_tracked:
            self._face_lost_count += 1
            if self._face_lost_count >= self.config.max_face_lost_frames:
                return self._fail("Face lost during challenge", ChallengeState.FAILED)
            return self._build_status("Keep your face in frame")
        self._face_lost_count = 0

        if self._remaining_time() <= 0.0:
            return self._fail("Challenge timed out", ChallengeState.TIMEOUT)

        if self.state == ChallengeState.WAITING_FOR_CENTER:
            if measurement.head_direction == HeadDirection.CENTER:
                self._center_hold_count += 1
            else:
                self._center_hold_count = 0

            if self._center_hold_count >= self.config.hold_frames_required:
                self._center_hold_count = 0
                self._step_index += 1
                self.state = ChallengeState.WAITING_FOR_ACTION
                self._step_start_time = self._time_fn()
                next_action = self._sequence[self._step_index]
                return self._build_status(
                    f"Step {self._step_index + 1} of {len(self._sequence)}: {ACTION_INSTRUCTIONS[next_action]}"
                )
            return self._build_status("Return head to CENTER")

        # State == WAITING_FOR_ACTION
        expected = self._sequence[self._step_index]
        matched = False
        wrong = False

        if expected == ChallengeAction.TURN_LEFT:
            matched = measurement.head_direction == HeadDirection.LEFT
            wrong = measurement.head_direction == HeadDirection.RIGHT
        elif expected == ChallengeAction.TURN_RIGHT:
            matched = measurement.head_direction == HeadDirection.RIGHT
            wrong = measurement.head_direction == HeadDirection.LEFT
        elif expected == ChallengeAction.BLINK:
            matched = measurement.is_blinking
            wrong = measurement.head_direction in (HeadDirection.LEFT, HeadDirection.RIGHT)

        if wrong:
            self._wrong_hold_count += 1
            self._action_hold_count = 0
            if self._wrong_hold_count >= self.config.hold_frames_required:
                return self._fail("Wrong action performed", ChallengeState.FAILED)
        else:
            self._wrong_hold_count = 0

        if matched:
            self._action_hold_count += 1
            required_holds = 1 if expected == ChallengeAction.BLINK else self.config.hold_frames_required
            if self._action_hold_count >= required_holds:
                return self._advance_after_action(expected)
        else:
            self._action_hold_count = 0

        return self._build_status(
            f"Step {self._step_index + 1} of {len(self._sequence)}: {ACTION_INSTRUCTIONS[expected]}"
        )
