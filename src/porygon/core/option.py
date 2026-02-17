"""Option abstract base class implementing the Options Framework.

An option o = (I, pi, beta) where:
- I: initiation set (can_initiate)
- pi: policy (get_action / sub-policy)
- beta: termination condition (should_terminate)

Reference: Sutton, Precup & Singh (1999) "Between MDPs and semi-MDPs"
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import IntEnum, auto

import numpy as np

from porygon.memory.game_state import GameState


class OptionID(IntEnum):
    """Identifiers for each option the meta-controller can select."""

    NAVIGATE = 0
    BATTLE = auto()
    HEAL = auto()
    INTERACT = auto()
    EXPLORE = auto()
    GYM_BATTLE = auto()

NUM_OPTIONS = len(OptionID)


class TerminationReason(IntEnum):
    """Why an option terminated."""

    SUCCESS = 0
    FAILURE = auto()
    TIMEOUT = auto()
    PREEMPTED = auto()     # Meta-controller forced a switch
    PHASE_CHANGE = auto()  # Game phase incompatible (e.g., entered battle during navigate)


@dataclass(slots=True)
class OptionResult:
    """Outcome of an option execution, reported to meta-controller."""

    option_id: OptionID
    reason: TerminationReason
    steps_taken: int
    cumulative_reward: float
    success: bool


class Option(ABC):
    """Abstract base class for all options.

    Each option has:
    - An initiation condition (when it can be selected)
    - A policy (either learned or rule-based)
    - A termination condition (when to stop)
    - An intrinsic reward function (for training sub-policy)
    """

    option_id: OptionID

    def __init__(self, timeout: int) -> None:
        self.timeout = timeout
        self._step_count = 0
        self._cumulative_reward = 0.0
        self._active = False

    @property
    def active(self) -> bool:
        return self._active

    def start(self, state: GameState) -> None:
        """Called when meta-controller selects this option."""
        self._step_count = 0
        self._cumulative_reward = 0.0
        self._active = True
        self._on_start(state)

    def _on_start(self, state: GameState) -> None:
        """Subclass hook for initialization on option start."""
        pass

    @abstractmethod
    def can_initiate(self, state: GameState) -> bool:
        """Whether this option can be selected in the current state (initiation set I)."""
        ...

    @abstractmethod
    def get_action(self, state: GameState) -> int:
        """Select an action given current state (policy pi).

        For learned options, this calls the sub-policy network.
        For rule-based options (InteractOption), this returns directly.
        """
        ...

    @abstractmethod
    def get_intrinsic_reward(self, prev_state: GameState, state: GameState) -> float:
        """Compute intrinsic reward for training this option's sub-policy."""
        ...

    @abstractmethod
    def should_terminate(self, state: GameState) -> TerminationReason | None:
        """Check if this option should terminate.

        Returns None if option should continue, or the termination reason.
        """
        ...

    @abstractmethod
    def get_observation(self, state: GameState) -> np.ndarray:
        """Build observation vector for this option's sub-policy."""
        ...

    def step(self, prev_state: GameState, state: GameState) -> OptionResult | None:
        """Execute one step within this option.

        Called by the hierarchical env after each base env step.
        Returns OptionResult if the option terminated, None otherwise.
        """
        self._step_count += 1
        reward = self.get_intrinsic_reward(prev_state, state)
        self._cumulative_reward += reward

        # Check timeout
        if self._step_count >= self.timeout:
            return self._finish(TerminationReason.TIMEOUT)

        # Check termination condition
        reason = self.should_terminate(state)
        if reason is not None:
            return self._finish(reason)

        return None

    def _finish(self, reason: TerminationReason) -> OptionResult:
        """Finalize option execution and return result."""
        self._active = False
        return OptionResult(
            option_id=self.option_id,
            reason=reason,
            steps_taken=self._step_count,
            cumulative_reward=self._cumulative_reward,
            success=(reason == TerminationReason.SUCCESS),
        )

    def force_terminate(self) -> OptionResult:
        """Force-terminate from outside (meta-controller preemption)."""
        return self._finish(TerminationReason.PREEMPTED)
