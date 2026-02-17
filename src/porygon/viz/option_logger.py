"""Option activation timeline logger.

Tracks which option is active over time for visualization
in TensorBoard or matplotlib.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from porygon.core.option import NUM_OPTIONS, OptionID, OptionResult


@dataclass
class OptionEvent:
    """Record of an option activation."""

    option_id: OptionID
    start_step: int
    end_step: int
    success: bool
    reward: float


class OptionLogger:
    """Logs option activations for timeline visualization."""

    def __init__(self) -> None:
        self._events: list[OptionEvent] = []
        self._current_step = 0
        self._option_start_step = 0
        self._selection_counts = np.zeros(NUM_OPTIONS, dtype=np.int64)
        self._success_counts = np.zeros(NUM_OPTIONS, dtype=np.int64)
        self._total_counts = np.zeros(NUM_OPTIONS, dtype=np.int64)

    def on_option_start(self, option_id: OptionID, step: int) -> None:
        self._option_start_step = step
        self._current_step = step
        self._selection_counts[option_id] += 1

    def on_option_end(self, result: OptionResult, step: int) -> None:
        self._events.append(OptionEvent(
            option_id=result.option_id,
            start_step=self._option_start_step,
            end_step=step,
            success=result.success,
            reward=result.cumulative_reward,
        ))
        self._total_counts[result.option_id] += 1
        if result.success:
            self._success_counts[result.option_id] += 1

    @property
    def selection_distribution(self) -> np.ndarray:
        """Normalized option selection frequency."""
        total = self._selection_counts.sum()
        if total == 0:
            return np.zeros(NUM_OPTIONS, dtype=np.float32)
        return self._selection_counts.astype(np.float32) / total

    def success_rate(self, option_id: OptionID) -> float:
        """Success rate for a specific option."""
        total = self._total_counts[option_id]
        if total == 0:
            return 0.0
        return float(self._success_counts[option_id]) / total

    @property
    def events(self) -> list[OptionEvent]:
        return self._events

    def reset(self) -> None:
        self._events.clear()
        self._selection_counts.fill(0)
        self._success_counts.fill(0)
        self._total_counts.fill(0)

    def get_timeline_array(self, total_steps: int) -> np.ndarray:
        """Build a 1D array mapping each step to its active option ID.

        Useful for matplotlib bar-chart visualization.
        -1 indicates no option active.
        """
        timeline = np.full(total_steps, -1, dtype=np.int32)
        for event in self._events:
            start = min(event.start_step, total_steps - 1)
            end = min(event.end_step, total_steps)
            timeline[start:end] = event.option_id
        return timeline
