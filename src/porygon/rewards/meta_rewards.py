"""Meta-controller reward functions based on game milestones."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from porygon.memory.game_state import GameState

_DATA_DIR = Path(__file__).parent.parent / "data"
_milestones: dict[str, Any] | None = None


def _load_milestones() -> dict[str, Any]:
    global _milestones
    if _milestones is None:
        with open(_DATA_DIR / "milestones.json") as f:
            _milestones = json.load(f)
    return _milestones


class MilestoneTracker:
    """Tracks quest milestone progress for meta-controller rewards.

    Provides milestone-based sparse rewards for major game events:
    - Badge = +5.0
    - New city = +1.0
    - Entering gym = +0.5
    Plus continuous rewards:
    - +0.1 per new map visited
    - +0.05 per new event flag
    - -0.01 per meta-step
    - -0.5 party wipe
    """

    def __init__(self) -> None:
        data = _load_milestones()
        self._states = data["states"]
        self._current_state = data["initial_state"]
        self._prev_badges = 0
        self._prev_event_count = 0
        self._visited_maps: set[int] = set()

    def reset(self) -> None:
        data = _load_milestones()
        self._current_state = data["initial_state"]
        self._prev_badges = 0
        self._prev_event_count = 0
        self._visited_maps.clear()

    @property
    def current_milestone(self) -> str:
        return self._current_state

    def get_milestone_encoding(self) -> list[float]:
        """16-dim encoding of current milestone state."""
        all_states = list(self._states.keys())
        encoding = [0.0] * 16
        if self._current_state in all_states:
            idx = all_states.index(self._current_state)
            if idx < 16:
                encoding[idx] = 1.0
        return encoding

    def get_target_map(self) -> int:
        """Get target map for current milestone."""
        state_info = self._states.get(self._current_state, {})
        return state_info.get("target_map_id", -1)

    def compute_reward(self, state: GameState) -> float:
        """Compute meta-controller reward based on milestone progress."""
        reward = 0.0

        # Check milestone transitions
        state_info = self._states.get(self._current_state, {})
        for transition in state_info.get("transitions", []):
            cond = transition["condition"]
            triggered = True

            if "min_badges" in cond and state.badge_count < cond["min_badges"]:
                triggered = False
            if "min_events" in cond and state.event_count < cond["min_events"]:
                triggered = False
            if "min_party_count" in cond and state.party_count < cond["min_party_count"]:
                triggered = False
            if "visited_map" in cond and cond["visited_map"] not in self._visited_maps:
                triggered = False

            if triggered:
                milestone_reward = state_info.get("reward", 0.0)
                reward += milestone_reward
                self._current_state = transition["next_state"]
                break

        # New badges
        new_badges = state.badge_count - self._prev_badges
        if new_badges > 0:
            reward += 5.0 * new_badges
        self._prev_badges = state.badge_count

        # New maps
        if state.map_id not in self._visited_maps:
            self._visited_maps.add(state.map_id)
            reward += 0.1

        # New events
        event_delta = state.event_count - self._prev_event_count
        if event_delta > 0:
            reward += 0.05 * event_delta
        self._prev_event_count = state.event_count

        # Party wipe penalty
        if state.alive_count == 0 and state.party_count > 0:
            reward -= 0.5

        # Step penalty
        reward -= 0.01

        return reward
