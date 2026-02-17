"""ExploreOption: free exploration for grinding and discovery.

Used when the meta-controller wants the agent to explore the current
area, gain experience, or discover new locations.
"""

from __future__ import annotations

import numpy as np

from porygon.core.option import Option, OptionID, TerminationReason
from porygon.memory.game_state import GamePhase, GameState

# Observation: map_id(1) + pos(2) + hp_frac(1) + facing(1) + visited_frac(1) = 6
EXPLORE_OBS_SIZE = 6


class ExploreOption(Option):
    """Free exploration option.

    Initiation: overworld, meta-controller selects
    Termination: entered battle | timeout | left current map
    Rewards: new coordinates visited, new maps discovered
    """

    option_id = OptionID.EXPLORE

    def __init__(self, timeout: int = 1000) -> None:
        super().__init__(timeout=timeout)
        self._start_map = -1
        self._visited_coords: set[tuple[int, int, int]] = set()

    def _on_start(self, state: GameState) -> None:
        self._start_map = state.map_id
        self._visited_coords.clear()

    def can_initiate(self, state: GameState) -> bool:
        return state.phase == GamePhase.OVERWORLD

    def get_action(self, state: GameState) -> int:
        return 0  # NOOP - actual action from learned policy

    def get_intrinsic_reward(self, prev_state: GameState, state: GameState) -> float:
        reward = 0.0

        # New coordinate bonus
        coord = (state.map_id, state.player_x, state.player_y)
        if coord not in self._visited_coords:
            self._visited_coords.add(coord)
            reward += 0.02

        # New map bonus
        if state.map_id != prev_state.map_id:
            reward += 0.5

        # Step penalty
        reward -= 0.001

        return reward

    def should_terminate(self, state: GameState) -> TerminationReason | None:
        # Entered battle
        if state.phase == GamePhase.BATTLE:
            return TerminationReason.PHASE_CHANGE

        # Left starting map (considered success - explored to new area)
        if state.map_id != self._start_map:
            return TerminationReason.SUCCESS

        return None

    def get_observation(self, state: GameState) -> np.ndarray:
        obs = np.zeros(EXPLORE_OBS_SIZE, dtype=np.float32)
        obs[0] = state.map_id / 255.0
        obs[1] = state.player_x / 45.0
        obs[2] = state.player_y / 45.0
        obs[3] = state.party_hp_fraction
        obs[4] = state.facing / 8.0
        obs[5] = len(self._visited_coords) / 100.0
        return obs
