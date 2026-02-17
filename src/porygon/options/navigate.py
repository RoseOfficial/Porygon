"""NavigateOption: moves the player between maps toward a target.

Uses A* pathfinding on the map graph for navigation intelligence
and potential-based reward shaping for the sub-policy.
"""

from __future__ import annotations

import numpy as np

from porygon.core.option import Option, OptionID, TerminationReason
from porygon.memory.game_state import GamePhase, GameState
from porygon.nav.map_graph import Navigator

# Observation: map_id(1) + pos(2) + nav_encoding(8) + hp_frac(1) + facing(1) = 13
NAVIGATE_OBS_SIZE = 13


class NavigateOption(Option):
    """Option for navigating between maps.

    The sub-policy learns to translate navigation hints (from A*)
    into effective movement actions. Terminates when reaching target,
    entering battle, timing out, or HP too low.
    """

    option_id = OptionID.NAVIGATE

    def __init__(self, timeout: int = 2000, target_map: int = -1) -> None:
        super().__init__(timeout=timeout)
        self._navigator = Navigator()
        self._target_map = target_map
        self._visited_coords: set[tuple[int, int, int]] = set()

    def set_target(self, target_map: int) -> None:
        self._target_map = target_map
        self._navigator.set_target(target_map)

    @property
    def target_map(self) -> int:
        return self._target_map

    def _on_start(self, state: GameState) -> None:
        self._navigator.set_target(self._target_map)
        self._visited_coords.clear()

    def can_initiate(self, state: GameState) -> bool:
        return (
            state.phase == GamePhase.OVERWORLD
            and self._target_map >= 0
            and state.map_id != self._target_map
        )

    def get_action(self, state: GameState) -> int:
        # Sub-policy decides; this is a placeholder for rule-based fallback
        return 0  # NOOP - actual action comes from learned policy

    def get_intrinsic_reward(self, prev_state: GameState, state: GameState) -> float:
        reward = 0.0

        # Potential-based shaping
        reward += self._navigator.get_reward_shaping(prev_state.map_id, state.map_id)

        # Reached target
        if state.map_id == self._target_map:
            reward += 1.0

        # New coordinate bonus
        coord = (state.map_id, state.player_x, state.player_y)
        if coord not in self._visited_coords:
            self._visited_coords.add(coord)
            reward += 0.01

        # Step penalty
        reward -= 0.001

        return reward

    def should_terminate(self, state: GameState) -> TerminationReason | None:
        # Success: reached target
        if state.map_id == self._target_map:
            return TerminationReason.SUCCESS

        # Phase change: entered battle
        if state.phase == GamePhase.BATTLE:
            return TerminationReason.PHASE_CHANGE

        # Low HP safety check
        if state.party_hp_fraction < 0.2:
            return TerminationReason.FAILURE

        return None

    def get_observation(self, state: GameState) -> np.ndarray:
        obs = np.zeros(NAVIGATE_OBS_SIZE, dtype=np.float32)
        nav_enc = self._navigator.get_nav_encoding(state.map_id, state.player_x, state.player_y)

        obs[0] = state.map_id / 255.0
        obs[1] = state.player_x / 45.0
        obs[2] = state.player_y / 45.0
        obs[3:11] = nav_enc
        obs[11] = state.party_hp_fraction
        obs[12] = state.facing / 8.0
        return obs
