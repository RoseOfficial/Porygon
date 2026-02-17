"""HealOption: navigates to nearest PokeCenter and heals the party.

Combines navigation (to reach PokeCenter) with interaction
(to use the healing desk). Terminates when party HP is restored.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from porygon.core.option import Option, OptionID, TerminationReason
from porygon.memory.game_state import GamePhase, GameState
from porygon.nav.map_graph import Navigator, map_distance
from porygon.options.navigate import NAVIGATE_OBS_SIZE

_DATA_DIR = Path(__file__).parent.parent / "data"
_pokecenter_ids: list[int] | None = None


def _load_pokecenter_ids() -> list[int]:
    global _pokecenter_ids
    if _pokecenter_ids is None:
        with open(_DATA_DIR / "pokecenter_maps.json") as f:
            data = json.load(f)
        _pokecenter_ids = data["pokecenter_map_ids"]
    return _pokecenter_ids


def find_nearest_pokecenter(map_id: int) -> int:
    """Find the nearest PokeCenter map ID from current location."""
    centers = _load_pokecenter_ids()
    best_dist = 999
    best_center = centers[0] if centers else -1
    for center_id in centers:
        dist = map_distance(map_id, center_id)
        if dist < best_dist:
            best_dist = dist
            best_center = center_id
    return best_center


HEAL_OBS_SIZE = NAVIGATE_OBS_SIZE  # Same as navigate


class HealOption(Option):
    """Navigate to nearest PokeCenter and heal party.

    Initiation: overworld, party HP < 50%
    Termination: party HP >= 95% | timeout | entered battle
    """

    option_id = OptionID.HEAL

    def __init__(self, timeout: int = 3000) -> None:
        super().__init__(timeout=timeout)
        self._navigator = Navigator()
        self._target_center = -1
        self._visited_coords: set[tuple[int, int, int]] = set()
        self._healed = False

    def _on_start(self, state: GameState) -> None:
        self._target_center = find_nearest_pokecenter(state.map_id)
        self._navigator.set_target(self._target_center)
        self._visited_coords.clear()
        self._healed = False

    def can_initiate(self, state: GameState) -> bool:
        return state.phase == GamePhase.OVERWORLD and state.party_hp_fraction < 0.5

    def get_action(self, state: GameState) -> int:
        # Sub-policy decides (or rule-based: same as navigate + A-spam in PokeCenter)
        return 0  # NOOP - actual action from learned policy

    def get_intrinsic_reward(self, prev_state: GameState, state: GameState) -> float:
        reward = 0.0

        # Navigation shaping toward PokeCenter
        reward += self._navigator.get_reward_shaping(prev_state.map_id, state.map_id)

        # Healed bonus
        if state.party_hp_fraction >= 0.95 and prev_state.party_hp_fraction < 0.95:
            reward += 2.0
            self._healed = True

        # New coordinate
        coord = (state.map_id, state.player_x, state.player_y)
        if coord not in self._visited_coords:
            self._visited_coords.add(coord)
            reward += 0.01

        reward -= 0.001
        return reward

    def should_terminate(self, state: GameState) -> TerminationReason | None:
        # Success: party healed
        if state.party_hp_fraction >= 0.95:
            return TerminationReason.SUCCESS

        # Phase change: entered battle
        if state.phase == GamePhase.BATTLE:
            return TerminationReason.PHASE_CHANGE

        return None

    def get_observation(self, state: GameState) -> np.ndarray:
        obs = np.zeros(HEAL_OBS_SIZE, dtype=np.float32)
        nav_enc = self._navigator.get_nav_encoding(state.map_id, state.player_x, state.player_y)

        obs[0] = state.map_id / 255.0
        obs[1] = state.player_x / 45.0
        obs[2] = state.player_y / 45.0
        obs[3:11] = nav_enc
        obs[11] = state.party_hp_fraction
        obs[12] = state.facing / 8.0
        return obs
