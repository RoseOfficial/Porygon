"""Navigation reward functions for NavigateOption and HealOption."""

from __future__ import annotations

from porygon.memory.game_state import GameState
from porygon.nav.map_graph import Navigator


def compute_navigate_reward(
    prev_state: GameState,
    state: GameState,
    navigator: Navigator,
    visited_coords: set[tuple[int, int, int]],
) -> float:
    """Compute navigation reward.

    Components:
    - Potential-based shaping from A* distance to target
    - +1.0 for reaching target map
    - +0.01 for visiting new coordinate
    - -0.001 per step
    """
    reward = 0.0

    # Potential-based shaping
    reward += navigator.get_reward_shaping(prev_state.map_id, state.map_id)

    # Reached target
    if state.map_id == navigator.target_map:
        reward += 1.0

    # New coordinate bonus
    coord = (state.map_id, state.player_x, state.player_y)
    if coord not in visited_coords:
        visited_coords.add(coord)
        reward += 0.01

    # Step penalty
    reward -= 0.001

    return reward
