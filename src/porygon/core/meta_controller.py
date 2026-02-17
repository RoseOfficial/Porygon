"""Meta-controller for the hierarchical agent.

The meta-controller observes high-level game state and selects options.
It only makes decisions at option boundaries, not every step.
Uses action masking to prevent selecting invalid options.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from porygon.core.option import NUM_OPTIONS, OptionID
from porygon.memory.game_state import GamePhase, GameState

if TYPE_CHECKING:
    pass


def get_action_mask(state: GameState) -> np.ndarray:
    """Compute which options are valid in the current state.

    Returns a boolean array of shape (NUM_OPTIONS,).
    True = option can be initiated.
    """
    mask = np.zeros(NUM_OPTIONS, dtype=bool)

    if state.phase == GamePhase.BATTLE:
        # In battle: only BattleOption
        mask[OptionID.BATTLE] = True

    elif state.phase == GamePhase.DIALOGUE:
        # In dialogue: only InteractOption
        mask[OptionID.INTERACT] = True

    elif state.phase == GamePhase.MENU:
        # In menu: only InteractOption
        mask[OptionID.INTERACT] = True

    elif state.phase == GamePhase.TRANSITION:
        # During transitions, wait (InteractOption handles this)
        mask[OptionID.INTERACT] = True

    else:
        # Overworld: multiple options available
        mask[OptionID.NAVIGATE] = True
        mask[OptionID.EXPLORE] = True
        mask[OptionID.INTERACT] = True  # For proactive NPC interaction

        # Heal available when party HP is low
        if state.party_hp_fraction < 0.8:
            mask[OptionID.HEAL] = True

        # GymBattle available when in a gym
        if state.in_gym:
            mask[OptionID.GYM_BATTLE] = True

    return mask


def build_meta_observation(
    state: GameState,
    explore_map: np.ndarray,
    last_option: int = -1,
    last_option_success: bool = False,
    milestone_encoding: np.ndarray | None = None,
) -> np.ndarray:
    """Build observation vector for the meta-controller.

    Components:
    - map_id (normalized): 1
    - position (normalized): 2
    - badges (one-hot): 8
    - party_hp_fraction: 1
    - max_level (normalized): 1
    - party_count (normalized): 1
    - milestone_encoding: 16
    - event_count (normalized): 1
    - last_option (one-hot): NUM_OPTIONS
    - last_option_success: 1
    - explore_map: flattened 48x48 = 2304
    """
    if milestone_encoding is None:
        milestone_encoding = np.zeros(16, dtype=np.float32)

    # Badge one-hot
    badge_bits = np.array(
        [(state.badges >> i) & 1 for i in range(8)],
        dtype=np.float32,
    )

    # Last option one-hot
    last_opt = np.zeros(NUM_OPTIONS, dtype=np.float32)
    if 0 <= last_option < NUM_OPTIONS:
        last_opt[last_option] = 1.0

    obs = np.concatenate([
        np.array([state.map_id / 255.0], dtype=np.float32),
        np.array([state.player_x / 45.0, state.player_y / 45.0], dtype=np.float32),
        badge_bits,
        np.array([state.party_hp_fraction], dtype=np.float32),
        np.array([state.max_level / 100.0], dtype=np.float32),
        np.array([state.party_count / 6.0], dtype=np.float32),
        milestone_encoding.astype(np.float32),
        np.array([state.event_count / 500.0], dtype=np.float32),
        last_opt,
        np.array([float(last_option_success)], dtype=np.float32),
        explore_map.flatten().astype(np.float32),
    ])

    return obs


# Meta observation size: 1 + 2 + 8 + 1 + 1 + 1 + 16 + 1 + NUM_OPTIONS + 1 + 48*48
META_OBS_SIZE = 1 + 2 + 8 + 1 + 1 + 1 + 16 + 1 + NUM_OPTIONS + 1 + 48 * 48
