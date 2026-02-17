"""Battle reward functions for the BattleOption sub-policy."""

from __future__ import annotations

from porygon.memory.game_state import GameState


def compute_battle_reward(
    prev_state: GameState,
    state: GameState,
    prev_enemy_hp_frac: float,
    prev_player_hp_frac: float,
) -> tuple[float, float, float]:
    """Compute battle reward components.

    Returns:
        (reward, new_enemy_hp_frac, new_player_hp_frac)
    """
    reward = 0.0

    new_enemy_hp = prev_enemy_hp_frac
    new_player_hp = prev_player_hp_frac

    # Enemy HP damage (positive reward)
    if state.enemy_mon:
        new_enemy_hp = state.enemy_mon.hp_fraction
        damage_dealt = prev_enemy_hp_frac - new_enemy_hp
        if damage_dealt > 0:
            reward += damage_dealt  # Scale: 0 to 1.0 for full HP bar

    # Player HP damage (negative reward)
    if state.player_mon:
        new_player_hp = state.player_mon.hp_fraction
        damage_taken = prev_player_hp_frac - new_player_hp
        if damage_taken > 0:
            reward -= 0.5 * damage_taken

    return reward, new_enemy_hp, new_player_hp
