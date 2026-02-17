"""GymBattleOption: navigate gym + defeat gym leader.

Combines navigation within the gym with battle handling.
Higher rewards for defeating gym trainers and the leader.
"""

from __future__ import annotations

import numpy as np

from porygon.core.option import Option, OptionID, TerminationReason
from porygon.memory.game_state import GamePhase, GameState
from porygon.options.battle import BATTLE_OBS_SIZE

# Observation: navigate(13) + battle(47) = 60
GYM_OBS_SIZE = 13 + BATTLE_OBS_SIZE


class GymBattleOption(Option):
    """Option for navigating a gym and defeating the leader.

    Initiation: inside a gym map (Pewter=54, Cerulean=65)
    Termination: new badge | left gym | party wipe | timeout
    """

    option_id = OptionID.GYM_BATTLE

    def __init__(self, timeout: int = 5000) -> None:
        super().__init__(timeout=timeout)
        self._start_badges = 0
        self._gym_map = -1
        self._prev_enemy_hp_frac = 1.0
        self._prev_player_hp_frac = 1.0
        self._gym_trainers_defeated = 0
        self._visited_coords: set[tuple[int, int, int]] = set()

    def _on_start(self, state: GameState) -> None:
        self._start_badges = state.badge_count
        self._gym_map = state.map_id
        self._gym_trainers_defeated = 0
        self._visited_coords.clear()
        if state.player_mon:
            self._prev_player_hp_frac = state.player_mon.hp_fraction
        if state.enemy_mon:
            self._prev_enemy_hp_frac = state.enemy_mon.hp_fraction

    def can_initiate(self, state: GameState) -> bool:
        return state.in_gym

    def get_action(self, state: GameState) -> int:
        return 0  # NOOP - actual action from learned policy

    def get_intrinsic_reward(self, prev_state: GameState, state: GameState) -> float:
        reward = 0.0

        # New badge (the big prize!)
        if state.badge_count > self._start_badges:
            reward += 10.0

        # Battle sub-rewards (when in battle during gym)
        if state.phase == GamePhase.BATTLE:
            # Enemy HP damage
            if state.enemy_mon:
                enemy_hp = state.enemy_mon.hp_fraction
                damage = self._prev_enemy_hp_frac - enemy_hp
                if damage > 0:
                    reward += 0.1 * (damage / 0.1)
                self._prev_enemy_hp_frac = enemy_hp

            # Player HP damage
            if state.player_mon:
                player_hp = state.player_mon.hp_fraction
                damage = self._prev_player_hp_frac - player_hp
                if damage > 0:
                    reward -= 0.05 * (damage / 0.1)
                self._prev_player_hp_frac = player_hp

        # Gym trainer defeated (battle ended, still in gym)
        if prev_state.phase == GamePhase.BATTLE and state.phase != GamePhase.BATTLE:
            if state.map_id == self._gym_map:
                self._gym_trainers_defeated += 1
                reward += 1.0

        # New coordinate in gym
        coord = (state.map_id, state.player_x, state.player_y)
        if coord not in self._visited_coords:
            self._visited_coords.add(coord)
            reward += 0.01

        # Step penalty
        reward -= 0.001

        return reward

    def should_terminate(self, state: GameState) -> TerminationReason | None:
        # Success: got a new badge!
        if state.badge_count > self._start_badges:
            return TerminationReason.SUCCESS

        # Left the gym
        if state.phase == GamePhase.OVERWORLD and state.map_id != self._gym_map:
            return TerminationReason.FAILURE

        # Party wipe
        if state.alive_count == 0 and state.party_count > 0:
            return TerminationReason.FAILURE

        return None

    def get_observation(self, state: GameState) -> np.ndarray:
        """Union of navigate + battle observations."""
        obs = np.zeros(GYM_OBS_SIZE, dtype=np.float32)

        # Navigate portion
        obs[0] = state.map_id / 255.0
        obs[1] = state.player_x / 45.0
        obs[2] = state.player_y / 45.0
        # Nav encoding (simplified - no A* needed inside gym)
        obs[3] = float(state.phase == GamePhase.BATTLE)
        obs[4] = state.badge_count / 8.0
        obs[5] = self._gym_trainers_defeated / 5.0
        obs[11] = state.party_hp_fraction
        obs[12] = state.facing / 8.0

        # Battle portion (when in battle)
        if state.phase == GamePhase.BATTLE and state.player_mon and state.enemy_mon:
            idx = 13
            pm = state.player_mon
            obs[idx] = pm.hp_fraction
            idx += 1
            obs[idx] = pm.level / 100.0
            idx += 1
            obs[idx] = pm.type1 / 15.0
            idx += 1
            obs[idx] = pm.type2 / 15.0
            idx += 1
            for i, m in enumerate(pm.moves[:4]):
                obs[idx + i] = m / 255.0
            idx += 4
            for i, p in enumerate(pm.pp[:4]):
                obs[idx + i] = p / 40.0
            idx += 4
            obs[idx] = pm.status / 255.0
            idx += 1
            obs[idx] = pm.attack / 500.0
            idx += 1
            obs[idx] = pm.defense / 500.0
            idx += 1
            obs[idx] = pm.speed / 500.0
            idx += 1
            obs[idx] = pm.special / 500.0
            idx += 1

            em = state.enemy_mon
            obs[idx] = em.hp_fraction
            idx += 1
            obs[idx] = em.level / 100.0
            idx += 1
            obs[idx] = em.type1 / 15.0
            idx += 1
            obs[idx] = em.type2 / 15.0
            idx += 1
            for i, m in enumerate(em.moves[:4]):
                obs[idx + i] = m / 255.0
            idx += 4
            obs[idx] = em.status / 255.0
            idx += 1
            obs[idx] = em.attack / 500.0
            idx += 1
            obs[idx] = em.defense / 500.0
            idx += 1
            obs[idx] = em.speed / 500.0
            idx += 1
            obs[idx] = em.special / 500.0
            idx += 1

        return obs
