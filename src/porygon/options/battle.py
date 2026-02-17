"""BattleOption: handles Pokemon battles via learned sub-policy.

The BattleOption initiates when the game enters battle (wIsInBattle != 0)
and terminates when battle ends. A MenuController translates high-level
battle actions into button press sequences.

Adapted from KantoRL controller.py (MenuController pattern only).
"""

from __future__ import annotations

from collections import deque
from enum import IntEnum
from typing import TYPE_CHECKING

import numpy as np

from porygon.core.option import Option, OptionID, TerminationReason
from porygon.env.base_env import Action
from porygon.memory.game_state import GamePhase, GameState

if TYPE_CHECKING:
    pass


class BattleAction(IntEnum):
    """High-level battle actions the sub-policy can choose."""

    FIGHT_0 = 0   # Use move slot 0 (top-left)
    FIGHT_1 = 1   # Use move slot 1 (top-right)
    FIGHT_2 = 2   # Use move slot 2 (bottom-left)
    FIGHT_3 = 3   # Use move slot 3 (bottom-right)
    SWITCH = 4     # Switch to next alive Pokemon
    RUN = 5        # Attempt to run (wild only)
    WAIT = 6       # Press A (advance text/animations)

NUM_BATTLE_ACTIONS = len(BattleAction)


class MenuController:
    """Translates high-level battle actions into button press sequences.

    Pokemon Red battle menu layout:
    Main menu (2x2):    FIGHT    ITEM
                        POKEMON  RUN

    Move menu (2x2):    Move0    Move1
                        Move2    Move3

    Button sequences are queued and drained one-per-step.
    Adapted from KantoRL controller.py.
    """

    def __init__(self) -> None:
        self._queue: deque[int] = deque()

    def has_pending(self) -> bool:
        """Whether there are queued button presses to execute."""
        return len(self._queue) > 0

    def get_next_action(self) -> int:
        """Pop and return the next button press. Returns NOOP if empty."""
        if self._queue:
            return self._queue.popleft()
        return Action.NOOP

    def clear(self) -> None:
        """Clear pending button sequence."""
        self._queue.clear()

    def enqueue_fight(self, slot: int) -> None:
        """Queue button presses to select FIGHT and then a move slot.

        Move slots are in a 2x2 grid:
            0 (top-left)    1 (top-right)
            2 (bottom-left) 3 (bottom-right)
        """
        # Press A to select FIGHT from main menu (top-left, default cursor position)
        self._queue.append(Action.A)

        # Navigate to correct move slot
        if slot == 0:
            pass  # Already at top-left
        elif slot == 1:
            self._queue.append(Action.RIGHT)
        elif slot == 2:
            self._queue.append(Action.DOWN)
        elif slot == 3:
            self._queue.append(Action.DOWN)
            self._queue.append(Action.RIGHT)

        # Confirm move selection
        self._queue.append(Action.A)

    def enqueue_run(self) -> None:
        """Queue button presses to select RUN (bottom-right of main menu)."""
        self._queue.append(Action.DOWN)
        self._queue.append(Action.RIGHT)
        self._queue.append(Action.A)

    def enqueue_switch(self, party_slot: int = 1) -> None:
        """Queue button presses to switch Pokemon.

        Navigates to POKEMON menu (bottom-left), selects a party slot.
        party_slot: 0-indexed position in party menu to switch to.
        """
        # Navigate to POKEMON in main menu (bottom-left)
        self._queue.append(Action.DOWN)
        self._queue.append(Action.A)

        # Navigate down to target slot
        for _ in range(party_slot):
            self._queue.append(Action.DOWN)

        # Select and confirm
        self._queue.append(Action.A)
        self._queue.append(Action.A)

    def start_from_battle_action(self, action: BattleAction) -> None:
        """Convert a high-level BattleAction into button press queue."""
        self.clear()

        if action == BattleAction.WAIT:
            self._queue.append(Action.A)
        elif action == BattleAction.RUN:
            self.enqueue_run()
        elif action == BattleAction.SWITCH:
            self.enqueue_switch(party_slot=1)
        elif action.value <= BattleAction.FIGHT_3.value:
            self.enqueue_fight(action.value)


# Battle observation size
# player: hp_frac(1) + level(1) + types(2) + moves(4) + pp(4) + status(1) + stats(4) = 17
# enemy: hp_frac(1) + level(1) + types(2) + moves(4) + status(1) + stats(4) = 13
# battle: is_wild(1) + stat_mods_player(8) + stat_mods_enemy(8) = 17
# total = 47
BATTLE_OBS_SIZE = 47


class BattleOption(Option):
    """Option for fighting Pokemon battles.

    Initiates when in battle. Sub-policy observes battle state
    and selects from BattleActions. MenuController translates
    to button presses.
    """

    option_id = OptionID.BATTLE

    def __init__(self, timeout: int = 500) -> None:
        super().__init__(timeout=timeout)
        self.controller = MenuController()
        self._prev_enemy_hp_frac = 1.0
        self._prev_player_hp_frac = 1.0
        self._battle_won = False

    def _on_start(self, state: GameState) -> None:
        self.controller.clear()
        self._battle_won = False
        if state.enemy_mon:
            self._prev_enemy_hp_frac = state.enemy_mon.hp_fraction
        if state.player_mon:
            self._prev_player_hp_frac = state.player_mon.hp_fraction

    def can_initiate(self, state: GameState) -> bool:
        return state.phase == GamePhase.BATTLE

    def get_action(self, state: GameState) -> int:
        """If MenuController has pending presses, drain those.
        Otherwise, the caller should use the sub-policy to pick a BattleAction
        and call controller.start_from_battle_action().
        """
        if self.controller.has_pending():
            return self.controller.get_next_action()
        # Default: press A to advance text/animations
        return Action.A

    def get_intrinsic_reward(self, prev_state: GameState, state: GameState) -> float:
        """Battle reward function.

        +1.0 win, -1.0 lose
        +0.1 per enemy HP chunk dealt
        -0.05 per own HP chunk lost
        """
        reward = 0.0

        # Battle ended?
        if prev_state.battle_type != 0 and state.battle_type == 0:
            # Check if we won (enemy HP went to 0) or lost
            if self._battle_won:
                reward += 1.0
            else:
                reward -= 1.0
            return reward

        # During battle: HP-based rewards
        if state.enemy_mon and prev_state.enemy_mon:
            enemy_hp_frac = state.enemy_mon.hp_fraction
            enemy_damage = self._prev_enemy_hp_frac - enemy_hp_frac
            if enemy_damage > 0:
                reward += 0.1 * (enemy_damage / 0.1)  # 0.1 per 10% HP
                if enemy_hp_frac == 0:
                    self._battle_won = True
            self._prev_enemy_hp_frac = enemy_hp_frac

        if state.player_mon and prev_state.player_mon:
            player_hp_frac = state.player_mon.hp_fraction
            player_damage = self._prev_player_hp_frac - player_hp_frac
            if player_damage > 0:
                reward -= 0.05 * (player_damage / 0.1)
            self._prev_player_hp_frac = player_hp_frac

        return reward

    def should_terminate(self, state: GameState) -> TerminationReason | None:
        if state.phase != GamePhase.BATTLE:
            if self._battle_won:
                return TerminationReason.SUCCESS
            return TerminationReason.FAILURE
        return None

    def get_observation(self, state: GameState) -> np.ndarray:
        """Build battle observation vector."""
        obs = np.zeros(BATTLE_OBS_SIZE, dtype=np.float32)
        idx = 0

        # Player battle mon
        if state.player_mon:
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
        else:
            idx += 17

        # Enemy battle mon
        if state.enemy_mon:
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
        else:
            idx += 13

        # Battle context
        obs[idx] = float(state.battle_type == 1)  # is_wild
        idx += 1

        # Stat modifiers (normalized around 0 = stage 0, range [-6, +6])
        for i, mod in enumerate(state.player_stat_mods[:8]):
            obs[idx + i] = (mod - 7) / 6.0  # Stage 7 = neutral in Gen 1 RAM
        idx += 8
        for i, mod in enumerate(state.enemy_stat_mods[:8]):
            obs[idx + i] = (mod - 7) / 6.0
        idx += 8

        return obs
