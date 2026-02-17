"""InteractOption: handles dialogue and menu interactions.

Rule-based option (no neural network): presses A to advance dialogue
and navigate menus. Detects text/menu states and handles them.
"""

from __future__ import annotations

import numpy as np

from porygon.core.option import Option, OptionID, TerminationReason
from porygon.env.base_env import Action
from porygon.memory.game_state import GamePhase, GameState

INTERACT_OBS_SIZE = 4  # Minimal: phase(1) + menu_state(1) + step_frac(1) + battle_flag(1)


class InteractOption(Option):
    """Rule-based option for handling dialogue and menus.

    Simply presses A to advance text. No neural network needed initially.
    Terminates when no text/menu is active for 10 consecutive steps.
    """

    option_id = OptionID.INTERACT

    def __init__(self, timeout: int = 200) -> None:
        super().__init__(timeout=timeout)
        self._no_text_count = 0
        self._prev_event_count = 0

    def _on_start(self, state: GameState) -> None:
        self._no_text_count = 0
        self._prev_event_count = state.event_count

    def can_initiate(self, state: GameState) -> bool:
        return state.phase in (GamePhase.DIALOGUE, GamePhase.MENU, GamePhase.TRANSITION)

    def get_action(self, state: GameState) -> int:
        """Rule-based: press A to advance dialogue."""
        if state.phase == GamePhase.DIALOGUE:
            return Action.A
        if state.phase == GamePhase.MENU:
            return Action.A
        if state.phase == GamePhase.TRANSITION:
            return Action.NOOP  # Wait during transitions
        return Action.A

    def get_intrinsic_reward(self, prev_state: GameState, state: GameState) -> float:
        reward = 0.0

        # New event flag triggered
        event_delta = state.event_count - self._prev_event_count
        if event_delta > 0:
            reward += 0.5 * event_delta
            self._prev_event_count = state.event_count

        # Dialogue advance (phase changed from dialogue to something else)
        if prev_state.phase == GamePhase.DIALOGUE and state.phase != GamePhase.DIALOGUE:
            reward += 0.1

        return reward

    def should_terminate(self, state: GameState) -> TerminationReason | None:
        # Track consecutive steps without text/menu
        if state.phase in (GamePhase.DIALOGUE, GamePhase.MENU, GamePhase.TRANSITION):
            self._no_text_count = 0
        else:
            self._no_text_count += 1

        # Terminate after 10 steps without text/menu
        if self._no_text_count >= 10:
            return TerminationReason.SUCCESS

        # Entered battle
        if state.phase == GamePhase.BATTLE:
            return TerminationReason.PHASE_CHANGE

        return None

    def get_observation(self, state: GameState) -> np.ndarray:
        obs = np.zeros(INTERACT_OBS_SIZE, dtype=np.float32)
        obs[0] = state.phase.value / 5.0
        obs[1] = self._no_text_count / 10.0
        obs[2] = self._step_count / max(self.timeout, 1)
        obs[3] = float(state.phase == GamePhase.BATTLE)
        return obs
