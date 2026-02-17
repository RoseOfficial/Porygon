"""Tests for option initiation/termination conditions."""

from __future__ import annotations

from porygon.core.option import NUM_OPTIONS, OptionID, TerminationReason
from porygon.memory.game_state import GamePhase, GameState, PartyMon
from porygon.options.battle import BattleAction, BattleOption, MenuController
from porygon.options.explore import ExploreOption
from porygon.options.gym_battle import GymBattleOption
from porygon.options.heal import HealOption
from porygon.options.interact import InteractOption
from porygon.options.navigate import NavigateOption


class TestBattleOption:
    def test_can_initiate_in_battle(self):
        option = BattleOption()
        state = GameState(phase=GamePhase.BATTLE, battle_type=1)
        assert option.can_initiate(state)

    def test_cannot_initiate_overworld(self):
        option = BattleOption()
        state = GameState(phase=GamePhase.OVERWORLD)
        assert not option.can_initiate(state)

    def test_terminates_when_battle_ends(self):
        option = BattleOption()
        state = GameState(phase=GamePhase.BATTLE, battle_type=1)
        option.start(state)
        # Battle ended
        end_state = GameState(phase=GamePhase.OVERWORLD, battle_type=0)
        reason = option.should_terminate(end_state)
        assert reason is not None

    def test_continues_during_battle(self):
        option = BattleOption()
        state = GameState(phase=GamePhase.BATTLE, battle_type=1)
        option.start(state)
        # Still in battle
        reason = option.should_terminate(state)
        assert reason is None


class TestMenuController:
    def test_fight_slot_0(self):
        ctrl = MenuController()
        ctrl.enqueue_fight(0)
        # Should be: A (enter fight), A (confirm)
        assert ctrl.has_pending()
        actions = []
        while ctrl.has_pending():
            actions.append(ctrl.get_next_action())
        assert len(actions) == 2  # A, A

    def test_fight_slot_3(self):
        ctrl = MenuController()
        ctrl.enqueue_fight(3)
        actions = []
        while ctrl.has_pending():
            actions.append(ctrl.get_next_action())
        # A (enter), DOWN, RIGHT, A (confirm)
        assert len(actions) == 4

    def test_run(self):
        ctrl = MenuController()
        ctrl.enqueue_run()
        actions = []
        while ctrl.has_pending():
            actions.append(ctrl.get_next_action())
        # DOWN, RIGHT, A
        assert len(actions) == 3

    def test_clear(self):
        ctrl = MenuController()
        ctrl.enqueue_fight(0)
        ctrl.clear()
        assert not ctrl.has_pending()

    def test_battle_action_conversion(self):
        ctrl = MenuController()
        for action in BattleAction:
            ctrl.start_from_battle_action(action)
            assert ctrl.has_pending() or action == BattleAction.WAIT


class TestNavigateOption:
    def test_can_initiate_overworld(self):
        option = NavigateOption(target_map=1)
        option.set_target(1)
        state = GameState(phase=GamePhase.OVERWORLD, map_id=0)
        assert option.can_initiate(state)

    def test_cannot_initiate_same_map(self):
        option = NavigateOption(target_map=1)
        option.set_target(1)
        state = GameState(phase=GamePhase.OVERWORLD, map_id=1)
        assert not option.can_initiate(state)

    def test_terminates_on_target(self):
        option = NavigateOption(target_map=1)
        option.set_target(1)
        state = GameState(phase=GamePhase.OVERWORLD, map_id=0)
        option.start(state)

        target_state = GameState(phase=GamePhase.OVERWORLD, map_id=1)
        reason = option.should_terminate(target_state)
        assert reason == TerminationReason.SUCCESS


class TestHealOption:
    def test_can_initiate_low_hp(self):
        option = HealOption()
        state = GameState(
            phase=GamePhase.OVERWORLD,
            party_count=1,
            party=[PartyMon(hp=20, max_hp=100)],
        )
        assert option.can_initiate(state)

    def test_cannot_initiate_high_hp(self):
        option = HealOption()
        state = GameState(
            phase=GamePhase.OVERWORLD,
            party_count=1,
            party=[PartyMon(hp=90, max_hp=100)],
        )
        assert not option.can_initiate(state)


class TestInteractOption:
    def test_can_initiate_dialogue(self):
        option = InteractOption()
        state = GameState(phase=GamePhase.DIALOGUE)
        assert option.can_initiate(state)

    def test_cannot_initiate_overworld(self):
        option = InteractOption()
        state = GameState(phase=GamePhase.OVERWORLD)
        assert not option.can_initiate(state)


class TestExploreOption:
    def test_can_initiate_overworld(self):
        option = ExploreOption()
        state = GameState(phase=GamePhase.OVERWORLD)
        assert option.can_initiate(state)

    def test_terminates_on_battle(self):
        option = ExploreOption()
        state = GameState(phase=GamePhase.OVERWORLD, map_id=0)
        option.start(state)

        battle_state = GameState(phase=GamePhase.BATTLE, map_id=0, battle_type=1)
        reason = option.should_terminate(battle_state)
        assert reason == TerminationReason.PHASE_CHANGE


class TestGymBattleOption:
    def test_can_initiate_in_gym(self):
        option = GymBattleOption()
        state = GameState(map_id=54)  # Pewter Gym
        assert option.can_initiate(state)

    def test_cannot_initiate_outside_gym(self):
        option = GymBattleOption()
        state = GameState(map_id=0)  # Pallet Town
        assert not option.can_initiate(state)


class TestOptionIDs:
    def test_num_options(self):
        assert NUM_OPTIONS == 6

    def test_all_ids_unique(self):
        ids = [o.value for o in OptionID]
        assert len(ids) == len(set(ids))
