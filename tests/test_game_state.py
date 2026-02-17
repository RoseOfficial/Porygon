"""Tests for GameState and GamePhase detection."""

from __future__ import annotations

from porygon.memory.game_state import BattleMon, GamePhase, GameState, PartyMon


class TestPartyMon:
    def test_hp_fraction(self):
        mon = PartyMon(hp=25, max_hp=100)
        assert mon.hp_fraction == 0.25

    def test_hp_fraction_zero_max(self):
        mon = PartyMon(hp=0, max_hp=0)
        assert mon.hp_fraction == 0.0

    def test_is_alive(self):
        alive = PartyMon(hp=1, max_hp=100)
        dead = PartyMon(hp=0, max_hp=100)
        assert alive.is_alive
        assert not dead.is_alive


class TestBattleMon:
    def test_hp_fraction(self):
        mon = BattleMon(hp=50, max_hp=200)
        assert mon.hp_fraction == 0.25


class TestGameState:
    def test_party_hp_fraction(self):
        state = GameState(
            party_count=2,
            party=[
                PartyMon(hp=50, max_hp=100),
                PartyMon(hp=30, max_hp=100),
            ],
        )
        assert state.party_hp_fraction == 0.4  # 80/200

    def test_party_hp_fraction_empty(self):
        state = GameState(party_count=0, party=[])
        assert state.party_hp_fraction == 0.0

    def test_max_level(self):
        state = GameState(
            party_count=3,
            party=[
                PartyMon(level=10),
                PartyMon(level=25),
                PartyMon(level=15),
            ],
        )
        assert state.max_level == 25

    def test_alive_count(self):
        state = GameState(
            party_count=3,
            party=[
                PartyMon(hp=10, max_hp=50),
                PartyMon(hp=0, max_hp=50),
                PartyMon(hp=5, max_hp=50),
            ],
        )
        assert state.alive_count == 2

    def test_in_battle(self):
        not_battle = GameState(battle_type=0)
        wild = GameState(battle_type=1)
        trainer = GameState(battle_type=2)
        assert not not_battle.in_battle
        assert wild.in_battle
        assert trainer.in_battle

    def test_in_gym(self):
        gym = GameState(map_id=54)  # Pewter Gym
        not_gym = GameState(map_id=0)  # Pallet Town
        assert gym.in_gym
        assert not not_gym.in_gym

    def test_badge_count(self):
        state = GameState(badges=0b00000011, badge_count=2)
        assert state.badge_count == 2


class TestGamePhase:
    def test_phase_values(self):
        """Phases should be distinct integers."""
        phases = [
            GamePhase.OVERWORLD,
            GamePhase.BATTLE,
            GamePhase.DIALOGUE,
            GamePhase.MENU,
            GamePhase.TRANSITION,
        ]
        assert len(set(phases)) == 5
