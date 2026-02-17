"""Tests for environment components (no ROM required for unit tests)."""

from __future__ import annotations

import numpy as np

from porygon.core.meta_controller import (
    META_OBS_SIZE,
    build_meta_observation,
    get_action_mask,
)
from porygon.core.option import NUM_OPTIONS, OptionID
from porygon.memory.game_state import GamePhase, GameState, PartyMon
from porygon.nav.global_map import ExplorationMap
from porygon.nav.map_graph import Navigator, astar, get_adjacency, map_distance


class TestActionMask:
    def test_battle_only_battle(self):
        state = GameState(phase=GamePhase.BATTLE, battle_type=1)
        mask = get_action_mask(state)
        assert mask[OptionID.BATTLE]
        assert not mask[OptionID.NAVIGATE]
        assert not mask[OptionID.EXPLORE]

    def test_dialogue_only_interact(self):
        state = GameState(phase=GamePhase.DIALOGUE)
        mask = get_action_mask(state)
        assert mask[OptionID.INTERACT]
        assert not mask[OptionID.BATTLE]

    def test_overworld_multiple_options(self):
        state = GameState(
            phase=GamePhase.OVERWORLD,
            party_count=1,
            party=[PartyMon(hp=100, max_hp=100)],
        )
        mask = get_action_mask(state)
        assert mask[OptionID.NAVIGATE]
        assert mask[OptionID.EXPLORE]
        assert mask[OptionID.INTERACT]
        assert not mask[OptionID.HEAL]  # HP is full
        assert not mask[OptionID.GYM_BATTLE]  # Not in gym

    def test_overworld_low_hp_enables_heal(self):
        state = GameState(
            phase=GamePhase.OVERWORLD,
            party_count=1,
            party=[PartyMon(hp=20, max_hp=100)],
        )
        mask = get_action_mask(state)
        assert mask[OptionID.HEAL]

    def test_gym_enables_gym_battle(self):
        state = GameState(
            phase=GamePhase.OVERWORLD,
            map_id=54,  # Pewter Gym
        )
        mask = get_action_mask(state)
        assert mask[OptionID.GYM_BATTLE]


class TestMetaObservation:
    def test_observation_shape(self):
        state = GameState(
            map_id=0,
            player_x=5,
            player_y=5,
            badges=0,
            party_count=1,
            party=[PartyMon(level=5, hp=20, max_hp=20)],
        )
        explore_map = np.zeros((48, 48), dtype=np.float32)
        obs = build_meta_observation(state, explore_map)
        assert obs.shape == (META_OBS_SIZE,)
        assert obs.dtype == np.float32

    def test_observation_size_constant(self):
        # 1 + 2 + 8 + 1 + 1 + 1 + 16 + 1 + 6 + 1 + 2304
        expected = 1 + 2 + 8 + 1 + 1 + 1 + 16 + 1 + NUM_OPTIONS + 1 + 48 * 48
        assert META_OBS_SIZE == expected


class TestNavigator:
    def test_adjacency_loads(self):
        adj = get_adjacency()
        assert isinstance(adj, dict)
        # Pallet Town (0) should connect to Route 1 (12)
        assert 12 in adj.get(0, [])

    def test_astar_same_map(self):
        path = astar(0, 0)
        assert path == [0]

    def test_astar_adjacent(self):
        path = astar(0, 12)  # Pallet -> Route 1
        assert len(path) == 2
        assert path[0] == 0
        assert path[-1] == 12

    def test_astar_multi_hop(self):
        path = astar(0, 2)  # Pallet -> Pewter
        assert len(path) > 2
        assert path[0] == 0
        assert path[-1] == 2

    def test_map_distance(self):
        assert map_distance(0, 0) == 0
        assert map_distance(0, 12) == 1
        assert map_distance(0, 2) > 1

    def test_navigator_reward_shaping(self):
        nav = Navigator()
        nav.set_target(1)  # Viridian City

        # Moving from Route 1 to Viridian (closer) should give positive shaping
        reward = nav.get_reward_shaping(12, 1)
        assert reward > 0

        # Moving from Viridian to Route 1 (further) should give negative shaping
        reward = nav.get_reward_shaping(1, 12)
        assert reward < 0

    def test_nav_encoding_shape(self):
        nav = Navigator()
        nav.set_target(2)
        enc = nav.get_nav_encoding(0, 5, 5)
        assert enc.shape == (8,)
        assert enc[7] == 1.0  # has_path flag


class TestExplorationMap:
    def test_initial_empty(self):
        emap = ExplorationMap()
        assert emap.unique_coords == 0
        assert emap.bitmap.sum() == 0

    def test_update_new_coord(self):
        emap = ExplorationMap()
        is_new = emap.update(0, 5, 5)
        assert is_new
        assert emap.unique_coords == 1

    def test_update_duplicate(self):
        emap = ExplorationMap()
        emap.update(0, 5, 5)
        is_new = emap.update(0, 5, 5)
        assert not is_new
        assert emap.unique_coords == 1

    def test_indoor_ignored(self):
        emap = ExplorationMap()
        # Map 37 (Player's House) has x=0, y=0 -> should be ignored
        is_new = emap.update(37, 3, 3)
        assert not is_new

    def test_reset(self):
        emap = ExplorationMap()
        emap.update(0, 5, 5)
        emap.reset()
        assert emap.unique_coords == 0
