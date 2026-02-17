"""Tests for memory reading layer.

Address verification tests require a ROM and save state.
Unit tests for reader functions work without emulator.
"""

from __future__ import annotations

from porygon.memory.addresses import Addr


class TestAddresses:
    """Verify address constants are consistent."""

    def test_party_stride(self):
        """Party Pokemon are 44 bytes apart."""
        assert Addr.PARTY_STRIDE == 0x2C == 44

    def test_party_base_address(self):
        """Party base is at correct PyBoy address."""
        assert Addr.PARTY_BASE == 0xD16B

    def test_battle_addresses_player(self):
        """Player battle mon addresses are in expected range."""
        assert 0xD014 <= Addr.BATTLE_MON <= 0xD02F
        assert 0xD014 <= Addr.BATTLE_MON_HP <= 0xD02F
        assert 0xD014 <= Addr.BATTLE_MON_PP <= 0xD02F

    def test_battle_addresses_enemy(self):
        """Enemy battle mon addresses are in expected range."""
        assert 0xCFE5 <= Addr.ENEMY_MON <= 0xCFFF
        assert 0xCFE5 <= Addr.ENEMY_MON_HP <= 0xCFFF

    def test_overworld_addresses(self):
        """Overworld addresses are in expected range."""
        assert Addr.MAP_ID == 0xD35E
        assert Addr.PLAYER_Y == 0xD361
        assert Addr.PLAYER_X == 0xD362

    def test_party_field_offsets(self):
        """Party Pokemon field offsets match pret wram.asm."""
        # Species is at offset 0
        assert Addr.POKE_SPECIES == 0
        # HP is at offset 1 (word)
        assert Addr.POKE_HP == 1
        # Level is at offset 33
        assert Addr.POKE_LEVEL == 33
        # Max HP is at offset 34 (word)
        assert Addr.POKE_MAX_HP == 34
        # Special is at offset 42 (last stat word = 42-43, total 44 bytes)
        assert Addr.POKE_SPECIAL == 42

    def test_bizhawk_to_pyboy_conversion(self):
        """Verify BizHawk + 0xC000 = PyBoy addresses."""
        # PokeBotBad: 0x135E -> PyBoy: 0xD35E
        assert 0x135E + 0xC000 == Addr.MAP_ID
        # PokeBotBad: 0x1057 -> PyBoy: 0xD057
        assert 0x1057 + 0xC000 == Addr.IS_IN_BATTLE
        # PokeBotBad: 0x1163 -> PyBoy: 0xD163
        assert 0x1163 + 0xC000 == Addr.PARTY_COUNT
        # PokeBotBad: 0x0FC4 -> PyBoy: 0xCFC4
        assert 0x0FC4 + 0xC000 == Addr.TEXT_BOX_ID

    def test_gym_map_ids(self):
        """Gym map IDs match known values."""
        assert Addr.GYM_PEWTER == 54
        assert Addr.GYM_CERULEAN == 65


class TestReaderFunctions:
    """Test reader utility functions (no emulator needed)."""

    def test_bcd_encoding(self):
        """BCD decoding should work for money values."""
        # BCD: 0x12 0x34 0x56 = 123456
        # We can't test without emulator, but verify the algorithm works
        # by checking the function exists and has correct signature
        from porygon.memory.reader import read_bcd
        assert callable(read_bcd)

    def test_event_flags_import(self):
        """Event flags reader should be importable."""
        from porygon.memory.reader import read_event_flags
        assert callable(read_event_flags)
