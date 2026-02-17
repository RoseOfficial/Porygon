"""Game state extraction and phase detection from RAM."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum, auto
from typing import TYPE_CHECKING

import numpy as np

from porygon.memory.addresses import Addr
from porygon.memory.reader import (
    read_block,
    read_byte,
    read_event_flags,
    read_triple,
    read_word,
)

if TYPE_CHECKING:
    from pyboy import PyBoy


class GamePhase(IntEnum):
    """Current phase of the game, used for option routing."""

    OVERWORLD = auto()
    BATTLE = auto()
    DIALOGUE = auto()
    MENU = auto()
    TRANSITION = auto()


def detect_phase(pyboy: PyBoy) -> GamePhase:
    """Detect current game phase from RAM.

    Priority order matters: battle > dialogue > menu > transition > overworld.
    Source: pret variable names, verified against DataCrystal and PokemonRedExperiments.
    """
    if read_byte(pyboy, Addr.IS_IN_BATTLE) != 0:
        return GamePhase.BATTLE
    if read_byte(pyboy, Addr.TEXT_BOX_ID) > 0:
        return GamePhase.DIALOGUE
    if read_byte(pyboy, Addr.MENU_ITEM) > 0:
        return GamePhase.MENU
    if read_byte(pyboy, Addr.INPUT_IGNORE_COUNTER) > 0:
        return GamePhase.TRANSITION
    if read_byte(pyboy, Addr.WALK_COUNTER) > 0:
        return GamePhase.TRANSITION
    return GamePhase.OVERWORLD


@dataclass(slots=True)
class PartyMon:
    """Parsed data for a single party Pokemon."""

    species: int = 0
    hp: int = 0
    max_hp: int = 0
    level: int = 0
    status: int = 0
    type1: int = 0
    type2: int = 0
    moves: tuple[int, ...] = ()
    pp: tuple[int, ...] = ()
    attack: int = 0
    defense: int = 0
    speed: int = 0
    special: int = 0
    exp: int = 0

    @property
    def hp_fraction(self) -> float:
        return self.hp / max(self.max_hp, 1)

    @property
    def is_alive(self) -> bool:
        return self.hp > 0


@dataclass(slots=True)
class BattleMon:
    """Parsed data for an active battle Pokemon (player or enemy)."""

    species: int = 0
    hp: int = 0
    max_hp: int = 0
    level: int = 0
    status: int = 0
    type1: int = 0
    type2: int = 0
    moves: tuple[int, ...] = ()
    pp: tuple[int, ...] = ()
    attack: int = 0
    defense: int = 0
    speed: int = 0
    special: int = 0

    @property
    def hp_fraction(self) -> float:
        return self.hp / max(self.max_hp, 1)


@dataclass(slots=True)
class GameState:
    """Complete snapshot of game state read from RAM."""

    # Phase
    phase: GamePhase = GamePhase.OVERWORLD

    # Position
    map_id: int = 0
    player_x: int = 0
    player_y: int = 0
    facing: int = 0

    # Progress
    badges: int = 0
    badge_count: int = 0
    money: int = 0
    event_count: int = 0

    # Party
    party_count: int = 0
    party: list[PartyMon] = field(default_factory=list)

    # Battle (only populated when in battle)
    battle_type: int = 0  # 0=none, 1=wild, 2=trainer
    player_mon: BattleMon | None = None
    enemy_mon: BattleMon | None = None
    player_stat_mods: tuple[int, ...] = ()
    enemy_stat_mods: tuple[int, ...] = ()
    trainer_class: int = 0

    # Events
    event_flags: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.uint8))

    @property
    def party_hp_fraction(self) -> float:
        """Average HP fraction across all alive party Pokemon."""
        if not self.party:
            return 0.0
        total_hp = sum(m.hp for m in self.party)
        total_max = sum(m.max_hp for m in self.party)
        return total_hp / max(total_max, 1)

    @property
    def max_level(self) -> int:
        """Highest level Pokemon in party."""
        if not self.party:
            return 0
        return max(m.level for m in self.party)

    @property
    def alive_count(self) -> int:
        """Number of alive party Pokemon."""
        return sum(1 for m in self.party if m.is_alive)

    @property
    def in_battle(self) -> bool:
        return self.battle_type != 0

    @property
    def in_gym(self) -> bool:
        return self.map_id in (Addr.GYM_PEWTER, Addr.GYM_CERULEAN)

    @classmethod
    def from_pyboy(
        cls,
        pyboy: PyBoy,
        *,
        event_count: int | None = None,
    ) -> GameState:
        """Read complete game state from emulator memory.

        Args:
            pyboy: The PyBoy emulator instance.
            event_count: Pre-computed event count to avoid redundant reads.
        """
        phase = detect_phase(pyboy)
        map_id = read_byte(pyboy, Addr.MAP_ID)
        badges = read_byte(pyboy, Addr.BADGES)

        # Read event flags
        event_flags = read_event_flags(pyboy, Addr.EVENT_FLAGS_START, Addr.EVENT_FLAGS_END)
        if event_count is None:
            event_count = int(np.sum(event_flags))

        # Read party
        party_count = read_byte(pyboy, Addr.PARTY_COUNT)
        party: list[PartyMon] = []
        for i in range(min(party_count, 6)):
            base = Addr.PARTY_BASE + i * Addr.PARTY_STRIDE
            moves_raw = read_block(pyboy, base + Addr.POKE_MOVES, 4)
            pp_raw = read_block(pyboy, base + Addr.POKE_PP, 4)
            party.append(PartyMon(
                species=read_byte(pyboy, base + Addr.POKE_SPECIES),
                hp=read_word(pyboy, base + Addr.POKE_HP),
                max_hp=read_word(pyboy, base + Addr.POKE_MAX_HP),
                level=read_byte(pyboy, base + Addr.POKE_LEVEL),
                status=read_byte(pyboy, base + Addr.POKE_STATUS),
                type1=read_byte(pyboy, base + Addr.POKE_TYPE1),
                type2=read_byte(pyboy, base + Addr.POKE_TYPE2),
                moves=tuple(moves_raw),
                pp=tuple(pp_raw),
                attack=read_word(pyboy, base + Addr.POKE_ATTACK),
                defense=read_word(pyboy, base + Addr.POKE_DEFENSE),
                speed=read_word(pyboy, base + Addr.POKE_SPEED),
                special=read_word(pyboy, base + Addr.POKE_SPECIAL),
                exp=read_triple(pyboy, base + Addr.POKE_EXP),
            ))

        # Battle state
        battle_type = read_byte(pyboy, Addr.IS_IN_BATTLE)
        player_mon = None
        enemy_mon = None
        player_stat_mods: tuple[int, ...] = ()
        enemy_stat_mods: tuple[int, ...] = ()
        trainer_class = 0

        if battle_type != 0:
            p_moves = read_block(pyboy, Addr.BATTLE_MON_MOVES, 4)
            p_pp = read_block(pyboy, Addr.BATTLE_MON_PP, 4)
            player_mon = BattleMon(
                species=read_byte(pyboy, Addr.BATTLE_MON),
                hp=read_word(pyboy, Addr.BATTLE_MON_HP),
                max_hp=read_word(pyboy, Addr.BATTLE_MON_MAX_HP),
                level=read_byte(pyboy, Addr.BATTLE_MON_LEVEL),
                status=read_byte(pyboy, Addr.BATTLE_MON_STATUS),
                type1=read_byte(pyboy, Addr.BATTLE_MON_TYPE1),
                type2=read_byte(pyboy, Addr.BATTLE_MON_TYPE2),
                moves=tuple(p_moves),
                pp=tuple(p_pp),
                attack=read_word(pyboy, Addr.BATTLE_MON_ATTACK),
                defense=read_word(pyboy, Addr.BATTLE_MON_DEFENSE),
                speed=read_word(pyboy, Addr.BATTLE_MON_SPEED),
                special=read_word(pyboy, Addr.BATTLE_MON_SPECIAL),
            )

            e_moves = read_block(pyboy, Addr.ENEMY_MON_MOVES, 4)
            enemy_mon = BattleMon(
                species=read_byte(pyboy, Addr.ENEMY_MON),
                hp=read_word(pyboy, Addr.ENEMY_MON_HP),
                max_hp=read_word(pyboy, Addr.ENEMY_MON_MAX_HP),
                level=read_byte(pyboy, Addr.ENEMY_MON_LEVEL),
                status=read_byte(pyboy, Addr.ENEMY_MON_STATUS),
                type1=read_byte(pyboy, Addr.ENEMY_MON_TYPE1),
                type2=read_byte(pyboy, Addr.ENEMY_MON_TYPE2),
                moves=tuple(e_moves),
                pp=tuple(),  # enemy PP not reliably readable
                attack=read_word(pyboy, Addr.ENEMY_MON_ATTACK),
                defense=read_word(pyboy, Addr.ENEMY_MON_DEFENSE),
                speed=read_word(pyboy, Addr.ENEMY_MON_SPEED),
                special=read_word(pyboy, Addr.ENEMY_MON_SPECIAL),
            )

            player_stat_mods = tuple(read_block(pyboy, Addr.PLAYER_STAT_MODS, 8))
            enemy_stat_mods = tuple(read_block(pyboy, Addr.ENEMY_STAT_MODS, 8))
            trainer_class = read_byte(pyboy, Addr.TRAINER_CLASS)

        return cls(
            phase=phase,
            map_id=map_id,
            player_x=read_byte(pyboy, Addr.PLAYER_X),
            player_y=read_byte(pyboy, Addr.PLAYER_Y),
            facing=read_byte(pyboy, Addr.PLAYER_FACING),
            badges=badges,
            badge_count=bin(badges).count("1"),
            money=0,  # BCD read deferred to avoid cost when not needed
            event_count=event_count,
            party_count=party_count,
            party=party,
            battle_type=battle_type,
            player_mon=player_mon,
            enemy_mon=enemy_mon,
            player_stat_mods=player_stat_mods,
            enemy_stat_mods=enemy_stat_mods,
            trainer_class=trainer_class,
            event_flags=event_flags,
        )
