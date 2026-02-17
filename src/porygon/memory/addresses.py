"""RAM address constants for Pokemon Red (PyBoy absolute format).

All addresses in PyBoy format (0xCxxx / 0xDxxx). BizHawk offsets + 0xC000.
Sourced from PokeBotBad (confirmed working), cross-referenced with pret/pokered
wram.asm variable names, Data Crystal wiki, and PokemonRedExperiments.

Convention: single-byte unless noted (W) for 16-bit big-endian word.
"""

from __future__ import annotations


class Addr:
    """Pokemon Red WRAM addresses (PyBoy absolute format)."""

    # ── Overworld & Position ──────────────────────────────
    # pret: wCurMap | PokeBotBad: 0x135E | DataCrystal, PokemonRedExperiments
    MAP_ID = 0xD35E
    # pret: wYCoord | PokeBotBad: 0x1361 | DataCrystal, PokemonRedExperiments
    PLAYER_Y = 0xD361
    # pret: wXCoord | PokeBotBad: 0x1362 | DataCrystal, PokemonRedExperiments
    PLAYER_X = 0xD362
    # pret: wYBlockCoord | DataCrystal
    PLAYER_Y_BLOCK = 0xD363
    # pret: wXBlockCoord | DataCrystal
    PLAYER_X_BLOCK = 0xD364
    # pret: wPlayerFacing | PokeBotBad: 0x152A
    # Values: Up=8, Right=1, Left=2, Down=4
    PLAYER_FACING = 0xD52A
    # pret: wWalkBikeSurfState | PokeBotBad: 0x1700 | 0=walk, 1=bike, 2=surf
    WALK_BIKE_SURF = 0xD700
    # pret: wNumSprites | PokeBot, pret wram.asm
    NUM_SPRITES = 0xD4E1

    # ── Party & Pokemon ───────────────────────────────────
    # pret: wPartyCount | PokeBotBad, DataCrystal, PokemonRedExperiments
    PARTY_COUNT = 0xD163
    # pret: wPartySpecies | PokeBotBad, DataCrystal | 6 bytes
    PARTY_SPECIES = 0xD164
    # pret: wPartyMon1 | PokeBotBad, DataCrystal | Base of first party mon
    PARTY_BASE = 0xD16B
    # Stride between party Pokemon (44 bytes = 0x2C)
    PARTY_STRIDE = 0x2C

    # Party slot field offsets (relative to PARTY_BASE + index * PARTY_STRIDE)
    POKE_SPECIES = 0       # 1 byte: species ID
    POKE_HP = 1            # (W) current HP
    POKE_BOX_LEVEL = 3     # 1 byte: box level (not current!)
    POKE_STATUS = 4        # 1 byte: status condition
    POKE_TYPE1 = 5         # 1 byte: primary type
    POKE_TYPE2 = 6         # 1 byte: secondary type
    POKE_CATCH_RATE = 7    # 1 byte: catch rate / held item
    POKE_MOVES = 8         # 4 bytes: move IDs
    POKE_OT_ID = 12        # (W) original trainer ID
    POKE_EXP = 14          # 3 bytes: experience (big-endian)
    POKE_HP_EV = 17        # (W) HP effort value
    POKE_ATK_EV = 19       # (W) Attack effort value
    POKE_DEF_EV = 21       # (W) Defense effort value
    POKE_SPD_EV = 23       # (W) Speed effort value
    POKE_SPC_EV = 25       # (W) Special effort value
    POKE_DVS = 27          # 2 bytes: [atk|def] [spd|spc] nibbles
    POKE_PP = 29           # 4 bytes: PP for each move
    POKE_LEVEL = 33        # 1 byte: current level
    POKE_MAX_HP = 34       # (W) max HP
    POKE_ATTACK = 36       # (W) attack stat
    POKE_DEFENSE = 38      # (W) defense stat
    POKE_SPEED = 40        # (W) speed stat
    POKE_SPECIAL = 42      # (W) special stat

    # ── Battle: Player Active Mon ─────────────────────────
    # pret: wBattleMon | PokeBotBad, DataCrystal
    BATTLE_MON = 0xD014
    # pret: wBattleMonHP | PokeBotBad, DataCrystal
    BATTLE_MON_HP = 0xD015          # (W)
    # pret: wBattleMonStatus | PokeBotBad
    BATTLE_MON_STATUS = 0xD018
    # pret: wBattleMonType1 | PokeBotBad
    BATTLE_MON_TYPE1 = 0xD019
    # pret: wBattleMonType2 | PokeBotBad
    BATTLE_MON_TYPE2 = 0xD01A
    # pret: wBattleMonMoves | PokeBotBad (0x101C)
    BATTLE_MON_MOVES = 0xD01C       # 4 bytes
    # pret: wBattleMonLevel | PokeBotBad
    BATTLE_MON_LEVEL = 0xD022
    # pret: wBattleMonMaxHP | PokeBotBad, DataCrystal
    BATTLE_MON_MAX_HP = 0xD023      # (W)
    # pret: wBattleMonAttack | PokeBotBad
    BATTLE_MON_ATTACK = 0xD025      # (W)
    # pret: wBattleMonDefense | PokeBotBad
    BATTLE_MON_DEFENSE = 0xD027     # (W)
    # pret: wBattleMonSpeed | PokeBotBad
    BATTLE_MON_SPEED = 0xD029       # (W)
    # pret: wBattleMonSpecial | PokeBotBad
    BATTLE_MON_SPECIAL = 0xD02B     # (W)
    # pret: wBattleMonPP | PokeBotBad (0x102D)
    BATTLE_MON_PP = 0xD02D          # 4 bytes

    # ── Battle: Enemy Mon ─────────────────────────────────
    # pret: wEnemyMon | PokeBotBad, DataCrystal
    ENEMY_MON = 0xCFE5
    # pret: wEnemyMonHP | PokeBotBad, DataCrystal
    ENEMY_MON_HP = 0xCFE6           # (W)
    # pret: wEnemyMonStatus | PokeBotBad
    ENEMY_MON_STATUS = 0xCFE9
    # pret: wEnemyMonType1 | PokeBotBad
    ENEMY_MON_TYPE1 = 0xCFEA
    # pret: wEnemyMonType2 | PokeBotBad
    ENEMY_MON_TYPE2 = 0xCFEB
    # pret: wEnemyMonMoves | PokeBotBad (0x0FED)
    ENEMY_MON_MOVES = 0xCFED        # 4 bytes
    # pret: wEnemyMonLevel | PokeBotBad
    ENEMY_MON_LEVEL = 0xCFF3
    # pret: wEnemyMonMaxHP | PokeBotBad, DataCrystal
    ENEMY_MON_MAX_HP = 0xCFF4       # (W)
    # pret: wEnemyMonAttack | PokeBotBad
    ENEMY_MON_ATTACK = 0xCFF6       # (W)
    # pret: wEnemyMonDefense | PokeBotBad
    ENEMY_MON_DEFENSE = 0xCFF8      # (W)
    # pret: wEnemyMonSpeed | PokeBotBad
    ENEMY_MON_SPEED = 0xCFFA        # (W)
    # pret: wEnemyMonSpecial | PokeBotBad
    ENEMY_MON_SPECIAL = 0xCFFC      # (W)

    # ── Battle: Stat Modifiers ────────────────────────────
    # pret: wPlayerMonStatMods | 8 bytes: atk/def/spd/spc/acc/eva/...
    PLAYER_STAT_MODS = 0xCD1A
    # pret: wEnemyMonStatMods | 8 bytes
    ENEMY_STAT_MODS = 0xCD2E

    # ── Battle: State ─────────────────────────────────────
    # pret: wIsInBattle | PokeBotBad, DataCrystal, PokemonRedExperiments
    # 0=no battle, 1=wild, 2=trainer
    IS_IN_BATTLE = 0xD057
    # pret: wBattleType | pret wram.asm
    BATTLE_TYPE = 0xD058
    # pret: wBattleMenu (cursor state) | PokeBotBad
    BATTLE_MENU = 0xCC50
    # pret: wOpponentTrainerClass | PokeBotBad
    TRAINER_CLASS = 0xD031

    # ── Progress & Events ─────────────────────────────────
    # pret: wObtainedBadges | DataCrystal, PokemonRedExperiments
    # Bit 0=Boulder, 1=Cascade, 2=Thunder, etc.
    BADGES = 0xD356
    # pret: wPlayerMoney | PokeBotBad, DataCrystal | 3 bytes BCD
    MONEY = 0xD347
    # pret: wNumBagItems | PokeBotBad, DataCrystal
    BAG_COUNT = 0xD31D
    # pret: wItemBase | PokeBotBad (0x131E)
    ITEM_BASE = 0xD31E
    # pret: wEventFlags | PokeBotBad (0x1747), pret wram.asm
    EVENT_FLAGS = 0xD747
    # Event flags full range (PokemonRedExperiments)
    EVENT_FLAGS_START = 0xD5A6
    EVENT_FLAGS_END = 0xD803
    # pret: wPokedexOwned | DataCrystal | 19 bytes
    POKEDEX_OWNED = 0xD2F7
    # pret: wPokedexSeen | DataCrystal | 19 bytes
    POKEDEX_SEEN = 0xD30A
    # pret: wOptions | PokeBotBad
    OPTIONS = 0xD355
    # pret: wStatusFlags4 | PokeBotBad | Bit3=got starter
    STATUS_FLAGS_4 = 0xD72E
    # pret: wStatusFlags5 | PokeBotBad | Bit5=joypad disabled, bit7=scripted movement
    STATUS_FLAGS_5 = 0xD730

    # ── UI & Game State ───────────────────────────────────
    # pret: wTextBoxID | PokeBotBad (0x0FC4) | >0 when textbox showing
    TEXT_BOX_ID = 0xCFC4
    # pret: wCurrentMenuItem | PokeBotBad (0x0C26)
    MENU_ITEM = 0xCC26
    # pret: wMenuColumn | PokeBotBad (0x0C25)
    MENU_COLUMN = 0xCC25
    # pret: wMenuMainCurrent | PokeBotBad
    MENU_MAIN_CURRENT = 0xCC27
    # pret: wMenuSize | PokeBotBad
    MENU_SIZE = 0xCC28
    # pret: wMenuSelection | PokeBotBad
    MENU_SELECTION = 0xCC30
    # pret: wLetterPrintingDelayFlags | pret wram.asm
    LETTER_PRINTING_FLAGS = 0xCC3C
    # pret: wIgnoreInputCounter | PokeBotBad (0x113A), pret wram.asm
    INPUT_IGNORE_COUNTER = 0xD13A
    # pret: wWalkCounter | PokeBotBad (0x0FC5), pret wram.asm
    WALK_COUNTER = 0xCFC5
    # pret: wEncounterless | PokeBotBad
    ENCOUNTERLESS = 0xD13C

    # ── Gym Map IDs (for option initiation) ───────────────
    GYM_PEWTER = 54
    GYM_CERULEAN = 65

    # ── PokeCenter Map IDs ────────────────────────────────
    PC_VIRIDIAN = 41
    PC_PEWTER = 58
    PC_MT_MOON = 68
    PC_CERULEAN = 64
