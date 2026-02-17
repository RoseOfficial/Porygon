"""Generate battle save states for pretraining.

Plays the game and saves states when battles are entered.
Requires a ROM and initial save state.

Usage: python scripts/create_battle_states.py --rom pokemon_red.gb --count 20
"""

from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path

from pyboy import PyBoy
from pyboy.utils import WindowEvent

from porygon.memory.addresses import Addr
from porygon.memory.reader import read_byte


def create_battle_states(
    rom_path: str,
    init_state: str = "has_pokedex_nballs.state",
    output_dir: str = "states",
    max_count: int = 20,
    max_steps: int = 50_000,
) -> None:
    """Walk around in grass until battles trigger, save each battle state."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    pyboy = PyBoy(rom_path, window="null", sound=False)

    # Load initial state
    state_path = Path(output_dir) / init_state
    if not state_path.exists():
        state_path = Path(rom_path).parent / init_state
    if state_path.exists():
        with open(state_path, "rb") as f:
            pyboy.load_state(f)

    battle_count = 0
    step = 0

    # Movement pattern: walk up and down in grass
    actions = [
        WindowEvent.PRESS_ARROW_UP,
        WindowEvent.PRESS_ARROW_DOWN,
        WindowEvent.PRESS_ARROW_LEFT,
        WindowEvent.PRESS_ARROW_RIGHT,
    ]
    releases = [
        WindowEvent.RELEASE_ARROW_UP,
        WindowEvent.RELEASE_ARROW_DOWN,
        WindowEvent.RELEASE_ARROW_LEFT,
        WindowEvent.RELEASE_ARROW_RIGHT,
    ]

    print(f"Generating up to {max_count} battle states...")

    while battle_count < max_count and step < max_steps:
        # Random walk
        action_idx = step % 4
        pyboy.send_input(actions[action_idx])
        pyboy.tick(8, render=False)
        pyboy.send_input(releases[action_idx])
        pyboy.tick(16, render=False)
        step += 1

        # Check if battle started
        if read_byte(pyboy, Addr.IS_IN_BATTLE) != 0:
            # Save this battle state
            buf = BytesIO()
            pyboy.save_state(buf)
            state_bytes = buf.getvalue()

            save_file = output_path / f"battle_{battle_count:03d}.state"
            with open(save_file, "wb") as f:
                f.write(state_bytes)

            battle_count += 1
            map_id = read_byte(pyboy, Addr.MAP_ID)
            enemy_level = read_byte(pyboy, Addr.ENEMY_MON_LEVEL)
            print(f"  [{battle_count}/{max_count}] Saved battle on map {map_id}, "
                  f"enemy level {enemy_level}")

            # Run from battle (press B several times, then run)
            for _ in range(10):
                pyboy.send_input(WindowEvent.PRESS_BUTTON_B)
                pyboy.tick(8, render=False)
                pyboy.send_input(WindowEvent.RELEASE_BUTTON_B)
                pyboy.tick(16, render=False)

            # Wait for battle to end
            for _ in range(200):
                pyboy.send_input(WindowEvent.PRESS_BUTTON_A)
                pyboy.tick(8, render=False)
                pyboy.send_input(WindowEvent.RELEASE_BUTTON_A)
                pyboy.tick(16, render=False)
                if read_byte(pyboy, Addr.IS_IN_BATTLE) == 0:
                    break

    pyboy.stop(save=False)
    print(f"Created {battle_count} battle states in {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create battle save states")
    parser.add_argument("--rom", default="pokemon_red.gb")
    parser.add_argument("--init-state", default="has_pokedex_nballs.state")
    parser.add_argument("--output-dir", default="states")
    parser.add_argument("--count", type=int, default=20)
    args = parser.parse_args()

    create_battle_states(
        rom_path=args.rom,
        init_state=args.init_state,
        output_dir=args.output_dir,
        max_count=args.count,
    )
