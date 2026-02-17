"""Generate navigation save states at various locations.

Creates save states at different map locations for pretraining
the NavigateOption sub-policy.

Usage: python scripts/create_nav_states.py --rom pokemon_red.gb
"""

from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path

from pyboy import PyBoy
from pyboy.utils import WindowEvent

from porygon.memory.addresses import Addr
from porygon.memory.reader import read_byte


def create_nav_states(
    rom_path: str,
    init_state: str = "has_pokedex_nballs.state",
    output_dir: str = "states",
    max_steps: int = 100_000,
) -> None:
    """Walk through the game and save states at each new map visited."""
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

    visited_maps: set[int] = set()
    nav_count = 0
    step = 0

    actions = [
        WindowEvent.PRESS_ARROW_UP,
        WindowEvent.PRESS_ARROW_DOWN,
        WindowEvent.PRESS_ARROW_LEFT,
        WindowEvent.PRESS_ARROW_RIGHT,
        WindowEvent.PRESS_BUTTON_A,  # Interact with NPCs/doors
    ]
    releases = [
        WindowEvent.RELEASE_ARROW_UP,
        WindowEvent.RELEASE_ARROW_DOWN,
        WindowEvent.RELEASE_ARROW_LEFT,
        WindowEvent.RELEASE_ARROW_RIGHT,
        WindowEvent.RELEASE_BUTTON_A,
    ]

    print("Generating navigation save states...")

    while step < max_steps:
        # Semi-random walk (bias toward up/north for early game)
        if step % 5 < 3:
            action_idx = 0  # UP (heading north generally progresses)
        else:
            action_idx = step % 5

        pyboy.send_input(actions[action_idx])
        pyboy.tick(8, render=False)
        pyboy.send_input(releases[action_idx])
        pyboy.tick(16, render=False)
        step += 1

        # Check for new map
        map_id = read_byte(pyboy, Addr.MAP_ID)
        in_battle = read_byte(pyboy, Addr.IS_IN_BATTLE)

        if map_id not in visited_maps and in_battle == 0:
            visited_maps.add(map_id)

            buf = BytesIO()
            pyboy.save_state(buf)
            state_bytes = buf.getvalue()

            save_file = output_path / f"nav_{nav_count:03d}_map{map_id}.state"
            with open(save_file, "wb") as f:
                f.write(state_bytes)

            x = read_byte(pyboy, Addr.PLAYER_X)
            y = read_byte(pyboy, Addr.PLAYER_Y)
            nav_count += 1
            print(f"  [{nav_count}] Saved state on map {map_id} at ({x}, {y})")

        # Handle battles: press A/B to get through them
        if in_battle != 0:
            for _ in range(300):
                pyboy.send_input(WindowEvent.PRESS_BUTTON_A)
                pyboy.tick(8, render=False)
                pyboy.send_input(WindowEvent.RELEASE_BUTTON_A)
                pyboy.tick(16, render=False)
                if read_byte(pyboy, Addr.IS_IN_BATTLE) == 0:
                    break

    pyboy.stop(save=False)
    print(f"Created {nav_count} navigation states in {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create navigation save states")
    parser.add_argument("--rom", default="pokemon_red.gb")
    parser.add_argument("--init-state", default="has_pokedex_nballs.state")
    parser.add_argument("--output-dir", default="states")
    args = parser.parse_args()

    create_nav_states(
        rom_path=args.rom,
        init_state=args.init_state,
        output_dir=args.output_dir,
    )
