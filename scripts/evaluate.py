"""Run a trained hierarchical agent with visualization.

Usage: python scripts/evaluate.py --rom pokemon_red.gb --meta-model models/meta_controller
"""

from __future__ import annotations

import argparse

from stable_baselines3 import PPO

from porygon.config import PorygonConfig
from porygon.env.hierarchical_env import HierarchicalEnv
from porygon.nav.global_map import get_map_name
from porygon.viz.option_logger import OptionLogger


def run(
    rom_path: str = "pokemon_red.gb",
    meta_model_path: str = "models/meta_controller",
    render: bool = False,
) -> None:
    """Run evaluation of trained agent."""
    config = PorygonConfig(rom_path=rom_path)

    # Load models
    meta_model = PPO.load(meta_model_path)
    print(f"Loaded meta-controller from {meta_model_path}")

    # Load sub-policies if available
    battle_policy = None
    try:
        battle_policy = PPO.load("models/battle_policy")
        print("Loaded battle policy")
    except FileNotFoundError:
        print("No battle policy found, using defaults")

    navigate_policy = None
    try:
        navigate_policy = PPO.load("models/navigate_policy")
        print("Loaded navigate policy")
    except FileNotFoundError:
        print("No navigate policy found, using defaults")

    # Create environment
    render_mode = "human" if render else None
    env = HierarchicalEnv(
        config=config,
        render_mode=render_mode,
        battle_policy=battle_policy,
        navigate_policy=navigate_policy,
    )

    # Run evaluation
    option_logger = OptionLogger()
    obs, info = env.reset()

    total_reward = 0.0
    meta_steps = 0

    print("\n=== Starting Evaluation ===\n")

    while True:
        action, _ = meta_model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(int(action))

        total_reward += reward
        meta_steps += 1

        # Log progress
        if "map_id" in info:
            map_name = get_map_name(info["map_id"])
            badges = info.get("badges", 0)
            milestone = info.get("milestone", "unknown")
            option_result = info.get("option_result")

            opt_str = ""
            if option_result:
                opt_str = f" | {option_result.option_id.name}: {option_result.reason.name}"
                option_logger.on_option_end(option_result, meta_steps)

            print(
                f"Step {meta_steps:4d} | "
                f"Map: {map_name:25s} | "
                f"Badges: {badges} | "
                f"Milestone: {milestone:20s} | "
                f"Reward: {reward:+.3f}{opt_str}"
            )

        if terminated or truncated:
            break

    print("\n=== Evaluation Complete ===")
    print(f"Meta steps: {meta_steps}")
    print(f"Base steps: {info.get('step_count', 0)}")
    print(f"Total reward: {total_reward:.2f}")
    print(f"Badges: {info.get('badges', 0)}")
    print(f"Unique coords: {info.get('unique_coords', 0)}")

    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained Porygon agent")
    parser.add_argument("--rom", default="pokemon_red.gb")
    parser.add_argument("--meta-model", default="models/meta_controller")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()

    run(rom_path=args.rom, meta_model_path=args.meta_model, render=args.render)
