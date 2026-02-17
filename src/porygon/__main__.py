"""CLI entry point for Porygon."""

from __future__ import annotations

import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Porygon: Hierarchical RL for Pokemon Red")
    subparsers = parser.add_subparsers(dest="command", help="Training command")

    # Pretrain battle sub-policy
    sub = subparsers.add_parser("pretrain-battle", help="Pretrain battle sub-policy")
    sub.add_argument("--rom", default="pokemon_red.gb", help="ROM path")
    sub.add_argument("--steps", type=int, default=500_000, help="Total timesteps")
    sub.add_argument("--n-envs", type=int, default=8, help="Parallel environments")

    # Pretrain navigate sub-policy
    sub = subparsers.add_parser("pretrain-navigate", help="Pretrain navigate sub-policy")
    sub.add_argument("--rom", default="pokemon_red.gb", help="ROM path")
    sub.add_argument("--steps", type=int, default=1_000_000, help="Total timesteps")
    sub.add_argument("--n-envs", type=int, default=8, help="Parallel environments")

    # Train meta-controller
    sub = subparsers.add_parser("train-meta", help="Train meta-controller")
    sub.add_argument("--rom", default="pokemon_red.gb", help="ROM path")
    sub.add_argument("--steps", type=int, default=10_000_000, help="Total timesteps")
    sub.add_argument("--n-envs", type=int, default=8, help="Parallel environments")
    sub.add_argument("--battle-model", required=True, help="Pretrained battle model")
    sub.add_argument("--navigate-model", required=True, help="Pretrained navigate model")

    # Joint fine-tuning
    sub = subparsers.add_parser("train-joint", help="Joint fine-tuning")
    sub.add_argument("--rom", default="pokemon_red.gb", help="ROM path")
    sub.add_argument("--steps", type=int, default=5_000_000, help="Total timesteps")
    sub.add_argument("--meta-model", required=True, help="Trained meta model")

    # Evaluate
    sub = subparsers.add_parser("evaluate", help="Run trained agent with visualization")
    sub.add_argument("--rom", default="pokemon_red.gb", help="ROM path")
    sub.add_argument("--meta-model", required=True, help="Trained meta model")
    sub.add_argument("--render", action="store_true", help="Enable rendering")

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        sys.exit(1)

    if args.command == "pretrain-battle":
        from porygon.training.pretrain_battle import run
        run(rom_path=args.rom, total_timesteps=args.steps, n_envs=args.n_envs)
    elif args.command == "pretrain-navigate":
        from porygon.training.pretrain_navigate import run
        run(rom_path=args.rom, total_timesteps=args.steps, n_envs=args.n_envs)
    elif args.command == "train-meta":
        from porygon.training.train_meta import run
        run(
            rom_path=args.rom,
            total_timesteps=args.steps,
            n_envs=args.n_envs,
            battle_model_path=args.battle_model,
            navigate_model_path=args.navigate_model,
        )
    elif args.command == "train-joint":
        from porygon.training.train_joint import run
        run(
            rom_path=args.rom,
            total_timesteps=args.steps,
            meta_model_path=args.meta_model,
        )
    elif args.command == "evaluate":
        from scripts.evaluate import run
        run(
            rom_path=args.rom,
            meta_model_path=args.meta_model,
            render=args.render,
        )


if __name__ == "__main__":
    main()
