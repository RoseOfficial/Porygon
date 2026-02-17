"""Phase 1: Pretrain battle sub-policy in isolated battles.

Loads battle save states and trains PPO to fight effectively.
Target: >70% win rate vs level-appropriate wild Pokemon.
"""

from __future__ import annotations

from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv

from porygon.config import PorygonConfig
from porygon.env.option_envs import BattleOptionEnv
from porygon.training.callbacks import BattleCallback


def make_battle_env(
    config: PorygonConfig,
    rank: int,
    seed: int,
    state_files: list[str],
) -> callable:
    """Factory for BattleOptionEnv instances."""
    def _init():
        env = BattleOptionEnv(
            config=config,
            state_files=state_files,
        )
        env.reset(seed=seed + rank)
        return env
    return _init


def run(
    rom_path: str = "pokemon_red.gb",
    total_timesteps: int = 500_000,
    n_envs: int = 8,
    state_dir: str = "states",
) -> None:
    """Run battle pretraining."""
    config = PorygonConfig(rom_path=rom_path, state_dir=state_dir)

    # Discover battle save states
    state_path = Path(state_dir)
    state_files = [f.name for f in state_path.glob("battle_*.state")] if state_path.exists() else []

    if not state_files:
        print("No battle save states found in", state_dir)
        print("Create them with: python -m scripts.create_battle_states")
        return

    print(f"Found {len(state_files)} battle states: {state_files}")

    # Create vectorized environment
    env = SubprocVecEnv([
        make_battle_env(config, rank=i, seed=42, state_files=state_files)
        for i in range(n_envs)
    ])

    # Create PPO model
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=config.sub_lr,
        gamma=config.sub_gamma,
        clip_range=config.sub_clip,
        ent_coef=config.sub_ent_coef,
        batch_size=config.batch_size,
        n_epochs=config.n_epochs,
        verbose=1,
        tensorboard_log=config.log_dir,
    )

    # Train
    callback = BattleCallback()
    model.learn(
        total_timesteps=total_timesteps,
        callback=callback,
        tb_log_name="pretrain_battle",
    )

    # Save model
    model_path = Path(config.model_dir)
    model_path.mkdir(parents=True, exist_ok=True)
    save_path = model_path / "battle_policy"
    model.save(str(save_path))
    print(f"Battle policy saved to {save_path}")

    env.close()
