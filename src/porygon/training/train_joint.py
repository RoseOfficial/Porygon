"""Phase 4: Joint fine-tuning of meta-controller and sub-policies.

Unfreezes sub-policies at reduced learning rate for end-to-end training.
Optional phase - monitors for catastrophic forgetting.
"""

from __future__ import annotations

from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv

from porygon.config import PorygonConfig
from porygon.env.hierarchical_env import HierarchicalEnv
from porygon.training.callbacks import MetaCallback


def run(
    rom_path: str = "pokemon_red.gb",
    total_timesteps: int = 5_000_000,
    meta_model_path: str = "models/meta_controller",
) -> None:
    """Run joint fine-tuning."""
    config = PorygonConfig(rom_path=rom_path)

    # Load all models
    meta_model = PPO.load(meta_model_path)
    print(f"Loaded meta-controller from {meta_model_path}")

    # Load sub-policies
    battle_policy = None
    battle_path = Path(config.model_dir) / "battle_policy"
    if Path(str(battle_path) + ".zip").exists():
        battle_policy = PPO.load(str(battle_path))
        print(f"Loaded battle policy from {battle_path}")

    navigate_policy = None
    nav_path = Path(config.model_dir) / "navigate_policy"
    if Path(str(nav_path) + ".zip").exists():
        navigate_policy = PPO.load(str(nav_path))
        print(f"Loaded navigate policy from {nav_path}")

    # Create environment
    n_envs = config.n_envs
    env = SubprocVecEnv([
        _make_env(config, i, 42, battle_policy, navigate_policy)
        for i in range(n_envs)
    ])

    # Set reduced learning rate for fine-tuning (1/10th)
    meta_model.set_env(env)
    meta_model.learning_rate = config.meta_lr / 10

    # Train
    callback = MetaCallback()
    meta_model.learn(
        total_timesteps=total_timesteps,
        callback=callback,
        tb_log_name="train_joint",
    )

    # Save
    model_path = Path(config.model_dir)
    save_path = model_path / "meta_controller_joint"
    meta_model.save(str(save_path))
    print(f"Joint-trained model saved to {save_path}")

    env.close()


def _make_env(config, rank, seed, battle_policy, navigate_policy):
    def _init():
        env = HierarchicalEnv(
            config=config,
            battle_policy=battle_policy,
            navigate_policy=navigate_policy,
        )
        env.reset(seed=seed + rank)
        return env
    return _init
