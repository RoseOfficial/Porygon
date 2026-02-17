"""Phase 3: Train meta-controller with frozen pretrained sub-policies.

The meta-controller learns when to use each option to progress
through the game. Sub-policies are loaded from pretrained models
and kept frozen.
"""

from __future__ import annotations

from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv

from porygon.config import PorygonConfig
from porygon.env.hierarchical_env import HierarchicalEnv
from porygon.training.callbacks import MetaCallback


def make_hierarchical_env(
    config: PorygonConfig,
    rank: int,
    seed: int,
    battle_policy: PPO | None = None,
    navigate_policy: PPO | None = None,
) -> callable:
    """Factory for HierarchicalEnv instances."""
    def _init():
        env = HierarchicalEnv(
            config=config,
            battle_policy=battle_policy,
            navigate_policy=navigate_policy,
        )
        env.reset(seed=seed + rank)
        return env
    return _init


def run(
    rom_path: str = "pokemon_red.gb",
    total_timesteps: int = 10_000_000,
    n_envs: int = 8,
    battle_model_path: str = "models/battle_policy",
    navigate_model_path: str = "models/navigate_policy",
) -> None:
    """Run meta-controller training."""
    config = PorygonConfig(rom_path=rom_path)

    # Load pretrained sub-policies
    battle_policy = None
    if Path(battle_model_path + ".zip").exists():
        battle_policy = PPO.load(battle_model_path)
        print(f"Loaded battle policy from {battle_model_path}")
    else:
        print(f"Warning: battle policy not found at {battle_model_path}")

    navigate_policy = None
    if Path(navigate_model_path + ".zip").exists():
        navigate_policy = PPO.load(navigate_model_path)
        print(f"Loaded navigate policy from {navigate_model_path}")
    else:
        print(f"Warning: navigate policy not found at {navigate_model_path}")

    # Create vectorized environment
    env = SubprocVecEnv([
        make_hierarchical_env(
            config, rank=i, seed=42,
            battle_policy=battle_policy,
            navigate_policy=navigate_policy,
        )
        for i in range(n_envs)
    ])

    # Create PPO model for meta-controller
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=config.meta_lr,
        gamma=config.meta_gamma,
        clip_range=config.meta_clip,
        ent_coef=config.meta_ent_coef,
        batch_size=config.batch_size,
        n_epochs=config.n_epochs,
        verbose=1,
        tensorboard_log=config.log_dir,
    )

    # Train
    callback = MetaCallback()
    model.learn(
        total_timesteps=total_timesteps,
        callback=callback,
        tb_log_name="train_meta",
    )

    # Save model
    model_path = Path(config.model_dir)
    model_path.mkdir(parents=True, exist_ok=True)
    save_path = model_path / "meta_controller"
    model.save(str(save_path))
    print(f"Meta-controller saved to {save_path}")

    env.close()
