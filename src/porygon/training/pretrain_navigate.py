"""Phase 2: Pretrain navigation sub-policy.

Loads save states at various locations, assigns random reachable targets,
and trains PPO with potential-based reward shaping.
Target: >80% success reaching adjacent maps.
"""

from __future__ import annotations

from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv

from porygon.config import PorygonConfig
from porygon.env.option_envs import NavigateOptionEnv
from porygon.training.callbacks import NavigateCallback


def make_navigate_env(
    config: PorygonConfig,
    rank: int,
    seed: int,
    state_files: list[str],
    target_maps: list[int],
) -> callable:
    """Factory for NavigateOptionEnv instances."""
    def _init():
        env = NavigateOptionEnv(
            config=config,
            state_files=state_files,
            target_maps=target_maps,
        )
        env.reset(seed=seed + rank)
        return env
    return _init


def run(
    rom_path: str = "pokemon_red.gb",
    total_timesteps: int = 1_000_000,
    n_envs: int = 8,
    state_dir: str = "states",
) -> None:
    """Run navigation pretraining."""
    config = PorygonConfig(rom_path=rom_path, state_dir=state_dir)

    # Discover navigation save states
    state_path = Path(state_dir)
    state_files = [f.name for f in state_path.glob("nav_*.state")] if state_path.exists() else []

    if not state_files:
        print("No navigation save states found in", state_dir)
        print("Create them with: python -m scripts.create_nav_states")
        return

    print(f"Found {len(state_files)} navigation states: {state_files}")

    # Maps relevant for first 2 badges
    target_maps = [0, 1, 2, 3, 12, 13, 14, 15, 51]

    # Create vectorized environment
    env = SubprocVecEnv([
        make_navigate_env(config, rank=i, seed=42, state_files=state_files, target_maps=target_maps)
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
    callback = NavigateCallback()
    model.learn(
        total_timesteps=total_timesteps,
        callback=callback,
        tb_log_name="pretrain_navigate",
    )

    # Save model
    model_path = Path(config.model_dir)
    model_path.mkdir(parents=True, exist_ok=True)
    save_path = model_path / "navigate_policy"
    model.save(str(save_path))
    print(f"Navigate policy saved to {save_path}")

    env.close()
