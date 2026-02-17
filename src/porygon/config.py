"""Porygon configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class PorygonConfig:
    """Top-level configuration for Porygon training and evaluation."""

    # Emulator
    rom_path: str = "pokemon_red.gb"
    init_state: str = "has_pokedex_nballs.state"
    action_freq: int = 24  # frames per action (24 frames ~= 0.4s game time)
    press_frames: int = 8  # frames to hold button

    # Environment
    n_envs: int = 8
    max_steps: int = 163_840  # ~109 min game time per episode

    # Meta-controller
    meta_gamma: float = 0.995
    meta_lr: float = 1e-4
    meta_clip: float = 0.2
    meta_ent_coef: float = 0.01
    preempt_interval: int = 100  # check option termination every N base steps

    # Sub-policies
    sub_gamma: float = 0.995
    sub_lr: float = 3e-4
    sub_clip: float = 0.2
    sub_ent_coef: float = 0.01

    # Option timeouts (base env steps)
    navigate_timeout: int = 2_000
    battle_timeout: int = 500
    heal_timeout: int = 3_000
    interact_timeout: int = 200
    explore_timeout: int = 1_000
    gym_timeout: int = 5_000

    # Navigation
    explore_map_shape: tuple[int, int] = (48, 48)
    global_map_shape: tuple[int, int] = (444, 436)

    # Training
    batch_size: int = 64
    n_epochs: int = 10
    total_timesteps_battle: int = 500_000
    total_timesteps_navigate: int = 1_000_000
    total_timesteps_meta: int = 10_000_000
    total_timesteps_joint: int = 5_000_000

    # Visualization
    enable_streaming: bool = False
    stream_username: str = "Porygon"
    stream_url: str = "wss://transdimensional.xyz/broadcast"

    # Paths
    log_dir: str = "runs"
    model_dir: str = "models"
    state_dir: str = "states"

    def log_path(self) -> Path:
        return Path(self.log_dir)

    def model_path(self) -> Path:
        return Path(self.model_dir)

    def state_path(self) -> Path:
        return Path(self.state_dir)
