"""SB3 callbacks for training monitoring and logging."""

from __future__ import annotations

from stable_baselines3.common.callbacks import BaseCallback


class PorygonCallback(BaseCallback):
    """Custom callback for logging Porygon-specific metrics."""

    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose)
        self._episode_rewards: list[float] = []
        self._episode_lengths: list[int] = []

    def _on_step(self) -> bool:
        # Log per-environment info
        for i, info in enumerate(self.locals.get("infos", [])):
            if "episode" in info:
                ep_reward = info["episode"]["r"]
                ep_length = info["episode"]["l"]
                self._episode_rewards.append(ep_reward)
                self._episode_lengths.append(ep_length)
                self.logger.record("rollout/ep_reward", ep_reward)
                self.logger.record("rollout/ep_length", ep_length)

            # Option-specific metrics
            if "reached_target" in info:
                self.logger.record("navigate/reached_target", float(info["reached_target"]))
            if "player_hp_frac" in info:
                self.logger.record("battle/player_hp_frac", info["player_hp_frac"])
            if "enemy_hp_frac" in info:
                self.logger.record("battle/enemy_hp_frac", info["enemy_hp_frac"])

        return True

    def _on_rollout_end(self) -> None:
        if self._episode_rewards:
            avg_reward = sum(self._episode_rewards[-100:]) / len(self._episode_rewards[-100:])
            self.logger.record("rollout/avg_reward_100", avg_reward)


class BattleCallback(PorygonCallback):
    """Callback specific to battle pretraining."""

    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose)
        self._wins = 0
        self._total = 0

    def _on_step(self) -> bool:
        super()._on_step()
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self._total += 1
                if info.get("enemy_hp_frac", 1.0) <= 0:
                    self._wins += 1
                if self._total > 0:
                    self.logger.record("battle/win_rate", self._wins / self._total)
        return True


class NavigateCallback(PorygonCallback):
    """Callback specific to navigation pretraining."""

    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose)
        self._successes = 0
        self._total = 0

    def _on_step(self) -> bool:
        super()._on_step()
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self._total += 1
                if info.get("reached_target", False):
                    self._successes += 1
                if self._total > 0:
                    self.logger.record("navigate/success_rate", self._successes / self._total)
        return True


class MetaCallback(PorygonCallback):
    """Callback for meta-controller training."""

    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose)

    def _on_step(self) -> bool:
        super()._on_step()
        for info in self.locals.get("infos", []):
            if "badges" in info:
                self.logger.record("progress/badges", info["badges"])
            if "milestone" in info:
                self.logger.record_mean("progress/milestone_idx", info.get("milestone_idx", 0))
            if "option_selection" in info:
                for opt_name, count in info["option_selection"].items():
                    self.logger.record(f"options/count_{opt_name}", count)
            if "unique_coords" in info:
                self.logger.record("explore/unique_coords", info["unique_coords"])
            if "max_level" in info:
                self.logger.record("party/max_level", info["max_level"])
        return True
