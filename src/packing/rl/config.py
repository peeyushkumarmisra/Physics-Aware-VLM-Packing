"""
config.py
What:  Typed settings of the PPO trainer, read from the tunable.rl.ppo block of params.yaml.
Core:  PpoParams (checks its own values)
Shell: load_ppo_params
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

from packing.schema import Source


# TYPED
@dataclass(frozen=True)
class PpoParams:
    """Every number the trainer uses. The task only adds its environment and reward."""

    hidden_sizes: tuple[int, ...]
    init_log_std: float
    min_log_std: float
    max_log_std: float
    obs_clip: float
    num_envs: int
    steps_per_env: int
    epochs: int
    minibatches: int
    learning_rate: float
    gamma: float
    gae_lambda: float
    clip_range: float
    value_coef: float
    entropy_coef: float
    max_grad_norm: float
    target_kl: float
    total_steps: int
    save_every_updates: int
    # episodes in the moving averages that pick best.pt
    average_episodes: int
    # evaluation uses seeds below this number, training seeds start here
    first_train_seed: int
    # weights of the network and order of the minibatches
    network_seed: int

    def __post_init__(self) -> None:
        # CONTRACT
        counts = (self.num_envs, self.steps_per_env, self.epochs, self.minibatches)
        if min(*counts, *self.hidden_sizes, self.save_every_updates, self.average_episodes) < 1:
            raise ValueError("all PPO counts must be at least 1")
        if self.num_envs * self.steps_per_env < self.minibatches:
            raise ValueError("fewer samples than minibatches")
        if not (0 < self.gamma < 1 and 0 < self.gae_lambda <= 1 and 0 < self.clip_range < 1):
            raise ValueError("gamma, gae_lambda and clip_range must be in (0, 1)")
        if not self.min_log_std <= self.init_log_std <= self.max_log_std:
            raise ValueError("init_log_std must lie between min_log_std and max_log_std")


def load_ppo_params(path: str | Path) -> PpoParams:
    """
    Purpose:    Trainer settings from the same file as every other number.
    Input:      path to params.yaml.
    Output:     PpoParams, validated.
    Complexity: O(file size) time and memory.
    Hazards:    KeyError or TypeError on missing or unknown keys, ValueError on bad values.
    """
    raw = dict(yaml.safe_load(Path(path).read_text(encoding="utf-8"))["tunable"]["rl"]["ppo"])
    Source(raw.pop("source"))
    raw["hidden_sizes"] = tuple(raw["hidden_sizes"])
    return PpoParams(**raw)
