"""
grasp_params.py
What:  Typed settings of the grasp training task: action size, episode length and reward.
Core:  GraspEnvParams
Shell: load_grasp_env_params
Note:  No torch here, because every environment process loads this file.
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

from packing.sim.params import read_block


# TYPED
@dataclass(frozen=True)
class GraspEnvParams:
    policy_dt_s: float
    max_correction_m_per_s: float
    max_grip_change: float
    max_neighbors: int
    max_steps: int
    place_tolerance_m: float
    rest_speed_m_per_s: float
    reward_grasp: float
    reward_success: float
    accuracy_scale_m: float
    reward_accuracy: float
    penalty_rupture: float
    penalty_failure: float
    penalty_step: float
    penalty_load: float
    penalty_warning: float
    penalty_action: float

    def __post_init__(self) -> None:
        """
        Purpose:    Rejects settings that would break the training task.
        Input:      None; reads the fields.
        Output:     None.
        Complexity: O(1) time, O(1) memory.
        Hazards:    ValueError if policy_dt_s, max_steps or accuracy_scale_m is not positive, or if
                    max_grip_change is outside [0, 1).
        """
        # CONTRACT
        if min(self.policy_dt_s, self.max_steps, self.accuracy_scale_m) <= 0:
            raise ValueError("policy_dt_s, max_steps and accuracy_scale_m must be positive")
        if not 0 <= self.max_grip_change < 1:
            raise ValueError("max_grip_change must be in [0, 1), or the policy could let go")


def load_grasp_env_params(path: str | Path) -> GraspEnvParams:
    """
    Purpose:    The same action scaling for training, evaluation and packing.
    Input:      path to params.yaml.
    Output:     GraspEnvParams, validated.
    Complexity: O(file size) time and memory.
    Hazards:    KeyError or TypeError on missing or unknown keys, ValueError on bad values.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return read_block(raw["tunable"]["rl"]["grasp_env"], GraspEnvParams)
