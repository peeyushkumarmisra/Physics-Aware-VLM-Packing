"""
policy.py
What:  Loads a trained actor and runs it as a plain function on NumPy arrays.
Core:  Policy.__call__
Shell: load_policy
"""

from pathlib import Path

import numpy as np
import torch

from packing.rl.network import ActorCritic
from packing.rl.ppo import build_network, load_checkpoint


class Policy:
    """Trained actor without exploration noise. Runs on the CPU; one sample gains no GPU speed."""

    def __init__(self, network: ActorCritic, obs_dim: int) -> None:
        """
        Purpose:    Freezes a trained network for use outside training.
        Input:      network with its weights loaded. obs_dim it was built for.
        Output:     None.
        Complexity: O(layers) time, O(1) memory.
        Hazards:    Switches the given network itself to eval mode; it makes no copy.
        """
        self._network, self._obs_dim = network.eval(), obs_dim

    @torch.no_grad()
    def __call__(self, obs: np.ndarray) -> np.ndarray:
        """
        Purpose:    One decision of the frozen policy.
        Input:      obs (obs_dim,) float32.
        Output:     (act_dim,) float32 in [-1, 1].
        Complexity: O(weights) time.
        Hazards:    ValueError on a wrong size, for example a policy of another task.
        """
        # CONTRACT
        if obs.shape != (self._obs_dim,):
            raise ValueError(f"policy expects ({self._obs_dim},), got {obs.shape}")
        mean = self._network.act_mean(torch.as_tensor(obs, dtype=torch.float32)[None])
        return mean[0].clamp(-1, 1).numpy()


def load_policy(path: str | Path, task: str) -> Policy:
    """
    Purpose:    Hands a frozen checkpoint to an executor or to the evaluation.
    Input:      path to best.pt. task it must have been trained for.
    Output:     Policy.
    Complexity: O(weights) time and memory.
    Hazards:    ValueError if the checkpoint belongs to another task.
    """
    state = load_checkpoint(path)
    # CONTRACT
    if state["task"] != task:
        raise ValueError(f"{path} is a {state['task']!r} policy, not {task!r}")
    network = build_network(tuple(state["sizes"]), state["ppo"])
    network.load_state_dict(state["network"])
    return Policy(network, state["sizes"][0])
