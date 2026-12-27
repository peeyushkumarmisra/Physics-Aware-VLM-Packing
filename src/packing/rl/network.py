"""
network.py
What:  The neural networks: a small actor for the robot and a separate critic for training.
Core:  mlp, ActorCritic.act_mean, ActorCritic.evaluate, ActorCritic.value
Shell: RunningNorm.update (changes the stored mean and variance)
Note:  ACTOR_OUTPUT_GAIN is almost zero, so an untrained actor adds almost nothing to the
       scripted controller.
"""

import math
from collections.abc import Sequence

import torch
from torch import nn
from torch.distributions import Normal

HIDDEN_GAIN = math.sqrt(2)
ACTOR_OUTPUT_GAIN = 0.01
CRITIC_OUTPUT_GAIN = 1.0
VARIANCE_FLOOR = 1e-6


def mlp(sizes: Sequence[int], output_gain: float) -> nn.Sequential:
    """
    Purpose:    Body of both networks. ELU keeps gradients alive for negative inputs.
    Input:      sizes, layer widths from input to output. output_gain of the last layer.
    Output:     nn.Sequential, orthogonal weights and zero biases.
    Complexity: O(sum of neighbouring width products) memory and time per sample.
    Hazards:    Needs at least an input and an output size.
    """
    layers: list[nn.Module] = []
    last = len(sizes) - 1
    for i in range(1, len(sizes)):
        linear = nn.Linear(sizes[i - 1], sizes[i])
        nn.init.orthogonal_(linear.weight, output_gain if i == last else HIDDEN_GAIN)
        nn.init.zeros_(linear.bias)
        layers += [linear] if i == last else [linear, nn.ELU()]
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    """Scales newtons, metres and flags to one range. Saved with the weights."""

    def __init__(self, size: int, clip: float) -> None:
        """
        Purpose:    Starts with mean 0 and variance 1, so inputs pass almost unchanged at first.
        Input:      size, number of inputs. clip, largest absolute value after scaling.
        Output:     None.
        Complexity: O(size) time and memory.
        Hazards:    mean, var and count are buffers: saved with the weights, but not trained.
        """
        super().__init__()
        self._clip = clip
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("var", torch.ones(size))
        self.register_buffer("count", torch.tensor(0.0))

    @torch.no_grad()
    def update(self, batch: torch.Tensor) -> None:
        """
        Purpose:    Learns mean and variance from the data the policy really meets.
        Input:      batch (n, size) float32.
        Output:     None.
        Complexity: O(n * size) time, O(size) memory.
        Hazards:    Call it between updates only; inside one it would change old log-probs.
        """
        n = batch.shape[0]
        total = self.count + n
        delta = batch.mean(0) - self.mean
        spread = self.var * self.count + batch.var(0, unbiased=False) * n
        self.var.copy_((spread + delta**2 * self.count * n / total) / total)
        self.mean.add_(delta * n / total)
        self.count.copy_(total)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Purpose:    Gives the networks inputs of similar size, whatever their unit.
        Input:      x (n, size) float32.
        Output:     (n, size) float32, scaled and clipped to [-clip, clip].
        Complexity: O(n * size) time and memory.
        Hazards:    Does not learn; only update() changes mean and variance.
        """
        scaled = (x - self.mean) / torch.sqrt(self.var + VARIANCE_FLOOR)
        return scaled.clamp(-self._clip, self._clip)


class ActorCritic(nn.Module):
    """
    Gaussian policy plus value function. The critic also gets simulator truth such as real contact
    loads. That makes learning easier and stays fair, because only the actor runs on the robot.
    """

    def __init__(
        self,
        obs_dim: int,
        critic_dim: int,
        act_dim: int,
        hidden_sizes: Sequence[int],
        obs_clip: float,
        log_std_range: tuple[float, float, float],
    ) -> None:
        """
        Purpose:    Builds both networks.
        Input:      obs_dim, critic_dim, act_dim. hidden_sizes of both bodies. obs_clip after
                    scaling. log_std_range as (minimum, start, maximum).
        Output:     None.
        Complexity: O(hidden^2) memory; two layers of 256 are far below 1 MB of weights each.
        Hazards:    Sizes must match the environment that is used later.
        """
        super().__init__()
        self._min_log_std, start, self._max_log_std = log_std_range
        self.obs_norm = RunningNorm(obs_dim, obs_clip)
        self.critic_norm = RunningNorm(critic_dim, obs_clip)
        self.actor = mlp((obs_dim, *hidden_sizes, act_dim), ACTOR_OUTPUT_GAIN)
        self.critic = mlp((critic_dim, *hidden_sizes, 1), CRITIC_OUTPUT_GAIN)
        self.log_std = nn.Parameter(torch.full((act_dim,), start))

    def act_mean(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Purpose:    The action without exploration noise, used for evaluation and packing.
        Input:      obs (n, obs_dim) float32.
        Output:     (n, act_dim) float32, not yet clipped to [-1, 1].
        Complexity: O(n * weights) time.
        Hazards:    Clip it before use.
        """
        return self.actor(self.obs_norm(obs))

    def distribution(self, obs: torch.Tensor) -> Normal:
        """
        Purpose:    Action distribution for exploring and for the PPO ratio.
        Input:      obs (n, obs_dim) float32.
        Output:     Normal with batch shape (n, act_dim).
        Complexity: O(n * weights) time.
        Hazards:    Samples can leave [-1, 1]. Store the raw sample and clip only a copy.
        """
        mean = self.act_mean(obs)
        std = self.log_std.clamp(self._min_log_std, self._max_log_std).exp()
        return Normal(mean, std.expand_as(mean))

    def value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        """
        Purpose:    Expected return, the yardstick for how good an action was.
        Input:      critic_obs (n, critic_dim) float32.
        Output:     (n,) float32.
        Complexity: O(n * weights) time.
        Hazards:    None.
        """
        return self.critic(self.critic_norm(critic_obs)).squeeze(-1)

    def evaluate(
        self, obs: torch.Tensor, critic_obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Purpose:    Everything the PPO loss needs for one minibatch.
        Input:      obs (n, obs_dim), critic_obs (n, critic_dim), actions (n, act_dim).
        Output:     log-prob, entropy and value, each (n,) float32.
        Complexity: O(n * weights) time.
        Hazards:    actions must be the raw samples, not the clipped ones.
        """
        dist = self.distribution(obs)
        return dist.log_prob(actions).sum(-1), dist.entropy().sum(-1), self.value(critic_obs)
