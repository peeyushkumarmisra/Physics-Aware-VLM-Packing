"""
ppo.py
What:  Proximal Policy Optimization: collects steps, improves the networks, saves checkpoints.
Core:  compute_gae, ppo_loss
Shell: collect, update, save_checkpoint, load_checkpoint, train
"""

import csv
import os
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from packing.rl.config import PpoParams
from packing.rl.env import VecEnv
from packing.rl.network import ActorCritic

ADVANTAGE_EPS = 1e-8
LATEST, BEST, LOG = "latest.pt", "best.pt", "log.csv"


@dataclass
class Rollout:
    """Samples of one update. Tensors have the shape (samples, ...) and live on the device."""

    obs: torch.Tensor
    critic_obs: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    last_value: np.ndarray,
    done: np.ndarray,
    gamma: float,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Purpose:    Credits each action with what followed, trading noise against bias.
    Input:      rewards, values, done, all (t, n). last_value (n,) after the last step.
                done marks any episode end. gamma, lam in (0, 1].
    Output:     advantages and returns, both (t, n) float32.
    Complexity: O(t * n) time and memory.
    Hazards:    On a time limit the caller must first add gamma * value of the cut state to the
                reward, or the policy learns that the clock is dangerous.
    """
    # CONTRACT
    if not rewards.shape == values.shape == done.shape:
        raise ValueError("rewards, values and done need the same shape")
    advantages = np.zeros_like(rewards, dtype=np.float32)
    running = np.zeros_like(last_value, dtype=np.float32)
    next_value = last_value
    for t in reversed(range(len(rewards))):
        alive = 1.0 - done[t]
        delta = rewards[t] + gamma * next_value * alive - values[t]
        running = delta + gamma * lam * alive * running
        advantages[t] = running
        next_value = values[t]
    return advantages, advantages + values


def ppo_loss(
    network: ActorCritic, batch: Rollout, params: PpoParams
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Purpose:    Improves the policy, but stops paying for steps too far from the old one.
    Input:      network. batch, one minibatch. params.
    Output:     Scalar loss and scalar approximate KL divergence to the old policy.
    Complexity: O(samples * weights) time.
    Hazards:    A minibatch of one sample gives no advantage spread; config avoids it.
    """
    log_probs, entropy, values = network.evaluate(batch.obs, batch.critic_obs, batch.actions)
    log_ratio = log_probs - batch.log_probs
    ratio = log_ratio.exp()
    adv = batch.advantages
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + ADVANTAGE_EPS)
    clipped = ratio.clamp(1 - params.clip_range, 1 + params.clip_range)
    policy_loss = -torch.min(ratio * adv, clipped * adv).mean()
    value_loss = nn.functional.mse_loss(values, batch.returns)
    loss = policy_loss + params.value_coef * value_loss - params.entropy_coef * entropy.mean()
    kl = ((ratio - 1) - log_ratio).mean().detach()
    return loss, kl


class Collector:
    """Keeps the current observations between rollouts, so episodes may span updates."""

    def __init__(self, envs: VecEnv, device: torch.device) -> None:
        """
        Purpose:    Takes over the first observations, which VecEnv has already made.
        Input:      envs, running. device the networks are on.
        Output:     None.
        Complexity: O(1) time, O(1) memory.
        Hazards:    Use one Collector per VecEnv; a second one would start from stale observations.
        """
        self._envs, self._device = envs, device
        self._obs, self._critic_obs = envs.first_obs, envs.first_critic_obs

    def _tensor(self, array: np.ndarray) -> torch.Tensor:
        """
        Purpose:    Moves simulator output to where the networks are.
        Input:      array of any shape.
        Output:     float32 tensor of the same shape on the device.
        Complexity: O(array size) time and memory.
        Hazards:    On the CPU a float32 array shares its memory with the tensor.
        """
        return torch.as_tensor(array, dtype=torch.float32, device=self._device)

    @torch.no_grad()
    def collect(
        self, network: ActorCritic, params: PpoParams
    ) -> tuple[Rollout, list[dict[str, float]]]:
        """
        Purpose:    Fresh experience from the current policy.
        Input:      network. params.
        Output:     Rollout with steps_per_env * num_envs samples, and the finished episodes.
        Complexity: O(steps * envs) time and memory. Simulation dominates, not the GPU.
        Hazards:    RuntimeError if an environment fails.
        """
        obs, critic_obs, actions, log_probs = [], [], [], []
        rewards, values, done, finished = [], [], [], []
        for _ in range(params.steps_per_env):
            obs_t, critic_t = self._tensor(self._obs), self._tensor(self._critic_obs)
            dist = network.distribution(obs_t)
            action = dist.sample()
            step = self._envs.step(action.clamp(-1, 1).cpu().numpy())
            reward = step.reward
            if step.truncated.any():
                cut = step.truncated & ~step.terminated
                final = network.value(self._tensor(step.final_critic_obs)).cpu().numpy()
                reward = reward + params.gamma * final * cut
            obs.append(obs_t)
            critic_obs.append(critic_t)
            actions.append(action)
            log_probs.append(dist.log_prob(action).sum(-1))
            values.append(network.value(critic_t).cpu().numpy())
            rewards.append(reward)
            done.append((step.terminated | step.truncated).astype(np.float32))
            finished += step.finished
            self._obs, self._critic_obs = step.obs, step.critic_obs
        last_value = network.value(self._tensor(self._critic_obs)).cpu().numpy()
        advantages, returns = compute_gae(
            np.stack(rewards),
            np.stack(values),
            last_value,
            np.stack(done),
            params.gamma,
            params.gae_lambda,
        )
        rollout = Rollout(
            obs=torch.cat(obs),
            critic_obs=torch.cat(critic_obs),
            actions=torch.cat(actions),
            log_probs=torch.cat(log_probs),
            advantages=self._tensor(advantages).flatten(),
            returns=self._tensor(returns).flatten(),
        )
        # NEGATIVE SPACE
        assert torch.isfinite(rollout.returns).all(), "the simulator returned NaN rewards"
        return rollout, finished


def update(
    network: ActorCritic, optimizer: torch.optim.Optimizer, rollout: Rollout, params: PpoParams
) -> dict[str, float]:
    """
    Purpose:    Several passes over one rollout; stops early once the policy moved far enough.
    Input:      network. optimizer. rollout. params.
    Output:     Mean loss, last KL divergence and mean standard deviation, for the log.
    Complexity: O(epochs * samples * weights) time.
    Hazards:    RuntimeError if the loss is not finite; the last checkpoint is still good.
    """
    samples = rollout.obs.shape[0]
    losses, kl = [], torch.tensor(0.0)
    for _ in range(params.epochs):
        for index in torch.randperm(samples, device=rollout.obs.device).chunk(params.minibatches):
            batch = Rollout(**{k: v[index] for k, v in vars(rollout).items()})
            loss, kl = ppo_loss(network, batch, params)
            if not torch.isfinite(loss):
                raise RuntimeError("PPO loss is not finite")
            if kl > params.target_kl:
                break
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), params.max_grad_norm)
            optimizer.step()
            losses.append(loss.item())
        if kl > params.target_kl:
            break
    return {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "kl": float(kl),
        "action_std": float(network.log_std.exp().mean()),
    }


def build_network(sizes: tuple[int, int, int], params: PpoParams) -> ActorCritic:
    """
    Purpose:    One place that turns settings into networks, for training and for loading.
    Input:      sizes as (obs_dim, critic_dim, act_dim). params.
    Output:     ActorCritic on the CPU.
    Complexity: O(weights) time and memory.
    Hazards:    None.
    """
    log_std = (params.min_log_std, params.init_log_std, params.max_log_std)
    return ActorCritic(*sizes, params.hidden_sizes, params.obs_clip, log_std)


def save_checkpoint(path: Path, state: dict) -> None:
    """
    Purpose:    Lets training continue after a stop, and hands the policy to the executor.
    Input:      path of the .pt file. state, plain values and tensors only.
    Output:     None.
    Complexity: O(weights) time.
    Hazards:    Writes beside the target first, so a crash never leaves half a file.
    """
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def load_checkpoint(path: str | Path, device: str = "cpu") -> dict:
    """
    Purpose:    Counterpart of save_checkpoint().
    Input:      path of the .pt file. device for the tensors.
    Output:     The saved dict, with "ppo" as PpoParams.
    Complexity: O(weights) time and memory.
    Hazards:    FileNotFoundError. weights_only blocks code hidden in a foreign file.
    """
    state = torch.load(path, map_location=device, weights_only=True)
    raw = dict(state["ppo"])
    raw["hidden_sizes"] = tuple(raw["hidden_sizes"])
    return {**state, "ppo": PpoParams(**raw)}


def train(
    task: str,
    env_target: str,
    params_path: str,
    params: PpoParams,
    run_dir: Path,
    device_name: str,
    resume: bool = False,
) -> Path:
    """
    Purpose:    The whole training run of one policy.
    Input:      task, name stored in the checkpoint. env_target, "module:function" that builds
                the environment. params_path to params.yaml. params. run_dir for log.csv,
                latest.pt and best.pt. device_name, "cuda" or "cpu". resume from latest.pt.
    Output:     Path of best.pt: highest average success, then highest average return.
    Complexity: O(total_steps) simulation steps.
    Hazards:    ValueError if a checkpoint does not fit the task, or if run_dir already holds a
                run and resume is off. Ctrl+C loses at most save_every_updates updates.
                A resumed run moves its first seed up by the steps done, to get new episodes.
    """
    latest, best, log_path = run_dir / LATEST, run_dir / BEST, run_dir / LOG
    # CONTRACT
    if resume and not latest.exists():
        raise ValueError(f"nothing to resume in {run_dir}")
    if not resume and log_path.exists():
        raise ValueError(f"{run_dir} already holds a run; use another name or resume it")
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(params.network_seed)
    device = torch.device(device_name)
    saved = load_checkpoint(latest, device_name) if resume else None
    steps, updates, best_score = 0, 0, (-1.0, -float("inf"))
    if saved:
        steps, updates, best_score = saved["steps"], saved["updates"], tuple(saved["best_score"])
    first_seed = params.first_train_seed + steps
    recent: deque[dict[str, float]] = deque(maxlen=params.average_episodes)
    with VecEnv(env_target, params_path, params.num_envs, first_seed) as envs:
        sizes = (envs.obs_dim, envs.critic_dim, envs.act_dim)
        if saved and (saved["task"], tuple(saved["sizes"])) != (task, sizes):
            raise ValueError(f"{latest} was trained for {saved['task']} {saved['sizes']}")
        network = build_network(sizes, params).to(device)
        optimizer = torch.optim.Adam(network.parameters(), lr=params.learning_rate)
        if saved:
            network.load_state_dict(saved["network"])
            optimizer.load_state_dict(saved["optimizer"])
        collector = Collector(envs, device)
        with log_path.open("a", newline="", encoding="utf-8") as log_file:
            writer = csv.writer(log_file)
            while steps < params.total_steps:
                rollout, finished = collector.collect(network, params)
                stats = update(network, optimizer, rollout, params)
                network.obs_norm.update(rollout.obs)
                network.critic_norm.update(rollout.critic_obs)
                steps, updates = steps + rollout.obs.shape[0], updates + 1
                recent.extend(finished)
                success = float(np.mean([e["success"] for e in recent])) if recent else 0.0
                mean_return = float(np.mean([e["return"] for e in recent])) if recent else 0.0
                row = {
                    "steps": steps,
                    "episodes": len(finished),
                    "success": success,
                    "return": mean_return,
                    **stats,
                }
                if log_file.tell() == 0:
                    writer.writerow(row)
                writer.writerow(row.values())
                log_file.flush()
                print("  ".join(f"{k} {v:.4g}" for k, v in row.items()))
                is_best = len(recent) == recent.maxlen and (success, mean_return) > best_score
                if is_best:
                    best_score = (success, mean_return)
                last = steps >= params.total_steps
                if is_best or last or updates % params.save_every_updates == 0:
                    state = {
                        "task": task,
                        "sizes": list(sizes),
                        "ppo": {**asdict(params), "hidden_sizes": list(params.hidden_sizes)},
                        "network": network.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "steps": steps,
                        "updates": updates,
                        "best_score": list(best_score),
                    }
                    save_checkpoint(latest, state)
                    if is_best:
                        save_checkpoint(best, state)
    return best
