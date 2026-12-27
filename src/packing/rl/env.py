"""
env.py
What:  The interface a training task implements, and a pool that runs many copies of it.
Core:  none
Shell: load_factory, VecEnv (one operating system process per environment)
Note:  Never import torch here. Every worker loads this file, and torch in each would fill the RAM.
"""

import multiprocessing as mp
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import import_module
from typing import NamedTuple, Protocol

import numpy as np

SINGLE_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
JOIN_TIMEOUT_S = 5.0


class Transition(NamedTuple):
    """
    Result of one action.
    obs:        (obs_dim,) float32, only what a real robot could measure.
    critic_obs: (critic_dim,) float32, may also hold simulator truth; the policy never sees it.
    terminated: the task ended: success, rupture or drop.
    truncated:  the time limit cut the episode.
    info:       numbers for the log; on the last step it must hold "success" as 0.0 or 1.0.
    """

    obs: np.ndarray
    critic_obs: np.ndarray
    reward: float
    terminated: bool
    truncated: bool
    info: Mapping[str, float]


# TYPED
class Env(Protocol):
    """One training task. Actions lie in [-1, 1]; the environment scales them."""

    obs_dim: int
    critic_dim: int
    act_dim: int

    def reset(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Purpose:    Starts one episode.
        Input:      seed. The same seed must give the same episode.
        Output:     obs (obs_dim,) and critic_obs (critic_dim,), float32.
        Complexity: Depends on the task.
        Hazards:    All randomness must come from the seed, or evaluation is not repeatable.
        """
        ...

    def step(self, action: np.ndarray) -> Transition:
        """
        Purpose:    Runs the simulation for one policy step.
        Input:      action (act_dim,) float32 in [-1, 1].
        Output:     Transition.
        Complexity: Depends on the task.
        Hazards:    Calling it after the episode ended is undefined; call reset() first.
        """
        ...


@dataclass
class VecStep:
    """
    One step of all n environments, stacked along the first axis.
    obs, critic_obs:  what to act on next; already from the new episode where one ended.
    final_critic_obs: last critic observation of the old episode, needed where the time limit
                      struck.
    finished:         info of every episode that ended in this step, plus its "return" and
                      "length".
    """

    obs: np.ndarray
    critic_obs: np.ndarray
    reward: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    final_critic_obs: np.ndarray
    finished: list[dict[str, float]] = field(default_factory=list)


def load_factory(target: str):
    """
    Purpose:    Lets each task name its environment as text, which any process can load.
    Input:      target, "module.path:function". The function takes the params.yaml path.
    Output:     The function.
    Complexity: O(1) time and memory, plus the import.
    Hazards:    ValueError without a colon. ImportError or AttributeError if it does not exist.
    """
    module, sep, name = target.partition(":")
    # CONTRACT
    if not (sep and module and name):
        raise ValueError(f"expected 'module:function', got {target!r}")
    return getattr(import_module(module), name)


def _worker(pipe, target: str, params_path: str, seed: int, seed_stride: int) -> None:
    """
    Purpose:    Body of one worker: owns one environment and resets it when an episode ends.
    Input:      pipe to the parent. target and params_path, see VecEnv. seed of the first
                episode. seed_stride added for each next one, so workers never share a seed.
    Output:     None. Sends sizes, then the first observations, then one tuple per action.
    Complexity: O(1) memory besides the environment.
    Hazards:    An exception is sent to the parent as text and ends the worker.
    """
    try:
        env = load_factory(target)(params_path)
        pipe.send((env.obs_dim, env.critic_dim, env.act_dim))
        pipe.send(env.reset(seed))
        total, length = 0.0, 0
        while (action := pipe.recv()) is not None:
            step = env.step(action)
            total, length = total + step.reward, length + 1
            obs, critic_obs, finished = step.obs, step.critic_obs, None
            if step.terminated or step.truncated:
                finished = {**step.info, "return": total, "length": float(length)}
                seed += seed_stride
                obs, critic_obs = env.reset(seed)
                total, length = 0.0, 0
            pipe.send((obs, critic_obs, step, finished))
    except (EOFError, KeyboardInterrupt):
        pass
    except Exception as error:
        pipe.send(f"{type(error).__name__}: {error}")
        raise
    finally:
        pipe.close()


class VecEnv:
    """Runs n environments in parallel processes. Use it as a context manager."""

    def __init__(self, target: str, params_path: str, num_envs: int, first_seed: int) -> None:
        """
        Purpose:    MuJoCo steps on the CPU, so speed comes from one process per environment.
        Input:      target, "module:function" that builds an Env. params_path to params.yaml.
                    num_envs. first_seed; environment i uses first_seed + i + k * num_envs.
        Output:     None. Sizes are in obs_dim, critic_dim and act_dim.
        Complexity: O(num_envs) processes.
        Hazards:    RuntimeError if a worker fails. The calling script needs a
                    `if __name__ == "__main__"` guard and must import torch inside main().
        """
        for name in SINGLE_THREAD_VARS:
            os.environ.setdefault(name, "1")
        context = mp.get_context("spawn")
        self._pipes, self._processes = [], []
        for i in range(num_envs):
            parent, child = context.Pipe()
            args = (child, target, params_path, first_seed + i, num_envs)
            process = context.Process(target=_worker, args=args, daemon=True)
            process.start()
            child.close()
            self._pipes.append(parent)
            self._processes.append(process)
        self.obs_dim, self.critic_dim, self.act_dim = [self._receive(p) for p in self._pipes][0]
        obs, critic_obs = zip(*(self._receive(p) for p in self._pipes), strict=True)
        self.first_obs, self.first_critic_obs = np.stack(obs), np.stack(critic_obs)

    def _receive(self, pipe):
        """
        Purpose:    Turns a failed worker into a clear error in the parent.
        Input:      pipe of one worker.
        Output:     The message.
        Complexity: O(message size) time and memory.
        Hazards:    RuntimeError if the worker failed or was killed, for example out of memory.
        """
        try:
            message = pipe.recv()
        except EOFError as error:
            raise RuntimeError("an environment process died, maybe out of memory") from error
        if isinstance(message, str):
            raise RuntimeError(f"an environment failed: {message}")
        return message

    def step(self, actions: np.ndarray) -> VecStep:
        """
        Purpose:    Advances all environments at the same time.
        Input:      actions (n, act_dim) float32 in [-1, 1].
        Output:     VecStep.
        Complexity: O(n) messages; as slow as the slowest environment.
        Hazards:    RuntimeError if a worker failed.
        """
        # CONTRACT
        if actions.shape != (len(self._pipes), self.act_dim):
            raise ValueError(f"wrong action shape {actions.shape}")
        for pipe, action in zip(self._pipes, actions, strict=True):
            pipe.send(action)
        obs, critic_obs, steps, finished = zip(
            *(self._receive(p) for p in self._pipes), strict=True
        )
        return VecStep(
            obs=np.stack(obs),
            critic_obs=np.stack(critic_obs),
            reward=np.array([s.reward for s in steps], dtype=np.float32),
            terminated=np.array([s.terminated for s in steps]),
            truncated=np.array([s.truncated for s in steps]),
            final_critic_obs=np.stack([s.critic_obs for s in steps]),
            finished=[f for f in finished if f is not None],
        )

    def close(self) -> None:
        """
        Purpose:    Ends all workers, so no simulation keeps running after training.
        Input:      None.
        Output:     None.
        Complexity: O(n) time.
        Hazards:    Kills a worker that does not stop within JOIN_TIMEOUT_S.
        """
        for pipe in self._pipes:
            try:
                pipe.send(None)
            except OSError:
                continue
        for process in self._processes:
            process.join(JOIN_TIMEOUT_S)
            if process.is_alive():
                process.terminate()

    def __enter__(self) -> "VecEnv":
        """
        Purpose:    Lets a with block own the worker processes.
        Input:      None.
        Output:     This VecEnv.
        Complexity: O(1) time, O(1) memory.
        Hazards:    The workers already run since __init__, not since here.
        """
        return self

    def __exit__(self, *_error) -> None:
        """
        Purpose:    Ends the workers even if training fails.
        Input:      _error, exception details from the with block, ignored.
        Output:     None, so an exception goes on.
        Complexity: As close().
        Hazards:    The object cannot be used again afterwards.
        """
        self.close()
