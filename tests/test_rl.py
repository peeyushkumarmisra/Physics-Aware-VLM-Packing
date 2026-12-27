"""
test_rl.py
What:  Checks reward, environment and PPO parts. Nothing is trained here. The tests that need
       PyTorch are skipped until the image was rebuilt with it.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from packing.rl.config import load_ppo_params
from packing.rl.env import load_factory
from packing.rl.grasp_env import GraspEnv, final_reward, step_reward
from packing.rl.grasp_params import load_grasp_env_params

PATH = Path(__file__).parents[1] / "params.yaml"
PPO, TASK = load_ppo_params(PATH), load_grasp_env_params(PATH)


def test_config_refuses_nonsense():
    with pytest.raises(ValueError, match="minibatches"):
        replace(PPO, num_envs=1, steps_per_env=1, minibatches=2)
    with pytest.raises(ValueError, match="gamma"):
        replace(PPO, gamma=1.0)
    with pytest.raises(ValueError, match="module:function"):
        load_factory("no_colon")


def test_doing_nothing_never_pays():
    best_wait = TASK.max_steps * step_reward(0.0, False, np.zeros(4), TASK)
    assert best_wait < 0
    success = final_reward(True, False, 0.0, TASK)
    assert success + best_wait > final_reward(False, False, 0.0, TASK)
    assert final_reward(True, False, 0.05, TASK) < success
    assert final_reward(False, True, 0.0, TASK) == -TASK.penalty_rupture


def test_reward_punishes_load_and_large_actions():
    calm = step_reward(0.1, False, np.zeros(4), TASK)
    assert step_reward(0.9, False, np.zeros(4), TASK) < calm
    assert step_reward(0.1, True, np.zeros(4), TASK) < calm
    assert step_reward(0.1, False, np.ones(4), TASK) < calm


def test_environment_repeats_a_seed_exactly():
    env = GraspEnv(str(PATH))
    first = env.reset(3)
    step = env.step(np.zeros(4, dtype=np.float32))
    again = env.reset(3)
    repeated = env.step(np.zeros(4, dtype=np.float32))
    assert first[0].shape == (env.obs_dim,) and first[1].shape == (env.critic_dim,)
    assert np.array_equal(first[0], again[0])
    assert np.array_equal(step.critic_obs, repeated.critic_obs)
    assert step.reward == repeated.reward


def test_gae_matches_a_hand_calculation():
    pytest.importorskip("torch")
    from packing.rl.ppo import compute_gae

    rewards, values = np.array([[1.0], [1.0]]), np.array([[0.5], [0.5]])
    done = np.zeros((2, 1))
    adv, returns = compute_gae(rewards, values, np.array([0.5]), done, 0.9, 0.5)
    last = 1.0 + 0.9 * 0.5 - 0.5
    assert adv[:, 0] == pytest.approx([last + 0.9 * 0.5 * last, last])
    assert returns == pytest.approx(adv + values)
    done[0] = 1.0
    adv, _ = compute_gae(rewards, values, np.array([0.5]), done, 0.9, 0.5)
    assert adv[0, 0] == pytest.approx(0.5)


def test_untrained_policy_leaves_the_script_almost_alone():
    torch = pytest.importorskip("torch")
    from packing.rl.ppo import build_network

    network = build_network((10, 12, 4), PPO)
    mean = network.act_mean(torch.randn(64, 10)).detach().numpy()
    assert mean == pytest.approx(np.zeros_like(mean), abs=0.2)


def test_running_norm_matches_numpy():
    torch = pytest.importorskip("torch")
    from packing.rl.network import RunningNorm

    data, norm = np.random.default_rng(0).normal(3.0, 2.0, (300, 2)), RunningNorm(2, 10.0)
    for part in np.split(data, 3):
        norm.update(torch.as_tensor(part, dtype=torch.float32))
    assert norm.mean.numpy() == pytest.approx(data.mean(0), rel=1e-3)
    assert norm.var.numpy() == pytest.approx(data.var(0), rel=1e-3)


def test_checkpoint_round_trip(tmp_path):
    torch = pytest.importorskip("torch")
    from dataclasses import asdict

    from packing.rl.policy import load_policy
    from packing.rl.ppo import build_network, save_checkpoint

    network, path = build_network((10, 12, 4), PPO), tmp_path / "best.pt"
    state = {
        "task": "grasp",
        "sizes": [10, 12, 4],
        "ppo": {**asdict(PPO), "hidden_sizes": list(PPO.hidden_sizes)},
        "network": network.state_dict(),
    }
    save_checkpoint(path, state)
    obs = np.ones(10, dtype=np.float32)
    expected = network.act_mean(torch.as_tensor(obs)[None])[0].detach().numpy()
    assert load_policy(path, "grasp")(obs) == pytest.approx(expected.clip(-1, 1), abs=1e-6)
    with pytest.raises(ValueError, match="not"):
        load_policy(path, "lift")
