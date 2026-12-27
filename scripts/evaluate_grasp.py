"""
evaluate_grasp.py
What:  Tests the scripted grasp per item class, and a trained policy against it on equal terms.
Usage: PYTHONPATH=src python3 scripts/evaluate_grasp.py                 (script only)
       PYTHONPATH=src python3 scripts/evaluate_grasp.py --policy runs/grasp/best.pt
Core:  summarize, is_accepted
Shell: evaluate, main
"""

import argparse
import json
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from packing.control.observation import ACT_DIM
from packing.rl.config import load_ppo_params
from packing.rl.grasp_env import GraspEnv
from packing.sim.executor import POLICY_TASK

ROOT = Path(__file__).parents[1]
RATES = ("success", "rupture", "missed", "warned")


def summarize(results: Sequence[dict]) -> dict[str, float]:
    """
    Purpose:    Averages for the table.
    Input:      results, one info dict per episode; not empty.
    Output:     episodes, the rates in percent, and the mean place error in mm.
    Complexity: O(n) time, O(1) memory.
    Hazards:    ValueError if there is no result.
    """
    # CONTRACT
    if not results:
        raise ValueError("no episodes to summarize")
    summary = {"episodes": len(results)}
    summary |= {f"{k}_pct": 100 * float(np.mean([r[k] for r in results])) for k in RATES}
    placed = [r["place_error_m"] for r in results if r["success"]]
    summary["place_error_mm"] = 1000 * float(np.mean(placed)) if placed else float("nan")
    return summary


def is_accepted(policy: dict[str, float], script: dict[str, float]) -> bool:
    """
    Purpose:    Exit bar of the spec: keep the policy only if it matches or beats the script.
    Input:      policy, script, summaries over the same seeds.
    Output:     True if it succeeds at least as often and breaks at most as often.
    Complexity: O(1) time and memory.
    Hazards:    With few episodes a small difference is luck; use a few hundred.
    """
    return (
        policy["success_pct"] >= script["success_pct"]
        and policy["rupture_pct"] <= script["rupture_pct"]
    )


def evaluate(
    env: GraspEnv, act: Callable[[np.ndarray], np.ndarray], episodes: int
) -> dict[str, list[dict]]:
    """
    Purpose:    Plays the same fixed episodes with any controller.
    Input:      env. act, observation to action. episodes; the seeds are 0 to episodes - 1.
    Output:     Item class -> list of info dicts.
    Complexity: O(episodes) simulated picks.
    Hazards:    None.
    """
    results = defaultdict(list)
    for seed in range(episodes):
        obs, _ = env.reset(seed)
        while True:
            step = env.step(act(obs))
            obs = step.obs
            if step.terminated or step.truncated:
                break
        results[env.item.profile.cls.value].append(dict(step.info))
    return results


def report(name: str, results: dict[str, list[dict]]) -> dict[str, float]:
    """
    Purpose:    Prints one row per item class and one for all.
    Input:      name of the controller. results from evaluate().
    Output:     Summary over all classes.
    Complexity: O(n) time.
    Hazards:    None.
    """
    rows = {cls: summarize(r) for cls, r in sorted(results.items())}
    rows["all"] = summarize([r for group in results.values() for r in group])
    print(f"\n{name}")
    for cls, row in rows.items():
        print(f"{cls:14s}" + "  ".join(f"{k} {v:.1f}" for k, v in row.items()))
    return rows["all"]


def main() -> None:
    """
    Purpose:    Evidence for the V2 exit criterion, and the decision whether RL is used.
    Input:      Command line: --policy, path of best.pt. --episodes.
    Output:     Tables on stdout. With a policy also evaluation.json beside it.
    Complexity: O(episodes) simulated picks, twice with a policy.
    Hazards:    ValueError if the test seeds would overlap with the training seeds.
    """
    parser = argparse.ArgumentParser(description="Evaluate the scripted grasp and a policy.")
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--episodes", type=int, default=200)
    args = parser.parse_args()
    params_path = str(ROOT / "params.yaml")
    # CONTRACT
    if not 0 < args.episodes < load_ppo_params(params_path).first_train_seed:
        raise ValueError("the number of episodes must be positive and below first_train_seed")
    env = GraspEnv(params_path)
    script = report("scripted grasp", evaluate(env, lambda _: np.zeros(ACT_DIM), args.episodes))
    if args.policy is None:
        return
    from packing.rl.policy import load_policy

    policy = report("policy", evaluate(env, load_policy(args.policy, POLICY_TASK), args.episodes))
    accepted = is_accepted(policy, script)
    print("\naccepted: use the policy" if accepted else "\nnot accepted: keep the scripted grasp")
    out = args.policy.parent / "evaluation.json"
    out.write_text(
        json.dumps({"accepted": accepted, "policy": policy, "script": script}, indent=4),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
