"""
evaluate_grasp.py
What:  Tests the scripted grasp per item class, and a trained policy against it on equal terms.
Usage: PYTHONPATH=src python3 scripts/evaluate_grasp.py                 (script only)
       PYTHONPATH=src python3 scripts/evaluate_grasp.py --policy runs/grasp/best.pt
Core:  summarize, is_accepted
Shell: evaluate, main (episodes run in parallel processes)
"""

import argparse
import json
import multiprocessing
import os
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from packing.control.observation import ACT_DIM
from packing.rl.config import load_ppo_params
from packing.rl.grasp_env import GraspEnv
from packing.sim.executor import POLICY_TASK

ROOT = Path(__file__).parents[1]
PARAMS_PATH = str(ROOT / "params.yaml")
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
    Purpose:    Acceptance rule: keep the policy only if it matches or beats the script.
    Input:      policy, script, summaries over the same seeds.
    Output:     True if it succeeds at least as often and breaks at most as often.
    Complexity: O(1) time and memory.
    Hazards:    With few episodes a small difference is luck; use a few hundred.
    """
    return (
        policy["success_pct"] >= script["success_pct"]
        and policy["rupture_pct"] <= script["rupture_pct"]
    )


def _start_worker(policy_path: Path | None) -> None:
    """
    Purpose:    Gives every process its own simulation and controller, loaded once.
    Input:      policy_path of best.pt, or None for the script alone.
    Output:     None. Sets the two globals that _play() reads.
    Complexity: As GraspEnv and load_policy().
    Hazards:    Only for the processes of evaluate().
    """
    global _env, _act
    _env, _act = GraspEnv(PARAMS_PATH), lambda _: np.zeros(ACT_DIM)
    if policy_path is not None:
        from packing.rl.policy import load_policy

        _act = load_policy(policy_path, POLICY_TASK)


def _play(seed: int) -> tuple[str, dict, str]:
    """
    Purpose:    Plays one episode inside a worker process.
    Input:      seed; the same seed always repeats exactly.
    Output:     Item class, info dict of the last step, and one line on how the episode went.
    Complexity: One simulated pick.
    Hazards:    NameError if _start_worker() has not run in this process.
    """
    obs, _ = _env.reset(seed)
    while True:
        step = _env.step(_act(obs))
        obs = step.obs
        if step.terminated or step.truncated:
            story = (
                f"seed {seed}, {_env.story()}, off by {1000 * step.info['place_error_m']:.0f} mm"
            )
            return _env.item.profile.cls.value, dict(step.info), story


def evaluate(policy_path: Path | None, episodes: int, workers: int) -> dict[str, list[dict]]:
    """
    Purpose:    Plays the same fixed episodes with the script or a policy, and shows progress.
    Input:      policy_path, None for the script. episodes; the seeds are 0 to episodes - 1.
                workers, number of processes.
    Output:     Item class -> list of info dicts.
    Complexity: O(episodes / workers) simulated picks.
    Hazards:    An error in one episode ends the whole evaluation.
                It sets OMP_NUM_THREADS to 1: the processes already use all cores, and more
                threads inside each would only slow them down.
    """
    os.environ["OMP_NUM_THREADS"] = "1"
    results, start = defaultdict(list), time.monotonic()
    context = multiprocessing.get_context("spawn")
    with context.Pool(min(workers, episodes), _start_worker, (policy_path,)) as pool:
        for done, (cls, info, story) in enumerate(pool.imap_unordered(_play, range(episodes)), 1):
            results[cls].append(info)
            end = next((k for k in ("success", "rupture", "missed") if info[k]), "unknown")
            print(f"{done}/{episodes}  {time.monotonic() - start:.0f} s  {cls}: {end}", flush=True)
            if not info["success"]:
                print(f"    {story}", flush=True)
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
    Purpose:    Measures the scripted grasp, and decides whether a trained policy replaces it.
    Input:      Command line: --policy, path of best.pt. --episodes.
    Output:     Tables on stdout. With a policy also evaluation.json beside it.
    Complexity: O(episodes) simulated picks, twice with a policy.
    Hazards:    ValueError if the test seeds would overlap with the training seeds.
    """
    parser = argparse.ArgumentParser(description="Evaluate the scripted grasp and a policy.")
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--episodes", type=int, default=200)
    args = parser.parse_args()
    ppo = load_ppo_params(PARAMS_PATH)
    # CONTRACT
    if not 0 < args.episodes < ppo.first_train_seed:
        raise ValueError("the number of episodes must be positive and below first_train_seed")
    script = report("scripted grasp", evaluate(None, args.episodes, ppo.num_envs))
    if args.policy is None:
        return
    policy = report("policy", evaluate(args.policy, args.episodes, ppo.num_envs))
    accepted = is_accepted(policy, script)
    print("\naccepted: use the policy" if accepted else "\nnot accepted: keep the scripted grasp")
    out = args.policy.parent / "evaluation.json"
    out.write_text(
        json.dumps({"accepted": accepted, "policy": policy, "script": script}, indent=4),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
