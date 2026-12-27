"""
run_benchmark.py
What:  One command that packs the same orders with every system and writes the scoreboard.
Usage: python3 scripts/run_benchmark.py --executor standin --smoke
       MUJOCO_GL=egl python3 scripts/run_benchmark.py --executor sim
Core:  none
Shell: main
Note:  Needs no API key and no internet: Gemini plans are read from plans/cached_gemini/.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

from packing.planners.gemini import GeminiPlanner

from packing.benchmark.episodes import load_benchmark_params, make_episodes
from packing.benchmark.runner import (
    choose_systems,
    make_sim,
    make_standin,
    plans_recorded,
    run_system,
)
from packing.benchmark.scoreboard import write_scoreboard
from packing.benchmark.standin import PlaceholderPlanner
from packing.schema import load_params

ROOT = Path(__file__).parents[1]
PLAN_DIR = ROOT / "plans" / "cached_gemini"
# stand-in output goes to runs/, which Git ignores; only simulated results may reach the repo
EXECUTORS = {
    "standin": (make_standin, ROOT / "runs" / "standin"),
    "sim": (make_sim, ROOT / "results"),
}
# where V2's training saves its best grasp policy
DEFAULT_POLICY = ROOT / "runs" / "grasp" / "best.pt"
TITLE = "Packing benchmark"
GEMINI = "Cached Gemini"
STANDIN_NOTE = "STAND-IN RUN: made-up physics that only tests the pipeline. Not a result."
PLACEHOLDER_NOTE = "The Placeholder rows use made-up orders, not answers from Gemini."
SMOKE_NOTE = "Smoke run: one episode per item set, too few to compare systems."
NO_POLICY_NOTE = "No RL row: no trained grasp policy was found."
NO_PLANS_NOTE = "Gemini rows left out: record the plans with scripts/record_gemini_plans.py."


def main(argv: Sequence[str] | None = None) -> None:
    """
    Purpose:    Reproduces the whole results table offline.
    Input:      argv, command line; None reads the real one.
    Output:     None. Writes scoreboard.csv, .md and .svg and prints the table.
    Complexity: systems * episodes runs, one after another to stay within the laptop's memory.
    Hazards:    Exits with a message if --policy names a missing file. The same command
                overwrites its older scoreboard.
    """
    parser = argparse.ArgumentParser(description="Compare all packing systems.")
    parser.add_argument("--executor", choices=EXECUTORS, default="sim")
    parser.add_argument("--smoke", action="store_true", help="one episode per item set")
    parser.add_argument(
        "--policy", type=Path, help=f"trained grasp policy, default {DEFAULT_POLICY}"
    )
    parser.add_argument("--out", type=Path, help="output folder")
    args = parser.parse_args(argv)
    # CONTRACT
    if args.policy and not args.policy.is_file():
        parser.error(f"no trained policy at {args.policy}; leave --policy out or train it first")
    if args.policy and args.executor == "standin":
        parser.error("--policy needs --executor sim; the stand-in never runs a policy")
    make_executor, out_dir = EXECUTORS[args.executor]
    params = load_params(ROOT / "params.yaml")
    bench = load_benchmark_params(ROOT / "params.yaml")
    episodes = make_episodes(params, bench)
    if args.smoke:
        episodes = episodes[:: bench.repeats]
        out_dir = out_dir / "smoke"
    standin = args.executor == "standin"
    notes = [text for text, on in ((STANDIN_NOTE, standin), (SMOKE_NOTE, args.smoke)) if on]
    planner, label = GeminiPlanner(PLAN_DIR), GEMINI
    has_plans = plans_recorded(planner, episodes, params, bench)
    if not has_plans and standin:
        planner, label = PlaceholderPlanner(), "Placeholder"
        notes.append(PLACEHOLDER_NOTE)
    policy = args.policy or DEFAULT_POLICY
    if standin or not policy.is_file():
        policy = None
    systems = choose_systems(planner, label, policy)
    if not has_plans and not standin:
        systems = tuple(s for s in systems if s.planner is not planner)
        notes.append(NO_PLANS_NOTE)
    if policy is None and not standin:
        notes.append(NO_POLICY_NOTE)
    rows = []
    for system in systems:
        print(f"{system.name}: {len(episodes)} episodes", flush=True)
        rows.append(run_system(system, episodes, params, bench, make_executor))
    out_dir = args.out or out_dir
    write_scoreboard(rows, out_dir, TITLE, " ".join(notes))
    print((out_dir / "scoreboard.md").read_text(encoding="utf-8"))
    print(f"Written to {out_dir}")


if __name__ == "__main__":
    main()
