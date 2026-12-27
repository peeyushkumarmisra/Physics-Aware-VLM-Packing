"""
run_benchmark.py
What:  One command that packs the same orders with every system and writes the scoreboard.
Usage: PYTHONPATH=src python3 scripts/run_benchmark.py --executor standin --smoke
       PYTHONPATH=src python3 scripts/run_benchmark.py
Core:  none
Shell: main
Note:  Needs no API key and no internet: Gemini plans are read from plans/cached_gemini/.
       Stand-in output goes to runs/, which Git ignores; only simulated results may reach the
       repo.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

from packing.benchmark.episodes import load_benchmark_params, make_episodes
from packing.benchmark.runner import (
    choose_systems,
    make_sim,
    make_standin,
    plans_recorded,
    run_systems,
)
from packing.benchmark.scoreboard import write_scoreboard
from packing.benchmark.standin import PlaceholderPlanner
from packing.planners.gemini import GeminiPlanner
from packing.schema import load_params

ROOT = Path(__file__).parents[1]
PLAN_DIR = ROOT / "plans" / "cached_gemini"
EXECUTORS = {
    "standin": (make_standin, ROOT / "runs" / "standin"),
    "sim": (make_sim, ROOT / "results"),
}
TITLE = "Packing benchmark"
GEMINI = "Cached Gemini"
STANDIN_NOTE = "STAND-IN RUN: made-up physics that only tests the pipeline. Not a result."
PLACEHOLDER_NOTE = "The Placeholder rows use made-up orders, not answers from Gemini."
SMOKE_NOTE = "Smoke run: one episode per item set, too few to compare systems."
NO_PLANS_NOTE = "Gemini rows left out: record the plans with scripts/record_gemini_plans.py."


def main(argv: Sequence[str] | None = None) -> None:
    """
    Purpose:    Reproduces the whole results table offline.
    Input:      argv, command line; None reads the real one.
    Output:     None. Writes scoreboard.csv, .md and .svg and prints the table.
    Complexity: systems * episodes runs, shared by tunable.benchmark.workers processes.
    Hazards:    Exits with a message if --policy names a missing file. The same command
                overwrites its older scoreboard.
    """
    parser = argparse.ArgumentParser(description="Compare all packing systems.")
    parser.add_argument("--executor", choices=EXECUTORS, default="sim")
    parser.add_argument("--smoke", action="store_true", help="one episode per item set")
    parser.add_argument("--policy", type=Path, help="best.pt; adds a row with the trained grasp")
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
    systems = choose_systems(planner, label, args.policy)
    if not has_plans and not standin:
        systems = tuple(s for s in systems if s.planner is not planner)
        notes.append(NO_PLANS_NOTE)
    workers = 1 if standin else bench.workers
    rows = run_systems(systems, episodes, params, bench, make_executor, workers)
    out_dir = args.out or out_dir
    write_scoreboard(rows, out_dir, TITLE, " ".join(notes))
    print((out_dir / "scoreboard.md").read_text(encoding="utf-8"))
    print(f"Written to {out_dir}")


if __name__ == "__main__":
    main()
