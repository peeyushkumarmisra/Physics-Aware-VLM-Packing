"""
dry_run.py
What:  Plans one five-item order offline and prints the approved pose steps as JSON.
Usage: PYTHONPATH=src python3 scripts/dry_run.py --planner cached --seed 3
Core:  stage_items
Shell: main
"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np

from packing.judge import PhysicsJudge
from packing.orchestrator import run_episode
from packing.planners.binary_fragile import BinaryFragilePlanner
from packing.planners.gemini import GeminiPlanner
from packing.planners.rule_based import RuleBasedPlanner
from packing.schema import Item, ItemClass, Params, StagedItem, load_params
from packing.staging import observe

ROOT = Path(__file__).parents[1]
PLANNERS = {
    "rule": RuleBasedPlanner,
    "binary": BinaryFragilePlanner,
    "cached": lambda: GeminiPlanner(ROOT / "plans" / "cached_gemini"),
}


def stage_items(
    classes: Sequence[ItemClass], params: Params, rng: np.random.Generator
) -> tuple[StagedItem, ...]:
    """
    Purpose:    Lays out an order in the staging area, in random places, without collisions.
    Input:      classes, one per item, repeats allowed. params. rng, seeded.
    Output:     True StagedItems in one row along x, ids like onion_01, onion_02.
    Complexity: O(n^2) time, O(n) memory.
    Hazards:    ValueError if the row is too long for the staging area.
    """
    area = params.staging_area
    profiles = [params.profiles[c] for c in classes]
    pitch = area.size_m[0] / len(classes)
    # CONTRACT
    if any(2 * p.half_extents_m[0] > pitch for p in profiles):
        raise ValueError("too many items for one row in the staging area")
    left, y, table = area.center_m[0] - area.size_m[0] / 2, area.center_m[1], area.center_m[2]
    staged = []
    for i, (place, profile) in enumerate(
        zip(rng.permutation(len(classes)), profiles, strict=True)
    ):
        count = 1 + list(classes[:i]).count(classes[i])
        position = (left + (float(place) + 1 / 2) * pitch, y, table + profile.half_extents_m[2])
        staged.append(StagedItem(Item(f"{profile.cls}_{count:02d}", profile), position))
    return tuple(staged)


def main() -> None:
    """
    Purpose:    One command that shows planning working end to end, without MuJoCo or an API key.
    Input:      Command line: --planner, --seed, --mixed for random classes with repeats.
    Output:     EpisodeResult as JSON on stdout.
    Complexity: One run_episode() call.
    Hazards:    PlannerError if --planner cached meets an order that has no cached plan.
    """
    parser = argparse.ArgumentParser(description="Plan one order offline.")
    parser.add_argument("--planner", choices=PLANNERS, default="rule")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mixed", action="store_true", help="random classes with repeats")
    args = parser.parse_args()
    params, rng = load_params(ROOT / "params.yaml"), np.random.default_rng(args.seed)
    classes = list(ItemClass)
    if args.mixed:
        classes = [classes[i] for i in rng.integers(len(classes), size=len(classes))]
    observed = observe(stage_items(classes, params, rng), params.staging, params.profiles, rng)
    result = run_episode(observed, PLANNERS[args.planner](), params, PhysicsJudge(params))
    steps = [
        {
            "item_id": s.item.item_id,
            "pick_m": s.pick.position_m,
            "target": asdict(s.target),
            "approach_speed_m_per_s": s.approach_speed_m_per_s,
        }
        for s in result.steps
    ]
    summary = {
        "planner": result.planner,
        "status": result.status,
        "skipped": result.skipped,
        "vetoes": [(v.item_id, v.decision.reason) for v in result.vetoes],
        "packing_density_pct": result.packing_density_pct,
        "steps": steps,
    }
    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()
