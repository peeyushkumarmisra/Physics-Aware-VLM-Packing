"""
run_packing.py
What:  Packs one five-item order in MuJoCo: plan, gate, scripted grasp, force monitor.
Usage: PYTHONPATH=src python3 scripts/run_packing.py --seed 1
       PYTHONPATH=src python3 scripts/run_packing.py --view
       PYTHONPATH=src python3 scripts/run_packing.py --policy runs/grasp/best.pt
Core:  none
Shell: main
"""

import argparse
import time
from pathlib import Path

import mujoco.viewer
import numpy as np

from packing.judge import PhysicsJudge
from packing.orchestrator import run_episode
from packing.planners.binary_fragile import BinaryFragilePlanner
from packing.planners.rule_based import RuleBasedPlanner
from packing.schema import EpisodeStatus, Item, load_params, sample_true_limits
from packing.sim.executor import make_executor
from packing.sim.scene import staging_layout
from packing.staging import observe

ROOT = Path(__file__).parents[1]
PLANNERS = {"rule": RuleBasedPlanner, "binary": BinaryFragilePlanner}
SPACING_M = 0.15
FRAMES_PER_S = 60


def main() -> None:
    """
    Purpose:    One command that packs an order and, if it is complete, lifts the bag.
    Input:      Command line: --planner, --seed, --policy, --view.
    Output:     Every step and the result on stdout. With --view also a live window.
    Complexity: One episode.
    Hazards:    --view needs a display; the dev container forwards one through WSLg.
    """
    parser = argparse.ArgumentParser(description="Pack one order in simulation.")
    parser.add_argument("--planner", choices=PLANNERS, default="rule")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--view", action="store_true")
    args = parser.parse_args()
    params, rng = load_params(ROOT / "params.yaml"), np.random.default_rng(args.seed)
    items = [Item(f"{cls}_01", profile) for cls, profile in params.profiles.items()]
    order = [items[i] for i in rng.permutation(len(items))]
    staged = staging_layout(order, params.staging_area, SPACING_M)
    judge = PhysicsJudge(params)
    judge.start_episode(items, sample_true_limits(items, params.limit_spread, rng))
    executor = make_executor(params, staged, judge, args.policy)
    world, viewer = executor.world, None
    if args.view:
        viewer = mujoco.viewer.launch_passive(world.model, world.data)
        start, steps_per_frame = time.time(), round(1 / FRAMES_PER_S / world.model.opt.timestep)
        count = 0

        def show() -> None:
            nonlocal count
            count += 1
            if count % steps_per_frame == 0:
                viewer.sync()
                time.sleep(max(0.0, start + world.data.time - time.time()))

        world.on_step = show
    observed = observe(staged, params.staging, params.profiles, rng)
    result = run_episode(observed, PLANNERS[args.planner](), params, judge, executor)
    lifted = executor.lift() if result.status is EpisodeStatus.COMPLETE else None
    if viewer is not None:
        viewer.close()
    for step in result.steps:
        t = step.target
        print(f"{step.item.item_id:18s} -> x {t.x:.3f}  y {t.y:.3f}  z {t.z:.3f}")
    for fault in result.faults:
        print(f"BROKEN {fault.item_id}: {fault.tripped_metric} {fault.value} > {fault.limit}")
    print(f"status {result.status}, not packed {list(result.skipped)}")
    print(f"warned {sorted(result.warned_item_ids)}")
    if lifted is not None:
        print(f"lift {lifted.status}, completed {lifted.completed}, {lifted.duration_s:.1f} s")
        for fault in lifted.faults:
            print(f"BROKEN {fault.item_id}: {fault.tripped_metric} {fault.value} > {fault.limit}")
    print(f"density {result.packing_density_pct:.1f} %, simulated {result.cycle_time_s:.1f} s")


if __name__ == "__main__":
    main()
