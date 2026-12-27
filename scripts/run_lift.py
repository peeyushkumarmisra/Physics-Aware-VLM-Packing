"""
run_lift.py
What:  Lifts the packed demo bag once and logs what happened. With the simple moving handle, or
       with the arm. Optional live view and forced cinch.
Core:  none
Shell: show_live, main
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import mujoco.viewer
import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from packing.control.lift import load_lift_params  # noqa: E402
from packing.judge import PhysicsJudge  # noqa: E402
from packing.schema import ItemClass, load_params, sample_true_limits  # noqa: E402
from packing.sim.arm_lift import polybag_adder  # noqa: E402
from packing.sim.bag import load_bag_params  # noqa: E402
from packing.sim.executor import GraspExecutor  # noqa: E402
from packing.sim.lift_rig import LiftRig, load_rig_params, packed_items  # noqa: E402
from packing.sim.params import load_sim_params  # noqa: E402
from packing.sim.scene import build_scene  # noqa: E402
from packing.sim.world import World  # noqa: E402

FRAMES_PER_S = 60
log = logging.getLogger("run_lift")


def show_live(world: World) -> None:
    """
    Purpose:    Opens a window that follows every physics step.
    Input:      world, before the lift.
    Output:     None. Sets world.on_step.
    Complexity: O(1) time and memory.
    Hazards:    Needs a display. Slows the simulation to about real time.
    """
    viewer = mujoco.viewer.launch_passive(world.model, world.data)
    steps_per_frame = max(1, round(1 / FRAMES_PER_S / world.model.opt.timestep))
    start_s, count = time.time() - world.data.time, 0

    def draw() -> None:
        """
        Purpose:    Draws about 60 pictures per simulated second and keeps to real time.
        Input:      None.
        Output:     None.
        Complexity: O(geoms) time.
        Hazards:    Does nothing once the window is closed.
        """
        nonlocal count
        count += 1
        if count % steps_per_frame == 0 and viewer.is_running():
            viewer.sync()
            time.sleep(max(0.0, start_s + world.data.time - time.time()))

    world.on_step = draw


def main() -> None:
    """
    Purpose:    Quick look at the V3 lift, by eye or in numbers.
    Input:      Command line: --arm, --viewer, --seed, --squeeze (N m on each panel).
    Output:     None. Logs the result.
    Complexity: One lift.
    Hazards:    A solver blow-up ends in RuntimeError. --squeeze works without --arm only.
    """
    parser = argparse.ArgumentParser(description="Lift the packed demo bag once.")
    parser.add_argument("--arm", action="store_true", help="use the arm, not the moving handle")
    parser.add_argument("--viewer", action="store_true", help="show the lift live")
    parser.add_argument("--seed", type=int, default=0, help="draws the hidden item limits")
    parser.add_argument("--squeeze", type=float, default=0.0, help="forced cinch, N m per panel")
    args = parser.parse_args()
    if args.arm and args.squeeze:
        parser.error("--squeeze works only without --arm")
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    path = ROOT / "params.yaml"
    params, sim, rig_params = load_params(path), load_sim_params(path), load_rig_params(path)
    bag, lift, judge = load_bag_params(path), load_lift_params(path), PhysicsJudge(params)
    placed = packed_items(params, rig_params)
    if args.arm:
        # the egg would fall over before the arm arrives
        placed = tuple(p for p in placed if p.item.profile.cls is not ItemClass.LOOSE_EGG)
    items = [p.item for p in placed]
    limits = sample_true_limits(items, params.limit_spread, np.random.default_rng(args.seed))
    if args.arm:
        judge.start_episode(items, limits)
        scene = build_scene(params, sim, (), placed, add_bag=polybag_adder(bag))
        executor = GraspExecutor(params, sim, scene, judge, packed=placed, bag=bag, lift=lift)
        if args.viewer:
            show_live(executor.world)
        outcome = executor.lift()
    else:
        rig = LiftRig(params, sim, bag, rig_params, placed, judge, limits)
        rig.settle()
        rig.squeeze(args.squeeze)
        if args.viewer:
            show_live(rig.world)
        result = rig.lift(lift)
        outcome = result.outcome
        log.info("phase      %s after %d yields", result.phase, result.yields)
        log.info("rise       %.3f m, peak pull %.1f N", result.rise_m, result.peak_pull_N)
    log.info("completed  %s in %.1f s", outcome.completed, outcome.duration_s)
    log.info(
        "status     %s, warned: %s", outcome.status, sorted(outcome.warned_item_ids) or "none"
    )
    for fault in outcome.faults:
        log.info("fault      %s", fault)


if __name__ == "__main__":
    main()
