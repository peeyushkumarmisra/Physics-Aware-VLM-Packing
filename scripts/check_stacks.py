"""
check_stacks.py
What:  Puts every item class on every other one and lets physics decide whether it stays there.
       PhysicsJudge treats round tops as flat, so this shows where it is too generous.
Usage: PYTHONPATH=src python3 scripts/check_stacks.py
Core:  none
Shell: stays, main
"""

import math
from pathlib import Path

import mujoco

from packing.judge import PhysicsJudge
from packing.schema import BagState, Item, Params, PlacedItem, TargetPose, load_params
from packing.sim.params import SimParams, load_sim_params
from packing.sim.scene import build_scene

ROOT = Path(__file__).parents[1]


def stays(params: Params, sim: SimParams, placed: list[PlacedItem]) -> bool:
    """
    Purpose:    Ground truth for one stack: nothing pushes it, it only has to stand.
    Input:      params, sim. placed, items from bottom to top; the last one is judged.
    Output:     True if the last item is still at its place after stack_time_s.
    Complexity: O(stack_time / timestep) physics steps.
    Hazards:    A real placement also pushes a little, so True here is the best case.
    """
    scene = build_scene(params, sim, (), placed, with_arm=False)
    data = mujoco.MjData(scene.model)
    for _ in range(round(sim.sweep.stack_time_s / sim.solver.timestep_s)):
        mujoco.mj_step(scene.model, data)
    top = placed[-1]
    position = data.xpos[scene.item_bodies[top.item.item_id]]
    moved = math.dist(position, (top.pose.x, top.pose.y, top.pose.z))
    return moved <= sim.sweep.stack_tolerance_m


def main() -> None:
    """
    Purpose:    Table for the rule the judge needs about round tops.
    Input:      None.
    Output:     One line per pair on stdout, with the pairs the judge gets wrong marked.
    Complexity: O(classes^2 * offsets) stacks.
    Hazards:    None.
    """
    params, sim = load_params(ROOT / "params.yaml"), load_sim_params(ROOT / "params.yaml")
    judge, offsets = PhysicsJudge(params), sim.sweep.stack_offsets_m
    speed = params.planning.approach_speeds_m_per_s[-1]
    print("offsets in mm: " + "  ".join(f"{1000 * o:.0f}" for o in offsets))
    wrong = 0
    for lower_class, lower in params.profiles.items():
        base = PlacedItem(Item("lower_01", lower), TargetPose(0, 0, lower.half_extents_m[2]))
        alone = stays(params, sim, [base])
        print(f"\n{lower_class} alone on the floor: {'stays' if alone else 'FALLS OVER'}")
        for upper_class, upper in params.profiles.items():
            item, bag = Item("upper_01", upper), BagState(params.bag_size_m, (base,))
            height = 2 * lower.half_extents_m[2] + upper.half_extents_m[2]
            results = []
            for offset in offsets:
                pose = TargetPose(offset, 0, height)
                stable = stays(params, sim, [base, PlacedItem(item, pose)])
                approved = judge.evaluate_plan(item, pose, bag, speed).approved
                wrong += approved and not stable
                note = "  <- judge approves" if approved and not stable else ""
                results.append(f"{'stays' if stable else 'falls'}{note}")
            print(f"  {upper_class:14s} on it: " + " | ".join(results))
    print(f"\napproved by the judge although they fall: {wrong}")


if __name__ == "__main__":
    main()
