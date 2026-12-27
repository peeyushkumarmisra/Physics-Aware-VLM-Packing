"""
check_order.py
What:  Checks with simple numbers whether packing order changes what PhysicsJudge predicts.
Usage: PYTHONPATH=src python3 scripts/check_order.py
       PYTHONPATH=src python3 scripts/check_order.py --bag 0.14 0.13 0.30
Core:  pair_verdict, order_verdicts
Shell: main
Note:  The bag size can be varied; the limits come from params.yaml and are never tuned here.
"""

import argparse
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from itertools import permutations
from pathlib import Path

from packing.judge import PhysicsJudge
from packing.placer import candidate_poses
from packing.schema import (
    BagState,
    Item,
    ItemClass,
    ItemProfile,
    Params,
    PlanDecision,
    TargetPose,
    load_params,
)

ROOT = Path(__file__).parents[1]
CAN, EGG, ONION = ItemClass.COKE_CAN, ItemClass.LOOSE_EGG, ItemClass.ONION
ORDERS = {
    "one of each": tuple(ItemClass),
    "2 cans, 2 eggs, 1 tomato": (CAN, CAN, EGG, EGG, ItemClass.TOMATO),
    "1 can, 2 onions, 1 paper, 1 egg": (CAN, ONION, ONION, ItemClass.TOILET_PAPER, EGG),
}


def pair_verdict(
    upper: ItemProfile, lower: ItemProfile, speed: float, params: Params, judge: PhysicsJudge
) -> PlanDecision:
    """
    Purpose:    Smallest possible stack: does one item on top of another break anything?
    Input:      upper is lowered onto lower, centred, at speed in m/s. params. judge.
    Output:     PlanDecision of the judge, from nominal limits.
    Complexity: O(1) time, O(1) memory.
    Hazards:    The lower item stands in the middle of the bag floor, away from the walls.
    """
    base = TargetPose(0.0, 0.0, lower.half_extents_m[2])
    bag = BagState(params.bag_size_m).with_item(Item("lower", lower), base)
    top = TargetPose(0.0, 0.0, 2 * lower.half_extents_m[2] + upper.half_extents_m[2])
    return judge.evaluate_plan(Item("upper", upper), top, bag, speed)


def order_verdicts(
    classes: Sequence[ItemClass], speed: float, params: Params, judge: PhysicsJudge
) -> Counter[str]:
    """
    Purpose:    Packs every possible order into the first free slots, as a planner without a
                judge would, and counts what the judge would have said.
    Input:      classes of one order, repeats allowed. speed in m/s. params. judge.
    Output:     Counter: "orders", "stacked" (something rests on another item), "no_slot"
                (an item was left out), "vetoed" (at least one veto) and one count per veto reason.
    Complexity: O(n! * n) placements for n items.
    Hazards:    Slow above six or seven items.
    """
    counts = Counter()
    for order in sorted(set(permutations(classes))):
        bag, seen = BagState(params.bag_size_m), set()
        for index, cls in enumerate(order):
            item = Item(f"{cls}_{index}", params.profiles[cls])
            pose = next(candidate_poses(item, bag, params.planning), None)
            if pose is None:
                seen.add("no_slot")
                continue
            if pose.z > item.profile.half_extents_m[2]:
                seen.add("stacked")
            decision = judge.evaluate_plan(item, pose, bag, speed)
            if not decision.approved:
                seen |= {"vetoed", str(decision.reason)}
            bag = bag.with_item(item, pose)
        counts.update(["orders", *seen])
    return counts


def main() -> None:
    """
    Purpose:    Prints both checks as tables, to decide if the benchmark can show an effect.
    Input:      Command line: --bag, three inner sizes in m.
    Output:     Text on stdout.
    Complexity: Two order_verdicts() calls per order, plus one pair_verdict() per pair and speed.
    Hazards:    Uses nominal limits, so "vetoed": 0 does not rule out breakage under the hidden
                true limits. Order matters only if some orders are vetoed and others are not.
    """
    parser = argparse.ArgumentParser(description="Does packing order change breakage?")
    parser.add_argument("--bag", type=float, nargs=3, metavar=("X", "Y", "Z"))
    args = parser.parse_args()
    params = load_params(ROOT / "params.yaml")
    if args.bag:
        params = replace(params, bag_size_m=tuple(args.bag))
    judge, speeds = PhysicsJudge(params), params.planning.approach_speeds_m_per_s
    print(f"Upper item on lower item, at {speeds} m/s")
    for upper in params.profiles.values():
        for lower in params.profiles.values():
            verdicts = [pair_verdict(upper, lower, v, params, judge) for v in speeds]
            text = ["ok" if d.approved else f"{d.reason} on {d.item_id}" for d in verdicts]
            print(f"    {upper.cls:>12} on {lower.cls:<12} {' | '.join(text)}")
    print(f"Every order, first free slot, bag {params.bag_size_m} m")
    for name, classes in ORDERS.items():
        for speed in (speeds[0], speeds[-1]):
            counts = dict(order_verdicts(classes, speed, params, judge))
            print(f"    {name}, {speed} m/s: {counts}")


if __name__ == "__main__":
    main()
