"""
placer.py
What:  Deterministic 3D slot placer: finds free poses for an item inside the bag.
Core:  candidate_poses, packing_density_pct
Shell: none
"""

from collections.abc import Collection, Iterator

from packing.schema import BagState, Item, PlanningParams, TargetPose


def candidate_poses(
    item: Item, bag: BagState, params: PlanningParams, no_stack_on: Collection[str] = ()
) -> Iterator[TargetPose]:
    """
    Purpose:    Turns "pack this next" into metric poses, best first, for the judge to gate.
    Input:      item to place. bag so far. params from params.yaml.
                no_stack_on, ids of placed items that nothing may rest on.
    Output:     Up to params.max_slots poses in the bag frame, lowest z first, no collisions.
    Complexity: O(cells * footprint cells) time, O(cells) memory.
    Hazards:    Yields nothing if the item fits nowhere. Same input always gives same output.
    """
    raise NotImplementedError


def packing_density_pct(bag: BagState) -> float:
    """
    Purpose:    Scoreboard metric: how tightly the order is packed.
    Input:      bag with its placed items.
    Output:     Item volume / (floor area * height of the highest item top), in percent.
    Complexity: O(n) time, O(1) memory.
    Hazards:    0.0 for an empty bag.
    """
    raise NotImplementedError
