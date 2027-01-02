"""
placer.py
What:  Deterministic 3D slot placer: finds free poses for an item inside the bag.
Core:  candidate_poses, packing_density_pct
Shell: none
"""

import math
from collections.abc import Collection, Iterator
from itertools import groupby
from typing import NamedTuple

import numpy as np

from packing.schema import BagState, Item, PlanningParams, Shape, TargetPose
from packing.shapes import half_box, has_flat_top, is_disc, stable_tilt


# TYPED
class _Spot(NamedTuple):
    """
    One free spot. Spots sort by their fields in this order, so it is the ranking rule.
    overhang:     part of the footprint with nothing under it; keeps stacks centred.
    corner_cells: x + y from the bottom-left corner, in whole cells so that rounding noise
                  cannot break ties.
    """

    rest_m: float
    overhang: float
    corner_cells: float
    x: float
    y: float
    yaw: float


def _disc_overlap(dist: np.ndarray, r: float, radii: np.ndarray) -> np.ndarray:
    """
    Purpose:    Exact support area between round items, which standing items are.
    Input:      dist (m, n) float64 m, centre distances. r in m. radii (n,) float64 m.
    Output:     (m, n) float64 m^2, area shared by the two discs.
    Complexity: O(m * n) time and memory.
    Hazards:    None: the clips cover equal centres, full containment and no contact.
    """
    dist = np.maximum(dist, np.finfo(float).eps)
    cos_a = np.clip((dist**2 + r**2 - radii**2) / (2 * dist * r), -1, 1)
    cos_b = np.clip((dist**2 + radii**2 - r**2) / (2 * dist * radii), -1, 1)
    segment_a = r**2 * (np.arccos(cos_a) - cos_a * np.sqrt(1 - cos_a**2))
    segment_b = radii**2 * (np.arccos(cos_b) - cos_b * np.sqrt(1 - cos_b**2))
    return segment_a + segment_b


def _free_spots(
    item: Item,
    yaw: float,
    tilt: float,
    bag: BagState,
    params: PlanningParams,
    no_stack_on: Collection[str],
) -> Iterator[_Spot]:
    """
    Purpose:    All collision-free, supported spots for one yaw, before any ranking.
    Input:      As candidate_poses, plus yaw in rad. tilt in rad, already settled.
    Output:     _Spot for each grid point and each placed item's centre that passes, unsorted.
    Complexity: O(m * n) time and memory for m positions and n placed items.
    Hazards:    Rest height is the highest top under the footprint plus clearance, so nothing is
                ever overhead. A box and a disc share area as two boxes, so support reads high.
                Skips spots on one round top alone, the same rule as in PhysicsJudge. A lying
                item counts as its box, though it touches the floor along a line only.
    """
    profile = item.profile
    *plan, half_height = half_box(profile, yaw, tilt)
    half, disc = np.array(plan), is_disc(profile, tilt)
    reach = np.array(bag.size_m[:2]) / 2 - half - params.clearance_m
    if (reach < 0).any():
        return
    turned = [(p.item.profile, p.pose.tilt_rad) for p in bag.placed]
    boxes = [half_box(p.item.profile, p.pose.yaw, p.pose.tilt_rad) for p in bag.placed]
    halves = np.array([box[:2] for box in boxes]).reshape(-1, 2)
    discs = np.array([is_disc(*t) for t in turned], dtype=bool)
    centres = np.array([(p.pose.x, p.pose.y) for p in bag.placed]).reshape(-1, 2)
    tops = np.array([p.pose.z + box[2] for p, box in zip(bag.placed, boxes, strict=True)])
    round_top = np.array([not has_flat_top(*t) for t in turned], dtype=bool)
    blocked = np.array([p.item.item_id in no_stack_on for p in bag.placed], dtype=bool)

    axes = [np.append(np.arange(-r, r, params.grid_cell_m), r) for r in reach]
    grid = np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 2)
    spots = np.concatenate([np.clip(centres, -reach, reach), grid])

    offset = np.abs(spots[:, None] - centres)
    radii = np.where(discs, halves[:, 0], 0.0)
    radius = half[0] if disc else 0.0
    gap = np.maximum(offset - (half - radius) - (halves - radii[:, None]), 0.0)
    near = np.hypot(gap[..., 0], gap[..., 1]) <= radius + radii + params.clearance_m
    rest = np.max(near * tops, axis=1, initial=0.0)

    overlap = np.clip(half + halves - offset, 0, 2 * np.minimum(half, halves))
    share = np.prod(overlap / (2 * half), axis=2)
    if disc:
        dist = np.hypot(offset[..., 0], offset[..., 1])
        lens = _disc_overlap(dist, radius, halves[:, 0]) / (math.pi * radius**2)
        share = np.where(discs, lens, share)
    carrying = near & np.isclose(tops, rest[:, None])
    support = np.where(rest > 0, (carrying * share).sum(axis=1), 1.0)

    top = rest + 2 * half_height
    fits = (top < bag.size_m[2]) | np.isclose(top, bag.size_m[2])
    bearing = carrying & (share > 0)
    on_blocked = bearing[:, blocked].any(axis=1)
    on_one_round = (bearing.sum(axis=1) == 1) & bearing[:, round_top].any(axis=1)
    free = fits & (support >= params.min_support_ratio) & ~on_blocked & ~on_one_round
    corner_cells = np.rint((spots + reach).sum(axis=1) / params.grid_cell_m)
    columns = (rest, 1 - support, corner_cells, spots[:, 0], spots[:, 1])
    for row in np.column_stack(columns)[free].tolist():
        yield _Spot(*row, yaw)


def candidate_poses(
    item: Item,
    bag: BagState,
    params: PlanningParams,
    no_stack_on: Collection[str] = (),
    tilt_rad: float = 0.0,
) -> Iterator[TargetPose]:
    """
    Purpose:    Turns "pack this next" into metric poses, best first, for the judge to gate.
    Input:      item to place. bag so far. params from params.yaml.
                no_stack_on, ids of placed items that nothing may rest on.
                tilt_rad, as the item lies now: the hand points straight down, so it can turn
                an item about the vertical but not stand it up.
    Output:     Up to params.max_slots poses in the bag frame, lowest z first, no collisions.
    Complexity: O(cells * placed items) time and memory.
    Hazards:    Yields nothing if the item fits nowhere, or if it leans and would tip over.
                Same input always gives same output.
    """
    tilt = stable_tilt(item.profile, tilt_rad, params.max_lean_rad)
    if tilt is None:
        return
    hx, hy, _ = item.profile.half_extents_m
    yaws = params.yaw_candidates_rad
    if is_disc(item.profile, tilt):
        yaws = yaws[:1]
    *_, half_height = half_box(item.profile, yaws[0], tilt)
    spots = sorted(
        s for yaw in yaws for s in _free_spots(item, yaw, tilt, bag, params, no_stack_on)
    )
    ranked = []
    for rest, level in groupby(spots, key=lambda s: s.rest_m):
        kept: list[_Spot] = []
        for s in level:
            if len(kept) < params.max_slots and all(
                s.yaw != k.yaw or math.hypot(s.x - k.x, s.y - k.y) >= min(hx, hy) for k in kept
            ):
                ranked.append((len(kept), rest, s))
                kept.append(s)
    chosen = sorted(ranked)[: params.max_slots]
    for _, rest, s in sorted(chosen, key=lambda c: (c[1], c[0])):
        yield TargetPose(s.x, s.y, rest + half_height, s.yaw, tilt)


def packing_density_pct(bag: BagState) -> float:
    """
    Purpose:    Scoreboard metric: how tightly the order is packed.
    Input:      bag with its placed items.
    Output:     Item volume / (floor area * height of the highest item top), in percent.
    Complexity: O(n) time, O(1) memory.
    Hazards:    0.0 for an empty bag.
    """
    if not bag.placed:
        return 0.0
    volume = 0.0
    for p in bag.placed:
        unit_volume = 2 * math.pi if p.item.profile.shape is Shape.CYLINDER else 4 / 3 * math.pi
        volume += unit_volume * math.prod(p.item.profile.half_extents_m)
    top = max(
        p.pose.z + half_box(p.item.profile, p.pose.yaw, p.pose.tilt_rad)[2] for p in bag.placed
    )
    return 100 * volume / (bag.size_m[0] * bag.size_m[1] * top)
