"""
messy.py
What:  The messy table: items dropped at random angles, apart, touching or still rolling.
Core:  bounding_radius, scatter
Shell: load_table_params, drop_items, wait_until_still, fastest_m_per_s
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import mujoco
import numpy as np
import yaml

from packing.control.robot import Robot
from packing.schema import Area, Item, ItemProfile, Params, Shape, StagedItem
from packing.sim.params import SimParams, read_block
from packing.sim.scene import Scene, build_scene
from packing.sim.world import check_solver

LINEAR_DOFS, QUATERNION = 3, slice(3, 7)


# TYPED
class Mess(IntEnum):
    """Three levels, so a failure can be traced to touching or to rolling items."""

    APART = 1
    TOUCHING = 2
    ROLLING = 3


# TYPED
@dataclass(frozen=True)
class TableParams:
    """tunable.table of params.yaml."""

    drop_height_m: float
    spot_tries: int
    gather_accel_m_per_s2: float
    gather_s: float
    gather_radius_m: float
    roll_share: float
    roll_speed_m_per_s: float
    still_speed_m_per_s: float
    still_s: float
    check_every_s: float
    max_settle_s: float


@dataclass(eq=False)
class MessyTable:
    """
    One dropped table.
    robot: waits high above the table; reset() it to a view before a picture.
    still: False if the items were still moving when the time ran out.
    """

    scene: Scene
    data: mujoco.MjData
    robot: Robot
    still: bool = False


def load_table_params(path: str | Path) -> TableParams:
    """
    Purpose:    Every number of the messy table.
    Input:      path to params.yaml.
    Output:     TableParams.
    Complexity: O(file size) time and memory.
    Hazards:    KeyError or TypeError on missing or unknown keys.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return read_block(raw["tunable"]["table"], TableParams)


def bounding_radius(profile: ItemProfile) -> float:
    """
    Purpose:    Room an item needs whatever its angle, so nothing starts inside something else.
    Input:      profile.
    Output:     Radius in m of the smallest ball around the item.
    Complexity: O(1) time and memory.
    Hazards:    None.
    """
    radius, _, half_height = profile.half_extents_m
    if profile.shape is Shape.CYLINDER:
        return math.hypot(radius, half_height)
    return max(profile.half_extents_m)


def scatter(
    radii_m: Sequence[float], area: Area, table: TableParams, rng: np.random.Generator
) -> np.ndarray:
    """
    Purpose:    Start points of the drop, as far from each other as the table allows.
    Input:      radii_m, bounding radius per item. area, staging area. table. rng.
    Output:     (n, 3) float64, item centres, world frame, m.
    Complexity: O(n^2 * tries) time, O(n * tries) memory.
    Hazards:    On a full table an item starts above the ones it overlaps and lands on them.
    """
    spots = np.zeros((len(radii_m), 3))
    radii = np.array(radii_m)
    center, half = np.array(area.center_m[:-1]), np.array(area.size_m[:-1]) / 2
    for i, radius in enumerate(radii):
        tries = rng.uniform(radius - half, half - radius, (table.spot_tries, len(half))) + center
        away = np.linalg.norm(tries[:, None] - spots[None, :i, :2], axis=-1)
        gaps = away - radii[:i] - radius
        best = gaps.min(axis=1, initial=math.inf).argmax()
        below = gaps[best] < 0
        tops = (spots[:i, 2] + radii[:i])[below]
        floor = tops.max(initial=area.center_m[2])
        spots[i] = *tries[best], floor + table.drop_height_m + radius
    return spots


def _run(table: MessyTable, seconds: float) -> None:
    """
    Purpose:    Lets time pass on the table.
    Input:      table. seconds.
    Output:     None. Changes table.data.
    Complexity: O(steps) simulation steps.
    Hazards:    RuntimeError if the solver blows up.
    """
    model = table.scene.model
    mujoco.mj_step(model, table.data, nstep=round(seconds / model.opt.timestep))
    check_solver(table.data)


def _bodies(scene: Scene) -> np.ndarray:
    """
    Purpose:    Body numbers of the items, in the order of scene.items.
    Input:      scene.
    Output:     (n,) int64.
    Complexity: O(n) time and memory.
    Hazards:    None.
    """
    return np.array([scene.item_bodies[item_id] for item_id in scene.items])


def _gather(table: MessyTable, params: TableParams, center: np.ndarray) -> None:
    """
    Purpose:    Pushes the items together, because dropped items rarely touch on their own.
    Input:      table. params. center (2,), world x and y in m.
    Output:     None. Changes table.data; the pull is gone afterwards.
    Complexity: O(steps) simulation steps.
    Hazards:    Weaker than sliding friction, so items roll to the centre but don't slide.
    """
    data, bodies = table.data, _bodies(table.scene)
    strength = table.scene.model.body_mass[bodies, None] * params.gather_accel_m_per_s2
    for _ in range(round(params.gather_s / params.check_every_s)):
        way = center - data.xpos[bodies, :2]
        distance = np.linalg.norm(way, axis=1, keepdims=True)
        data.xfrc_applied[bodies, :2] = (
            strength * way / np.maximum(distance, params.gather_radius_m)
        )
        _run(table, params.check_every_s)
    data.xfrc_applied[bodies] = 0


def fastest_m_per_s(table: MessyTable) -> float:
    """
    Purpose:    Tells a resting table from one where something still rolls.
    Input:      table.
    Output:     Speed of the fastest item centre, m/s.
    Complexity: O(n) time and memory.
    Hazards:    A rocking egg is at rest for a moment at each turning point.
    """
    first = table.scene.model.body_dofadr[_bodies(table.scene)]
    speeds = table.data.qvel[first[:, None] + np.arange(LINEAR_DOFS)]
    return float(np.linalg.norm(speeds, axis=1).max())


def wait_until_still(table: MessyTable, params: TableParams) -> bool:
    """
    Purpose:    Nothing is picked before it lies still.
    Input:      table. params.
    Output:     True once all items were slow for still_s, False if max_settle_s ran out.
    Complexity: O(steps) simulation steps.
    Hazards:    Uses true speeds. On the real table two pictures would have to be compared.
    """
    quiet = 0.0
    for _ in range(round(params.max_settle_s / params.check_every_s)):
        _run(table, params.check_every_s)
        still = fastest_m_per_s(table) < params.still_speed_m_per_s
        quiet = quiet + params.check_every_s if still else 0.0
        if quiet >= params.still_s:
            return True
    return False


def drop_items(
    params: Params,
    sim: SimParams,
    table: TableParams,
    items: Sequence[Item],
    mess: Mess,
    rng: np.random.Generator,
) -> MessyTable:
    """
    Purpose:    The chaotic table of v2: no fixed angles, no free gap, no egg rings.
    Input:      params, sim, table. items, one or more. mess, level. rng, seeded per table.
    Output:     MessyTable. At level ROLLING some items have just been pushed.
    Complexity: O(steps) simulation steps, plus loading the arm.
    Hazards:    Look at still before picking. Items may roll out of the staging area, and at
                level APART two may still roll into each other. Eggs get the friction of the
                other items here: their own one stands for the soft bag bottom, and on the hard
                table it would hold them at any angle.
    """
    spots = scatter([bounding_radius(i.profile) for i in items], params.staging_area, table, rng)
    staged = [StagedItem(i, tuple(s)) for i, s in zip(items, spots.tolist(), strict=True)]
    scene = build_scene(params, sim, staged, egg_cups=False)
    model, data = scene.model, mujoco.MjData(scene.model)
    bodies = _bodies(scene)
    model.geom_friction[model.body_geomadr[bodies]] = sim.solver.item_friction
    turns = rng.normal(size=(len(items), 4))
    places = model.jnt_qposadr[model.body_jntadr[bodies]]
    for place, turn in zip(places, turns, strict=True):
        data.qpos[place:][QUATERNION] = turn / np.linalg.norm(turn)
    messy = MessyTable(scene, data, Robot(model, data, sim))
    wait_x = params.staging_area.center_m[0]
    messy.robot.reset((wait_x, sim.grasp.gate_y_m, sim.grasp.travel_height_m))
    messy.still = wait_until_still(messy, table)
    if mess >= Mess.TOUCHING:
        half = np.array(params.staging_area.size_m[:2]) / 4
        center = rng.uniform(-half, half) + params.staging_area.center_m[:2]
        _gather(messy, table, center)
        messy.still = wait_until_still(messy, table)
    if mess is Mess.ROLLING:
        pushed = rng.permutation(bodies)[: math.ceil(table.roll_share * len(items))]
        angles = rng.uniform(0, 2 * math.pi, len(pushed))
        first = model.body_dofadr[pushed]
        data.qvel[first] += table.roll_speed_m_per_s * np.cos(angles)
        data.qvel[first + 1] += table.roll_speed_m_per_s * np.sin(angles)
        messy.still = False
    return messy
