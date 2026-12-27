"""
failure_bench.py
What:  Breaks items on purpose in MuJoCo, to see if the monitor blames the right one and the arm
       halts. ISOLATED tests one metric at a time; REALISTIC keeps every limit as it is.
Core:  isolate_limits, press_load
Shell: load_bench_params, run_failure
Values: QPOS_* and QVEL_* describe a free joint: position (3) then quaternion (4), and linear (3)
        then angular (3) velocity.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum, auto
from pathlib import Path

import mujoco
import yaml

from packing.halt import EmergencyHalt, Phase
from packing.judge import PhysicsJudge
from packing.schema import (
    METRIC_TO_LIMIT,
    Item,
    ItemClass,
    Limits,
    Metric,
    Params,
    PlacedItem,
    Source,
    TargetPose,
    Vec3,
)
from packing.sim.bag import BagParams
from packing.sim.lift_rig import AXES, LiftRig, RigParams
from packing.sim.params import SimParams

CULPRIT_NUMBER, BYSTANDER_NUMBER = 1, 2
PRESSER_ID = "coke_can_01"
QPOS_SIZE, QVEL_SIZE = 7, 6
QPOS_QUAT, QVEL_ANGULAR = slice(3, 7), slice(3, 6)
X, Y, Z = range(3)
QUARTER_TURN_ABOUT_X = (math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0)
SIDES_PRESSED = 2


# TYPED
class Action(StrEnum):
    PRESS = auto()
    DRAG = auto()
    THROW_DOWN = auto()
    ROLL = auto()
    ESCAPE = auto()
    REST = auto()
    FALL = auto()


WITH_PRESSER = frozenset({Action.PRESS, Action.DRAG, Action.REST, Action.FALL})


# TYPED
@dataclass(frozen=True)
class Failure:
    """One forced failure. metric is what should trip; None means just report what happens."""

    name: str
    culprit: ItemClass
    action: Action
    metric: Metric | None = None
    lying: bool = False


ISOLATED = (
    Failure("pressed from above", ItemClass.TOMATO, Action.PRESS, Metric.TOTAL_NORMAL),
    Failure("egg pressed at its ends", ItemClass.LOOSE_EGG, Action.PRESS, Metric.AXIAL_NORMAL),
    Failure(
        "egg pressed at its side", ItemClass.LOOSE_EGG, Action.PRESS, Metric.LATERAL_NORMAL, True
    ),
    Failure("point load", ItemClass.LOOSE_EGG, Action.PRESS, Metric.PEAK_CONTACT, True),
    Failure("dragged sideways", ItemClass.LOOSE_EGG, Action.DRAG, Metric.SHEAR, True),
    Failure("high-speed drop", ItemClass.TOMATO, Action.THROW_DOWN, Metric.FORCE_RATE),
    Failure("pressed for long", ItemClass.TOMATO, Action.PRESS, Metric.BRUISE_DURATION),
    Failure("rolls away", ItemClass.ONION, Action.ROLL, Metric.OUT_OF_BOUNDS),
    Failure("outside the bag", ItemClass.ONION, Action.ESCAPE, Metric.OUT_OF_BOUNDS),
)
REALISTIC = (
    Failure("can set down on lying egg", ItemClass.LOOSE_EGG, Action.REST, lying=True),
    Failure("can set down on upright egg", ItemClass.LOOSE_EGG, Action.REST),
    Failure("can falls on egg", ItemClass.LOOSE_EGG, Action.FALL, lying=True),
    Failure("high-speed egg drop", ItemClass.LOOSE_EGG, Action.THROW_DOWN),
)


# TYPED
@dataclass(frozen=True)
class BenchParams:
    """Block tunable.forced_failures of params.yaml."""

    overload_ratio: float
    bruise_ratio: float
    relax_factor: float
    ramp_s: float
    hold_s: float
    steady_damping_N_m_s_per_rad: float  # noqa: N815
    grip_ratio: float
    drop_height_m: float
    drop_speed_m_per_s: float
    fall_gap_m: float
    roll_speed_m_per_s: float
    pinch_torque_N_m: float  # noqa: N815
    bystanders: tuple[tuple[ItemClass, TargetPose], ...]

    def __post_init__(self) -> None:
        """
        Purpose:    Stops a bad forced_failures block before a simulation starts.
        Input:      None.
        Output:     None.
        Complexity: O(fields) time and memory.
        Hazards:    ValueError on a float that is not positive or on ratios in the wrong order. A
                    number that YAML reads as an integer skips the sign check.
        """
        # CONTRACT
        if min(v for v in vars(self).values() if isinstance(v, float)) <= 0:
            raise ValueError("forced_failures numbers must be positive")
        if not self.bruise_ratio < 1 < self.overload_ratio < self.relax_factor:
            raise ValueError("need bruise_ratio < 1 < overload_ratio < relax_factor")


def load_bench_params(path: str | Path) -> BenchParams:
    """
    Purpose:    Reads the numbers of the forced failures.
    Input:      path to params.yaml.
    Output:     BenchParams, validated.
    Complexity: O(file size) time and memory.
    Hazards:    KeyError or TypeError on missing or unknown keys, ValueError on bad values.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["tunable"]["forced_failures"]
    values = dict(raw)
    Source(values.pop("source"))
    others = tuple((ItemClass(c), TargetPose(*xyz)) for c, *xyz in values.pop("bystanders"))
    return BenchParams(bystanders=others, **values)


def culprit_id(failure: Failure) -> str:
    """
    Purpose:    One naming rule for the item that should break.
    Input:      failure.
    Output:     item_id such as loose_egg_01.
    Complexity: O(1) time and memory.
    Hazards:    None.
    """
    return f"{failure.culprit}_{CULPRIT_NUMBER:02d}"


def bench_items(failure: Failure, params: Params, bench: BenchParams) -> tuple[PlacedItem, ...]:
    """
    Purpose:    Culprit in the middle of the bag floor, bystanders beside it, can on top if needed.
    Input:      failure. params, for the item profiles. bench, for the bystanders.
    Output:     Placed items, culprit first, the can last.
    Complexity: O(n) time and memory for n items.
    Hazards:    A lying item is still upright here; run_failure() turns it.
    """
    profile = params.profiles[failure.culprit]
    half_height = profile.half_extents_m[Y if failure.lying else Z]
    placed = [PlacedItem(Item(culprit_id(failure), profile), TargetPose(0.0, 0.0, half_height))]
    for cls, pose in bench.bystanders:
        item = Item(f"{cls}_{BYSTANDER_NUMBER:02d}", params.profiles[cls])
        placed.append(PlacedItem(item, pose))
    top = 2 * half_height
    if failure.action in WITH_PRESSER:
        can = params.profiles[ItemClass.COKE_CAN]
        gap = bench.fall_gap_m if failure.action is Action.FALL else 0.0
        pose = TargetPose(0.0, 0.0, top + gap + can.half_extents_m[Z])
        placed.append(PlacedItem(Item(PRESSER_ID, can), pose))
    return tuple(placed)


def isolate_limits(limits: Limits, metric: Metric, factor: float) -> Limits:
    """
    Purpose:    Lets one metric be tested alone, although real loads raise several at once.
    Input:      limits, hidden limits of the culprit. metric to keep. factor for the others.
    Output:     Limits; the kept one is unchanged. Bruising also keeps the total limit, because
                its timer runs while a force is over the soft part of its own limit.
    Complexity: O(1) time and memory.
    Hazards:    Test use only. The physics stays real, but these limits are not an egg's.
    """
    kept = {metric}
    if metric is Metric.BRUISE_DURATION:
        kept.add(Metric.TOTAL_NORMAL)
    relaxed = {
        name: factor * getattr(limits, name)
        for other, name in METRIC_TO_LIMIT.items()
        if other not in kept and getattr(limits, name) is not None
    }
    return replace(limits, **relaxed)


def press_load(
    failure: Failure,
    limits: Limits,
    culprit_N: float,  # noqa: N803
    presser_N: float,  # noqa: N803
    bench: BenchParams,
) -> tuple[float, float]:
    """
    Purpose:    Extra force on the can that takes the wanted metric past its limit.
    Input:      failure. limits, hidden limits of the culprit. Weights of culprit and can in N.
    Output:     (sideways, downward) force on the can in N, both >= 0. Zero without a metric.
    Complexity: O(1) time and memory.
    Hazards:    Assumes the can balances on the culprit: it is pressed from the top by the can
                and from below by the floor, so sums count the load twice.
    """
    if failure.metric is None:
        return 0.0, 0.0
    if failure.action is Action.DRAG:
        sideways = bench.overload_ratio * limits.max_shear_force_N
        return sideways, bench.grip_ratio * sideways
    if failure.metric is Metric.PEAK_CONTACT:
        top = bench.overload_ratio * limits.max_peak_contact_force_N
    else:
        bruise = failure.metric is Metric.BRUISE_DURATION
        ratio = bench.bruise_ratio if bruise else bench.overload_ratio
        limit = limits.get(Metric.TOTAL_NORMAL if bruise else failure.metric)
        # CONTRACT
        if limit is None:
            raise ValueError(f"{failure.culprit} has no {failure.metric} limit")
        top = (ratio * limit - culprit_N) / SIDES_PRESSED
    return 0.0, max(0.0, top - presser_N)


def hold_position(rig: LiftRig) -> None:
    """
    Purpose:    The emergency stop of the test bench: stay exactly where you are.
    Input:      rig, running.
    Output:     None. Changes data.ctrl.
    Complexity: O(1) time and memory.
    Hazards:    Keeps the grip closed, so a bag in the air stays in the air.
    """
    joints = [rig.data.joint(f"carriage_{axis}") for axis in AXES]
    rig.data.ctrl[:] = [float(joint.qpos[0]) for joint in joints]


def _free_joint(rig: LiftRig, item_id: str) -> tuple[slice, slice]:
    """
    Purpose:    Finds an item's own numbers in the state of the simulation.
    Input:      rig. item_id.
    Output:     Slice into data.qpos (7 numbers) and slice into data.qvel (6 numbers).
    Complexity: O(1) time and memory.
    Hazards:    Items have exactly one joint, the free one.
    """
    joint = int(rig.model.body(item_id).jntadr[0])
    position, speed = int(rig.model.jnt_qposadr[joint]), int(rig.model.jnt_dofadr[joint])
    return slice(position, position + QPOS_SIZE), slice(speed, speed + QVEL_SIZE)


def _launch(rig: LiftRig, failure: Failure, bag_m: Vec3, bench: BenchParams) -> None:
    """
    Purpose:    Puts the culprit into the bad state that the action stands for.
    Input:      rig after settle(). failure. bag_m, inner bag size. bench.
    Output:     None. Changes position and speed of the culprit for the moving actions.
    Complexity: O(1) time and memory.
    Hazards:    Teleports the item, so the step before and after do not belong together.
    """
    at, moving = _free_joint(rig, culprit_id(failure))
    pose, speed = rig.data.qpos[at], rig.data.qvel[moving]
    if failure.action is Action.THROW_DOWN:
        pose[Z] = bench.drop_height_m
        speed[:] = 0.0
        speed[Z] = -bench.drop_speed_m_per_s
    elif failure.action is Action.ROLL:
        speed[Y] = bench.roll_speed_m_per_s
    elif failure.action is Action.ESCAPE:
        pose[X] = bag_m[X]
    mujoco.mj_forward(rig.model, rig.data)


def run_failure(
    failure: Failure,
    params: Params,
    sim: SimParams,
    bag: BagParams,
    rig_params: RigParams,
    bench: BenchParams,
    true_limits: Mapping[str, Limits],
) -> dict:
    """
    Purpose:    Forces one failure in the real contact solver and halts on the first rupture.
    Input:      failure. params, sim, bag, rig_params, bench from params.yaml. true_limits by
                item_id for everything bench_items() returns.
    Output:     Report of EmergencyHalt; halted is False if nothing broke in time.
    Complexity: O(steps) physics steps.
    Hazards:    RuntimeError on a solver blow-up. Contacts during settling are not judged, except
                for a falling can, which is judged from the start.
                Until ramp_s starts the can is held up: the judge counts everything before
                the episode as zero load, so a load already there would look like a shock.
    """
    placed = bench_items(failure, params, bench)
    culprit = placed[0].item
    limits = dict(true_limits)
    if failure.metric is not None:
        limits[culprit.item_id] = isolate_limits(
            limits[culprit.item_id], failure.metric, bench.relax_factor
        )
    judge = PhysicsJudge(params)
    rig = LiftRig(params, sim, bag, rig_params, placed, judge, limits)
    if failure.lying:
        at, _ = _free_joint(rig, culprit.item_id)
        rig.data.qpos[at][QPOS_QUAT] = QUARTER_TURN_ABOUT_X
        mujoco.mj_forward(rig.model, rig.data)
    if failure.action in WITH_PRESSER - {Action.FALL}:
        for item_id in (culprit.item_id, PRESSER_ID):
            _, moving = _free_joint(rig, item_id)
            rig.model.dof_damping[moving][QVEL_ANGULAR] = bench.steady_damping_N_m_s_per_rad
    sideways, down, held_up = 0.0, 0.0, 0.0
    if failure.action in WITH_PRESSER:
        weights = [
            p.item.profile.mass_kg * params.gravity_m_per_s2 for p in (placed[0], placed[-1])
        ]
        sideways, down = press_load(failure, limits[culprit.item_id], *weights, bench)
        held_up = 0.0 if failure.action is Action.FALL else weights[-1]
        rig.data.body(PRESSER_ID).xfrc_applied[Z] = held_up
    if failure.action is Action.FALL:
        judge.start_episode([p.item for p in placed], limits)
    else:
        rig.settle()
        _launch(rig, failure, params.bag_size_m, bench)
    duration = bench.ramp_s + bench.hold_s
    if failure.metric in (None, Metric.BRUISE_DURATION):
        duration += limits[culprit.item_id].max_soft_duration_s
    halt = EmergencyHalt(lambda: hold_position(rig))
    rig.world.halt, rig.world.phase = halt, Phase.PLACE
    start = rig.data.time
    while rig.data.time - start < duration and not halt.halted:
        if failure.action in WITH_PRESSER:
            part = min(1.0, (rig.data.time - start) / bench.ramp_s)
            push = rig.data.body(PRESSER_ID).xfrc_applied
            push[X], push[Z] = part * sideways, (1 - part) * held_up - part * down
        rig.world.step()
    return halt.report()
