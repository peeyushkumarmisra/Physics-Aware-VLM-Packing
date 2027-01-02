"""
test_judge.py
What:  Checks each veto of evaluate_plan() and each tripwire of step_monitor(), without MuJoCo.
"""

import math
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest

from packing.judge import PhysicsJudge
from packing.placer import candidate_poses
from packing.schema import (
    BagState,
    BodyPose,
    BodyVelocity,
    Contact,
    ContactSource,
    Item,
    ItemState,
    Limits,
    Metric,
    PlacedItem,
    Shape,
    Status,
    TargetPose,
    VetoReason,
    load_params,
)
from packing.shapes import LYING_RAD, half_box

PARAMS = load_params(Path(__file__).parents[1] / "params.yaml")
GRAVITY = PARAMS.gravity_m_per_s2
WINDOW_S = PARAMS.monitor.window_s
NORMAL_SPEED = PARAMS.planning.approach_speeds_m_per_s[0]
DT = 0.002
STEPS = round(WINDOW_S / DT)
HUGE, TINY = 1e9, 1e-6


def flat(item):
    """Same item with a flat top, so that one other item may stand on it."""
    return replace(item, profile=replace(item.profile, shape=Shape.CYLINDER))


EGG = Item("loose_egg_01", PARAMS.profiles["loose_egg"])
ROUND_TOMATO = Item("tomato_01", PARAMS.profiles["tomato"])
TOMATO = flat(ROUND_TOMATO)
ONION = Item("onion_01", PARAMS.profiles["onion"])
ROLL = Item("tissue_roll_01", PARAMS.profiles["tissue_roll"])
CAN = Item("coke_can_01", PARAMS.profiles["coke_can"])
ALL_ITEMS = (EGG, TOMATO, ONION, ROLL, CAN)

UP, DOWN = (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)
STILL = BodyVelocity()
IN_BAG = BodyPose((0.0, 0.0, 0.1))
ON_TABLE = BodyPose((0.5, -0.35, 0.036))
NOWHERE = BodyPose((0.0, 0.5, 0.036))
CREEPING, ROLLING = BodyVelocity((0.1, 0.0, 0.0)), BodyVelocity((0.3, 0.4, 0.0))


def heavy(item, mass_kg, number=1):
    profile = replace(item.profile, mass_kg=mass_kg)
    return Item(f"{item.profile.cls}_{number:02d}", profile)


def height_of(item):
    return 2 * item.profile.half_extents_m[2]


def put(item, bottom=0.0, x=0.0, y=0.0):
    return PlacedItem(item, TargetPose(x, y, bottom + item.profile.half_extents_m[2]))


def lay(item, bottom=0.0, x=0.0, y=0.0, yaw=0.0, tilt=LYING_RAD):
    half_height = half_box(item.profile, yaw, tilt)[2]
    return PlacedItem(item, TargetPose(x, y, bottom + half_height, yaw, tilt))


def gate(new, placed=(), speed=NORMAL_SPEED, params=PARAMS):
    bag = BagState(params.bag_size_m, tuple(placed))
    return PhysicsJudge(params).evaluate_plan(new.item, new.pose, bag, speed)


def same_limits(item, value, **limits):
    nominal = item.profile.nominal_limits
    names = [f.name for f in fields(nominal) if getattr(nominal, f.name) is not None]
    return Limits(**(dict.fromkeys(names, value) | limits))


def watch(item, **limits):
    """Judge that can only trip on the given limits of one item."""
    judge = PhysicsJudge(PARAMS)
    judge.start_episode([item], {item.item_id: same_limits(item, HUGE, **limits)})
    return judge


def push(force, source=ContactSource.CONTAINER, normal=UP, shear=0.0):
    return Contact(normal, force, shear, source)


def run(judge, item, contacts, steps=1, pose=IN_BAG, vel=STILL, **bag):
    """Repeats one step. Returns the last state of the item and all faults on the way."""
    key, faults = item.item_id, []
    for _ in range(steps):
        result = judge.step_monitor({key: contacts}, {key: pose}, {key: vel}, DT, **bag)
        faults += result.faults
    return result.states[key], faults


def landing_forces(item, speed):
    """Half-sine bounce of a mass on a spring, then the resting weight."""
    mass, stiffness = item.profile.mass_kg, item.profile.stiffness_N_per_m
    peak, omega = speed * math.sqrt(stiffness * mass), math.sqrt(stiffness / mass)
    phases = [omega * DT * i for i in range(1, 4 * STEPS)]
    return [max(mass * GRAVITY, peak * math.sin(a) if a < math.pi else 0.0) for a in phases]


def land(item, speed):
    judge = PhysicsJudge(PARAMS)
    judge.start_episode([item], {item.item_id: item.profile.nominal_limits})
    states, faults = [], []
    for force in landing_forces(item, speed):
        state, new = run(judge, item, [push(force)])
        states.append(state)
        faults += new
    return states, faults


# --- evaluate_plan ---


@pytest.mark.parametrize("item", ALL_ITEMS, ids=lambda i: i.item_id)
def test_every_item_may_stand_on_the_floor(item):
    assert gate(put(item)).approved


@pytest.mark.parametrize(
    ("pose", "reach", "limit"),
    [
        ({"x": -0.09}, 0.112, 0.10),
        ({"y": 0.06}, 0.082, 0.08),
        ({"bottom": 0.28}, 0.338, 0.30),
        ({"bottom": -0.01}, 0.31, 0.30),
    ],
)
def test_out_of_bounds_veto(pose, reach, limit):
    decision = gate(put(EGG, **pose))
    assert (decision.reason, decision.item_id) == (VetoReason.OUT_OF_BOUNDS, EGG.item_id)
    assert (decision.value, decision.limit) == pytest.approx((reach, limit))


def test_touching_the_wall_is_allowed_and_nan_is_not():
    radius = EGG.profile.half_extents_m[0]
    assert gate(put(EGG, x=PARAMS.bag_size_m[0] / 2 - radius)).approved
    assert gate(put(EGG, x=math.nan)).reason is VetoReason.OUT_OF_BOUNDS


@pytest.mark.parametrize(
    ("new", "below", "ratio"),
    [
        (put(CAN, height_of(EGG)), put(flat(EGG)), (0.022 / 0.033) ** 2),
        (put(CAN, height_of(TOMATO), x=0.033), put(TOMATO), 2 / 3 - math.sqrt(3) / (2 * math.pi)),
        (put(CAN, 0.1), put(EGG), 0.0),
    ],
    ids=["wide_on_narrow", "shifted_by_one_radius", "floating"],
)
def test_unstable_support_veto(new, below, ratio):
    decision = gate(new, [below])
    assert (decision.reason, decision.item_id) == (VetoReason.UNSTABLE_SUPPORT, CAN.item_id)
    assert decision.value == pytest.approx(ratio)
    assert decision.limit == pytest.approx(PARAMS.planning.min_support_ratio)


@pytest.mark.parametrize("below", [EGG, ROUND_TOMATO, ONION], ids=lambda i: i.item_id)
def test_one_round_top_alone_carries_nothing(below):
    small = heavy(EGG, EGG.profile.mass_kg, 2)
    decision = gate(put(small, height_of(below)), [put(below)])
    assert (decision.reason, decision.value) == (VetoReason.UNSTABLE_SUPPORT, 0.0)
    assert gate(put(small, height_of(below)), [put(flat(below))]).approved


def test_centre_of_mass_needs_half_the_footprint_at_any_setting():
    lax = replace(PARAMS, planning=replace(PARAMS.planning, min_support_ratio=0.1))
    shifted = put(CAN, height_of(TOMATO), x=0.033)
    assert gate(shifted, [put(TOMATO)], params=lax).reason is VetoReason.UNSTABLE_SUPPORT
    centred = put(CAN, height_of(TOMATO))
    assert gate(centred, [put(TOMATO)], params=lax).approved


def test_weight_reaches_the_bottom_of_a_stack():
    lower, upper = heavy(CAN, 0.7, 1), heavy(CAN, 0.7, 2)
    middle = put(lower, height_of(TOMATO))
    assert gate(middle, [put(TOMATO)]).approved
    top = put(upper, height_of(TOMATO) + height_of(CAN))
    decision = gate(top, [put(TOMATO), middle])
    assert (decision.reason, decision.item_id) == (VetoReason.STACK_OVERLOAD, TOMATO.item_id)
    assert decision.value == pytest.approx((0.7 + 0.7 + TOMATO.profile.mass_kg) * GRAVITY)
    peak_limit = TOMATO.profile.nominal_limits.max_peak_contact_force_N
    assert decision.limit == pytest.approx(TOMATO.profile.soft_ratio * peak_limit)


def test_resting_load_the_monitor_would_call_a_bruise_is_refused():
    # between the soft and the hard peak limit: safe for a moment, broken after some seconds
    limits, ratio = TOMATO.profile.nominal_limits, TOMATO.profile.soft_ratio
    force = (1 + ratio) / 2 * limits.max_peak_contact_force_N
    load = heavy(CAN, force / GRAVITY - TOMATO.profile.mass_kg)
    decision = gate(put(load, height_of(TOMATO)), [put(TOMATO)])
    assert (decision.reason, decision.item_id) == (VetoReason.STACK_OVERLOAD, TOMATO.item_id)
    judge = PhysicsJudge(PARAMS)
    no_rate = replace(limits, max_force_rate_N_per_s=HUGE)
    judge.start_episode([TOMATO], {TOMATO.item_id: no_rate})
    steps = round(limits.max_soft_duration_s / DT) + 2 * STEPS
    _, faults = run(judge, TOMATO, [push(force)], steps)
    assert [f.tripped_metric for f in faults] == [Metric.BRUISE_DURATION]


def test_gate_adds_both_sides_of_an_item_like_the_monitor():
    strong_point = replace(EGG.profile.nominal_limits, max_peak_contact_force_N=HUGE)
    egg = flat(Item(EGG.item_id, replace(EGG.profile, nominal_limits=strong_point)))
    small = replace(CAN.profile, half_extents_m=(0.02, 0.02, 0.03), mass_kg=0.6)
    decision = gate(put(Item("small_can_01", small), height_of(egg)), [put(egg)])
    assert (decision.reason, decision.item_id) == (VetoReason.STACK_OVERLOAD, egg.item_id)
    assert decision.value == pytest.approx((2 * 0.6 + egg.profile.mass_kg) * GRAVITY)


def four_eggs():
    corners = [(x, y) for x in (-0.0233, 0.0233) for y in (-0.0233, 0.0233)]
    return [put(heavy(EGG, EGG.profile.mass_kg, i), 0.0, *c) for i, c in enumerate(corners)]


def test_supporters_share_the_weight():
    assert gate(put(ROLL, height_of(EGG)), four_eggs()).approved
    decision = gate(put(heavy(ROLL, 1.9), height_of(EGG)), four_eggs())
    assert decision.reason is VetoReason.STACK_OVERLOAD
    assert decision.item_id.startswith("loose_egg")
    # axial load: pressed from above and held from below
    assert decision.value == pytest.approx((2 * 1.9 / 4 + EGG.profile.mass_kg) * GRAVITY)


def test_slowing_down_clears_an_impact_veto():
    decision = gate(put(EGG), speed=0.25)
    assert (decision.reason, decision.item_id) == (VetoReason.IMPACT_TOO_HIGH, EGG.item_id)
    peak = 0.25 * math.sqrt(EGG.profile.stiffness_N_per_m * EGG.profile.mass_kg)
    assert decision.value == pytest.approx(peak / WINDOW_S)
    assert decision.limit == pytest.approx(EGG.profile.nominal_limits.max_force_rate_N_per_s)
    assert gate(put(EGG), speed=NORMAL_SPEED).approved


def test_impact_can_break_the_item_below():
    decision = gate(put(CAN, height_of(TOMATO)), [put(TOMATO)], speed=0.7)
    assert (decision.reason, decision.item_id) == (VetoReason.IMPACT_TOO_HIGH, TOMATO.item_id)
    k_can, k_tomato = CAN.profile.stiffness_N_per_m, TOMATO.profile.stiffness_N_per_m
    series = k_can * k_tomato / (k_can + k_tomato)
    # rise longer than the window: v * sqrt(k * m) / (pi / 2 * sqrt(m / k))
    assert decision.value == pytest.approx(0.7 * series * 2 / math.pi)


def test_a_lying_item_needs_its_whole_length():
    assert gate(lay(CAN)).approved
    decision = gate(lay(CAN, y=0.03, yaw=math.pi / 2))
    assert decision.reason is VetoReason.OUT_OF_BOUNDS
    assert (decision.value, decision.limit) == pytest.approx((0.03 + 0.061, 0.08))


def test_a_leaning_item_is_refused_but_a_ball_cannot_lean():
    decision = gate(lay(CAN, tilt=0.8))
    assert (decision.reason, decision.item_id) == (VetoReason.UNSTABLE_SUPPORT, CAN.item_id)
    assert decision.value == pytest.approx(math.pi / 2 - 0.8)
    assert decision.limit == PARAMS.planning.max_lean_rad
    assert gate(lay(ONION, tilt=0.8)).approved


def test_one_lying_can_carries_nothing_and_a_standing_roll_carries_it():
    on_can = gate(put(EGG, 2 * CAN.profile.half_extents_m[0]), [lay(CAN)])
    assert (on_can.reason, on_can.value) == (VetoReason.UNSTABLE_SUPPORT, 0.0)
    assert gate(lay(CAN, height_of(ROLL)), [put(ROLL)]).approved


@pytest.mark.parametrize("tilt", [0.0, LYING_RAD], ids=["standing", "lying"])
def test_an_egg_is_weaker_across_its_axis(tilt):
    nominal = replace(EGG.profile.nominal_limits, max_peak_contact_force_N=HUGE)
    egg = Item(EGG.item_id, replace(EGG.profile, nominal_limits=nominal, mass_kg=1.0))
    decision = gate(lay(egg, tilt=tilt))
    strength = nominal.max_lateral_normal_force_N if tilt else nominal.max_axial_normal_force_N
    assert decision.reason is VetoReason.STACK_OVERLOAD
    assert decision.value == pytest.approx(GRAVITY)
    assert decision.limit == pytest.approx(EGG.profile.soft_ratio * strength)


@pytest.mark.parametrize("item", [CAN, EGG], ids=lambda i: i.item_id)
def test_placer_and_judge_agree_on_lying_items(item):
    bag = BagState(PARAMS.bag_size_m, (put(ROLL),))
    poses = list(candidate_poses(item, bag, PARAMS.planning, tilt_rad=LYING_RAD))
    assert poses
    geometry = {VetoReason.OUT_OF_BOUNDS, VetoReason.UNSTABLE_SUPPORT}
    for pose in poses:
        assert gate(PlacedItem(item, pose), bag.placed).reason not in geometry


def test_first_broken_rule_is_reported():
    too_fast = 5.0
    outside, floating = put(EGG, 0.28), put(EGG, 0.1)
    overload = put(heavy(CAN, 2.0), height_of(TOMATO))
    assert gate(outside, speed=too_fast).reason is VetoReason.OUT_OF_BOUNDS
    assert gate(floating, speed=too_fast).reason is VetoReason.UNSTABLE_SUPPORT
    assert gate(overload, [put(TOMATO)], too_fast).reason is VetoReason.STACK_OVERLOAD


def test_gate_never_looks_at_true_limits():
    judge = PhysicsJudge(PARAMS)
    judge.start_episode(ALL_ITEMS, {i.item_id: same_limits(i, TINY) for i in ALL_ITEMS})
    bag = BagState(PARAMS.bag_size_m, (put(TOMATO),))
    for new in (put(CAN, height_of(TOMATO)), put(EGG, x=0.07), put(EGG, 0.2)):
        for speed in (NORMAL_SPEED, 1.0):
            blind = gate(new, bag.placed, speed)
            assert judge.evaluate_plan(new.item, new.pose, bag, speed) == blind


@pytest.mark.parametrize("speed", [0.0, -0.1, math.nan])
def test_gate_refuses_a_bad_speed(speed):
    with pytest.raises(ValueError, match="approach_speed"):
        gate(put(EGG), speed=speed)


# --- step_monitor: force rate ---


@pytest.mark.parametrize("item", ALL_ITEMS, ids=lambda i: i.item_id)
def test_normal_touchdown_stays_ok(item):
    states, faults = land(item, NORMAL_SPEED)
    assert not faults
    assert {s.status for s in states} == {Status.OK}


def test_hard_drop_trips_force_rate():
    states, faults = land(EGG, 1.0)
    assert [f.tripped_metric for f in faults] == [Metric.FORCE_RATE]
    assert faults[0].value > faults[0].limit
    assert states[-1].status is Status.RUPTURE


def test_small_step_does_not_trip_the_rate():
    judge = watch(EGG, max_force_rate_N_per_s=0.3 / DT)
    state, faults = run(judge, EGG, [push(0.3)], steps=4 * STEPS)
    assert (state.status, faults) == (Status.OK, [])


def test_rate_alone_warns_but_does_not_bruise():
    rate = 100.0
    judge = watch(TOMATO, max_force_rate_N_per_s=rate)
    state, _ = run(judge, TOMATO, [push(0.9 * rate * STEPS * DT)], steps=STEPS)
    assert (state.status, state.tripped_metric) == (Status.WARNING, Metric.FORCE_RATE)
    assert state.soft_exceed_duration_s == pytest.approx(0.0)


# --- step_monitor: loads ---


@pytest.mark.parametrize("angle", [0.0, math.pi / 6, math.pi / 2])
@pytest.mark.parametrize("normal", [UP, DOWN])
def test_egg_load_is_split_in_the_body_frame(angle, normal):
    c, s = math.cos(angle), math.sin(angle)
    pose = BodyPose(IN_BAG.position_m, np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]))
    force = 10.0
    for name, metric, expected in (
        ("max_axial_normal_force_N", Metric.AXIAL_NORMAL, force * c),
        ("max_lateral_normal_force_N", Metric.LATERAL_NORMAL, force * s),
    ):
        judge = watch(EGG, **{name: max(0.99 * expected, TINY)})
        _, faults = run(judge, EGG, [push(force, normal=normal)], STEPS, pose)
        if expected > TINY:
            assert [f.tripped_metric for f in faults] == [metric]
            assert faults[0].value == pytest.approx(expected)
        else:
            assert not faults


def test_limits_see_the_window_and_raw_peaks_do_not():
    judge = watch(EGG, max_peak_contact_force_N=5.0, max_shear_force_N=4.0)
    run(judge, EGG, [push(20.0, shear=10.0)])
    state, faults = run(judge, EGG, [], steps=STEPS)
    assert (state.status, faults) == (Status.OK, [])
    assert (state.raw_peak_normal_N, state.raw_peak_shear_N) == pytest.approx((20.0, 10.0))


def test_bruise_timer_grows_decays_and_trips():
    limits = {"max_peak_contact_force_N": 12.0, "max_soft_duration_s": 0.1}
    judge, squeeze = watch(TOMATO, **limits), [push(10.0, ContactSource.NEIGHBOR_ITEM)]
    state, _ = run(judge, TOMATO, squeeze, STEPS + 9)
    assert (state.status, state.tripped_metric) == (Status.WARNING, Metric.PEAK_CONTACT)
    assert state.soft_exceed_duration_s == pytest.approx(10 * DT)
    state, _ = run(judge, TOMATO, [], 4)
    assert state.status is Status.OK
    assert state.soft_exceed_duration_s == pytest.approx(6 * DT)
    state, _ = run(judge, TOMATO, [], STEPS)
    assert state.soft_exceed_duration_s == pytest.approx(0.0)
    _, faults = run(judge, TOMATO, squeeze, 100)
    assert [f.tripped_metric for f in faults] == [Metric.BRUISE_DURATION]
    assert faults[0].contact_source is ContactSource.NEIGHBOR_ITEM
    assert faults[0].value == pytest.approx(0.1, abs=1.5 * DT)


def test_soft_ratio_override_is_used():
    sturdy = replace(ONION.profile, soft_ratio_overrides={Metric.SHEAR: 1.0})
    item = Item(ONION.item_id, sturdy)
    contact = [push(0.0, shear=9.0)]
    for tested, status in ((ONION, Status.WARNING), (item, Status.OK)):
        state, _ = run(watch(tested, max_shear_force_N=10.0), tested, contact, STEPS)
        assert state.status is status


@pytest.mark.parametrize(
    ("limit", "metric", "source"),
    [
        ({"max_total_normal_force_N": 10.9}, Metric.TOTAL_NORMAL, ContactSource.GRIPPER),
        ({"max_peak_contact_force_N": 4.9}, Metric.PEAK_CONTACT, ContactSource.NEIGHBOR_ITEM),
    ],
)
def test_source_of_the_largest_part_is_named(limit, metric, source):
    fingers = [push(2.0, ContactSource.GRIPPER)] * 3
    contacts = [*fingers, push(5.0, ContactSource.NEIGHBOR_ITEM)]
    _, faults = run(watch(ONION, **limit), ONION, contacts, STEPS)
    assert [(f.tripped_metric, f.contact_source) for f in faults] == [(metric, source)]


def test_rate_is_blamed_on_what_changed():
    judge = watch(ONION, max_force_rate_N_per_s=300.0)
    for i in range(100):
        run(judge, ONION, [push(0.1 * i, ContactSource.GRIPPER)])
    grip, hit = push(10.0, ContactSource.GRIPPER), push(6.0, ContactSource.NEIGHBOR_ITEM)
    _, faults = run(judge, ONION, [grip], 2 * STEPS)
    assert not faults
    _, faults = run(judge, ONION, [grip, hit], STEPS)
    assert [f.contact_source for f in faults] == [ContactSource.NEIGHBOR_ITEM]


def test_worst_of_several_broken_limits_is_reported():
    limits = {"max_total_normal_force_N": 0.9, "max_shear_force_N": 0.5}
    judge = watch(ONION, **limits)
    _, faults = run(judge, ONION, [push(8.0, shear=8.0)])
    assert [f.tripped_metric for f in faults] == [Metric.SHEAR]


# --- step_monitor: bounds and rolling ---


@pytest.mark.parametrize(
    ("pose", "vel", "source", "status"),
    [
        (ON_TABLE, CREEPING, ContactSource.CONTAINER, Status.OK),
        (ON_TABLE, ROLLING, ContactSource.CONTAINER, Status.RUPTURE),
        (IN_BAG, ROLLING, ContactSource.NEIGHBOR_ITEM, Status.RUPTURE),
        (ON_TABLE, ROLLING, None, Status.OK),
        (NOWHERE, STILL, None, Status.RUPTURE),
        (ON_TABLE, ROLLING, ContactSource.GRIPPER, Status.OK),
        (NOWHERE, ROLLING, ContactSource.GRIPPER, Status.OK),
    ],
)
def test_bounds_and_rolling(pose, vel, source, status):
    contacts = [] if source is None else [push(1.0, source)]
    state, faults = run(watch(ONION), ONION, contacts, pose=pose, vel=vel)
    assert state.status is status
    if faults:
        fault = faults[0]
        found = (fault.tripped_metric, fault.value, fault.limit, fault.contact_source)
        assert found == (Metric.OUT_OF_BOUNDS, None, None, None)


def test_short_loss_of_grip_contact_is_not_an_escape():
    judge, grip = watch(ONION), [push(1.0, ContactSource.GRIPPER)]
    run(judge, ONION, grip, STEPS, NOWHERE)
    state, _ = run(judge, ONION, [], STEPS - 1, NOWHERE)
    assert state.status is Status.OK
    state, _ = run(judge, ONION, [], 1, NOWHERE)
    assert state.tripped_metric is Metric.OUT_OF_BOUNDS


def test_moving_bag_carries_its_items():
    quarter_turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    bag = {
        "bag_pose": BodyPose((0.4, 0.4, 0.5), quarter_turn),
        "bag_vel": BodyVelocity((0.0, 0.5, 0.2), (0.0, 0.0, 5.0)),
    }
    # 0.09 m along the long side of the turned bag; omega x r = (-5 * 0.09, 0, 0)
    pose, carried = BodyPose((0.4, 0.49, 0.6)), BodyVelocity((-0.45, 0.5, 0.2))
    contacts = [push(1.0, ContactSource.BAG_WALL)]
    for vel, moving_bag, status in (
        (carried, bag, Status.OK),
        (STILL, bag, Status.RUPTURE),
        (carried, {}, Status.RUPTURE),
    ):
        state, _ = run(watch(ONION), ONION, contacts, pose=pose, vel=vel, **moving_bag)
        assert state.status is status


# --- step_monitor: episode ---


def test_rupture_latches_and_is_reported_once():
    limit, force = 5.0, 9.0
    judge = PhysicsJudge(PARAMS)
    limits = {
        EGG.item_id: same_limits(EGG, HUGE, max_total_normal_force_N=limit),
        TOMATO.item_id: same_limits(TOMATO, HUGE),
    }
    judge.start_episode([EGG, TOMATO], limits)
    _, faults = run(judge, EGG, [push(force)], 2 * STEPS)
    assert [(f.item_id, f.cls) for f in faults] == [(EGG.item_id, "loose_egg")]
    first_step_over = math.floor(limit * STEPS / force) + 1
    assert faults[0].time_s == pytest.approx(first_step_over * DT)

    key = TOMATO.item_id
    result = judge.step_monitor({}, {key: IN_BAG}, {key: STILL}, DT)
    assert (result.status, result.faults) == (Status.RUPTURE, ())
    assert result.states[EGG.item_id].tripped_metric is Metric.TOTAL_NORMAL
    assert result.states[key] == ItemState()

    judge.start_episode([EGG, TOMATO], limits)
    state, _ = run(judge, EGG, [])
    assert state == ItemState()


def test_monitor_errors():
    judge = PhysicsJudge(PARAMS)
    with pytest.raises(RuntimeError, match="start_episode"):
        run(judge, EGG, [])
    with pytest.raises(KeyError):
        judge.start_episode([EGG], {})
    judge = watch(EGG)
    with pytest.raises(ValueError, match="dt"):
        judge.step_monitor({}, {}, {}, 0.0)
    with pytest.raises(AssertionError):
        run(judge, EGG, [push(1.0, shear=math.nan)])
