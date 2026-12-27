"""
forced_failures.py
What:  The forced failures of V4 as made-up contact streams, one or more per failure metric.
       Loads are set relative to the hidden limits of the episode, so each stream breaks exactly
       one limit whatever the +/-15% draw. MuJoCo versions of these come after V2 and V3.
Core:  squeeze, ramp, rest_contact, SCENARIOS
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from packing.schema import (
    BodyPose,
    BodyVelocity,
    Contact,
    ContactSource,
    ItemClass,
    Limits,
    Metric,
    Params,
)

DT_S = 0.002
# everything settles this long before the failure is forced
SETTLE_S = 0.1
# ramps stay at this part of the force-rate limit, so only the intended metric can trip
SAFE_RATE = 0.3
# how far a forced load goes past its limit
OVERLOAD = 1.1
UP = (0.0, 0.0, 1.0)
SIDEWAYS = ((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0))
UPRIGHT = np.eye(3)
# long axis (local z) along world y
ON_ITS_SIDE = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


# TYPED
@dataclass(frozen=True)
class Forcing:
    """What the culprit feels at one moment, on top of its own weight."""

    contacts: Sequence[Contact] = ()
    velocity: BodyVelocity = BodyVelocity()
    position_m: tuple[float, float, float] | None = None


# TYPED
@dataclass(frozen=True)
class Scenario:
    name: str
    culprit: ItemClass
    metric: Metric
    source: ContactSource | None
    # (seconds since the failure started, true limits, params) -> what the culprit feels
    force: Callable[[float, Limits, Params], Forcing]
    rotation: np.ndarray
    duration_s: float


def ramp(t: float, target: float, limits: Limits) -> float:
    """
    Purpose:    Loads slowly enough that the force-rate limit cannot trip by accident.
    Input:      t in s since the start. target load in N. limits, true limits of the item.
    Output:     Load at time t in N.
    Complexity: O(1) time, O(1) memory.
    Hazards:    None.
    """
    return min(target, SAFE_RATE * limits.max_force_rate_N_per_s * t)


def squeeze(
    total_N: float,  # noqa: N803
    normals: Sequence[tuple[float, float, float]],
    count: int,
    source: ContactSource,
) -> tuple[Contact, ...]:
    """
    Purpose:    Spreads a normal load over several equal contact points.
    Input:      total_N, sum of normal forces. normals, unit vectors used in turn, world frame.
                count of contact points. source of all of them.
    Output:     Contacts without shear.
    Complexity: O(count) time and memory.
    Hazards:    None.
    """
    return tuple(
        Contact(normals[i % len(normals)], total_N / count, 0.0, source) for i in range(count)
    )


def rest_contact(weight_N: float) -> Contact:  # noqa: N803
    """
    Purpose:    The floor carrying an item's own weight.
    Input:      weight_N, mass times gravity.
    Output:     One upward CONTAINER contact.
    Complexity: O(1) time, O(1) memory.
    Hazards:    None.
    """
    return Contact(UP, weight_N, 0.0, ContactSource.CONTAINER)


def _bag_cinch(t: float, lim: Limits, params: Params) -> Forcing:
    load = ramp(t, OVERLOAD * lim.max_total_normal_force_N, lim)
    return Forcing(squeeze(load, SIDEWAYS, 4, ContactSource.BAG_WALL))


def _end_press(t: float, lim: Limits, params: Params) -> Forcing:
    load = ramp(t, OVERLOAD * lim.max_axial_normal_force_N, lim)
    return Forcing(squeeze(load, (UP,), 4, ContactSource.NEIGHBOR_ITEM))


def _side_pinch(t: float, lim: Limits, params: Params) -> Forcing:
    load = ramp(t, OVERLOAD * lim.max_lateral_normal_force_N, lim)
    return Forcing(squeeze(load, SIDEWAYS, 4, ContactSource.GRIPPER))


def _hard_edge(t: float, lim: Limits, params: Params) -> Forcing:
    load = ramp(t, OVERLOAD * lim.max_peak_contact_force_N, lim)
    return Forcing(squeeze(load, SIDEWAYS, 1, ContactSource.NEIGHBOR_ITEM))


def _wall_drag(t: float, lim: Limits, params: Params) -> Forcing:
    shear = ramp(t, OVERLOAD * lim.max_shear_force_N, lim)
    pressure = lim.max_peak_contact_force_N / 4
    normal = ramp(t, pressure, lim)
    return Forcing((Contact(SIDEWAYS[0], normal, shear, ContactSource.BAG_WALL),))


def _fast_drop(t: float, lim: Limits, params: Params) -> Forcing:
    window = params.monitor.window_s
    spike = 1.3 * lim.max_force_rate_N_per_s * window if t < 2 * window else 0.0
    return Forcing(squeeze(spike, (UP,), 2, ContactSource.CONTAINER))


def _long_squash(t: float, lim: Limits, params: Params) -> Forcing:
    load = ramp(t, 0.85 * lim.max_total_normal_force_N, lim)
    return Forcing(squeeze(load, SIDEWAYS, 4, ContactSource.NEIGHBOR_ITEM))


def _roll_away(t: float, lim: Limits, params: Params) -> Forcing:
    speed = 1.5 * params.monitor.rolling_speed_m_per_s
    return Forcing(velocity=BodyVelocity((speed, 0.0, 0.0)))


def _outside_bag(t: float, lim: Limits, params: Params) -> Forcing:
    length, _, height = params.bag_size_m
    return Forcing(position_m=(length, 0.0, height / 2))


SCENARIOS = (
    Scenario(
        "bag cinch",
        ItemClass.TOMATO,
        Metric.TOTAL_NORMAL,
        ContactSource.BAG_WALL,
        _bag_cinch,
        UPRIGHT,
        1.0,
    ),
    Scenario(
        "side pinch",
        ItemClass.LOOSE_EGG,
        Metric.LATERAL_NORMAL,
        ContactSource.GRIPPER,
        _side_pinch,
        UPRIGHT,
        1.0,
    ),
    Scenario(
        "side pinch, lying",
        ItemClass.LOOSE_EGG,
        Metric.LATERAL_NORMAL,
        ContactSource.GRIPPER,
        _side_pinch,
        ON_ITS_SIDE,
        1.0,
    ),
    Scenario(
        "hard edge",
        ItemClass.ONION,
        Metric.PEAK_CONTACT,
        ContactSource.NEIGHBOR_ITEM,
        _hard_edge,
        UPRIGHT,
        1.0,
    ),
    Scenario(
        "wall drag",
        ItemClass.LOOSE_EGG,
        Metric.SHEAR,
        ContactSource.BAG_WALL,
        _wall_drag,
        UPRIGHT,
        1.0,
    ),
    Scenario(
        "fast drop",
        ItemClass.TOMATO,
        Metric.FORCE_RATE,
        ContactSource.CONTAINER,
        _fast_drop,
        UPRIGHT,
        1.0,
    ),
    Scenario(
        "long squash",
        ItemClass.TOILET_PAPER,
        Metric.BRUISE_DURATION,
        ContactSource.NEIGHBOR_ITEM,
        _long_squash,
        UPRIGHT,
        7.0,
    ),
    Scenario("roll away", ItemClass.ONION, Metric.OUT_OF_BOUNDS, None, _roll_away, UPRIGHT, 1.0),
    Scenario(
        "outside bag", ItemClass.ONION, Metric.OUT_OF_BOUNDS, None, _outside_bag, UPRIGHT, 1.0
    ),
)

# the egg must be given room in its total and peak limits, see the test
END_PRESS = Scenario(
    "end press",
    ItemClass.LOOSE_EGG,
    Metric.AXIAL_NORMAL,
    ContactSource.NEIGHBOR_ITEM,
    _end_press,
    UPRIGHT,
    1.0,
)


def frame(
    scenario: Scenario | None,
    items: Sequence,
    culprit_id: str,
    limits: Limits,
    params: Params,
    time_s: float,
) -> tuple[dict, dict, dict]:
    """
    Purpose:    One step_monitor() input: all items at rest, plus the forced failure on one.
    Input:      scenario, None for a quiet run. items of the order. culprit_id. limits, its true
                limits. params. time_s since the start of the run.
    Output:     (item_contacts, item_pose, item_vel), each keyed by item_id.
    Complexity: O(n) time and memory.
    Hazards:    Items overlap in space; the judge does not look at that.
    """
    settled = min(1.0, time_s / SETTLE_S)
    contacts, poses, vels = {}, {}, {}
    for item in items:
        weight = item.profile.mass_kg * params.gravity_m_per_s2
        contacts[item.item_id] = [rest_contact(weight * settled)]
        poses[item.item_id] = BodyPose((0.0, 0.0, max(item.profile.half_extents_m)))
        vels[item.item_id] = BodyVelocity()
    if scenario is not None:
        position = poses[culprit_id].position_m
        if time_s >= SETTLE_S:
            forcing = scenario.force(time_s - SETTLE_S, limits, params)
            contacts[culprit_id] += forcing.contacts
            vels[culprit_id] = forcing.velocity
            position = forcing.position_m or position
        poses[culprit_id] = BodyPose(position, scenario.rotation)
    return contacts, poses, vels


def _can_on_top(t: float, lim: Limits, params: Params) -> Forcing:
    can_weight = params.profiles[ItemClass.COKE_CAN].mass_kg * params.gravity_m_per_s2
    load = ramp(t, can_weight, lim)
    return Forcing((Contact(UP, load, 0.0, ContactSource.NEIGHBOR_ITEM), rest_contact(load)))


# a full can at rest on a lying egg: the egg feels the can from above and the floor from below
CAN_ON_EGG = Scenario(
    "can rests on egg",
    ItemClass.LOOSE_EGG,
    Metric.BRUISE_DURATION,
    ContactSource.CONTAINER,
    _can_on_top,
    ON_ITS_SIDE,
    3.0,
)
