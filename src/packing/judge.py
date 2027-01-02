"""
judge.py
What:  PhysicsJudge: gates each placement before motion, watches contact forces during motion.
Core:  evaluate_plan and its checks (_bounds_excess, _support_excess, _stack_excess,
       _impact_excess); _measure, _windowed, _main_source and _escaped for the monitor
Shell: start_episode, step_monitor (both change the judge's own per-episode memory)
Shapes: a standing item is a disc seen from above, of radius half_extents x. A lying one counts as
        the box around it. Round tops count as flat over the whole footprint, but one round top
        alone never carries an item, and a lying can is round on top.
Constants: heights closer than FLOAT_TOL_M count as equal, because that is float32 rounding.
        COM_SUPPORT_RATIO is geometry, not tunable: support on at least half a disc always
        reaches its centre. SINGLE_CONTACT metrics are judged by the worst single contact; all
        other loads are summed over the contacts.
"""

import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from packing.schema import (
    BagState,
    BodyPose,
    BodyVelocity,
    Contact,
    ContactSource,
    FaultReport,
    Item,
    ItemState,
    Limits,
    Metric,
    MonitorResult,
    Params,
    PlacedItem,
    PlanDecision,
    Shape,
    Status,
    TargetPose,
    Vec3,
    VetoReason,
)
from packing.shapes import LYING_RAD, half_box, has_flat_top, is_disc

FLOAT_TOL_M = float(np.finfo(np.float32).eps)
COM_SUPPORT_RATIO = 0.5
SINGLE_CONTACT = frozenset({Metric.PEAK_CONTACT, Metric.SHEAR})
SEVERITY = tuple(Status)
BAG_AT_REST = BodyPose((0.0, 0.0, 0.0))
NOT_MOVING = BodyVelocity()


# TYPED
class _Excess(NamedTuple):
    """One nominal limit a placement would break."""

    item_id: str
    value: float
    limit: float


# TYPED
class _Step(NamedTuple):
    """Loads on one item in one physics step, per contact and combined."""

    sources: list[ContactSource]
    by_contact: dict[Metric, list[float]]
    load: dict[Metric, float]


@dataclass
class _Track:
    """Memory of one item within an episode. history holds the last two windows."""

    item: Item
    limits: Limits
    history: list[_Step] = field(default_factory=list)
    state: ItemState = ItemState()


def _soft_ratio(item: Item, metric: Metric) -> float:
    """
    Purpose:    One place for the soft limit, so the gate and the monitor use the same one.
    Input:      item. metric.
    Output:     Share of the limit above which the bruise timer runs, in (0, 1].
    Complexity: O(1) time, O(1) memory.
    Hazards:    None.
    """
    return item.profile.soft_ratio_overrides.get(metric, item.profile.soft_ratio)


def _broken(item: Item, loads: Mapping[Metric, float], resting: bool = False) -> Iterator[_Excess]:
    """
    Purpose:    One comparison with the nominal limits, shared by the stack and impact checks.
    Input:      item. loads, metric -> estimated value in N or N/s. resting, True for a load that
                stays: it is held to the soft limit, because the bruise timer never stops.
    Output:     One _Excess per broken limit.
    Complexity: O(1) time, O(1) memory.
    Hazards:    Metrics the item has no limit for are skipped.
    """
    for metric, value in loads.items():
        limit = item.profile.nominal_limits.get(metric)
        if limit is None:
            continue
        allowed = limit * _soft_ratio(item, metric) if resting else limit
        if value > allowed:
            yield _Excess(item.item_id, value, allowed)


def _half_box(placed: PlacedItem) -> Vec3:
    """
    Purpose:    Short form of half_box() for an item at its pose.
    Input:      placed.
    Output:     Half sizes in m along bag x, y and z.
    Complexity: O(1) time, O(1) memory.
    Hazards:    None.
    """
    return half_box(placed.item.profile, placed.pose.yaw, placed.pose.tilt_rad)


def _by_direction(force: float, tilt_rad: float) -> dict[Metric, float]:
    """
    Purpose:    An egg is strong along its axis and weak across it, so its tilt decides.
    Input:      force in N, vertical. tilt_rad of the item that takes it.
    Output:     The whole force, and its parts along and across the item's axis, in N.
    Complexity: O(1) time, O(1) memory.
    Hazards:    None.
    """
    return {
        Metric.TOTAL_NORMAL: force,
        Metric.AXIAL_NORMAL: force * math.cos(tilt_rad),
        Metric.LATERAL_NORMAL: force * math.sin(tilt_rad),
    }


def _segment_area(radius: float, other: float, distance: float) -> float:
    """
    Purpose:    One of the two circle segments that form the overlap of two discs.
    Input:      radius of the disc it is cut from, other radius, distance of centres, all in m.
    Output:     Area in m^2.
    Complexity: O(1) time, O(1) memory.
    Hazards:    Only for discs whose edges cross. The clamp keeps rounding out of acos.
    """
    cosine = (distance**2 + radius**2 - other**2) / (2 * distance * radius)
    half_angle = math.acos(max(-1.0, min(1.0, cosine)))
    return radius**2 * (half_angle - math.sin(2 * half_angle) / 2)


def _overlap_ratio(upper: PlacedItem, lower: PlacedItem) -> float:
    """
    Purpose:    How much of an item rests on the one below; also splits its weight.
    Input:      upper, lower, two placed items.
    Output:     Area shared by the two footprints / area of the upper one, 0 to 1.
    Complexity: O(1) time, O(1) memory.
    Hazards:    Heights are not checked here. Real contact on a round top is one point. If one
                of the two lies, both count as boxes, as in the placer.
    """
    if not all(is_disc(p.item.profile, p.pose.tilt_rad) for p in (upper, lower)):
        offsets = (upper.pose.x - lower.pose.x, upper.pose.y - lower.pose.y)
        ratio = 1.0
        for a, b, offset in zip(_half_box(upper), _half_box(lower), offsets, strict=False):
            ratio *= min(max(a + b - abs(offset), 0.0), 2 * min(a, b)) / (2 * a)
        return ratio
    r, s = upper.item.profile.half_extents_m[0], lower.item.profile.half_extents_m[0]
    d = math.hypot(upper.pose.x - lower.pose.x, upper.pose.y - lower.pose.y)
    if d >= r + s:
        return 0.0
    if d <= abs(r - s):
        return min(1.0, (s / r) ** 2)
    return (_segment_area(r, s, d) + _segment_area(s, r, d)) / (math.pi * r**2)


def _supporters(upper: PlacedItem, placed: Iterable[PlacedItem]) -> list[tuple[PlacedItem, float]]:
    """
    Purpose:    Finds what an item stands on, for the support, stack and impact checks.
    Input:      upper, the item. placed, all items that may be under it.
    Output:     (item below, overlap ratio) pairs. Empty if upper is on the floor or floating.
    Complexity: O(n) time, O(n) memory.
    Hazards:    Tops must equal the bottom within FLOAT_TOL_M; a small gap is no support.
    """
    bottom = upper.pose.z - _half_box(upper)[2]
    if bottom <= FLOAT_TOL_M:
        return []
    pairs = (
        (p, _overlap_ratio(upper, p))
        for p in placed
        if abs(p.pose.z + _half_box(p)[2] - bottom) <= FLOAT_TOL_M
    )
    return [(p, ratio) for p, ratio in pairs if ratio > 0]


def _bounds_excess(new: PlacedItem, size_m: Vec3) -> Iterator[_Excess]:
    """
    Purpose:    Keeps the whole item inside the bag.
    Input:      new, item at its target pose. size_m, inner bag size.
    Output:     One _Excess in m per crossed wall, rim or floor. value is the reach of the item
                from the bag axis (walls), up from the floor (rim) or down from the rim (floor).
    Complexity: O(1) time, O(1) memory.
    Hazards:    The negated test also refuses a NaN pose.
    """
    pose, (half_x, half_y, half_height) = new.pose, _half_box(new)
    length, width, height = size_m
    reaches = (
        (abs(pose.x) + half_x, length / 2),
        (abs(pose.y) + half_y, width / 2),
        (pose.z + half_height, height),
        (height - (pose.z - half_height), height),
    )
    for reach, limit in reaches:
        if not reach <= limit + FLOAT_TOL_M:
            yield _Excess(new.item.item_id, reach, limit)


def _support_excess(
    new: PlacedItem, placed: Iterable[PlacedItem], min_ratio: float, max_lean_rad: float
) -> Iterator[_Excess]:
    """
    Purpose:    Refuses poses where the item would tip, fall or roll off a round top.
    Input:      new, item at its target pose. placed, items in the bag. min_ratio, 0 to 1.
                max_lean_rad, most an item may be off standing or lying.
    Output:     One _Excess: the angle in rad if the item leans too much, else the supported
                part of its footprint if that is too small; value < limit in that case.
    Complexity: O(n) time, O(n) memory.
    Hazards:    A support that misses the centre of mass fits in half the disc, so a ratio of at
                least COM_SUPPORT_RATIO also proves that the centre is supported. A min_ratio
                below that has no effect. In simulation items rolled off a single round top, so
                it counts as no support. Several round tops together are allowed, but that case
                was never simulated, and neither was a lying item on top of another one.
    """
    profile, tilt = new.item.profile, new.pose.tilt_rad
    lean = 0.0 if profile.shape is Shape.SPHERE else min(tilt, LYING_RAD - tilt)
    if lean > max_lean_rad:
        yield _Excess(new.item.item_id, lean, max_lean_rad)
        return
    on_floor = new.pose.z - _half_box(new)[2] <= FLOAT_TOL_M
    below = _supporters(new, placed)
    ratio = 1.0 if on_floor else sum(part for _, part in below)
    if len(below) == 1:
        only = below[0][0]
        if not has_flat_top(only.item.profile, only.pose.tilt_rad):
            ratio = 0.0
    needed = max(min_ratio, COM_SUPPORT_RATIO)
    if ratio < needed:
        yield _Excess(new.item.item_id, ratio, needed)


def _stack_excess(
    new: PlacedItem, placed: Sequence[PlacedItem], gravity: float
) -> Iterator[_Excess]:
    """
    Purpose:    Finds items that would be crushed by the resting weight above them.
    Input:      new, item at its target pose. placed, items in the bag. gravity in m/s^2.
    Output:     One _Excess in N per broken soft limit. Total and axial add the load from above
                and the reaction from below, as step_monitor() will measure them. Peak sees each
                pair of touching items (or item and floor) as one contact, on both of its sides.
    Complexity: O(n^2) time, O(n) memory.
    Hazards:    Top-down order works because an item's centre is above those of its supporters.
                Load on a standing egg is axial, on a lying one lateral.
    """
    above = {p.item.item_id: 0.0 for p in (*placed, new)}
    for p in sorted((*placed, new), key=lambda p: p.pose.z, reverse=True):
        reaction = above[p.item.item_id] + p.item.profile.mass_kg * gravity
        load = above[p.item.item_id] + reaction
        yield from _broken(p.item, _by_direction(load, p.pose.tilt_rad), True)
        below = _supporters(p, placed)
        if not below:
            yield from _broken(p.item, {Metric.PEAK_CONTACT: reaction}, True)
        area = sum(part for _, part in below)
        for lower, part in below:
            share = reaction * part / area
            above[lower.item.item_id] += share
            yield from _broken(p.item, {Metric.PEAK_CONTACT: share}, True)
            yield from _broken(lower.item, {Metric.PEAK_CONTACT: share}, True)


def _impact_excess(
    new: PlacedItem, placed: Iterable[PlacedItem], speed: float, window_s: float
) -> Iterator[_Excess]:
    """
    Purpose:    Finds items that the landing itself would break; slowing down helps here.
    Input:      new, item at its target pose. placed, items in the bag. speed in m/s.
                window_s, length of the monitor window.
    Output:     One _Excess in N or N/s per broken limit of the new item or one it lands on.
    Complexity: O(n) time, O(n) memory.
    Hazards:    Spring model: peak force v * sqrt(k * m), with k of both bodies in series (the
                floor is rigid). It is reached after a quarter period, pi/2 * sqrt(m / k).
                step_monitor() sees force rate as a change over one window, so a faster rise is
                spread over window_s here too. The peak force is not averaged, which is stricter
                than the monitor. With several supporters each one is taken to be hit alone,
                since one always touches first. The resting weight is left to _stack_excess().
    """
    profile = new.item.profile
    for body in [lower for lower, _ in _supporters(new, placed)] or [None]:
        stiffness = profile.stiffness_N_per_m
        if body is not None:
            other = body.item.profile.stiffness_N_per_m
            stiffness = stiffness * other / (stiffness + other)
        force = speed * math.sqrt(stiffness * profile.mass_kg)
        rise_s = math.pi / 2 * math.sqrt(profile.mass_kg / stiffness)
        loads = {Metric.PEAK_CONTACT: force, Metric.FORCE_RATE: force / max(rise_s, window_s)}
        for hit in (new,) if body is None else (new, body):
            yield from _broken(hit.item, loads | _by_direction(force, hit.pose.tilt_rad))


def _measure(contacts: Sequence[Contact], rotation: np.ndarray, brittle: bool) -> _Step:
    """
    Purpose:    Turns the contacts of one step into the loads that have limits.
    Input:      contacts on one item. rotation (3, 3), body to world. brittle, True if the item
                has axial and lateral limits.
    Output:     _Step in N. Axial and lateral only if brittle.
    Complexity: O(c) time, O(c) memory.
    Hazards:    AssertionError on a NaN, infinite or negative load: the solver blew up, and
                comparisons with NaN would never trip.
    """
    normal = [c.normal_force_N for c in contacts]
    by_contact = {
        Metric.TOTAL_NORMAL: normal,
        Metric.PEAK_CONTACT: normal,
        Metric.SHEAR: [c.shear_force_N for c in contacts],
    }
    if brittle:
        n_local = np.array([c.normal_world for c in contacts]).reshape(-1, 3) @ rotation
        axial, lateral = np.abs(n_local[:, 2]), np.hypot(n_local[:, 0], n_local[:, 1])
        by_contact[Metric.AXIAL_NORMAL] = np.multiply(normal, axial).tolist()
        by_contact[Metric.LATERAL_NORMAL] = np.multiply(normal, lateral).tolist()
    # NEGATIVE SPACE
    assert all(0 <= v < math.inf for parts in by_contact.values() for v in parts), by_contact
    load = {
        m: max(parts, default=0.0) if m in SINGLE_CONTACT else sum(parts)
        for m, parts in by_contact.items()
    }
    return _Step([c.source for c in contacts], by_contact, load)


def _windowed(history: Sequence[_Step], steps: int, dt: float) -> dict[Metric, float]:
    """
    Purpose:    Filters solver noise, so one touchdown step cannot trip a limit.
    Input:      history, newest last. steps in one window. dt in s.
    Output:     Metric -> mean load over the window in N, plus FORCE_RATE in N/s: how much the
                mean total grew since one window ago, divided by the window length.
    Complexity: O(w) time, O(w) memory.
    Hazards:    Steps before the episode count as zero load, so a young window reads low.
                Falling force gives rate 0. A bounce shorter than the window reads lower than
                its peak / window. Assumes dt is the same in every step.
    """
    recent, older = history[-steps:], history[-2 * steps : -steps]
    values = {m: sum(s.load[m] for s in recent) / steps for m in recent[-1].load}
    before = sum(s.load[Metric.TOTAL_NORMAL] for s in older) / steps
    growth = max(0.0, values[Metric.TOTAL_NORMAL] - before)
    values[Metric.FORCE_RATE] = growth / (steps * dt)
    return values


def _main_source(history: Sequence[_Step], steps: int, metric: Metric) -> ContactSource:
    """
    Purpose:    Tells the fault report what pushed on the item. Never used for decisions.
    Input:      history, newest last. steps in one window. metric, a load or FORCE_RATE.
    Output:     Source with the largest single contact (peak, shear), the largest sum (total,
                axial, lateral) or the largest growth of its sum (force rate).
    Complexity: O(c * w) time, O(w) memory. Called only when a limit is exceeded.
    Hazards:    Meaningless if nothing touched the item within the window.
    """
    share = dict.fromkeys(ContactSource, 0.0)
    is_rate = metric is Metric.FORCE_RATE
    key = Metric.TOTAL_NORMAL if is_rate else metric
    older = history[-2 * steps : -steps] if is_rate else ()
    for sign, part in ((1, history[-steps:]), (-1, older)):
        for step in part:
            for source, load in zip(step.sources, step.by_contact[key], strict=True):
                if metric in SINGLE_CONTACT:
                    share[source] = max(share[source], load)
                else:
                    share[source] += sign * load
    return max(share, key=share.get)


def _inside(point: Iterable[float], size_m: Vec3, z_margin_m: float = 0.0) -> bool:
    """
    Purpose:    Same box test for the bag and the staging area.
    Input:      point, x y z in m from the centre of the box floor. size_m of the box.
                z_margin_m, extra room below and above.
    Output:     True if the point is in the box.
    Complexity: O(1) time, O(1) memory.
    Hazards:    A NaN point is outside.
    """
    (x, y, z), (length, width, height) = point, size_m
    in_plan = abs(x) <= length / 2 and abs(y) <= width / 2
    return in_plan and -z_margin_m <= z <= height + z_margin_m


def _escaped(
    item: Item,
    contacts: Sequence[Contact],
    pose: BodyPose,
    vel: BodyVelocity,
    bag_pose: BodyPose,
    bag_vel: BodyVelocity,
    params: Params,
) -> bool:
    """
    Purpose:    Catches an item that left the workspace or rolls away.
    Input:      item. contacts on it. pose and vel of item and bag, world frame. params.
    Output:     True if the item centre is in neither the bag nor the staging area, or if it
                touches something and moves sideways faster than rolling_speed_m_per_s.
    Complexity: O(c) time, O(1) memory.
    Hazards:    Do not ask for an item the gripper holds. In the bag, speed is relative to the
                bag at that point, so a lifted or turning bag is no roll.
    """
    position, area = np.array(pose.position_m), params.staging_area
    offset = position - bag_pose.position_m
    in_bag = _inside((offset @ bag_pose.rotation).tolist(), params.bag_size_m)
    on_table = (position - area.center_m).tolist()
    if not in_bag and not _inside(on_table, area.size_m, max(item.profile.half_extents_m)):
        return True
    vx, vy, _ = vel.linear_m_per_s
    if in_bag:
        (bx, by, _), (wx, wy, wz) = bag_vel.linear_m_per_s, bag_vel.angular_rad_per_s
        rx, ry, rz = offset.tolist()
        vx -= bx + wy * rz - wz * ry
        vy -= by + wz * rx - wx * rz
    return bool(contacts) and math.hypot(vx, vy) > params.monitor.rolling_speed_m_per_s


class PhysicsJudge:
    """Knows nominal limits always, and one episode's true limits after start_episode()."""

    def __init__(self, params: Params) -> None:
        """
        Purpose:    One judge for the gate before motion and the monitor during it.
        Input:      params from params.yaml.
        Output:     None.
        Complexity: O(1) time, O(1) memory.
        Hazards:    evaluate_plan() works at once; step_monitor() needs start_episode() first.
        """
        self._params = params
        self._tracks: dict[str, _Track] | None = None
        self._time_s = 0.0

    def evaluate_plan(
        self,
        item: Item,
        target_pose: TargetPose,
        current_bag_state: BagState,
        approach_speed: float,
    ) -> PlanDecision:
        """
        Purpose:    Predicts, before the arm moves, whether a placement would break something.
        Input:      item to place. target_pose in the bag frame. current_bag_state before it.
                    approach_speed in m/s at touchdown.
        Output:     PlanDecision: approved, or a veto with reason, item, value and limit.
        Complexity: O(n^2) time, O(n) memory for n placed items.
        Hazards:    ValueError if approach_speed is not positive. Uses nominal limits only.
        """
        # CONTRACT
        if not 0 < approach_speed < math.inf:
            raise ValueError(f"approach_speed must be positive, got {approach_speed}")
        params, placed = self._params, current_bag_state.placed
        new, window_s = PlacedItem(item, target_pose), params.monitor.window_s
        min_ratio, max_lean = params.planning.min_support_ratio, params.planning.max_lean_rad
        checks = (
            (VetoReason.OUT_OF_BOUNDS, _bounds_excess(new, current_bag_state.size_m)),
            (VetoReason.UNSTABLE_SUPPORT, _support_excess(new, placed, min_ratio, max_lean)),
            (VetoReason.STACK_OVERLOAD, _stack_excess(new, placed, params.gravity_m_per_s2)),
            (VetoReason.IMPACT_TOO_HIGH, _impact_excess(new, placed, approach_speed, window_s)),
        )
        for reason, found in checks:
            worst = max(found, key=lambda e: e.value / e.limit, default=None)
            if worst is not None:
                return PlanDecision(False, reason, *worst)
        return PlanDecision(True)

    def start_episode(self, items: Iterable[Item], true_limits: Mapping[str, Limits]) -> None:
        """
        Purpose:    Clears all windows, timers and faults, and loads the hidden limits.
        Input:      items of the order. true_limits from sample_true_limits(), by item_id.
        Output:     None.
        Complexity: O(n) time, O(n) memory.
        Hazards:    KeyError if an item has no true limits.
        """
        self._tracks = {i.item_id: _Track(i, true_limits[i.item_id]) for i in items}
        self._time_s = 0.0

    def step_monitor(
        self,
        item_contacts: Mapping[str, Sequence[Contact]],
        item_pose: Mapping[str, BodyPose],
        item_vel: Mapping[str, BodyVelocity],
        dt: float,
        bag_pose: BodyPose | None = None,
        bag_vel: BodyVelocity | None = None,
    ) -> MonitorResult:
        """
        Purpose:    Catches a rupture within one step, and warns early so control can yield.
        Input:      All three mappings are keyed by item_id, world frame, one physics step.
                    item_pose lists every item to check; one without contacts may be missing
                    from item_contacts. dt in s.
                    bag_pose is the pose of the bag frame, bag_vel its velocity. Pass both while
                    the bag moves (the lift); None means the bag rests at the world origin.
        Output:     MonitorResult with the worst status, all states and the new faults.
        Complexity: O(c + n * w) time, O(n * w) memory; c contacts, w steps in the window.
        Hazards:    RuntimeError before start_episode(). ValueError if dt is not positive.
                    An item with a GRIPPER contact is held, so bounds and rolling are skipped,
                    for one more window after the last such contact.
        """
        # CONTRACT
        if self._tracks is None:
            raise RuntimeError("call start_episode() before step_monitor()")
        if not 0 < dt < math.inf:
            raise ValueError(f"dt must be positive, got {dt}")
        self._time_s += dt
        bag = (bag_pose or BAG_AT_REST, bag_vel or NOT_MOVING)
        faults = []
        for item_id, pose in item_pose.items():
            track = self._tracks[item_id]
            if track.state.status is not Status.RUPTURE:
                contacts = item_contacts.get(item_id, ())
                fault = self._step_item(track, contacts, pose, item_vel[item_id], bag, dt)
                if fault is not None:
                    faults.append(fault)
        states = {item_id: track.state for item_id, track in self._tracks.items()}
        worst = max((s.status for s in states.values()), key=SEVERITY.index, default=Status.OK)
        return MonitorResult(worst, states, tuple(faults))

    def _step_item(
        self,
        track: _Track,
        contacts: Sequence[Contact],
        pose: BodyPose,
        vel: BodyVelocity,
        bag: tuple[BodyPose, BodyVelocity],
        dt: float,
    ) -> FaultReport | None:
        """
        Purpose:    Advances window, bruise timer and status of one item by one step.
        Input:      track, changed in place. contacts, pose and vel of the item. bag, its pose
                    and velocity. dt in s.
        Output:     FaultReport if the item broke in this step, else None.
        Complexity: O(c + w) time, O(w) memory; O(c * w) time while a limit is exceeded.
        Hazards:    Not for an item that already ruptured. If a load limit and the bounds break
                    in the same step, the load is reported, since only it has a value.
        """
        params, profile, limits, old = self._params, track.item.profile, track.limits, track.state
        steps = max(1, round(params.monitor.window_s / dt))
        step = _measure(contacts, pose.rotation, limits.max_axial_normal_force_N is not None)
        track.history.append(step)
        del track.history[: -2 * steps]

        values = _windowed(track.history, steps, dt)
        hard = {m: v / limits.get(m) for m, v in values.items()}
        soft = {m: r / _soft_ratio(track.item, m) for m, r in hard.items()}
        exceeded = [m for m in soft if soft[m] > 1]
        squeezed = [m for m in exceeded if m is not Metric.FORCE_RATE]
        timer_s = max(0.0, old.soft_exceed_duration_s + (dt if squeezed else -dt))
        values[Metric.BRUISE_DURATION] = timer_s
        hard[Metric.BRUISE_DURATION] = timer_s / limits.max_soft_duration_s
        broken = [m for m in hard if hard[m] > 1]
        held = any(ContactSource.GRIPPER in s.sources for s in track.history[-steps:])

        status, metric, source = Status.OK, None, None
        if broken:
            status, metric = Status.RUPTURE, max(broken, key=hard.get)
        elif not held and _escaped(track.item, contacts, pose, vel, *bag, params):
            status, metric = Status.RUPTURE, Metric.OUT_OF_BOUNDS
        elif exceeded:
            status, metric = Status.WARNING, max(exceeded, key=soft.get)
        if metric not in (None, Metric.OUT_OF_BOUNDS):
            bruised = metric is Metric.BRUISE_DURATION
            cause = max(squeezed, key=soft.get) if bruised else metric
            source = _main_source(track.history, steps, cause)

        track.state = ItemState(
            status=status,
            tripped_metric=metric,
            contact_source=source,
            soft_exceed_duration_s=timer_s,
            raw_peak_normal_N=max(old.raw_peak_normal_N, step.load[Metric.PEAK_CONTACT]),
            raw_peak_shear_N=max(old.raw_peak_shear_N, step.load[Metric.SHEAR]),
        )
        if status is not Status.RUPTURE:
            return None
        return FaultReport(
            item_id=track.item.item_id,
            cls=profile.cls,
            tripped_metric=metric,
            contact_source=source,
            value=values.get(metric),
            limit=limits.get(metric),
            raw_peak_normal_N=track.state.raw_peak_normal_N,
            raw_peak_shear_N=track.state.raw_peak_shear_N,
            time_s=self._time_s,
        )
