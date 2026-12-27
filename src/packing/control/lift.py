"""
lift.py
What:  Compliant quasi-static bag lift: tells the arm where the bag handle should be next.
Core:  next_speed, admittance_step
Shell: load_lift_params, LiftController.step (changes the controller's own memory)
Values: ARRIVAL_TOLERANCE_M is tiny, because the speed is already near zero at the target.
        RESUME_PHASE: a retreat loses the tension or the height, so SETTLE and HOLD go back
        one step.
"""

import math
from dataclasses import dataclass, fields
from enum import StrEnum
from pathlib import Path

import numpy as np
import yaml

from packing.schema import Status, Vec3, _block

ARRIVAL_TOLERANCE_M = 1e-12


# TYPED
class LiftPhase(StrEnum):
    GATHER = "gather"
    PRETENSION = "pretension"
    SETTLE = "settle"
    LIFT = "lift"
    HOLD = "hold"
    LOWER = "lower"
    LIFTED = "lifted"
    LOWERED = "lowered"
    HALTED = "halted"


FINAL_PHASES = frozenset({LiftPhase.LIFTED, LiftPhase.LOWERED, LiftPhase.HALTED})
YIELDING_PHASES = frozenset(
    {LiftPhase.PRETENSION, LiftPhase.SETTLE, LiftPhase.LIFT, LiftPhase.HOLD}
)
RESUME_PHASE = {LiftPhase.SETTLE: LiftPhase.PRETENSION, LiftPhase.HOLD: LiftPhase.LIFT}


@dataclass(frozen=True)
class LiftParams:
    """Block tunable.lift of params.yaml."""

    gather_speed_m_per_s: float
    tension_speed_m_per_s: float
    lift_speed_m_per_s: float
    max_accel_m_per_s2: float
    lift_height_m: float
    tension_ratio: float
    max_tension_travel_m: float
    settle_s: float
    hold_s: float
    virtual_mass_kg: float
    virtual_damping_N_s_per_m: float  # noqa: N815
    virtual_stiffness_N_per_m: float  # noqa: N815
    max_offset_m: float
    lateral_deadband_N: float  # noqa: N815
    overload_ratio: float
    yield_speed_m_per_s: float
    yield_distance_m: float
    slowdown: float
    max_yields: int
    min_rise_ratio: float
    hand_radius_m: float
    max_grip_error_m: float

    def __post_init__(self) -> None:
        """
        Purpose:    Stops a bad params.yaml before the arm moves.
        Input:      None.
        Output:     None.
        Complexity: O(fields) time, O(1) memory.
        Hazards:    ValueError on a negative or non-finite value, on a zero where none is
                    allowed, and on ratios in the wrong order.
        """
        # CONTRACT
        may_be_zero = {"settle_s", "hold_s", "lateral_deadband_N", "max_offset_m", "max_yields"}
        for f in fields(self):
            value = getattr(self, f.name)
            if not math.isfinite(value) or value < 0 or (value == 0 and f.name not in may_be_zero):
                raise ValueError(f"lift.{f.name} is out of range: {value}")
        if max(self.slowdown, self.min_rise_ratio) > 1:
            raise ValueError("lift.slowdown and lift.min_rise_ratio must be in (0, 1]")
        if not self.tension_ratio <= 1 < self.overload_ratio:
            raise ValueError("lift needs tension_ratio <= 1 < overload_ratio")


def load_lift_params(path: str | Path) -> LiftParams:
    """
    Purpose:    Reads the lift numbers, so none of them sits in the code.
    Input:      path to params.yaml.
    Output:     LiftParams, validated.
    Complexity: O(file size) time and memory.
    Hazards:    KeyError or TypeError on missing or unknown keys, ValueError on bad values.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return LiftParams(**_block(raw["tunable"]["lift"]))


def next_speed(speed: float, remaining: float, cap: float, max_accel: float, dt: float) -> float:
    """
    Purpose:    Low acceleration keeps the hanging bag from swinging and shearing its items.
    Input:      speed now, m/s, signed. remaining signed distance to the target, m.
                cap, highest speed, m/s; 0 means brake. max_accel in m/s^2. dt in s.
    Output:     Signed speed for this step, m/s. Always leaves room to stop at the target.
    Complexity: O(1) time, O(1) memory.
    Hazards:    A target moved closer than the braking distance is overshot, then approached
                again from the other side.
    """
    can_stop = max_accel * (math.sqrt(dt * dt + 2 * abs(remaining) / max_accel) - dt)
    wanted = math.copysign(min(cap, can_stop), remaining)
    change = max_accel * dt
    return min(max(wanted, speed - change), speed + change)


def admittance_step(
    offset: np.ndarray, velocity: np.ndarray, force: np.ndarray, params: LiftParams, dt: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Purpose:    Makes the handle give way like a spring instead of fighting the bag.
    Input:      offset (3,) m and velocity (3,) m/s of the virtual mass. force (3,) N on it.
                params with its mass, damping, stiffness and offset limit. dt in s.
    Output:     New offset (3,) m, no longer than max_offset_m, and new velocity (3,) m/s.
    Complexity: O(1) time, O(1) memory.
    Hazards:    At the limit the virtual mass stops dead, so the offset speed can jump.
    """
    mass = params.virtual_mass_kg
    push = velocity + dt / mass * (force - params.virtual_stiffness_N_per_m * offset)
    velocity = push / (1 + dt / mass * params.virtual_damping_N_s_per_m)
    offset = offset + dt * velocity
    length = float(np.linalg.norm(offset))
    if length > params.max_offset_m:
        return offset * (params.max_offset_m / length), np.zeros_like(velocity)
    return offset, velocity


class LiftController:
    """
    One lift. The path is a line to the point over the bag, then straight up from there.
    _path: m along the gather line in GATHER, height in m above gathered_m afterwards.
    _yield_top: highest path value of the running yield; None when not yielding.
    """

    def __init__(
        self,
        params: LiftParams,
        park_m: Vec3,
        gathered_m: Vec3,
        expected_weight_N: float,  # noqa: N803
    ) -> None:
        """
        Purpose:    Prepares one lift of one packed bag.
        Input:      params. park_m and gathered_m, handle positions in the world frame; at
                    gathered_m the straps are just taut. expected_weight_N of bag plus items.
        Output:     None.
        Complexity: O(1) time, O(1) memory.
        Hazards:    ValueError on a weight that is not positive or a position that is not finite.
        """
        self._park = np.array(park_m, dtype=float)
        self._gathered = np.array(gathered_m, dtype=float)
        # CONTRACT
        if not (math.isfinite(expected_weight_N) and expected_weight_N > 0):
            raise ValueError(f"expected weight must be positive, got {expected_weight_N}")
        if not np.isfinite([self._park, self._gathered]).all():
            raise ValueError("handle positions must be finite")
        self._params = params
        self._weight = expected_weight_N
        self._gather_length = float(np.linalg.norm(self._gathered - self._park))
        self._phase = LiftPhase.GATHER
        self._path = 0.0
        self._speed = 0.0
        self._lift_target = 0.0
        self._timer = 0.0
        self._yields = 0
        self._yield_top: float | None = None
        self._offset = np.zeros(3)
        self._offset_velocity = np.zeros(3)
        self._reference: Vec3 = tuple(self._park.tolist())

    @property
    def phase(self) -> LiftPhase:
        """
        Purpose:    Lets the runner log and test where the lift is.
        Input:      None.
        Output:     LiftPhase. A yield keeps the phase it interrupted.
        Complexity: O(1) time, O(1) memory.
        Hazards:    None.
        """
        return self._phase

    @property
    def finished(self) -> bool:
        """
        Purpose:    Tells the runner when to stop.
        Input:      None.
        Output:     True once LIFTED, LOWERED or HALTED.
        Complexity: O(1) time, O(1) memory.
        Hazards:    True does not mean success; look at phase.
        """
        return self._phase in FINAL_PHASES

    @property
    def yields(self) -> int:
        """
        Purpose:    Shows how often the lift had to back off.
        Input:      None.
        Output:     Number of yields so far, at most max_yields.
        Complexity: O(1) time, O(1) memory.
        Hazards:    The trigger that ends in LOWER is not counted.
        """
        return self._yields

    def step(self, status: Status, handle_force_N: Vec3, dt: float) -> Vec3:  # noqa: N803
        """
        Purpose:    Lifts slowly, and backs off when the judge or the handle force says so.
        Input:      status, worst status from step_monitor(). handle_force_N, force of the bag on
                    the handle, world frame; a hanging bag of weight W gives (0, 0, -W). dt in s.
        Output:     Handle position reference, m, world frame.
        Complexity: O(1) time, O(1) memory.
        Hazards:    ValueError on a bad dt or force. Once finished, the reference stays frozen.
                    WARNING and load are ignored in GATHER, where the straps are slack.
        """
        force = np.array(handle_force_N, dtype=float)
        # CONTRACT
        if not (math.isfinite(dt) and dt > 0):
            raise ValueError(f"dt must be positive, got {dt}")
        if force.shape != self._offset.shape or not np.isfinite(force).all():
            raise ValueError(f"handle force must be 3 finite numbers, got {handle_force_N}")
        if self.finished:
            return self._reference
        if status is Status.RUPTURE:
            self._phase = LiftPhase.HALTED
            return self._reference
        load = -float(force[2])
        excess = max(0.0, load - self._params.overload_ratio * self._weight)
        self._advance(status is Status.WARNING or excess > 0, load, dt)
        self._offset, self._offset_velocity = admittance_step(
            self._offset, self._offset_velocity, self._yield_force(force, excess), self._params, dt
        )
        position = self._path_point() + self._offset
        # NEGATIVE SPACE
        assert np.isfinite(position).all(), "handle reference is not finite"
        self._reference = tuple(position.tolist())
        return self._reference

    def _yield_force(self, force: np.ndarray, excess: float) -> np.ndarray:
        """
        Purpose:    Picks the part of the handle force that the handle should give way to.
        Input:      force (3,) N on the handle. excess, N of downward load above the limit.
        Output:     (3,) N: sideways pull beyond the deadband, and the excess downward.
        Complexity: O(1) time, O(1) memory.
        Hazards:    The normal bag weight is left out on purpose, or the handle would sag.
        """
        lateral = math.hypot(force[0], force[1])
        beyond = max(0.0, lateral - self._params.lateral_deadband_N)
        scale = beyond / lateral if beyond > 0 else 0.0
        return np.array([force[0] * scale, force[1] * scale, -excess])

    def _path_point(self) -> np.ndarray:
        """
        Purpose:    Turns the one path number into a place for the handle.
        Input:      None.
        Output:     (3,) m, world frame, without the admittance offset.
        Complexity: O(1) time, O(1) memory.
        Hazards:    None.
        """
        if self._phase is LiftPhase.GATHER:
            part = self._path / self._gather_length if self._gather_length > 0 else 1.0
            return self._park + part * (self._gathered - self._park)
        return self._gathered + np.array([0.0, 0.0, self._path])

    def _drive(self, target: float, cap: float, dt: float) -> bool:
        """
        Purpose:    The only place where the path moves, so the acceleration limit always holds.
        Input:      target on the path, m. cap, highest speed, m/s; 0 brakes. dt in s.
        Output:     True once the target is reached.
        Complexity: O(1) time, O(1) memory.
        Hazards:    None.
        """
        self._speed = next_speed(
            self._speed, target - self._path, cap, self._params.max_accel_m_per_s2, dt
        )
        self._path += self._speed * dt
        return abs(target - self._path) < ARRIVAL_TOLERANCE_M

    def _enter(self, phase: LiftPhase) -> None:
        """
        Purpose:    Starts a phase with a fresh timer.
        Input:      phase to enter.
        Output:     None.
        Complexity: O(1) time, O(1) memory.
        Hazards:    None.
        """
        self._phase = phase
        self._timer = 0.0

    def _advance(self, triggered: bool, load: float, dt: float) -> None:
        """
        Purpose:    Moves the path one step: gather, tension, settle, lift, hold, or back off.
        Input:      triggered, True on a WARNING or an overload. load, downward N. dt in s.
        Output:     None.
        Complexity: O(1) time, O(1) memory.
        Hazards:    None.
        """
        p = self._params
        if triggered and self._yield_top is None and self._phase in YIELDING_PHASES:
            if self._yields == p.max_yields:
                self._enter(LiftPhase.LOWER)
            else:
                self._yields += 1
                self._yield_top = self._path
        if self._yield_top is not None:
            self._retreat(triggered, dt)
            return
        slower = p.slowdown**self._yields
        self._timer += dt
        match self._phase:
            case LiftPhase.GATHER:
                if self._drive(self._gather_length, p.gather_speed_m_per_s, dt):
                    self._path = self._speed = 0.0
                    self._enter(LiftPhase.PRETENSION)
            case LiftPhase.PRETENSION:
                top = self._drive(p.max_tension_travel_m, p.tension_speed_m_per_s * slower, dt)
                if top or load >= p.tension_ratio * self._weight:
                    self._enter(LiftPhase.SETTLE)
            case LiftPhase.SETTLE:
                self._drive(self._path, 0.0, dt)
                if self._speed == 0 and self._timer >= p.settle_s:
                    self._lift_target = self._path + p.lift_height_m
                    self._enter(LiftPhase.LIFT)
            case LiftPhase.LIFT:
                if self._drive(self._lift_target, p.lift_speed_m_per_s * slower, dt):
                    self._enter(LiftPhase.HOLD)
            case LiftPhase.HOLD:
                self._drive(self._lift_target, p.lift_speed_m_per_s * slower, dt)
                if self._timer >= p.hold_s:
                    self._enter(LiftPhase.LIFTED)
            case LiftPhase.LOWER:
                if self._drive(0.0, p.yield_speed_m_per_s, dt):
                    self._enter(LiftPhase.LOWERED)

    def _retreat(self, triggered: bool, dt: float) -> None:
        """
        Purpose:    Backs off so the squeeze or snag can let go before the lift goes on.
        Input:      triggered, True while the cause is still there. dt in s.
        Output:     None.
        Complexity: O(1) time, O(1) memory.
        Hazards:    If the cause is still there with the bag back down, the lift gives up.
        """
        bottom = self._drive(0.0, self._params.yield_speed_m_per_s, dt)
        self._yield_top = max(self._yield_top, self._path)
        far_enough = self._yield_top - self._path >= self._params.yield_distance_m
        if triggered and bottom:
            self._yield_top = None
            self._enter(LiftPhase.LOWER)
        elif not triggered and (bottom or far_enough):
            self._yield_top = None
            self._enter(RESUME_PHASE.get(self._phase, self._phase))
