"""
scripted.py
What:  Scripted pick and place: hover, descend, close, lift, carry, lower, release, retreat.
       It feels its way by forces alone; it never asks the simulator where the item is.
Core:  corrected
Shell: ScriptedGrasp.command (moves the state machine forward)
Values: CONTACT_PHASES are the phases in which touch decides the outcome. Only there may a
        learned policy correct the script.
"""

import math
from dataclasses import dataclass, replace
from enum import StrEnum

import numpy as np

from packing.control.geometry import follow
from packing.control.robot import Command, Sensed
from packing.schema import Vec3
from packing.sim.params import GraspParams, GripperParams


# TYPED
class Phase(StrEnum):
    TO_PICK = "to_pick"
    DESCEND = "descend"
    CLOSE = "close"
    LIFT = "lift"
    TO_PLACE = "to_place"
    ENTER = "enter"
    LOWER = "lower"
    RELEASE = "release"
    RETREAT = "retreat"
    DONE = "done"


CONTACT_PHASES = (Phase.DESCEND, Phase.CLOSE, Phase.LIFT, Phase.LOWER, Phase.RELEASE)
CARRYING = (Phase.LIFT, Phase.TO_PLACE, Phase.ENTER, Phase.LOWER)


@dataclass(frozen=True)
class GraspGoal:
    """
    One pick and place in the world frame. Points are the item centre.
    entry_m: where the item passes the bag rim.
    grip_N: wanted force per finger.
    """

    pick_m: Vec3
    place_m: Vec3
    entry_m: Vec3
    place_yaw_rad: float
    item_radius_m: float
    item_weight_N: float  # noqa: N815
    grip_N: float  # noqa: N815
    approach_speed_m_per_s: float


def corrected(
    command: Command, action: np.ndarray, max_speed: float, max_grip_change: float
) -> Command:
    """
    Purpose:    Adds a learned correction to the script. An action of zero changes nothing.
    Input:      command of the script. action (4,) in [-1, 1]: three velocities and the grip.
                max_speed in m/s and max_grip_change as a share, both at action 1.
    Output:     New Command.
    Complexity: O(1) time and memory.
    Hazards:    The grip part has no effect while the fingers move by position.
    """
    clipped = np.clip(action, -1, 1)
    velocity = command.velocity_m_per_s + clipped[:3] * max_speed
    grip = command.grip_N
    if grip is not None:
        grip *= 1 + float(clipped[3]) * max_grip_change
    return replace(command, velocity_m_per_s=velocity, grip_N=grip)


class ScriptedGrasp:
    """
    State machine for one item. Read phase, completed and goal; change nothing from outside.
    failure: why the pick was given up; empty if it was not.
    """

    def __init__(self, goal: GraspGoal, grasp: GraspParams, gripper: GripperParams) -> None:
        """
        Purpose:    Plans the waypoints around the bag rim and the neighbours in the staging area.
        Input:      goal. grasp, gripper.
        Output:     None. The way into the bag goes down past the rim, sideways to the slot, then
                    straight down.
        Complexity: O(1) time and memory.
        Hazards:    ValueError if the item is too wide for the hand.
        """
        # CONTRACT
        if goal.item_radius_m >= gripper.max_radius_m:
            raise ValueError("the item is wider than the open hand")
        self.goal, self._p, self._gripper = goal, grasp, gripper
        self.phase = Phase.TO_PICK
        self.completed = False
        self.failure = ""
        self.phase_time_s = 0.0
        self.grip_N = goal.grip_N
        self._open_radius = min(goal.item_radius_m + grasp.open_margin_m, gripper.max_radius_m)
        self._radius = self._open_radius
        self._speed, self._held_s = 0.0, 0.0
        self._tare_N, self._touch_z = 0.0, 0.0
        pick, place, entry = (np.array(p) for p in (goal.pick_m, goal.place_m, goal.entry_m))
        gate = np.array([pick[0], grasp.gate_y_m, grasp.travel_height_m])
        self._hover = np.array([pick[0], pick[1], grasp.hover_height_m])
        self._above = np.array([entry[0], entry[1], grasp.travel_height_m])
        beside = np.array([place[0], place[1], entry[2]])
        self._inward = [entry, beside, place + np.array([0.0, 0.0, grasp.approach_height_m])]
        self._pick, self._place = pick, place
        self._path = [gate, self._hover]
        self._gate = gate

    @property
    def target_m(self) -> np.ndarray:
        """
        Purpose:    Tells the policy how far the hand is from where it should end up.
        Input:      None.
        Output:     (3,) world point in m: the pick until the grip has closed, then the slot.
        Complexity: O(1) time and memory.
        Hazards:    Returns the script's own array; do not change it.
        """
        picking = self.phase in (Phase.TO_PICK, Phase.DESCEND, Phase.CLOSE)
        return self._pick if picking else self._place

    def _enter(self, phase: Phase) -> None:
        """
        Purpose:    Starts a phase with fresh timers and from standstill.
        Input:      phase to enter.
        Output:     None.
        Complexity: O(1) time and memory.
        Hazards:    None.
        """
        self.phase, self.phase_time_s = phase, 0.0
        self._speed, self._held_s = 0.0, 0.0

    def _give_up(self, sensed: Sensed, reason: str) -> None:
        """
        Purpose:    Ends the pick without success: opens the hand and leaves upwards.
        Input:      sensed. reason in a few words, for the report.
        Output:     None. completed stays False.
        Complexity: O(1) time and memory.
        Hazards:    The item may lie anywhere now, so the episode should not go on.
        """
        self.failure = (
            f"{reason} in {self.phase} after {self.phase_time_s:.1f} s, fingers at "
            f"{1000 * sensed.finger_radius_m.mean():.0f} mm with "
            f"{sensed.finger_force_N.mean():.2f} of {self.grip_N:.2f} N"
        )
        self._radius = min(
            float(sensed.finger_radius_m.mean()) + self._p.release_margin_m,
            self._gripper.max_radius_m,
        )
        self._enter(Phase.RETREAT)

    def _go(
        self, sensed: Sensed, goal: np.ndarray, speed: float, accel: float
    ) -> tuple[np.ndarray, bool]:
        """
        Purpose:    One control step of straight motion.
        Input:      sensed. goal (3,) world, m. speed limit in m/s. accel in m/s^2.
        Output:     (3,) velocity in m/s, and whether the goal is reached.
        Complexity: O(1) time and memory.
        Hazards:    Measures from the commanded pose, so servo lag cannot build up.
        """
        error = goal - sensed.reference_m
        velocity = follow(error, self._speed, speed, accel, self._p.control_dt_s)
        self._speed = float(np.linalg.norm(velocity))
        return velocity, bool(np.linalg.norm(error) <= self._p.position_tolerance_m)

    def _give_way(self, sensed: Sensed, center: np.ndarray, stiffness: float = 0.0) -> np.ndarray:
        """
        Purpose:    Sideways admittance: the hand follows the push of the item. That centres the
                    hand on a misplaced item and slides it past a neighbour instead of crushing.
        Input:      sensed. center (3,), point the hand may not leave by more than the limit.
                    stiffness in N/m, pull back to center; 0 follows the item freely.
        Output:     (3,) velocity in m/s without a vertical part.
        Complexity: O(1) time and memory.
        Hazards:    Needs contact with the item; without it the push is zero.
        """
        p = self._p
        pull = stiffness * (center[:2] - sensed.reference_m[:2])
        velocity = (sensed.side_push_N + pull) / p.lateral_damping_N_s_per_m
        speed = float(np.linalg.norm(velocity))
        if speed > p.lateral_speed_m_per_s:
            velocity *= p.lateral_speed_m_per_s / speed
        offset = sensed.reference_m[:2] + velocity * p.control_dt_s - center[:2]
        distance = float(np.linalg.norm(offset))
        if distance > p.max_lateral_offset_m:
            inside = center[:2] + offset * p.max_lateral_offset_m / distance
            velocity = (inside - sensed.reference_m[:2]) / p.control_dt_s
            speed = float(np.linalg.norm(velocity))
            velocity *= min(1.0, p.lateral_speed_m_per_s / max(speed, p.lateral_speed_m_per_s))
        return np.array([velocity[0], velocity[1], 0.0])

    def _waited(self, condition: bool, seconds: float) -> bool:
        """
        Purpose:    Keeps one noisy reading from ending a phase.
        Input:      condition of this control step. seconds it has to last.
        Output:     True once condition has held without a break for that long.
        Complexity: O(1) time and memory.
        Hazards:    Call it at most once per control step, because it counts time.
        """
        self._held_s = self._held_s + self._p.control_dt_s if condition else 0.0
        return self._held_s >= seconds

    def command(self, sensed: Sensed, warned: bool) -> Command:
        """
        Purpose:    Decides the next control step from forces and the robot's own position.
        Input:      sensed. warned, whether step_monitor() returned WARNING since the last call.
        Output:     Command. In phase DONE it holds still.
        Complexity: O(1) time and memory.
        Hazards:    Call it exactly once per control step, because it counts time.
                    A warning lowers the grip by one step only, so it never falls below what
                    carries the item.
                    The last part of ENTER has no fixed side position, so that the item can slide
                    along a wall.
                    LOWER stays slow enough to brake to the touch speed. After a warning a
                    lighter touch ends it, but the weight must rest below.
                    The wrist turns to the slot angle only in TO_PLACE, high above the table.
        """
        p, still = self._p, np.zeros(3)
        self.phase_time_s += p.control_dt_s
        mean_force = float(sensed.finger_force_N.mean())
        if self.phase_time_s > p.phase_timeout_s and self.phase not in (Phase.RETREAT, Phase.DONE):
            self._give_up(sensed, "timeout")
        if self.phase in CARRYING and mean_force < p.lost_ratio * self.grip_N:
            self._give_up(sensed, "lost the item")
        holding = self.phase in (Phase.CLOSE, *CARRYING)
        if warned and holding:
            self.grip_N = max(
                min(self.grip_N, self.goal.grip_N * p.yield_grip_ratio),
                self.goal.grip_N / p.grip_safety,
            )
        ease = p.yield_speed_ratio if warned else 1.0
        velocity = still
        match self.phase:
            case Phase.TO_PICK:
                velocity, arrived = self._go(
                    sensed, self._path[0], p.free_speed_m_per_s, p.accel_m_per_s2
                )
                opened = abs(sensed.finger_radius_m - self._open_radius).max()
                if arrived and len(self._path) > 1:
                    self._path.pop(0)
                elif arrived and opened <= p.position_tolerance_m:
                    self._enter(Phase.DESCEND)
            case Phase.DESCEND:
                velocity, arrived = self._go(
                    sensed, self._pick, p.near_speed_m_per_s * ease, p.accel_m_per_s2
                )
                if arrived:
                    self._enter(Phase.CLOSE)
            case Phase.CLOSE:
                velocity = self._give_way(sensed, self._pick)
                empty = self._gripper.min_radius_m + p.position_tolerance_m
                if sensed.finger_radius_m.mean() <= empty:
                    self._give_up(sensed, "closed on nothing")
                elif self._waited(mean_force >= p.held_ratio * self.grip_N, p.hold_s):
                    self._enter(Phase.LIFT)
            case Phase.LIFT:
                goal = np.array([*sensed.reference_m[:2], p.hover_height_m])
                velocity, arrived = self._go(
                    sensed, goal, p.near_speed_m_per_s * ease, p.contact_accel_m_per_s2
                )
                if arrived:
                    self._path = [self._gate, self._above]
                    self._enter(Phase.TO_PLACE)
            case Phase.TO_PLACE:
                velocity, arrived = self._go(
                    sensed, self._path[0], p.free_speed_m_per_s * ease, p.accel_m_per_s2
                )
                turned = abs(sensed.yaw_rad - self.goal.place_yaw_rad)
                if arrived and len(self._path) > 1:
                    self._path.pop(0)
                elif arrived and turned <= p.position_tolerance_m:
                    self._path = list(self._inward)
                    self._enter(Phase.ENTER)
            case Phase.ENTER:
                goal = self._path[0]
                last = len(self._path) == 1
                if last:
                    goal = np.array([*sensed.reference_m[:2], goal[2]])
                velocity, arrived = self._go(
                    sensed, goal, p.near_speed_m_per_s * ease, p.accel_m_per_s2
                )
                if last:
                    velocity = velocity + self._give_way(
                        sensed, self._place, p.lateral_stiffness_N_per_m
                    )
                if arrived and not last:
                    self._path.pop(0)
                elif arrived:
                    self._tare_N = float(sensed.wrist_force_N[2])
                    self._enter(Phase.LOWER)
            case Phase.LOWER:
                touch = abs(float(sensed.wrist_force_N[2]) - self._tare_N)
                bottom = self._place[2] - p.overtravel_m
                goal = np.array([*sensed.reference_m[:2], bottom])
                height = max(0.0, sensed.reference_m[2] - self._place[2] - p.touch_zone_m)
                slow = math.sqrt(p.touch_speed_m_per_s**2 + 2 * p.contact_accel_m_per_s2 * height)
                speed = min(self.goal.approach_speed_m_per_s, slow) * ease
                velocity, arrived = self._go(sensed, goal, speed, p.contact_accel_m_per_s2)
                velocity = velocity + self._give_way(
                    sensed, self._place, p.lateral_stiffness_N_per_m
                )
                carried = p.touch_weight_share * self.goal.item_weight_N
                if arrived or touch >= max(p.touch_force_N * ease, carried):
                    self._touch_z = float(sensed.position_m[2])
                    self._radius = float(sensed.finger_radius_m.mean()) + p.release_margin_m
                    self._enter(Phase.RELEASE)
            case Phase.RELEASE:
                goal = np.array([*sensed.reference_m[:2], self._touch_z])
                velocity, _ = self._go(
                    sensed, goal, p.near_speed_m_per_s, p.contact_accel_m_per_s2
                )
                opened = bool(
                    (sensed.finger_radius_m >= self._radius - p.position_tolerance_m).all()
                )
                if self._waited(opened, p.settle_s):
                    self.completed = True
                    self._enter(Phase.RETREAT)
            case Phase.RETREAT:
                goal = np.array([*sensed.reference_m[:2], p.travel_height_m])
                velocity, arrived = self._go(
                    sensed, goal, p.near_speed_m_per_s, p.contact_accel_m_per_s2
                )
                if arrived:
                    self._enter(Phase.DONE)
        yaw = sensed.yaw_rad if self.phase is not Phase.TO_PLACE else self.goal.place_yaw_rad
        if self.phase in (Phase.CLOSE, *CARRYING):
            return Command(velocity, yaw, grip_N=self.grip_N)
        return Command(velocity, yaw, radius_m=self._radius)
