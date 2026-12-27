"""
geometry.py
What:  Small pure calculations of the grasp: speed profile, grip force, room for the fingers.
Core:  follow, entry_point, grip_force, finger_gap, best_yaw
Shell: none
"""

import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from packing.schema import ItemProfile, TargetPose, Vec3
from packing.sim.params import GraspParams, GripperParams


class Neighbor(NamedTuple):
    """Upright round item in the bag, seen from above, in the bag frame."""

    x: float
    y: float
    radius_m: float


def follow(
    error_m: np.ndarray, speed: float, max_speed: float, accel: float, dt: float
) -> np.ndarray:
    """
    Purpose:    Smooth straight motion that arrives without overshoot.
    Input:      error_m (3,) from here to the goal. speed now, max_speed in m/s. accel in m/s^2.
                dt in s.
    Output:     (3,) velocity for the next dt, m/s.
    Complexity: O(1) time and memory.
    Hazards:    ValueError if a limit is not positive.
    """
    # CONTRACT
    if min(max_speed, accel, dt) <= 0:
        raise ValueError("speed limit, acceleration and dt must be positive")
    distance = float(np.linalg.norm(error_m))
    if distance == 0:
        return np.zeros(3)
    # the fastest speed that still allows braking in the remaining distance
    braking = math.sqrt(2 * accel * distance)
    allowed = min(max_speed, braking, speed + accel * dt, distance / dt)
    return error_m / distance * allowed


def entry_point(
    target: TargetPose, half_extents_m: Vec3, bag_size_m: Vec3, grasp: GraspParams
) -> Vec3:
    """
    Purpose:    Where an item passes the bag rim. Slots lie 2 mm from the wall, less than the
                error of a grasp, so going straight down would catch the rim.
    Input:      target slot and bag_size_m in the bag frame. half_extents_m of the item. grasp.
    Output:     Item centre in the bag frame: beside the slot, away from the walls, with its
                bottom just below the rim or at the approach height of a higher slot.
    Complexity: O(1) time and memory.
    Hazards:    Looks at walls only, not at neighbours that reach up to the rim.
    """
    radius, _, half_height = half_extents_m
    room = [max(0.0, s / 2 - radius - grasp.entry_margin_m) for s in bag_size_m[:2]]
    x, y = (max(-r, min(r, v)) for r, v in zip(room, (target.x, target.y), strict=True))
    below_rim = bag_size_m[2] - grasp.entry_depth_m + half_height
    return x, y, max(below_rim, target.z + grasp.approach_height_m)


def grip_force(
    profile: ItemProfile, gripper: GripperParams, grasp: GraspParams, gravity: float
) -> float:
    """
    Purpose:    Firm enough not to drop the item, soft enough not to get near a warning.
    Input:      profile with nominal limits. gripper, grasp. gravity in m/s^2.
    Output:     Normal force per finger in N.
    Complexity: O(1) time and memory.
    Hazards:    ValueError if the allowed force cannot even carry the item.
    """
    limits, n = profile.nominal_limits, gripper.fingers
    needed = profile.mass_kg * gravity / (gripper.pad_friction[0] * n)
    per_finger = [limits.max_total_normal_force_N / n, limits.max_peak_contact_force_N]
    if limits.max_lateral_normal_force_N is not None:
        per_finger.append(limits.max_lateral_normal_force_N / n)
    allowed = min(per_finger) * profile.soft_ratio * grasp.max_grip_share
    # CONTRACT
    if allowed <= needed:
        raise ValueError(f"{profile.cls}: too fragile to be carried by {n} fingers")
    return min(max(grasp.grip_safety * needed, grasp.min_grip_N), allowed)


def finger_gap(
    yaw: float,
    x: float,
    y: float,
    pad_radius_m: float,
    bag_size_m: Vec3,
    neighbors: Sequence[Neighbor],
    gripper: GripperParams,
) -> float:
    """
    Purpose:    Room left around the fingers at one gripper angle, seen from above.
    Input:      yaw of the gripper, rad. x, y of the item centre in the bag frame, m.
                pad_radius_m with the fingers open. bag_size_m. neighbors at finger height.
    Output:     Smallest distance in m to a wall or neighbour; negative means a collision.
    Complexity: O(fingers * neighbours) time, O(1) memory.
    Hazards:    Treats fingers as rectangles and items as upright circles.
    """
    inner = pad_radius_m
    outer = inner + gripper.pad_thickness_m + gripper.finger_thickness_m
    half = gripper.finger_half_width_m
    gap = math.inf
    for i in range(gripper.fingers):
        angle = yaw - 2 * math.pi * i / gripper.fingers
        c, s = math.cos(angle), math.sin(angle)
        for side in (-half, half):
            corner_x, corner_y = x + outer * c - side * s, y + outer * s + side * c
            gap = min(gap, bag_size_m[0] / 2 - abs(corner_x), bag_size_m[1] / 2 - abs(corner_y))
        for other in neighbors:
            dx, dy = other.x - x, other.y - y
            along, across = dx * c + dy * s, abs(dy * c - dx * s)
            distance = math.hypot(max(inner - along, 0, along - outer), max(across - half, 0))
            gap = min(gap, distance - other.radius_m)
    return gap


def best_yaw(
    x: float,
    y: float,
    pad_radius_m: float,
    bag_size_m: Vec3,
    neighbors: Sequence[Neighbor],
    gripper: GripperParams,
    grasp: GraspParams,
    current_yaw: float,
) -> tuple[float, float]:
    """
    Purpose:    All items are round from above, so the gripper may turn freely. This finds the
                angle at which its fingers fit between the walls and the neighbours.
    Input:      As finger_gap(). grasp with the number of angles. current_yaw in rad.
    Output:     yaw in rad, close to current_yaw, and the gap in m at that yaw.
    Complexity: O(yaw_steps * fingers * neighbours) time, O(yaw_steps) memory.
    Hazards:    Always returns the best angle, even if its gap is negative.
    """
    period = 2 * math.pi / gripper.fingers
    options = []
    for i in range(grasp.yaw_steps):
        # one full period around the current angle, so the wrist never winds up
        turn = (i / grasp.yaw_steps - 1 / 2) * period
        yaw = current_yaw + turn
        gap = finger_gap(yaw, x, y, pad_radius_m, bag_size_m, neighbors, gripper)
        options.append((min(gap, grasp.enough_gap_m), -abs(turn), yaw, gap))
    _, _, yaw, gap = max(options)
    return yaw, gap
