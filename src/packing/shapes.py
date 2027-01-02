"""
shapes.py
What:  Size and turn of an item that may stand, lie or lean. Yaw and tilt are as in schema.py.
Core:  rotation, lean_of, is_disc, has_flat_top, half_box, stable_tilt
Shell: none
"""

import math

import numpy as np

from packing.schema import ItemProfile, Shape, Vec3

LYING_RAD = math.pi / 2


def rotation(yaw_rad: float, tilt_rad: float) -> np.ndarray:
    """
    Purpose:    One meaning of yaw and tilt for the placer, the judge and the simulator.
    Input:      yaw_rad, direction the item leans to. tilt_rad between its axis and vertical.
    Output:     (3, 3) float64, item to world. The last column is the item's axis.
    Complexity: O(1) time and memory.
    Hazards:    Has no spin about the item's own axis, which only matters if it is not round.
    """
    cos_yaw, sin_yaw = math.cos(yaw_rad), math.sin(yaw_rad)
    cos_tilt, sin_tilt = math.cos(tilt_rad), math.sin(tilt_rad)
    return np.array(
        [
            [cos_yaw * cos_tilt, -sin_yaw, cos_yaw * sin_tilt],
            [sin_yaw * cos_tilt, cos_yaw, sin_yaw * sin_tilt],
            [-sin_tilt, 0.0, cos_tilt],
        ]
    )


def lean_of(turn: np.ndarray) -> tuple[float, float]:
    """
    Purpose:    Reads yaw and tilt back from a measured or simulated turn.
    Input:      turn (3, 3) float64, item to world.
    Output:     yaw and tilt in rad, as rotation() takes them. Tilt is 0 to LYING_RAD.
    Complexity: O(1) time and memory.
    Hazards:    The yaw of an item that stands almost upright is mostly noise. Leaves out the
                spin about the item's own axis.
    """
    axis = turn[:, 2] if turn[2, 2] >= 0 else -turn[:, 2]
    x, y, z = axis.tolist()
    level = math.hypot(x, y)
    if level == 0:
        return math.atan2(turn[1, 0], turn[0, 0]), 0.0
    return math.atan2(y, x), math.atan2(level, z)


def is_disc(profile: ItemProfile, tilt_rad: float) -> bool:
    """
    Purpose:    Decides between exact disc formulas and a bounding box for a footprint.
    Input:      profile. tilt_rad.
    Output:     True if the item is a disc seen from above, whatever its yaw.
    Complexity: O(1) time and memory.
    Hazards:    Any tilt above exactly 0 counts; stable_tilt() sets small ones to 0.
    """
    radius_x, radius_y, _ = profile.half_extents_m
    return radius_x == radius_y and (tilt_rad == 0 or profile.shape is Shape.SPHERE)


def has_flat_top(profile: ItemProfile, tilt_rad: float) -> bool:
    """
    Purpose:    Only a flat top can carry another item alone.
    Input:      profile. tilt_rad.
    Output:     True for an upright cylinder.
    Complexity: O(1) time and memory.
    Hazards:    A lying can is round on top.
    """
    return profile.shape is Shape.CYLINDER and tilt_rad == 0


def half_box(profile: ItemProfile, yaw_rad: float, tilt_rad: float) -> Vec3:
    """
    Purpose:    Room a turned item takes along x, y and z, for walls, neighbours and heights.
    Input:      profile. yaw_rad, tilt_rad.
    Output:     Half sizes in m of the smallest upright box around the item.
    Complexity: O(1) time and memory.
    Hazards:    The box is larger than the item. An upright item that is not round gets the box
                around its own box, which is larger still.
    """
    if is_disc(profile, tilt_rad):
        return profile.half_extents_m
    turn, half = rotation(yaw_rad, tilt_rad), np.array(profile.half_extents_m)
    if tilt_rad == 0:
        box = np.abs(turn) @ half
    elif profile.shape is Shape.CYLINDER:
        axis, (radius, _, half_height) = turn[:, 2], half
        box = radius * np.sqrt(np.clip(1 - axis**2, 0, 1)) + half_height * np.abs(axis)
    else:
        box = np.linalg.norm(turn * half, axis=1)
    return tuple(box.tolist())


def stable_tilt(profile: ItemProfile, tilt_rad: float, max_lean_rad: float) -> float | None:
    """
    Purpose:    How the item will rest once the hand lets go: it falls back flat or stays down.
    Input:      profile. tilt_rad, as picked. max_lean_rad, most it may be off and still settle.
    Output:     0.0 for standing, LYING_RAD for lying, None if it leans and would tip over.
    Complexity: O(1) time and memory.
    Hazards:    ValueError outside 0 to LYING_RAD. A ball always counts as standing.
    """
    # CONTRACT
    if not 0 <= tilt_rad <= LYING_RAD:
        raise ValueError(f"tilt must be between 0 and 90 degrees, got {tilt_rad} rad")
    if profile.shape is Shape.SPHERE or tilt_rad <= max_lean_rad:
        return 0.0
    return LYING_RAD if LYING_RAD - tilt_rad <= max_lean_rad else None
