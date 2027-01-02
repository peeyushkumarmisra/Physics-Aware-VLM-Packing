"""
test_grasp_geometry.py
What:  Checks the pure parts of the grasp: speed profile, grip force, finger room, corrections.
"""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from packing.control.geometry import (
    Neighbor,
    best_yaw,
    entry_point,
    finger_gap,
    follow,
    grip_force,
    neighbor_circles,
)
from packing.control.robot import Command, Sensed, tool_rotation
from packing.control.scripted import GraspGoal, Phase, ScriptedGrasp, corrected
from packing.schema import Item, PlacedItem, TargetPose, load_params
from packing.shapes import LYING_RAD, half_box
from packing.sim.params import load_sim_params

PATH = Path(__file__).parents[1] / "params.yaml"
PARAMS, SIM = load_params(PATH), load_sim_params(PATH)
GRASP, GRIPPER = SIM.grasp, SIM.gripper
GRAVITY, DT = PARAMS.gravity_m_per_s2, GRASP.control_dt_s
CAN_RADIUS = PARAMS.profiles["coke_can"].half_extents_m[0]
OPEN = CAN_RADIUS + GRASP.release_margin_m


def test_follow_arrives_without_overshoot():
    goal, position, speed = np.array([0.3, -0.2, 0.1]), np.zeros(3), 0.0
    left = [float(np.linalg.norm(goal))]
    for _ in range(5000):
        velocity = follow(goal - position, speed, 0.4, 0.8, DT)
        speed = float(np.linalg.norm(velocity))
        assert speed <= 0.4 + 1e-9
        position = position + velocity * DT
        left.append(float(np.linalg.norm(goal - position)))
    assert all(b <= a + 1e-12 for a, b in zip(left, left[1:], strict=False))
    assert left[-1] == pytest.approx(0.0, abs=1e-6)


def test_follow_refuses_bad_limits():
    with pytest.raises(ValueError, match="positive"):
        follow(np.ones(3), 0.0, 0.0, 1.0, DT)


@pytest.mark.parametrize("cls", list(PARAMS.profiles))
def test_grip_carries_every_item_below_its_soft_limits(cls):
    profile = PARAMS.profiles[cls]
    grip, n = grip_force(profile, GRIPPER, GRASP, GRAVITY), GRIPPER.fingers
    limits = profile.nominal_limits
    assert grip * n * GRIPPER.pad_friction[0] > profile.mass_kg * GRAVITY
    assert grip * n < profile.soft_ratio * limits.max_total_normal_force_N
    assert grip < profile.soft_ratio * limits.max_peak_contact_force_N
    if limits.max_lateral_normal_force_N is not None:
        assert grip * n < profile.soft_ratio * limits.max_lateral_normal_force_N


def test_grip_refuses_an_item_that_cannot_be_carried():
    heavy = replace(PARAMS.profiles["loose_egg"], mass_kg=5.0)
    with pytest.raises(ValueError, match="too fragile"):
        grip_force(heavy, GRIPPER, GRASP, GRAVITY)


def test_finger_gap_sees_walls_and_neighbors():
    size = PARAMS.bag_size_m
    free = finger_gap(0.0, 0.0, 0.0, OPEN, size, [], GRIPPER)
    at_wall = finger_gap(0.0, size[0] / 2 - CAN_RADIUS, 0.0, OPEN, size, [], GRIPPER)
    beside = Neighbor(2 * CAN_RADIUS, 0.0, CAN_RADIUS)
    blocked = finger_gap(0.0, 0.0, 0.0, OPEN, size, [beside], GRIPPER)
    turned = finger_gap(math.pi / 3, 0.0, 0.0, OPEN, size, [beside], GRIPPER)
    assert at_wall < 0 < free
    assert blocked < 0 < turned


def test_standing_neighbor_is_one_circle_and_a_lying_one_a_row():
    can, half_length = Item("coke_can_01", PARAMS.profiles["coke_can"]), 0.061
    standing = neighbor_circles(PlacedItem(can, TargetPose(0.02, 0.01, 0.061)))
    assert standing == [Neighbor(0.02, 0.01, CAN_RADIUS)]
    lying = TargetPose(0.02, 0.01, CAN_RADIUS, math.pi / 2, LYING_RAD)
    row = neighbor_circles(PlacedItem(can, lying))
    assert [c.x for c in row] == pytest.approx([0.02] * len(row))
    assert row[0].y == pytest.approx(0.01 - half_length)
    assert row[-1].y == pytest.approx(0.01 + half_length)
    steps = [b.y - a.y for a, b in zip(row, row[1:], strict=False)]
    assert min(steps) > 0 and max(steps) <= CAN_RADIUS / 2 + 1e-9


def test_best_yaw_fits_a_can_into_a_corner():
    size, clearance = PARAMS.bag_size_m, PARAMS.planning.clearance_m
    x, y = (s / 2 - CAN_RADIUS - clearance for s in size[:2])
    yaw, gap = best_yaw(x, y, OPEN, size, [], GRIPPER, GRASP, current_yaw=0.0)
    assert gap > 0
    assert abs(yaw) <= math.pi / GRIPPER.fingers + 1e-9


def test_item_passes_the_rim_away_from_the_walls():
    size, extents = PARAMS.bag_size_m, PARAMS.profiles["coke_can"].half_extents_m
    corner = [s / 2 - CAN_RADIUS - PARAMS.planning.clearance_m for s in size[:2]]
    x, y, z = entry_point(TargetPose(-corner[0], corner[1], extents[2]), extents, size, GRASP)
    assert size[0] / 2 - abs(x) - CAN_RADIUS == pytest.approx(GRASP.entry_margin_m)
    assert size[1] / 2 - abs(y) - CAN_RADIUS == pytest.approx(GRASP.entry_margin_m)
    assert x < 0 < y
    assert z - extents[2] < size[2]
    assert entry_point(TargetPose(0.01, 0.0, 0.2), extents, size, GRASP)[:2] == (0.01, 0.0)


def test_a_lying_item_passes_the_rim_with_its_whole_length():
    size = PARAMS.bag_size_m
    half = half_box(PARAMS.profiles["coke_can"], 0.0, LYING_RAD)
    x, y, z = entry_point(TargetPose(0.035, 0.043, 0.033, 0.0, LYING_RAD), half, size, GRASP)
    # half bag - half can - margin: 100 - 61 - 12 and 80 - 33 - 12 mm
    assert (x, y) == pytest.approx((0.027, 0.035))
    assert z == pytest.approx(size[2] - GRASP.entry_depth_m + CAN_RADIUS)


def test_script_reaches_the_slot_and_touches_down_slowly():
    # robot without physics: it goes where it is told, the floor pushes back, and the fingers
    # report a small steady side push, which must not make the hand drift
    place, floor = np.array([-0.06, -0.04, 0.061]), 0.061
    goal = GraspGoal(
        (0.5, -0.3, 0.061), tuple(place), (-0.055, -0.035, 0.34), 0.0, 0.033, 3.6, 2.0, 0.1
    )
    script, dt = ScriptedGrasp(goal, GRASP, GRIPPER), GRASP.control_dt_s
    position, radius, yaw, grip = np.array([0.5, -0.28, 0.45]), 0.075, 0.0, 0.0
    seen, speed, touch_speed = [], 0.0, math.inf
    for _ in range(round(60 / dt)):
        wrist = np.array([0.0, 0.0, 5.0 * float(position[2] <= floor)])
        three, zero = np.ones(3), np.zeros(3)
        sensed = Sensed(
            position,
            position,
            yaw,
            radius * three,
            grip * three,
            np.full((3, 2), 0.02),
            wrist,
            zero,
        )
        before = script.phase
        command = script.command(sensed, False)
        if before is Phase.LOWER and script.phase is Phase.RELEASE:
            assert position == pytest.approx(place, abs=0.003)
            touch_speed = speed
        speed = float(np.linalg.norm(command.velocity_m_per_s))
        position, yaw = position + command.velocity_m_per_s * dt, command.yaw_goal_rad
        grip = command.grip_N or 0.0
        radius = goal.item_radius_m if command.radius_m is None else command.radius_m
        if script.phase not in seen:
            seen.append(script.phase)
        if script.phase is Phase.DONE:
            break
    assert script.completed and seen == list(Phase)
    assert touch_speed <= GRASP.touch_speed_m_per_s + 1e-9


def test_tool_points_down():
    rotation = tool_rotation(0.7)
    assert rotation @ np.array([0, 0, 1]) == pytest.approx([0, 0, -1])
    assert np.linalg.det(rotation) == pytest.approx(1.0)


def test_correction_of_zero_changes_nothing_and_large_ones_are_clipped():
    script = Command(np.array([0.0, 0.0, -0.1]), 0.0, grip_N=2.0)
    same = corrected(script, np.zeros(4), 0.02, 0.4)
    assert same.velocity_m_per_s == pytest.approx(script.velocity_m_per_s)
    assert same.grip_N == script.grip_N
    huge = corrected(script, np.full(4, 9.0), 0.02, 0.4)
    assert huge.velocity_m_per_s == pytest.approx([0.02, 0.02, -0.08])
    assert huge.grip_N == pytest.approx(2.8)


def test_command_needs_exactly_one_finger_goal():
    with pytest.raises(ValueError, match="either"):
        Command(np.zeros(3), 0.0)


def test_egg_limits_can_all_be_reached():
    egg = PARAMS.profiles["loose_egg"].nominal_limits
    # squeezed at both ends, each end carries half of the axial force
    assert egg.max_axial_normal_force_N < 2 * egg.max_peak_contact_force_N
    assert egg.max_axial_normal_force_N < egg.max_total_normal_force_N
    assert egg.max_lateral_normal_force_N < egg.max_axial_normal_force_N
