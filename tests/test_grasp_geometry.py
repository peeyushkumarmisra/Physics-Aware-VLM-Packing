"""
test_grasp_geometry.py
What:  Checks the pure parts of the grasp: speed profile, grip force, finger room, corrections.
"""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from packing.control.geometry import Neighbor, best_yaw, finger_gap, follow, grip_force
from packing.control.robot import Command, tool_rotation
from packing.control.scripted import corrected
from packing.schema import ItemClass, load_params
from packing.sim.params import load_sim_params

PATH = Path(__file__).parents[1] / "params.yaml"
PARAMS, SIM = load_params(PATH), load_sim_params(PATH)
GRASP, GRIPPER = SIM.grasp, SIM.gripper
GRAVITY, DT = PARAMS.gravity_m_per_s2, GRASP.control_dt_s
CAN_RADIUS = PARAMS.profiles[ItemClass.COKE_CAN].half_extents_m[0]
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


@pytest.mark.parametrize("cls", list(ItemClass))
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
    heavy = replace(PARAMS.profiles[ItemClass.LOOSE_EGG], mass_kg=5.0)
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


def test_best_yaw_fits_a_can_into_a_corner():
    size, clearance = PARAMS.bag_size_m, PARAMS.planning.clearance_m
    x, y = (s / 2 - CAN_RADIUS - clearance for s in size[:2])
    yaw, gap = best_yaw(x, y, OPEN, size, [], GRIPPER, GRASP, current_yaw=0.0)
    assert gap > 0
    assert abs(yaw) <= math.pi / GRIPPER.fingers + 1e-9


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
    egg = PARAMS.profiles[ItemClass.LOOSE_EGG].nominal_limits
    # squeezed at both ends, each end carries half of the axial force
    assert egg.max_axial_normal_force_N < 2 * egg.max_peak_contact_force_N
    assert egg.max_axial_normal_force_N < egg.max_total_normal_force_N
    assert egg.max_lateral_normal_force_N < egg.max_axial_normal_force_N
