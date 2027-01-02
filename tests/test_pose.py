"""
test_pose.py
What:  Checks outline plus depth to pose on calculated pictures, without MuJoCo or the detector.
"""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from packing.perception.pose import fit_pose, load_pose_params, locate, surface_distance, to_points
from packing.schema import BodyPose, Shape, load_params
from packing.sim.params import load_sim_params

PATH = Path(__file__).parents[1] / "params.yaml"
PROFILES, POSE = load_params(PATH).profiles, load_pose_params(PATH)
CAMERA = replace(load_sim_params(PATH).camera, width_px=320, height_px=240)
SIZE = (CAMERA.height_px, CAMERA.width_px)
EYE = (0.5, -0.35, 0.56)
ABOVE = BodyPose(EYE)
SPOT = (0.54, -0.38)
YAW = 0.7
MARCH_STEPS, HIT_M = 80, 1e-5
POSITION_TOLERANCE_M, TILT_TOLERANCE_DEG = 0.003, 10.0
CASES = [(name, tilt) for name in PROFILES for tilt in (0, 45, 90)]


def direction(tilt_deg):
    tilt = math.radians(tilt_deg)
    return np.array(
        [math.sin(tilt) * math.cos(YAW), math.sin(tilt) * math.sin(YAW), math.cos(tilt)]
    )


def draw(profile, center, axis):
    """Depth picture of one item on a table at height 0, and the item's outline."""
    everything = np.ones(SIZE, bool)
    rays = to_points(np.ones(SIZE), everything, CAMERA, ABOVE, everything.size) - np.array(EYE)
    unit = rays / np.linalg.norm(rays, axis=1, keepdims=True)
    travelled = np.zeros(len(rays))
    for _ in range(MARCH_STEPS):
        points = np.array(EYE) + unit * travelled[:, None]
        gap = surface_distance(profile, points, center[None], axis[None])[0]
        travelled = np.minimum(travelled + gap, 1.0)
    points = np.array(EYE) + unit * travelled[:, None]
    gap = surface_distance(profile, points, center[None], axis[None])[0]
    mask = (np.abs(gap) < HIT_M).reshape(SIZE)
    depth = np.where(mask, EYE[2] - points[:, 2].reshape(SIZE), EYE[2])
    return depth, mask


def scene(name, tilt_deg):
    profile, axis = PROFILES[name], direction(tilt_deg)
    center = np.array([*SPOT, max(profile.half_extents_m) + 0.02])
    return profile, center, axis, *draw(profile, center, axis)


def miss_m(seen, center):
    return float(np.linalg.norm(np.array(seen.position_m) - center))


def test_pixels_become_places():
    depth, mask = np.full(SIZE, 0.5), np.zeros(SIZE, bool)
    mask[:, CAMERA.width_px // 2 :] = True
    points = to_points(depth, mask, CAMERA, ABOVE, mask.size)
    assert points[:, 2] == pytest.approx(EYE[2] - 0.5)
    assert points[:, 0].min() > EYE[0]
    half_view = 0.5 * math.tan(math.radians(CAMERA.fovy_deg) / 2)
    assert points[:, 1].max() == pytest.approx(EYE[1] + half_view, abs=0.001)
    assert points[0, 1] > points[-1, 1]


def test_a_turned_camera_gives_turned_places():
    depth, mask = np.full(SIZE, 0.5), np.zeros(SIZE, bool)
    mask[:, CAMERA.width_px // 2 :] = True
    quarter = BodyPose(EYE, np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))
    points = to_points(depth, mask, CAMERA, quarter, mask.size)
    assert points[:, 1].min() > EYE[1]


def test_distance_of_simple_points():
    center, axis = np.zeros((1, 3)), np.array([[0.0, 0.0, 1.0]])
    for profile in PROFILES.values():
        radius, _, half_height = profile.half_extents_m
        points = np.array([[radius, 0, 0], [0, 0, half_height], [0, 0, half_height + 0.01]])
        distance = surface_distance(profile, points, center, axis)[0]
        assert distance[:2] == pytest.approx(0.0, abs=1e-9)
        assert distance[2] > 0


@pytest.mark.parametrize(("name", "tilt_deg"), CASES)
def test_position_and_tilt_are_found(name, tilt_deg):
    profile, center, axis, depth, mask = scene(name, tilt_deg)
    seen = locate(depth, mask, profile, CAMERA, ABOVE, POSE)
    assert miss_m(seen, center) < POSITION_TOLERANCE_M
    if profile.shape is not Shape.SPHERE:
        cosine = min(1.0, abs(float(np.dot(seen.axis, axis))))
        assert math.degrees(math.acos(cosine)) < TILT_TOLERANCE_DEG


def test_a_few_table_pixels_do_not_pull():
    profile, center, _, depth, mask = scene("coke_can", 0)
    grown = mask.copy()
    for axis in (0, 1):
        for shift in (-1, 1):
            grown |= np.roll(mask, shift, axis)
    assert grown.sum() > mask.sum()
    assert miss_m(locate(depth, grown, profile, CAMERA, ABOVE, POSE), center) < POSE.goal_m


def test_a_wrong_name_fits_badly():
    profile, *_, depth, mask = scene("tissue_roll", 0)
    right = locate(depth, mask, profile, CAMERA, ABOVE, POSE)
    wrong = locate(depth, mask, PROFILES["loose_egg"], CAMERA, ABOVE, POSE)
    assert wrong.fit_error_m > right.fit_error_m + POSE.noise_m


def test_too_few_pixels_and_square_items_are_refused():
    mask = np.zeros(SIZE, bool)
    mask[0, 0] = True
    with pytest.raises(ValueError, match="pixels"):
        to_points(np.ones(SIZE), mask, CAMERA, ABOVE, POSE.points)
    box = replace(PROFILES["onion"], half_extents_m=(0.06, 0.03, 0.03))
    with pytest.raises(ValueError, match="round"):
        fit_pose(box, np.zeros((10, 3)), EYE, POSE)
