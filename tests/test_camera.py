"""
test_camera.py
What:  Checks the wrist camera against the simulator: where it looks, its depth and its labels.
"""

from pathlib import Path

import mujoco
import pytest

from packing.control.robot import Robot
from packing.schema import Item, StagedItem, load_params
from packing.sim.camera import WristCamera
from packing.sim.params import load_sim_params
from packing.sim.scene import WRIST_CAMERA, build_scene

PATH = Path(__file__).parents[1] / "params.yaml"
PARAMS, SIM = load_params(PATH), load_sim_params(PATH)
HAND_HEIGHT_M, DEPTH_TOLERANCE_M, FREE_VIEW = 0.25, 0.002, 0.5
pytestmark = pytest.mark.usefixtures("gl")


@pytest.fixture(scope="module")
def shot():
    """
    Purpose:    One onion exactly below the camera, so the right answers are known.
    Input:      None.
    Output:     Camera height above the table in m, the onion's height in m, Picture, labels.
    Complexity: One scene and two drawings.
    Hazards:    Yaw 0 puts the hand's x axis along the world's x axis.
    """
    onion = Item("onion_01", PARAMS.profiles["onion"])
    x, y, table = PARAMS.staging_area.center_m
    dx, dy, _ = SIM.camera.position_m
    radius = onion.profile.half_extents_m[2]
    scene = build_scene(PARAMS, SIM, [StagedItem(onion, (x + dx, y - dy, table + radius))])
    data = mujoco.MjData(scene.model)
    Robot(scene.model, data, SIM).reset((x, y, table + HAND_HEIGHT_M))
    with WristCamera(scene, SIM.camera) as camera:
        picture, labels = camera.shoot(data), camera.true_items(data)
    return data.camera(WRIST_CAMERA).xpos[2] - table, 2 * radius, picture, labels


def test_picture_size(shot):
    *_, picture, labels = shot
    size = (SIM.camera.height_px, SIM.camera.width_px)
    assert picture.rgb.shape == (*size, 3)
    assert picture.depth_m.shape == labels.shape == size


def test_depth_is_the_true_distance(shot):
    height, onion_height, picture, labels = shot
    middle = tuple(size // 2 for size in labels.shape)
    assert labels[middle] == 0
    expected = height - onion_height
    assert picture.depth_m[middle] == pytest.approx(expected, abs=DEPTH_TOLERANCE_M)


def test_most_of_the_table_is_visible_past_the_hand(shot):
    height, _, picture, _ = shot
    on_table = abs(picture.depth_m - height) < DEPTH_TOLERANCE_M
    assert on_table.mean() > FREE_VIEW
