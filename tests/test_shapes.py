"""
test_shapes.py
What:  Checks size and turn of standing, lying and leaning items against hand calculations.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from packing.schema import load_params
from packing.shapes import (
    LYING_RAD,
    half_box,
    has_flat_top,
    is_disc,
    lean_of,
    rotation,
    stable_tilt,
)

PARAMS = load_params(Path(__file__).parents[1] / "params.yaml")
CAN, EGG, ONION = (PARAMS.profiles[cls] for cls in ("coke_can", "loose_egg", "onion"))
MAX_LEAN = PARAMS.planning.max_lean_rad
SIDEWAYS = math.pi / 2


def test_rotation_leans_the_axis_towards_yaw():
    turn = rotation(SIDEWAYS, math.pi / 6)
    axis = (0.0, math.sin(math.pi / 6), math.cos(math.pi / 6))
    np.testing.assert_allclose(turn[:, 2], axis, atol=1e-12)
    np.testing.assert_allclose(turn @ turn.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(turn) == pytest.approx(1)


def test_yaw_and_tilt_are_read_back_whichever_end_is_up():
    turn, upside_down = rotation(0.7, 0.4), np.diag([1.0, -1.0, -1.0])
    assert lean_of(turn) == pytest.approx((0.7, 0.4))
    assert lean_of(turn @ upside_down) == pytest.approx((0.7, 0.4))
    assert lean_of(rotation(0.7, 0.0)) == pytest.approx((0.7, 0.0))


@pytest.mark.parametrize("cls", list(PARAMS.profiles))
def test_a_standing_item_keeps_its_exact_size(cls):
    profile = PARAMS.profiles[cls]
    assert is_disc(profile, 0.0)
    assert half_box(profile, 1.0, 0.0) == profile.half_extents_m


@pytest.mark.parametrize(
    ("profile", "yaw", "tilt", "box"),
    [
        (CAN, 0.0, LYING_RAD, (0.061, 0.033, 0.033)),
        (CAN, SIDEWAYS, LYING_RAD, (0.033, 0.061, 0.033)),
        # x: 33 cos 30 + 61 sin 30 mm, z: 33 sin 30 + 61 cos 30 mm
        (CAN, 0.0, math.pi / 6, (0.059079, 0.033, 0.069328)),
        (EGG, 0.0, LYING_RAD, (0.029, 0.022, 0.022)),
        # root of (22^2 + 29^2) / 2 mm
        (EGG, 0.0, math.pi / 4, (0.025739, 0.022, 0.025739)),
        (ONION, 0.3, 0.8, (0.036, 0.036, 0.036)),
    ],
    ids=["can_x", "can_y", "can_30_deg", "egg_lying", "egg_45_deg", "onion"],
)
def test_box_around_a_turned_item(profile, yaw, tilt, box):
    assert half_box(profile, yaw, tilt) == pytest.approx(box, abs=1e-6)


def test_only_a_standing_can_has_a_flat_top():
    assert has_flat_top(CAN, 0.0)
    assert not has_flat_top(CAN, LYING_RAD)
    assert not has_flat_top(EGG, 0.0)


def test_small_leans_settle_and_big_ones_tip_over():
    assert stable_tilt(CAN, MAX_LEAN / 2, MAX_LEAN) == 0
    assert stable_tilt(CAN, LYING_RAD - MAX_LEAN / 2, MAX_LEAN) == LYING_RAD
    assert stable_tilt(CAN, math.pi / 4, MAX_LEAN) is None
    assert stable_tilt(ONION, math.pi / 4, MAX_LEAN) == 0


@pytest.mark.parametrize("tilt", [-0.1, 2.0, math.nan])
def test_impossible_tilts_are_refused(tilt):
    with pytest.raises(ValueError, match="tilt"):
        stable_tilt(CAN, tilt, MAX_LEAN)
