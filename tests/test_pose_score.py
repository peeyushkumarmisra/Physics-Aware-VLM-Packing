"""
test_pose_score.py
What:  Checks the comparison of found and true poses, on small hand-made cases.
"""

import math
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from packing.perception.pose import SeenPose
from packing.perception.pose_score import (
    Outline,
    explain_outlines,
    measure,
    pose_report,
    share_within,
    touches_edge,
)
from packing.schema import BodyPose, load_params
from packing.sim.messy import Mess

PROFILES = load_params(Path(__file__).parents[1] / "params.yaml").profiles
CAN, ONION = PROFILES["coke_can"], PROFILES["onion"]
GOAL_M, SHARE = 0.005, 0.9


def error(profile, off_m, cut=False):
    seen = SeenPose((off_m, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0)
    return measure(seen, BodyPose((0.0, 0.0, 0.0)), profile, Mess.APART, cut)


def box(rows, columns):
    mask = np.zeros((10, 20), bool)
    mask[slice(*rows), slice(*columns)] = True
    return mask


def test_every_outline_gets_its_explanation():
    truth = np.full((10, 20), -1)
    big, other, small = box((1, 5), (1, 9)), box((6, 9), (1, 9)), box((1, 2), (15, 17))
    truth[big], truth[other], truth[small] = 0, 1, 2
    masks = [big, big, small, box((6, 9), (1, 3)), box((6, 9), (12, 18))]
    kinds = explain_outlines(truth, masks, min_px=5, min_overlap=0.7)
    assert kinds == [
        (Outline.ITEM, 0),
        (Outline.SECOND, 0),
        (Outline.SMALL, 2),
        (Outline.PART, 1),
        (Outline.NOTHING, -1),
    ]


def test_edge_is_noticed():
    assert touches_edge(box((0, 3), (4, 8)))
    assert touches_edge(box((3, 5), (15, 20)))
    assert not touches_edge(box((1, 9), (1, 19)))


def test_upside_down_is_no_error_and_lying_is():
    flipped = BodyPose((0.0, 0.0, 0.003), np.diag([1.0, -1.0, -1.0]))
    lying = BodyPose((0.0, 0.0, 0.0), np.array([[0.0, 0, 1], [0, 1, 0], [-1, 0, 0]]))
    seen = SeenPose((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0)
    same = measure(seen, flipped, CAN, Mess.APART, cut=False)
    assert same.position_m == pytest.approx(0.003)
    assert same.tilt_rad == pytest.approx(0.0)
    wrong = measure(seen, lying, CAN, Mess.APART, cut=False)
    assert wrong.tilt_rad == pytest.approx(math.pi / 2)
    assert measure(seen, lying, ONION, Mess.APART, cut=False).tilt_rad is None


def test_share_counts_whole_items_only():
    errors = [error(CAN, 0.001), error(CAN, 0.009), error(CAN, 0.05, cut=True)]
    assert share_within(errors, ["coke_can", "onion"], GOAL_M) == {"coke_can": 0.5, "onion": 0.0}


def test_report_has_a_row_for_every_group():
    errors = [error(CAN, 0.001), error(ONION, 0.002), error(CAN, 0.05, cut=True)]
    text = pose_report(errors, Counter({Outline.SMALL: 3}), GOAL_M, SHARE)
    for title in ("coke_can", "onion", "apart", "all whole", "cut by edge", "<=5 mm"):
        assert title in text
    assert "rolling" not in text
    assert f"3  {Outline.SMALL}" in text
