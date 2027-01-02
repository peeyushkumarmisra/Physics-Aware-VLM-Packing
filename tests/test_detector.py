"""
test_detector.py
What:  Checks the detector's plumbing with untrained weights: labels, one training run, save and
       load. How well it sees is measured by scripts/check_detector.py.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from packing.perception.detector import Detector, load_detector_params
from packing.perception.pictures import Group, LabelledPicture, save_picture
from packing.perception.training import learning_rate_factor, to_target, train_detector
from packing.sim.messy import Mess

PATH = Path(__file__).parents[1] / "params.yaml"
PARAMS = replace(load_detector_params(PATH), epochs=1, warmup_batches=1, loader_workers=0)
NAMES, SIZE_PX = ("onion", "tomato", "coke_can"), (96, 128)
ONION, CAN = (slice(10, 40), slice(20, 60)), (slice(50, 90), slice(70, 120))


@pytest.fixture
def picture():
    """
    Purpose:    Two coloured rectangles instead of a drawn scene, so no GL backend is needed.
    Input:      None.
    Output:     LabelledPicture.
    Complexity: O(pixels) time and memory.
    Hazards:    None.
    """
    labels = np.zeros(SIZE_PX, np.uint8)
    labels[CAN], labels[ONION] = 1, 2
    rgb = np.stack([labels * 100] * 3, axis=-1)
    return LabelledPicture(rgb, labels, ("coke_can", "onion"), Mess.APART)


def test_target_has_the_right_boxes_and_names(picture):
    target = to_target(picture, NAMES)
    assert target["boxes"].tolist() == [[70, 50, 120, 90], [20, 10, 60, 40]]
    assert target["labels"].tolist() == [3, 1]
    assert target["masks"].sum(dim=(1, 2)).tolist() == [40 * 50, 30 * 40]


def test_a_picture_without_items_is_allowed(picture):
    empty = replace(picture, labels=np.zeros(SIZE_PX, np.uint8), names=())
    assert to_target(empty, NAMES)["boxes"].shape == (0, 4)


def test_an_unknown_object_is_refused(picture):
    with pytest.raises(ValueError):
        to_target(picture, ("coke_can", "tomato"))


def test_learning_rate_rises_then_falls():
    factors = [learning_rate_factor(batch, warmup=10, total=100) for batch in range(100)]
    assert factors[0] < factors[9] > factors[-1]
    assert max(factors) <= 1


def test_train_save_load_and_look(picture, tmp_path):
    for group in (Group.TRAIN, Group.VAL):
        (tmp_path / group).mkdir()
        save_picture(tmp_path / group / "shot.npz", picture)
    best = train_detector(
        tmp_path, tmp_path / "run", NAMES, SIZE_PX, PARAMS, "cpu", pretrained=False
    )
    detector = Detector(best, PARAMS, "cpu")
    assert detector.names == NAMES
    for detection in detector.find(picture.rgb):
        assert detection.name in NAMES
        assert detection.mask.shape == SIZE_PX
