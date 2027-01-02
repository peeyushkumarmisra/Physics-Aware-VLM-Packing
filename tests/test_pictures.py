"""
test_pictures.py
What:  Checks the labelled pictures: right names on the right pixels, repeatable, and storable.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from packing.perception.pictures import (
    Group,
    keep_visible,
    load_picture,
    load_picture_params,
    make_table_pictures,
    save_picture,
)
from packing.schema import load_params
from packing.sim.messy import load_table_params
from packing.sim.params import load_sim_params

PATH = Path(__file__).parents[1] / "params.yaml"
PICTURES = replace(load_picture_params(PATH), views_per_table=2)
BLOCKS = (load_params(PATH), load_sim_params(PATH), load_table_params(PATH), PICTURES)


@pytest.fixture(scope="module")
def shots(gl):
    return make_table_pictures(*BLOCKS, Group.TRAIN, 0)


def test_small_slivers_are_dropped():
    truth = np.array([[0, 0, -1], [1, 2, 2]])
    labels, names = keep_visible(truth, ("onion", "tomato", "coke_can"), min_px=2)
    assert names == ("onion", "coke_can")
    assert labels.tolist() == [[1, 1, 0], [0, 2, 2]]


def test_every_label_has_a_name_and_enough_pixels(shots):
    assert len(shots) == PICTURES.views_per_table
    assert any(shot.names for shot in shots)
    for shot in shots:
        numbers, pixels = np.unique(shot.labels[shot.labels > 0], return_counts=True)
        assert numbers.tolist() == list(range(1, len(shot.names) + 1))
        assert (pixels >= PICTURES.min_item_px).all()
        assert set(shot.names) <= set(BLOCKS[0].profiles)


def test_views_differ_and_groups_differ(shots):
    first, second = shots
    assert (first.rgb != second.rgb).any()
    other = make_table_pictures(*BLOCKS, Group.TEST, 0)[0]
    assert (first.rgb != other.rgb).any()


def test_same_table_same_labels(shots):
    again = make_table_pictures(*BLOCKS, Group.TRAIN, 0)
    for old, new in zip(shots, again, strict=True):
        assert old.names == new.names
        assert (old.labels == new.labels).all()


def test_saving_changes_nothing(shots, tmp_path):
    path = tmp_path / "shot.npz"
    save_picture(path, shots[0])
    loaded = load_picture(path)
    assert (loaded.rgb == shots[0].rgb).all()
    assert (loaded.labels == shots[0].labels).all()
    assert (loaded.names, loaded.mess) == (shots[0].names, shots[0].mess)


def test_unknown_group_is_refused(tmp_path):
    text = PATH.read_text(encoding="utf-8").replace("val: 30", "exam: 30")
    (tmp_path / "params.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="groups"):
        load_picture_params(tmp_path / "params.yaml")
