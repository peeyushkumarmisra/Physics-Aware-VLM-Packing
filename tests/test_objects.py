"""
test_objects.py
What:  Checks that objects.csv is the one place for object data, and that bad rows are refused.
"""

import csv
import shutil
from dataclasses import fields
from pathlib import Path

import pytest

from packing.schema import (
    Item,
    ItemClass,
    Limits,
    Metric,
    PlacedItem,
    TargetPose,
    load_objects,
    load_params,
)
from packing.sim.params import load_sim_params
from packing.sim.scene import build_scene

ROOT = Path(__file__).parents[1]
ONION_ID = "onion_01"


@pytest.fixture
def edit(tmp_path):
    """
    Purpose:    Lets a test change the object database without touching the real file.
    Input:      tmp_path, empty folder from pytest.
    Output:     Function: column=text for the onion row -> path of the copied params.yaml.
    Complexity: O(file size) time and memory.
    Hazards:    None.
    """
    shutil.copy(ROOT / "params.yaml", tmp_path)

    def _edit(**changes):
        with (ROOT / "objects.csv").open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        next(row for row in rows if row["name"] == "onion").update(changes)
        with (tmp_path / "objects.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        return tmp_path / "params.yaml"

    return _edit


def test_a_changed_row_changes_the_simulation(edit):
    path = edit(mass_kg="0.5", size_x_m="0.08", size_y_m="0.08", size_z_m="0.08")
    params = load_params(path)
    onion = Item(ONION_ID, params.profiles[ItemClass.ONION])
    placed = [PlacedItem(onion, TargetPose(0.0, 0.0, 0.04))]
    model = build_scene(params, load_sim_params(path), (), placed, with_arm=False).model
    assert model.body(ONION_ID).mass.item() == pytest.approx(0.5)
    assert model.geom(ONION_ID).size[0] == pytest.approx(0.04)


def test_empty_cells_and_overrides(edit):
    path = edit(soft_ratio_overrides="shear=0.5 peak_contact=0.6")
    onion = load_params(path).profiles[ItemClass.ONION]
    assert onion.soft_ratio_overrides == {Metric.SHEAR: 0.5, Metric.PEAK_CONTACT: 0.6}
    assert onion.nominal_limits.max_axial_normal_force_N is None


def test_every_limit_has_a_column():
    header = (ROOT / "objects.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    assert {f.name for f in fields(Limits)} <= set(header)


@pytest.mark.parametrize(
    "change",
    [
        {"mass_kg": "0"},
        {"mass_kg": "heavy"},
        {"mass_kg": ""},
        {"max_shear_force_N": ""},
        {"max_axial_normal_force_N": "9"},
        {"shape": "cube"},
        {"size_x_m": "0.05"},
        {"fragile": "maybe"},
        {"color_rgb": "0.5 0.5"},
        {"source": "guess"},
        {"name": "tomato"},
        {"name": ""},
    ],
)
def test_bad_rows_are_refused(edit, change):
    with pytest.raises(ValueError, match="line"):
        load_objects(edit(**change).parent / "objects.csv")
