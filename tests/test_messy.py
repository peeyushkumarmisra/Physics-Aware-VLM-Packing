"""
test_messy.py
What:  Checks the messy table: random angles, three levels, and the same table for the same seed.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from packing.schema import Item, load_params
from packing.sim.messy import (
    Mess,
    bounding_radius,
    drop_items,
    fastest_m_per_s,
    load_table_params,
    scatter,
    wait_until_still,
)
from packing.sim.params import load_sim_params

PATH = Path(__file__).parents[1] / "params.yaml"
PARAMS, SIM, TABLE = load_params(PATH), load_sim_params(PATH), load_table_params(PATH)
ITEMS = tuple(
    Item(f"{cls}_{i}", PARAMS.profiles[cls]) for i in range(2) for cls in PARAMS.profiles
)
SEEDS, FULL_TABLE, SAME_M = range(3), 30, 1e-9
UPRIGHT_COSINE, HIGHEST_CENTER_M = 0.99, 0.3


def drop(mess, seed=0):
    return drop_items(PARAMS, SIM, TABLE, ITEMS, mess, np.random.default_rng(seed))


def touching_pairs(messy):
    """
    Purpose:    Counts which items really touch.
    Input:      messy, MessyTable.
    Output:     Number of item pairs in contact.
    Complexity: O(contacts) time and memory.
    Hazards:    None.
    """
    bodies = set(messy.scene.item_bodies.values())
    pairs = messy.scene.model.geom_bodyid[messy.data.contact.geom]
    return len({frozenset(p) for p in pairs.tolist() if bodies.issuperset(p)})


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("count", [len(ITEMS), FULL_TABLE])
def test_nothing_starts_inside_something_else(seed, count):
    radii = [bounding_radius(PARAMS.profiles[cls]) for cls in PARAMS.profiles]
    radii = np.resize(radii, count)
    spots = scatter(radii, PARAMS.staging_area, TABLE, np.random.default_rng(seed))
    away = np.linalg.norm(spots[:, None] - spots[None], axis=-1)
    np.fill_diagonal(away, math.inf)
    assert (away >= radii[:, None] + radii[None]).all()


@pytest.mark.parametrize("mess", [Mess.APART, Mess.TOUCHING])
def test_items_come_to_rest_on_the_table_at_mixed_angles(mess):
    messy = drop(mess)
    assert messy.still
    bodies = list(messy.scene.item_bodies.values())
    heights = messy.data.xpos[bodies, 2]
    assert (heights > 0).all()
    assert (heights < HIGHEST_CENTER_M).all()
    upright = abs(messy.data.xmat[bodies, -1]) > UPRIGHT_COSINE
    assert not upright.all()


def test_gathered_items_touch_more():
    apart, touching = (
        sum(touching_pairs(drop(mess, seed)) for seed in SEEDS)
        for mess in (Mess.APART, Mess.TOUCHING)
    )
    assert touching > apart


def test_rolling_items_move_first_and_then_stop():
    messy = drop(Mess.ROLLING)
    assert not messy.still
    assert fastest_m_per_s(messy) > TABLE.still_speed_m_per_s
    assert wait_until_still(messy, TABLE)


def test_same_seed_same_table():
    first, second, other = (drop(Mess.TOUCHING, seed).data.qpos for seed in (0, 0, 1))
    assert first == pytest.approx(second, abs=SAME_M)
    assert first != pytest.approx(other, abs=SAME_M)
