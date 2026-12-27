"""
test_episodes.py
What:  Checks the benchmark episodes: item sets, seeding, layout and true limits.
"""

import math
from collections import Counter
from dataclasses import fields, replace
from itertools import combinations
from pathlib import Path

import pytest
import yaml

from packing.benchmark import episodes
from packing.benchmark.episodes import draw_item_sets, load_benchmark_params, make_episodes
from packing.schema import load_params

PARAMS_PATH = Path(__file__).parents[1] / "params.yaml"
PARAMS = load_params(PARAMS_PATH)
BENCH = load_benchmark_params(PARAMS_PATH)
TOLERANCE = 1e-9


@pytest.fixture(autouse=True)
def perfect_observe(monkeypatch):
    monkeypatch.setattr(episodes, "observe", lambda staged, *_: tuple(staged))


def radius(staged):
    return max(staged.item.profile.half_extents_m[:-1])


def test_same_seed_same_episodes():
    first = make_episodes(PARAMS, BENCH)
    assert first == make_episodes(PARAMS, BENCH)
    assert first != make_episodes(PARAMS, replace(BENCH, seed=BENCH.seed + 1))


def test_item_sets_are_distinct_limited_and_mixed():
    sets = draw_item_sets(BENCH, PARAMS.profiles)
    assert len(set(sets)) == len(sets) == BENCH.item_sets
    for classes in sets:
        assert len(classes) == BENCH.items_per_order
        assert list(classes) == sorted(classes)
        assert max(Counter(classes).values()) <= BENCH.max_per_class
        assert {PARAMS.profiles[cls].fragile for cls in classes} == {True, False}


def test_more_repeats_or_sets_leave_existing_episodes_unchanged():
    base = make_episodes(PARAMS, BENCH)
    assert len(base) == BENCH.item_sets * BENCH.repeats
    more_repeats = make_episodes(PARAMS, replace(BENCH, repeats=BENCH.repeats + 1))
    by_id = {episode.episode_id: episode for episode in more_repeats}
    assert all(by_id[episode.episode_id] == episode for episode in base)
    more_sets = make_episodes(PARAMS, replace(BENCH, item_sets=BENCH.item_sets + 1))
    assert more_sets[: len(base)] == base


def test_ids_are_unique_and_shared_by_the_repeats_of_a_set():
    built = make_episodes(PARAMS, BENCH)
    assert len({episode.episode_id for episode in built}) == len(built)
    ids_per_set = {}
    for episode in built:
        ids = tuple(staged.item.item_id for staged in episode.staged)
        assert len(set(ids)) == BENCH.items_per_order
        assert ids_per_set.setdefault(episode.item_set, ids) == ids


def test_repeats_differ_in_layout_and_limits():
    first, second = make_episodes(PARAMS, BENCH)[:2]
    assert first.item_set == second.item_set
    assert first.staged != second.staged
    assert first.true_limits != second.true_limits


def test_items_rest_inside_the_area_without_overlap():
    *center, surface_z = PARAMS.staging_area.center_m
    *size, _ = PARAMS.staging_area.size_m
    for episode in make_episodes(PARAMS, BENCH):
        for staged in episode.staged:
            *xy, z = staged.position_m
            assert z - staged.item.profile.half_extents_m[-1] == pytest.approx(surface_z)
            for value, middle, length in zip(xy, center, size, strict=True):
                assert abs(value - middle) + radius(staged) <= length / 2 + TOLERANCE
        for a, b in combinations(episode.staged, 2):
            gap = math.dist(a.position_m[:-1], b.position_m[:-1])
            assert gap >= radius(a) + radius(b) + BENCH.min_gap_m - TOLERANCE


def test_true_limits_stay_in_spread():
    for episode in make_episodes(PARAMS, BENCH):
        assert set(episode.true_limits) == {staged.item.item_id for staged in episode.staged}
        for staged in episode.staged:
            nominal = staged.item.profile.nominal_limits
            true = episode.true_limits[staged.item.item_id]
            for f in fields(nominal):
                value = getattr(nominal, f.name)
                if value is None:
                    assert getattr(true, f.name) is None
                else:
                    ratio = getattr(true, f.name) / value
                    assert abs(ratio - 1) <= PARAMS.limit_spread + TOLERANCE


@pytest.mark.parametrize(
    "change",
    [
        {"item_sets": 0},
        {"repeats": 0},
        {"items_per_order": 0},
        {"max_per_class": 0},
        {"seed": -1},
        {"max_replans": -1},
        {"min_gap_m": -0.01},
        {"max_per_class": 1, "items_per_order": 6},
        {"source": "guess"},
    ],
)
def test_bad_params_are_refused(tmp_path, change):
    raw = yaml.safe_load(PARAMS_PATH.read_text(encoding="utf-8"))
    raw["tunable"]["benchmark"].update(change)
    path = tmp_path / "params.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        load_benchmark_params(path)


def test_impossible_requests_are_refused():
    with pytest.raises(ValueError, match="item sets exist"):
        draw_item_sets(replace(BENCH, item_sets=10**6), PARAMS.profiles)
    tiny_area = replace(PARAMS.staging_area, size_m=PARAMS.bag_size_m)
    with pytest.raises(ValueError, match="cells"):
        make_episodes(replace(PARAMS, staging_area=tiny_area), BENCH)
