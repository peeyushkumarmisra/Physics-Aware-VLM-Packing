"""
test_staging.py
What:  Checks the synthetic perception: pose jitter, label swaps, reproducibility.
"""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from packing.schema import Item, StagedItem, load_params
from packing.staging import observe

PARAMS = load_params(Path(__file__).parents[1] / "params.yaml")
PROFILES = PARAMS.profiles
QUIET = replace(
    PARAMS.staging, position_jitter_std_m=0.0, yaw_jitter_std_rad=0.0, label_noise_prob=0.0
)
TRUTH = tuple(
    StagedItem(Item(f"{cls}_01", PROFILES[cls]), (0.1 * i, -0.3, 0.05), 0.2 * i)
    for i, cls in enumerate(PARAMS.profiles)
)


def look(params, seed=0, staged=TRUTH):
    return observe(staged, params, PROFILES, np.random.default_rng(seed))


def test_zero_noise_returns_the_input():
    assert look(QUIET) == TRUTH


def test_jitter_has_the_requested_spread_on_every_axis():
    yaw_std, n = 0.1, 2000
    params = replace(PARAMS.staging, yaw_jitter_std_rad=yaw_std)
    seen = look(params, staged=[TRUTH[1]] * n)
    noise = np.array([(*s.position_m, s.yaw_rad) for s in seen])
    noise -= np.array((*TRUTH[1].position_m, TRUTH[1].yaw_rad))
    std = np.array([params.position_jitter_std_m] * 3 + [yaw_std])
    np.testing.assert_allclose(noise.std(axis=0), std, rtol=0.1)
    np.testing.assert_array_less(np.abs(noise.mean(axis=0)), 5 * std / np.sqrt(n))
    correlation = np.corrcoef(noise.T) - np.eye(len(std))
    np.testing.assert_array_less(np.abs(correlation), 0.12)


def test_swapped_label_is_any_other_class_with_its_profile_and_the_same_id():
    egg, n = TRUTH[0], 2000
    seen = look(replace(QUIET, label_noise_prob=1.0), staged=[egg] * n)
    assert {s.item.item_id for s in seen} == {egg.item.item_id}
    assert all(s.item.profile is PROFILES[s.item.profile.cls] for s in seen)
    classes = [s.item.profile.cls for s in seen]
    others = set(PARAMS.profiles) - {egg.item.profile.cls}
    assert set(classes) == others
    shares = [classes.count(cls) / n for cls in others]
    assert shares == pytest.approx([1 / len(others)] * len(others), rel=0.2)


def test_labels_are_swapped_as_often_as_asked():
    prob, n = 0.2, 2000
    seen = look(replace(QUIET, label_noise_prob=prob), staged=[TRUTH[0]] * n)
    assert sum(s.item != TRUTH[0].item for s in seen) / n == pytest.approx(prob, rel=0.25)


def test_seed_decides_everything_and_label_noise_leaves_the_poses_alone():
    noisy = replace(PARAMS.staging, yaw_jitter_std_rad=0.1, label_noise_prob=1.0)
    seen = look(noisy)
    assert seen == look(noisy) != look(noisy, seed=1)
    no_swaps = look(replace(noisy, label_noise_prob=0.0))
    assert [s.item for s in seen] != [s.item for s in no_swaps]
    assert [replace(s, item=t.item) for s, t in zip(seen, TRUTH, strict=True)] == list(no_swaps)


def test_truth_is_unchanged():
    truth, before = list(TRUTH), deepcopy(TRUTH)
    assert look(replace(PARAMS.staging, label_noise_prob=1.0), staged=truth) != before
    assert tuple(truth) == before


def test_tilt_is_passed_on():
    lying = replace(TRUTH[0], tilt_rad=1.5)
    assert look(PARAMS.staging, staged=[lying])[0].tilt_rad == lying.tilt_rad
