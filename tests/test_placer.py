"""
test_placer.py
What:  Checks slot geometry, slot ranking and packing density on the default bag and tight bags.
"""

import itertools
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from packing.placer import candidate_poses, packing_density_pct
from packing.schema import BagState, Item, TargetPose, load_params
from packing.shapes import LYING_RAD, half_box

PARAMS = load_params(Path(__file__).parents[1] / "params.yaml")
PLANNING = PARAMS.planning
EMPTY = BagState(PARAMS.bag_size_m)
TOLERANCE_M = 1e-9
RANDOM_ORDERS = 20
RANDOM_ORDER_LENGTH = 8


def _item(cls, number=1, half_extents_m=None):
    profile = PARAMS.profiles[cls]
    if half_extents_m is not None:
        profile = replace(profile, half_extents_m=half_extents_m)
    return Item(f"{cls}_{number:02d}", profile)


CAN = _item("coke_can")
EGG = _item("loose_egg")
ONION = _item("onion")
PAPER = _item("tissue_roll")
FIVE = [_item(cls) for cls in PARAMS.profiles]
LONG = _item("onion", half_extents_m=(0.06, 0.03, 0.03))


def _slots(item, bag, params=PLANNING, no_stack_on=(), tilt_rad=0.0):
    return list(candidate_poses(item, bag, params, no_stack_on, tilt_rad))


def _half(item):
    return item.profile.half_extents_m


def _tight_bag(item):
    side = 2 * (_half(item)[0] + 2 * PLANNING.clearance_m)
    return BagState((side, side, PARAMS.bag_size_m[2]))


def _assert_legal(item, pose, bag):
    radius, _, hz = _half(item)
    bottom = pose.z - hz
    for centre, size in zip((pose.x, pose.y), bag.size_m, strict=False):
        assert abs(centre) + radius + PLANNING.clearance_m <= size / 2 + TOLERANCE_M
    assert bottom >= 0
    assert pose.z + hz <= bag.size_m[2] + TOLERANCE_M
    tops = [0.0]
    for p in bag.placed:
        dist = math.hypot(pose.x - p.pose.x, pose.y - p.pose.y)
        top = p.pose.z + _half(p.item)[2]
        if dist < radius + _half(p.item)[0] + PLANNING.clearance_m - TOLERANCE_M:
            tops.append(top)
    assert bottom == pytest.approx(max(tops), abs=TOLERANCE_M)


def _fits(bag, order):
    # tries other slots when one leads to a dead end, leftmost first because it leaves most room
    if not order:
        return True
    item, *rest = order
    slots = sorted(_slots(item, bag), key=lambda s: s.x)
    return any(_fits(bag.with_item(item, slot), rest) for slot in slots)


@pytest.mark.parametrize("item", FIVE, ids=lambda item: item.item_id)
def test_first_item_stands_on_the_floor_in_the_corner(item):
    radius, _, hz = _half(item)
    slots = _slots(item, EMPTY)
    assert {s.z for s in slots} == {hz}
    assert slots[0].x == pytest.approx(radius + PLANNING.clearance_m - EMPTY.size_m[0] / 2)
    assert slots[0].y == pytest.approx(radius + PLANNING.clearance_m - EMPTY.size_m[1] / 2)


def test_random_orders_never_collide_and_stay_in_the_bag():
    rng = np.random.default_rng(0)
    classes = list(PARAMS.profiles)
    stacked = False
    for _ in range(RANDOM_ORDERS):
        bag = EMPTY
        for number, index in enumerate(rng.integers(len(classes), size=RANDOM_ORDER_LENGTH)):
            item = _item(classes[index], number)
            slots = _slots(item, bag)
            for slot in slots:
                _assert_legal(item, slot, bag)
            if slots:
                bag = bag.with_item(item, slots[rng.integers(len(slots))])
                stacked |= bag.placed[-1].pose.z > _half(item)[2]
    assert stacked


@pytest.mark.parametrize(("item", "count"), [(CAN, 2), (PAPER, 3)])
def test_stack_grows_by_item_height_until_the_bag_is_full(item, count):
    bag = _tight_bag(item)
    for level in range(count):
        slot = _slots(item, bag)[0]
        assert slot.z == pytest.approx((2 * level + 1) * _half(item)[2])
        bag = bag.with_item(item, slot)
    assert _slots(item, bag) == []


def test_nothing_is_yielded_when_the_bag_is_too_small():
    width, depth, _ = EMPTY.size_m
    assert _slots(CAN, BagState((width, depth, _half(CAN)[2]))) == []
    assert _slots(CAN, BagState((_half(CAN)[0], depth, EMPTY.size_m[2]))) == []


def test_best_stacked_slot_is_centred_even_off_the_grid():
    below = TargetPose(0.013, 0.007, _half(CAN)[2])
    slots = _slots(CAN, EMPTY.with_item(_item("coke_can", 2), below))
    best = next(s for s in slots if s.z > below.z)
    assert (best.x, best.y) == pytest.approx((below.x, below.y))
    assert best.z == pytest.approx(3 * below.z)


def test_poor_support_is_skipped_and_two_supports_add_up():
    radius, _, hz = _half(ONION)
    one = EMPTY.with_item(ONION, TargetPose(0.0, 0.0, hz))
    assert _slots(PAPER, one) == []
    gap = radius + PLANNING.clearance_m / 2
    two = EMPTY.with_item(ONION, TargetPose(-gap, 0.0, hz))
    two = two.with_item(_item("onion", 2), TargetPose(gap, 0.0, hz))
    slots = _slots(PAPER, two)
    assert slots
    assert [s.z for s in slots] == pytest.approx([2 * hz + _half(PAPER)[2]] * len(slots))


def test_one_round_top_is_skipped_but_other_slots_are_still_offered():
    onion = EMPTY.with_item(ONION, TargetPose(0.0, 0.0, _half(ONION)[2]))
    assert {s.z for s in _slots(EGG, onion)} == {_half(EGG)[2]}
    tight = _tight_bag(ONION)
    assert _slots(EGG, tight.with_item(ONION, _slots(ONION, tight)[0])) == []


def test_no_stack_on_is_obeyed():
    bag = EMPTY.with_item(CAN, TargetPose(0.0, 0.0, _half(CAN)[2]))
    floor = _half(EGG)[2]
    assert any(s.z > floor for s in _slots(EGG, bag))
    slots = _slots(EGG, bag, no_stack_on={CAN.item_id})
    assert {s.z for s in slots} == {floor}
    tight = _tight_bag(CAN)
    tight = tight.with_item(CAN, _slots(CAN, tight)[0])
    assert _slots(EGG, tight)
    assert _slots(EGG, tight, no_stack_on={CAN.item_id}) == []


def test_an_item_may_stand_high_above_a_protected_neighbour():
    # the onion on the can reaches over the egg, but does not touch it
    egg = TargetPose(0.0, -0.013, _half(EGG)[2])
    can = TargetPose(0.0, 0.045, _half(CAN)[2])
    bag = EMPTY.with_item(EGG, egg).with_item(CAN, can)
    slots = _slots(ONION, bag, no_stack_on={EGG.item_id})
    best = next(s for s in slots if s.z > can.z)
    wall = EMPTY.size_m[1] / 2 - _half(ONION)[1] - PLANNING.clearance_m
    assert (best.x, best.y) == pytest.approx((can.x, wall))


def test_slots_are_repeatable_distinct_and_cover_every_height():
    bag = EMPTY
    for item in (CAN, PAPER):
        bag = bag.with_item(item, _slots(item, bag)[0])
    slots = _slots(EGG, bag)
    assert slots == _slots(EGG, bag)
    assert len(slots) <= PLANNING.max_slots
    assert [s.z for s in slots] == sorted(s.z for s in slots)
    for i, a in enumerate(slots):
        for b in slots[:i]:
            assert a.z != b.z or math.hypot(a.x - b.x, a.y - b.y) >= _half(EGG)[0]
    rests = [0.0, 2 * _half(PAPER)[2], 2 * _half(CAN)[2]]
    few = _slots(EGG, bag, replace(PLANNING, max_slots=len(rests)))
    assert [s.z - _half(EGG)[2] for s in few] == pytest.approx(rests)


def test_five_typical_items_fit_unless_the_wide_roll_comes_too_late():
    stuck = [order for order in itertools.permutations(FIVE) if not _fits(EMPTY, order)]
    # the roll needs free floor, because nothing may stand on one round top
    wide_first = ("tomato", "onion", "coke_can")
    for order in stuck:
        classes = [item.profile.cls for item in order]
        roll = classes.index("tissue_roll")
        assert all(classes.index(cls) < roll for cls in wide_first)


def test_yaw_only_matters_for_items_that_are_not_round():
    assert {s.yaw for s in _slots(CAN, EMPTY)} == {PLANNING.yaw_candidates_rad[0]}
    assert {s.yaw for s in _slots(LONG, EMPTY)} == set(PLANNING.yaw_candidates_rad)
    narrow = BagState((0.08, 0.16, EMPTY.size_m[2]))
    assert {s.yaw for s in _slots(LONG, narrow)} == {PLANNING.yaw_candidates_rad[1]}


def test_neighbours_keep_clear_of_a_long_item():
    hx, hy, hz = _half(LONG)
    bag = EMPTY.with_item(LONG, TargetPose(0.0, 0.0, hz))
    on_floor = [s for s in _slots(EGG, bag) if s.z == _half(EGG)[2]]
    assert on_floor
    for s in on_floor:
        dist = math.hypot(max(abs(s.x) - hx, 0.0), max(abs(s.y) - hy, 0.0))
        assert dist >= _half(EGG)[0] + PLANNING.clearance_m - TOLERANCE_M


def test_density_matches_a_hand_calculation():
    can = _item("coke_can", half_extents_m=(0.033, 0.033, 0.061))
    egg = _item("loose_egg", half_extents_m=(0.022, 0.022, 0.029))
    bag = BagState((0.20, 0.16, 0.30))
    assert packing_density_pct(bag) == 0
    bag = bag.with_item(can, TargetPose(0.0, 0.0, 0.061))
    bag = bag.with_item(egg, TargetPose(0.0, 0.0, 0.151))
    # (417.386 + 58.794) cm^3 / (20 cm * 16 cm * 18 cm)
    assert packing_density_pct(bag) == pytest.approx(8.267, abs=1e-3)


def test_a_lying_can_stays_lying_along_either_wall():
    slots = _slots(CAN, EMPTY, tilt_rad=LYING_RAD)
    assert {s.yaw for s in slots} == set(PLANNING.yaw_candidates_rad)
    assert {s.tilt_rad for s in slots} == {LYING_RAD}
    for s in slots:
        half = half_box(CAN.profile, s.yaw, s.tilt_rad)
        assert s.z == pytest.approx(_half(CAN)[0])
        for centre, reach, size in zip((s.x, s.y), half, EMPTY.size_m, strict=False):
            assert abs(centre) + reach + PLANNING.clearance_m <= size / 2 + TOLERANCE_M


def test_a_slight_lean_changes_no_slot_and_a_strong_one_has_none():
    assert _slots(CAN, EMPTY, tilt_rad=PLANNING.max_lean_rad / 2) == _slots(CAN, EMPTY)
    assert _slots(CAN, EMPTY, tilt_rad=math.pi / 4) == []


def test_nothing_rests_on_one_lying_can():
    radius, _, hz = _half(CAN)
    room = 4 * PLANNING.clearance_m
    tight = BagState((2 * hz + room, 2 * radius + room, EMPTY.size_m[2]))
    lying = _slots(CAN, tight, tilt_rad=LYING_RAD)[0]
    assert _slots(EGG, tight.with_item(CAN, lying)) == []


def test_a_lying_can_fits_on_a_standing_roll():
    bag = EMPTY.with_item(PAPER, TargetPose(0.0, 0.0, _half(PAPER)[2]))
    slots = _slots(CAN, bag, tilt_rad=LYING_RAD)
    on_top = [s for s in slots if s.z > _half(PAPER)[2]]
    assert on_top
    assert on_top[0].z == pytest.approx(2 * _half(PAPER)[2] + _half(CAN)[0])
    # the floor beside the roll is too narrow: 45 mm to the wall for a can of 66 mm
    assert on_top == slots


def test_density_uses_the_height_of_a_lying_item():
    radius, _, hz = _half(CAN)
    bag = EMPTY.with_item(CAN, TargetPose(0.0, 0.0, radius, 0.0, LYING_RAD))
    length, width, _ = EMPTY.size_m
    share = math.pi * radius**2 * 2 * hz / (length * width * 2 * radius)
    assert packing_density_pct(bag) == pytest.approx(100 * share)
