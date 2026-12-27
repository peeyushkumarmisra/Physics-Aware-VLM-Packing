"""
test_schema.py
What:  Checks params.yaml, the item contract, the true-limit sampler and the plan check.
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from packing.planners.base import PlannerError, check_plan
from packing.schema import (
    Item,
    ItemClass,
    ItemState,
    Metric,
    Plan,
    PlanDecision,
    PlanRequest,
    StagedItem,
    item_contract,
    load_params,
    sample_true_limits,
)

PARAMS = load_params(Path(__file__).parents[1] / "params.yaml")
EGG = Item("loose_egg_01", PARAMS.profiles[ItemClass.LOOSE_EGG])
CAN = Item("coke_can_01", PARAMS.profiles[ItemClass.COKE_CAN])


def test_every_class_has_a_profile():
    assert set(PARAMS.profiles) == set(ItemClass)


def test_contract_matches_spec_and_is_json():
    contract = json.loads(json.dumps(item_contract(EGG, ItemState())))
    assert contract["class"] == "loose_egg"
    assert contract["nominal_limits"]["max_axial_normal_force_N"] == pytest.approx(25.0)
    assert contract["state"]["status"] == "OK"
    assert "max_axial_normal_force_N" not in item_contract(CAN, ItemState())["nominal_limits"]


def test_true_limits_stay_in_spread_and_leave_nominal_alone():
    nominal = EGG.profile.nominal_limits
    rng = np.random.default_rng(0)
    draws = [sample_true_limits([EGG], PARAMS.limit_spread, rng)[EGG.item_id] for _ in range(200)]
    ratios = [d.max_total_normal_force_N / nominal.max_total_normal_force_N for d in draws]
    assert 1 - PARAMS.limit_spread <= min(ratios) < 1 < max(ratios) <= 1 + PARAMS.limit_spread
    assert EGG.profile.nominal_limits == nominal


def test_limits_lookup():
    assert CAN.profile.nominal_limits.get(Metric.AXIAL_NORMAL) is None
    assert CAN.profile.nominal_limits.get(Metric.OUT_OF_BOUNDS) is None


def test_bad_values_are_refused():
    with pytest.raises(ValueError, match="positive"):
        replace(EGG.profile.nominal_limits, max_shear_force_N=-1.0)
    with pytest.raises(ValueError, match="reason"):
        PlanDecision(approved=False)


@pytest.mark.parametrize("order", [("loose_egg_01",), ("loose_egg_01", "ghost_01")])
def test_check_plan_refuses_wrong_ids(order):
    staged = tuple(StagedItem(i, (0.0, 0.0, 0.0)) for i in (EGG, CAN))
    request = PlanRequest(staged, PARAMS.bag_size_m)
    with pytest.raises(PlannerError):
        check_plan(Plan(order, "test"), request)
    check_plan(Plan(("coke_can_01", "loose_egg_01"), "test"), request)
