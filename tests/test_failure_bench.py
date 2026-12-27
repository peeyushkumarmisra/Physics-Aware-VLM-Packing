"""
test_failure_bench.py
What:  Forced failures in MuJoCo: the right item and metric are blamed, and motion stops.
"""

from pathlib import Path

import numpy as np
import pytest

from packing.control.lift import LiftPhase, load_lift_params
from packing.halt import EmergencyHalt, Phase
from packing.judge import PhysicsJudge
from packing.schema import METRIC_TO_LIMIT, ItemClass, Metric, load_params, sample_true_limits
from packing.sim.bag import load_bag_params
from packing.sim.failure_bench import (
    ISOLATED,
    bench_items,
    culprit_id,
    hold_position,
    isolate_limits,
    load_bench_params,
    press_load,
    run_failure,
)
from packing.sim.lift_rig import LiftRig, load_rig_params, packed_items
from packing.sim.params import load_sim_params

PATH = Path(__file__).parents[1] / "params.yaml"
PARAMS, BAG, RIG = load_params(PATH), load_bag_params(PATH), load_rig_params(PATH)
SIM, BENCH, LIFT = load_sim_params(PATH), load_bench_params(PATH), load_lift_params(PATH)
SEEDS = range(3)
EGG_LIMITS = PARAMS.profiles[ItemClass.LOOSE_EGG].nominal_limits


def draw(placed, seed):
    rng = np.random.default_rng(seed)
    return sample_true_limits([p.item for p in placed], PARAMS.limit_spread, rng)


@pytest.mark.parametrize("metric", METRIC_TO_LIMIT)
def test_isolating_keeps_only_the_wanted_limit(metric):
    isolated = isolate_limits(EGG_LIMITS, metric, BENCH.relax_factor)
    same = {m for m in METRIC_TO_LIMIT if isolated.get(m) == EGG_LIMITS.get(m)}
    extra = {Metric.TOTAL_NORMAL} if metric is Metric.BRUISE_DURATION else set()
    assert same == {metric} | extra


def test_press_load_counts_both_sides():
    lateral = next(f for f in ISOLATED if f.metric is Metric.LATERAL_NORMAL)
    egg_n, can_n = 0.5, 1.0
    sideways, down = press_load(lateral, EGG_LIMITS, egg_n, can_n, BENCH)
    felt = (down + can_n) + (down + can_n + egg_n)
    assert sideways == 0
    assert felt == pytest.approx(BENCH.overload_ratio * EGG_LIMITS.max_lateral_normal_force_N)


def test_every_metric_is_forced():
    assert {f.metric for f in ISOLATED} == set(Metric)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("failure", ISOLATED, ids=lambda f: f.name)
def test_the_right_item_and_metric_are_blamed(failure, seed):
    limits = draw(bench_items(failure, PARAMS, BENCH), seed)
    report = run_failure(failure, PARAMS, SIM, BAG, RIG, BENCH, limits)
    blamed = [(f["item_id"], f["tripped_metric"]) for f in report["faults"]]
    assert blamed == [(culprit_id(failure), failure.metric)]


def test_pinched_lift_halts_and_stays_put():
    placed = packed_items(PARAMS, RIG)
    limits = draw(placed, seed=0)
    rig = LiftRig(PARAMS, SIM, BAG, RIG, placed, PhysicsJudge(PARAMS), limits)
    rig.settle()
    stops = []

    def stop():
        hold_position(rig)
        stops.append(rig.data.ctrl.copy())

    halt = EmergencyHalt(stop)
    rig.world.halt, rig.world.phase = halt, Phase.LIFT
    result = rig.lift(LIFT, BENCH.pinch_torque_N_m)
    report = halt.report()
    assert report["halted"] and report["phase"] == Phase.LIFT and report["faults"]
    # broken by the squeeze itself, not because the bag was jolted
    assert Metric.OUT_OF_BOUNDS not in {f["tripped_metric"] for f in report["faults"]}
    assert result.phase is LiftPhase.HALTED
    assert not result.outcome.completed
    assert len(stops) == 1
    np.testing.assert_array_equal(rig.data.ctrl, stops[0])
