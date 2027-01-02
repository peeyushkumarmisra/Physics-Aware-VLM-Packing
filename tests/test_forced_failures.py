"""
test_forced_failures.py
What:  Forces every failure metric with made-up contact data and checks that the real judge
       blames the right item and metric, and that the arm halts in that very step.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from forced_failures import CAN_ON_EGG, DT_S, END_PRESS, SCENARIOS, SETTLE_S, Scenario, frame

from packing.halt import EmergencyHalt, Phase
from packing.judge import PhysicsJudge
from packing.schema import Item, Limits, Metric, load_params, sample_true_limits

PARAMS = load_params(Path(__file__).parents[1] / "params.yaml")
# one item of every class, plus a twin of each, so blaming "an egg" is not enough
ITEMS = tuple(
    Item(f"{cls}_{n:02d}", PARAMS.profiles[cls]) for cls in PARAMS.profiles for n in (1, 2)
)
SEEDS = range(3)


def run(
    scenario: Scenario | None, true_limits: dict[str, Limits], culprit_id: str, duration_s: float
) -> tuple[dict, int, int | None]:
    """Returns the halt report, how often the arm was stopped, and the step of the stop."""
    judge, step, stops = PhysicsJudge(PARAMS), 0, []
    judge.start_episode(ITEMS, true_limits)
    halt = EmergencyHalt(lambda: stops.append(step))
    for step in range(1, round((SETTLE_S + duration_s) / DT_S)):  # noqa: B007
        inputs = frame(scenario, ITEMS, culprit_id, true_limits[culprit_id], PARAMS, step * DT_S)
        if halt.update(judge.step_monitor(*inputs, DT_S), Phase.LIFT):
            break
    return halt.report(), len(stops), stops[0] if stops else None


def check(scenario: Scenario, true_limits: dict[str, Limits]) -> None:
    culprit_id = f"{scenario.culprit}_02"
    report, stops, stop_step = run(scenario, true_limits, culprit_id, scenario.duration_s)
    assert report["halted"] and stops == 1
    assert len(report["faults"]) == 1, "only the culprit may be blamed"
    fault = report["faults"][0]
    assert (fault["item_id"], fault["class"]) == (culprit_id, scenario.culprit)
    assert fault["tripped_metric"] == scenario.metric
    assert fault["contact_source"] == scenario.source
    assert fault["time_s"] == pytest.approx(stop_step * DT_S)
    assert fault["time_s"] >= SETTLE_S
    if scenario.metric != Metric.OUT_OF_BOUNDS:
        assert fault["limit"] == true_limits[culprit_id].get(scenario.metric)
        assert fault["value"] > fault["limit"]


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.name)
def test_forced_failure_is_isolated(scenario, seed):
    limits = sample_true_limits(ITEMS, PARAMS.limit_spread, np.random.default_rng(seed))
    check(scenario, limits)


def test_axial_metric_works_once_it_can_be_reached():
    limits = {i.item_id: i.profile.nominal_limits for i in ITEMS}
    egg = limits["loose_egg_02"]
    reachable = 2 * egg.max_axial_normal_force_N
    limits["loose_egg_02"] = replace(
        egg, max_total_normal_force_N=reachable, max_peak_contact_force_N=reachable
    )
    check(END_PRESS, limits)


def test_every_metric_is_forced():
    assert {s.metric for s in (*SCENARIOS, END_PRESS)} == set(Metric)


def test_quiet_run_never_halts():
    limits = sample_true_limits(ITEMS, PARAMS.limit_spread, np.random.default_rng(0))
    report, stops, _ = run(None, limits, "loose_egg_01", 3.0)
    assert not report["halted"] and stops == 0


def test_can_resting_on_a_lying_egg_breaks_it_over_time():
    """About 7.9 N of the nominal 8 N lateral limit: no instant break, but over the soft limit."""
    limits = {i.item_id: i.profile.nominal_limits for i in ITEMS}
    report, _, _ = run(CAN_ON_EGG, limits, "loose_egg_02", CAN_ON_EGG.duration_s)
    fault = report["faults"][0]
    assert (fault["item_id"], fault["tripped_metric"]) == ("loose_egg_02", CAN_ON_EGG.metric)
