"""
test_closed_loop.py
What:  Checks re-planning before motion, the lift, and that the dry run never moves the arm.
"""

from dataclasses import replace
from pathlib import Path

import pytest

from packing.benchmark import closed_loop
from packing.benchmark.closed_loop import pack_order
from packing.schema import (
    EpisodeResult,
    EpisodeStatus,
    Item,
    ItemClass,
    PackStep,
    Plan,
    PlanDecision,
    StagedItem,
    Status,
    StepOutcome,
    TargetPose,
    VetoReason,
    VetoRecord,
    load_params,
)

PARAMS = load_params(Path(__file__).parents[1] / "params.yaml")
EGG = StagedItem(Item("loose_egg_01", PARAMS.profiles[ItemClass.LOOSE_EGG]), (0.0, 0.0, 0.0))
CAN = StagedItem(Item("coke_can_01", PARAMS.profiles[ItemClass.COKE_CAN]), (0.0, 0.0, 0.0))
GOOD, BAD = ("coke_can_01", "loose_egg_01"), ("loose_egg_01", "coke_can_01")
VETO = VetoRecord("coke_can_01", PlanDecision(False, VetoReason.STACK_OVERLOAD, "loose_egg_01"))


class ScriptedPlanner:
    name = "scripted"

    def __init__(self, *orders):
        self.orders = list(orders)
        self.requests = []

    def plan(self, request):
        self.requests.append(request)
        return Plan(self.orders.pop(0), self.name)


class FakeExecutor:
    def __init__(self, lift=None):
        self.lifts = 0
        self.outcome = lift or StepOutcome(Status.OK, duration_s=2.0)

    def execute(self, step):
        raise AssertionError("fake_episode never gets here")

    def lift(self):
        self.lifts += 1
        return self.outcome


@pytest.fixture(autouse=True)
def episode_calls(monkeypatch):
    """The gate accepts GOOD and stops BAD after the egg; records if an executor was given."""
    calls = []

    def fake_episode(observed, planner, params, judge=None, executor=None):
        order = planner.plan(None).order
        calls.append((order, executor))
        packed = order if order == GOOD else order[:1]
        by_id = {s.item.item_id: s for s in observed}
        steps = [PackStep(by_id[i].item, by_id[i], TargetPose(0, 0, 0), 0.1) for i in packed]
        return EpisodeResult(
            planner=planner.name,
            status=EpisodeStatus.COMPLETE if order == GOOD else EpisodeStatus.INCOMPLETE,
            steps=tuple(steps),
            skipped=order[len(packed) :],
            vetoes=() if order == GOOD else (VETO, replace(VETO, item_id="loose_egg_01")),
            faults=(),
            warned_item_ids=frozenset(),
            packing_density_pct=50.0,
            cycle_time_s=1.0,
        )

    monkeypatch.setattr(closed_loop, "run_episode", fake_episode)
    return calls


def test_rejected_order_is_replanned_before_any_motion(episode_calls):
    planner, executor = ScriptedPlanner(BAD, GOOD), FakeExecutor()
    result = pack_order((EGG, CAN), planner, PARAMS, executor=executor, max_replans=2)
    assert episode_calls == [(BAD, None), (GOOD, None), (GOOD, executor)]
    assert (result.status, result.replans) == (EpisodeStatus.COMPLETE, 1)
    first, second = planner.requests
    assert first.vetoes == ()
    # the whole order again, with the vetoes of the item that did not fit
    assert second.items == (EGG, CAN)
    assert second.vetoes == (VETO,)


def test_replans_are_limited_and_the_best_plan_runs(episode_calls):
    planner, executor = ScriptedPlanner(BAD, BAD, BAD), FakeExecutor()
    result = pack_order((EGG, CAN), planner, PARAMS, executor=executor, max_replans=1)
    assert (result.status, result.replans) == (EpisodeStatus.INCOMPLETE, 1)
    assert len(planner.requests) == 2  # noqa: PLR2004
    assert executor.lifts == 0


def test_no_executor_means_a_dry_run(episode_calls):
    assert pack_order((EGG, CAN), ScriptedPlanner(GOOD), PARAMS).status is EpisodeStatus.COMPLETE
    assert episode_calls == [(GOOD, None)]


@pytest.mark.parametrize(
    ("lift", "status"),
    [
        (StepOutcome(Status.OK, 2.0), EpisodeStatus.COMPLETE),
        (StepOutcome(Status.WARNING, 2.0), EpisodeStatus.COMPLETE),
        (StepOutcome(Status.WARNING, 2.0, completed=False), EpisodeStatus.INCOMPLETE),
        (StepOutcome(Status.RUPTURE, 2.0), EpisodeStatus.RUPTURED),
    ],
)
def test_lift_decides_the_final_status(lift, status):
    executor = FakeExecutor(lift)
    result = pack_order((EGG, CAN), ScriptedPlanner(GOOD), PARAMS, executor=executor)
    assert (result.status, executor.lifts) == (status, 1)
    assert result.cycle_time_s == pytest.approx(3.0)


def test_negative_replans_are_refused():
    with pytest.raises(ValueError, match="max_replans"):
        pack_order((EGG,), ScriptedPlanner(GOOD), PARAMS, max_replans=-1)
