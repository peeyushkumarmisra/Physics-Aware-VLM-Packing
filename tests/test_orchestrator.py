"""
test_orchestrator.py
What:  Checks the VETO cascade order and halts with scripted fakes.
"""

from dataclasses import replace
from pathlib import Path

import pytest

import packing.orchestrator as orchestrator
from packing.planners.base import PlannerError
from packing.schema import (
    EpisodeStatus,
    FaultReport,
    Item,
    Metric,
    Plan,
    PlanDecision,
    StagedItem,
    Status,
    StepOutcome,
    TargetPose,
    VetoReason,
    load_params,
)

PARAMS = load_params(Path(__file__).parents[1] / "params.yaml")
FAST, *SLOWER = PARAMS.planning.approach_speeds_m_per_s
SLOTS = [TargetPose(0.0, 0.0, 0.1), TargetPose(0.05, 0.0, 0.1)]
OK = PlanDecision(approved=True)


def veto(reason):
    return PlanDecision(approved=False, reason=reason)


def staged(*ids):
    profile = PARAMS.profiles["onion"]
    return [StagedItem(Item(i, profile), (0.5, -0.35, 0.036)) for i in ids]


class FakePlanner:
    name = "fake"

    def __init__(self, *orders):
        self.orders, self.requests = list(orders), []

    def plan(self, request):
        self.requests.append(request)
        return Plan(tuple(self.orders.pop(0)), self.name)


class FakeJudge:
    """rule(item_id, slot index, speed, ids already in the bag) -> PlanDecision"""

    def __init__(self, rule):
        self.rule, self.calls = rule, []

    def evaluate_plan(self, item, pose, bag, speed):
        self.calls.append((item.item_id, SLOTS.index(pose), speed))
        return self.rule(item.item_id, SLOTS.index(pose), speed, len(bag.placed))


@pytest.fixture(autouse=True)
def two_slots(monkeypatch):
    monkeypatch.setattr(orchestrator, "candidate_poses", lambda *args: iter(SLOTS))
    monkeypatch.setattr(orchestrator, "packing_density_pct", lambda bag: float(len(bag.placed)))


def order_of(result):
    return [s.item.item_id for s in result.steps]


def test_slows_down_before_trying_another_slot():
    judge = FakeJudge(lambda i, slot, v, n: OK if slot == 1 else veto(VetoReason.IMPACT_TOO_HIGH))
    result = orchestrator.run_episode(staged("a"), FakePlanner("a"), PARAMS, judge)
    assert judge.calls == [("a", 0, FAST), *(("a", 0, v) for v in SLOWER), ("a", 1, FAST)]
    assert result.status is EpisodeStatus.COMPLETE
    assert len(result.vetoes) == 1 + len(SLOWER)


def test_other_vetoes_go_straight_to_the_next_slot():
    judge = FakeJudge(lambda i, slot, v, n: OK if slot == 1 else veto(VetoReason.STACK_OVERLOAD))
    orchestrator.run_episode(staged("a"), FakePlanner("a"), PARAMS, judge)
    assert judge.calls == [("a", 0, FAST), ("a", 1, FAST)]


def test_defers_an_item_and_retries_it_last():
    judge = FakeJudge(
        lambda i, slot, v, n: (
            OK if i != "a" or n == len("bc") else veto(VetoReason.UNSTABLE_SUPPORT)
        )
    )
    result = orchestrator.run_episode(staged(*"abc"), FakePlanner("abc"), PARAMS, judge)
    assert order_of(result) == ["b", "c", "a"]
    assert result.status is EpisodeStatus.COMPLETE


def test_exhausted_cascade_ends_incomplete_with_diagnostics():
    judge = FakeJudge(lambda i, slot, v, n: OK if i == "b" else veto(VetoReason.STACK_OVERLOAD))
    result = orchestrator.run_episode(staged(*"abc"), FakePlanner("abc"), PARAMS, judge)
    assert result.status is EpisodeStatus.INCOMPLETE
    assert order_of(result) == ["b"]
    assert set(result.skipped) == {"a", "c"}
    assert {v.item_id for v in result.vetoes} == {"a", "c"}


def test_planner_is_asked_exactly_once():
    judge = FakeJudge(lambda *args: veto(VetoReason.STACK_OVERLOAD))
    planner = FakePlanner("ab", "ba")
    orchestrator.run_episode(staged(*"ab"), planner, PARAMS, judge)
    assert len(planner.requests) == 1


def test_no_free_slot_is_reported(monkeypatch):
    monkeypatch.setattr(orchestrator, "candidate_poses", lambda *args: iter(()))
    result = orchestrator.run_episode(staged("a"), FakePlanner("a"), PARAMS)
    assert [v.decision.reason for v in result.vetoes] == [VetoReason.NO_SLOT]


def test_without_judge_takes_first_slot_at_full_speed():
    result = orchestrator.run_episode(staged(*"ab"), FakePlanner("ba"), PARAMS)
    assert order_of(result) == ["b", "a"]
    assert {(s.target, s.approach_speed_m_per_s) for s in result.steps} == {(SLOTS[0], FAST)}


def test_rupture_stops_the_episode():
    fault = FaultReport("b", "onion", Metric.SHEAR, None, 40.0, 30.0, 50.0, 45.0, 1.0)

    class Executor:
        def execute(self, step):
            if step.item.item_id == "b":
                return StepOutcome(Status.RUPTURE, 1.0, faults=(fault,))
            return StepOutcome(Status.WARNING, 2.0, frozenset({"a"}))

    result = orchestrator.run_episode(
        staged(*"abc"), FakePlanner("abc"), PARAMS, executor=Executor()
    )
    assert result.status is EpisodeStatus.RUPTURED
    assert order_of(result) == ["a", "b"]
    assert result.skipped == ("c",)
    assert result.faults == (fault,)
    assert result.warned_item_ids == {"a"}
    assert result.cycle_time_s == pytest.approx(3.0)
    assert result.packing_density_pct == pytest.approx(1.0)


def test_missed_step_ends_incomplete_and_leaves_the_bag_alone():
    class Executor:
        def execute(self, step):
            return StepOutcome(Status.OK, 1.0, completed=step.item.item_id != "b")

    result = orchestrator.run_episode(
        staged(*"abc"), FakePlanner("abc"), PARAMS, executor=Executor()
    )
    assert result.status is EpisodeStatus.INCOMPLETE
    assert order_of(result) == ["a", "b"]
    assert result.skipped == ("b", "c")
    assert result.packing_density_pct == pytest.approx(1.0)


def test_duplicate_ids_are_refused():
    with pytest.raises(ValueError, match="unique"):
        orchestrator.run_episode(staged("a", "a"), FakePlanner("aa"), PARAMS)


@pytest.mark.parametrize("order", ["a", "abb", "abc"], ids=["missing", "repeated", "unknown"])
def test_plan_with_wrong_items_is_refused(order):
    with pytest.raises(PlannerError, match="does not match"):
        orchestrator.run_episode(staged(*"ab"), FakePlanner(order), PARAMS)


def test_placer_hears_how_the_item_lies(monkeypatch):
    heard = []
    monkeypatch.setattr(
        orchestrator, "candidate_poses", lambda *args: heard.append(args[-1]) or iter(SLOTS)
    )
    lying = replace(staged("a")[0], tilt_rad=1.5)
    orchestrator.run_episode([lying], FakePlanner("a"), PARAMS)
    assert heard == [lying.tilt_rad]
