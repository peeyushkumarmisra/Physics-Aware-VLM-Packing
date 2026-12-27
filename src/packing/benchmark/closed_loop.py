"""
closed_loop.py
What:  Plans a whole order, re-asks the planner while the gate rejects it, then packs and lifts.
Core:  none
Shell: pack_order
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Protocol

from packing.judge import PhysicsJudge
from packing.orchestrator import Executor, run_episode
from packing.planners.base import Planner
from packing.schema import (
    EpisodeResult,
    EpisodeStatus,
    Params,
    Plan,
    PlanRequest,
    StagedItem,
    Status,
    StepOutcome,
)


# TYPED
class LiftingExecutor(Executor, Protocol):
    """Executor that can also lift the packed bag (V3)."""

    def lift(self) -> StepOutcome:
        """
        Purpose:    Last motion of an order: raises the bag once everything is inside.
        Input:      None.
        Output:     StepOutcome. completed is False if the bag was set down again.
        Complexity: Depends on the controller.
        Hazards:    Call it once, and only after a complete order.
        """
        ...


@dataclass(frozen=True)
class _FixedPlan:
    """Planner that repeats one finished plan, so run_episode() never triggers a new query."""

    fixed: Plan

    @property
    def name(self) -> str:
        """
        Purpose:    Keeps the original planner's name in the results.
        Input:      None.
        Output:     str.
        Complexity: O(1) time, O(1) memory.
        Hazards:    None.
        """
        return self.fixed.planner

    def plan(self, request: PlanRequest) -> Plan:
        """
        Purpose:    Hands the already chosen plan to run_episode().
        Input:      request, ignored.
        Output:     The fixed Plan.
        Complexity: O(1) time, O(1) memory.
        Hazards:    Only valid for the items the plan was made for.
        """
        return self.fixed


def pack_order(
    observed: Sequence[StagedItem],
    planner: Planner,
    params: Params,
    judge: PhysicsJudge | None = None,
    executor: LiftingExecutor | None = None,
    staging_image_png: bytes | None = None,
    max_replans: int = 0,
) -> EpisodeResult:
    """
    Purpose:    Closed loop of V5: a rejected order is re-planned from the start, before any
                motion. Re-planning only the rest cannot help, because the gate has just
                rejected every remaining item on top of the same bag.
    Input:      as run_episode(). max_replans, planner re-queries allowed for this order.
    Output:     EpisodeResult of the plan that packs the most items, with replans filled in.
    Complexity: O(max_replans) planner calls and dry runs, then one real run.
    Hazards:    PlannerError from any query, such as a re-plan missing from the cache.
                AssertionError if the gate decides differently in the real run.
    """
    # CONTRACT
    if max_replans < 0:
        raise ValueError("max_replans must not be negative")
    request = PlanRequest(tuple(observed), params.bag_size_m, staging_image_png)
    plan = planner.plan(request)
    result = best = run_episode(observed, _FixedPlan(plan), params, judge)
    best_plan, replans = plan, 0
    while result.status is EpisodeStatus.INCOMPLETE and replans < max_replans:
        replans += 1
        blocked = tuple(v for v in result.vetoes if v.item_id in result.skipped)
        plan = planner.plan(replace(request, vetoes=blocked))
        result = run_episode(observed, _FixedPlan(plan), params, judge)
        if len(result.steps) > len(best.steps):
            best, best_plan = result, plan
    if executor is None:
        return replace(best, replans=replans)
    result = run_episode(observed, _FixedPlan(best_plan), params, judge, executor)
    if result.status is EpisodeStatus.COMPLETE:
        # NEGATIVE SPACE
        assert result.steps == best.steps, "the real run left the approved plan"
        lift = executor.lift()
        status = EpisodeStatus.COMPLETE if lift.completed else EpisodeStatus.INCOMPLETE
        result = replace(
            result,
            status=EpisodeStatus.RUPTURED if lift.status is Status.RUPTURE else status,
            faults=(*result.faults, *lift.faults),
            warned_item_ids=result.warned_item_ids | lift.warned_item_ids,
            cycle_time_s=result.cycle_time_s + lift.duration_s,
        )
    return replace(result, replans=replans)
