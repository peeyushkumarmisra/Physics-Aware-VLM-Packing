"""
orchestrator.py
What:  Runs one order: plan first (Phase 1), then gate and execute each item (Phase 2).
Core:  _first_approved
Shell: run_episode
"""

from collections import deque
from collections.abc import Collection, Sequence
from typing import Protocol

from packing.judge import PhysicsJudge
from packing.placer import candidate_poses, packing_density_pct
from packing.planners.base import Planner, check_plan
from packing.schema import (
    BagState,
    EpisodeResult,
    EpisodeStatus,
    PackStep,
    Params,
    PlanDecision,
    PlanRequest,
    StagedItem,
    Status,
    StepOutcome,
    VetoReason,
    VetoRecord,
)


# TYPED
class Executor(Protocol):
    """Packs one approved step. GraspExecutor does it in MuJoCo, StandInExecutor estimates it."""

    def execute(self, step: PackStep) -> StepOutcome:
        """
        Purpose:    Phase 2: picks one item and places it, calling step_monitor() every step.
        Input:      step, an approved PackStep.
        Output:     StepOutcome. On RUPTURE the arm has already stopped.
        Complexity: Depends on the controller.
        Hazards:    Must not call a planner.
        """
        ...


def _first_approved(
    staged: StagedItem,
    bag: BagState,
    params: Params,
    judge: PhysicsJudge | None,
    no_stack_on: Collection[str],
) -> tuple[PackStep | None, list[VetoRecord]]:
    """
    Purpose:    First two stages of the VETO cascade: slow down, then try the next slot.
    Input:      staged item to pack. bag so far. params. judge or None. no_stack_on ids.
    Output:     The first approved PackStep, or None; and every veto met on the way.
    Complexity: O(slots * speeds) judge calls.
    Hazards:    Slower speeds are tried only after IMPACT_TOO_HIGH: no other check uses speed.
    """
    item, vetoes = staged.item, []
    speeds = params.planning.approach_speeds_m_per_s
    slots = candidate_poses(item, bag, params.planning, no_stack_on, staged.tilt_rad)
    for pose in slots:
        for speed in speeds:
            if judge is None:
                return PackStep(item, staged, pose, speed), vetoes
            decision = judge.evaluate_plan(item, pose, bag, speed)
            if decision.approved:
                return PackStep(item, staged, pose, speed), vetoes
            vetoes.append(VetoRecord(item.item_id, decision, pose, speed))
            if decision.reason is not VetoReason.IMPACT_TOO_HIGH:
                break
    if not vetoes:
        no_slot = PlanDecision(approved=False, reason=VetoReason.NO_SLOT, item_id=item.item_id)
        vetoes.append(VetoRecord(item.item_id, no_slot))
    return None, vetoes


def run_episode(
    observed: Sequence[StagedItem],
    planner: Planner,
    params: Params,
    judge: PhysicsJudge | None = None,
    executor: Executor | None = None,
    staging_image_png: bytes | None = None,
) -> EpisodeResult:
    """
    Purpose:    The whole brain in one call, the same for every benchmark row.
    Input:      observed, items as seen by staging.observe(). planner. params.
                judge, None turns the gate off (baselines without PhysicsJudge).
                executor, None means a dry run that only plans.
                staging_image_png, passed on to the planner.
    Output:     EpisodeResult. Stops at the first RUPTURE or missed step, because a dropped item
                may lie anywhere and the bag state would be wrong. steps holds every attempted
                step, a failed one last. skipped holds the items not packed, starting with a
                missed one; after a RUPTURE it holds only the items never attempted.
    Complexity: O(n^2 * slots * speeds) judge calls at worst.
    Hazards:    PlannerError if there is no plan or it names the wrong items. The caller must call
                judge.start_episode() before an executor uses step_monitor(). No re-query here:
                every item left was vetoed against this same bag, so only a new plan for the
                whole order can help.
    """
    by_id = {staged.item.item_id: staged for staged in observed}
    # CONTRACT
    if len(by_id) != len(observed):
        raise ValueError("item ids must be unique")
    request = PlanRequest(tuple(observed), params.bag_size_m, staging_image_png)
    plan = check_plan(planner.plan(request), request)
    queue, bag = deque(plan.order), BagState(params.bag_size_m)
    steps, vetoes, faults = [], [], []
    warned, cycle_time_s, deferred, missed = set(), 0.0, 0, False
    while deferred < len(queue) and not faults and not missed:
        item_id = queue.popleft()
        step, new_vetoes = _first_approved(by_id[item_id], bag, params, judge, plan.no_stack_on)
        vetoes += new_vetoes
        if step is None:
            queue.append(item_id)
            deferred += 1
            continue
        deferred = 0
        steps.append(step)
        if executor is not None:
            outcome = executor.execute(step)
            cycle_time_s += outcome.duration_s
            warned |= outcome.warned_item_ids
            faults += outcome.faults
            # NEGATIVE SPACE
            assert (outcome.status is Status.RUPTURE) == bool(outcome.faults), "fault mismatch"
            missed = not faults and not outcome.completed
        if missed:
            queue.appendleft(item_id)
        elif not faults:
            bag = bag.with_item(step.item, step.target)
    status = EpisodeStatus.INCOMPLETE if queue else EpisodeStatus.COMPLETE
    return EpisodeResult(
        planner=plan.planner,
        status=EpisodeStatus.RUPTURED if faults else status,
        steps=tuple(steps),
        skipped=tuple(queue),
        vetoes=tuple(vetoes),
        faults=tuple(faults),
        warned_item_ids=frozenset(warned),
        packing_density_pct=packing_density_pct(bag),
        cycle_time_s=cycle_time_s,
    )
