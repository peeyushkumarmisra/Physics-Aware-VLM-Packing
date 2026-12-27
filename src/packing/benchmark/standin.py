"""
standin.py
What:  Made-up executor and planner that test the benchmark plumbing. Never a source of results.
Core:  PlaceholderPlanner.plan
Shell: StandInExecutor.execute, StandInExecutor.lift (both remember the bag)
"""

from collections.abc import Mapping
from dataclasses import fields, replace

from packing.judge import PhysicsJudge
from packing.schema import (
    BagState,
    FaultReport,
    Item,
    Limits,
    Metric,
    PackStep,
    Params,
    Plan,
    PlanRequest,
    Status,
    StepOutcome,
    VetoReason,
)

REASON_TO_METRIC = {
    VetoReason.STACK_OVERLOAD: Metric.TOTAL_NORMAL,
    VetoReason.IMPACT_TOO_HIGH: Metric.PEAK_CONTACT,
    VetoReason.UNSTABLE_SUPPORT: Metric.OUT_OF_BOUNDS,
    VetoReason.OUT_OF_BOUNDS: Metric.OUT_OF_BOUNDS,
}


class PlaceholderPlanner:
    """Takes the place of Gemini until real plans are recorded. Its orders are made up."""

    name = "placeholder"

    def plan(self, request: PlanRequest) -> Plan:
        """
        Purpose:    Gives the Gemini rows some valid plan, so the pipeline can be tested.
        Input:      request, PlanRequest.
        Output:     Plan: previously vetoed items first, then the highest total limit first.
        Complexity: O(n log n) time, O(n) memory.
        Hazards:    Not from a language model. Never report its scores as Gemini's.
        """
        vetoed = {v.item_id for v in request.vetoes}
        ranked = sorted(
            (s.item for s in request.items),
            key=lambda i: (
                i.item_id not in vetoed,
                -i.profile.nominal_limits.max_total_normal_force_N,
                i.item_id,
            ),
        )
        return Plan(tuple(i.item_id for i in ranked), self.name, rationale="placeholder")


class StandInExecutor:
    """Replays the pre-motion estimate against the true limits. No simulation takes place."""

    def __init__(self, params: Params, true_limits: Mapping[str, Limits]) -> None:
        """
        Purpose:    Starts one order with two empty bags, one for true and one for soft limits.
        Input:      params. true_limits of the episode, by item_id.
        Output:     None.
        Complexity: O(1) time, O(1) memory.
        Hazards:    Use a new one for every order, because the bags are never emptied.
        """
        self._params = params
        self._limits = true_limits
        self._judge = PhysicsJudge(params)
        self._hard = self._soft = BagState(params.bag_size_m)

    def _true_item(self, item: Item, ratio: float = 1.0) -> Item:
        """
        Purpose:    Lets evaluate_plan() check hidden limits instead of nominal ones.
        Input:      item. ratio, scales every force limit.
        Output:     Item whose nominal limits are the scaled true limits.
        Complexity: O(1) time, O(1) memory.
        Hazards:    Never hand the result to a planner.
        """
        true = self._limits[item.item_id]
        scaled = {
            f.name: ratio * getattr(true, f.name)
            for f in fields(true)
            if getattr(true, f.name) is not None
        }
        return Item(item.item_id, replace(item.profile, nominal_limits=Limits(**scaled)))

    def execute(self, step: PackStep) -> StepOutcome:
        """
        Purpose:    Decides if a placement would break something under the true limits.
        Input:      step, an approved PackStep.
        Output:     StepOutcome with made-up timing: bag height divided by approach speed.
        Complexity: O(n^2) time, O(n) memory for n placed items.
        Hazards:    Same formula as the gate, so it flatters every row that uses the gate.
                Keeps two bags: one with true limits, one with the soft limits that only warn.
        """
        speed = step.approach_speed_m_per_s
        duration_s = self._params.bag_size_m[-1] / speed
        hard_item = self._true_item(step.item)
        soft_item = self._true_item(step.item, step.item.profile.soft_ratio)
        hard = self._judge.evaluate_plan(hard_item, step.target, self._hard, speed)
        soft = self._judge.evaluate_plan(soft_item, step.target, self._soft, speed)
        self._hard = self._hard.with_item(hard_item, step.target)
        self._soft = self._soft.with_item(soft_item, step.target)
        if hard.approved:
            warned = frozenset() if soft.approved else frozenset({soft.item_id})
            return StepOutcome(
                Status.WARNING if warned else Status.OK, duration_s, warned_item_ids=warned
            )
        classes = {p.item.item_id: p.item.profile.cls for p in self._hard.placed}
        fault = FaultReport(
            item_id=hard.item_id,
            cls=classes[hard.item_id],
            tripped_metric=REASON_TO_METRIC[hard.reason],
            contact_source=None,
            value=hard.value,
            limit=hard.limit,
            raw_peak_normal_N=0.0,
            raw_peak_shear_N=0.0,
            time_s=duration_s,
        )
        return StepOutcome(Status.RUPTURE, duration_s, faults=(fault,))

    def lift(self) -> StepOutcome:
        """
        Purpose:    Fills the lift slot of the pipeline.
        Input:      None.
        Output:     StepOutcome that is always OK, with zero duration.
        Complexity: O(1) time, O(1) memory.
        Hazards:    Checks nothing; real lift loads come only from the simulation.
        """
        return StepOutcome(Status.OK, duration_s=0.0)
