"""
base.py
What:  The one interface every planner implements, and the check every plan must pass.
Core:  check_plan
Shell: Planner.plan (a planner may read files or call an API)
"""

from typing import Protocol

from packing.schema import Plan, PlanRequest


# TYPED
class Planner(Protocol):
    name: str

    def plan(self, request: PlanRequest) -> Plan:
        """
        Purpose:    Phase 1: decides the packing order while the arm stands still.
        Input:      request, PlanRequest with every item that still needs packing.
        Output:     Plan that passes check_plan().
        Complexity: Depends on the planner.
        Hazards:    PlannerError if no valid plan can be made. Never call it mid-motion.
        """
        ...


class PlannerError(RuntimeError):
    """The planner could not return a valid plan."""


def check_plan(plan: Plan, request: PlanRequest) -> Plan:
    """
    Purpose:    Stops a wrong plan, such as a made-up item from an LLM, before it is executed.
    Input:      plan to check. request it answers.
    Output:     The same plan.
    Complexity: O(n log n) time, O(n) memory.
    Hazards:    PlannerError if an id is missing, repeated or unknown.
    """
    wanted = sorted(s.item.item_id for s in request.items)
    # CONTRACT
    if sorted(plan.order) != wanted:
        raise PlannerError(f"{plan.planner}: order {plan.order} does not match items {wanted}")
    if not plan.no_stack_on <= set(wanted):
        raise PlannerError(f"{plan.planner}: no_stack_on names unknown items")
    return plan
