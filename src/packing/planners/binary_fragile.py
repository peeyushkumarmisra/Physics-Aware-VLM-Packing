"""
binary_fragile.py
What:  Baseline planner in the style of OPA-Pack: fragile is yes or no, never stack on a yes.
Core:  BinaryFragilePlanner.plan
Shell: none
"""

from packing.planners.rule_based import heavy_rigid_first
from packing.schema import Plan, PlanRequest


class BinaryFragilePlanner:
    name = "binary_fragile"

    def plan(self, request: PlanRequest) -> Plan:
        """
        Purpose:    Shows what a plain fragile flag achieves without force limits.
        Input:      request, PlanRequest. Only the items are read.
        Output:     Plan, non-fragile items first, heaviest first inside each group.
                    no_stack_on holds every fragile id of the request.
        Complexity: O(n log n) time, O(n) memory.
        Hazards:    Trusts the observed class: a swapped label can hide a fragile item.
        """
        items = sorted(
            (s.item for s in request.items),
            key=lambda item: (item.profile.fragile, *heavy_rigid_first(item)),
        )
        return Plan(
            order=tuple(item.item_id for item in items),
            planner=self.name,
            no_stack_on=frozenset(item.item_id for item in items if item.profile.fragile),
        )
