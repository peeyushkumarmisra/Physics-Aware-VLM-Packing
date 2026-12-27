"""
rule_based.py
What:  Baseline planner: heaviest item first, the more rigid one first on a tie.
Core:  heavy_rigid_first, RuleBasedPlanner.plan
Shell: none
"""

from packing.schema import Item, Plan, PlanRequest


def heavy_rigid_first(item: Item) -> tuple[float, float, str]:
    """
    Purpose:    Sort key shared by both baselines, so they differ only in how they treat fragility.
    Input:      item, with its nominal profile.
    Output:     (-mass in kg, -stiffness in N/m, item_id).
    Complexity: O(1) time, O(1) memory.
    Hazards:    Without the item_id, equal items would keep their staging order.
    """
    return -item.profile.mass_kg, -item.profile.stiffness_N_per_m, item.item_id


class RuleBasedPlanner:
    name = "rule_based"

    def plan(self, request: PlanRequest) -> Plan:
        """
        Purpose:    Offline reference order that needs no model and no cache.
        Input:      request, PlanRequest. Only the items are read.
        Output:     Plan, heaviest first, then most rigid, then by item_id.
        Complexity: O(n log n) time, O(n) memory.
        Hazards:    Ignores vetoes, so a re-query returns the same order again.
        """
        items = sorted((s.item for s in request.items), key=heavy_rigid_first)
        return Plan(tuple(item.item_id for item in items), self.name)
