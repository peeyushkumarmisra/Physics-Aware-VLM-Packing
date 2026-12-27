# 004: Re-plan the whole order before motion

## Context

A packing order can turn out not to fit. The orchestrator first tries to solve this itself: it slows the approach, tries the next slot, then moves the item back in the queue. If that fails, every item left has been refused for the same bag.

## Decision

Gemini is asked only before the arm moves, and always for a new plan of the whole order. Each plan goes through a dry run with the slot placer and the gate. If items are left over, Gemini gets the reasons they were refused and plans again from an empty bag, at most twice. The arm then follows the plan that packs the most items.

## Alternatives

- Re-plan only the items that are left. Rejected because they were all just refused for the same bag, so another order of the same items cannot help.
- Never ask again and accept the incomplete order. The baseline systems in the benchmark still work this way.

## Consequences

- In the first benchmark run, Gemini completed 5 of 8 orders without re-plans and 8 of 8 with the gate and re-plans. It needed three re-plans in total. Eight orders are too few to rank the systems.
- Only that system may re-plan, so the benchmark cannot separate its lead from the effect of extra attempts.
- A dropped item, a missed grasp or a rupture ends the order. Nothing is re-planned once the arm has moved.
- The rule-based planner ignores the refusal reasons and would return the same order again.
