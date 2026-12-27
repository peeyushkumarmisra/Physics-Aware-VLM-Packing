# 006: Hidden limits per episode

## Context

The force limits in `params.yaml` are estimates. If items broke at exactly those values, a planner could be graded on constants it already knows.

## Decision

Every episode draws its own true limits, and planners never see them. Each limit of each item is drawn separately and evenly from within 15% of its nominal value. The generator is seeded per episode, so every system in the benchmark faces the same true limits.

`step_monitor()` uses the true limits to decide on warnings and ruptures. The planners, the gate and the grasp controller get only the nominal values.

## Alternatives

- Fixed limits that are the same in every episode. Rejected because planners would be graded on known numbers.

## Consequences

- The gate can approve a placement that then breaks an item, because the true limit may be up to 15% lower than the one it checked. For resting loads it uses the soft limit, 75% of nominal, which leaves some room.
- The gate can also refuse a placement that would have been fine.
- Warnings depend on the true limits and the arm reacts to them, so the controller learns a little about the hidden values during motion.
- Two other parts of the code read the true limits: the critic during policy training, and the stand-in executor that checks the benchmark without simulation. The trained policy itself does not get them.
- The 15% is an estimate and was not measured on real items.
