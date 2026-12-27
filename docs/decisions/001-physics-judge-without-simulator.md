# 001: Physics judge without the simulator

## Context

A placement has to be checked before the arm moves, and the contact forces have to be watched while it moves. The first needs a prediction, the second needs measurements. Both should be testable without a simulation.

## Decision

`PhysicsJudge`, the slot placer and the planners are plain Python and never import MuJoCo. The judge has two separate methods:

- `evaluate_plan()` is the gate. Before motion it checks bag bounds, support, resting load and landing impact, and approves or vetoes the placement.
- `step_monitor()` runs on every physics step. It takes contacts, poses and velocities as plain data and returns `OK`, `WARNING` or `RUPTURE`.

The simulator side reads contacts from MuJoCo and passes them to the monitor.

## Alternatives

- One combined check for planning and motion. Rejected because it mixes a forecast with a measurement.

## Consequences

- The rules can be tested with handmade contacts, and a whole order can be planned in a dry run.
- The gate is only an estimate. Landing force comes from a spring model, `v * sqrt(k * m)`. A single round item is refused as a support because things rolled off it in simulation. Several round tops together are allowed, and that case was never simulated.
- Gate and monitor must agree on how loads are counted. The gate adds the load on both sides of an item because the monitor sums all contacts.
- In the first benchmark run (8 orders per system) nothing broke, with or without the gate, so it is not yet shown that the gate prevents breakage.
