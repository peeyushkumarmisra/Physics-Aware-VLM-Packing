# 003: Bag as hinged panels

## Context

The robot packs into a soft polybag and then lifts it. The model has to hold items from the side, carry their weight and squeeze them when the bag is pulled up. It also has to stay stable in MuJoCo.

## Decision

The bag is a floor plate with four side panels on spring hinges, and a rigid handle on eight straps. The straps only pull. Raising the handle tightens them and tilts the panels inwards, which squeezes the items.

The arm grips the handle through a weld that is switched on when the hand is within 10 mm of its target.

## Alternatives

- Simulated cloth (`flexcomp`). Rejected because cloth simulation is unstable.
- A sling hung from tendons, the other mechanism that avoids cloth.
- Closing three fingers around a thin, flexible loop. Rejected because getting that grip to work would have cost days before any lift could be tested.

## Consequences

- The squeeze during a lift produces contact forces that the judge can watch, reported as coming from the bag wall.
- The panels are flat and rigid. They cannot wrinkle, stretch, tear or wrap around an item. Soft contact settings stand in for the give of the film.
- Neighbouring panels pass through each other at the corners, and the straps collide with nothing.
- The weld cannot slip, so the simulation says nothing about whether real fingers would hold the handle.
- Bag size, masses, stiffness and friction are estimates.
