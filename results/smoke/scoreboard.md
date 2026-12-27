# Packing benchmark

> [!WARNING]
> **Smoke run: one episode per item set, too few to compare systems.**

| System | Episodes | Complete orders % | Ruptures % | Warnings % | Density % | Cycle time s | Replans | Incomplete because (orders) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rule-Based | 8 | 62.5 | 0.0 | 12.5 | 30.3 | 101.1 | 0 | no_slot 3 |
| Binary-Fragile | 8 | 75.0 | 0.0 | 12.5 | 30.1 | 100.8 | 0 | no_slot 2 |
| Rule-Based + PhysicsJudge | 8 | 62.5 | 0.0 | 12.5 | 30.3 | 101.1 | 0 | no_slot 3 |
| Cached Gemini | 8 | 62.5 | 0.0 | 12.5 | 30.3 | 101.1 | 0 | no_slot 3 |
| Cached Gemini + PhysicsJudge | 8 | 100.0 | 0.0 | 12.5 | 31.4 | 100.5 | 3 |  |

Packing density and cycle time are means over complete orders only; n/a means that no order was completed.

no_slot means the item no longer fitted into the bag. An order counts under every cause that kept an item out.

![Scoreboard plot](scoreboard.svg)
