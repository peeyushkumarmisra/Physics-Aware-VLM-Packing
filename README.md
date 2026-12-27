# Physics-Aware VLM Packing (`vlm-packing`)

> **Status:** ✅ V1 to V5 done

**Goal:** Pure-simulation fragile, mixed-material robotic packing into a non-rigid polybag proxy in MuJoCo, combining semantic sequencing with deterministic physics gating and compliant control.

## Problem

Packing mixed-fragility items (eggs, tomatoes, onions, toilet paper, sealed cans) into a flexible bag requires balancing packing density against breakage, bruising, rolling, and cinching shear. Vision-only ordering misses internal contact loads once items enter the bag, while naive binary "fragile vs. non-fragile" rules leave density and stability on the table.

## Planned approach

Separate high-level semantic planning (two-phase Scan & Wait via cached/live Gemini plans or deterministic baselines) from a pure-Python `PhysicsJudge` (`evaluate_plan()` pre-motion gate + `step_monitor()` windowed contact tripwire), a deterministic 3D slot placer, and a scripted 3-finger admittance grasp baseline in MuJoCo (with an optional timeboxed RL upgrade after the baseline passes).

## Names

| Item | Name |
|---|---|
| **Project folder / short name / container** | `vlm-packing` |
| **Container image (long name)** | `physics-aware-vlm-packing` |
| **Python package** | `packing` |

## Roadmap

- [x] Step 0: Project template, lightweight Python 3.12 + MuJoCo devcontainer, private brief and step log
- [x] V1: Pure-Python `PhysicsJudge`, schema, 3D slot placer, planner interfaces, `VETO` cascade, unit tests
- [x] V2: MuJoCo scene, contact-solver sweep, 6D wrench sensor adapter, scripted 3-finger grasp baseline (+ optional timeboxed RL)
- [x] V3: Polybag proxy XML, rigid neck handle, active compliant lift
- [x] V4: Staging-only occlusion enforcement, instant emergency halt, forced-failure fault-isolation suite
- [x] V5: Cached Gemini JSON plans, fixed-seed randomized 5-item benchmark scoreboard and summary plot

## Results

First run of the benchmark in MuJoCo: 8 different five-item orders, one table layout each. That is too few to rank the systems, so read it as a first look.

| System | Complete orders | Broken items | Orders with a warning |
|---|---:|---:|---:|
| Rule-Based | 5 of 8 | 0 | 1 |
| Binary-Fragile | 6 of 8 | 0 | 1 |
| Rule-Based + PhysicsJudge | 5 of 8 | 0 | 1 |
| Gemini | 5 of 8 | 0 | 1 |
| Gemini + PhysicsJudge, up to 2 re-plans | 8 of 8 | 0 | 1 |

- Every incomplete order failed for the same reason: the last item no longer fitted into the bag.
- Gemini's first plans did no better than the simple rules. The gain came from telling it which item did not fit and letting it plan again. Only this row may plan again.
- No system broke anything, so this run does not show yet that PhysicsJudge prevents breakage.

![Scoreboard of the first run](results/smoke/scoreboard.svg)

## Tech stack

Python 3.12 (`python:3.12-slim` in Docker) · MuJoCo · NumPy · PyYAML · pytest

## How to run

Open the project folder in VS Code and click **Reopen in Container**. Then, in the VS Code terminal:

```bash
pytest                                                                  # all tests
PYTHONPATH=src python3 scripts/dry_run.py --planner rule --seed 1       # plan one order, heaviest first
PYTHONPATH=src python3 scripts/dry_run.py --planner cached --seed 1     # same items, plan read from a JSON file
PYTHONPATH=src python3 scripts/check_order.py                           # does packing order change breakage?
```

Version 2, in MuJoCo (the arm meshes need `git lfs pull` once):

```bash
PYTHONPATH=src python3 scripts/sweep_solver.py                          # are contact forces trustworthy?
PYTHONPATH=src python3 scripts/check_stacks.py                          # which stacks really stay up?
PYTHONPATH=src python3 scripts/evaluate_grasp.py                        # scripted grasp, per item class
PYTHONPATH=src python3 scripts/run_packing.py --view                    # pack one order, live window
PYTHONPATH=src python3 scripts/train_grasp.py                           # train the grasp policy (PyTorch)
PYTHONPATH=src python3 scripts/evaluate_grasp.py --policy runs/grasp/best.pt
```

Version 3, the polybag and the lift:

```bash
PYTHONPATH=src python3 scripts/run_lift.py --viewer                     # lift the packed bag, no arm
PYTHONPATH=src python3 scripts/run_lift.py --squeeze 3                  # forced cinch: does it give way?
PYTHONPATH=src python3 scripts/run_lift.py --arm --viewer               # the arm lifts the bag
PYTHONPATH=src python3 scripts/run_packing.py --planner binary --view   # pack one order, then lift it
```

Version 4, the emergency halt and the forced failures:

```bash
PYTHONPATH=src python3 scripts/run_forced_failures.py --seed 0          # break items on purpose: is the right one blamed?
```

After a rupture, `run_packing.py` writes what broke, when and by how much to `runs/halt_report.json`.

Version 5, the benchmark. Every system packs the same fixed-seed orders, and the plans of Gemini are read from `plans/cached_gemini/`, so it needs no API key and no internet:

```bash
PYTHONPATH=src python3 scripts/run_benchmark.py --executor standin --smoke   # pipeline check with made-up physics, not a result
PYTHONPATH=src python3 scripts/run_benchmark.py --smoke                      # MuJoCo, one layout per order
PYTHONPATH=src python3 scripts/run_benchmark.py                              # full run, writes results/scoreboard.{csv,md,svg}
```

New plans are needed only when the orders change. Put `GEMINI_API_KEY=...` into `.env` (Git ignores it), then:

```bash
MUJOCO_GL=egl PYTHONPATH=src python3 scripts/record_gemini_plans.py
```

The arm is the UR5e from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) at commit `fb36886`, with its licence in `src/packing/sim/assets/ur5e/LICENSE`.

One JSON plan in `plans/cached_gemini/` is a handwritten example from V1 and is marked so; the others are real Gemini answers. Item sizes, weights and force limits in `params.yaml` are estimates, not measurements.

<!-- End of project: add the demo GIF and a link to docs/ARCHITECTURE.md -->
