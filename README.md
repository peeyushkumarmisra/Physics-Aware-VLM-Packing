# Physics-Aware VLM Packing

Gemini plans how to pack a bag of groceries, a physics check approves or refuses every placement, and a UR5e arm packs the bag and lifts it, eggs included. It completed 8 of 8 orders with nothing broken.

Built by Piyush Mishra. Building robots? [Message me on LinkedIn](https://www.linkedin.com/in/pkm29).

[![CI](https://github.com/peeyushkumarmisra/Physics-Aware-VLM-Packing/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/peeyushkumarmisra/Physics-Aware-VLM-Packing/actions/workflows/ci.yml) ![MuJoCo](https://img.shields.io/badge/MuJoCo-4.2-14432F) ![Python 3.12](https://img.shields.io/badge/Python-3.12-14432F) ![Gemini](https://img.shields.io/badge/planner-Gemini-B5532A) ![PyTorch](https://img.shields.io/badge/PyTorch-PPO-B5532A) [![MIT licence](https://img.shields.io/badge/licence-MIT-E3B94A)](LICENSE)

![Demo: inputs, Gemini's two plans, packing and lift](media/demo.gif)

[Watch the full video](media/demo.mp4) · [How the code fits together](docs/ARCHITECTURE.md) · [Design decisions](docs/decisions) · [Run it](#run-it)

## The tripwire

Before the arm moves, every placement is checked for space, crushing, tipping and hard landings. If the plan fails, Gemini hears why and plans again. While the arm moves, a force monitor stops it if an item breaks.

[![Tripwire 1 of 5. AI proposes, physics checks, robot acts, sensors report. This project asks: Does the plan fit? Will the egg survive?](media/tripwire.png)](https://github.com/peeyushkumarmisra)

One of five projects that guard the same loop: **Packing** · [VLA](https://github.com/peeyushkumarmisra/VLA-Visual-Haptics) · [Ten controllers](https://github.com/peeyushkumarmisra/Fault-Tolerant-Controllers-Broken-Elbow) · [Navigation](https://github.com/peeyushkumarmisra/Autonomous-Navigation-Security) · [Dissertation](https://github.com/peeyushkumarmisra/Physics-Informed-Manipulator-IDS)

## Results (MuJoCo)

- **8 of 8 orders completed**, up from 5 of 8, once refused plans went back to Gemini
- **Zero broken items** across all 40 benchmark runs
- **96% grasp success** over 200 grasps
- 423 passing tests

| System, same 8 orders of five items | Complete orders | Broken items | Orders with a warning |
|---|---:|---:|---:|
| **Gemini + PhysicsJudge, up to 2 re-plans** | **8 of 8** | 0 | 1 |
| Binary-Fragile | 6 of 8 | 0 | 1 |
| Rule-Based | 5 of 8 | 0 | 1 |
| Rule-Based + PhysicsJudge | 5 of 8 | 0 | 1 |
| Gemini, first plan only | 5 of 8 | 0 | 1 |

Breakdown and plot, one run per order and system: [results/smoke](results/smoke/scoreboard.md).

## The problem

Heavy things go at the bottom, and that rule fails when it leaves no room for the toilet paper. Once an item is in the bag no camera sees it, so the robot can't check whether the egg survived. A "fragile" label doesn't say how much weight an item can carry either.

## How it works

1. **Look.** The planner gets a picture of the table and a list of items with estimated masses and force limits.
2. **Plan.** Gemini, a vision-language model, returns a packing order with its reasoning.
3. **Check.** A placer finds a free spot for each item, and `PhysicsJudge` predicts whether the placement would crush, tip or drop something. If an item is refused, Gemini hears which one and why, and plans again, at most twice, before the arm moves.
4. **Pack.** A UR5e with a three-finger gripper follows a scripted grasp. `PhysicsJudge` reads the contact forces every 1 ms and halts the arm if an item breaks.
5. **Lift.** The arm lifts the full bag by its handle and gives way when the pull gets too strong.

## Engineering decisions

- **Close the loop with the planner.** Every incomplete order failed because the last item no longer fitted. Naming that item to Gemini fixed all three failed orders ([decision 004](docs/decisions/004-replan-whole-order-before-motion.md)).
- **Keep the script, drop the trained policy.** I trained a grasp policy with PPO and held it to one rule: match the script on success and on breakage. Over 200 grasps it reached 95% success against 96%, broke 4% against 3%, and set off warnings on 25% against 2.5%. The script drives the arm ([decision 002](docs/decisions/002-scripted-grasp-over-trained-policy.md)).
- **Keep the physics separate from the simulator.** `PhysicsJudge` never imports MuJoCo, so handmade contacts can test its rules ([decision 001](docs/decisions/001-physics-judge-without-simulator.md)).
- **Hide the true limits.** Every run draws breaking limits within 15% of nominal, unseen by the planners ([decision 006](docs/decisions/006-hidden-limits-per-episode.md)).

## Run it

You need Docker Desktop, VS Code with the Dev Containers extension, and Git LFS. The container asks for an NVIDIA GPU; without one, delete the `--gpus=all` line in `.devcontainer/devcontainer.json`. You don't need an API key, because Gemini's answers are stored in `plans/cached_gemini/`.

1. Clone the repo and run `git lfs pull` in it to get the arm meshes.
2. Open the folder in VS Code and click **Reopen in Container**.
3. In the container terminal, pack one order and watch it live:

```bash
export PYTHONPATH=src
python3 scripts/run_packing.py --planner binary --view
```

4. Run the tests and the small benchmark:

```bash
pytest
python3 scripts/run_benchmark.py --smoke
```

`python3 scripts/run_benchmark.py` without `--smoke` runs all 200 episodes, which takes about 40 minutes on an 8-core laptop.

### Other scripts

| Command | What it answers |
|---|---|
| `python3 scripts/dry_run.py --planner rule --seed 1` | What would the plan be, without simulation? |
| `python3 scripts/check_order.py` | Does the packing order change what breaks? |
| `python3 scripts/check_stacks.py` | Which stacks stay up? |
| `python3 scripts/sweep_solver.py` | Can the simulated contact forces be trusted? |
| `python3 scripts/evaluate_grasp.py` | How often does the grasp work, per item? |
| `python3 scripts/train_grasp.py` | Trains the grasp policy; test it with `evaluate_grasp.py --policy runs/grasp/best.pt` |
| `python3 scripts/run_lift.py --viewer` | How does the bag lift behave? Add `--arm` for the arm, or `--squeeze 3` to pinch the bag |
| `python3 scripts/run_forced_failures.py` | Is the right item blamed when something breaks? |

### New Gemini plans

You need these only if you change the orders. Put `GEMINI_API_KEY=...` into a file named `.env`, which Git ignores, and run:

```bash
MUJOCO_GL=egl python3 scripts/record_gemini_plans.py
```

## Scope

- Everything runs in MuJoCo. Item weights, sizes and force limits are estimates.
- Eight orders per system are too few to rank the planners. Only the top system may re-plan, so the table doesn't separate Gemini's part from the effect of a second try.
- Nothing broke in any system, with or without the check, so breakage prevention is still to be measured on harder orders.

## Built with

Python 3.12, MuJoCo, NumPy, PyTorch (only for the trained policy), pytest and Docker.

The arm model is the UR5e from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), commit `fb36886`, under [its own licence](src/packing/sim/assets/ur5e/LICENSE). The rest of the code is under the [MIT licence](LICENSE).

One stored plan, for the order with one item of each kind, was written by hand and says so in the file. The benchmark doesn't use it.
