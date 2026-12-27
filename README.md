# Physics-Aware VLM Packing

A simulated robot arm packs groceries into a soft bag without crushing the eggs. Gemini picks the packing order, a physics check can refuse it, and a force monitor stops the arm when something breaks.

![Demo: inputs, Gemini's two plans, packing and lift](media/demo.gif)

[Watch the full video](media/demo.mp4) · [How the code fits together](docs/ARCHITECTURE.md) · [Why it was built this way](docs/decisions)

**Status:** finished. Everything runs in MuJoCo; there is no real robot.

## The problem

Heavy things go at the bottom, but a full order of cans, onions, tomatoes, toilet paper and eggs doesn't always fit that way. Once an item is in the bag, no camera sees it any more, so the robot can't look whether the egg is still whole. A plain "fragile: yes or no" label doesn't say how much weight an item can carry either.

## How it works

1. **Look.** The planner gets a picture of the table and a list of items with estimated masses and force limits.
2. **Plan.** Gemini returns a packing order and its reason. Two simple rule-based planners do the same job for comparison.
3. **Check.** A placer finds a free spot for each item, and `PhysicsJudge` estimates whether the placement would crush, tip or drop something. If an item doesn't fit, Gemini hears which one and plans again, at most twice, before the arm moves.
4. **Pack.** A UR5e arm with a three-finger gripper follows a scripted grasp. `PhysicsJudge` reads the contact forces in every physics step and halts the arm if an item breaks.
5. **Lift.** The arm lifts the full bag by its handle and gives way when the pull gets too strong.

## Results

Each system packed the same 8 orders of five items in MuJoCo.

| System | Complete orders | Broken items | Orders with a warning |
|---|---:|---:|---:|
| Rule-Based | 5 of 8 | 0 | 1 |
| Binary-Fragile | 6 of 8 | 0 | 1 |
| Rule-Based + PhysicsJudge | 5 of 8 | 0 | 1 |
| Gemini | 5 of 8 | 0 | 1 |
| Gemini + PhysicsJudge, up to 2 re-plans | **8 of 8** | 0 | 1 |

Every incomplete order failed because the last item no longer fitted into the bag. Gemini's first plans did no better than sorting by weight. Telling it which item was left out, and letting it plan again, fixed all three failed orders.

Read these numbers with care:

- Eight orders are too few to rank the systems.
- Only the last system may re-plan, so the table can't separate Gemini's part from the effect of a second try.
- Nothing broke in any system, so this run doesn't show that `PhysicsJudge` prevents breakage.
- Item weights, sizes and force limits are estimates, not measurements.

I also trained a grasp policy with reinforcement learning. Over 200 grasps it lost to the script, so the script stayed.

| Grasp | Success | Broken | With a warning |
|---|---:|---:|---:|
| Script | 96% | 3% | 2.5% |
| Trained policy | 95% | 4% | 25% |

The benchmark plot is in [results/smoke](results/smoke/scoreboard.md).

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

## Built with

Python 3.12, MuJoCo, NumPy, PyTorch (only for the trained policy), pytest and Docker.

The arm model is the UR5e from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), commit `fb36886`, under [its own licence](src/packing/sim/assets/ur5e/LICENSE). The rest of the code is under the [MIT licence](LICENSE).

One stored plan, for the order with one item of each kind, was written by hand and says so in the file. The benchmark doesn't use it.
