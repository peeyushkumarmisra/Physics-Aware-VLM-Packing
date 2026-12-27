# Architecture

A list of items on a staging table goes in, together with their noisy positions. A packed and lifted bag comes out, or a report that says which item broke and why. A planner chooses the packing order, a slot placer finds a pose for each item, and `PhysicsJudge` refuses placements that would break something. A simulated UR5e arm then carries out the approved steps in MuJoCo, and the same judge checks the contact forces after every physics step. The benchmark plays the same orders with several planners and writes a scoreboard.

## Data flow of one order

All planning is finished before the arm moves. This is the path of a benchmark order with re-planning, in `pack_order()`.

```mermaid
flowchart TD
    staged["Staging area: true item poses"]
    noise["observe(): adds position noise"]
    planner["Planner: chooses the order"]
    placer["Placer: finds free slots"]
    gate{"PhysicsJudge gate: evaluate_plan()"}
    fits{"All items approved?"}
    best["Best plan so far"]
    executor["GraspExecutor: picks and places"]
    monitor{"Force monitor: step_monitor()"}
    halt["EmergencyHalt: arm stops, fault report"]
    lift["Arm lifts the bag"]
    result["EpisodeResult"]

    staged --> noise
    noise -->|"noisy StagedItem"| planner
    planner -->|"Plan: item order"| placer
    placer -->|"TargetPose"| gate
    gate -->|"veto: slower, next slot, or later"| placer
    gate -->|"approved PackStep"| fits
    fits -->|"no: vetoes, at most 2 re-plans"| planner
    fits -->|"yes, or no re-plans left"| best
    best -->|"PackStep, one at a time"| executor
    executor -->|"contacts, every physics step"| monitor
    monitor -->|"OK or WARNING"| executor
    monitor -->|"RUPTURE"| halt
    executor -->|"complete order"| lift
    executor -->|"incomplete order"| result
    lift -->|"contacts, every physics step"| monitor
    lift --> result
    halt --> result
```

The planning runs are dry runs of `run_episode()` without an executor. The real run repeats the best plan through the same placer and gate, and an assertion checks that a complete order got the same steps. Systems without the gate skip `evaluate_plan()`, but the force monitor still watches them.

An item that is vetoed in every slot moves to the back of the queue. The order is incomplete when every item left has been vetoed on top of the same bag, or when the arm misses or drops an item. Only a complete order is lifted.

### Rates

| What | Period | Rate | Set by, in `params.yaml` |
|---|---:|---:|---|
| Physics step, sensor reading and force check | 1 ms | 1000 Hz | `fixed.solver.timestep_s` |
| Control step of the arm and the lift | 4 ms | 250 Hz | `tunable.grasp.control_dt_s` |
| Policy step, only with a trained policy and near contact | 40 ms | 25 Hz | `tunable.rl.grasp_env.policy_dt_s` |
| Force window of the monitor, sliding | 15 ms | 15 physics steps | `tunable.monitor.window_s` |
| Planner | once per order | at most 2 re-plans | `tunable.benchmark.max_replans` |

### Latency from contact to halt

A steady overload halts the arm at most 16 ms after contact, in simulated time. This follows from the settings and the code; it is not a measurement.

| Stage | Time |
|---|---:|
| The mean over the force window passes the limit | 1 to 15 ms |
| `EmergencyHalt` sets the motor targets to the current joint angles | same physics step |
| The motors act on the new targets | next physics step, 1 ms |

The harder the overload, the sooner the mean passes the limit: a sudden load of twice the limit needs 8 ms. A spike shorter than the window may not trip at all. Three things take longer:

- Bruising counts the time above the soft limit, so it trips after `max_soft_duration_s` of that item, 2 to 30 s nominal.
- The check for items that escape or roll away is off while the gripper touches the item, and for one more window after that.
- The arm needs a moment to lose its speed. The simulation runs on for `tunable.grasp.settle_s`, 0.3 s, and still records faults.

## Who may see what

Planners work with nominal limits. The true limits of an episode are drawn within 15 % of nominal and stay hidden from them.

| Part | Sees | Does not see |
|---|---|---|
| Planner | Noisy items with size and mass, nominal limits, vetoes, and an optional picture of the staging area | True limits, true poses |
| `evaluate_plan()` | The planned bag and nominal limits | True limits, contact forces |
| `step_monitor()` | True limits, and every contact and pose from the simulator | The plan |
| Grasp script and policy | The planned slot, wrist and finger forces, and the warning flag | Item poses after the pick, true limits |
| `StagingView` | Items still in the staging area | Released items; asking for one raises `HiddenItemError` |

`GraspRun` releases an item from `StagingView` as soon as the gripper lifts it. In `run_packing.py` the planner's input comes through this view. Benchmark episodes compute the noisy items before the simulation exists, so they do not need it.

Other code that reads the true limits never passes them to a planner. The stand-in executor and the forced-failure bench use them to decide what breaks, and training uses them for the reward and the critic. A fault report also contains the true limit that broke.

A cached Gemini plan is found by item ids, classes, bag size and vetoes. It cannot react to where the items lie.

## Module map

Arrows mean "imports from". Every package also imports `schema`, and the scripts import from almost everywhere; both are left out of the diagram.

```mermaid
flowchart TD
    benchmark["benchmark/"]
    orchestrator["orchestrator.py"]
    planners["planners/"]
    placer["placer.py"]
    judge["judge.py"]
    staging["staging.py"]
    rl["rl/"]
    sim["sim/"]
    control["control/"]
    halt["halt.py"]
    visibility["visibility.py"]

    benchmark --> orchestrator
    benchmark --> planners
    benchmark --> judge
    benchmark --> staging
    benchmark --> sim
    orchestrator --> planners
    orchestrator --> placer
    orchestrator --> judge
    rl --> orchestrator
    rl --> judge
    rl --> staging
    rl --> control
    rl <--> sim
    sim <--> control
    sim --> judge
    sim --> halt
    sim --> visibility
```

Two pairs import each other, though no single file does. `control` reads settings and names from `sim/params.py` and `sim/scene.py`. `sim/executor.py` loads a trained policy from `rl`, and only when one is asked for, so a scripted run works without PyTorch.

The tables leave out constructors, other double-underscore methods and functions defined inside functions. Methods are listed in brackets after their class.

### `src/packing/`

| File | Job | Classes and functions |
|---|---|---|
| `schema.py` | Shared data types, the `params.yaml` loader and the true-limit sampler | Names: `ItemClass`, `Shape`, `Source`, `Status`, `Metric`, `ContactSource`, `VetoReason`, `EpisodeStatus`. Items: `Limits` (`get`), `ItemProfile`, `Item`, `StagedItem`, `TargetPose`, `PlacedItem`, `BagState` (`with_item`). Monitor: `Contact`, `BodyPose`, `BodyVelocity`, `ItemState`, `FaultReport`, `MonitorResult`. Planning: `PlanRequest`, `Plan`, `PlanDecision`, `VetoRecord`, `PackStep`, `StepOutcome`, `EpisodeResult`. Settings: `MonitorParams`, `PlanningParams`, `StagingParams`, `Area`, `Params`. Functions: `load_params`, `sample_true_limits`, `item_contract`, `_block` |
| `orchestrator.py` | Runs one order: plan, gate, execute | `Executor` (`execute`), `run_episode`, `_first_approved` |
| `placer.py` | Finds free slots in the bag | `candidate_poses`, `packing_density_pct`, `_Spot`, `_footprint`, `_disc_overlap`, `_free_spots` |
| `judge.py` | Checks placements before motion and forces during motion | `PhysicsJudge` (`evaluate_plan`, `start_episode`, `step_monitor`, `_step_item`). Gate helpers: `_Excess`, `_soft_ratio`, `_broken`, `_segment_area`, `_overlap_ratio`, `_supporters`, `_bounds_excess`, `_support_excess`, `_stack_excess`, `_impact_excess`. Monitor helpers: `_Step`, `_Track`, `_measure`, `_windowed`, `_main_source`, `_inside`, `_escaped` |
| `halt.py` | Stops the arm on the first rupture and reports what broke | `HaltedError`, `Phase`, `EmergencyHalt` (`halted`, `update`, `check_motion_allowed`, `report`), `fault_to_dict`, `write_report`, `_json_number` |
| `visibility.py` | Hides items that left the staging area | `HiddenItemError`, `StagingView` (`look`, `look_all`, `release`) |
| `staging.py` | Adds noise to the true item poses | `observe` |

### `src/packing/planners/`

| File | Job | Classes and functions |
|---|---|---|
| `base.py` | Interface of all planners, and the check every plan must pass | `Planner` (`plan`), `PlannerError`, `check_plan` |
| `rule_based.py` | Baseline: heaviest item first | `RuleBasedPlanner` (`plan`), `heavy_rigid_first` |
| `binary_fragile.py` | Baseline: nothing goes on top of a fragile item | `BinaryFragilePlanner` (`plan`) |
| `gemini.py` | Reads a cached Gemini plan, or asks Gemini and caches the answer | `Origin`, `GeminiPlanner` (`plan`), `key_fields`, `cache_key`, `build_prompt`, `parse_plan` |
| `gemini_client.py` | Sends the prompt and picture to the Gemini API | `GeminiParams`, `GeminiClient` (called like a function), `load_gemini_params`, `read_api_key`, `build_body`, `answer_text` |

### `src/packing/control/`

| File | Job | Classes and functions |
|---|---|---|
| `geometry.py` | Speed profile, grip force and room for the fingers | `Neighbor`, `follow`, `entry_point`, `grip_force`, `finger_gap`, `best_yaw` |
| `scripted.py` | State machine for one pick and place | `Phase`, `GraspGoal`, `corrected`, `ScriptedGrasp` (`command`, `target_m`, `_enter`, `_give_up`, `_go`, `_give_way`, `_waited`) |
| `robot.py` | Turns hand commands into joint targets | `Command`, `Sensed` (`side_push_N`), `tool_rotation`, `Robot` (`yaw_rad`, `solve_ik`, `folds_into_itself`, `reset`, `sense`, `apply`, `halt`, `_pose_error`, `_joint_step`, `_wrist`) |
| `observation.py` | Builds the input vector of the policy | `observation_size`, `grasp_observation` |
| `lift.py` | Decides where the bag handle goes next, and gives way to pulls | `LiftPhase`, `LiftParams`, `load_lift_params`, `next_speed`, `admittance_step`, `LiftController` (`phase`, `finished`, `yields`, `step`, `_yield_force`, `_path_point`, `_drive`, `_enter`, `_advance`, `_retreat`) |

### `src/packing/sim/`

| File | Job | Classes and functions |
|---|---|---|
| `params.py` | Typed simulation and grasp settings | `SolverParams`, `WorkcellParams`, `GripperParams`, `GraspParams`, `SweepParams`, `SimParams`, `read_block`, `load_sim_params` |
| `scene.py` | Builds the MuJoCo model of arm, gripper, table and items | `Scene`, `build_scene`, `build_gripper`, `add_item`, `add_test_box`, `set_options`, `staging_layout`, `item_solref`, `egg_cup_radius`, `_load_arm`, `_add_arm`, `_add_egg_cup` |
| `bag.py` | Builds the polybag and its handle | `BagParams` (`handle_taut_m`), `load_bag_params`, `add_bag`, `add_handle_weld`, `grasp_handle`, `handle_force`, `bag_weight`, `strap_ids`, `strap_length`, `_strap_ends`, `_add_handle` |
| `sensors.py` | Turns MuJoCo contacts into the judge's input | `SensorFrame`, `SensorAdapter` (`read`), `split_wrench`, `body_motion` |
| `world.py` | Runs one physics step and checks it | `World` (`step`, `staged_item`), `check_solver` |
| `executor.py` | Carries out approved steps with the script or the policy | `GraspRun` (`finished`, `observation`, `advance`, `story`, `settle`, `outcome`, `_tick`, `_physics`), `GraspExecutor` (`start`, `execute`, `lift`), `make_executor` |
| `arm_lift.py` | Lifts the bag with the arm | `lift_with_arm`, `polybag_adder`, `bar_yaw`, `_move_hand` |
| `lift_runner.py` | Lift loop shared by the arm and the test rig | `LiftResult`, `LiftLog` (`outcome`), `run_lift`, `run_physics` |
| `lift_rig.py` | Lifts a packed bag without an arm, for tests | `RigParams`, `load_rig_params`, `packed_items`, `build_rig_scene`, `_add_carriage`, `NoJudge` (`start_episode`, `step_monitor`), `LiftRig` (`settle`, `move_handle`, `squeeze`, `lift`) |
| `failure_bench.py` | Breaks items on purpose to test the monitor | `Action`, `Failure`, `BenchParams`, `load_bench_params`, `culprit_id`, `bench_items`, `isolate_limits`, `press_load`, `hold_position`, `run_failure`, `_free_joint`, `_launch` |
| `viewer.py` | Live window for the demo scripts | `live_view` |

### `src/packing/rl/`

| File | Job | Classes and functions |
|---|---|---|
| `config.py` | Settings of the PPO trainer | `PpoParams`, `load_ppo_params` |
| `grasp_params.py` | Settings of the training task | `GraspEnvParams`, `load_grasp_env_params` |
| `env.py` | Runs many copies of a training task in parallel | `Transition`, `Env` (`reset`, `step`), `VecStep`, `VecEnv` (`step`, `close`, `_receive`), `load_factory`, `_worker` |
| `grasp_env.py` | Training task: place one item in a partly filled bag | `LoadRatios`, `load_ratios`, `step_reward`, `final_reward`, `_GivenOrder` (`plan`), `GraspEnv` (`reset`, `step`, `story`, `_task`, `_worst_load`, `_observe`, `_place_error`), `make_env` |
| `network.py` | Actor and critic networks | `mlp`, `RunningNorm` (`update`, `forward`), `ActorCritic` (`act_mean`, `distribution`, `value`, `evaluate`) |
| `ppo.py` | Collects steps, updates the networks and saves checkpoints | `Rollout`, `compute_gae`, `ppo_loss`, `Collector` (`collect`, `_tensor`), `update`, `build_network`, `save_checkpoint`, `load_checkpoint`, `train` |
| `policy.py` | Runs a trained actor on NumPy arrays | `Policy` (called like a function), `load_policy` |

### `src/packing/benchmark/`

| File | Job | Classes and functions |
|---|---|---|
| `episodes.py` | Creates the fixed-seed orders | `BenchmarkParams`, `Episode`, `load_benchmark_params`, `draw_item_sets`, `make_episodes`, `_lay_out` |
| `closed_loop.py` | Plans, re-plans, packs and lifts one order | `LiftingExecutor` (`lift`), `_FixedPlan` (`name`, `plan`), `pack_order` |
| `runner.py` | Runs all systems on all episodes | `System`, `make_standin`, `make_sim`, `plans_recorded`, `choose_systems`, `play`, `run_systems`, `_story` |
| `scoreboard.py` | Writes the results as CSV, Markdown and SVG | `ScoreRow`, `incomplete_causes`, `score`, `to_csv`, `to_markdown`, `to_svg`, `write_scoreboard`, `_show`, `_text`, `_bar`, `_panel` |
| `staging_image.py` | Draws the picture that Gemini gets | `Look`, `render_staging`, `_paint`, `_build_scene`, `_encode_png` |
| `standin.py` | Made-up planner and executor that test the pipeline | `PlaceholderPlanner` (`plan`), `StandInExecutor` (`execute`, `lift`, `_true_item`) |

### `scripts/`

| File | Job | Functions |
|---|---|---|
| `dry_run.py` | Plans one order and prints the steps as JSON | `stage_items`, `main` |
| `check_order.py` | Shows whether the packing order changes what the gate predicts | `pair_verdict`, `order_verdicts`, `main` |
| `check_stacks.py` | Tests in MuJoCo which stacks stay up | `stays`, `main` |
| `sweep_solver.py` | Checks the contact forces for different solver settings | `windowed`, `limit_shares`, `squeeze_shares`, `drop`, `main` |
| `run_packing.py` | Packs and lifts one order | `main` |
| `run_lift.py` | Lifts the packed demo bag, with or without the arm | `main` |
| `run_forced_failures.py` | Runs every forced failure and writes the halt reports | `describe`, `main` |
| `train_grasp.py` | Trains the grasp policy | `main` |
| `evaluate_grasp.py` | Tests the script, or a policy against it | `summarize`, `is_accepted`, `evaluate`, `report`, `main`, `_start_worker`, `_play` |
| `record_gemini_plans.py` | Asks Gemini for the plans of the benchmark | `main` |
| `run_benchmark.py` | Runs the benchmark and writes the scoreboard | `main` |

The tests are in `tests/`, mostly one file per module. `tests/forced_failures.py` holds made-up contact streams that `test_forced_failures.py` feeds to the judge.

## Call graph

Arrows mean "calls". Dotted arrows are calls through an interface or a function passed in, so the target depends on what the caller chose. Small helpers are left out.

### Planning

`pack_order()` asks the planner, and `run_episode()` tests the answer item by item.

```mermaid
flowchart LR
    pack["pack_order()"]
    episode["run_episode()"]
    fixed["_FixedPlan.plan()"]
    rule["RuleBasedPlanner.plan()"]
    binary["BinaryFragilePlanner.plan()"]
    gemini["GeminiPlanner.plan()"]
    heavy["heavy_rigid_first()"]
    key["cache_key()"]
    prompt["build_prompt()"]
    client["GeminiClient"]
    parse["parse_plan()"]
    check["check_plan()"]
    first["_first_approved()"]
    poses["candidate_poses()"]
    spots["_free_spots()"]
    evaluate["PhysicsJudge.evaluate_plan()"]
    bounds["_bounds_excess()"]
    support["_support_excess()"]
    stack["_stack_excess()"]
    impact["_impact_excess()"]
    density["packing_density_pct()"]

    pack -.-> rule
    pack -.-> binary
    pack -.-> gemini
    pack --> episode
    rule -.-> heavy
    binary --> heavy
    gemini --> key
    gemini --> prompt
    gemini -.-> client
    gemini --> parse
    parse --> check
    episode -.-> fixed
    episode --> check
    episode --> first
    episode --> density
    first --> poses
    first --> evaluate
    poses --> spots
    evaluate --> bounds
    evaluate --> support
    evaluate --> stack
    evaluate --> impact
```

`run_packing.py` and `dry_run.py` call `run_episode()` directly, without re-planning.

### One simulated pick and lift

Both paths end in `World.step()`, so no physics step goes unchecked.

```mermaid
flowchart LR
    execute["GraspExecutor.execute()"]
    start["GraspExecutor.start()"]
    advance["GraspRun.advance()"]
    tick["GraspRun._tick()"]
    physics["GraspRun._physics()"]
    command["ScriptedGrasp.command()"]
    release["StagingView.release()"]
    correct["corrected()"]
    lift["GraspExecutor.lift()"]
    armlift["lift_with_arm()"]
    hand["_move_hand()"]
    grip["grasp_handle()"]
    runlift["run_lift()"]
    control["LiftController.step()"]
    liftphysics["run_physics()"]
    sense["Robot.sense()"]
    apply["Robot.apply()"]
    allowed["EmergencyHalt.check_motion_allowed()"]
    world["World.step()"]
    read["SensorAdapter.read()"]
    monitor["PhysicsJudge.step_monitor()"]
    update["EmergencyHalt.update()"]
    stop["Robot.halt()"]

    execute --> start
    execute --> advance
    advance --> tick
    tick --> sense
    tick --> command
    tick --> release
    tick --> correct
    tick --> apply
    tick --> physics
    physics --> world
    lift --> armlift
    armlift --> hand
    armlift --> grip
    armlift --> runlift
    hand --> sense
    hand --> apply
    hand --> liftphysics
    runlift --> control
    runlift -.-> apply
    runlift --> liftphysics
    liftphysics --> world
    apply -.-> allowed
    world --> read
    world --> monitor
    world --> update
    update -.-> stop
```

With a trained policy, `execute()` also calls `GraspRun.observation()` and the policy before each `advance()` near contact. After a rupture, `_physics()`, `_move_hand()` and `run_lift()` also call `Robot.halt()`. The arm has already been stopped by `World.step()` at that point.

### Benchmark

`run_benchmark.py` builds the episodes, plays every system on them and writes the scoreboard.

```mermaid
flowchart LR
    main["run_benchmark.py: main()"]
    make["make_episodes()"]
    sets["draw_item_sets()"]
    layout["_lay_out()"]
    limits["sample_true_limits()"]
    observe["observe()"]
    recorded["plans_recorded()"]
    choose["choose_systems()"]
    run["run_systems()"]
    play["play()"]
    begin["PhysicsJudge.start_episode()"]
    makesim["make_sim()"]
    standin["make_standin()"]
    executor["make_executor()"]
    scene["build_scene()"]
    pack["pack_order()"]
    episode["run_episode()"]
    execute["execute()"]
    lift["lift()"]
    score["score()"]
    write["write_scoreboard()"]
    files["to_csv(), to_markdown(), to_svg()"]

    main --> make
    make --> sets
    make --> layout
    make --> limits
    make --> observe
    main --> recorded
    recorded --> pack
    main --> choose
    main --> run
    run -.-> play
    play --> begin
    play -.-> makesim
    play -.-> standin
    makesim --> executor
    executor --> scene
    play --> pack
    pack --> episode
    episode -.-> execute
    pack -.-> lift
    run --> score
    main --> write
    write --> files
```

`run_systems()` spreads the episodes over `tunable.benchmark.workers` processes. Each episode has its own simulation and seed.

## Where to change what

- A new planner: write a class with `name` and `plan()` as in `planners/base.py`, then add a row in `choose_systems()` in `benchmark/runner.py`.
- A new item class: add it to `ItemClass` in `schema.py`, to `fixed.items` in `params.yaml`, and to the colours in `sim/scene.py` and `benchmark/staging_image.py`.
- A new check before motion: add an `_..._excess()` helper in `judge.py`, a `VetoReason` in `schema.py`, and a line in `evaluate_plan()`.
- Speeds, forces, window length and noise: change `params.yaml`.
- Grasp motion: `control/scripted.py`. Lift motion: `control/lift.py`.
- Benchmark size and seed: `tunable.benchmark` in `params.yaml`. A new seed, `item_sets` or `max_per_class` can need new Gemini plans from `record_gemini_plans.py`.
