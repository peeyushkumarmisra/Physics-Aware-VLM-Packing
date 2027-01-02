"""
executor.py
What:  Phase 2: carries out approved pick-and-place steps in MuJoCo and watches every force.
       The same loop runs the script, the learned policy and the training.
Core:  none
Shell: GraspRun, GraspExecutor, make_executor
Values: REPORT_PHASE is what the halt report calls the phases of the script; all others are
        "place".
"""

from collections.abc import Callable, Sequence
from pathlib import Path

import mujoco
import numpy as np

from packing.control.geometry import best_yaw, entry_point, grip_force, neighbor_circles
from packing.control.lift import LiftParams, load_lift_params
from packing.control.observation import ACT_DIM, grasp_observation
from packing.control.robot import Robot
from packing.control.scripted import (
    CARRYING,
    CONTACT_PHASES,
    GraspGoal,
    Phase,
    ScriptedGrasp,
    corrected,
)
from packing.halt import EmergencyHalt
from packing.halt import Phase as HaltPhase
from packing.judge import PhysicsJudge
from packing.schema import (
    FaultReport,
    PackStep,
    Params,
    PlacedItem,
    StagedItem,
    Status,
    StepOutcome,
)
from packing.shapes import half_box
from packing.sim.arm_lift import lift_with_arm, polybag_adder
from packing.sim.bag import BagParams, bag_weight, load_bag_params
from packing.sim.params import DEFAULT_PARAMS_PATH, SimParams, load_sim_params
from packing.sim.scene import Scene, build_scene
from packing.sim.world import World
from packing.visibility import StagingView

POLICY_TASK = "grasp"
REPORT_PHASE = {
    Phase.TO_PICK: HaltPhase.GRASP,
    Phase.DESCEND: HaltPhase.GRASP,
    Phase.CLOSE: HaltPhase.GRASP,
    Phase.LIFT: HaltPhase.TRANSPORT,
    Phase.TO_PLACE: HaltPhase.TRANSPORT,
}
GraspPolicy = Callable[[np.ndarray], np.ndarray]


class GraspRun:
    """One pick and place in progress. advance() moves it forward by one policy step."""

    def __init__(
        self,
        world: World,
        robot: Robot,
        script: ScriptedGrasp,
        step: PackStep,
        sim: SimParams,
        view: StagingView,
    ) -> None:
        """
        Purpose:    Prepares the bookkeeping of one pick and place.
        Input:      world, robot, sim. script with the goal of this step. step, the approved
                    PackStep. view of the staging area, which loses the item once it is carried.
        Output:     None.
        Complexity: O(1) time and memory.
        Hazards:    Takes one sensor reading, which advances the force filter of the robot.
        """
        self._view = view
        self.world, self.robot, self.script, self.step = world, robot, script, step
        self._sim = sim
        self._substeps = round(sim.grasp.control_dt_s / sim.solver.timestep_s)
        self.status = Status.OK
        self.warned: set[str] = set()
        self.first_warning = ""
        self.faults: list[FaultReport] = []
        self.last_action = np.zeros(ACT_DIM, dtype=np.float32)
        self.sensed = robot.sense()
        self.warned_now = False
        self._start_s = world.data.time

    @property
    def finished(self) -> bool:
        """
        Purpose:    Tells the caller when to stop calling advance().
        Input:      None.
        Output:     True after a rupture or once the script is DONE.
        Complexity: O(1) time and memory.
        Hazards:    True does not mean success; use outcome().
        """
        return self.status is Status.RUPTURE or self.script.phase is Phase.DONE

    def observation(self) -> np.ndarray:
        """
        Purpose:    Policy input at this moment.
        Input:      None.
        Output:     (n,) float32, see grasp_observation().
        Complexity: O(1) time and memory.
        Hazards:    The profile is the observed one, so a wrong label also misleads the policy.
        """
        profile = self.step.item.profile
        return grasp_observation(self.sensed, self.script, profile, self.last_action)

    def _physics(self) -> None:
        """
        Purpose:    Runs the physics steps of one control step and collects every verdict.
        Input:      None.
        Output:     None. Updates status, warned and faults.
        Complexity: O(substeps) physics steps.
        Hazards:    Stops at once on the first RUPTURE, so the arm is halted within one physics
                    step. Later calls, from settle(), run on without a new stop.
        """
        self.warned_now = False
        for _ in range(self._substeps):
            result = self.world.step()
            self.faults += result.faults
            for item_id, state in result.states.items():
                if state.status is Status.WARNING:
                    self.warned.add(item_id)
                    self.first_warning = self.first_warning or (
                        f"{item_id} {state.tripped_metric} from {state.contact_source} "
                        f"in {self.script.phase}"
                    )
            if result.status is Status.RUPTURE and self.status is not Status.RUPTURE:
                self.status = Status.RUPTURE
                self.robot.halt()
                return
            if result.status is Status.WARNING and self.status is not Status.RUPTURE:
                self.warned_now, self.status = True, Status.WARNING

    def _tick(self, action: np.ndarray, max_speed: float, max_grip_change: float) -> None:
        """
        Purpose:    One control step: sense, decide, correct, move, then run the physics.
        Input:      action (4,) in [-1, 1]. max_speed in m/s and max_grip_change, both at action 1.
        Output:     None. Updates sensed and the results of _physics().
        Complexity: O(substeps) physics steps.
        Hazards:    Once the item is carried it leaves the staging view, and from then on nothing
                    may ask where it is. The action counts in CONTACT_PHASES only.
        """
        self.sensed = self.robot.sense()
        command = self.script.command(self.sensed, self.warned_now)
        self.world.phase = REPORT_PHASE.get(self.script.phase, HaltPhase.PLACE)
        if self.script.phase in CARRYING:
            self._view.release(self.step.item.item_id)
        if self.script.phase in CONTACT_PHASES:
            command = corrected(command, action, max_speed, max_grip_change)
        self.robot.apply(command, self.sensed)
        self._physics()

    def advance(
        self,
        action: np.ndarray,
        seconds: float,
        max_speed: float = 0.0,
        max_grip_change: float = 0.0,
    ) -> None:
        """
        Purpose:    One policy step. Free motion between contacts is skipped over, because the
                    policy has nothing to decide there.
        Input:      action (4,) in [-1, 1]. seconds it stays active. max_speed in m/s and
                    max_grip_change, both at action 1; zero means the script alone.
        Output:     None. Read finished, status, warned and faults.
        Complexity: O(simulated time) physics steps.
        Hazards:    Does nothing after the run finished.
        """
        self.last_action = np.asarray(action, dtype=np.float32)
        for _ in range(max(1, round(seconds / self._sim.grasp.control_dt_s))):
            if self.finished:
                return
            self._tick(action, max_speed, max_grip_change)
        while not self.finished and self.script.phase not in CONTACT_PHASES:
            self._tick(np.zeros(ACT_DIM), 0.0, 0.0)

    def story(self) -> str:
        """
        Purpose:    Says in one line what went wrong, for people who tune the grasp.
        Input:      None.
        Output:     First warning, faults and the reason for giving up; empty if all went well.
        Complexity: O(faults) time and memory.
        Hazards:    Not for decisions; use outcome().
        """
        parts = [f"warning: {self.first_warning}"] if self.first_warning else []
        for f in self.faults:
            size = "" if f.value is None else f" {f.value:.1f} of {f.limit:.1f}"
            parts.append(
                f"broke: {f.item_id} {f.tripped_metric}{size} from {f.contact_source} "
                f"in {self.script.phase}"
            )
        if self.script.failure:
            parts.append(self.script.failure)
        return "; ".join(parts)

    def settle(self, seconds: float) -> None:
        """
        Purpose:    Lets the arm lose its speed after a halt, still under supervision.
        Input:      seconds.
        Output:     None. More faults may be added.
        Complexity: O(simulated time) physics steps.
        Hazards:    None.
        """
        for _ in range(round(seconds / self._sim.solver.timestep_s)):
            self.faults += self.world.step().faults

    def outcome(self) -> StepOutcome:
        """
        Purpose:    Report to run_episode().
        Input:      None.
        Output:     StepOutcome. completed is False after a rupture, a missed grasp or a drop.
        Complexity: O(warned items) time and memory.
        Hazards:    Call it after the run finished.
        """
        return StepOutcome(
            status=self.status,
            duration_s=self.world.data.time - self._start_s,
            warned_item_ids=frozenset(self.warned),
            faults=tuple(self.faults),
            completed=self.script.completed and self.status is not Status.RUPTURE,
        )


class GraspExecutor:
    """Executor of the orchestrator for one episode: execute() per item, then lift() once."""

    def __init__(
        self,
        params: Params,
        sim: SimParams,
        scene: Scene,
        judge: PhysicsJudge,
        policy: GraspPolicy | None = None,
        policy_dt_s: float | None = None,
        max_speed: float = 0.0,
        max_grip_change: float = 0.0,
        packed: Sequence[PlacedItem] = (),
        bag: BagParams | None = None,
        lift: LiftParams | None = None,
    ) -> None:
        """
        Purpose:    Starts the simulation with the arm waiting between staging area and bag.
        Input:      params, sim, scene. judge with start_episode() already called. policy that
                    maps an observation to an action; None runs the script alone. policy_dt_s,
                    max_speed, max_grip_change must equal the training values. packed, items that
                    are in the bag from the start. bag and lift, needed only for lift(); the
                    scene must then hold the bag of polybag_adder().
        Output:     None. halt.report() is the fault report of the episode; view is the only
                    place to ask for item poses, and it knows staged items only.
        Complexity: As Robot.reset().
        Hazards:    ValueError if the start pose is out of reach.
        """
        self._params, self._sim, self._policy = params, sim, policy
        self._policy_dt_s = policy_dt_s or sim.grasp.control_dt_s
        self._max_speed, self._max_grip_change = max_speed, max_grip_change
        self.world = World(scene, judge)
        self.robot = Robot(self.world.model, self.world.data, sim)
        self.robot.reset(
            (params.staging_area.center_m[0], sim.grasp.gate_y_m, sim.grasp.travel_height_m)
        )
        self.halt = EmergencyHalt(self.robot.halt)
        self.world.halt = self.halt
        self.robot.check_motion_allowed = self.halt.check_motion_allowed
        in_bag = {p.item.item_id for p in packed}
        staged = [item_id for item_id in scene.items if item_id not in in_bag]
        self.view = StagingView(self.world.staged_item, staged, params.staging_area)
        self._placed = list(packed)
        self._bag, self._lift = bag, lift

    def start(self, step: PackStep) -> GraspRun:
        """
        Purpose:    Turns an approved step into a goal in the world frame.
        Input:      step from run_episode().
        Output:     GraspRun, not yet moving.
        Complexity: As best_yaw().
        Hazards:    Uses planned slots of earlier items, never their real poses in the bag. Items
                    stand on the table, so the pick height comes from the data sheet, not from
                    the noisy camera. ValueError for an item that lies: the script can only
                    grasp standing ones so far.
        """
        sim, profile = self._sim, step.item.profile
        radius, _, half_height = profile.half_extents_m
        target = step.target
        # CONTRACT
        if target.tilt_rad > 0:
            raise ValueError(f"{step.item.item_id} lies; the grasp only works on standing items")
        finger_bottom = target.z - sim.gripper.pad_half_height_m
        neighbors = [
            circle
            for p in self._placed
            if p.pose.z + half_box(p.item.profile, p.pose.yaw, p.pose.tilt_rad)[2] > finger_bottom
            for circle in neighbor_circles(p)
        ]
        yaw, _ = best_yaw(
            target.x,
            target.y,
            radius + sim.grasp.release_margin_m,
            self._params.bag_size_m,
            neighbors,
            sim.gripper,
            sim.grasp,
            self.robot.yaw_rad,
        )
        bag = self.world.frame.bag_pose
        entry = entry_point(target, profile.half_extents_m, self._params.bag_size_m, sim.grasp)
        place, entry = (
            np.array(bag.position_m) + bag.rotation @ np.array(point)
            for point in ((target.x, target.y, target.z), entry)
        )
        pick_z = self._params.staging_area.center_m[2] + half_height
        goal = GraspGoal(
            pick_m=(step.pick.position_m[0], step.pick.position_m[1], pick_z),
            place_m=tuple(place.tolist()),
            entry_m=tuple(entry.tolist()),
            place_yaw_rad=yaw,
            item_radius_m=radius,
            item_weight_N=profile.mass_kg * self._params.gravity_m_per_s2,
            grip_N=grip_force(profile, sim.gripper, sim.grasp, self._params.gravity_m_per_s2),
            approach_speed_m_per_s=step.approach_speed_m_per_s,
        )
        script = ScriptedGrasp(goal, sim.grasp, sim.gripper)
        return GraspRun(self.world, self.robot, script, step, sim, self.view)

    def execute(self, step: PackStep) -> StepOutcome:
        """
        Purpose:    Executor of the orchestrator: one item from the staging area into the bag.
        Input:      step, an approved PackStep.
        Output:     StepOutcome. On RUPTURE the arm has already stopped.
        Complexity: O(simulated time) physics steps.
        Hazards:    RuntimeError if the solver blows up. HaltedError if called again after a
                    rupture. Never calls a planner.
        """
        run = self.start(step)
        while not run.finished:
            action = np.zeros(ACT_DIM)
            if self._policy is not None and run.script.phase in CONTACT_PHASES:
                action = self._policy(run.observation())
            run.advance(action, self._policy_dt_s, self._max_speed, self._max_grip_change)
        if run.status is Status.RUPTURE:
            run.settle(self._sim.grasp.settle_s)
        outcome = run.outcome()
        if outcome.completed:
            self._placed.append(PlacedItem(step.item, step.target))
        return outcome

    def lift(self) -> StepOutcome:
        """
        Purpose:    Lifts the packed bag. Call it once, after the last item of a complete order.
        Input:      None.
        Output:     StepOutcome. completed is False if the bag was put down again or halted.
        Complexity: O(simulated time) physics steps.
        Hazards:    RuntimeError without a polybag, or if the solver blows up. Expects the
                    weight of the planned items, because nobody looks into the bag.
        """
        # CONTRACT
        if self._bag is None or self._lift is None:
            raise RuntimeError("lift() needs the polybag; build the executor with bag and lift")
        self.world.phase = HaltPhase.LIFT
        masses = [p.item.profile.mass_kg for p in self._placed]
        weight = bag_weight(self._bag, masses, self._params.gravity_m_per_s2)
        window_s = self._params.monitor.window_s
        return lift_with_arm(
            self.world, self.robot, self._sim, self._lift, self._bag, weight, window_s
        )


def make_executor(
    params: Params,
    staged: Sequence[StagedItem],
    judge: PhysicsJudge,
    policy_path: Path | None = None,
    params_path: str | Path = DEFAULT_PARAMS_PATH,
    add_bag: Callable[[mujoco.MjSpec], None] | None = None,
    visuals: bool = True,
) -> GraspExecutor:
    """
    Purpose:    Entry point of demo and benchmark: one call gives a ready simulation.
    Input:      params. staged, TRUE item poses. judge with start_episode() already called.
                policy_path, best.pt of a trained policy; None means the scripted grasp.
                params_path, source of the simulation settings. add_bag, None means the polybag;
                another function must also add the handle and its weld, or lift() fails.
                visuals, False leaves out the arm meshes.
    Output:     GraspExecutor for one episode.
    Complexity: O(items) time, plus loading the arm.
    Hazards:    The policy needs PyTorch. It is imported only when policy_path is given, so a
                scripted run works without it.
    """
    sim = load_sim_params(params_path)
    bag, lift = load_bag_params(params_path), load_lift_params(params_path)
    scene = build_scene(
        params, sim, staged, add_bag=add_bag or polybag_adder(bag), visuals=visuals
    )
    if policy_path is None:
        return GraspExecutor(params, sim, scene, judge, bag=bag, lift=lift)
    from packing.rl.grasp_params import load_grasp_env_params
    from packing.rl.policy import load_policy

    settings = load_grasp_env_params(params_path)
    return GraspExecutor(
        params,
        sim,
        scene,
        judge,
        policy=load_policy(policy_path, POLICY_TASK),
        policy_dt_s=settings.policy_dt_s,
        max_speed=settings.max_correction_m_per_s,
        max_grip_change=settings.max_grip_change,
        bag=bag,
        lift=lift,
    )
