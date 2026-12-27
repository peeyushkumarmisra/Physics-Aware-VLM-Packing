"""
lift_runner.py
What:  Closed lift loop: controller, handle and safety monitor. Shared by the arm and the rig.
Core:  none
Shell: LiftLog, run_physics, run_lift
"""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from packing.control.lift import LiftController, LiftParams, LiftPhase
from packing.schema import FaultReport, Status, StepOutcome, Vec3
from packing.sim.bag import handle_force
from packing.sim.params import SimParams
from packing.sim.world import World

SEVERITY = tuple(Status)


# TYPED
@dataclass(frozen=True)
class LiftResult:
    """
    outcome goes to the benchmark; the rest explains it.
    rise_m: how far the bag floor rose.
    peak_pull_N: strongest downward pull on the handle, averaged over the force window.
    """

    outcome: StepOutcome
    phase: LiftPhase
    yields: int
    rise_m: float
    peak_pull_N: float  # noqa: N815


@dataclass
class LiftLog:
    """Collects the verdicts of all physics steps of one lift."""

    worst: Status = Status.OK
    warned: set[str] = field(default_factory=set)
    faults: list[FaultReport] = field(default_factory=list)

    def outcome(self, duration_s: float, completed: bool) -> StepOutcome:
        """
        Purpose:    Turns the collected verdicts into the shared report.
        Input:      duration_s of the lift. completed, whether the bag is up.
        Output:     StepOutcome.
        Complexity: O(n) time and memory for n warned items.
        Hazards:    None.
        """
        warned, faults = frozenset(self.warned), tuple(self.faults)
        return StepOutcome(self.worst, duration_s, warned, faults, completed)


def run_physics(
    world: World, sim: SimParams, log: LiftLog, forces: deque[Vec3] | None = None
) -> Status:
    """
    Purpose:    Runs the physics steps of one control step and collects every verdict.
    Input:      world, sim. log, changed in place. forces, gets the pull on the handle per step.
    Output:     Worst Status within this control step.
    Complexity: O(control_dt / timestep) physics steps.
    Hazards:    Returns at once on RUPTURE; the caller must halt the arm.
    """
    status = Status.OK
    for _ in range(round(sim.grasp.control_dt_s / sim.solver.timestep_s)):
        result = world.step()
        if forces is not None:
            forces.append(handle_force(world.model, world.data))
        status = max(status, result.status, key=SEVERITY.index)
        log.worst = max(log.worst, status, key=SEVERITY.index)
        log.warned.update(i for i, s in result.states.items() if s.status is Status.WARNING)
        log.faults.extend(result.faults)
        if status is Status.RUPTURE:
            break
    return status


def run_lift(
    world: World,
    controller: LiftController,
    lift: LiftParams,
    sim: SimParams,
    move_handle: Callable[[Vec3], None],
    force_window_s: float,
    log: LiftLog | None = None,
    halt: Callable[[], None] | None = None,
) -> LiftResult:
    """
    Purpose:    Lifts the packed bag, from the parked handle to the end of the hold.
    Input:      world, with the handle already held by grasp_handle(). controller, fresh, built
                with the handle's current place as park_m. lift, sim. move_handle, sends a handle
                position in the world frame to the arm, called once per control step.
                force_window_s, averaging window that keeps one noisy step from causing a yield.
                log with earlier verdicts, if any. halt, stops the arm after a rupture; None
                means that the last handle target simply stays.
    Output:     LiftResult. status is the worst one seen; completed is False if the bag was put
                down again, was halted, or never really rose.
    Complexity: O(simulated time) physics steps; the controller always ends in a final phase.
    Hazards:    RuntimeError on a solver blow-up. After a RUPTURE the bag stays in the air.
    """
    log = log or LiftLog()
    window = max(1, round(force_window_s / sim.solver.timestep_s))
    forces: deque[Vec3] = deque(maxlen=window)
    start_time, start_height = world.data.time, world.frame.bag_pose.position_m[2]
    status, pull, peak_pull = Status.OK, (0.0, 0.0, 0.0), 0.0
    while True:
        target = controller.step(status, pull, sim.grasp.control_dt_s)
        if controller.finished:
            break
        move_handle(target)
        status = run_physics(world, sim, log, forces)
        if status is Status.RUPTURE and halt is not None:
            halt()
        pull = tuple(np.mean(forces, axis=0).tolist())
        peak_pull = max(peak_pull, -pull[2])
    rise = world.frame.bag_pose.position_m[2] - start_height
    up = controller.phase is LiftPhase.LIFTED and rise >= lift.min_rise_ratio * lift.lift_height_m
    outcome = log.outcome(world.data.time - start_time, up)
    return LiftResult(outcome, controller.phase, controller.yields, rise, peak_pull)
