"""
arm_lift.py
What:  The bag lift with the real arm model: go to the handle, grip it, run the lift loop.
Core:  bar_yaw
Shell: polybag_adder, lift_with_arm
"""

import math
from collections.abc import Callable
from dataclasses import replace

import mujoco
import numpy as np

from packing.control.geometry import follow
from packing.control.lift import LiftController, LiftParams
from packing.control.robot import Command, Robot
from packing.schema import Status, StepOutcome, Vec3
from packing.sim.bag import HANDLE, BagParams, add_bag, add_handle_weld, grasp_handle
from packing.sim.lift_runner import LiftLog, run_lift, run_physics
from packing.sim.params import SimParams
from packing.sim.scene import WRIST_BODY
from packing.sim.world import World


def polybag_adder(bag: BagParams) -> Callable[[mujoco.MjSpec], None]:
    """
    Purpose:    Gives build_scene() a polybag that the wrist can grip.
    Input:      bag.
    Output:     Function for the add_bag argument of build_scene().
    Complexity: O(1) time and memory.
    Hazards:    Needs the arm in the same scene.
    """

    def add(spec: mujoco.MjSpec) -> None:
        """
        Purpose:    Adds the bag, its handle and the open grip.
        Input:      spec to edit.
        Output:     None.
        Complexity: O(1) time and memory.
        Hazards:    As add_bag().
        """
        add_bag(spec, bag)
        add_handle_weld(spec, WRIST_BODY)

    return add


def bar_yaw(current_rad: float, fingers: int) -> float:
    """
    Purpose:    Turns the hand so that one finger stands square to the bar and none hits it.
    Input:      current_rad, hand yaw. fingers of the hand, evenly spread.
    Output:     Nearest good yaw, rad; the bar lies along world y.
    Complexity: O(1) time and memory.
    Hazards:    ValueError for an even number of fingers, where a finger could meet the bar end.
                The bar looks the same from both sides, which halves the period of the hand.
    """
    # CONTRACT
    if fingers % 2 == 0:
        raise ValueError("the handle grip needs an odd number of fingers")
    period = math.pi / fingers
    return round(current_rad / period) * period


def _move_hand(
    world: World,
    robot: Robot,
    sim: SimParams,
    lift: LiftParams,
    log: LiftLog,
    goal: np.ndarray,
    yaw_rad: float,
    max_speed: float,
) -> bool:
    """
    Purpose:    Straight supervised motion of the empty hand.
    Input:      world, robot, sim, lift. log, changed in place. goal (3,) of the tool point,
                world frame, m. yaw_rad. max_speed in m/s.
    Output:     True once the hand is there; False after a rupture or a timeout.
    Complexity: O(simulated time) physics steps.
    Hazards:    Knows no obstacles; the caller picks free straight lines.
    """
    p, speed = sim.grasp, 0.0
    for _ in range(round(p.phase_timeout_s / p.control_dt_s)):
        sensed = robot.sense()
        error = goal - sensed.reference_m
        velocity = follow(error, speed, max_speed, p.accel_m_per_s2, p.control_dt_s)
        speed = float(np.linalg.norm(velocity))
        arrived = (
            np.linalg.norm(error) <= p.position_tolerance_m
            and np.linalg.norm(goal - sensed.position_m) <= lift.max_grip_error_m
            and abs(yaw_rad - sensed.yaw_rad) <= p.position_tolerance_m
            and np.abs(sensed.finger_radius_m - lift.hand_radius_m).max() <= p.position_tolerance_m
        )
        if arrived:
            return True
        robot.apply(Command(velocity, yaw_rad, radius_m=lift.hand_radius_m), sensed)
        if run_physics(world, sim, log) is Status.RUPTURE:
            robot.halt()
            return False
    return False


def lift_with_arm(
    world: World,
    robot: Robot,
    sim: SimParams,
    lift: LiftParams,
    bag: BagParams,
    weight_N: float,  # noqa: N803
    force_window_s: float,
) -> StepOutcome:
    """
    Purpose:    Last act of an episode: the arm carries the packed bag. The hand first goes over
                the handle at travel height, then straight down around it.
    Input:      world, robot, sim, lift, bag. weight_N expected on the handle. force_window_s.
    Output:     StepOutcome; completed is False if the handle was not reached or the bag was
                put down again.
    Complexity: O(simulated time) physics steps.
    Hazards:    The grip is a switched weld, not finger friction.
                RuntimeError on a solver blow-up.
    """
    log, data, start_s = LiftLog(), world.data, world.data.time
    handle = data.body(HANDLE).xpos.copy()
    yaw = bar_yaw(robot.yaw_rad, sim.gripper.fingers)
    above = np.array([handle[0], handle[1], sim.grasp.travel_height_m])
    route = ((above, sim.grasp.free_speed_m_per_s), (handle, sim.grasp.near_speed_m_per_s))
    for goal, speed in route:
        if not _move_hand(world, robot, sim, lift, log, goal, yaw, speed):
            return log.outcome(data.time - start_s, completed=False)
    grasp_handle(world.model, data)
    park = data.body(HANDLE).xpos.copy()
    taut = np.array(world.frame.bag_pose.position_m) + np.array(bag.handle_taut_m)
    controller = LiftController(lift, tuple(park.tolist()), tuple(taut.tolist()), weight_N)
    last = park

    def move_handle(target_m: Vec3) -> None:
        """
        Purpose:    Turns the next handle position into one control step of the arm.
        Input:      target_m, world frame.
        Output:     None.
        Complexity: As Robot.apply().
        Hazards:    Call it once per control step, because it takes the difference of targets.
        """
        nonlocal last
        target = np.array(target_m)
        velocity = (target - last) / sim.grasp.control_dt_s
        last = target
        robot.apply(Command(velocity, yaw, radius_m=lift.hand_radius_m), robot.sense())

    result = run_lift(
        world, controller, lift, sim, move_handle, force_window_s, log, halt=robot.halt
    )
    return replace(result.outcome, duration_s=data.time - start_s)
