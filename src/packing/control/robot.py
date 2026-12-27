"""
robot.py
What:  Low-level robot: turns hand velocity and grip commands into position-servo targets.
       This is the admittance layer: measured forces shift the targets, never the torques.
Core:  tool_rotation
Shell: Robot (reads sensors, solves inverse kinematics and writes data.ctrl)
Values: SEED is an elbow-up arm with the hand pointing down. PAN_SEEDS are the start angles of
        the first joint, all around.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy as np

from packing.schema import Vec3
from packing.sim.params import SimParams
from packing.sim.scene import (
    ARM_ACTUATORS,
    ARM_JOINTS,
    FORCE_SENSOR,
    HAND,
    TOOL_SITE,
    TORQUE_SENSOR,
)

SEED = np.array([0.0, -math.pi / 2, math.pi / 2, -math.pi / 2, -math.pi / 2, 0.0])
PAN_SEEDS = np.arange(8) * math.pi / 4 - math.pi
IK_ITERATIONS, IK_TOLERANCE, IK_MAX_STEP_RAD = 300, 1e-4, 0.2


@dataclass(frozen=True)
class Command:
    """
    One control step. Either grip_N (squeeze with force) or radius_m (move the fingers).
    velocity_m_per_s: (3,) hand velocity, world frame.
    """

    velocity_m_per_s: np.ndarray
    yaw_goal_rad: float
    grip_N: float | None = None  # noqa: N815
    radius_m: float | None = None

    def __post_init__(self) -> None:
        """
        Purpose:    Keeps the fingers in one mode: force or position.
        Input:      None.
        Output:     None.
        Complexity: O(1) time and memory.
        Hazards:    ValueError if both or neither of grip_N and radius_m are given.
        """
        # CONTRACT
        if (self.grip_N is None) == (self.radius_m is None):
            raise ValueError("give either grip_N or radius_m")


@dataclass(frozen=True)
class Sensed:
    """
    What a real robot could measure. It holds no item pose and no simulator contact.
    reference_m, position_m: (3,) commanded and measured hand position, world frame.
    finger_radius_m, finger_force_N: (n,) pad radius and closing force of each finger.
    finger_direction: (n, 2) outward direction of each finger, world x and y.
    wrist_force_N, wrist_torque_N_m: (3,) low-pass filtered, sensor frame, hand weight
    compensated.
    """

    reference_m: np.ndarray
    position_m: np.ndarray
    yaw_rad: float
    finger_radius_m: np.ndarray
    finger_force_N: np.ndarray  # noqa: N815
    finger_direction: np.ndarray
    wrist_force_N: np.ndarray  # noqa: N815
    wrist_torque_N_m: np.ndarray  # noqa: N815

    @property
    def side_push_N(self) -> np.ndarray:  # noqa: N802
        """
        Purpose:    Shows where the held item pushes the hand, so that the hand can give way.
        Input:      None.
        Output:     (2,) sideways push in N, world x and y, from uneven finger forces.
        Complexity: O(fingers) time, O(1) memory.
        Hazards:    Zero without contact.
        """
        return self.finger_force_N @ self.finger_direction


def tool_rotation(yaw_rad: float) -> np.ndarray:
    """
    Purpose:    Target orientation of a hand that points straight down.
    Input:      yaw_rad about the world z axis.
    Output:     (3, 3) float64, tool to world. Columns: tool x in the table plane, tool y
                mirrored, tool z down.
    Complexity: O(1) time and memory.
    Hazards:    None.
    """
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]])


class Robot:
    """
    Arm and fingers of one simulation.
    check_motion_allowed: raises HaltedError after an emergency halt, so no later command can
    move the arm. None means no check.
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, sim: SimParams) -> None:
        """
        Purpose:    Looks up joints, actuators and sensors once.
        Input:      model, data of the running simulation. sim.
        Output:     None. Call reset() before the first command.
        Complexity: O(1) time, O(model) memory for a second kinematics state.
        Hazards:    KeyError if the scene has no arm. Inverse kinematics uses the second state, so
                    it never disturbs the simulation. A position servo with damping lags by
                    damping / gain seconds; _lead_s holds that time and cancels the lag.
        """
        self._model, self._data, self._p = model, data, sim.grasp
        self._gripper, self._dt = sim.gripper, sim.grasp.control_dt_s
        self._kin = mujoco.MjData(model)
        joints = [model.joint(name) for name in ARM_JOINTS]
        self._qpos = np.array([j.qposadr[0] for j in joints])
        self._dofs = np.array([j.dofadr[0] for j in joints])
        self._arm = np.array([model.actuator(name).id for name in ARM_ACTUATORS])
        names = [f"{HAND}finger_{i}" for i in range(sim.gripper.fingers)]
        self._finger_qpos = np.array([model.joint(name).qposadr[0] for name in names])
        self._fingers = np.array([model.actuator(name).id for name in names])
        self._finger_bodies = np.array([model.body(name).id for name in names])
        self._tool = model.site(TOOL_SITE).id
        gain = model.actuator_gainprm[self._arm, 0]
        self._lead_s = -model.actuator_biasprm[self._arm, 2] / gain
        self._limits = model.actuator_ctrlrange[self._arm]
        self._q = np.zeros(len(joints))
        self._position, self._yaw, self._radius = np.zeros(3), 0.0, sim.gripper.max_radius_m
        self._force, self._torque = np.zeros(3), np.zeros(3)
        self.check_motion_allowed: Callable[[], None] | None = None

    @property
    def yaw_rad(self) -> float:
        """
        Purpose:    Lets planners start from the current hand angle.
        Input:      None.
        Output:     Commanded yaw about the world z axis, rad.
        Complexity: O(1) time and memory.
        Hazards:    The measured angle can lag behind it.
        """
        return self._yaw

    def _pose_error(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Purpose:    Distance of the hand from its reference pose, and how joints change it.
        Input:      q (6,) joint angles, rad.
        Output:     error (6,): metres then radians, world frame. Jacobian (6, 6).
        Complexity: O(bodies) time.
        Hazards:    Overwrites the scratch state.
        """
        kin, model = self._kin, self._model
        kin.qpos[self._qpos] = q
        mujoco.mj_kinematics(model, kin)
        mujoco.mj_comPos(model, kin)
        move, turn = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, kin, move, turn, self._tool)
        rotation = tool_rotation(self._yaw) @ kin.site_xmat[self._tool].reshape(3, 3).T
        quat, angle = np.zeros(4), np.zeros(3)
        mujoco.mju_mat2Quat(quat, rotation.flatten())
        mujoco.mju_quat2Vel(angle, quat, 1.0)
        error = np.concatenate([self._position - kin.site_xpos[self._tool], angle])
        return error, np.vstack([move, turn])[:, self._dofs]

    def _joint_step(self, jacobian: np.ndarray, twist: np.ndarray) -> np.ndarray:
        """
        Purpose:    Damped least squares: stays calm where the arm is almost stretched out.
        Input:      jacobian (6, 6). twist (6,), wanted hand motion.
        Output:     (6,) joint motion.
        Complexity: O(1) time and memory.
        Hazards:    Damping leaves a small error, which the next steps remove.
        """
        square = jacobian @ jacobian.T + self._p.ik_damping**2 * np.eye(len(twist))
        return jacobian.T @ np.linalg.solve(square, twist)

    def folds_into_itself(self, q: np.ndarray) -> bool:
        """
        Purpose:    Finds postures in which the long hand would stick in the arm's own links.
        Input:      q (6,) joint angles, rad.
        Output:     True if a part of arm or hand touches another part of them.
        Complexity: One kinematics and collision pass.
        Hazards:    Overwrites the scratch state. Checked with the hand fully open.
        """
        kin, model = self._kin, self._model
        kin.qpos[self._qpos] = q
        kin.qpos[self._finger_qpos] = self._gripper.max_radius_m
        mujoco.mj_kinematics(model, kin)
        mujoco.mj_comPos(model, kin)
        mujoco.mj_collision(model, kin)
        roots = model.body_rootid[model.geom_bodyid[kin.contact.geom]]
        arm = model.body_rootid[model.site_bodyid[self._tool]]
        return bool((roots == arm).all(axis=1).any())

    def solve_ik(self, position_m: Vec3, yaw_rad: float) -> np.ndarray:
        """
        Purpose:    Joint angles for a hand pose, for the start pose and the reach test.
        Input:      position_m of the tool point, world frame. yaw_rad.
        Output:     (6,) joint angles, rad, elbow up.
        Complexity: O(seeds * iterations) time.
        Hazards:    ValueError if the pose is out of reach, or only reachable with the hand stuck
                    in the arm. Moves the reference pose. The last joint only turns the hand, so
                    it does not count when the posture closest to the seed is picked.
        """
        self._position, self._yaw = np.array(position_m, dtype=float), yaw_rad
        found = []
        for pan in PAN_SEEDS:
            seed = SEED.copy()
            seed[0] = pan
            q = seed.copy()
            for _ in range(IK_ITERATIONS):
                error, jacobian = self._pose_error(q)
                if np.linalg.norm(error) < IK_TOLERANCE:
                    if q[2] > 0 and not self.folds_into_itself(q):
                        found.append((float(np.abs(q - seed)[:-1].max()), tuple(q)))
                    break
                step = self._joint_step(jacobian, error)
                largest = np.abs(step).max()
                q += step * min(1.0, IK_MAX_STEP_RAD / largest)
        # CONTRACT
        if not found:
            raise ValueError(f"the arm cannot reach {tuple(position_m)}")
        return np.array(min(found)[1])

    def reset(self, position_m: Vec3, yaw_rad: float = 0.0) -> None:
        """
        Purpose:    Puts arm and open hand at the start pose without moving through the scene.
        Input:      position_m of the tool point, world frame. yaw_rad.
        Output:     None. Changes data.qpos and data.ctrl.
        Complexity: As solve_ik().
        Hazards:    ValueError if out of reach. Use it only before an episode starts.
        """
        self._q = self.solve_ik(position_m, yaw_rad)
        self._radius = self._gripper.max_radius_m
        self._data.qpos[self._qpos] = self._q
        self._data.qpos[self._finger_qpos] = self._radius
        self._data.ctrl[self._arm] = self._q
        self._data.ctrl[self._fingers] = self._radius
        mujoco.mj_forward(self._model, self._data)
        self._force, self._torque = self._wrist()

    def _wrist(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Purpose:    Raw wrist reading, the input of the force filter.
        Input:      None.
        Output:     Force in N and torque in N m, both (3,), sensor frame.
        Complexity: O(1) time and memory.
        Hazards:    Copied, because MuJoCo overwrites its sensor memory in the next step.
        """
        data = self._data
        return data.sensor(FORCE_SENSOR).data.copy(), data.sensor(TORQUE_SENSOR).data.copy()

    def sense(self) -> Sensed:
        """
        Purpose:    One reading of the robot's own sensors per control step.
        Input:      None.
        Output:     Sensed.
        Complexity: O(1) time and memory.
        Hazards:    Call it exactly once per control step, because it advances the force filter.
        """
        data = self._data
        share = self._dt / (self._dt + self._p.force_filter_s)
        force, torque = self._wrist()
        self._force += share * (force - self._force)
        self._torque += share * (torque - self._torque)
        return Sensed(
            reference_m=self._position.copy(),
            position_m=data.site_xpos[self._tool].copy(),
            yaw_rad=self._yaw,
            finger_radius_m=data.qpos[self._finger_qpos].copy(),
            finger_force_N=-data.actuator_force[self._fingers],
            finger_direction=data.xmat[self._finger_bodies][:, [0, 3]].copy(),
            wrist_force_N=self._force.copy(),
            wrist_torque_N_m=self._torque.copy(),
        )

    def apply(self, command: Command, sensed: Sensed) -> None:
        """
        Purpose:    Moves the servo targets by one control step.
        Input:      command. sensed, reading of this control step.
        Output:     None. Writes data.ctrl.
        Complexity: O(bodies) time for one kinematics pass.
        Hazards:    Fails loudly on NaN. HaltedError after an emergency halt. Speed limits are the
                    controller's job, not checked here. The pose error already contains this
                    step's motion, so only the rest is corrected.
        """
        p, dt = self._p, self._dt
        # NEGATIVE SPACE
        if self.check_motion_allowed is not None:
            self.check_motion_allowed()
        assert np.isfinite(command.velocity_m_per_s).all(), "hand velocity is not finite"
        self._position += command.velocity_m_per_s * dt
        turn = np.clip(
            (command.yaw_goal_rad - self._yaw) / dt, -p.yaw_speed_rad_per_s, p.yaw_speed_rad_per_s
        )
        self._yaw += turn * dt
        error, jacobian = self._pose_error(self._q)
        twist = np.concatenate([command.velocity_m_per_s, [0.0, 0.0, turn]])
        rest = error - twist * dt
        joint_speed = self._joint_step(jacobian, twist + p.ik_gain_per_s * rest)
        self._q += joint_speed * dt
        target = self._q + self._lead_s * joint_speed
        self._data.ctrl[self._arm] = np.clip(target, self._limits[:, 0], self._limits[:, 1])
        if command.grip_N is not None:
            speed = (sensed.finger_force_N.mean() - command.grip_N) / p.grip_damping_N_s_per_m
        else:
            speed = (command.radius_m - self._radius) / dt
        speed = np.clip(speed, -p.finger_speed_m_per_s, p.finger_speed_m_per_s)
        self._radius = float(
            np.clip(
                self._radius + speed * dt, self._gripper.min_radius_m, self._gripper.max_radius_m
            )
        )
        self._data.ctrl[self._fingers] = self._radius

    def halt(self) -> None:
        """
        Purpose:    Emergency stop: the arm holds the pose it has now, the fingers keep theirs.
        Input:      None.
        Output:     None. Writes data.ctrl.
        Complexity: O(1) time and memory.
        Hazards:    The arm still needs a moment to lose its speed.
        """
        self._q = self._data.qpos[self._qpos].copy()
        self._position = self._data.site_xpos[self._tool].copy()
        self._data.ctrl[self._arm] = self._q
