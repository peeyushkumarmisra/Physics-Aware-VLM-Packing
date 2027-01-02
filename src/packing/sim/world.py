"""
world.py
What:  One running simulation: every physics step is read and judged, none is skipped.
Core:  none
Shell: World.step, World.staged_item, check_solver
"""

from collections.abc import Callable

import mujoco

from packing.halt import EmergencyHalt, Phase
from packing.judge import PhysicsJudge
from packing.schema import MonitorResult, StagedItem
from packing.shapes import lean_of
from packing.sim.scene import Scene
from packing.sim.sensors import SensorAdapter, SensorFrame

BLOWUP_WARNINGS = (
    mujoco.mjtWarning.mjWARN_BADQPOS,
    mujoco.mjtWarning.mjWARN_BADQVEL,
    mujoco.mjtWarning.mjWARN_BADQACC,
)


def check_solver(data: mujoco.MjData) -> None:
    """
    Purpose:    MuJoCo resets itself after a blow-up, which could look like a calm scene.
    Input:      data after mj_step.
    Output:     None.
    Complexity: O(1) time and memory.
    Hazards:    RuntimeError if positions, velocities or accelerations became unusable.
    """
    # NEGATIVE SPACE
    for warning in BLOWUP_WARNINGS:
        if data.warning[int(warning)].number > 0:
            raise RuntimeError(f"solver blew up at {data.time:.3f} s: {warning.name}")


class World:
    """
    Scene, its state and the judge that watches it.
    halt, phase: set by the owner of the arm. Without a halt nothing is stopped or reported.
    on_step: called after every physics step, for example to refresh a viewer.
    """

    def __init__(self, scene: Scene, judge: PhysicsJudge) -> None:
        """
        Purpose:    Starts the simulation state and takes the first sensor reading.
        Input:      scene. judge that checks every step.
        Output:     None.
        Complexity: O(model) time and memory.
        Hazards:    Does not start an episode of the judge; the caller must do that before step().
        """
        self.scene, self.model, self.judge = scene, scene.model, judge
        self.data = mujoco.MjData(scene.model)
        self._sensors = SensorAdapter(scene)
        mujoco.mj_forward(self.model, self.data)
        self.frame: SensorFrame = self._sensors.read(self.data)
        self.halt: EmergencyHalt | None = None
        self.phase = Phase.GRASP
        self.on_step: Callable[[], None] | None = None

    def step(self) -> MonitorResult:
        """
        Purpose:    One physics step with its safety check.
        Input:      None. Controllers write data.ctrl before.
        Output:     MonitorResult of this step. The raw reading stays in self.frame. On a rupture
                    the arm is already stopped when this returns.
        Complexity: One MuJoCo step plus O(contacts + items).
        Hazards:    RuntimeError on a solver blow-up or if the judge has no episode.
        """
        mujoco.mj_step(self.model, self.data)
        check_solver(self.data)
        self.frame = self._sensors.read(self.data)
        if self.on_step is not None:
            self.on_step()
        result = self.judge.step_monitor(
            self.frame.contacts,
            self.frame.poses,
            self.frame.velocities,
            self.model.opt.timestep,
            self.frame.bag_pose,
            self.frame.bag_velocity,
        )
        if self.halt is not None:
            self.halt.update(result, self.phase)
        return result

    def staged_item(self, item_id: str) -> StagedItem:
        """
        Purpose:    Pose source behind StagingView, which refuses everything but staged items.
        Input:      item_id.
        Output:     StagedItem at its true world pose, with the tilt it really has.
        Complexity: O(1) time and memory.
        Hazards:    Reads any item, also one in the bag. Give planners and control the view.
        """
        pose = self.frame.poses[item_id]
        return StagedItem(self.scene.items[item_id], pose.position_m, *lean_of(pose.rotation))
