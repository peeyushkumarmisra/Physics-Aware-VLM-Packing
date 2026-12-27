"""
world.py
What:  One running simulation: every physics step is read and judged, none is skipped.
Core:  none
Shell: World.step, check_solver
"""

from collections.abc import Callable

import mujoco

from packing.judge import PhysicsJudge
from packing.schema import MonitorResult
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
    """Scene, its state and the judge that watches it."""

    def __init__(self, scene: Scene, judge: PhysicsJudge) -> None:
        self.scene, self.model, self.judge = scene, scene.model, judge
        self.data = mujoco.MjData(scene.model)
        self._sensors = SensorAdapter(scene)
        mujoco.mj_forward(self.model, self.data)
        self.frame: SensorFrame = self._sensors.read(self.data)
        # called after every physics step, for example to refresh a viewer
        self.on_step: Callable[[], None] | None = None

    def step(self) -> MonitorResult:
        """
        Purpose:    One physics step with its safety check.
        Input:      None. Controllers write data.ctrl before.
        Output:     MonitorResult of this step. The raw reading stays in self.frame.
        Complexity: One MuJoCo step plus O(contacts + items).
        Hazards:    RuntimeError on a solver blow-up or if the judge has no episode.
        """
        mujoco.mj_step(self.model, self.data)
        check_solver(self.data)
        self.frame = self._sensors.read(self.data)
        if self.on_step is not None:
            self.on_step()
        return self.judge.step_monitor(
            self.frame.contacts,
            self.frame.poses,
            self.frame.velocities,
            self.model.opt.timestep,
            self.frame.bag_pose,
            self.frame.bag_velocity,
        )
