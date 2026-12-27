"""
lift_rig.py
What:  Test bench for the lift without an arm: table, packed bag and a simple moving handle.
Core:  packed_items
Shell: load_rig_params, build_rig_scene, NoJudge, LiftRig (owns one running simulation)
Names: body CARRIAGE stands in for the arm.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import yaml

from packing.control.lift import LiftController, LiftParams
from packing.judge import PhysicsJudge
from packing.schema import (
    Item,
    ItemClass,
    Limits,
    MonitorResult,
    Params,
    PlacedItem,
    Source,
    Status,
    TargetPose,
    Vec3,
)
from packing.sim.bag import (
    HANDLE,
    PANELS,
    BagParams,
    add_bag,
    add_handle_weld,
    bag_weight,
    grasp_handle,
)
from packing.sim.lift_runner import LiftResult, run_lift
from packing.sim.params import SimParams
from packing.sim.scene import Scene, build_scene
from packing.sim.world import World

CARRIAGE = "carriage"
AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


# TYPED
@dataclass(frozen=True)
class RigParams:
    """The lift_rig block of params.yaml."""

    carriage_mass_kg: float
    position_gain_N_per_m: float  # noqa: N815
    damping_ratio: float
    settle_s: float
    squeeze_rise_m: float
    squeeze_speed_rad_per_s: float
    layout: tuple[tuple[ItemClass, TargetPose], ...]

    def __post_init__(self) -> None:
        """
        Purpose:    Stops a bad lift_rig block before a scene is built.
        Input:      None.
        Output:     None.
        Complexity: O(1) time and memory.
        Hazards:    ValueError on a value out of range. Only settle_s and squeeze_rise_m may be
                    zero. The layout is not checked.
        """
        # CONTRACT
        positive = (
            self.carriage_mass_kg,
            self.position_gain_N_per_m,
            self.damping_ratio,
            self.squeeze_speed_rad_per_s,
        )
        if min(positive) <= 0 or min(self.settle_s, self.squeeze_rise_m) < 0:
            raise ValueError("rig numbers must be positive")


def load_rig_params(path: str | Path) -> RigParams:
    """
    Purpose:    Reads the numbers of the test bench.
    Input:      path to params.yaml.
    Output:     RigParams, validated.
    Complexity: O(file size) time and memory.
    Hazards:    KeyError or TypeError on missing or unknown keys, ValueError on bad values.
    """
    raw = dict(yaml.safe_load(Path(path).read_text(encoding="utf-8"))["tunable"]["lift_rig"])
    Source(raw.pop("source"))
    layout = tuple((ItemClass(cls), TargetPose(*xyz)) for cls, *xyz in raw.pop("layout"))
    return RigParams(layout=layout, **raw)


def packed_items(params: Params, rig: RigParams) -> tuple[PlacedItem, ...]:
    """
    Purpose:    Turns the layout of params.yaml into a packed bag.
    Input:      params, for the item profiles. rig, for the layout.
    Output:     Placed items with ids such as loose_egg_01.
    Complexity: O(n^2) time, O(n) memory for n items.
    Hazards:    Does not check for collisions.
    """
    placed: list[PlacedItem] = []
    for cls, pose in rig.layout:
        number = 1 + sum(p.item.profile.cls is cls for p in placed)
        placed.append(PlacedItem(Item(f"{cls}_{number:02d}", params.profiles[cls]), pose))
    return tuple(placed)


def _add_carriage(
    spec: mujoco.MjSpec, rig: RigParams, position: np.ndarray, bag: BagParams
) -> None:
    """
    Purpose:    Stand-in for the arm: a small body that three position actuators move.
    Input:      spec to edit. rig. position, (3,) start in the world, m. bag, for the drawn size.
    Output:     None.
    Complexity: O(1) time and memory.
    Hazards:    Actuator targets are relative to the start position. The body is drawn inside the
                handle and touches nothing.
    """
    carriage = spec.worldbody.add_body(name=CARRIAGE, pos=position, gravcomp=1)
    carriage.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=np.array(bag.handle_half_extents_m) / 2,
        mass=rig.carriage_mass_kg,
        contype=0,
        conaffinity=0,
    )
    for name, axis in AXES.items():
        joint = f"carriage_{name}"
        carriage.add_joint(name=joint, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=axis)
        servo = spec.add_actuator(name=joint, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        servo.set_to_position(kp=rig.position_gain_N_per_m, dampratio=rig.damping_ratio)


def build_rig_scene(
    params: Params, sim: SimParams, bag: BagParams, rig: RigParams, placed: Sequence[PlacedItem]
) -> Scene:
    """
    Purpose:    Smallest scene that shows how the bag loads its items during a lift.
    Input:      params, for gravity. sim, for the same physics as the full scene. bag. rig.
                placed items in the bag frame.
    Output:     Scene; the bag stands on the table at the world origin.
    Complexity: O(n) time and memory for n items.
    Hazards:    ValueError from the compiler on duplicate item ids.
    """

    def add(spec: mujoco.MjSpec) -> None:
        """
        Purpose:    Adds the bag and the carriage with its open grip.
        Input:      spec to edit.
        Output:     None.
        Complexity: O(1) time and memory.
        Hazards:    As add_bag().
        """
        add_bag(spec, bag)
        _add_carriage(spec, rig, np.array(spec.body(HANDLE).pos), bag)
        add_handle_weld(spec, CARRIAGE)

    return build_scene(params, sim, (), placed, add_bag=add, with_arm=False)


class NoJudge:
    """Stands in for PhysicsJudge when only the physics matters: nothing ever breaks."""

    def start_episode(self, items: Sequence[Item], true_limits: Mapping[str, Limits]) -> None:
        """
        Purpose:    Same call as PhysicsJudge.start_episode().
        Input:      items, true_limits; both are ignored.
        Output:     None.
        Complexity: O(1) time and memory.
        Hazards:    None.
        """

    def step_monitor(self, *_: object) -> MonitorResult:
        """
        Purpose:    Same call as PhysicsJudge.step_monitor().
        Input:      Ignored.
        Output:     MonitorResult that is always OK.
        Complexity: O(1) time and memory.
        Hazards:    Never use it for a result that is reported.
        """
        return MonitorResult(Status.OK, {})


class LiftRig:
    """One simulated lift: settle(), then lift()."""

    def __init__(
        self,
        params: Params,
        sim: SimParams,
        bag: BagParams,
        rig: RigParams,
        placed: Sequence[PlacedItem],
        judge: PhysicsJudge | None = None,
        true_limits: Mapping[str, Limits] | None = None,
    ) -> None:
        """
        Purpose:    Builds the scene and connects the safety monitor.
        Input:      params, sim, bag, rig. placed items. judge, None turns the monitor off.
                    true_limits by item_id, from sample_true_limits(); needed with a judge.
        Output:     None.
        Complexity: O(n) time and memory for n items.
        Hazards:    ValueError if a judge comes without true limits.
        """
        # CONTRACT
        if judge is not None and true_limits is None:
            raise ValueError("a judge needs the true limits of this episode")
        self._params, self._sim, self._bag, self._rig = params, sim, bag, rig
        self._items = [p.item for p in placed]
        self._judge, self._true_limits = judge or NoJudge(), true_limits or {}
        self.world = World(build_rig_scene(params, sim, bag, rig, placed), self._judge)
        self.model, self.data = self.world.model, self.world.data
        self._home = self.model.body(CARRIAGE).pos.copy()

    def settle(self) -> None:
        """
        Purpose:    Lets the items come to rest, then restarts the monitor and grips the handle.
        Input:      None.
        Output:     None.
        Complexity: O(settle_s / timestep) physics steps.
        Hazards:    Verdicts during settling are dropped; GraspExecutor judges real placements.
                    The handle may sink a little into its post, so the carriage meets it where
                    it is.
        """
        self._judge.start_episode(self._items, self._true_limits)
        for _ in range(round(self._rig.settle_s / self.model.opt.timestep)):
            self.world.step()
        self._judge.start_episode(self._items, self._true_limits)
        self.move_handle(tuple(self.data.body(HANDLE).xpos.tolist()))
        grasp_handle(self.model, self.data)

    def move_handle(self, target_m: Vec3) -> None:
        """
        Purpose:    Sends a new handle position to the stand-in for the arm.
        Input:      target_m, world frame.
        Output:     None. Changes data.ctrl.
        Complexity: O(1) time and memory.
        Hazards:    None.
        """
        self.data.ctrl[:] = np.array(target_m) - self._home

    def squeeze(self, torque_Nm: float) -> None:  # noqa: N803
        """
        Purpose:    Forced cinch for tests: pulls all four panels inwards like a slow drawstring.
        Input:      torque_Nm on each panel hinge, inwards; 0 lets go.
        Output:     None. Changes data.qfrc_applied and the damping of the hinges.
        Complexity: O(1) time and memory.
        Hazards:    Stays on until it is changed. The torque alone would whip the light panels
                    into the items; the damping holds them at squeeze_speed_rad_per_s.
        """
        # CONTRACT
        if not (math.isfinite(torque_Nm) and torque_Nm >= 0):
            raise ValueError("the squeeze torque must be finite and not negative")
        damping = max(
            self._bag.hinge_damping_N_m_s_per_rad, torque_Nm / self._rig.squeeze_speed_rad_per_s
        )
        for name in PANELS:
            hinge = f"{name}_hinge"
            self.data.joint(hinge).qfrc_applied[:] = torque_Nm
            self.model.dof_damping[self.model.joint(hinge).dofadr] = damping

    def lift(self, lift: LiftParams, squeeze_Nm: float = 0.0) -> LiftResult:  # noqa: N803
        """
        Purpose:    Runs the whole lift, from the parked handle to the final phase.
        Input:      lift parameters. squeeze_Nm, forced cinch once the bag has risen by
                    squeeze_rise_m; 0 means none.
        Output:     LiftResult.
        Complexity: O(simulated time) physics steps.
        Hazards:    Call settle() first, or the handle is not held.
        """
        park = tuple(self.data.body(HANDLE).xpos.tolist())
        taut = np.array(self.world.frame.bag_pose.position_m) + np.array(self._bag.handle_taut_m)
        masses = [item.profile.mass_kg for item in self._items]
        weight = bag_weight(self._bag, masses, self._params.gravity_m_per_s2)
        controller = LiftController(lift, park, tuple(taut.tolist()), weight)
        window_s = self._params.monitor.window_s
        start_m = self.world.frame.bag_pose.position_m[2]

        def move(target_m: Vec3) -> None:
            """
            Purpose:    move_handle(), and starts the forced cinch when it is due.
            Input:      target_m, world frame.
            Output:     None.
            Complexity: O(1) time and memory.
            Hazards:    The cinch stays on after the lift.
            """
            rise = self.world.frame.bag_pose.position_m[2] - start_m
            if squeeze_Nm and rise > self._rig.squeeze_rise_m:
                self.squeeze(squeeze_Nm)
            self.move_handle(target_m)

        return run_lift(self.world, controller, lift, self._sim, move, window_s)
