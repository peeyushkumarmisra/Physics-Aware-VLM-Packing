"""
test_lift.py
What:  Full lift in MuJoCo: packed bag, moving handle, controller and safety monitor together.
       The last tests replace the moving handle by the real arm model.
"""

import math
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from packing.control.lift import LiftPhase, load_lift_params
from packing.judge import PhysicsJudge
from packing.schema import (
    ItemClass,
    ItemState,
    Metric,
    MonitorResult,
    Status,
    load_params,
    sample_true_limits,
)
from packing.sim.arm_lift import bar_yaw, polybag_adder
from packing.sim.bag import PANELS, bag_weight, handle_force, load_bag_params
from packing.sim.executor import GraspExecutor
from packing.sim.lift_rig import LiftRig, NoJudge, load_rig_params, packed_items
from packing.sim.params import load_sim_params
from packing.sim.scene import build_scene

PATH = Path(__file__).parents[1] / "params.yaml"
PARAMS = load_params(PATH)
SIM = load_sim_params(PATH)
BAG = load_bag_params(PATH)
LIFT = load_lift_params(PATH)
RIG = load_rig_params(PATH)
PLACED = packed_items(PARAMS, RIG)
WEIGHT_N = bag_weight(BAG, [p.item.profile.mass_kg for p in PLACED], PARAMS.gravity_m_per_s2)
SEEDS = range(3)
SQUEEZE_NM = 3.0
TRIGGER_HEIGHT_M = 0.05


def judged_rig(seed: int) -> LiftRig:
    items = [p.item for p in PLACED]
    limits = sample_true_limits(items, PARAMS.limit_spread, np.random.default_rng(seed))
    rig = LiftRig(PARAMS, SIM, BAG, RIG, PLACED, PhysicsJudge(PARAMS), limits)
    rig.settle()
    return rig


def plain_rig() -> LiftRig:
    rig = LiftRig(PARAMS, SIM, BAG, RIG, PLACED)
    rig.settle()
    return rig


def height(rig: LiftRig) -> float:
    return rig.world.frame.bag_pose.position_m[2]


@cache
def plain_lift():
    """
    Purpose:    One lift without a judge, shared by the tests that only look at the physics.
    Input:      None.
    Output:     (LiftRig, LiftResult, whether an item touched a side panel in the air).
    Complexity: One full lift; later calls are free.
    Hazards:    Tests must not change the returned rig.
    """
    rig = plain_rig()
    start, physics_step, touched = height(rig), rig.world.step, []
    panels = {rig.model.geom(f"{name}_geom").id for name in PANELS}
    items = {rig.model.geom(p.item.item_id).id for p in PLACED}

    def step() -> MonitorResult:
        result = physics_step()
        if not touched and height(rig) - start > TRIGGER_HEIGHT_M:
            pairs = (set(pair) for pair in rig.data.contact.geom.tolist())
            touched.extend(pair for pair in pairs if pair & panels and pair & items)
        return result

    rig.world.step = step
    return rig, rig.lift(LIFT), bool(touched)


def test_packed_bag_is_lifted():
    _, result, _ = plain_lift()
    assert result.phase is LiftPhase.LIFTED
    assert result.outcome.completed
    assert result.yields == 0


def test_handle_carries_the_whole_weight():
    rig, _, _ = plain_lift()
    assert -handle_force(rig.model, rig.data)[2] == pytest.approx(WEIGHT_N, rel=0.1)


def test_items_stay_in_the_bag():
    rig, _, _ = plain_lift()
    pose = rig.world.frame.bag_pose
    for placed in PLACED:
        offset = rig.data.body(placed.item.item_id).xpos - np.array(pose.position_m)
        x, y, z = pose.rotation.T @ offset
        assert abs(x) < BAG.size_m[0] / 2
        assert abs(y) < BAG.size_m[1] / 2
        assert 0 < z < BAG.size_m[2]


def test_items_feel_the_side_panels():
    _, _, touched = plain_lift()
    assert touched


def test_warning_makes_the_lift_yield_and_finish():
    rig = plain_rig()
    start, physics_step, warned = height(rig), rig.world.step, []
    egg = PLACED[-1].item.item_id

    def step() -> MonitorResult:
        result = physics_step()
        if warned or height(rig) - start <= TRIGGER_HEIGHT_M:
            return result
        warned.append(egg)
        return MonitorResult(Status.WARNING, {egg: ItemState(Status.WARNING)})

    rig.world.step = step
    result = rig.lift(LIFT)
    assert result.yields == 1
    assert result.outcome.completed
    assert result.outcome.status is Status.WARNING
    assert result.outcome.warned_item_ids == {egg}


@pytest.mark.parametrize("seed", SEEDS)
def test_judged_lift_breaks_nothing_with_random_limits(seed):
    result = judged_rig(seed).lift(LIFT)
    assert result.outcome.status is not Status.RUPTURE, result.outcome.faults
    assert result.phase in {LiftPhase.LIFTED, LiftPhase.LOWERED}


def test_forced_cinch_is_caught():
    rig = judged_rig(seed=0)
    start, physics_step = height(rig), rig.world.step

    def step() -> MonitorResult:
        if height(rig) - start > TRIGGER_HEIGHT_M:
            rig.squeeze(SQUEEZE_NM)
        return physics_step()

    rig.world.step = step
    result = rig.lift(LIFT)
    assert result.outcome.status is not Status.OK
    assert result.yields > 0 or result.phase is LiftPhase.HALTED
    assert Metric.OUT_OF_BOUNDS not in {f.tripped_metric for f in result.outcome.faults}


def test_judge_without_limits_is_refused():
    with pytest.raises(ValueError, match="true limits"):
        LiftRig(PARAMS, SIM, BAG, RIG, PLACED, PhysicsJudge(PARAMS))


def test_bag_that_never_rises_is_not_completed():
    rig = plain_rig()
    # straps without any pull stand for a handle that lost the bag
    rig.model.tendon_stiffness[:] = 0
    assert not rig.lift(replace(LIFT, hold_s=0.0)).outcome.completed


# --- With the arm ---


def arm_executor(**bag_and_lift) -> GraspExecutor:
    # without the egg, which would first have to come to rest
    placed = [p for p in PLACED if p.item.profile.cls is not ItemClass.LOOSE_EGG]
    scene = build_scene(PARAMS, SIM, (), placed, add_bag=polybag_adder(BAG), visuals=False)
    return GraspExecutor(PARAMS, SIM, scene, NoJudge(), packed=placed, **bag_and_lift)


def test_hand_yaw_keeps_the_fingers_off_the_bar_ends():
    fingers = SIM.gripper.fingers
    for current in np.linspace(-math.pi, math.pi, 25):
        yaw = bar_yaw(current, fingers)
        assert abs(yaw - current) <= math.pi / fingers / 2 + 1e-9
        for i in range(fingers):
            # clear of the bar's thin side at the opening the hand uses
            side = abs(math.cos(yaw - 2 * math.pi * i / fingers)) * LIFT.hand_radius_m
            assert side > BAG.handle_half_extents_m[0]


def test_arm_reaches_the_whole_lift():
    robot = arm_executor().robot
    x, y, z = BAG.handle_taut_m
    top = z + BAG.panel_thickness_m + LIFT.max_tension_travel_m + LIFT.lift_height_m
    robot.solve_ik(BAG.handle_park_m, 0.0)
    robot.solve_ik((x, y, top), 0.0)


def test_arm_lifts_the_bag():
    outcome = arm_executor(bag=BAG, lift=LIFT).lift()
    assert outcome.completed
    assert outcome.status is Status.OK


def test_lift_without_polybag_settings_is_refused():
    with pytest.raises(RuntimeError, match="polybag"):
        arm_executor().lift()
