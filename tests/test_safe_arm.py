"""
test_safe_arm.py
What:  The visibility guard and the emergency halt on the real arm model.
"""

from pathlib import Path

import numpy as np
import pytest

from packing.halt import HaltedError, Phase
from packing.schema import (
    ContactSource,
    FaultReport,
    Item,
    ItemClass,
    ItemState,
    Metric,
    MonitorResult,
    PackStep,
    Status,
    TargetPose,
    load_params,
)
from packing.sim.executor import make_executor
from packing.sim.scene import staging_layout
from packing.visibility import HiddenItemError

PARAMS = load_params(Path(__file__).parents[1] / "params.yaml")
TOMATO = Item("tomato_01", PARAMS.profiles[ItemClass.TOMATO])
ONION = Item("onion_01", PARAMS.profiles[ItemClass.ONION])
SPACING_M = 0.15
FAULT = FaultReport(
    TOMATO.item_id, ItemClass.TOMATO, Metric.SHEAR, ContactSource.GRIPPER, 9.0, 8.0, 9.0, 9.0, 0.1
)


class ScriptedJudge:
    """Says OK until the given step, then behaves like a judge after a rupture."""

    def __init__(self, rupture_step=None):
        self.rupture_step, self.steps = rupture_step, 0

    def step_monitor(self, *_):
        self.steps += 1
        if self.rupture_step is None or self.steps < self.rupture_step:
            return MonitorResult(Status.OK, {})
        states = {TOMATO.item_id: ItemState(Status.RUPTURE, Metric.SHEAR)}
        new = (FAULT,) if self.steps == self.rupture_step else ()
        return MonitorResult(Status.RUPTURE, states, new)


def make(judge):
    staged = staging_layout((TOMATO, ONION), PARAMS.staging_area, SPACING_M)
    executor = make_executor(PARAMS, staged, judge, visuals=False)
    pick = executor.view.look(TOMATO.item_id)
    target = TargetPose(0.0, 0.0, TOMATO.profile.half_extents_m[2])
    speed = PARAMS.planning.approach_speeds_m_per_s[0]
    return executor, PackStep(TOMATO, pick, target, speed)


def test_view_shows_the_true_staging_poses():
    executor, step = make(ScriptedJudge())
    seen = executor.view.look_all()
    assert [s.item for s in seen] == [TOMATO, ONION]
    np.testing.assert_allclose(
        step.pick.position_m, executor.world.frame.poses[TOMATO.item_id].position_m
    )


def test_packed_item_can_no_longer_be_seen():
    executor, step = make(ScriptedJudge())
    assert executor.execute(step).completed
    with pytest.raises(HiddenItemError):
        executor.view.look(TOMATO.item_id)
    assert [s.item for s in executor.view.look_all()] == [ONION]
    assert not executor.halt.halted


def test_rupture_stops_the_arm_and_locks_it():
    judge = ScriptedJudge(rupture_step=50)
    executor, step = make(judge)
    run = executor.start(step)
    while not run.finished:
        run.advance(np.zeros(4), PARAMS.monitor.window_s)
    assert judge.steps == judge.rupture_step
    frozen = executor.world.data.ctrl.copy()
    run.settle(PARAMS.monitor.window_s)
    assert judge.steps > judge.rupture_step + 1
    np.testing.assert_array_equal(executor.world.data.ctrl, frozen)
    report = executor.halt.report()
    assert report["phase"] == Phase.GRASP
    assert [f["item_id"] for f in report["faults"]] == [TOMATO.item_id]
    with pytest.raises(HaltedError):
        executor.execute(step)
    np.testing.assert_array_equal(executor.world.data.ctrl, frozen)
