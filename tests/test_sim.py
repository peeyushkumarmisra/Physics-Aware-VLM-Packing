"""
test_sim.py
What:  Checks the MuJoCo side: resting loads, contact sources, reach, and one pick per class.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from packing.judge import PhysicsJudge
from packing.schema import (
    ContactSource,
    Item,
    PackStep,
    PlacedItem,
    StagedItem,
    Status,
    TargetPose,
    load_params,
    sample_true_limits,
)
from packing.shapes import rotation
from packing.sim.executor import make_executor
from packing.sim.params import load_sim_params
from packing.sim.scene import build_scene, item_solref, staging_layout
from packing.sim.sensors import split_wrench
from packing.sim.world import World
from packing.staging import observe

PATH = Path(__file__).parents[1] / "params.yaml"
PARAMS, SIM = load_params(PATH), load_sim_params(PATH)
SPACING_M, PLACE_TOLERANCE_M = 0.15, 0.02


def item(cls, number=1):
    return Item(f"{cls}_{number:02d}", PARAMS.profiles[cls])


def judge_for(items):
    judge = PhysicsJudge(PARAMS)
    judge.start_episode(items, sample_true_limits(items, 0.0, np.random.default_rng(0)))
    return judge


def settle(placed, seconds=1.0):
    scene = build_scene(PARAMS, SIM, (), placed, with_arm=False)
    world = World(scene, judge_for([p.item for p in placed]))
    results = [world.step() for _ in range(round(seconds / SIM.solver.timestep_s))]
    return world, results


def test_split_wrench():
    assert split_wrench(np.array([5.0, 3.0, 4.0, 0, 0, 0])) == (5.0, 5.0)
    assert split_wrench(np.array([-1.0, 0, 0, 0, 0, 0]))[0] == 0.0
    with pytest.raises(AssertionError, match="finite"):
        split_wrench(np.full(6, np.nan))


@pytest.mark.parametrize("cls", list(PARAMS.profiles))
def test_contact_is_never_faster_than_the_solver_allows(cls):
    time_constant, _ = item_solref(PARAMS.profiles[cls], SIM.solver)
    assert time_constant >= 2 * SIM.solver.timestep_s


@pytest.mark.parametrize("cls", list(PARAMS.profiles))
def test_resting_item_weighs_m_g_and_stays_calm(cls):
    thing = item(cls)
    half = thing.profile.half_extents_m[2]
    world, results = settle([PlacedItem(thing, TargetPose(0, 0, half))])
    contacts = world.frame.contacts[thing.item_id]
    weight = thing.profile.mass_kg * PARAMS.gravity_m_per_s2
    assert sum(c.normal_force_N for c in contacts) == pytest.approx(weight, rel=0.05)
    assert {c.source for c in contacts} == {ContactSource.CONTAINER}
    assert all(r.status is Status.OK for r in results)


def test_scene_and_world_keep_yaw_and_tilt():
    can, egg, yaw, tilt = item("coke_can"), item("loose_egg"), 0.6, 0.5
    staged = [StagedItem(can, (0.5, -0.35, 0.1), yaw, tilt)]
    packed = [PlacedItem(egg, TargetPose(0, 0, 0.1, yaw, tilt))]
    scene = build_scene(PARAMS, SIM, staged, packed, with_arm=False)
    world = World(scene, judge_for([can, egg]))
    for thing in (can, egg):
        turn = world.frame.poses[thing.item_id].rotation
        np.testing.assert_allclose(turn, rotation(yaw, tilt), atol=1e-9)
        seen = world.staged_item(thing.item_id)
        assert (seen.yaw_rad, seen.tilt_rad) == pytest.approx((yaw, tilt))


def test_stacked_items_see_each_other():
    can, roll = item("coke_can"), item("tissue_roll")
    low, high = (i.profile.half_extents_m[2] for i in (roll, can))
    placed = [
        PlacedItem(roll, TargetPose(0, 0, low)),
        PlacedItem(can, TargetPose(0, 0, 2 * low + high)),
    ]
    world, _ = settle(placed)
    for thing in (can, roll):
        sources = {c.source for c in world.frame.contacts[thing.item_id]}
        assert ContactSource.NEIGHBOR_ITEM in sources


def test_arm_reaches_the_whole_staging_area_and_the_bag():
    things = [item("coke_can")]
    staged = staging_layout(things, PARAMS.staging_area, SPACING_M)
    robot = make_executor(PARAMS, staged, judge_for(things), visuals=False).robot
    area, grasp, size = PARAMS.staging_area, SIM.grasp, PARAMS.bag_size_m
    radius = min(p.half_extents_m[0] for p in PARAMS.profiles.values())
    points = [
        (
            area.center_m[0] + sx * (area.size_m[0] / 2 - radius),
            area.center_m[1] + sy * (area.size_m[1] / 2 - radius),
            z,
        )
        for sx in (-1, 0, 1)
        for sy in (-1, 0, 1)
        for z in (radius, grasp.hover_height_m)
    ]
    points += [
        (sx * (size[0] / 2 - radius), sy * (size[1] / 2 - radius), z)
        for sx in (-1, 1)
        for sy in (-1, 1)
        for z in (radius, grasp.travel_height_m)
    ]
    start = (area.center_m[0], grasp.gate_y_m, grasp.travel_height_m)
    for point in (start, *points):
        posture = robot.solve_ik(point, 0.0)
        assert np.isfinite(posture).all()
        assert not robot.folds_into_itself(posture)
    with pytest.raises(ValueError, match="reach"):
        robot.solve_ik((3.0, 0.0, 0.5), 0.0)


@pytest.mark.parametrize("cls", list(PARAMS.profiles))
def test_scripted_grasp_places_every_class_despite_position_noise(cls):
    thing, rng = item(cls), np.random.default_rng(1)
    staged = staging_layout([thing], PARAMS.staging_area, SPACING_M)
    executor = make_executor(PARAMS, staged, judge_for([thing]), visuals=False)
    seen = observe(staged, PARAMS.staging, PARAMS.profiles, rng)[0]
    target = TargetPose(0.0, 0.0, thing.profile.half_extents_m[2])
    speed = PARAMS.planning.approach_speeds_m_per_s[0]
    outcome = executor.execute(PackStep(seen.item, seen, target, speed))
    assert not outcome.faults
    assert outcome.completed
    final = executor.world.frame.poses[thing.item_id].position_m
    assert math.dist(final, (target.x, target.y, target.z)) < PLACE_TOLERANCE_M


def test_missed_grasp_is_reported_not_hidden():
    thing = item("onion")
    staged = staging_layout([thing], PARAMS.staging_area, SPACING_M)
    executor = make_executor(PARAMS, staged, judge_for([thing]), visuals=False)
    x, y, z = staged[0].position_m
    wrong = type(staged[0])(thing, (x + 0.2, y - 0.1, z))
    target = TargetPose(0.0, 0.0, z)
    outcome = executor.execute(PackStep(thing, wrong, target, 0.1))
    assert not outcome.completed
    assert outcome.status is not Status.RUPTURE
