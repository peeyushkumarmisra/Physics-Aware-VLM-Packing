"""
test_bag.py
What:  Checks the bag proxy: geometry, strap slack, weight on the handle and the cinch.
"""

import math
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from packing.schema import load_params
from packing.sim.bag import PANELS, bag_weight, load_bag_params, strap_ids, strap_length
from packing.sim.lift_rig import LiftRig, load_rig_params
from packing.sim.params import load_sim_params

PATH = Path(__file__).parents[1] / "params.yaml"
PARAMS = load_params(PATH)
BAG = load_bag_params(PATH)
RIG = load_rig_params(PATH)
SIM = load_sim_params(PATH)


@pytest.fixture
def empty_rig() -> LiftRig:
    rig = LiftRig(PARAMS, SIM, BAG, RIG, placed=())
    rig.settle()
    return rig


def test_every_strap_is_slack_on_the_way_to_the_taut_pose():
    park, taut = np.array(BAG.handle_park_m), np.array(BAG.handle_taut_m)
    for part in np.linspace(0, 1, 20, endpoint=False):
        handle = park + part * (taut - park)
        for _, side, sign in strap_ids():
            assert strap_length(BAG, side, sign, handle) < strap_length(BAG, side, sign)


def test_taut_parked_strap_is_refused():
    with pytest.raises(ValueError, match="taut"):
        replace(BAG, handle_park_m=(1.0, 0.0, 0.3))


def test_weight_counts_bag_and_items():
    own = BAG.floor_mass_kg + len(PANELS) * BAG.panel_mass_kg + BAG.handle_mass_kg
    assert bag_weight(BAG, [1.0], 10.0) == pytest.approx((own + 1.0) * 10.0)


def test_empty_bag_stands_still_on_the_table(empty_rig):
    pose = empty_rig.data.body("bag")
    assert pose.xpos == pytest.approx([0.0, 0.0, BAG.panel_thickness_m], abs=1e-3)
    assert pose.xmat[-1] == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("panel", PANELS)
def test_positive_hinge_angle_tilts_the_rim_inwards(empty_rig, panel):
    model, data = empty_rig.model, empty_rig.data
    rim = f"{panel.replace('panel', 'strap')}_p_rim"
    before = np.linalg.norm(data.site(rim).xpos[:2] - data.body("bag").xpos[:2])
    data.joint(f"{panel}_hinge").qpos[0] += BAG.max_tilt_in_rad / 2
    mujoco.mj_forward(model, data)
    after = np.linalg.norm(data.site(rim).xpos[:2] - data.body("bag").xpos[:2])
    assert after < before


def test_joint_range_is_in_radians(empty_rig):
    limits = empty_rig.model.joint(f"{PANELS[0]}_hinge").range
    assert limits == pytest.approx([-BAG.max_tilt_out_rad, BAG.max_tilt_in_rad])


def test_squeeze_closes_the_mouth(empty_rig):
    torque = 3 * BAG.hinge_stiffness_N_m_per_rad * BAG.max_tilt_in_rad
    empty_rig.squeeze(torque)
    # long enough for the slow drawstring to cross the whole range
    closing_s = BAG.max_tilt_in_rad / RIG.squeeze_speed_rad_per_s
    for _ in range(math.ceil(closing_s / SIM.solver.timestep_s)):
        mujoco.mj_step(empty_rig.model, empty_rig.data)
    angles = [empty_rig.data.joint(f"{p}_hinge").qpos[0] for p in PANELS]
    assert min(angles) > BAG.max_tilt_in_rad / 2
