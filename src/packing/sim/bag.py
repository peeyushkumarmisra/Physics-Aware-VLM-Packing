"""
bag.py
What:  Polybag proxy: floor plate, four spring-hinged side panels and a rigid handle on straps.
       Pulling the handle up tightens the straps, which tilt the panels inwards. That is the cinch.
Core:  strap_length, bag_weight
Shell: load_bag_params, add_bag, add_handle_weld (edit a model), grasp_handle, release_handle,
       handle_force (read or change a running simulation)
Frames: body "bag" is the bag frame of schema.py: centre of the bag floor, z up.
Values: SIDES gives the outward direction of each side panel. WELD_* index eq_data of a weld:
        anchor (3), relative position (3), relative quaternion (4), torque scale (1).
"""

import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import yaml

from packing.schema import Source, Vec3
from packing.sim.scene import POLYBAG

BAG = POLYBAG
HANDLE = "bag_handle"
HANDLE_REST = "bag_handle_rest"
HANDLE_WELD = "bag_handle_weld"
SIDES = {"xp": (1.0, 0.0), "xn": (-1.0, 0.0), "yp": (0.0, 1.0), "yn": (0.0, -1.0)}
PANELS = tuple(f"bag_panel_{side}" for side in SIDES)
UP = np.array([0.0, 0.0, 1.0])
WELD_POS = slice(3, 6)
WELD_QUAT = slice(6, 10)
WELD_TORQUE_SCALE = 10


# TYPED
@dataclass(frozen=True)
class BagParams:
    """The polybag block of params.yaml plus the inner bag size."""

    size_m: Vec3
    panel_thickness_m: float
    floor_mass_kg: float
    panel_mass_kg: float
    hinge_stiffness_N_m_per_rad: float  # noqa: N815
    hinge_damping_N_m_s_per_rad: float  # noqa: N815
    max_tilt_in_rad: float
    max_tilt_out_rad: float
    friction: Vec3
    condim: int
    solref: tuple[float, ...]
    solimp: tuple[float, ...]
    strap_offset_m: float
    strap_stiffness_N_per_m: float  # noqa: N815
    strap_damping_N_s_per_m: float  # noqa: N815
    strap_rise_m: float
    handle_half_extents_m: Vec3
    handle_mass_kg: float
    handle_park_m: Vec3

    def __post_init__(self) -> None:
        """
        Purpose:    Stops a bad polybag block before a model is built.
        Input:      None.
        Output:     None.
        Complexity: O(1) time and memory.
        Hazards:    ValueError on a size, mass, strap stiffness, strap rise or tilt that is not
                    positive, and on a strap that is taut in the parked pose: it would drag the
                    bag during packing.
        """
        # CONTRACT
        positive = (
            *self.size_m,
            *self.handle_half_extents_m,
            self.panel_thickness_m,
            self.floor_mass_kg,
            self.panel_mass_kg,
            self.handle_mass_kg,
            self.strap_stiffness_N_per_m,
            self.strap_rise_m,
            self.max_tilt_in_rad,
            self.max_tilt_out_rad,
        )
        if min(positive) <= 0:
            raise ValueError("polybag sizes, masses, strap stiffness and tilts must be positive")
        parked = np.array(self.handle_park_m)
        for _, side, sign in strap_ids():
            if strap_length(self, side, sign, parked) >= strap_length(self, side, sign):
                raise ValueError(f"strap {side} is taut while the handle is parked")

    @property
    def handle_taut_m(self) -> Vec3:
        """
        Purpose:    Height at which the lift starts to load the bag.
        Input:      None.
        Output:     Handle centre in the bag frame, m, at which every strap goes taut.
        Complexity: O(1) time and memory.
        Hazards:    Holds for upright panels only.
        """
        return (0.0, 0.0, self.size_m[2] + self.strap_rise_m)


def load_bag_params(path: str | Path) -> BagParams:
    """
    Purpose:    Reads the bag numbers beside the shared Params of schema.py.
    Input:      path to params.yaml.
    Output:     BagParams, validated.
    Complexity: O(file size) time and memory.
    Hazards:    KeyError or TypeError on missing or unknown keys, ValueError on bad values.
    """
    fixed = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["fixed"]
    raw = {k: tuple(v) if isinstance(v, list) else v for k, v in fixed["polybag"].items()}
    Source(raw.pop("source"))
    return BagParams(size_m=tuple(fixed["bag"]["size_m"]), **raw)


def strap_ids() -> list[tuple[str, str, int]]:
    """
    Purpose:    One place that names the eight straps, two per panel.
    Input:      None.
    Output:     List of (strap name, side, -1 or +1 along the panel edge).
    Complexity: O(1) time and memory.
    Hazards:    None.
    """
    return [
        (f"bag_strap_{side}_{'p' if sign > 0 else 'n'}", side, sign)
        for side in SIDES
        for sign in (-1, 1)
    ]


def _strap_ends(params: BagParams, side: str, sign: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Purpose:    Geometry of one strap: rim of an upright panel to one end of the handle bar.
    Input:      params. side, key of SIDES. sign, -1 or +1.
    Output:     (3,) rim point in the bag frame, m. (3,) handle point in the handle frame, m.
    Complexity: O(1) time and memory.
    Hazards:    KeyError on an unknown side.
    """
    nx, ny = SIDES[side]
    length, width, height = params.size_m
    offset = sign * params.strap_offset_m
    rim = np.array([nx * length / 2 + abs(ny) * offset, ny * width / 2 + abs(nx) * offset, height])
    end = ny if ny else sign
    return rim, np.array([0.0, end * params.handle_half_extents_m[1], 0.0])


def strap_length(
    params: BagParams, side: str, sign: int, handle_m: np.ndarray | None = None
) -> float:
    """
    Purpose:    Distance a strap has to span. At the taut pose this is its rest length.
    Input:      params. side and sign as in strap_ids(). handle_m, (3,) handle centre in the bag
                frame, m; None means the taut pose above the bag.
    Output:     Length in m.
    Complexity: O(1) time and memory.
    Hazards:    Assumes upright panels and a handle that is not rotated.
    """
    centre = np.array(params.handle_taut_m) if handle_m is None else handle_m
    rim, end = _strap_ends(params, side, sign)
    return float(np.linalg.norm(centre + end - rim))


def bag_weight(params: BagParams, item_masses_kg: list[float], gravity_m_per_s2: float) -> float:
    """
    Purpose:    Load the handle should carry; the lift controller compares the real pull to it.
    Input:      params. item_masses_kg of everything packed. gravity_m_per_s2.
    Output:     Weight of bag, handle and items in N.
    Complexity: O(n) time, O(1) memory.
    Hazards:    ValueError if gravity is not positive.
    """
    # CONTRACT
    if gravity_m_per_s2 <= 0:
        raise ValueError("gravity must be positive")
    own = params.floor_mass_kg + len(SIDES) * params.panel_mass_kg + params.handle_mass_kg
    return (own + sum(item_masses_kg)) * gravity_m_per_s2


def add_bag(spec: mujoco.MjSpec, params: BagParams, table_point_m: Vec3 = (0.0, 0.0, 0.0)) -> None:
    """
    Purpose:    Puts the bag into any scene: the lift test rig or the full scene with the arm.
    Input:      spec to edit. params. table_point_m, world point on the table under the bag.
    Output:     None. Adds bodies "bag", four panels, "bag_handle" and "bag_handle_rest",
                and eight strap tendons.
    Complexity: O(1) time and memory.
    Hazards:    The floor plate has a thickness, so the bag frame sits that much above the table.
                Straps do not collide with anything. ValueError if the names exist (on compile).
                A positive hinge angle tilts a panel inwards. Panels do not collide with each
                other, because neighbours overlap at the corners when they tilt inwards.
    """
    length, width, height = params.size_m
    half_t = params.panel_thickness_m / 2
    surface = {
        "friction": params.friction,
        "condim": params.condim,
        "solref": params.solref,
        "solimp": params.solimp,
        "rgba": (0.8, 0.9, 1.0, 0.3),
    }
    box = mujoco.mjtGeom.mjGEOM_BOX
    origin = np.array(table_point_m) + params.panel_thickness_m * UP
    bag = spec.worldbody.add_body(name=BAG, pos=origin)
    bag.add_freejoint(name="bag_free")
    bag.add_geom(
        name="bag_floor",
        type=box,
        size=(length / 2, width / 2, half_t),
        pos=-half_t * UP,
        mass=params.floor_mass_kg,
        **surface,
    )
    to_spec_angle = math.degrees if spec.compiler.degree else float
    for side, panel_name in zip(SIDES, PANELS, strict=True):
        normal = np.array([*SIDES[side], 0.0])
        half = np.where(np.abs(normal) > 0, half_t, np.array(params.size_m) / 2)
        hinge_point = np.abs(normal) * np.array(params.size_m) / 2 * normal
        panel = bag.add_body(name=panel_name, pos=hinge_point)
        panel.add_joint(
            name=f"{panel_name}_hinge",
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=np.cross(normal, UP),
            range=(to_spec_angle(-params.max_tilt_out_rad), to_spec_angle(params.max_tilt_in_rad)),
            limited=mujoco.mjtLimited.mjLIMITED_TRUE,
            stiffness=(params.hinge_stiffness_N_m_per_rad, 0.0, 0.0),
            damping=(params.hinge_damping_N_m_s_per_rad, 0.0, 0.0),
        )
        panel.add_geom(
            name=f"{panel_name}_geom",
            type=box,
            size=half,
            pos=half_t * normal + height / 2 * UP,
            mass=params.panel_mass_kg,
            **surface,
        )
        for strap, strap_side, sign in strap_ids():
            if strap_side == side:
                rim, _ = _strap_ends(params, side, sign)
                panel.add_site(name=f"{strap}_rim", pos=rim - hinge_point)
    for i, first in enumerate(PANELS):
        for second in PANELS[i + 1 :]:
            spec.add_exclude(bodyname1=first, bodyname2=second)
    _add_handle(spec, params, origin, np.array(table_point_m))


def _add_handle(
    spec: mujoco.MjSpec, params: BagParams, origin: np.ndarray, table_point: np.ndarray
) -> None:
    """
    Purpose:    Rigid bar the arm holds, parked on a post beside the bag so the mouth stays free.
    Input:      spec to edit. params. origin, (3,) bag frame in the world, m. table_point, (3,) m.
    Output:     None.
    Complexity: O(1) time and memory.
    Hazards:    The straps need the panel sites, so call it after the panels are added. The post
                is shorter than the bar along y, so both ends of the bar stay reachable. MuJoCo
                treats a spatial tendon with springlength (0, L) as a cable: it only pulls.
    """
    box = mujoco.mjtGeom.mjGEOM_BOX
    half = np.array(params.handle_half_extents_m)
    parked = origin + np.array(params.handle_park_m)
    handle = spec.worldbody.add_body(name=HANDLE, pos=parked)
    handle.add_freejoint(name="bag_handle_free")
    handle.add_geom(name="bag_handle_geom", type=box, size=half, mass=params.handle_mass_kg)
    post_height = parked[2] - half[2] - table_point[2]
    post = spec.worldbody.add_body(
        name=HANDLE_REST, pos=(parked[0], parked[1], table_point[2] + post_height / 2)
    )
    post.add_geom(
        name="bag_handle_rest_geom", type=box, size=(half[0], half[1] / 2, post_height / 2)
    )
    for strap, side, sign in strap_ids():
        _, end = _strap_ends(params, side, sign)
        handle.add_site(name=f"{strap}_handle", pos=end)
        tendon = spec.add_tendon(
            name=strap,
            stiffness=(params.strap_stiffness_N_per_m, 0.0, 0.0),
            damping=(params.strap_damping_N_s_per_m, 0.0, 0.0),
            springlength=(0.0, strap_length(params, side, sign)),
        )
        tendon.wrap_site(f"{strap}_rim")
        tendon.wrap_site(f"{strap}_handle")


def add_handle_weld(spec: mujoco.MjSpec, holder_body: str) -> None:
    """
    Purpose:    Switchable grip between whatever lifts (test rig or wrist) and the handle.
    Input:      spec to edit. holder_body, name of the body that will hold the handle.
    Output:     None. The weld starts switched off; grasp_handle() switches it on.
    Complexity: O(1) time and memory.
    Hazards:    The holder must be body 1 of the weld, or handle_force() has the wrong sign.
    """
    weld = spec.add_equality(
        name=HANDLE_WELD,
        type=mujoco.mjtEq.mjEQ_WELD,
        objtype=mujoco.mjtObj.mjOBJ_BODY,
        name1=holder_body,
        name2=HANDLE,
        active=False,
    )
    data = np.zeros_like(weld.data)
    data[WELD_TORQUE_SCALE] = 1.0
    weld.data = data


def grasp_handle(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """
    Purpose:    Grips the handle exactly where it is now, so closing the grip causes no jump.
    Input:      model and data with an up-to-date forward pass.
    Output:     None. Changes model.eq_data and data.eq_active.
    Complexity: O(1) time and memory.
    Hazards:    Does not check that the holder is close to the handle; the caller must.
    """
    weld = model.equality(HANDLE_WELD).id
    holder, handle = model.eq_obj1id[weld], model.eq_obj2id[weld]
    inverse, relative = np.zeros(4), np.zeros(4)
    mujoco.mju_negQuat(inverse, data.xquat[holder])
    mujoco.mju_mulQuat(relative, inverse, data.xquat[handle])
    rotation = data.xmat[holder].reshape(3, 3)
    model.eq_data[weld, WELD_POS] = rotation.T @ (data.xpos[handle] - data.xpos[holder])
    model.eq_data[weld, WELD_QUAT] = relative
    data.eq_active[weld] = 1


def release_handle(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """
    Purpose:    Opens the grip.
    Input:      model, data.
    Output:     None. Changes data.eq_active.
    Complexity: O(1) time and memory.
    Hazards:    The bag falls if it is in the air.
    """
    data.eq_active[model.equality(HANDLE_WELD).id] = 0


def handle_force(model: mujoco.MjModel, data: mujoco.MjData) -> Vec3:
    """
    Purpose:    Stand-in for a wrist force sensor: the pull the lift controller gives way to.
    Input:      model, data after mj_step.
    Output:     Force of the bag on the holder, world frame, N. A hanging bag gives (0, 0, -W).
    Complexity: O(nefc) time and memory.
    Hazards:    Zero while the weld is off. Needs the holder as body 1, see add_handle_weld().
                A weld has six rows, three for position in world axes, then three for rotation;
                only the first three are read.
    """
    weld = model.equality(HANDLE_WELD).id
    is_equality = data.efc_type == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)
    rows = np.flatnonzero(is_equality & (data.efc_id == weld))
    if rows.size == 0:
        return (0.0, 0.0, 0.0)
    force = data.efc_force[rows[: len(UP)]]
    # NEGATIVE SPACE
    assert np.isfinite(force).all(), "handle force is not finite"
    return tuple(float(f) for f in force)
