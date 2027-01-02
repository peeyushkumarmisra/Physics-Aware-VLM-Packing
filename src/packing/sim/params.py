"""
params.py
What:  Typed view of the simulation and grasp blocks of params.yaml.
Core:  SolverParams, WorkcellParams, GripperParams, CameraParams, GraspParams, SweepParams,
       SimParams
Shell: load_sim_params
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

from packing.schema import Source, Vec3

DEFAULT_PARAMS_PATH = Path(__file__).parents[3] / "params.yaml"


# TYPED
@dataclass(frozen=True)
class SolverParams:
    timestep_s: float
    impratio: float
    contact_damping_ratio: float
    solimp: tuple[float, ...]
    condim: int
    item_friction: Vec3
    egg_friction: Vec3


# TYPED
@dataclass(frozen=True)
class WorkcellParams:
    table_center_m: Vec3
    table_half_extents_m: Vec3
    arm_base_m: Vec3
    pedestal_radius_m: float
    box_wall_m: float
    egg_cup_height_m: float
    egg_cup_gap_m: float
    egg_cup_wall_m: float
    egg_cup_sides: int


# TYPED
@dataclass(frozen=True)
class GripperParams:
    fingers: int
    reach_m: float
    finger_length_m: float
    finger_half_width_m: float
    finger_thickness_m: float
    pad_thickness_m: float
    pad_half_height_m: float
    min_radius_m: float
    max_radius_m: float
    stem_radius_m: float
    palm_radius_m: float
    palm_half_height_m: float
    stem_mass_kg: float
    palm_mass_kg: float
    finger_mass_kg: float
    finger_gain_N_per_m: float  # noqa: N815
    finger_max_force_N: float  # noqa: N815
    pad_friction: Vec3
    pad_solref: tuple[float, ...]
    pad_solimp: tuple[float, ...]


# TYPED
@dataclass(frozen=True)
class CameraParams:
    position_m: Vec3
    fovy_deg: float
    width_px: int
    height_px: int


# TYPED
@dataclass(frozen=True)
class GraspParams:
    control_dt_s: float
    free_speed_m_per_s: float
    near_speed_m_per_s: float
    accel_m_per_s2: float
    contact_accel_m_per_s2: float
    yaw_speed_rad_per_s: float
    ik_gain_per_s: float
    ik_damping: float
    position_tolerance_m: float
    hover_height_m: float
    travel_height_m: float
    gate_y_m: float
    approach_height_m: float
    entry_margin_m: float
    entry_depth_m: float
    touch_zone_m: float
    touch_speed_m_per_s: float
    overtravel_m: float
    open_margin_m: float
    release_margin_m: float
    finger_speed_m_per_s: float
    grip_safety: float
    min_grip_N: float  # noqa: N815
    max_grip_share: float
    grip_damping_N_s_per_m: float  # noqa: N815
    lateral_damping_N_s_per_m: float  # noqa: N815
    lateral_stiffness_N_per_m: float  # noqa: N815
    lateral_speed_m_per_s: float
    max_lateral_offset_m: float
    held_ratio: float
    lost_ratio: float
    touch_force_N: float  # noqa: N815
    touch_weight_share: float
    force_filter_s: float
    yield_speed_ratio: float
    yield_grip_ratio: float
    hold_s: float
    settle_s: float
    phase_timeout_s: float
    yaw_steps: int
    enough_gap_m: float


# TYPED
@dataclass(frozen=True)
class SweepParams:
    """Settings tried by scripts/sweep_solver.py and scripts/check_stacks.py."""

    timesteps_s: tuple[float, ...]
    damping_ratios: tuple[float, ...]
    impedances: tuple[tuple[float, float], ...]
    condims: tuple[int, ...]
    drop_time_s: float
    rest_share: float
    stack_time_s: float
    stack_offsets_m: tuple[float, ...]
    stack_tolerance_m: float


# TYPED
@dataclass(frozen=True)
class SimParams:
    solver: SolverParams
    workcell: WorkcellParams
    gripper: GripperParams
    camera: CameraParams
    grasp: GraspParams
    sweep: SweepParams

    def __post_init__(self) -> None:
        """
        Purpose:    Checks the settings that only make sense together.
        Input:      None.
        Output:     None.
        Complexity: O(1) time and memory.
        Hazards:    ValueError if control_dt_s is not a whole number of timesteps, the finger
                    range is empty, or lost_ratio is not below held_ratio.
        """
        # CONTRACT
        steps = self.grasp.control_dt_s / self.solver.timestep_s
        if round(steps) < 1 or abs(steps - round(steps)) > self.solver.timestep_s:
            raise ValueError("control_dt_s must be a whole number of timesteps")
        if not 0 < self.gripper.min_radius_m < self.gripper.max_radius_m:
            raise ValueError("the finger range is empty")
        if not 0 < self.grasp.lost_ratio < self.grasp.held_ratio <= 1:
            raise ValueError("lost_ratio must lie below held_ratio")


def read_block(raw: dict, cls: type):
    """
    Purpose:    Fills one dataclass from one YAML block, so a typo in either fails at once.
    Input:      raw, mapping with a source tag. cls, a dataclass.
    Output:     Instance of cls; lists become tuples.
    Complexity: O(n) time and memory.
    Hazards:    KeyError without a source tag, TypeError on missing or unknown keys.
    """
    values = {k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()}
    Source(values.pop("source"))
    return cls(**values)


def load_sim_params(path: str | Path = DEFAULT_PARAMS_PATH) -> SimParams:
    """
    Purpose:    Every number of the scene, the gripper and the grasp controller.
    Input:      path to params.yaml.
    Output:     SimParams, validated.
    Complexity: O(file size) time and memory.
    Hazards:    KeyError or TypeError on missing or unknown keys, ValueError on bad values.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    fixed, tunable = raw["fixed"], raw["tunable"]
    return SimParams(
        solver=read_block(fixed["solver"], SolverParams),
        workcell=read_block(fixed["workcell"], WorkcellParams),
        gripper=read_block(fixed["gripper"], GripperParams),
        camera=read_block(fixed["camera"], CameraParams),
        grasp=read_block(tunable["grasp"], GraspParams),
        sweep=read_block(tunable["sweep"], SweepParams),
    )
