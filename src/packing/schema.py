"""
schema.py
What:  Shared data formats of V1 to V5, the params.yaml loader and the true-limit sampler.
Core:  sample_true_limits, item_contract, Limits.get
Shell: load_params
Frames: the bag frame has its origin at the centre of the bag floor, z up. TargetPose is in the
        bag frame; staging poses and BodyPose are in the world frame. Units are SI.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields, replace
from enum import StrEnum
from pathlib import Path

import numpy as np
import yaml

Vec3 = tuple[float, float, float]


# TYPED
class ItemClass(StrEnum):
    LOOSE_EGG = "loose_egg"
    TOMATO = "tomato"
    ONION = "onion"
    TOILET_PAPER = "toilet_paper"
    COKE_CAN = "coke_can"


# TYPED
class Shape(StrEnum):
    ELLIPSOID = "ellipsoid"
    SPHERE = "sphere"
    CYLINDER = "cylinder"


# TYPED
class Source(StrEnum):
    ESTIMATE = "estimate"
    LITERATURE = "literature"


# TYPED
class Status(StrEnum):
    OK = "OK"
    WARNING = "WARNING"
    RUPTURE = "RUPTURE"


# TYPED
class Metric(StrEnum):
    TOTAL_NORMAL = "total_normal"
    AXIAL_NORMAL = "axial_normal"
    LATERAL_NORMAL = "lateral_normal"
    PEAK_CONTACT = "peak_contact"
    SHEAR = "shear"
    FORCE_RATE = "force_rate"
    BRUISE_DURATION = "bruise_duration"
    OUT_OF_BOUNDS = "out_of_bounds"


# TYPED
class ContactSource(StrEnum):
    GRIPPER = "gripper"
    NEIGHBOR_ITEM = "neighbor_item"
    CONTAINER = "container"
    BAG_WALL = "bag_wall"


# TYPED
class VetoReason(StrEnum):
    STACK_OVERLOAD = "stack_overload"
    IMPACT_TOO_HIGH = "impact_too_high"
    UNSTABLE_SUPPORT = "unstable_support"
    OUT_OF_BOUNDS = "out_of_bounds"
    # the placer found no free slot, so evaluate_plan() was never asked
    NO_SLOT = "no_slot"


# TYPED
class EpisodeStatus(StrEnum):
    COMPLETE = "complete"
    INCOMPLETE = "incomplete"
    RUPTURED = "ruptured"


# --- Items and their limits ---


@dataclass(frozen=True)
class Limits:
    """Failure limits of one item. axial and lateral are None for items that are not brittle."""

    max_total_normal_force_N: float  # noqa: N815
    max_peak_contact_force_N: float  # noqa: N815
    max_shear_force_N: float  # noqa: N815
    max_force_rate_N_per_s: float  # noqa: N815
    max_soft_duration_s: float
    max_axial_normal_force_N: float | None = None  # noqa: N815
    max_lateral_normal_force_N: float | None = None  # noqa: N815

    def __post_init__(self) -> None:
        # CONTRACT
        for f in fields(self):
            value = getattr(self, f.name)
            if value is not None and not value > 0:
                raise ValueError(f"{f.name} must be positive, got {value}")
        if (self.max_axial_normal_force_N is None) != (self.max_lateral_normal_force_N is None):
            raise ValueError("set both the axial and the lateral limit, or neither")

    def get(self, metric: Metric) -> float | None:
        """
        Purpose:    One lookup from metric name to limit, so judge and reports always agree.
        Input:      metric, Metric.
        Output:     Limit in N, N/s or s. None if this item has no such limit.
        Complexity: O(1) time, O(1) memory.
        Hazards:    OUT_OF_BOUNDS has no numeric limit and returns None.
        """
        name = METRIC_TO_LIMIT.get(metric)
        return None if name is None else getattr(self, name)


METRIC_TO_LIMIT = {
    Metric.TOTAL_NORMAL: "max_total_normal_force_N",
    Metric.AXIAL_NORMAL: "max_axial_normal_force_N",
    Metric.LATERAL_NORMAL: "max_lateral_normal_force_N",
    Metric.PEAK_CONTACT: "max_peak_contact_force_N",
    Metric.SHEAR: "max_shear_force_N",
    Metric.FORCE_RATE: "max_force_rate_N_per_s",
    Metric.BRUISE_DURATION: "max_soft_duration_s",
}


@dataclass(frozen=True)
class ItemProfile:
    """Everything known in advance about one item class. Limits here are nominal, never true."""

    cls: ItemClass
    source: Source
    shape: Shape
    half_extents_m: Vec3
    mass_kg: float
    stiffness_N_per_m: float  # noqa: N815
    fragile: bool
    soft_ratio: float
    soft_ratio_overrides: Mapping[Metric, float]
    nominal_limits: Limits

    def __post_init__(self) -> None:
        # CONTRACT
        if min(*self.half_extents_m, self.mass_kg, self.stiffness_N_per_m) <= 0:
            raise ValueError(f"{self.cls}: size, mass and stiffness must be positive")
        if not all(0 < r <= 1 for r in (self.soft_ratio, *self.soft_ratio_overrides.values())):
            raise ValueError(f"{self.cls}: soft ratios must be in (0, 1]")


@dataclass(frozen=True)
class Item:
    """One object of an order: an id such as loose_egg_01 plus its class profile."""

    item_id: str
    profile: ItemProfile


@dataclass(frozen=True)
class StagedItem:
    """Item in the staging area, world frame. Used for the true pose and for the noisy one."""

    item: Item
    position_m: Vec3
    yaw_rad: float = 0.0


# --- Bag and placement ---


@dataclass(frozen=True)
class TargetPose:
    """Centre of an upright item in the bag frame."""

    x: float
    y: float
    z: float
    yaw: float = 0.0


@dataclass(frozen=True)
class PlacedItem:
    item: Item
    pose: TargetPose


@dataclass(frozen=True)
class BagState:
    """Planned bag contents. Poses are where items were sent, never where a camera saw them."""

    size_m: Vec3
    placed: tuple[PlacedItem, ...] = ()

    def with_item(self, item: Item, pose: TargetPose) -> "BagState":
        """
        Purpose:    Next bag state after a placement, without changing the old one.
        Input:      item, Item. pose, TargetPose in the bag frame.
        Output:     New BagState with the item added last.
        Complexity: O(n) time, O(n) memory for n placed items.
        Hazards:    Does not check for collisions; the placer and the judge do.
        """
        return replace(self, placed=(*self.placed, PlacedItem(item, pose)))


@dataclass(frozen=True)
class PlanDecision:
    """Answer of PhysicsJudge.evaluate_plan(). reason is None exactly when approved."""

    approved: bool
    reason: VetoReason | None = None
    # item that would fail; the new item itself or one below it
    item_id: str | None = None
    # estimated value and the nominal limit it broke
    value: float | None = None
    limit: float | None = None

    def __post_init__(self) -> None:
        # CONTRACT
        if self.approved != (self.reason is None):
            raise ValueError("a veto needs a reason and an approval has none")


# --- Live monitoring: V2 fills these from MuJoCo ---


@dataclass(frozen=True)
class Contact:
    """One contact point on an item. Forces are magnitudes, normal_force_N >= 0."""

    # unit vector, world frame; its sign does not matter
    normal_world: Vec3
    normal_force_N: float  # noqa: N815
    # hypot(ft1, ft2)
    shear_force_N: float  # noqa: N815
    source: ContactSource


@dataclass(frozen=True, eq=False)
class BodyPose:
    """World pose. rotation is (3, 3) float64, body to world (MuJoCo xmat reshaped)."""

    position_m: Vec3
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))


@dataclass(frozen=True)
class BodyVelocity:
    """World-frame velocity."""

    linear_m_per_s: Vec3 = (0.0, 0.0, 0.0)
    angular_rad_per_s: Vec3 = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class ItemState:
    """The "state" block of the item contract. RUPTURE is final for the episode."""

    status: Status = Status.OK
    # worst metric: the broken one on RUPTURE, the one over its soft limit on WARNING
    tripped_metric: Metric | None = None
    contact_source: ContactSource | None = None
    soft_exceed_duration_s: float = 0.0
    raw_peak_normal_N: float = 0.0  # noqa: N815
    raw_peak_shear_N: float = 0.0  # noqa: N815


@dataclass(frozen=True)
class FaultReport:
    """What broke, why and when. V4 writes it as the emergency-halt report."""

    item_id: str
    cls: ItemClass
    tripped_metric: Metric
    contact_source: ContactSource | None
    # windowed value and true limit; None for out_of_bounds
    value: float | None
    limit: float | None
    raw_peak_normal_N: float  # noqa: N815
    raw_peak_shear_N: float  # noqa: N815
    time_s: float


@dataclass(frozen=True)
class MonitorResult:
    """Answer of PhysicsJudge.step_monitor(). status is the worst over all items."""

    status: Status
    states: Mapping[str, ItemState]
    # only faults that are new in this step
    faults: tuple[FaultReport, ...] = ()


# --- Planning and episodes ---


@dataclass(frozen=True)
class VetoRecord:
    """One evaluate_plan() veto, or a NO_SLOT, as shown to the planner in a re-query."""

    item_id: str
    decision: PlanDecision
    pose: TargetPose | None = None
    approach_speed_m_per_s: float | None = None


@dataclass(frozen=True)
class PlanRequest:
    """All a planner may see. It has nominal profiles only, never true limits."""

    items: tuple[StagedItem, ...]
    bag_size_m: Vec3
    # PNG of the staging area, for the Gemini planner; None in V1 and for rule-based planners
    staging_image_png: bytes | None = None
    # filled only when V5 re-plans the whole order after a dry run ended incomplete
    vetoes: tuple[VetoRecord, ...] = ()


@dataclass(frozen=True)
class Plan:
    """Packing order, first item first. Holds each requested item_id exactly once."""

    order: tuple[str, ...]
    planner: str
    # items nothing may rest on; the slot placer obeys it (Binary-Fragile baseline)
    no_stack_on: frozenset[str] = frozenset()
    rationale: str = ""


@dataclass(frozen=True)
class PackStep:
    """One approved pick and place: what the V2 controller executes."""

    item: Item
    pick: StagedItem
    target: TargetPose
    approach_speed_m_per_s: float


@dataclass(frozen=True)
class StepOutcome:
    """What the controller reports after one PackStep, or after the V3 lift."""

    # worst contact status only; says nothing about whether the motion worked
    status: Status
    duration_s: float
    warned_item_ids: frozenset[str] = frozenset()
    faults: tuple[FaultReport, ...] = ()
    # False when nothing broke but the goal was missed: a failed grasp or a dropped item
    completed: bool = True


@dataclass(frozen=True)
class EpisodeResult:
    """One packed order. The V5 scoreboard is computed from these alone."""

    planner: str
    status: EpisodeStatus
    steps: tuple[PackStep, ...]
    skipped: tuple[str, ...]
    vetoes: tuple[VetoRecord, ...]
    faults: tuple[FaultReport, ...]
    warned_item_ids: frozenset[str]
    # item volume / volume of the bag up to the highest item, in percent
    packing_density_pct: float
    # Phase 2 time; 0.0 in a dry run
    cycle_time_s: float
    # set by V5, which re-plans on top of run_episode()
    replans: int = 0


# --- Parameters ---


@dataclass(frozen=True)
class MonitorParams:
    window_s: float
    rolling_speed_m_per_s: float


@dataclass(frozen=True)
class PlanningParams:
    approach_speeds_m_per_s: tuple[float, ...]
    min_support_ratio: float
    grid_cell_m: float
    clearance_m: float
    yaw_candidates_rad: tuple[float, ...]
    max_slots: int


@dataclass(frozen=True)
class StagingParams:
    position_jitter_std_m: float
    yaw_jitter_std_rad: float
    label_noise_prob: float


@dataclass(frozen=True)
class Area:
    center_m: Vec3
    size_m: Vec3


@dataclass(frozen=True)
class Params:
    """Typed view of params.yaml. V2 to V5 add their own blocks beside these."""

    monitor: MonitorParams
    planning: PlanningParams
    staging: StagingParams
    limit_spread: float
    gravity_m_per_s2: float
    bag_size_m: Vec3
    staging_area: Area
    profiles: Mapping[ItemClass, ItemProfile]


def _block(raw: Mapping) -> dict:
    """
    Purpose:    Checks the source tag that every block must carry, then drops it.
    Input:      raw, one mapping from params.yaml.
    Output:     dict without "source"; lists become tuples.
    Complexity: O(n) time, O(n) memory.
    Hazards:    KeyError if the tag is missing, ValueError if it is unknown.
    """
    Source(raw["source"])
    return {k: tuple(v) if isinstance(v, list) else v for k, v in raw.items() if k != "source"}


def load_params(path: str | Path) -> Params:
    """
    Purpose:    Single entry point for every number in the project.
    Input:      path to params.yaml.
    Output:     Params, validated and typed.
    Complexity: O(file size) time and memory.
    Hazards:    KeyError or TypeError on missing or unknown keys, ValueError on bad values.
                Unknown top-level blocks are ignored, so later versions can add theirs.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    tunable, fixed = raw["tunable"], raw["fixed"]
    profiles = {}
    for name, entry in fixed["items"].items():
        values = _block(entry)
        values["shape"] = Shape(values["shape"])
        values["nominal_limits"] = Limits(**values["nominal_limits"])
        values["soft_ratio_overrides"] = {
            Metric(k): v for k, v in values["soft_ratio_overrides"].items()
        }
        cls = ItemClass(name)
        profiles[cls] = ItemProfile(cls=cls, source=Source(entry["source"]), **values)
    params = Params(
        monitor=MonitorParams(**_block(tunable["monitor"])),
        planning=PlanningParams(**_block(tunable["planning"])),
        staging=StagingParams(**_block(tunable["staging"])),
        limit_spread=_block(tunable["sampling"])["limit_spread"],
        gravity_m_per_s2=fixed["gravity_m_per_s2"],
        bag_size_m=_block(fixed["bag"])["size_m"],
        staging_area=Area(**_block(fixed["staging_area"])),
        profiles=profiles,
    )
    # CONTRACT
    speeds = params.planning.approach_speeds_m_per_s
    if not speeds or min(speeds) <= 0 or list(speeds) != sorted(speeds, reverse=True):
        raise ValueError("approach speeds must be positive and go from fast to slow")
    if not 0 <= params.limit_spread < 1:
        raise ValueError("limit_spread must be in [0, 1)")
    return params


def sample_true_limits(
    items: Iterable[Item], spread: float, rng: np.random.Generator
) -> dict[str, Limits]:
    """
    Purpose:    Hidden rupture limits of one episode, so no planner is graded on known constants.
    Input:      items of the order. spread, e.g. 0.15 for +/-15%. rng, seeded per episode.
    Output:     item_id -> Limits. Each limit is drawn on its own, uniform around nominal.
    Complexity: O(n) time, O(n) memory.
    Hazards:    Give the result only to PhysicsJudge. A planner that sees it is cheating.
    """
    result = {}
    for item in items:
        nominal = item.profile.nominal_limits
        drawn = {
            f.name: getattr(nominal, f.name) * rng.uniform(1 - spread, 1 + spread)
            for f in fields(nominal)
            if getattr(nominal, f.name) is not None
        }
        result[item.item_id] = Limits(**drawn)
    return result


def item_contract(item: Item, state: ItemState) -> dict:
    """
    Purpose:    The locked JSON contract of spec section 4.3, for logs and prompts.
    Input:      item, Item. state, its current ItemState.
    Output:     dict ready for json.dumps, with nominal limits only.
    Complexity: O(1) time, O(1) memory.
    Hazards:    Do not add true limits here; this dict may reach a planner.
    """
    profile = item.profile
    limits = {f.name: getattr(profile.nominal_limits, f.name) for f in fields(Limits)}
    return {
        "item_id": item.item_id,
        "class": profile.cls.value,
        "source": profile.source.value,
        "soft_ratio": profile.soft_ratio,
        "soft_ratio_overrides": {k.value: v for k, v in profile.soft_ratio_overrides.items()},
        "nominal_limits": {k: v for k, v in limits.items() if v is not None},
        "state": {f.name: getattr(state, f.name) for f in fields(state)},
    }
