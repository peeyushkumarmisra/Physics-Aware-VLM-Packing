"""
pose.py
What:  Turns one outline plus depth into the item's position and tilt in the robot's frame.
Core:  to_points, surface_distance, fit_pose, locate
Shell: load_pose_params
Frames: picture -> camera -> world. The arm takes its goals in the world frame, and its base stands
        still in it, so world coordinates are robot coordinates. The camera frame is MuJoCo's:
        x right, y up, looking along -z.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from packing.schema import BodyPose, ItemProfile, Shape, Vec3
from packing.sim.params import CameraParams, read_block

MOVES, TILTS = 3, 2
UNKNOWNS = MOVES + TILTS
GOLDEN_ANGLE_RAD = math.pi * (3 - math.sqrt(5))
NUDGE_M = 1e-6


# TYPED
@dataclass(frozen=True)
class PoseParams:
    """tunable.pose of params.yaml."""

    points: int
    starts: int
    steps: int
    noise_m: float
    damping: float
    tables: int
    views_per_table: int
    goal_m: float
    goal_share: float


@dataclass(frozen=True)
class SeenPose:
    """
    Where the camera sees an item, world frame.
    position_m:  centre of the whole item, not of its visible part.
    axis:        unit vector along the item's own z axis, pointing up. Both ends count as alike.
    fit_error_m: median distance of the seen points from the item's surface. Large: wrong name.
    """

    position_m: Vec3
    axis: Vec3
    fit_error_m: float

    @property
    def tilt_rad(self) -> float:
        """
        Purpose:    Says how far the item leans: 0 stands, pi/2 lies.
        Input:      None; reads the axis.
        Output:     Angle between the axis and vertical, 0 to pi/2 rad.
        Complexity: O(1) time and memory.
        Hazards:    Means nothing for a sphere.
        """
        return math.acos(min(1.0, self.axis[2]))

    @property
    def yaw_rad(self) -> float:
        """
        Purpose:    Says which way the item leans.
        Input:      None; reads the axis.
        Output:     Direction of the lean in the table plane, -pi to pi rad.
        Complexity: O(1) time and memory.
        Hazards:    Jumps about for an item that stands upright, where it has no meaning.
        """
        return math.atan2(self.axis[1], self.axis[0])


def load_pose_params(path: str | Path) -> PoseParams:
    """
    Purpose:    The same fit for the accuracy check and for packing.
    Input:      path to params.yaml.
    Output:     PoseParams, validated.
    Complexity: O(file size) time and memory.
    Hazards:    KeyError or TypeError on missing or unknown keys, ValueError on bad values.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    params = read_block(raw["tunable"]["pose"], PoseParams)
    # CONTRACT
    if min(params.starts, params.steps, params.tables, params.views_per_table) < 1:
        raise ValueError("starts, steps, tables and views_per_table must be at least 1")
    if params.points < UNKNOWNS or min(params.noise_m, params.damping, params.goal_m) <= 0:
        raise ValueError(f"points must be at least {UNKNOWNS}; the other values positive")
    return params


def to_points(
    depth_m: np.ndarray, mask: np.ndarray, camera: CameraParams, pose: BodyPose, most: int
) -> np.ndarray:
    """
    Purpose:    From pixels to places: camera to robot happens here.
    Input:      depth_m (h, w), distance along the viewing direction. mask (h, w) bool. camera with
                the angle of view. pose of the camera in the world. most, number of points kept.
    Output:     (n, 3) float64, seen surface points in the world frame, m. n <= most.
    Complexity: O(pixels) time and memory.
    Hazards:    ValueError if the outline is too small to find a pose. Keeps every k-th pixel.
    """
    rows, columns = np.nonzero(mask)
    # CONTRACT
    if len(rows) < UNKNOWNS:
        raise ValueError(f"an outline needs at least {UNKNOWNS} pixels, got {len(rows)}")
    kept = np.linspace(0, len(rows) - 1, min(len(rows), most)).round().astype(int)
    rows, columns = rows[kept], columns[kept]
    height, width = depth_m.shape
    focal_px = height / 2 / math.tan(math.radians(camera.fovy_deg) / 2)
    right = (columns + 1 / 2 - width / 2) / focal_px
    up = (height / 2 - rows - 1 / 2) / focal_px
    rays = np.stack([right, up, -np.ones(len(rows))], axis=1)
    seen = rays * depth_m[rows, columns, None].astype(float)
    return seen @ pose.rotation.T + np.array(pose.position_m)


def surface_distance(
    profile: ItemProfile, points: np.ndarray, centers: np.ndarray, axes: np.ndarray
) -> np.ndarray:
    """
    Purpose:    Measures how well a guessed pose explains the seen points.
    Input:      profile of a round item. points (n, 3). centers (s, 3) and axes (s, 3), s guesses;
                axes are unit vectors. All in one frame, m.
    Output:     (s, n) float64 m, distance from the surface, negative inside the item.
    Complexity: O(s * n) time and memory.
    Hazards:    Exact for spheres and cylinders. For an ellipsoid it is exact at the surface and
                approximate away from it, which the fit does not mind.
    """
    radius, _, half_height = profile.half_extents_m
    offset = points - centers[:, None]
    along = np.einsum("snk,sk->sn", offset, axes)
    across = np.sqrt(np.maximum((offset**2).sum(axis=2) - along**2, 0.0))
    if profile.shape is Shape.CYLINDER:
        beside, beyond = across - radius, np.abs(along) - half_height
        outside = np.hypot(np.maximum(beside, 0.0), np.maximum(beyond, 0.0))
        return outside + np.minimum(np.maximum(beside, beyond), 0.0)
    scaled = np.hypot(across / radius, along / half_height)
    slope = np.hypot(across / radius**2, along / half_height**2)
    return scaled * (scaled - 1) / np.maximum(slope, np.finfo(float).eps)


def _first_guesses(
    profile: ItemProfile, points: np.ndarray, eye: np.ndarray, starts: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Purpose:    Starts the fit from every direction, because it only finds the nearest solution.
    Input:      profile. points (n, 3) and eye (3,), the camera, world frame, m. starts.
    Output:     centers (starts, 3) m and axes (starts, 3), spread evenly over the upper half ball.
    Complexity: O(n + starts) time and memory.
    Hazards:    The centre is put behind the seen surface, or a flat top could be taken for the
                bottom.
    """
    numbers = np.arange(starts)
    up = (numbers + 1 / 2) / starts
    flat, turn = np.sqrt(1 - up**2), numbers * GOLDEN_ANGLE_RAD
    axes = np.stack([flat * np.cos(turn), flat * np.sin(turn), up], axis=1)
    middle = np.median(points, axis=0)
    to_eye = (eye - middle) / np.linalg.norm(eye - middle)
    cosine = np.abs(axes @ to_eye)
    sine = np.sqrt(np.maximum(1 - cosine**2, 0.0))
    radius, _, half_height = profile.half_extents_m
    parts = np.stack([sine / radius, cosine / half_height])
    is_cylinder = profile.shape is Shape.CYLINDER
    depth = 1 / (parts.max(axis=0) if is_cylinder else np.hypot(*parts))
    return middle - to_eye * depth[:, None], axes


def _normalized(vectors: np.ndarray) -> np.ndarray:
    """
    Purpose:    Keeps axes at length 1 after every turn.
    Input:      vectors (s, 3), none of them zero.
    Output:     (s, 3) float64, same directions.
    Complexity: O(s) time and memory.
    Hazards:    A zero vector gives NaN.
    """
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _sides(axes: np.ndarray) -> np.ndarray:
    """
    Purpose:    The two directions an axis can tilt in. Spinning a round item changes nothing.
    Input:      axes (s, 3), unit vectors.
    Output:     (2, s, 3) float64, unit vectors at right angles to the axis and to each other.
    Complexity: O(s) time and memory.
    Hazards:    None: the helper direction is the one the axis points along least.
    """
    helper = np.eye(MOVES)[np.abs(axes).argmin(axis=1)]
    first = _normalized(np.cross(axes, helper))
    return np.stack([first, np.cross(axes, first)])


def fit_pose(profile: ItemProfile, points: np.ndarray, eye: Vec3, params: PoseParams) -> SeenPose:
    """
    Purpose:    Finds the whole item from the part the camera sees, using its known size.
    Input:      profile from objects.csv. points (n, 3), seen surface. eye, camera position. World
                frame, m. params.
    Output:     SeenPose that fits best over all starts.
    Complexity: O(starts * steps * n) time, O(starts * n) memory.
    Hazards:    ValueError for an item that is not round about its z axis. Each step is a damped
                least squares step in which far points count little, so a few pixels of the table
                or a neighbour don't pull. A cylinder of which less than half the top is visible
                can still be off sideways.
    """
    width, depth, _ = profile.half_extents_m
    # CONTRACT
    if width != depth:
        raise ValueError(f"{profile.cls}: only items that are round about their z axis can be fit")
    reach, longest_step = max(profile.half_extents_m), min(profile.half_extents_m) / 2
    centers, axes = _first_guesses(profile, points, np.array(eye), params.starts)
    for _ in range(params.steps):
        sides = _sides(axes)
        error = surface_distance(profile, points, centers, axes)
        nudged = [
            surface_distance(profile, points, centers + NUDGE_M * way, axes)
            for way in np.eye(MOVES)
        ] + [
            surface_distance(profile, points, centers, _normalized(axes + NUDGE_M / reach * side))
            for side in sides
        ]
        slopes = (np.stack(nudged, axis=1) - error[:, None]) / NUDGE_M
        typical = np.median(np.abs(error), axis=1, keepdims=True)
        weights = 1 / (1 + (error / np.maximum(typical, params.noise_m)) ** 2)
        weighted = slopes * weights[:, None]
        pull = np.einsum("sin,sn->si", weighted, error)
        stiffness = np.einsum("sin,sjn->sij", weighted, slopes)
        brake = params.damping * weights.sum(axis=1)[:, None, None] * np.eye(UNKNOWNS)
        step = -np.linalg.solve(stiffness + brake, pull[..., None])[..., 0]
        length = np.linalg.norm(step, axis=1, keepdims=True)
        step *= longest_step / np.maximum(length, longest_step)
        centers = centers + step[:, :MOVES]
        axes = _normalized(axes + np.einsum("si,isk->sk", step[:, MOVES:], sides) / reach)
    error = surface_distance(profile, points, centers, axes)
    best = int(np.log1p((error / params.noise_m) ** 2).mean(axis=1).argmin())
    axis = axes[best] if axes[best, 2] >= 0 else -axes[best]
    fit_error_m = float(np.median(np.abs(error[best])))
    # NEGATIVE SPACE
    assert math.isfinite(fit_error_m), "the pose fit blew up"
    return SeenPose(tuple(centers[best].tolist()), tuple(axis.tolist()), fit_error_m)


def locate(
    depth_m: np.ndarray,
    mask: np.ndarray,
    profile: ItemProfile,
    camera: CameraParams,
    camera_pose: BodyPose,
    params: PoseParams,
) -> SeenPose:
    """
    Purpose:    One call from the detector's answer to a place the arm can go to.
    Input:      depth_m (h, w) of the picture. mask (h, w) bool, outline of one item. profile of
                the name the detector gave it. camera. camera_pose when the picture was taken.
                params.
    Output:     SeenPose in the world frame.
    Complexity: As fit_pose().
    Hazards:    Trusts the name: the size comes from objects.csv. ValueError as in to_points() and
                fit_pose().
    """
    points = to_points(depth_m, mask, camera, camera_pose, params.points)
    return fit_pose(profile, points, camera_pose.position_m, params)
