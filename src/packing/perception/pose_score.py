"""
pose_score.py
What:  Compares found poses with the simulator's true ones, and explains outlines without an item.
Core:  touches_edge, explain_outlines, measure, share_within, pose_report
Shell: none
"""

import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from packing.perception.pose import SeenPose
from packing.schema import BodyPose, ItemProfile, Shape
from packing.sim.messy import Mess

MM_PER_M = 1000


# TYPED
class Outline(StrEnum):
    """What an outline of the detector really shows."""

    ITEM = "an item"
    SECOND = "an item that already has an outline"
    SMALL = "an item with too few visible pixels for a label"
    PART = "an item, but the outline fits badly"
    NOTHING = "no item"


@dataclass(frozen=True)
class PoseError:
    """
    One outline compared with the truth.
    cut:      the outline touches the edge of the picture, so part of the item is missing.
    tilt_rad: None for a sphere, which looks the same from everywhere.
    """

    name: str
    mess: Mess
    cut: bool
    position_m: float
    tilt_rad: float | None


def touches_edge(mask: np.ndarray) -> bool:
    """
    Purpose:    Tells whole items from cut ones, which need another picture before a grasp.
    Input:      mask (h, w) bool.
    Output:     True if the outline reaches the first or last row or column.
    Complexity: O(h + w) time and memory.
    Hazards:    Says nothing about items hidden behind others or behind the hand.
    """
    return bool(mask[[0, -1]].any() or mask[:, [0, -1]].any())


def explain_outlines(
    truth: np.ndarray, masks: Sequence[np.ndarray], min_px: int, min_overlap: float
) -> list[tuple[Outline, int]]:
    """
    Purpose:    Pairs outlines with true items, and says what the leftover ones are.
    Input:      truth (h, w) int, number of the item on each pixel, -1 for none. masks (h, w) bool,
                the surest first. min_px, fewest pixels of a labelled item. min_overlap, 0 to 1.
    Output:     One Outline per mask, and the number of the item most of its pixels lie on.
    Complexity: O(masks * pixels) time, O(pixels) memory.
    Hazards:    The surest outline gets the item, so the counts can differ slightly from
                score_picture(), where the best overlap wins.
    """
    result, taken = [], set()
    for mask in masks:
        number = int(np.bincount(truth[mask] + 1).argmax()) - 1
        item = truth == number
        overlap = np.count_nonzero(item & mask) / np.count_nonzero(item | mask)
        if number < 0:
            kind = Outline.NOTHING
        elif number in taken:
            kind = Outline.SECOND
        elif np.count_nonzero(item) < min_px:
            kind = Outline.SMALL
        elif overlap < min_overlap:
            kind = Outline.PART
        else:
            kind = Outline.ITEM
            taken.add(number)
        result.append((kind, number))
    return result


def measure(
    seen: SeenPose, true: BodyPose, profile: ItemProfile, mess: Mess, cut: bool
) -> PoseError:
    """
    Purpose:    The error that grasping will have to live with.
    Input:      seen and true pose, world frame. profile of the item. mess, level. cut, see
                PoseError.
    Output:     PoseError. position_m is the distance of the centres, height included.
    Complexity: O(1) time and memory.
    Hazards:    Turning an item upside down is no error: both ends count as alike.
    """
    position_m = math.dist(seen.position_m, true.position_m)
    cosine = min(1.0, abs(float(np.dot(seen.axis, true.rotation[:, 2]))))
    tilt_rad = None if profile.shape is Shape.SPHERE else math.acos(cosine)
    return PoseError(profile.cls, mess, cut, position_m, tilt_rad)


def share_within(
    errors: Sequence[PoseError], names: Sequence[str], goal_m: float
) -> dict[str, float]:
    """
    Purpose:    The number the phase goal is about.
    Input:      errors of many items. names of all object types. goal_m.
    Output:     Object name -> part of its whole items within goal_m, 0 to 1.
    Complexity: O(errors * names) time, O(errors) memory.
    Hazards:    Cut items are left out. A type that was never seen whole counts as 0.
    """
    result = {}
    for name in names:
        close = [e.position_m <= goal_m for e in errors if e.name == name and not e.cut]
        result[name] = sum(close) / max(len(close), 1)
    return result


def pose_report(
    errors: Sequence[PoseError], outlines: Counter[Outline], goal_m: float, share: float
) -> str:
    """
    Purpose:    One table for people: by object type, by level, then the cut items.
    Input:      errors of many items. outlines, how often each kind came up. goal_m. share, part of
                the items the "most" columns stand for, 0 to 1.
    Output:     Text. Position in mm, tilt in degrees.
    Complexity: O(errors * rows) time, O(errors) memory.
    Hazards:    "half" is the median: half of the items are better. Spheres have no tilt.
    """
    rows: list[tuple[str, Callable[[PoseError], bool]]] = [
        *(
            (name, lambda e, name=name: e.name == name and not e.cut)
            for name in sorted({e.name for e in errors})
        ),
        *((m.name.lower(), lambda e, m=m: e.mess is m and not e.cut) for m in Mess),
        ("all whole", lambda e: not e.cut),
        ("cut by edge", lambda e: e.cut),
    ]
    within = f"<={goal_m * MM_PER_M:.0f} mm"
    lines = [
        f"{'':14}{'items':>7}{within:>9}{'half mm':>9}{f'{share:.0%} mm':>9}"
        f"{'half deg':>10}{f'{share:.0%} deg':>9}"
    ]
    for title, belongs in rows:
        group = [e for e in errors if belongs(e)]
        if not group:
            continue
        distances = np.array([e.position_m for e in group])
        half, most = np.quantile(distances, (1 / 2, share)) * MM_PER_M
        tilts = [math.degrees(e.tilt_rad) for e in group if e.tilt_rad is not None]
        leans = [f"{v:.1f}" for v in np.quantile(tilts, (1 / 2, share))] if tilts else ["-", "-"]
        lines.append(
            f"{title:14}{len(group):>7}{(distances <= goal_m).mean():>9.1%}{half:>9.1f}"
            f"{most:>9.1f}{leans[0]:>10}{leans[1]:>9}"
        )
    lines.append("what the outlines show:")
    lines += [f"{outlines[kind]:>7}  {kind}" for kind in Outline]
    return "\n".join(lines)
