"""
score.py
What:  Compares the detector's answer with the simulator's truth, item by item.
Core:  score_picture, share_found, report
Shell: none
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from packing.perception.detector import Detection
from packing.perception.pictures import LabelledPicture
from packing.sim.messy import Mess


# TYPED
class Outcome(StrEnum):
    FOUND = "found"
    WRONG_NAME = "wrong name"
    MISSED = "missed"


@dataclass(frozen=True)
class Scored:
    """
    One true item in one picture.
    overlap: shared pixels / all pixels of both outlines; 0 if the item was missed.
    """

    name: str
    mess: Mess
    outcome: Outcome
    overlap: float


def score_picture(
    picture: LabelledPicture, detections: Sequence[Detection], min_overlap: float
) -> tuple[list[Scored], int]:
    """
    Purpose:    Says what the detector got right, so a bad result can be explained.
    Input:      picture with labels. detections in the same picture. min_overlap, 0 to 1.
    Output:     One Scored per labelled item, and the number of detections that fit no item.
    Complexity: O(items * detections * pixels) time.
    Hazards:    The best pair is matched first, and every outline is used once. An item that was
                too small for a label can turn a correct detection into one that fits no item.
    """
    truth = [picture.labels == number for number in range(1, len(picture.names) + 1)]
    pairs = []
    for t, true_mask in enumerate(truth):
        for d, detection in enumerate(detections):
            shared = np.count_nonzero(true_mask & detection.mask)
            overlap = shared / np.count_nonzero(true_mask | detection.mask)
            if overlap >= min_overlap:
                pairs.append((overlap, t, d))
    matches, used = {}, set()
    for overlap, t, d in sorted(pairs, reverse=True):
        if t not in matches and d not in used:
            matches[t] = (overlap, detections[d].name)
            used.add(d)
    scored = []
    for t, name in enumerate(picture.names):
        overlap, answer = matches.get(t, (0.0, None))
        if answer is None:
            outcome = Outcome.MISSED
        else:
            outcome = Outcome.FOUND if answer == name else Outcome.WRONG_NAME
        scored.append(Scored(name, picture.mess, outcome, overlap))
    return scored, len(detections) - len(used)


def share_found(scored: Sequence[Scored], names: Sequence[str]) -> dict[str, float]:
    """
    Purpose:    The number the phase goal is about.
    Input:      scored items of many pictures. names of all object types.
    Output:     Object name -> part of its items found with the right name, 0 to 1.
    Complexity: O(items * names) time, O(items) memory.
    Hazards:    A type that is in no picture counts as 0, so it can't pass unseen.
    """
    result = {}
    for name in names:
        found = [s.outcome is Outcome.FOUND for s in scored if s.name == name]
        result[name] = sum(found) / max(len(found), 1)
    return result


def report(scored: Sequence[Scored], extra: int) -> str:
    """
    Purpose:    One table for people: by object type, then by level of the table.
    Input:      scored items of many pictures. extra, detections that fit no item.
    Output:     Text with one row per type and level.
    Complexity: O(items * rows) time, O(items) memory.
    Hazards:    Overlap is averaged over matched items only.
    """
    lines = [f"{'':14}{'items':>7}{'found':>9}{'wrong name':>12}{'missed':>9}{'overlap':>9}"]
    rows: list[tuple[str, Callable[[Scored], bool]]] = [
        *(
            (name, lambda s, name=name: s.name == name)
            for name in sorted({s.name for s in scored})
        ),
        *((m.name.lower(), lambda s, m=m: s.mess is m) for m in Mess),
        ("all", lambda s: True),
    ]
    for title, belongs in rows:
        group = [s for s in scored if belongs(s)]
        if not group:
            continue
        shares = (sum(s.outcome is o for s in group) / len(group) for o in Outcome)
        found, wrong, missed = (f"{share:.1%}" for share in shares)
        matched = [s.overlap for s in group if s.outcome is not Outcome.MISSED]
        overlap = f"{np.mean(matched):.2f}" if matched else "-"
        lines.append(f"{title:14}{len(group):>7}{found:>9}{wrong:>12}{missed:>9}{overlap:>9}")
    return "\n".join([*lines, f"outlines that fit no labelled item: {extra}"])
