"""
test_score.py
What:  Checks the score with tiny pictures whose right answer is known.
"""

import numpy as np

from packing.perception.detector import Detection
from packing.perception.pictures import LabelledPicture
from packing.perception.score import Outcome, report, score_picture, share_found
from packing.sim.messy import Mess

LABELS = np.array([[1, 1, 0, 2, 2], [1, 1, 0, 2, 2]], dtype=np.uint8)
PICTURE = LabelledPicture(
    np.zeros((*LABELS.shape, 3), np.uint8), LABELS, ("onion", "tomato"), Mess.TOUCHING
)
MIN_OVERLAP = 0.5


def seen(name, mask, score=0.9):
    return Detection(name, score, mask)


def test_right_and_wrong_names():
    found = [seen("onion", LABELS == 1), seen("onion", LABELS > 1)]
    scored, extra = score_picture(PICTURE, found, MIN_OVERLAP)
    assert [s.outcome for s in scored] == [Outcome.FOUND, Outcome.WRONG_NAME]
    assert [s.overlap for s in scored] == [1.0, 1.0]
    assert extra == 0


def test_missed_items_and_extra_outlines():
    found = [seen("onion", LABELS == 1), seen("onion", LABELS == 1), seen("tomato", LABELS == 0)]
    scored, extra = score_picture(PICTURE, found, MIN_OVERLAP)
    assert [s.outcome for s in scored] == [Outcome.FOUND, Outcome.MISSED]
    assert extra == len(found) - 1


def test_the_better_outline_wins():
    half = (LABELS == 1) & (np.arange(LABELS.shape[1]) == 0)
    found = [seen("tomato", half), seen("onion", LABELS == 1)]
    scored, _ = score_picture(PICTURE, found, MIN_OVERLAP)
    assert scored[0].outcome is Outcome.FOUND


def test_a_type_nobody_saw_does_not_pass():
    scored, _ = score_picture(PICTURE, [seen("onion", LABELS == 1)], MIN_OVERLAP)
    shares = share_found(scored, ["onion", "tomato", "coke_can"])
    assert shares == {"onion": 1.0, "tomato": 0.0, "coke_can": 0.0}


def test_report_has_a_row_per_type_and_level():
    text = report(*score_picture(PICTURE, [], MIN_OVERLAP))
    assert all(word in text for word in ("onion", "tomato", "touching", "all", "100.0%"))
    assert "rolling" not in text
