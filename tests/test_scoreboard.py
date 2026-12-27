"""
test_scoreboard.py
What:  Checks the benchmark rates and the CSV, Markdown and SVG scoreboards.
"""

import csv
import io
from functools import partial
from pathlib import Path
from xml.etree import ElementTree

import pytest

from packing.benchmark.scoreboard import (
    ScoreRow,
    score,
    to_csv,
    to_markdown,
    to_svg,
    write_scoreboard,
)
from packing.schema import (
    EpisodeResult,
    EpisodeStatus,
    Item,
    ItemClass,
    PackStep,
    PlanDecision,
    StagedItem,
    TargetPose,
    VetoReason,
    VetoRecord,
    load_params,
)

PARAMS = load_params(Path(__file__).parents[1] / "params.yaml")
NOTE = "STAND-IN RUN: made-up physics, <not> a result"
TITLE = "Packing & benchmark"
SVG_TEXT = "{http://www.w3.org/2000/svg}text"


def episode(status, density, time_s, warned=(), replans=0, **more):
    left_out = {"steps": (), "skipped": (), "vetoes": ()} | more
    return EpisodeResult(
        planner="test",
        status=status,
        **left_out,
        faults=(),
        warned_item_ids=frozenset(warned),
        packing_density_pct=density,
        cycle_time_s=time_s,
        replans=replans,
    )


def svg_texts(svg):
    return [element.text for element in ElementTree.fromstring(svg).iter(SVG_TEXT)]


RUPTURED = episode(EpisodeStatus.RUPTURED, 5.0, 1.0, warned=["loose_egg_01"], replans=2)
MIXED = [
    episode(EpisodeStatus.COMPLETE, 40.0, 30.0),
    episode(EpisodeStatus.COMPLETE, 50.0, 40.0, warned=["tomato_01", "onion_01"], replans=1),
    episode(EpisodeStatus.INCOMPLETE, 10.0, 3.0),
    RUPTURED,
]
ROWS = [
    score("Cached Gemini + PhysicsJudge", MIXED),
    score("Random order <A&B>, without a judge", [RUPTURED]),
]


def test_rates_and_means():
    assert ROWS[0] == ScoreRow(
        system="Cached Gemini + PhysicsJudge",
        episodes=4,
        complete_orders_pct=50.0,
        rupture_rate_pct=25.0,
        warning_rate_pct=50.0,
        packing_density_pct=45.0,
        cycle_time_s=35.0,
        replans=3,
        incomplete_causes="not_lifted 1",
    )


def test_incomplete_orders_name_their_cause():
    egg = Item("item_01", PARAMS.profiles[ItemClass.LOOSE_EGG])
    step = PackStep(egg, StagedItem(egg, (0.0, 0.0, 0.0)), TargetPose(0.0, 0.0, 0.0), 0.1)
    vetoes = [
        VetoRecord(egg.item_id, PlanDecision(False, reason))
        for reason in (VetoReason.IMPACT_TOO_HIGH, VetoReason.NO_SLOT)
    ]
    incomplete = partial(episode, EpisodeStatus.INCOMPLETE, 10.0, 3.0, skipped=("item_01",))
    no_slot = incomplete(vetoes=tuple(vetoes))
    missed = incomplete(vetoes=tuple(vetoes), steps=(step,))
    row = score("test", [no_slot, no_slot, missed])
    assert row.incomplete_causes == "no_slot 2; missed_motion 1"
    assert row.incomplete_causes in to_markdown([row], TITLE, "")
    assert score("test", [RUPTURED]).incomplete_causes == ""


def test_no_completed_order_is_not_available():
    rows = ROWS[1:]
    assert rows[0].packing_density_pct is None
    assert rows[0].cycle_time_s is None
    assert "| n/a | n/a |" in to_markdown(rows, TITLE, "")
    assert "n/a" in svg_texts(to_svg(rows, TITLE, ""))


def test_empty_results_are_refused():
    with pytest.raises(ValueError, match="no episodes"):
        score("empty", [])


def test_csv_parses_back():
    first, second = csv.DictReader(io.StringIO(to_csv(ROWS)))
    assert first["system"] == ROWS[0].system
    assert float(first["packing_density_pct"]) == pytest.approx(45.0)
    assert second["system"] == ROWS[1].system
    assert second["cycle_time_s"] == "n/a"


def test_svg_is_xml_with_names_and_note_on_top():
    texts = svg_texts(to_svg(ROWS, TITLE, NOTE))
    assert texts[:2] == [NOTE, TITLE]
    assert {row.system for row in ROWS} <= set(texts)


def test_long_svg_note_keeps_every_word():
    note = " ".join([NOTE] * 5)
    texts = svg_texts(to_svg(ROWS, TITLE, note))
    assert " ".join(texts[: texts.index(TITLE)]) == note


def test_markdown_note_comes_before_the_table():
    text = to_markdown(ROWS, TITLE, NOTE)
    assert text.index(TITLE) < text.index(NOTE) < text.index("| System |")
    assert "](scoreboard.svg)" in text
    assert "WARNING" not in to_markdown(ROWS, TITLE, "")


def test_files_are_repeatable_utf8_with_lf(tmp_path):
    for name in ("a", "b"):
        write_scoreboard(ROWS, tmp_path / name, "Größe", NOTE)
    for name in ("scoreboard.csv", "scoreboard.md", "scoreboard.svg"):
        data = (tmp_path / "a" / name).read_bytes()
        assert data == (tmp_path / "b" / name).read_bytes()
        assert b"\r" not in data
    assert "Größe" in (tmp_path / "a" / "scoreboard.md").read_text(encoding="utf-8")
