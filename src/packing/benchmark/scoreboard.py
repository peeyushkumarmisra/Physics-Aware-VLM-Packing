"""
scoreboard.py
What:  Turns episode results into the benchmark table (CSV, Markdown) and its summary plot (SVG).
Core:  incomplete_causes, score, to_csv, to_markdown, to_svg
Shell: write_scoreboard
Units: the SVG layout constants, WIDTH to SMALL_SIZE, are in px.
"""

import csv
import io
import textwrap
from collections import Counter
from collections.abc import Sequence
from dataclasses import astuple, dataclass, fields
from pathlib import Path
from statistics import fmean
from xml.sax.saxutils import escape

from packing.schema import EpisodeResult, EpisodeStatus

PERCENT = 100.0
NOT_AVAILABLE = "n/a"
COMPLETE_ONLY_RULE = (
    "Packing density and cycle time are means over complete orders only; "
    f"{NOT_AVAILABLE} means that no order was completed."
)
CAUSE_RULE = (
    "no_slot means the item no longer fitted into the bag. An order counts under every cause "
    "that kept an item out."
)
MISSED_MOTION = "missed_motion"
NOT_LIFTED = "not_lifted"
SCALE_RULE = "Bars: percent panels run from 0 to 100, cycle time from 0 to the slowest system."
TABLE_HEADERS = (
    "System",
    "Episodes",
    "Complete orders %",
    "Ruptures %",
    "Warnings %",
    "Density %",
    "Cycle time s",
    "Replans",
    "Incomplete because (orders)",
)
PERCENT_PANELS = {
    "Complete orders %": "complete_orders_pct",
    "Ruptures %": "rupture_rate_pct",
    "Warnings %": "warning_rate_pct",
    "Density %": "packing_density_pct",
}

WIDTH = 970
MARGIN = 24
NAME_WIDTH = 292
PANEL_PITCH = 128
BAR_MAX = 78
BAR_HEIGHT = 16
BAR_RADIUS = 4
ROW_PITCH = 28
ROW_OVERHANG = 6
TEXT_DROP = 12
LABEL_GAP = 6
TITLE_BAND = 40
HEADER_BAND = 26
FOOTER_LINE = 18
NOTE_LINE = 22
NOTE_PADDING = 10
NOTE_CHARS = 80
TITLE_CHARS = 75
TITLE_SIZE = 20
NOTE_SIZE = 16
NAME_SIZE = 13
SMALL_SIZE = 12
FALLBACK_SCALE = 1.0

SURFACE = "#ffffff"
INK = "#191919"
INK_SECONDARY = "#666666"
BASELINE = "#c2c2c2"
BAR_FILL = "#257de0"
NOTE_FILL = "#fbb315"
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"


@dataclass(frozen=True)
class ScoreRow:
    """
    One system. Density and time are None if no order was completed; replans is a total.
    incomplete_causes: cause and number of incomplete orders, most frequent first.
    """

    system: str
    episodes: int
    complete_orders_pct: float
    rupture_rate_pct: float
    warning_rate_pct: float
    packing_density_pct: float | None
    cycle_time_s: float | None
    replans: int
    incomplete_causes: str = ""


def incomplete_causes(result: EpisodeResult) -> set[str]:
    """
    Purpose:    Tells a bag that is simply too small from a gate or a gripper that failed.
    Input:      result, one episode.
    Output:     Empty unless INCOMPLETE. Else the last veto reason of each item left out,
                missed_motion if the last pick or place failed, or not_lifted if all items are
                in but the bag was set down again.
    Complexity: O(v) time and memory for v vetoes.
    Hazards:    After a missed motion the items behind it were never tried, so they add no cause.
    """
    if result.status is not EpisodeStatus.INCOMPLETE:
        return set()
    if not result.skipped:
        return {NOT_LIFTED}
    if result.steps and result.steps[-1].item.item_id in result.skipped:
        return {MISSED_MOTION}
    last_reason = {v.item_id: str(v.decision.reason) for v in result.vetoes}
    # NEGATIVE SPACE
    assert last_reason.keys() >= set(result.skipped), "item left out without a veto"
    return {last_reason[item_id] for item_id in result.skipped}


def score(system: str, results: Sequence[EpisodeResult]) -> ScoreRow:
    """
    Purpose:    One benchmark row, so all systems are compared by the same rules.
    Input:      system, display name. results, all episodes of that system.
    Output:     ScoreRow; rates in percent of all episodes, density in percent, time in s.
    Complexity: O(n) time, O(n) memory for n episodes.
    Hazards:    ValueError on empty results. Density and time use complete orders only: a
                half-empty bag is not comparable and a ruptured episode stops early.
    """
    # CONTRACT
    if not results:
        raise ValueError(f"{system}: no episodes to score")
    complete = [r for r in results if r.status is EpisodeStatus.COMPLETE]
    ruptured = [r for r in results if r.status is EpisodeStatus.RUPTURED]
    warned = [r for r in results if r.warned_item_ids]
    causes = Counter(cause for r in results for cause in sorted(incomplete_causes(r)))
    return ScoreRow(
        system=system,
        episodes=len(results),
        complete_orders_pct=PERCENT * len(complete) / len(results),
        rupture_rate_pct=PERCENT * len(ruptured) / len(results),
        warning_rate_pct=PERCENT * len(warned) / len(results),
        packing_density_pct=fmean(r.packing_density_pct for r in complete) if complete else None,
        cycle_time_s=fmean(r.cycle_time_s for r in complete) if complete else None,
        replans=sum(r.replans for r in results),
        incomplete_causes="; ".join(f"{cause} {count}" for cause, count in causes.most_common()),
    )


def _show(value: str | float | None) -> str:
    """
    Purpose:    One number format for table and plot, so they never disagree.
    Input:      value, one ScoreRow field.
    Output:     str; floats with one decimal, None as n/a.
    Complexity: O(1) time, O(1) memory.
    Hazards:    None.
    """
    if value is None:
        return NOT_AVAILABLE
    return f"{value:.1f}" if isinstance(value, float) else str(value)


def to_csv(rows: Sequence[ScoreRow]) -> str:
    """
    Purpose:    Machine-readable scoreboard.
    Input:      rows, one per system.
    Output:     CSV text with LF; the header holds the ScoreRow field names.
    Complexity: O(n) time, O(n) memory.
    Hazards:    Has no place for the note, so do not share a stand-in CSV on its own.
    """
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(f.name for f in fields(ScoreRow))
    writer.writerows(map(_show, astuple(row)) for row in rows)
    return out.getvalue()


def to_markdown(rows: Sequence[ScoreRow], title: str, note: str) -> str:
    """
    Purpose:    Scoreboard page for GitHub, with the plot below the table.
    Input:      rows, one per system. title. note, a warning, or "" for none.
    Output:     Markdown text with LF.
    Complexity: O(n) time, O(n) memory.
    Hazards:    Links scoreboard.svg by relative path; keep both files in one folder.
    """
    lines = [f"# {title}", ""]
    if note:
        lines += ["> [!WARNING]", f"> **{' '.join(note.split())}**", ""]
    divider = "|---" + "|---:" * len(TABLE_HEADERS[1:]) + "|"
    lines += [f"| {' | '.join(TABLE_HEADERS)} |", divider]
    for row in rows:
        cells = (_show(value).replace("|", "\\|") for value in astuple(row))
        lines.append(f"| {' | '.join(cells)} |")
    lines += ["", COMPLETE_ONLY_RULE, "", CAUSE_RULE, "", "![Scoreboard plot](scoreboard.svg)", ""]
    return "\n".join(lines)


def _text(x: float, y: float, body: str, size: int, ink: str = INK, bold: bool = False) -> str:
    """
    Purpose:    One escaped SVG text element.
    Input:      x, y, baseline start in px. body, plain text. size in px. ink, hex color. bold.
    Output:     SVG text element.
    Complexity: O(len(body)) time and memory.
    Hazards:    SVG text does not wrap; the caller must leave enough room.
    """
    weight = "bold" if bold else "normal"
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{ink}">'
        f"{escape(body)}</text>"
    )


def _bar(x: float, y: float, width: float) -> str:
    """
    Purpose:    One horizontal bar, square at the baseline and rounded at the data end.
    Input:      x, y, top left corner in px. width in px, >= 0.
    Output:     SVG path element.
    Complexity: O(1) time, O(1) memory.
    Hazards:    None; very short bars get a smaller radius.
    """
    r = min(BAR_RADIUS, width)
    return (
        f'<path fill="{BAR_FILL}" d="M{x} {y}h{width - r:.2f}q{r:.2f} 0 {r:.2f} {BAR_RADIUS}'
        f"v{BAR_HEIGHT - BAR_RADIUS - BAR_RADIUS}q0 {BAR_RADIUS} {-r:.2f} {BAR_RADIUS}"
        f'h{r - width:.2f}z"/>'
    )


def _panel(x: float, y: float, header: str, values: Sequence[float | None], top: float) -> str:
    """
    Purpose:    One small multiple: a metric with one bar and value label per system.
    Input:      x, y, baseline and first bar in px. header. values, one per system.
                top, the value of a full-length bar, > 0.
    Output:     SVG elements, one per line.
    Complexity: O(n) time, O(n) memory.
    Hazards:    A value above top would run into the next panel.
    """
    y_end = y + ROW_PITCH * len(values) - ROW_OVERHANG
    parts = [
        _text(x, y - TEXT_DROP, header, SMALL_SIZE, bold=True),
        f'<path stroke="{BASELINE}" d="M{x} {y - ROW_OVERHANG}V{y_end}"/>',
    ]
    for i, value in enumerate(values):
        row_y = y + i * ROW_PITCH
        width = BAR_MAX * (value or 0.0) / top
        if width:
            parts.append(_bar(x, row_y, width))
        ink = INK_SECONDARY if value is None else INK
        label_x = round(x + width + LABEL_GAP, 1)
        parts.append(_text(label_x, row_y + TEXT_DROP, _show(value), SMALL_SIZE, ink))
    return "\n".join(parts)


def to_svg(rows: Sequence[ScoreRow], title: str, note: str) -> str:
    """
    Purpose:    Summary plot: one panel per metric, one bar per system, same row order in all.
    Input:      rows, one per system. title. note, a warning, or "" for none.
    Output:     SVG text with its own white background, so it reads in light and dark mode.
    Complexity: O(n) time, O(n) memory.
    Hazards:    Names above about 40 characters run into the first panel.
    """
    y = MARGIN
    body = []
    note_lines = textwrap.wrap(note, NOTE_CHARS, break_on_hyphens=False)
    if note_lines:
        height = NOTE_LINE * len(note_lines) + NOTE_PADDING
        body.append(f'<rect width="{WIDTH}" height="{height}" fill="{NOTE_FILL}"/>')
        for i, line in enumerate(note_lines, start=1):
            body.append(_text(MARGIN, i * NOTE_LINE, line, NOTE_SIZE, bold=True))
        y += height
    for line in textwrap.wrap(title, TITLE_CHARS):
        body.append(_text(MARGIN, y + TEXT_DROP, line, TITLE_SIZE, bold=True))
        y += TITLE_BAND
    y += HEADER_BAND
    for i, row in enumerate(rows):
        body.append(_text(MARGIN, y + i * ROW_PITCH + TEXT_DROP, row.system, NAME_SIZE))
    panels = [
        (header, [getattr(row, name) for row in rows], PERCENT)
        for header, name in PERCENT_PANELS.items()
    ]
    times = [row.cycle_time_s for row in rows]
    panels.append(("Cycle time s", times, max((t for t in times if t), default=FALLBACK_SCALE)))
    for i, (header, values, top) in enumerate(panels):
        body.append(_panel(MARGIN + NAME_WIDTH + i * PANEL_PITCH, y, header, values, top))
    y += ROW_PITCH * len(rows) + FOOTER_LINE
    for line in (COMPLETE_ONLY_RULE, SCALE_RULE):
        body.append(_text(MARGIN, y, line, SMALL_SIZE, INK_SECONDARY))
        y += FOOTER_LINE
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {y}" width="{WIDTH}" '
        f'height="{y}" role="img" font-family="{FONT}">'
    )
    background = f'<rect width="{WIDTH}" height="{y}" fill="{SURFACE}"/>'
    return "\n".join([head, f"<title>{escape(title)}</title>", background, *body, "</svg>", ""])


def write_scoreboard(rows: Sequence[ScoreRow], out_dir: Path, title: str, note: str) -> None:
    """
    Purpose:    Saves the scoreboard that the README and the release show.
    Input:      rows, one per system. out_dir, made if missing. title. note, or "" for none.
    Output:     None. Writes scoreboard.csv, scoreboard.md and scoreboard.svg, UTF-8 with LF.
    Complexity: O(n) time, O(n) memory.
    Hazards:    Overwrites older scoreboard files. OSError if out_dir is not writable.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    texts = {
        "scoreboard.csv": to_csv(rows),
        "scoreboard.md": to_markdown(rows, title, note),
        "scoreboard.svg": to_svg(rows, title, note),
    }
    for name, text in texts.items():
        (out_dir / name).write_text(text, encoding="utf-8", newline="\n")
