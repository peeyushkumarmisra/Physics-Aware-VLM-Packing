"""
halt.py
What:  Emergency halt: stops the arm on the first rupture, blocks motion, reports what broke.
Core:  fault_to_dict
Shell: EmergencyHalt (per-episode memory, stops the arm), write_report
"""

import json
import math
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path

from packing.schema import FaultReport, Metric, MonitorResult, Status

JSON_INDENT = "    "

UNITS = {
    Metric.TOTAL_NORMAL: "N",
    Metric.AXIAL_NORMAL: "N",
    Metric.LATERAL_NORMAL: "N",
    Metric.PEAK_CONTACT: "N",
    Metric.SHEAR: "N",
    Metric.FORCE_RATE: "N/s",
    Metric.BRUISE_DURATION: "s",
    Metric.OUT_OF_BOUNDS: None,
}


class HaltedError(RuntimeError):
    """A motion command was asked for after the emergency halt."""


# TYPED
class Phase(StrEnum):
    GRASP = "grasp"
    TRANSPORT = "transport"
    PLACE = "place"
    LIFT = "lift"


def _json_number(value: float | None) -> float | str | None:
    """
    Purpose:    Keeps a report writable when the solver blows up.
    Input:      value, Python or numpy float, or None.
    Output:     float, None, or "nan", "inf", "-inf" for values JSON cannot hold.
    Complexity: O(1) time, O(1) memory.
    Hazards:    A reader must expect a string where a number normally is.
    """
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else str(number)


def fault_to_dict(fault: FaultReport) -> dict:
    """
    Purpose:    One fault as a structured record: what broke, by how much, when.
    Input:      fault, FaultReport from the judge. Forces in N, time in s.
    Output:     dict of plain JSON types; unit belongs to value and limit.
    Complexity: O(1) time, O(1) memory.
    Hazards:    KeyError if a new Metric has no entry in UNITS. It holds the true limit, so
                never show it to a planner.
    """
    source = fault.contact_source
    return {
        "item_id": fault.item_id,
        "class": fault.cls.value,
        "tripped_metric": fault.tripped_metric.value,
        "contact_source": None if source is None else source.value,
        "value": _json_number(fault.value),
        "limit": _json_number(fault.limit),
        "unit": UNITS[fault.tripped_metric],
        "raw_peak_normal_N": _json_number(fault.raw_peak_normal_N),
        "raw_peak_shear_N": _json_number(fault.raw_peak_shear_N),
        "time_s": _json_number(fault.time_s),
    }


class EmergencyHalt:
    """Latch of one episode. Once halted it stays halted; make a new one per episode."""

    def __init__(self, stop_arm: Callable[[], None]) -> None:
        """
        Purpose:    Ties the halt to the arm without knowing the simulator.
        Input:      stop_arm, freezes the arm, e.g. position targets = current joint positions.
        Output:     None.
        Complexity: O(1) time, O(1) memory.
        Hazards:    stop_arm must not call check_motion_allowed(); the latch is already set.
        """
        self._stop_arm = stop_arm
        self._halted = False
        self._phase: Phase | None = None
        self._faults: list[tuple[Phase, FaultReport]] = []

    @property
    def halted(self) -> bool:
        """
        Purpose:    Lets the control loop end the episode.
        Input:      None.
        Output:     bool, True from the first rupture on.
        Complexity: O(1) time, O(1) memory.
        Hazards:    None.
        """
        return self._halted

    def update(self, result: MonitorResult, phase: Phase) -> bool:
        """
        Purpose:    Stops the arm in the same physics step in which something broke.
        Input:      result, MonitorResult of this step. phase, what the arm is doing.
        Output:     bool, True if halted now or earlier.
        Complexity: O(f) time, O(f) memory for f new faults.
        Hazards:    Call right after every step_monitor(). An exception from stop_arm passes
                    through; the latch and the faults are kept, but the arm may still move.
        """
        # NEGATIVE SPACE
        broken = result.status == Status.RUPTURE or bool(result.faults)
        first = broken and not self._halted
        try:
            if first:
                self._halted = True
                self._phase = phase
                self._stop_arm()
        finally:
            self._faults.extend((phase, fault) for fault in result.faults)
        return self._halted

    def check_motion_allowed(self) -> None:
        """
        Purpose:    Refuses every motion command after a rupture.
        Input:      None.
        Output:     None.
        Complexity: O(1) time, O(1) memory.
        Hazards:    HaltedError when halted. The controller must call it before each command.
        """
        if not self._halted:
            return
        cause = "rupture without a fault report"
        if self._faults:
            _, fault = self._faults[0]
            cause = f"{fault.item_id} broke on {fault.tripped_metric}"
        raise HaltedError(f"motion refused, halted during {self._phase}: {cause}")

    def report(self) -> dict:
        """
        Purpose:    The structured emergency-halt report of the episode.
        Input:      None.
        Output:     JSON-ready dict: halted, phase of the halt (None if not halted) and faults,
                    oldest first and in the judge's order within a step, each with its phase.
        Complexity: O(f) time, O(f) memory for f faults.
        Hazards:    faults is empty if the judge gave a RUPTURE status without any fault.
        """
        return {
            "halted": self._halted,
            "phase": None if self._phase is None else self._phase.value,
            "faults": [{"phase": p.value, **fault_to_dict(f)} for p, f in self._faults],
        }


def write_report(report: dict, path: Path) -> None:
    """
    Purpose:    Keeps the halt report on disk for the user and the scoreboard.
    Input:      report from EmergencyHalt.report(). path of the .json file.
    Output:     None.
    Complexity: O(f) time, O(f) memory for f faults.
    Hazards:    Overwrites path. OSError if it cannot be written, ValueError on raw NaN or inf.
    """
    text = json.dumps(report, indent=JSON_INDENT, ensure_ascii=False, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
