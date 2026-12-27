"""
test_halt.py
What:  Checks the emergency halt: latch, single stop, refused motion and the JSON report.
"""

import json
from dataclasses import replace

import numpy as np
import pytest

from packing.halt import UNITS, EmergencyHalt, HaltedError, Phase, fault_to_dict, write_report
from packing.schema import ContactSource, FaultReport, ItemClass, Metric, MonitorResult, Status

EGG_FAULT = FaultReport(
    item_id="loose_egg_01",
    cls=ItemClass.LOOSE_EGG,
    tripped_metric=Metric.LATERAL_NORMAL,
    contact_source=ContactSource.GRIPPER,
    value=18.5,
    limit=15.0,
    raw_peak_normal_N=21.0,
    raw_peak_shear_N=3.0,
    time_s=1.25,
)
TOMATO_FAULT = replace(
    EGG_FAULT, item_id="tomato_01", cls=ItemClass.TOMATO, tripped_metric=Metric.SHEAR
)
OK = MonitorResult(Status.OK, {})
WARNING = MonitorResult(Status.WARNING, {})
RUPTURE = MonitorResult(Status.RUPTURE, {}, (EGG_FAULT,))


class Arm:
    """Counts stops and records motion commands."""

    def __init__(self):
        self.stops = 0
        self.commands = []

    def stop(self):
        self.stops += 1


@pytest.fixture
def arm():
    return Arm()


@pytest.fixture
def halt(arm):
    return EmergencyHalt(arm.stop)


def test_ok_and_warning_do_not_halt(arm, halt):
    assert not halt.update(OK, Phase.GRASP)
    assert not halt.update(WARNING, Phase.PLACE)
    halt.check_motion_allowed()
    assert not halt.halted
    assert arm.stops == 0
    assert halt.report() == {"halted": False, "phase": None, "faults": []}


@pytest.mark.parametrize("phase", Phase)
def test_rupture_halts_in_every_phase(arm, halt, phase):
    assert halt.update(RUPTURE, phase)
    assert halt.halted
    assert arm.stops == 1
    assert halt.report()["phase"] == phase.value
    with pytest.raises(HaltedError, match="loose_egg_01.*lateral_normal"):
        halt.check_motion_allowed()


def test_latch_holds_stops_once_and_collects_later_faults(arm, halt):
    halt.update(RUPTURE, Phase.PLACE)
    assert halt.update(OK, Phase.PLACE)
    assert halt.update(MonitorResult(Status.RUPTURE, {}, (TOMATO_FAULT,)), Phase.LIFT)
    assert arm.stops == 1
    report = halt.report()
    assert report["phase"] == "place"
    assert [(f["item_id"], f["phase"]) for f in report["faults"]] == [
        ("loose_egg_01", "place"),
        ("tomato_01", "lift"),
    ]
    with pytest.raises(HaltedError, match="loose_egg_01"):
        halt.check_motion_allowed()


def test_rupture_without_faults_halts(arm, halt):
    assert halt.update(MonitorResult(Status.RUPTURE, {}), Phase.LIFT)
    assert arm.stops == 1
    assert halt.report() == {"halted": True, "phase": "lift", "faults": []}
    with pytest.raises(HaltedError, match="without a fault report"):
        halt.check_motion_allowed()


@pytest.mark.parametrize("status", [Status.OK, Status.WARNING])
def test_faults_without_rupture_status_halt(arm, halt, status):
    assert halt.update(MonitorResult(status, {}, (EGG_FAULT,)), Phase.GRASP)
    assert arm.stops == 1


def test_same_step_faults_keep_the_judges_order(halt):
    halt.update(MonitorResult(Status.RUPTURE, {}, (TOMATO_FAULT, EGG_FAULT)), Phase.LIFT)
    assert [f["item_id"] for f in halt.report()["faults"]] == ["tomato_01", "loose_egg_01"]


def test_latch_is_set_and_faults_kept_when_stop_arm_fails():
    calls = []

    def broken_stop():
        calls.append(halt.halted)
        raise OSError("arm offline")

    halt = EmergencyHalt(broken_stop)
    with pytest.raises(OSError, match="arm offline"):
        halt.update(RUPTURE, Phase.GRASP)
    assert halt.halted
    assert halt.update(OK, Phase.GRASP)
    assert calls == [True]
    assert halt.report()["faults"][0]["item_id"] == "loose_egg_01"
    with pytest.raises(HaltedError):
        halt.check_motion_allowed()


def test_arm_stops_before_faults_are_read():
    events = []

    class LoudFaults(tuple):
        def __iter__(self):
            events.append("faults")
            return super().__iter__()

    halt = EmergencyHalt(lambda: events.append("stop"))
    halt.update(MonitorResult(Status.RUPTURE, {}, LoudFaults((EGG_FAULT,))), Phase.GRASP)
    assert events == ["stop", "faults"]


def test_no_motion_command_after_the_rupture_step(arm, halt):
    results = [OK, WARNING, RUPTURE, OK, OK]
    refused = 0
    for step, result in enumerate(results):
        try:
            halt.check_motion_allowed()
            arm.commands.append(step)
        except HaltedError:
            refused += 1
        halt.update(result, Phase.PLACE)
    rupture_step = results.index(RUPTURE)
    assert arm.commands == list(range(rupture_step + 1))
    assert refused == len(results) - len(arm.commands)
    assert arm.stops == 1


def test_fault_dict_has_the_agreed_keys_and_values():
    assert fault_to_dict(EGG_FAULT) == {
        "item_id": "loose_egg_01",
        "class": "loose_egg",
        "tripped_metric": "lateral_normal",
        "contact_source": "gripper",
        "value": 18.5,
        "limit": 15.0,
        "unit": "N",
        "raw_peak_normal_N": 21.0,
        "raw_peak_shear_N": 3.0,
        "time_s": 1.25,
    }


def test_units():
    assert set(UNITS) == set(Metric)
    special = {Metric.FORCE_RATE: "N/s", Metric.BRUISE_DURATION: "s", Metric.OUT_OF_BOUNDS: None}
    for metric in Metric:
        unit = fault_to_dict(replace(EGG_FAULT, tripped_metric=metric))["unit"]
        assert unit == special.get(metric, "N")


def test_out_of_bounds_keeps_none():
    fault = replace(
        EGG_FAULT, tripped_metric=Metric.OUT_OF_BOUNDS, contact_source=None, value=None, limit=None
    )
    entry = json.loads(json.dumps(fault_to_dict(fault), allow_nan=False))
    assert [entry[k] for k in ("contact_source", "value", "limit", "unit")] == [None] * 4


def test_numpy_and_non_finite_numbers_become_strict_json():
    fault = replace(
        EGG_FAULT,
        value=np.float64("nan"),
        limit=np.float32(15.0),
        raw_peak_normal_N=np.float32("inf"),
        raw_peak_shear_N=float("-inf"),
    )
    entry = fault_to_dict(fault)
    json.dumps(entry, allow_nan=False)
    assert type(entry["limit"]) is float
    assert entry["value"] == "nan"
    assert entry["raw_peak_normal_N"] == "inf"
    assert entry["raw_peak_shear_N"] == "-inf"


def test_write_report_round_trip(tmp_path, halt):
    halt.update(RUPTURE, Phase.GRASP)
    path = tmp_path / "logs" / "run_01" / "halt.json"
    write_report(halt.report(), path)
    text = path.read_bytes().decode("utf-8")
    assert json.loads(text) == halt.report()
    assert text.startswith('{\n    "halted": true')
    assert text.endswith("}\n")
