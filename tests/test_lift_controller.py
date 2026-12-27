"""
test_lift_controller.py
What:  Checks the lift controller against a simple fake bag: a weight on one-sided straps.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from packing.control.lift import LiftController, LiftParams, LiftPhase, load_lift_params
from packing.schema import Status

PARAMS = load_lift_params(Path(__file__).parents[1] / "params.yaml")
PARK = (0.15, 0.0, 0.30)
GATHERED = (0.0, 0.0, 0.55)
WEIGHT_N = 10.0
STRAP_N_PER_M = 2000.0
DT_S = 0.002
MAX_STEPS = 30000
WARNING_STEPS = 5
SNAG_STEPS = 20


def bag_force(z: float) -> tuple[float, float, float]:
    """
    Purpose:    Fake bag: the straps pull once taut, up to the full weight.
    Input:      z, handle height in m.
    Output:     (3,) N, force of the bag on the handle.
    Complexity: O(1) time, O(1) memory.
    Hazards:    Quasi-static, no swinging.
    """
    return (0.0, 0.0, -min(WEIGHT_N, STRAP_N_PER_M * max(0.0, z - GATHERED[2])))


def run(controller, status=lambda c, z: Status.OK, force=lambda c, z: bag_force(z)):
    """
    Purpose:    Closes the loop around the controller until it finishes.
    Input:      controller. status and force, functions of the controller and the handle height.
    Output:     (n, 3) handle references in m, and the n phases.
    Complexity: O(n) time and memory for n steps.
    Hazards:    Fails the test if the controller never finishes.
    """
    position, positions, phases = PARK, [PARK], [controller.phase]
    for _ in range(MAX_STEPS):
        z = position[2]
        position = controller.step(status(controller, z), force(controller, z), DT_S)
        positions.append(position)
        phases.append(controller.phase)
        if controller.finished:
            return np.array(positions), phases
    pytest.fail(f"still in {controller.phase} after {MAX_STEPS} steps")


def make(params: LiftParams = PARAMS) -> LiftController:
    return LiftController(params, PARK, GATHERED, WEIGHT_N)


def top_speed(positions: np.ndarray, phases: list[LiftPhase], phase: LiftPhase) -> float:
    speed = np.diff(positions[:, 2]) / DT_S
    return max(v for v, p in zip(speed, phases[1:], strict=True) if p is phase)


def assert_accel_within_limit(positions: np.ndarray) -> None:
    accel = np.linalg.norm(np.diff(positions, n=2, axis=0), axis=1) / DT_S**2
    assert accel.max() <= PARAMS.max_accel_m_per_s2 * (1 + 1e-3)


def test_nominal_lift_visits_all_phases_and_reaches_height():
    controller = make()
    positions, phases = run(controller)
    assert list(dict.fromkeys(phases)) == [
        LiftPhase.GATHER,
        LiftPhase.PRETENSION,
        LiftPhase.SETTLE,
        LiftPhase.LIFT,
        LiftPhase.HOLD,
        LiftPhase.LIFTED,
    ]
    start = positions[phases.index(LiftPhase.LIFT)]
    assert positions[-1] - start == pytest.approx([0, 0, PARAMS.lift_height_m], abs=1e-4)
    assert controller.yields == 0
    assert_accel_within_limit(positions)


def test_pretension_waits_for_load():
    _, phases = run(make())
    positions, slack_phases = run(make(), force=lambda c, z: (0.0, 0.0, 0.0))
    settle = slack_phases.index(LiftPhase.SETTLE)
    travelled = positions[settle][2] - GATHERED[2]
    assert travelled == pytest.approx(PARAMS.max_tension_travel_m, abs=1e-4)
    assert phases.count(LiftPhase.PRETENSION) < slack_phases.count(LiftPhase.PRETENSION)


def test_warning_backs_off_then_resumes_slower_and_finishes():
    warned = []

    def status(controller, z):
        if (
            controller.phase is LiftPhase.LIFT
            and z > GATHERED[2] + 0.05
            and len(warned) < WARNING_STEPS
        ):
            warned.append(z)
            return Status.WARNING
        return Status.OK

    controller = make()
    positions, phases = run(controller, status=status)
    assert controller.phase is LiftPhase.LIFTED
    assert controller.yields == 1
    lift_z = positions[[p is LiftPhase.LIFT for p in phases], 2]
    peak = next(i for i in range(1, len(lift_z)) if lift_z[i] < lift_z[i - 1])
    assert lift_z[peak:].min() <= lift_z[peak - 1] - PARAMS.yield_distance_m
    speed = np.diff(lift_z[peak:]) / DT_S
    assert speed.max() == pytest.approx(PARAMS.lift_speed_m_per_s * PARAMS.slowdown, rel=1e-3)
    assert_accel_within_limit(positions)


def test_warning_while_holding_goes_back_up_and_finishes():
    seen = []

    def status(controller, z):
        if controller.phase is LiftPhase.HOLD and not seen:
            seen.append(z)
            return Status.WARNING
        return Status.OK

    controller = make()
    positions, _ = run(controller, status=status)
    assert controller.phase is LiftPhase.LIFTED
    assert positions[-1][2] == pytest.approx(seen[0], abs=1e-4)


def test_lasting_warning_puts_the_bag_down():
    controller = make()
    positions, _ = run(
        controller, status=lambda c, z: Status.WARNING if z > GATHERED[2] + 0.02 else Status.OK
    )
    assert controller.phase is LiftPhase.LOWERED
    assert controller.yields == PARAMS.max_yields
    assert positions[-1] == pytest.approx(GATHERED, abs=1e-4)

    stuck = make()
    run(stuck, status=lambda c, z: Status(Status.OK if c.phase == "gather" else Status.WARNING))
    assert stuck.phase is LiftPhase.LOWERED


def test_rupture_freezes_at_once():
    controller = make()
    while controller.phase is not LiftPhase.LIFT:
        last = controller.step(Status.OK, bag_force(GATHERED[2] + 1.0), DT_S)
    frozen = controller.step(Status.RUPTURE, bag_force(last[2]), DT_S)
    assert frozen == last
    assert controller.phase is LiftPhase.HALTED
    assert controller.finished
    assert controller.step(Status.OK, (50.0, 0.0, 0.0), DT_S) == last


def test_snag_force_yields():
    snag_z = GATHERED[2] + 0.06
    snags = []

    def force(controller, z):
        if z > snag_z and len(snags) < SNAG_STEPS:
            snags.append(z)
            return (0.0, 0.0, -2 * WEIGHT_N)
        return bag_force(z)

    controller = make()
    run(controller, force=force)
    assert controller.phase is LiftPhase.LIFTED
    assert controller.yields == 1


def test_lateral_force_moves_the_handle_its_way_and_back():
    controller = make(replace(PARAMS, hold_s=100.0))
    while controller.phase is not LiftPhase.HOLD:
        controller.step(Status.OK, bag_force(GATHERED[2] + 1.0), DT_S)

    def x_after(fx: float) -> float:
        for _ in range(2000):
            position = controller.step(Status.OK, (fx, 0.0, -WEIGHT_N), DT_S)
        return position[0]

    pull = PARAMS.lateral_deadband_N + 4.0
    expected = 4.0 / PARAMS.virtual_stiffness_N_per_m
    assert x_after(pull) == pytest.approx(expected, rel=0.01)
    assert x_after(-100.0) == pytest.approx(-PARAMS.max_offset_m, rel=0.01)
    assert x_after(PARAMS.lateral_deadband_N / 2) == pytest.approx(0.0, abs=1e-4)


def test_bad_input_is_refused():
    with pytest.raises(ValueError, match="weight"):
        LiftController(PARAMS, PARK, GATHERED, 0.0)
    with pytest.raises(ValueError, match="finite"):
        LiftController(PARAMS, (float("nan"), 0.0, 0.0), GATHERED, WEIGHT_N)
    with pytest.raises(ValueError, match="dt"):
        make().step(Status.OK, (0.0, 0.0, 0.0), 0.0)
    with pytest.raises(ValueError, match="force"):
        make().step(Status.OK, (0.0, float("nan"), 0.0), DT_S)
    with pytest.raises(ValueError, match="slowdown"):
        replace(PARAMS, slowdown=1.5)
    with pytest.raises(ValueError, match="max_accel"):
        replace(PARAMS, max_accel_m_per_s2=0.0)
