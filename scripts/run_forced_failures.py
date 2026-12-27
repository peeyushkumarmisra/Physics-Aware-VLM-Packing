"""
run_forced_failures.py
What:  Runs every forced failure in MuJoCo, logs a table and writes one JSON report per failure.
Core:  describe
Shell: main
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from packing.control.lift import load_lift_params  # noqa: E402
from packing.halt import EmergencyHalt, Phase, write_report  # noqa: E402
from packing.judge import PhysicsJudge  # noqa: E402
from packing.schema import load_params, sample_true_limits  # noqa: E402
from packing.sim.bag import load_bag_params  # noqa: E402
from packing.sim.failure_bench import (  # noqa: E402
    ISOLATED,
    REALISTIC,
    bench_items,
    culprit_id,
    hold_position,
    load_bench_params,
    run_failure,
)
from packing.sim.lift_rig import LiftRig, load_rig_params, packed_items  # noqa: E402
from packing.sim.params import load_sim_params  # noqa: E402

log = logging.getLogger("run_forced_failures")


def describe(report: dict) -> str:
    """
    Purpose:    One line that says what broke.
    Input:      report from EmergencyHalt.report().
    Output:     str, all items that broke in the halting step.
    Complexity: O(f) time and memory for f faults.
    Hazards:    None.
    """
    if not report["halted"]:
        return "nothing broke"
    parts = []
    for fault in report["faults"]:
        text = f"{fault['item_id']} {fault['tripped_metric']} from {fault['contact_source']}"
        if isinstance(fault["value"], float) and isinstance(fault["limit"], float):
            text += f", {fault['value']:.2f} over {fault['limit']:.2f} {fault['unit']}"
        parts.append(f"{text} at {fault['time_s']:.3f} s")
    return "; ".join(parts)


def main() -> None:
    """
    Purpose:    Shows what really breaks, without a pass or fail for the realistic cases.
    Input:      Command line: --seed draws the hidden limits, --out is the report folder.
    Output:     None. Logs one line per failure and writes JSON files.
    Complexity: One short simulation per failure plus one lift.
    Hazards:    Overwrites reports of the same seed.
    """
    parser = argparse.ArgumentParser(description="Forced failures in MuJoCo")
    parser.add_argument("--seed", type=int, default=0, help="draws the hidden item limits")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "forced_failures")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    path = ROOT / "params.yaml"
    params, bag, rig_params = load_params(path), load_bag_params(path), load_rig_params(path)
    sim, bench, lift = load_sim_params(path), load_bench_params(path), load_lift_params(path)
    out = args.out / f"seed_{args.seed}"
    for title, failures in (("One metric at a time", ISOLATED), ("All limits real", REALISTIC)):
        log.info("\n%s", title)
        for failure in failures:
            items = [p.item for p in bench_items(failure, params, bench)]
            limits = sample_true_limits(
                items, params.limit_spread, np.random.default_rng(args.seed)
            )
            report = run_failure(failure, params, sim, bag, rig_params, bench, limits)
            write_report(report, out / f"{failure.name.replace(' ', '_')}.json")
            wanted = f"{culprit_id(failure)} {failure.metric or 'any metric'}"
            log.info(
                "%-26s expected %s\n%26s got      %s", failure.name, wanted, "", describe(report)
            )

    log.info("\nBag pinch during the lift")
    placed = packed_items(params, rig_params)
    limits = sample_true_limits(
        [p.item for p in placed], params.limit_spread, np.random.default_rng(args.seed)
    )
    rig = LiftRig(params, sim, bag, rig_params, placed, PhysicsJudge(params), limits)
    rig.settle()
    halt = EmergencyHalt(lambda: hold_position(rig))
    rig.world.halt, rig.world.phase = halt, Phase.LIFT
    result = rig.lift(lift, bench.pinch_torque_N_m)
    write_report(halt.report(), out / "bag_pinch.json")
    log.info("lift ended as %s: %s", result.phase, describe(halt.report()))
    log.info("\nReports are in %s", out)


if __name__ == "__main__":
    main()
