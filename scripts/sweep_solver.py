"""
sweep_solver.py
What:  Checks the contact physics before anyone trusts a force: does a resting item weigh m * g,
       how high is the touchdown spike, and which nominal limit would it reach first?
Usage: PYTHONPATH=src python3 scripts/sweep_solver.py
Core:  windowed, limit_shares, squeeze_shares
Shell: drop, main
"""

import csv
import itertools
import math
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from statistics import fmean

import mujoco
import numpy as np

from packing.schema import (
    Contact,
    ContactSource,
    Item,
    Limits,
    Metric,
    Params,
    PlacedItem,
    TargetPose,
    load_params,
)
from packing.sim.params import SimParams, load_sim_params
from packing.sim.scene import build_scene
from packing.sim.sensors import SensorAdapter

ROOT = Path(__file__).parents[1]
OUT = ROOT / "runs" / "sweep" / "solver_sweep.csv"


def windowed(values: Sequence[float], size: int) -> np.ndarray:
    """
    Purpose:    Same smoothing as the judge, so the sweep sees what step_monitor() would see.
    Input:      values, one per physics step. size of the window in steps.
    Output:     (n,) float64, mean over the last size steps; the time before counts as zero.
    Complexity: O(n) time and memory.
    Hazards:    ValueError if size is below 1.
    """
    # CONTRACT
    if size < 1:
        raise ValueError("the window needs at least one step")
    total = np.concatenate([np.zeros(size), np.cumsum(values)])
    return (total[size:] - total[:-size]) / size


def limit_shares(contacts: Sequence[Contact], limits: Limits, axis: np.ndarray) -> dict:
    """
    Purpose:    Loads of one moment as shares of the nominal limits; 1.0 is a rupture.
    Input:      contacts on one item. limits. axis (3,), the item's long axis in the world.
    Output:     Metric -> share, only for limits the item has.
    Complexity: O(contacts) time, O(1) memory.
    Hazards:    Not windowed.
    """
    force = [c.normal_force_N for c in contacts]
    axial = [abs(float(np.dot(c.normal_world, axis))) for c in contacts]
    loads = {
        Metric.TOTAL_NORMAL: sum(force),
        Metric.AXIAL_NORMAL: sum(f * a for f, a in zip(force, axial, strict=True)),
        Metric.LATERAL_NORMAL: sum(
            f * math.sqrt(max(0.0, 1 - a**2)) for f, a in zip(force, axial, strict=True)
        ),
        Metric.PEAK_CONTACT: max(force, default=0.0),
        Metric.SHEAR: max((c.shear_force_N for c in contacts), default=0.0),
    }
    return {m: v / limits.get(m) for m, v in loads.items() if limits.get(m) is not None}


def squeeze_shares(limits: Limits, fingers: int) -> dict[str, Metric]:
    """
    Purpose:    Shows whether the limits fit together: which one trips first when the item is
                squeezed at both ends, at two sides, or by all fingers.
    Input:      limits. fingers of the hand.
    Output:     Name of the squeeze -> metric that reaches its limit first.
    Complexity: O(fingers) time and memory.
    Hazards:    A limit that never comes first anywhere is useless.
    """
    around = [2 * math.pi * i / fingers for i in range(fingers)]
    squeezes = {
        "both ends": [(0, 0, 1), (0, 0, -1)],
        "two sides": [(1, 0, 0), (-1, 0, 0)],
        "all fingers": [(math.cos(a), math.sin(a), 0) for a in around],
        "one contact on top": [(0, 0, 1)],
    }
    first = {}
    for name, normals in squeezes.items():
        contacts = [Contact(n, 1.0, 0.0, ContactSource.GRIPPER) for n in normals]
        shares = limit_shares(contacts, limits, np.array([0.0, 0.0, 1.0]))
        first[name] = max(shares, key=shares.get)
    return first


def drop(params: Params, sim: SimParams, item: Item, speed: float, below: Item | None) -> dict:
    """
    Purpose:    One touchdown: on the table, or on top of another item.
    Input:      params, sim with the settings under test. item. speed at touchdown in m/s.
                below, item it lands on, or None.
    Output:     Row for the table: resting load as a share of m * g, spikes, first limit.
    Complexity: O(drop_time / timestep) physics steps.
    Hazards:    On a round top the item may roll off; then rest_ratio is far from 1. The item
                starts one step above the surface, so speed is the touchdown speed.
    """
    bottom, packed = 0.0, []
    if below is not None:
        half = below.profile.half_extents_m[2]
        packed, bottom = [PlacedItem(below, TargetPose(0.0, 0.0, half))], 2 * half
    height = bottom + item.profile.half_extents_m[2] + speed * sim.solver.timestep_s
    scene = build_scene(
        params, sim, (), [*packed, PlacedItem(item, TargetPose(0, 0, height))], with_arm=False
    )
    data, sensors = mujoco.MjData(scene.model), SensorAdapter(scene)
    body = scene.item_bodies[item.item_id]
    data.qvel[scene.model.body_dofadr[body] + 2] = -speed
    limits = item.profile.nominal_limits
    forces, shares = [], []
    for _ in range(round(sim.sweep.drop_time_s / sim.solver.timestep_s)):
        mujoco.mj_step(scene.model, data)
        contacts = sensors.read(data).contacts[item.item_id]
        forces.append(sum(c.normal_force_N for c in contacts))
        shares.append(limit_shares(contacts, limits, data.xmat[body].reshape(3, 3)[:, 2]))
    window = max(1, round(params.monitor.window_s / sim.solver.timestep_s))
    smooth = windowed(forces, window)
    rate = np.abs(smooth[window:] - smooth[:-window]).max() / params.monitor.window_s
    worst = {m: float(windowed([s[m] for s in shares], window).max()) for m in shares[0]}
    worst[Metric.FORCE_RATE] = float(rate) / limits.max_force_rate_N_per_s
    first = max(worst, key=worst.get)
    weight = item.profile.mass_kg * params.gravity_m_per_s2
    estimate = speed * math.sqrt(item.profile.stiffness_N_per_m * item.profile.mass_kg)
    resting = forces[-max(1, round(len(forces) * sim.sweep.rest_share)) :]
    return {
        "rest_ratio": fmean(resting) / weight,
        "rest_wobble": (max(resting) - min(resting)) / weight,
        "raw_peak_N": max(forces),
        "window_peak_N": float(smooth.max()),
        "estimate_N": estimate,
        "peak_over_estimate": max(forces) / (estimate + weight),
        "first_metric": first.value,
        "first_share": worst[first],
    }


def main() -> None:
    """
    Purpose:    Table for choosing the solver block and the force limits in params.yaml.
    Input:      None.
    Output:     runs/sweep/solver_sweep.csv, and the settings sorted by quality on stdout.
    Complexity: O(settings * items) drops.
    Hazards:    A setting with the time constant floor active is softer than the item's
                stiffness; the column floor_active marks it. The stacking drops land on the
                stiffest item, the can, because its flat top is a fair support.
    """
    params, base = load_params(ROOT / "params.yaml"), load_sim_params(ROOT / "params.yaml")
    speed = params.planning.approach_speeds_m_per_s[0]
    items = [Item(f"{cls}_01", profile) for cls, profile in params.profiles.items()]
    support = max(items, key=lambda item: item.profile.stiffness_N_per_m)
    sweep, rows, quality = base.sweep, [], []
    settings = itertools.product(
        sweep.timesteps_s, sweep.damping_ratios, sweep.impedances, sweep.condims
    )
    for timestep, damping, impedance, condim in settings:
        solver = replace(
            base.solver,
            timestep_s=timestep,
            contact_damping_ratio=damping,
            solimp=(*impedance, *base.solver.solimp[2:]),
            condim=condim,
        )
        sim, errors = replace(base, solver=solver), []
        name = {"dt": timestep, "damping": damping, "dmin": impedance[0], "condim": condim}
        for item, on in itertools.product(items, (None, support)):
            if on is not None and item is support:
                continue
            row = drop(params, sim, item, speed, on)
            stiff = math.sqrt(item.profile.mass_kg / item.profile.stiffness_N_per_m) / damping
            rows.append(
                {
                    **name,
                    "item": item.profile.cls.value,
                    "lands_on": "table" if on is None else on.profile.cls.value,
                    "floor_active": stiff < 2 * timestep,
                    **row,
                }
            )
            if on is None:
                spike = abs(row["peak_over_estimate"] - 1)
                errors.append((abs(row["rest_ratio"] - 1), spike, row["first_share"]))
        rest, spike, share = (max(column) for column in zip(*errors, strict=True))
        quality.append((rest + spike, name, rest, spike, share))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print("worst item on the table, best settings first")
    print("rest = error of the resting load, spike = error of the v * sqrt(k * m) estimate,")
    print("share = closest any item came to a nominal limit; 1.0 or more is a false trip")
    for _, name, rest, spike, share in sorted(quality, key=lambda q: q[0]):
        label = "  ".join(f"{k} {v}" for k, v in name.items())
        print(f"{label:50s} rest {rest:.3f}  spike {spike:.3f}  share {share:.2f}")
    print("\nwhich nominal limit trips first when squeezed")
    for item in items:
        first = squeeze_shares(item.profile.nominal_limits, base.gripper.fingers)
        print(f"{item.profile.cls:14s}" + "  ".join(f"{k}: {m.value}" for k, m in first.items()))
    print(f"\nall drops: {OUT}")


if __name__ == "__main__":
    main()
