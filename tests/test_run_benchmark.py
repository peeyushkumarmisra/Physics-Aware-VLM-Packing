"""
test_run_benchmark.py
What:  Smoke test of the one-command benchmark, on the stand-in executor and without a key.
"""

import csv
import runpy
from pathlib import Path

import pytest

from packing.benchmark.episodes import load_benchmark_params, make_episodes
from packing.benchmark.runner import choose_systems, make_standin, run_systems
from packing.benchmark.standin import PlaceholderPlanner, StandInExecutor
from packing.planners.gemini import GeminiPlanner
from packing.schema import Item, ItemClass, PackStep, StagedItem, Status, TargetPose, load_params

ROOT = Path(__file__).parents[1]
PARAMS = load_params(ROOT / "params.yaml")


def run(*args):
    runpy.run_path(str(ROOT / "scripts" / "run_benchmark.py"))["main"](args)


def test_smoke_run_is_repeatable_and_marked_as_standin(tmp_path):
    for name in ("a", "b"):
        run("--executor", "standin", "--smoke", "--out", str(tmp_path / name))
    for name in ("scoreboard.csv", "scoreboard.md", "scoreboard.svg"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    assert "STAND-IN RUN" in (tmp_path / "a" / "scoreboard.md").read_text(encoding="utf-8")
    assert "STAND-IN RUN" in (tmp_path / "a" / "scoreboard.svg").read_text(encoding="utf-8")
    with (tmp_path / "a" / "scoreboard.csv").open(encoding="utf-8") as file:
        systems = [row["system"] for row in csv.DictReader(file)]
    assert systems[:3] == ["Rule-Based", "Binary-Fragile", "Rule-Based + PhysicsJudge"]


def test_missing_policy_is_named(tmp_path, capsys):
    with pytest.raises(SystemExit):
        run("--executor", "sim", "--policy", str(tmp_path / "missing.pt"))
    assert "no trained policy" in capsys.readouterr().err


def test_placeholders_never_carry_geminis_name(tmp_path, monkeypatch):
    monkeypatch.setattr(GeminiPlanner, "__init__", lambda self, _: None)
    monkeypatch.setattr(GeminiPlanner, "cache_dir", tmp_path, raising=False)
    monkeypatch.setattr(GeminiPlanner, "client", None, raising=False)
    run("--executor", "standin", "--smoke", "--out", str(tmp_path / "out"))
    assert "Cached Gemini" not in (tmp_path / "out" / "scoreboard.csv").read_text(encoding="utf-8")


def test_standin_uses_the_true_limits():
    can = Item("coke_can_01", PARAMS.profiles[ItemClass.COKE_CAN])
    pose = TargetPose(0.0, 0.0, can.profile.half_extents_m[-1])
    step = PackStep(can, StagedItem(can, (0.0, 0.0, 0.0)), pose, 0.1)
    nominal = can.profile.nominal_limits
    assert StandInExecutor(PARAMS, {can.item_id: nominal}).execute(step).status is Status.OK
    weak = type(nominal)(400.0, 0.001, 100.0, 10000.0, 30.0)
    outcome = StandInExecutor(PARAMS, {can.item_id: weak}).execute(step)
    assert outcome.status is Status.RUPTURE
    assert outcome.faults[0].item_id == can.item_id


def test_parallel_run_gives_the_same_rows():
    bench = load_benchmark_params(ROOT / "params.yaml")
    systems = choose_systems(PlaceholderPlanner(), "Placeholder", None)
    episodes = make_episodes(PARAMS, bench)[:2]
    alone, shared = (
        run_systems(systems, episodes, PARAMS, bench, make_standin, workers) for workers in (1, 2)
    )
    assert alone == shared
    assert [row.system for row in alone] == [system.name for system in systems]


def test_failed_simulation_names_the_episode():
    def broken(*_):
        raise RuntimeError("solver blew up")

    bench = load_benchmark_params(ROOT / "params.yaml")
    systems = choose_systems(PlaceholderPlanner(), "Placeholder", None)
    with pytest.raises(RuntimeError, match="Rule-Based, set00_rep00: solver blew up"):
        run_systems(systems, make_episodes(PARAMS, bench)[:1], PARAMS, bench, broken, 1)
