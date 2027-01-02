"""
test_dry_run.py
What:  V1 exit check: real planners, placer and judge pack random orders without MuJoCo.
"""

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from packing.schema import load_params

ROOT = Path(__file__).parents[1]
PARAMS = load_params(ROOT / "params.yaml")


@pytest.fixture
def dry_run(monkeypatch, capsys):
    def run(planner):
        script = str(ROOT / "scripts" / "dry_run.py")
        monkeypatch.setattr(sys, "argv", [script, "--planner", planner, "--seed", "1"])
        runpy.run_path(script, run_name="__main__")
        return json.loads(capsys.readouterr().out)

    return run


def test_cached_plan_packs_the_whole_order(dry_run):
    result = dry_run("cached")
    assert result["status"] == "complete"
    assert len({s["item_id"] for s in result["steps"]}) == len(PARAMS.profiles)


@pytest.mark.parametrize("planner", ["rule", "binary"])
def test_baselines_account_for_every_item(dry_run, planner):
    # heaviest-first may leave no room for the wide paper roll; that is a result, not a bug
    result = dry_run(planner)
    seen = [s["item_id"] for s in result["steps"]] + result["skipped"]
    assert len(seen) == len(set(seen)) == len(PARAMS.profiles)
    assert result["status"] == ("incomplete" if result["skipped"] else "complete")


def test_core_never_imports_mujoco_or_gemini():
    code = (
        "import sys, packing.orchestrator, packing.staging, packing.planners.gemini\n"
        "print(sorted(m for m in sys.modules if m.split('.')[0] in ('mujoco', 'google')))"
    )
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == "[]"
