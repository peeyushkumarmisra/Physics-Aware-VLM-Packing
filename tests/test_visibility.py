"""
test_visibility.py
What:  Checks that released or misplaced items stay hidden, and that deciding code never imports
       the simulator.
"""

import ast
from pathlib import Path

import pytest

from packing.schema import Area, Item, ItemClass, StagedItem, load_params
from packing.visibility import HiddenItemError, StagingView

ROOT = Path(__file__).parents[1]
SRC = ROOT / "src"
PACKING = SRC / "packing"
PROFILES = load_params(ROOT / "params.yaml").profiles
EGG, CAN = "loose_egg_01", "coke_can_01"
# binary-exact numbers, so the edges are exact: x 0.25..0.75, y -0.5..0.0, z 0.5..0.75
AREA = Area(center_m=(0.5, -0.25, 0.5), size_m=(0.5, 0.5, 0.25))
INSIDE = (0.5, -0.25, 0.625)
NAN, INF = float("nan"), float("inf")

FORBIDDEN = ("mujoco", "packing.sim")
DECIDING = sorted((PACKING / "planners").rglob("*.py")) + [
    PACKING / f"{name}.py"
    for name in (
        "orchestrator",
        "placer",
        "staging",
        "judge",
        "schema",
        "visibility",
        "halt",
        "control/lift",
    )
]


class World:
    """Dict-backed stand-in for the simulator that records every pose read."""

    def __init__(self):
        self.items = {
            EGG: StagedItem(Item(EGG, PROFILES[ItemClass.LOOSE_EGG]), INSIDE),
            CAN: StagedItem(Item(CAN, PROFILES[ItemClass.COKE_CAN]), INSIDE),
        }
        self.calls = []

    def move(self, item_id, position):
        self.items[item_id] = StagedItem(self.items[item_id].item, position)

    def read_pose(self, item_id):
        self.calls.append(item_id)
        return self.items[item_id]


@pytest.fixture
def world():
    return World()


@pytest.fixture
def view(world):
    return StagingView(world.read_pose, iter((EGG, CAN)), AREA)


def test_look_returns_the_current_pose(world, view):
    world.move(EGG, (0.375, -0.125, 0.625))
    assert view.look(EGG) is world.items[EGG]


def test_released_item_is_never_read_again(world, view):
    view.look(EGG)
    view.release(EGG)
    view.release(EGG)
    world.calls.clear()
    with pytest.raises(HiddenItemError, match=EGG):
        view.look(EGG)
    assert world.calls == []
    assert view.look_all() == (world.items[CAN],)
    assert world.calls == [CAN]


def test_unknown_ids_are_refused(world, view):
    with pytest.raises(KeyError):
        view.look("ghost_01")
    with pytest.raises(KeyError):
        view.release("ghost_01")
    assert world.calls == []


def test_look_all_keeps_the_constructor_order(world):
    view = StagingView(world.read_pose, (CAN, EGG), AREA)
    assert view.look_all() == (world.items[CAN], world.items[EGG])
    view.release(CAN)
    view.release(EGG)
    assert view.look_all() == ()


@pytest.mark.parametrize("position", [(0.25, -0.5, 0.5), (0.75, 0.0, 0.75)])
def test_edges_belong_to_the_area(world, view, position):
    world.move(EGG, position)
    assert view.look(EGG).position_m == position


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("value", [-7.125, 7.125, NAN, INF, -INF])
def test_outside_or_nan_is_hidden_without_leaking_the_position(world, view, axis, value):
    position = tuple(value if i == axis else p for i, p in enumerate(INSIDE))
    world.move(EGG, position)
    with pytest.raises(HiddenItemError) as error:
        view.look(EGG)
    assert str(error.value) == f"{EGG} is not in the staging area"
    with pytest.raises(HiddenItemError):
        view.look_all()


@pytest.mark.parametrize(
    "position",
    [
        (0.249, -0.25, 0.625),
        (0.751, -0.25, 0.625),
        (0.5, -0.501, 0.625),
        (0.5, 0.001, 0.625),
        (0.5, -0.25, 0.499),
        (0.5, -0.25, 0.751),
    ],
)
def test_just_past_each_face_is_hidden(world, view, position):
    world.move(EGG, position)
    with pytest.raises(HiddenItemError):
        view.look(EGG)


def simulator_imports(source, package):
    """Forbidden names imported by source, a module that lives in the given dotted package."""
    names = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            parents = package.split(".")
            base = parents[: len(parents) - node.level + 1] if node.level else []
            base += [node.module] if node.module else []
            names += [".".join([*base, alias.name]) for alias in node.names]
    return [n for n in names if any(f"{n}.".startswith(f"{bad}.") for bad in FORBIDDEN)]


@pytest.mark.parametrize("path", DECIDING, ids=lambda p: p.relative_to(PACKING).as_posix())
def test_deciding_code_does_not_import_the_simulator(path):
    package = ".".join(path.parent.relative_to(SRC).parts)
    assert simulator_imports(path.read_text(encoding="utf-8"), package) == []


@pytest.mark.parametrize(
    ("source", "package"),
    [
        ("import mujoco", "packing"),
        ("import numpy, mujoco.viewer as v", "packing"),
        ("from mujoco import MjData", "packing"),
        ("import packing.sim.scene", "packing"),
        ("from packing import schema, sim", "packing"),
        ("from packing.sim import scene", "packing"),
        ("from packing.sim.scene import Scene", "packing"),
        ("from . import sim", "packing"),
        ("from .sim import scene", "packing"),
        ("from .. import sim", "packing.planners"),
        ("from ..sim.scene import Scene", "packing.planners"),
        ("def f():\n    import mujoco", "packing"),
    ],
)
def test_scanner_catches_every_import_form(source, package):
    assert simulator_imports(source, package)


@pytest.mark.parametrize(
    "source", ["import numpy", "from packing.schema import Item", "from .simple import sim"]
)
def test_scanner_accepts_harmless_imports(source):
    assert simulator_imports(source, "packing") == []


# names under which the simulator hands out item poses
POSE_NAMES = {"poses", "item_bodies", "staged_item"}


@pytest.mark.parametrize("path", sorted((PACKING / "control").glob("*.py")), ids=lambda p: p.name)
def test_control_code_never_reads_item_poses(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    used = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert not used & POSE_NAMES
