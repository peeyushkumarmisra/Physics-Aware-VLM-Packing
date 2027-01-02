"""
pictures.py
What:  Labelled pictures of messy tables. The simulator knows every pixel, so nobody labels.
Core:  keep_visible
Shell: load_picture_params, move_to_view, make_table, make_table_pictures, save_picture,
       load_picture
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
import yaml

from packing.control.robot import Robot
from packing.schema import Area, Item, Params
from packing.sim.camera import WristCamera
from packing.sim.messy import Mess, MessyTable, TableParams, drop_items
from packing.sim.params import SimParams, read_block
from packing.sim.scene import Scene


# TYPED
class Group(StrEnum):
    """Which pictures the detector learns from, and which it must never see while it learns."""

    TRAIN = "train"
    VAL = "val"
    TEST = "test"


# TYPED
@dataclass(frozen=True)
class PictureParams:
    """tunable.pictures of params.yaml."""

    seed: int
    tables: dict[str, int]
    views_per_table: int
    items_per_table: tuple[int, int]
    view_height_m: float
    view_spread_m: tuple[float, float, float]
    view_tries: int
    light_range: tuple[float, float]
    color_spread: float
    table_color_range: tuple[float, float]
    min_item_px: int
    workers: int


@dataclass(frozen=True, eq=False)
class LabelledPicture:
    """
    rgb:    (h, w, 3) uint8.
    labels: (h, w) uint8, 0 for background, k for the item names[k - 1].
    mess:   level of the table, so the score can be split by level.
    """

    rgb: np.ndarray
    labels: np.ndarray
    names: tuple[str, ...]
    mess: Mess


def load_picture_params(path: str | Path) -> PictureParams:
    """
    Purpose:    Size, seed and variety of the training pictures.
    Input:      path to params.yaml.
    Output:     PictureParams, validated.
    Complexity: O(file size) time and memory.
    Hazards:    KeyError or TypeError on missing or unknown keys, ValueError on bad values.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    params = read_block(raw["tunable"]["pictures"], PictureParams)
    # CONTRACT
    if set(params.tables) != set(Group):
        raise ValueError(f"tables needs exactly these groups: {', '.join(Group)}")
    fewest, most = params.items_per_table
    if not 0 < fewest <= most:
        raise ValueError("items_per_table must go from a positive number to a larger one")
    return params


def keep_visible(
    truth: np.ndarray, names: Sequence[str], min_px: int
) -> tuple[np.ndarray, tuple[str, ...]]:
    """
    Purpose:    Drops slivers at the picture edge, which nobody could name.
    Input:      truth (h, w) int, position in names, -1 for background. names of all items on
                the table. min_px, fewest pixels that count as visible.
    Output:     labels and names as in LabelledPicture.
    Complexity: O(items * pixels) time, O(pixels) memory.
    Hazards:    A dropped item is still in the picture, as unlabelled background.
    """
    labels, kept = np.zeros(truth.shape, np.uint8), []
    for number, name in enumerate(names):
        mask = truth == number
        if mask.sum() >= min_px:
            kept.append(name)
            labels[mask] = len(kept)
    return labels, tuple(kept)


def _recolor(scene: Scene, pictures: PictureParams, rng: np.random.Generator) -> None:
    """
    Purpose:    New light and slightly new colours per table, so the detector learns the objects
                and not one shade.
    Input:      scene to change. pictures, ranges. rng.
    Output:     None. Changes colours and light of the model.
    Complexity: O(items) time and memory.
    Hazards:    Too much spread makes an egg and an onion look alike.
    """
    model = scene.model
    for item_id in scene.items:
        color = model.geom(item_id).rgba
        shade = rng.normal(0, pictures.color_spread, color[:-1].shape)
        color[:-1] = np.clip(color[:-1] + shade, 0, 1)
    table = model.geom("table").rgba
    table[:-1] = rng.uniform(*pictures.table_color_range, table[:-1].shape)
    model.light_diffuse[:] *= rng.uniform(*pictures.light_range)


def move_to_view(
    robot: Robot, area: Area, pictures: PictureParams, rng: np.random.Generator
) -> None:
    """
    Purpose:    Random view from above, so the detector works wherever the arm stops to look.
    Input:      robot. area, staging area. pictures, height and spread. rng.
    Output:     None. Moves the arm of the simulation in one jump.
    Complexity: O(tries) inverse kinematics.
    Hazards:    ValueError if the arm reached none of the tried views.
    """
    middle = np.add(area.center_m, (0, 0, pictures.view_height_m))
    for _ in range(pictures.view_tries):
        offset = rng.uniform(-1, 1, len(middle)) * pictures.view_spread_m
        try:
            robot.reset(tuple((middle + offset).tolist()), rng.uniform(-np.pi, np.pi))
        except ValueError:
            continue
        return
    raise ValueError(f"none of {pictures.view_tries} views is within reach")


def make_table(
    params: Params,
    sim: SimParams,
    table: TableParams,
    pictures: PictureParams,
    rng: np.random.Generator,
) -> tuple[MessyTable, Mess]:
    """
    Purpose:    One random messy table, the same kind for training and for every check.
    Input:      params, sim, table, pictures. rng, seeded per table.
    Output:     MessyTable with new colours, and its level.
    Complexity: One dropped table.
    Hazards:    Items are drawn by position in objects.csv: a new row changes the tables.
    """
    count = rng.integers(*pictures.items_per_table, endpoint=True)
    names = rng.choice(list(params.profiles), count).tolist()
    items = [Item(f"item_{i:02d}", params.profiles[name]) for i, name in enumerate(names)]
    mess = Mess(rng.choice(list(Mess)))
    messy = drop_items(params, sim, table, items, mess, rng)
    _recolor(messy.scene, pictures, rng)
    return messy, mess


def make_table_pictures(
    params: Params,
    sim: SimParams,
    table: TableParams,
    pictures: PictureParams,
    group: Group,
    number: int,
) -> list[LabelledPicture]:
    """
    Purpose:    All pictures of one messy table with random items at a random level.
    Input:      params, sim, table, pictures. group and number, which table it is.
    Output:     views_per_table LabelledPictures.
    Complexity: One dropped table, plus three drawings per view.
    Hazards:    Each table has its own random numbers, so no test table is ever a training table.
                Items are drawn by position in objects.csv: a new row changes the pictures.
    """
    seed = np.random.SeedSequence(pictures.seed, spawn_key=(list(Group).index(group), number))
    rng = np.random.default_rng(seed)
    messy, mess = make_table(params, sim, table, pictures, rng)
    names = [item.profile.cls for item in messy.scene.items.values()]
    shots = []
    with WristCamera(messy.scene, sim.camera) as camera:
        for _ in range(pictures.views_per_table):
            move_to_view(messy.robot, params.staging_area, pictures, rng)
            truth = camera.true_items(messy.data)
            labels, kept = keep_visible(truth, names, pictures.min_item_px)
            shots.append(LabelledPicture(camera.shoot(messy.data).rgb, labels, kept, mess))
    return shots


def save_picture(path: Path, picture: LabelledPicture) -> None:
    """
    Purpose:    Keeps one labelled picture on disk for training.
    Input:      path ending in .npz. picture.
    Output:     None. Writes the file.
    Complexity: O(pixels) time and memory.
    Hazards:    Overwrites an existing file. Names are stored as text, so a new row order in
                objects.csv does not mix up old labels.
    """
    np.savez_compressed(
        path,
        rgb=picture.rgb,
        labels=picture.labels,
        names=np.array(picture.names, dtype=str),
        mess=int(picture.mess),
    )


def load_picture(path: Path) -> LabelledPicture:
    """
    Purpose:    Reads back what save_picture() wrote.
    Input:      path to the .npz file.
    Output:     LabelledPicture.
    Complexity: O(pixels) time and memory.
    Hazards:    KeyError if the file comes from something else.
    """
    with np.load(path) as file:
        return LabelledPicture(
            file["rgb"], file["labels"], tuple(file["names"].tolist()), Mess(int(file["mess"]))
        )
