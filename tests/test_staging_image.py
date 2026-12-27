"""
test_staging_image.py
What:  Checks the staging picture: valid PNG, repeatable, and it shows every item where it lies.
"""

import struct
import zlib
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from packing.benchmark.staging_image import (
    IMAGE_HEIGHT_PX,
    IMAGE_WIDTH_PX,
    PNG_SIGNATURE,
    render_staging,
)
from packing.schema import Item, ItemClass, StagedItem, load_params

PARAMS = load_params(Path(__file__).parents[1] / "params.yaml")
AREA = PARAMS.staging_area
OFFSETS_M = {
    ItemClass.LOOSE_EGG: (-0.20, -0.10),
    ItemClass.TOMATO: (-0.05, -0.12),
    ItemClass.ONION: (0.12, -0.10),
    ItemClass.TOILET_PAPER: (-0.12, 0.09),
    ItemClass.COKE_CAN: (0.15, 0.08),
}
MOVE_M = 0.03
MIN_ITEM_PX = 200


@pytest.fixture(scope="module", autouse=True)
def _gl_backend():
    """
    Purpose:    Keeps plain `pytest` green on machines where MuJoCo cannot draw.
    Input:      None.
    Output:     None; skips the module if an empty scene cannot get a GL context.
    Complexity: O(1) time, O(1) memory.
    Hazards:    Each backend fails with its own error type, hence the broad except. Only an
                empty scene is tried, so errors in staging_image.py still fail the tests.
    """
    try:
        mujoco.Renderer(mujoco.MjSpec().compile()).close()
    except Exception as error:
        pytest.skip(f"no headless GL backend, try MUJOCO_GL=egl: {error}")


def _stage(cls: ItemClass) -> StagedItem:
    """
    Purpose:    One item of a class at its own spot, so items never overlap.
    Input:      cls, ItemClass.
    Output:     StagedItem standing on the table, world frame, m.
    Complexity: O(1) time, O(1) memory.
    Hazards:    None.
    """
    profile = PARAMS.profiles[cls]
    dx, dy = OFFSETS_M[cls]
    x, y, z = AREA.center_m
    position = (x + dx, y + dy, z + profile.half_extents_m[2])
    return StagedItem(Item(f"{cls}_01", profile), position)


def _decode(png: bytes) -> np.ndarray:
    """
    Purpose:    Independent reader, so the encoder is not checked against itself.
    Input:      png, 8-bit RGB file whose rows all use filter 0.
    Output:     (h, w, 3) int array.
    Complexity: O(h * w) time and memory.
    Hazards:    AssertionError on a bad signature, checksum, format or filter byte.
    """
    assert png.startswith(PNG_SIGNATURE)
    chunks, start = {}, len(PNG_SIGNATURE)
    while start < len(png):
        size, tag = struct.unpack_from(">I4s", png, start)
        body = png[start + 8 : start + 8 + size]
        (checksum,) = struct.unpack_from(">I", png, start + 8 + size)
        assert checksum == zlib.crc32(tag + body)
        chunks[tag] = body
        start += 12 + size
    assert list(chunks) == [b"IHDR", b"IDAT", b"IEND"]
    width, height, *layout = struct.unpack(">IIBBBBB", chunks[b"IHDR"])
    assert layout == [8, 2, 0, 0, 0]
    rows = np.frombuffer(zlib.decompress(chunks[b"IDAT"]), np.uint8).reshape(height, -1)
    assert not rows[:, 0].any()
    return rows[:, 1:].reshape(height, width, 3).astype(int)


ALL_ITEMS = tuple(_stage(cls) for cls in ItemClass)


def test_output_is_a_png_of_the_expected_size():
    pixels = _decode(render_staging(ALL_ITEMS, AREA))
    assert pixels.shape == (IMAGE_HEIGHT_PX, IMAGE_WIDTH_PX, 3)


def test_same_input_gives_the_same_bytes():
    assert render_staging(ALL_ITEMS, AREA) == render_staging(ALL_ITEMS, AREA)


def test_moving_an_item_changes_the_picture():
    first, *rest = ALL_ITEMS
    x, y, z = first.position_m
    moved = replace(first, position_m=(x + MOVE_M, y, z))
    assert render_staging((moved, *rest), AREA) != render_staging(ALL_ITEMS, AREA)


@pytest.mark.parametrize("cls", ItemClass)
def test_every_class_shows_up(cls):
    without = tuple(entry for entry in ALL_ITEMS if entry.item.profile.cls is not cls)
    changed = _decode(render_staging(ALL_ITEMS, AREA)) != _decode(render_staging(without, AREA))
    assert changed.any(axis=2).sum() > MIN_ITEM_PX
