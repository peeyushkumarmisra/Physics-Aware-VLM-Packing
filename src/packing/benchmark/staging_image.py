"""
staging_image.py
What:  Draws the staging area as a PNG, the picture the vision model plans from.
Core:  _paint, _build_scene, _encode_png
Shell: render_staging (needs a GL backend, e.g. MUJOCO_GL=egl)
"""

import math
import struct
import zlib
from collections.abc import Sequence
from dataclasses import dataclass

import mujoco
import numpy as np

from packing.schema import Area, ItemClass, Shape, StagedItem

Rgb = tuple[float, float, float]

IMAGE_WIDTH_PX = 640
IMAGE_HEIGHT_PX = 480
CAMERA_DISTANCE_PER_AREA_SIZE = 1.4
CAMERA_AZIMUTH_DEG = 90.0
CAMERA_ELEVATION_DEG = -42.0

LIGHT_DIRECTION = (0.4, 0.4, -1.0)
LIGHT_DIFFUSE = (0.55, 0.55, 0.55)
HEADLIGHT_AMBIENT = (0.4, 0.4, 0.4)
HEADLIGHT_DIFFUSE = (0.2, 0.2, 0.2)

TABLE_RGBA = (0.42, 0.50, 0.56, 1.0)
TABLE_SIZE_M = (5.0, 5.0, 0.1)
EGG_SHELL = (0.90, 0.74, 0.58)
TOMATO_RED = (0.88, 0.12, 0.06)
STALK_GREEN = (0.20, 0.45, 0.12)
ONION_SKIN = (0.80, 0.50, 0.16)
ONION_ROOT = (0.45, 0.28, 0.12)
PAPER_WHITE = (0.95, 0.95, 0.93)
CARDBOARD = (0.45, 0.34, 0.24)
CAN_RED = (0.60, 0.02, 0.04)
CAN_RIM = (0.80, 0.81, 0.83)
CAN_LID = (0.60, 0.61, 0.63)

TEXTURE_PX = 128
CUBE_FACES = 6
RGB_CHANNELS = 3
RGB_MAX = 255
STRIPES_PER_TURN = 32

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_BIT_DEPTH = 8
PNG_COLOUR_TYPE_RGB = 2


@dataclass(frozen=True)
class Look:
    """
    Colours of one class: the side, both ends, and a disc in the middle of the ends.
    disc_radius:  share of the half width.
    stripe_depth: how much darker the pole-to-pole stripes are, 0 for none.
    shine:        0 is matt, 1 is polished metal.
    """

    side: Rgb
    end: Rgb
    disc: Rgb
    disc_radius: float = 0.0
    stripe_depth: float = 0.0
    shine: float = 0.0


LOOKS = {
    ItemClass.LOOSE_EGG: Look(EGG_SHELL, EGG_SHELL, EGG_SHELL, shine=0.1),
    ItemClass.TOMATO: Look(TOMATO_RED, TOMATO_RED, STALK_GREEN, disc_radius=0.35, shine=0.6),
    ItemClass.ONION: Look(
        ONION_SKIN, ONION_SKIN, ONION_ROOT, disc_radius=0.2, stripe_depth=0.25, shine=0.3
    ),
    ItemClass.TOILET_PAPER: Look(PAPER_WHITE, PAPER_WHITE, CARDBOARD, disc_radius=0.38),
    ItemClass.COKE_CAN: Look(CAN_RED, CAN_RIM, CAN_LID, disc_radius=0.8, shine=1.0),
}
GEOM_TYPES = {
    Shape.ELLIPSOID: mujoco.mjtGeom.mjGEOM_ELLIPSOID,
    Shape.SPHERE: mujoco.mjtGeom.mjGEOM_SPHERE,
    Shape.CYLINDER: mujoco.mjtGeom.mjGEOM_CYLINDER,
}


def _paint(look: Look) -> bytes:
    """
    Purpose:    Gives a plain geom the marks people know an item by, such as the roll's core.
    Input:      look, colours in 0 to 1.
    Output:     RGB bytes of a cube texture, six square faces in the order +x -x +y -y +z -z.
    Complexity: O(TEXTURE_PX^2) time and memory.
    Hazards:    Item z runs along the columns of the x faces but along the rows of the y faces,
                so stripes that follow z need a different axis on each pair.
    """
    axis = np.linspace(-1.0, 1.0, TEXTURE_PX)
    column, row = np.meshgrid(axis, axis)
    side = np.full((TEXTURE_PX, TEXTURE_PX, RGB_CHANNELS), look.side)
    in_disc = np.hypot(column, row) < look.disc_radius
    end = np.where(in_disc[..., None], look.disc, look.end)
    x_face, y_face, z_face = (
        colour * (1.0 - look.stripe_depth * (np.cos(STRIPES_PER_TURN * turn) > 0))[..., None]
        for colour, turn in (
            (side, np.arctan(row)),
            (side, np.arctan(column)),
            (end, np.arctan2(row, column)),
        )
    )
    faces = np.stack([x_face, x_face, y_face, y_face, z_face, z_face])
    return (faces * RGB_MAX).astype(np.uint8).tobytes()


def _build_scene(staged: Sequence[StagedItem], area: Area) -> mujoco.MjModel:
    """
    Purpose:    Static copy of the staging area, so the picture shows the true poses.
    Input:      staged, true items, world frame, m and rad. area, its centre on the table top.
    Output:     MjModel with a table, one light and one geom per item.
    Complexity: O(n) time, O(n) memory.
    Hazards:    ValueError from MuJoCo if two items share an id.
    """
    spec = mujoco.MjSpec()
    spec.stat.center = area.center_m
    spec.stat.extent = max(area.size_m)
    spec.visual.headlight.ambient = HEADLIGHT_AMBIENT
    spec.visual.headlight.diffuse = HEADLIGHT_DIFFUSE
    spec.worldbody.add_light(
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=np.subtract(area.center_m, LIGHT_DIRECTION),
        dir=LIGHT_DIRECTION,
        diffuse=LIGHT_DIFFUSE,
    )
    spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_PLANE, pos=area.center_m, size=TABLE_SIZE_M, rgba=TABLE_RGBA
    )
    for cls, look in LOOKS.items():
        texture = spec.add_texture(
            name=cls,
            type=mujoco.mjtTexture.mjTEXTURE_CUBE,
            width=TEXTURE_PX,
            height=TEXTURE_PX * CUBE_FACES,
            nchannel=RGB_CHANNELS,
        )
        texture.data = _paint(look)
        material = spec.add_material(name=cls, specular=look.shine, shininess=look.shine)
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = cls
    for entry in staged:
        profile = entry.item.profile
        x, y, z = profile.half_extents_m
        half_yaw = entry.yaw_rad / 2
        spec.worldbody.add_geom(
            name=entry.item.item_id,
            type=GEOM_TYPES[profile.shape],
            size=(x, z, 0.0) if profile.shape is Shape.CYLINDER else (x, y, z),
            pos=entry.position_m,
            quat=(math.cos(half_yaw), 0.0, 0.0, math.sin(half_yaw)),
            material=profile.cls,
        )
    return spec.compile()


def _encode_png(pixels: np.ndarray) -> bytes:
    """
    Purpose:    Packs the picture for the vision API without an extra image package.
    Input:      pixels (h, w, 3) uint8 RGB.
    Output:     PNG file bytes, 8-bit RGB.
    Complexity: O(h * w) time and memory.
    Hazards:    ValueError if pixels is not (h, w, 3) uint8.
    """
    # CONTRACT
    if pixels.dtype != np.uint8 or pixels.shape[2:] != (RGB_CHANNELS,):
        raise ValueError(f"need (h, w, 3) uint8, got {pixels.shape} {pixels.dtype}")
    height, width, _ = pixels.shape
    header = struct.pack(">IIBBBBB", width, height, PNG_BIT_DEPTH, PNG_COLOUR_TYPE_RGB, 0, 0, 0)
    rows = b"".join(b"\x00" + row.tobytes() for row in pixels)
    chunks = ((b"IHDR", header), (b"IDAT", zlib.compress(rows)), (b"IEND", b""))
    return PNG_SIGNATURE + b"".join(
        struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
        for tag, data in chunks
    )


def render_staging(staged: Sequence[StagedItem], area: Area) -> bytes:
    """
    Purpose:    The vision model's only view of the items, so it has to recognise them itself.
    Input:      staged, true items in the world frame, position_m at the item's centre.
                area, staging area in the world frame, m.
    Output:     PNG bytes, IMAGE_WIDTH_PX x IMAGE_HEIGHT_PX, no text or labels.
    Complexity: O(n + pixels) time and memory.
    Hazards:    MuJoCo raises if no GL backend works; without a display set MUJOCO_GL=egl before
                mujoco is imported. Another GL driver may give slightly different bytes.
    """
    model = _build_scene(staged, area)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = area.center_m
    camera.distance = CAMERA_DISTANCE_PER_AREA_SIZE * max(area.size_m)
    camera.azimuth = CAMERA_AZIMUTH_DEG
    camera.elevation = CAMERA_ELEVATION_DEG
    with mujoco.Renderer(model, IMAGE_HEIGHT_PX, IMAGE_WIDTH_PX) as renderer:
        renderer.update_scene(data, camera)
        return _encode_png(renderer.render())
