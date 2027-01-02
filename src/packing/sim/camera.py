"""
camera.py
What:  The depth camera on the wrist: colour and depth, as a real camera would give them.
Core:  Picture
Shell: WristCamera (draws with a GL backend, e.g. MUJOCO_GL=egl)
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from packing.schema import BodyPose
from packing.sim.params import CameraParams
from packing.sim.scene import WRIST_CAMERA, Scene


@dataclass(frozen=True, eq=False)
class Picture:
    """
    One shot of the wrist camera.
    rgb:     (h, w, 3) uint8.
    depth_m: (h, w) float32, distance along the viewing direction, not along the ray.
    """

    rgb: np.ndarray
    depth_m: np.ndarray


class WristCamera:
    """Camera of one scene. Use it in a with block, so the drawing memory is freed."""

    def __init__(self, scene: Scene, params: CameraParams) -> None:
        """
        Purpose:    Opens the picture buffer once for all shots of a scene.
        Input:      scene with the arm. params, picture size in pixels.
        Output:     None.
        Complexity: O(model + pixels) time and memory.
        Hazards:    MuJoCo raises if no GL backend works, and if the picture is larger than its
                    offscreen buffer of 640 x 480.
        """
        model = scene.model
        self._renderer = mujoco.Renderer(model, params.height_px, params.width_px)
        self._number_of_geom = np.full(model.ngeom + 1, -1)
        for number, item_id in enumerate(scene.items):
            self._number_of_geom[model.geom(item_id).id] = number

    def __enter__(self) -> "WristCamera":
        """
        Purpose:    Start of the with block.
        Input:      None.
        Output:     This camera.
        Complexity: O(1) time and memory.
        Hazards:    None.
        """
        return self

    def __exit__(self, *_: object) -> None:
        """
        Purpose:    Frees the drawing memory, which hundreds of scenes would use up otherwise.
        Input:      Details of an exception; not used.
        Output:     None. An exception goes on.
        Complexity: O(1) time and memory.
        Hazards:    The camera can't take pictures afterwards.
        """
        self._renderer.close()

    def shoot(self, data: mujoco.MjData) -> Picture:
        """
        Purpose:    All the robot may know about the table.
        Input:      data, current state of the simulation.
        Output:     Picture.
        Complexity: O(geoms + pixels) time and memory.
        Hazards:    Depth is exact here. A real camera adds noise and holes.
        """
        self._renderer.update_scene(data, WRIST_CAMERA)
        rgb = self._renderer.render()
        self._renderer.enable_depth_rendering()
        depth = self._renderer.render()
        self._renderer.disable_depth_rendering()
        return Picture(rgb, depth)

    def pose(self, data: mujoco.MjData) -> BodyPose:
        """
        Purpose:    Where the camera was, to turn pixels into robot coordinates.
        Input:      data, same state as for shoot().
        Output:     BodyPose of the camera, world frame. It looks along its own -z axis, y is up
                    in the picture.
        Complexity: O(1) time and memory.
        Hazards:    Follows from the joint angles, so a real arm knows it too, as exactly as its
                    camera is mounted. Here that is perfect.
        """
        camera = data.camera(WRIST_CAMERA)
        return BodyPose(tuple(camera.xpos.tolist()), camera.xmat.reshape(3, 3).copy())

    def true_items(self, data: mujoco.MjData) -> np.ndarray:
        """
        Purpose:    Labels the training pictures: which pixel really belongs to which item.
        Input:      data, same state as for shoot().
        Output:     (h, w) int64, position of the item in scene.items, -1 where there is none.
        Complexity: O(geoms + pixels) time and memory.
        Hazards:    This is the simulator's answer. Use it to train and to score, never to pack.
        """
        self._renderer.update_scene(data, WRIST_CAMERA)
        self._renderer.enable_segmentation_rendering()
        ids, types = np.moveaxis(self._renderer.render(), -1, 0)
        self._renderer.disable_segmentation_rendering()
        return self._number_of_geom[np.where(types == mujoco.mjtObj.mjOBJ_GEOM, ids, -1)]
