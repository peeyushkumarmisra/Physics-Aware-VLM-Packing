"""
sensors.py
What:  Reads contacts, poses and velocities from MuJoCo in the format step_monitor() expects.
Core:  split_wrench
Shell: SensorAdapter.read, body_motion (both read simulator state)
"""

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from packing.schema import BodyPose, BodyVelocity, Contact, ContactSource
from packing.sim.scene import ARM_BODY, POLYBAG, Scene


@dataclass(frozen=True)
class SensorFrame:
    """One physics step. Mappings are keyed by item_id, everything in the world frame."""

    contacts: dict[str, list[Contact]]
    poses: dict[str, BodyPose]
    velocities: dict[str, BodyVelocity]
    bag_pose: BodyPose
    bag_velocity: BodyVelocity


def split_wrench(wrench: np.ndarray) -> tuple[float, float]:
    """
    Purpose:    Splits a contact into squeezing and dragging, which break items differently.
    Input:      wrench (6,) float64 from mj_contactForce: normal, two tangents, three torques.
    Output:     normal force >= 0 and shear force >= 0, both in N.
    Complexity: O(1) time and memory.
    Hazards:    Fails loudly on NaN, the first sign of a solver blow-up.
    """
    # NEGATIVE SPACE
    assert np.isfinite(wrench).all(), "contact force is not finite"
    return max(0.0, float(wrench[0])), math.hypot(wrench[1], wrench[2])


def body_motion(
    model: mujoco.MjModel, data: mujoco.MjData, body: int
) -> tuple[BodyPose, BodyVelocity]:
    """
    Purpose:    Where a body is and how it moves, for items and for the bag.
    Input:      model, data after a step. body id.
    Output:     World pose and world velocity of the body frame.
    Complexity: O(1) time and memory.
    Hazards:    The rotation is copied, because MuJoCo reuses its memory in the next step.
                mj_objectVelocity() puts the angular part first.
    """
    velocity = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, body, velocity, 0)
    angular, linear = np.split(velocity, 2)
    pose = BodyPose(tuple(data.xpos[body].tolist()), data.xmat[body].reshape(3, 3).copy())
    return pose, BodyVelocity(tuple(linear.tolist()), tuple(angular.tolist()))


class SensorAdapter:
    """Knows which geom belongs to which item, so each step only looks at item contacts."""

    def __init__(self, scene: Scene) -> None:
        """
        Purpose:    Looks up names once instead of in every step.
        Input:      scene.
        Output:     None.
        Complexity: O(geoms) time and memory.
        Hazards:    Build a new adapter for each new scene. The arm may be missing, as in the
                    physics checks. Anything unknown, such as table, test box or egg cup, counts
                    as a container.
        """
        self._scene, model = scene, scene.model
        item_of_body = {body: item_id for item_id, body in scene.item_bodies.items()}
        root_source = {body: ContactSource.NEIGHBOR_ITEM for body in item_of_body}
        arm = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ARM_BODY)
        if arm >= 0:
            root_source[arm] = ContactSource.GRIPPER
        if model.body(scene.bag_body).name == POLYBAG:
            root_source[scene.bag_body] = ContactSource.BAG_WALL
        bodies = model.geom_bodyid
        self._item_of_geom = [item_of_body.get(int(b)) for b in bodies]
        self._source_of_geom = [
            root_source.get(int(model.body_rootid[b]), ContactSource.CONTAINER) for b in bodies
        ]

    def read(self, data: mujoco.MjData) -> SensorFrame:
        """
        Purpose:    Feeds PhysicsJudge.step_monitor() in every physics step.
        Input:      data after mj_step.
        Output:     SensorFrame with every item; an untouched item has an empty contact list.
        Complexity: O(contacts + items) time and memory.
        Hazards:    A contact between two items appears once for each of them. A flex contact has
                    geom -1 and would be read wrongly; this project uses no flex.
        """
        model = self._scene.model
        contacts: dict[str, list[Contact]] = {i: [] for i in self._scene.items}
        wrench = np.zeros(6)
        for index, (first, second) in enumerate(data.contact.geom.tolist()):
            touched = (
                (self._item_of_geom[first], self._source_of_geom[second]),
                (self._item_of_geom[second], self._source_of_geom[first]),
            )
            if touched[0][0] is None and touched[1][0] is None:
                continue
            mujoco.mj_contactForce(model, data, index, wrench)
            normal_force, shear_force = split_wrench(wrench)
            if normal_force <= 0:
                continue
            normal = tuple(data.contact.frame[index, :3].tolist())
            for item_id, source in touched:
                if item_id is not None:
                    contacts[item_id].append(Contact(normal, normal_force, shear_force, source))
        motion = {i: body_motion(model, data, b) for i, b in self._scene.item_bodies.items()}
        bag_pose, bag_velocity = body_motion(model, data, self._scene.bag_body)
        return SensorFrame(
            contacts=contacts,
            poses={i: pose for i, (pose, _) in motion.items()},
            velocities={i: velocity for i, (_, velocity) in motion.items()},
            bag_pose=bag_pose,
            bag_velocity=bag_velocity,
        )
