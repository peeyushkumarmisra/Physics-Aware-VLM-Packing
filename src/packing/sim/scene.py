"""
scene.py
What:  Builds the MuJoCo model: UR5e arm, 3-finger gripper, table, bag stand-in and the items.
Core:  item_solref, egg_cup_radius, staging_layout
Shell: add_test_box, build_gripper, build_scene (they edit or compile a model)
Names: bodies "arm/...", "arm/hand/..."; each item body and geom is named after its item_id.
Values: HARD is the contact priority of table and walls. It is below that of the items, so an
        item touching them keeps its own softness and friction. FACING_FINGERS turns a MuJoCo
        camera, which looks along its own -z, towards the fingers.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from packing.schema import Area, Item, ItemProfile, Params, PlacedItem, Shape, StagedItem, Vec3
from packing.sim.params import GripperParams, SimParams, SolverParams, WorkcellParams

ARM_XML = Path(__file__).parent / "assets" / "ur5e" / "ur5e.xml"
ARM_JOINTS = (
    "arm/shoulder_pan_joint",
    "arm/shoulder_lift_joint",
    "arm/elbow_joint",
    "arm/wrist_1_joint",
    "arm/wrist_2_joint",
    "arm/wrist_3_joint",
)
ARM_ACTUATORS = (
    "arm/shoulder_pan",
    "arm/shoulder_lift",
    "arm/elbow",
    "arm/wrist_1",
    "arm/wrist_2",
    "arm/wrist_3",
)
ARM_BODY, HAND = "arm/base", "arm/hand/"
WRIST_BODY, TOOL_SITE = f"{HAND}mount", f"{HAND}tool"
WRIST_CAMERA, FACING_FINGERS = f"{HAND}camera", (0.0, 1.0, 0.0, 0.0)
FORCE_SENSOR, TORQUE_SENSOR = f"{HAND}wrist_force", f"{HAND}wrist_torque"
TEST_BOX, POLYBAG = "test_box", "bag"
GEOM_TYPES = {
    Shape.ELLIPSOID: mujoco.mjtGeom.mjGEOM_ELLIPSOID,
    Shape.SPHERE: mujoco.mjtGeom.mjGEOM_SPHERE,
    Shape.CYLINDER: mujoco.mjtGeom.mjGEOM_CYLINDER,
}
HARD = -1
GRAY, DARK, PAD_COLOR, GLASS = (
    (0.65, 0.65, 0.68, 1.0),
    (0.20, 0.20, 0.22, 1.0),
    (0.20, 0.55, 0.60, 1.0),
    (0.70, 0.85, 1.00, 0.25),
)


@dataclass(frozen=True)
class Scene:
    """
    Compiled model plus the lookups every other module needs.
    item_bodies: item_id to body id.
    bag_body: body whose frame is the bag frame, the polybag if present, else the test box.
    """

    model: mujoco.MjModel
    items: Mapping[str, Item]
    item_bodies: Mapping[str, int]
    bag_body: int


def item_solref(profile: ItemProfile, solver: SolverParams) -> tuple[float, float]:
    """
    Purpose:    Turns an item's stiffness into MuJoCo contact settings, so the touchdown spike in
                the simulation follows v * sqrt(k * m), the estimate evaluate_plan() uses.
    Input:      profile with mass in kg and stiffness in N/m. solver with the damping ratio.
    Output:     (time constant in s, damping ratio).
    Complexity: O(1) time and memory.
    Hazards:    Below two timesteps MuJoCo would silently soften the contact, so the time
                constant is held at that floor and the item is softer than asked.
    """
    natural = math.sqrt(profile.stiffness_N_per_m / profile.mass_kg)
    time_constant = 1 / (natural * solver.contact_damping_ratio)
    return max(time_constant, 2 * solver.timestep_s), solver.contact_damping_ratio


def egg_cup_radius(profile: ItemProfile, cell: WorkcellParams) -> float:
    """
    Purpose:    Inner radius of the ring that keeps an egg on its tip, like an egg carton.
    Input:      profile of the egg. cell with the ring height and gap.
    Output:     Radius in m: the egg's own radius at the ring's upper edge, plus the gap.
    Complexity: O(1) time and memory.
    Hazards:    ValueError if the ring is higher than the middle of the egg.
    """
    a, _, c = profile.half_extents_m
    # CONTRACT
    if cell.egg_cup_height_m >= c:
        raise ValueError("the egg cup must stay below the middle of the egg")
    return a * math.sqrt(1 - ((c - cell.egg_cup_height_m) / c) ** 2) + cell.egg_cup_gap_m


def staging_layout(items: Sequence[Item], area: Area, spacing_m: float) -> tuple[StagedItem, ...]:
    """
    Purpose:    Simple grid of upright items for demos, tests and training.
    Input:      items. area, staging area in the world frame. spacing_m between item centres.
    Output:     One StagedItem per item, standing on the table, row by row. The first row is the
                one closest to the bag.
    Complexity: O(n) time and memory.
    Hazards:    ValueError if the items do not fit into the area.
    """
    columns, rows = (int(size / spacing_m) for size in area.size_m[:2])
    # CONTRACT
    if len(items) > columns * rows:
        raise ValueError(f"{len(items)} items do not fit into {columns} x {rows} places")
    staged = []
    for i, item in enumerate(items):
        row, column = divmod(i, columns)
        x = area.center_m[0] + (column - (columns - 1) / 2) * spacing_m
        y = area.center_m[1] + ((rows - 1) / 2 - row) * spacing_m
        staged.append(StagedItem(item, (x, y, area.center_m[2] + item.profile.half_extents_m[2])))
    return tuple(staged)


def add_test_box(spec: mujoco.MjSpec, size_m: Vec3, wall_m: float) -> None:
    """
    Purpose:    Rigid open box with the inner size of the bag, used when there is no polybag.
    Input:      spec to edit. size_m, inner size. wall_m, thickness.
    Output:     None. Adds the body "test_box"; its frame is the bag frame, floor on the table.
    Complexity: O(1) time and memory.
    Hazards:    The table itself is the floor, so the box must stand on the table.
    """
    box = spec.worldbody.add_body(name=TEST_BOX)
    length, width, height = (s / 2 for s in size_m)
    half = wall_m / 2
    walls = {
        "xp": ((length + half, 0, height), (half, width + wall_m, height)),
        "xn": ((-length - half, 0, height), (half, width + wall_m, height)),
        "yp": ((0, width + half, height), (length, half, height)),
        "yn": ((0, -width - half, height), (length, half, height)),
    }
    for side, (pos, size) in walls.items():
        box.add_geom(
            name=f"{TEST_BOX}_{side}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=pos,
            size=size,
            priority=HARD,
            rgba=GLASS,
        )


def build_gripper(params: GripperParams) -> mujoco.MjSpec:
    """
    Purpose:    Parametric 3-finger hand from cylinders and boxes, with a wrist force sensor.
    Input:      params.
    Output:     MjSpec whose origin is the arm flange, z away from the arm. Joints finger_0..n-1
                hold the pad radius in m. Site "tool" is in the middle between the pads.
    Complexity: O(fingers) time and memory.
    Hazards:    The finger position servo is the finger's spring: gain times lag is the grip.
                The x axis of each finger points outwards. The pad decides friction and
                softness, whatever it touches. The rail is only drawn: no mass, no contact.
    """
    p, hand = params, mujoco.MjSpec()
    cylinder, box = mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_BOX
    mount = hand.worldbody.add_body(name="mount", gravcomp=1)
    mount.add_site(name="mount")
    palm_top = p.reach_m - p.finger_length_m - 2 * p.palm_half_height_m
    mount.add_geom(
        name="stem",
        type=cylinder,
        pos=(0, 0, palm_top / 2),
        size=(p.stem_radius_m, palm_top / 2, 0),
        mass=p.stem_mass_kg,
        rgba=GRAY,
    )
    mount.add_geom(
        name="palm",
        type=cylinder,
        pos=(0, 0, palm_top + p.palm_half_height_m),
        size=(p.palm_radius_m, p.palm_half_height_m, 0),
        mass=p.palm_mass_kg,
        rgba=DARK,
    )
    mount.add_site(name="tool", pos=(0, 0, p.reach_m))
    core_half_height = (p.finger_length_m + p.pad_half_height_m) / 2
    for i in range(p.fingers):
        angle = 2 * math.pi * i / p.fingers
        finger = mount.add_body(
            name=f"finger_{i}",
            pos=(0, 0, p.reach_m),
            quat=(math.cos(angle / 2), 0, 0, math.sin(angle / 2)),
            gravcomp=1,
        )
        finger.add_joint(
            name=f"finger_{i}",
            type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=(1, 0, 0),
            range=(p.min_radius_m, p.max_radius_m),
        )
        finger.add_geom(
            name=f"core_{i}",
            type=box,
            pos=(
                p.pad_thickness_m + p.finger_thickness_m / 2,
                0,
                p.pad_half_height_m - core_half_height,
            ),
            size=(p.finger_thickness_m / 2, p.finger_half_width_m, core_half_height),
            mass=p.finger_mass_kg / 2,
            rgba=GRAY,
        )
        finger.add_geom(
            name=f"rail_{i}",
            type=box,
            pos=(-p.max_radius_m / 4, 0, p.pad_half_height_m - 2 * core_half_height),
            size=(p.max_radius_m / 4, p.finger_half_width_m, p.finger_thickness_m / 2),
            mass=0,
            contype=0,
            conaffinity=0,
            rgba=DARK,
        )
        finger.add_geom(
            name=f"pad_{i}",
            type=box,
            pos=(p.pad_thickness_m / 2, 0, 0),
            size=(p.pad_thickness_m / 2, p.finger_half_width_m, p.pad_half_height_m),
            mass=p.finger_mass_kg / 2,
            priority=1,
            condim=6,
            friction=p.pad_friction,
            solref=p.pad_solref,
            solimp=p.pad_solimp,
            rgba=PAD_COLOR,
        )
        servo = hand.add_actuator(
            name=f"finger_{i}",
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            target=f"finger_{i}",
            ctrlrange=(p.min_radius_m, p.max_radius_m),
            forcerange=(-p.finger_max_force_N, p.finger_max_force_N),
        )
        servo.set_to_position(kp=p.finger_gain_N_per_m, dampratio=1)
    site = mujoco.mjtObj.mjOBJ_SITE
    hand.add_sensor(
        name="wrist_force", type=mujoco.mjtSensor.mjSENS_FORCE, objtype=site, objname="mount"
    )
    hand.add_sensor(
        name="wrist_torque", type=mujoco.mjtSensor.mjSENS_TORQUE, objtype=site, objname="mount"
    )
    return hand


def _load_arm(visuals: bool) -> mujoco.MjSpec:
    """
    Purpose:    The UR5e of MuJoCo Menagerie, with gravity compensation like the real controller.
    Input:      visuals, False drops the meshes for faster training. They never collide.
    Output:     MjSpec of the arm.
    Complexity: O(mesh size) time and memory.
    Hazards:    Fails if the Git LFS files were not downloaded; run `git lfs pull`.
    """
    arm = mujoco.MjSpec.from_file(str(ARM_XML))
    for key in list(arm.keys):
        arm.delete(key)
    for body in arm.bodies:
        body.gravcomp = 1
    if not visuals:
        for geom in [g for g in arm.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH]:
            arm.delete(geom)
        for mesh in list(arm.meshes):
            arm.delete(mesh)
    return arm


def _add_egg_cup(
    spec: mujoco.MjSpec, name: str, center: Vec3, radius: float, cell: WorkcellParams
) -> None:
    """
    Purpose:    Keeps a staged egg upright until the gripper holds it.
    Input:      spec to edit. name prefix. center, world point; its z is not used. radius in m.
    Output:     None. Adds a ring of boxes on the table.
    Complexity: O(sides) time and memory.
    Hazards:    The pads must close above the ring.
    """
    step = 2 * math.pi / cell.egg_cup_sides
    outer = radius + cell.egg_cup_wall_m
    for i in range(cell.egg_cup_sides):
        angle = i * step
        middle = radius + cell.egg_cup_wall_m / 2
        spec.worldbody.add_geom(
            name=f"{name}_cup_{i}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=(
                center[0] + middle * math.cos(angle),
                center[1] + middle * math.sin(angle),
                cell.egg_cup_height_m / 2,
            ),
            size=(cell.egg_cup_wall_m / 2, outer * math.tan(step / 2), cell.egg_cup_height_m / 2),
            quat=(math.cos(angle / 2), 0, 0, math.sin(angle / 2)),
            priority=HARD,
            rgba=GRAY,
        )


def _add_arm(spec: mujoco.MjSpec, sim: SimParams, visuals: bool) -> None:
    """
    Purpose:    Arm with gripper and wrist camera on its pedestal.
    Input:      spec to edit. sim. visuals, False leaves out the arm meshes.
    Output:     None.
    Complexity: O(mesh size) time and memory.
    Hazards:    All names get the prefix "arm/", those of the hand "arm/hand/". The pedestal is
                decoration and must not collide with the arm's own base. The camera is only a point
                of view: it has no weight and touches nothing.
    """
    cell, world = sim.workcell, spec.worldbody
    x, y, height = cell.arm_base_m
    world.add_geom(
        name="pedestal",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=(x, y, height / 2),
        size=(cell.pedestal_radius_m, height / 2, 0),
        rgba=DARK,
        contype=0,
        conaffinity=0,
    )
    arm = _load_arm(visuals)
    hand, camera = build_gripper(sim.gripper), sim.camera
    hand.body("mount").add_camera(
        name="camera", pos=camera.position_m, quat=FACING_FINGERS, fovy=camera.fovy_deg
    )
    arm.attach(hand, site=arm.site("attachment_site"), prefix="hand/")
    spec.attach(arm, frame=world.add_frame(pos=cell.arm_base_m), prefix="arm/")


def add_item(
    spec: mujoco.MjSpec,
    item: Item,
    position_m: Vec3,
    yaw_rad: float,
    tilt_rad: float,
    solver: SolverParams,
) -> None:
    """
    Purpose:    One free rigid item from a single analytic shape.
    Input:      spec to edit. item. position_m, yaw_rad and tilt_rad in the world frame. solver
                settings.
    Output:     None. Adds a body and a geom, both named item_id.
    Complexity: O(1) time and memory.
    Hazards:    An item_id used twice fails when the model is compiled. MuJoCo wants radius and
                half length for a cylinder, not half extents.
    """
    profile = item.profile
    a, _, c = profile.half_extents_m
    size = (a, c, 0) if profile.shape is Shape.CYLINDER else profile.half_extents_m
    half_yaw, half_tilt = yaw_rad / 2, tilt_rad / 2
    body = spec.worldbody.add_body(
        name=item.item_id,
        pos=position_m,
        quat=(
            math.cos(half_yaw) * math.cos(half_tilt),
            -math.sin(half_yaw) * math.sin(half_tilt),
            math.cos(half_yaw) * math.sin(half_tilt),
            math.sin(half_yaw) * math.cos(half_tilt),
        ),
    )
    body.add_freejoint()
    body.add_geom(
        name=item.item_id,
        type=GEOM_TYPES[profile.shape],
        size=size,
        mass=profile.mass_kg,
        condim=solver.condim,
        friction=(solver.egg_friction if profile.cls == "loose_egg" else solver.item_friction),
        solref=item_solref(profile, solver),
        solimp=solver.solimp,
        rgba=(*profile.color_rgb, 1.0),
    )


def set_options(spec: mujoco.MjSpec, solver: SolverParams, gravity_m_per_s2: float) -> None:
    """
    Purpose:    The same physics for the sweep, the tests, the packing and the training.
    Input:      spec to edit. solver settings. gravity_m_per_s2, positive.
    Output:     None.
    Complexity: O(1) time and memory.
    Hazards:    None.
    """
    spec.option.timestep = solver.timestep_s
    spec.option.gravity = (0, 0, -gravity_m_per_s2)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = solver.impratio


def build_scene(
    params: Params,
    sim: SimParams,
    staged: Sequence[StagedItem],
    packed: Sequence[PlacedItem] = (),
    add_bag: Callable[[mujoco.MjSpec], None] | None = None,
    visuals: bool = True,
    with_arm: bool = True,
    egg_cups: bool = True,
) -> Scene:
    """
    Purpose:    The whole work cell of one episode.
    Input:      params, sim. staged, items at their true world poses. packed, items that already
                lie in the bag. add_bag, function that adds the polybag with a body named
                "bag"; None adds the rigid test box. visuals, False leaves out the arm meshes.
                with_arm, False gives table, bag and items only, for the physics checks.
                egg_cups, False leaves out the rings that hold standing staged eggs.
    Output:     Scene.
    Complexity: O(items) time and memory, plus the arm.
    Hazards:    ValueError from MuJoCo if two items share an item_id.
    """
    spec, cell = mujoco.MjSpec(), sim.workcell
    set_options(spec, sim.solver, params.gravity_m_per_s2)
    world, box = spec.worldbody, mujoco.mjtGeom.mjGEOM_BOX
    world.add_light(pos=(0.3, -0.6, 2.0), dir=(0, 0.2, -1))
    world.add_camera(name="overview", pos=(1.4, -1.5, 1.1), xyaxes=(0.8, 0.6, 0, -0.27, 0.36, 0.9))
    world.add_geom(
        name="table",
        type=box,
        pos=cell.table_center_m,
        size=cell.table_half_extents_m,
        priority=HARD,
        rgba=(0.55, 0.45, 0.35, 1),
    )
    if with_arm:
        _add_arm(spec, sim, visuals)
    if add_bag is None:
        add_test_box(spec, params.bag_size_m, cell.box_wall_m)
    else:
        add_bag(spec)
    for entry in staged:
        add_item(spec, entry.item, entry.position_m, entry.yaw_rad, entry.tilt_rad, sim.solver)
        profile = entry.item.profile
        if egg_cups and profile.cls == "loose_egg" and entry.tilt_rad == 0:
            radius = egg_cup_radius(profile, cell)
            _add_egg_cup(spec, entry.item.item_id, entry.position_m, radius, cell)
    bag = spec.body(TEST_BOX if add_bag is None else POLYBAG)
    for entry in packed:
        pose = entry.pose
        position = tuple(np.add(bag.pos, (pose.x, pose.y, pose.z)).tolist())
        add_item(spec, entry.item, position, pose.yaw, pose.tilt_rad, sim.solver)
    model = spec.compile()
    items = {entry.item.item_id: entry.item for entry in (*staged, *packed)}
    return Scene(
        model=model,
        items=items,
        item_bodies={item_id: model.body(item_id).id for item_id in items},
        bag_body=model.body(bag.name).id,
    )
