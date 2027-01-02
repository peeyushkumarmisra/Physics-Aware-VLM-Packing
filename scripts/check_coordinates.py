"""
check_coordinates.py
What:  Measures how far the camera's answer is from the true position and tilt, on new tables.
       It trains nothing.
Usage: MUJOCO_GL=egl PYTHONPATH=src python3 scripts/check_coordinates.py
       add --tables 2 for a quick look
Core:  none
Shell: check_picture, main
"""

import argparse
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from packing.perception.detector import Detector, DetectorParams, load_detector_params
from packing.perception.pictures import Group, load_picture_params, make_table, move_to_view
from packing.perception.pose import PoseParams, load_pose_params, locate
from packing.perception.pose_score import (
    MM_PER_M,
    Outline,
    PoseError,
    explain_outlines,
    measure,
    pose_report,
    share_within,
    touches_edge,
)
from packing.schema import BodyPose, Params, load_params
from packing.sim.camera import WristCamera
from packing.sim.messy import Mess, MessyTable, load_table_params
from packing.sim.params import CameraParams, load_sim_params

ROOT = Path(__file__).parents[1]


def check_picture(
    messy: MessyTable,
    mess: Mess,
    camera: WristCamera,
    detector: Detector,
    blocks: tuple[Params, CameraParams, DetectorParams, PoseParams],
    min_px: int,
) -> tuple[list[PoseError], list[Outline], int]:
    """
    Purpose:    The whole chain on one picture: detector, depth, pose, and only then the truth.
    Input:      messy table with the arm at its view. mess, level. camera. detector. blocks of
                params.yaml. min_px, fewest pixels of a labelled item.
    Output:     One PoseError per item found with the right name, what each outline shows, and the
                number of items found under a wrong name.
    Complexity: One pass of the network, three drawings and one fit per item.
    Hazards:    An item found under a wrong name has no pose error: its size would be wrong too.
    """
    params, lens, detect, pose = blocks
    data, items = messy.data, list(messy.scene.items.values())
    picture, where = camera.shoot(data), camera.pose(data)
    found = detector.find(picture.rgb)
    masks = [d.mask for d in found]
    pairs = explain_outlines(camera.true_items(data), masks, min_px, detect.min_overlap)
    errors, wrong = [], 0
    for detection, (kind, number) in zip(found, pairs, strict=True):
        if kind is not Outline.ITEM:
            continue
        profile = items[number].profile
        if detection.name != profile.cls:
            wrong += 1
            continue
        mask, body = detection.mask, data.body(items[number].item_id)
        seen = locate(picture.depth_m, mask, params.profiles[detection.name], lens, where, pose)
        true = BodyPose(tuple(body.xpos.tolist()), body.xmat.reshape(3, 3).copy())
        errors.append(measure(seen, true, profile, mess, touches_edge(mask)))
    return errors, [kind for kind, _ in pairs], wrong


def main() -> None:
    """
    Purpose:    Answers the question of the phase: are the coordinates good enough to grasp?
    Input:      Command line: --tables, instead of params.yaml. --run, folder below runs/ with
                best.pt. --device.
    Output:     A table, and PASSED or NOT YET.
    Complexity: One dropped table and a few pictures at a time.
    Hazards:    Needs best.pt of phase 2. The tables are new: their random numbers follow after
                those of the train, val and test groups. Depth is exact here, so a real camera will
                do worse.
    """
    parser = argparse.ArgumentParser(description="Measure the error of the coordinates.")
    parser.add_argument("--tables", type=int)
    parser.add_argument("--run", default="detector")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    path = ROOT / "params.yaml"
    params, sim, table = load_params(path), load_sim_params(path), load_table_params(path)
    pictures, detect, pose = (
        load_picture_params(path),
        load_detector_params(path),
        load_pose_params(path),
    )
    detector = Detector(ROOT / "runs" / args.run / "best.pt", detect, args.device)
    blocks = (params, sim.camera, detect, pose)
    errors, outlines, wrong = [], Counter(), 0
    tables, start = args.tables or pose.tables, time.monotonic()
    for number in range(tables):
        seed = np.random.SeedSequence(pictures.seed, spawn_key=(len(Group), number))
        rng = np.random.default_rng(seed)
        messy, mess = make_table(params, sim, table, pictures, rng)
        with WristCamera(messy.scene, sim.camera) as camera:
            for _ in range(pose.views_per_table):
                move_to_view(messy.robot, params.staging_area, pictures, rng)
                result = check_picture(messy, mess, camera, detector, blocks, pictures.min_item_px)
                errors += result[0]
                outlines.update(result[1])
                wrong += result[2]
        print(f"{number + 1}/{tables} tables  {time.monotonic() - start:.0f} s", flush=True)
    print(pose_report(errors, outlines, pose.goal_m, pose.goal_share))
    print(f"items found under a wrong name, not measured: {wrong}")
    shares = share_within(errors, list(params.profiles), pose.goal_m)
    weak = [name for name, share in shares.items() if share < pose.goal_share]
    goal = f"{pose.goal_share:.0%} of every object type within {pose.goal_m * MM_PER_M:.0f} mm"
    print(f"NOT YET: {', '.join(weak)} below the goal of {goal}" if weak else f"PASSED: {goal}")


if __name__ == "__main__":
    main()
