"""
make_pictures.py
What:  Makes the labelled pictures for the detector: groups train, val and test.
Usage: MUJOCO_GL=egl PYTHONPATH=src python3 scripts/make_pictures.py
       add --tables 2 --out datasets/trial for a quick look
Core:  none
Shell: use_arm_copy, make_and_save, main
"""

import argparse
import multiprocessing
import os
import shutil
import time
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from packing.perception.pictures import (
    Group,
    load_picture_params,
    make_table_pictures,
    save_picture,
)
from packing.schema import load_params
from packing.sim import scene
from packing.sim.messy import load_table_params
from packing.sim.params import load_sim_params

ROOT = Path(__file__).parents[1]


def use_arm_copy(arm_xml: Path) -> None:
    """
    Purpose:    Lets a worker load the arm from the container's own disk.
    Input:      arm_xml, path of the copied arm model.
    Output:     None. Changes the path for this process only.
    Complexity: O(1) time and memory.
    Hazards:    The copy must exist as long as the worker runs.
    """
    scene.ARM_XML = arm_xml


def make_and_save(blocks: tuple, out: Path, job: tuple[Group, int]) -> int:
    """
    Purpose:    One job of a worker process.
    Input:      blocks, the params make_table_pictures() needs. out, folder. job, group and number.
    Output:     Number of pictures written.
    Complexity: As make_table_pictures().
    Hazards:    The folder of the group must exist.
    """
    group, number = job
    shots = make_table_pictures(*blocks, group, number)
    for view, shot in enumerate(shots):
        save_picture(out / group / f"{number:05d}_{view}.npz", shot)
    return len(shots)


def main() -> None:
    """
    Purpose:    One command from params.yaml to a full training set.
    Input:      Command line: --tables, this many per group instead of params.yaml. --out.
    Output:     <out>/<group>/*.npz and one line of progress per table.
    Complexity: O(tables / workers) simulations.
    Hazards:    Stops if the folder already has pictures, so old and new ones never mix. The arm
                files are copied once, because reading them from the Windows drive in several
                processes at the same time can fail.
    """
    parser = argparse.ArgumentParser(description="Make labelled pictures of messy tables.")
    parser.add_argument("--tables", type=int)
    parser.add_argument("--out", type=Path, default=ROOT / "datasets" / "pictures")
    args = parser.parse_args()
    if any(args.out.glob("*/*.npz")):
        parser.error(f"{args.out} already has pictures. Delete that folder first.")
    path = ROOT / "params.yaml"
    pictures = load_picture_params(path)
    jobs = [(g, n) for g in Group for n in range(args.tables or pictures.tables[g])]
    for group in Group:
        (args.out / group).mkdir(parents=True, exist_ok=True)
    blocks = (load_params(path), load_sim_params(path), load_table_params(path), pictures)
    task, start = partial(make_and_save, blocks, args.out), time.monotonic()
    os.environ["OMP_NUM_THREADS"] = "1"
    workers, context = min(pictures.workers, len(jobs)), multiprocessing.get_context("spawn")
    with TemporaryDirectory() as folder:
        arm = Path(folder) / scene.ARM_XML.name
        shutil.copytree(scene.ARM_XML.parent, folder, dirs_exist_ok=True)
        with context.Pool(workers, use_arm_copy, (arm,)) as pool:
            for done, _ in enumerate(pool.imap_unordered(task, jobs), 1):
                print(f"{done}/{len(jobs)} tables  {time.monotonic() - start:.0f} s", flush=True)
    print(f"pictures are in {args.out}")


if __name__ == "__main__":
    main()
