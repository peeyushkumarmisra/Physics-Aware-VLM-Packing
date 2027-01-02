"""
train_detector.py
What:  Trains the detector on the pictures of make_pictures.py.
Usage: PYTHONPATH=src python3 scripts/train_detector.py
Core:  none
Shell: main
"""

import argparse
from pathlib import Path

import torch

from packing.perception.detector import load_detector_params
from packing.perception.training import train_detector
from packing.schema import load_params
from packing.sim.params import load_sim_params

ROOT = Path(__file__).parents[1]


def main() -> None:
    """
    Purpose:    One command from labelled pictures to a trained detector.
    Input:      Command line: --pictures, folder. --run, folder name below runs/. --device.
    Output:     runs/<run>/best.pt, and one table per epoch.
    Complexity: O(epochs * pictures) passes of the network.
    Hazards:    Much slower without a GPU. The first run downloads the start weights.
    """
    parser = argparse.ArgumentParser(description="Train the detector.")
    parser.add_argument("--pictures", type=Path, default=ROOT / "datasets" / "pictures")
    parser.add_argument("--run", default="detector")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    path = ROOT / "params.yaml"
    camera = load_sim_params(path).camera
    print(f"training on {args.device}")
    best = train_detector(
        args.pictures,
        ROOT / "runs" / args.run,
        list(load_params(path).profiles),
        (camera.height_px, camera.width_px),
        load_detector_params(path),
        args.device,
    )
    print(f"best detector: {best}")


if __name__ == "__main__":
    main()
