"""
check_detector.py
What:  Final exam of the detector on the test pictures, with a few drawn answers to look at.
Usage: PYTHONPATH=src python3 scripts/check_detector.py
Core:  none
Shell: draw, main
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torchvision.io import write_png
from torchvision.ops import masks_to_boxes
from torchvision.utils import draw_bounding_boxes, draw_segmentation_masks

from packing.perception.detector import Detection, Detector, load_detector_params
from packing.perception.pictures import Group, load_picture
from packing.perception.score import report, score_picture, share_found
from packing.perception.training import PictureSet
from packing.schema import load_params

ROOT = Path(__file__).parents[1]
MASK_OPACITY = 0.5


def draw(rgb: np.ndarray, found: list[Detection], path: Path) -> None:
    """
    Purpose:    Shows what the detector sees, because a percentage hides the kind of mistake.
    Input:      rgb (h, w, 3) uint8. found. path of the PNG.
    Output:     None. Writes the picture with outlines, names and scores.
    Complexity: O(detections * pixels) time and memory.
    Hazards:    Overwrites an existing file.
    """
    image = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
    if found:
        masks = torch.from_numpy(np.stack([d.mask for d in found]))
        names = [f"{d.name} {d.score:.2f}" for d in found]
        image = draw_segmentation_masks(image, masks, alpha=MASK_OPACITY)
        image = draw_bounding_boxes(image, masks_to_boxes(masks), names)
    write_png(image, str(path))


def main() -> None:
    """
    Purpose:    Answers the question of the phase: does it find every object type in new pictures?
    Input:      Command line: --pictures, folder. --run, folder below runs/. --draw, number of
                pictures to draw. --device.
    Output:     A table, PASSED or NOT YET, and PNGs in runs/<run>/drawn/.
    Complexity: One pass of the network per picture.
    Hazards:    Don't tune settings on this result, or the test pictures stop being new.
    """
    parser = argparse.ArgumentParser(description="Score the detector on unseen pictures.")
    parser.add_argument("--pictures", type=Path, default=ROOT / "datasets" / "pictures")
    parser.add_argument("--run", default="detector")
    parser.add_argument("--draw", type=int, default=12)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    path, run_dir = ROOT / "params.yaml", ROOT / "runs" / args.run
    params, names = load_detector_params(path), list(load_params(path).profiles)
    detector = Detector(run_dir / "best.pt", params, args.device)
    (run_dir / "drawn").mkdir(exist_ok=True)
    scored, extra = [], 0
    for number, shot in enumerate(PictureSet(args.pictures / Group.TEST, names).paths):
        picture = load_picture(shot)
        found = detector.find(picture.rgb)
        items, unmatched = score_picture(picture, found, params.min_overlap)
        scored += items
        extra += unmatched
        if number < args.draw:
            draw(picture.rgb, found, run_dir / "drawn" / f"{shot.stem}.png")
    print(report(scored, extra))
    weak = [n for n, share in share_found(scored, names).items() if share < params.target_found]
    goal = f"at least {params.target_found:.0%} of every object type"
    print(f"NOT YET: {', '.join(weak)} below the goal of {goal}" if weak else f"PASSED: {goal}")
    print(f"drawn pictures are in {run_dir / 'drawn'}")


if __name__ == "__main__":
    main()
