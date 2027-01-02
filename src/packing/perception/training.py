"""
training.py
What:  Teaches the detector with the labelled pictures and keeps the best epoch.
Core:  to_target, learning_rate_factor
Shell: PictureSet, score_model, train_detector
"""

import math
import time
from collections.abc import Sequence
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import MaskRCNN
from torchvision.ops import masks_to_boxes
from torchvision.transforms.functional import to_tensor

from packing.perception.detector import DetectorParams, build_model, find_items, save_model
from packing.perception.pictures import Group, LabelledPicture, load_picture
from packing.perception.score import Scored, report, score_picture, share_found

Target = dict[str, torch.Tensor]


def to_target(picture: LabelledPicture, names: Sequence[str]) -> Target:
    """
    Purpose:    Turns the labels into the form Mask R-CNN learns from.
    Input:      picture. names of all objects, in the order of the model outputs.
    Output:     boxes (n, 4) float32 px, labels (n,) int64, masks (n, h, w) uint8.
    Complexity: O(n * pixels) time and memory.
    Hazards:    ValueError if a picture shows an object that is not in names. The boxes end at the
                far edge of the last pixel, because Mask R-CNN refuses a box without an area.
    """
    labels = torch.from_numpy(picture.labels)
    numbers = torch.arange(1, len(picture.names) + 1, dtype=labels.dtype)
    masks = labels[None] == numbers[:, None, None]
    boxes = masks_to_boxes(masks)
    boxes[:, 2:] += 1
    known = [names.index(name) + 1 for name in picture.names]
    return {
        "boxes": boxes,
        "labels": torch.tensor(known, dtype=torch.int64),
        "masks": masks.to(torch.uint8),
    }


class PictureSet(Dataset):
    """All pictures of one group, read from disk one by one."""

    def __init__(self, folder: Path, names: Sequence[str]) -> None:
        """
        Purpose:    Lists the pictures of a group.
        Input:      folder with .npz files. names of all objects.
        Output:     None.
        Complexity: O(files) time and memory.
        Hazards:    FileNotFoundError if the folder has no pictures.
        """
        self.paths, self._names = sorted(folder.glob("*.npz")), tuple(names)
        # CONTRACT
        if not self.paths:
            raise FileNotFoundError(f"no pictures in {folder}; run scripts/make_pictures.py")

    def __len__(self) -> int:
        """
        Purpose:    Tells the loader how many pictures there are.
        Input:      None.
        Output:     Number of pictures.
        Complexity: O(1) time and memory.
        Hazards:    None.
        """
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, Target]:
        """
        Purpose:    One training example.
        Input:      index.
        Output:     Picture (3, h, w) float32 from 0 to 1, and its target.
        Complexity: O(items * pixels) time and memory.
        Hazards:    As load_picture() and to_target().
        """
        picture = load_picture(self.paths[index])
        return to_tensor(picture.rgb), to_target(picture, self._names)


def _as_lists(batch: list[tuple[torch.Tensor, Target]]) -> tuple[list[torch.Tensor], list[Target]]:
    """
    Purpose:    Mask R-CNN wants lists, because every picture has a different number of items.
    Input:      batch, examples from PictureSet.
    Output:     Pictures and targets as two lists.
    Complexity: O(batch) time and memory.
    Hazards:    None.
    """
    pictures, targets = zip(*batch, strict=True)
    return list(pictures), list(targets)


def learning_rate_factor(batch: int, warmup: int, total: int) -> float:
    """
    Purpose:    Slow start, then a smooth slowdown towards the end.
    Input:      batch, number of batches done. warmup and total, in batches.
    Output:     Factor for the learning rate, 0 to 1.
    Complexity: O(1) time and memory.
    Hazards:    None.
    """
    return min((batch + 1) / warmup, (1 + math.cos(math.pi * min(batch / total, 1))) / 2)


def score_model(
    model: MaskRCNN,
    pictures: PictureSet,
    names: Sequence[str],
    params: DetectorParams,
    device: str,
) -> tuple[list[Scored], int]:
    """
    Purpose:    Scores a model on pictures it did not learn from.
    Input:      model on device. pictures. names. params. device.
    Output:     Scored items of all pictures, and the number of outlines that fit no item.
    Complexity: One pass of the network per picture.
    Hazards:    Leaves the model in eval mode.
    """
    model.eval()
    scored, extra = [], 0
    for path in pictures.paths:
        picture = load_picture(path)
        found = find_items(model, names, picture.rgb, params, device)
        items, unmatched = score_picture(picture, found, params.min_overlap)
        scored += items
        extra += unmatched
    return scored, extra


def train_detector(
    pictures: Path,
    run_dir: Path,
    names: Sequence[str],
    size_px: tuple[int, int],
    params: DetectorParams,
    device: str,
    pretrained: bool = True,
) -> Path:
    """
    Purpose:    From labelled pictures to a detector for the objects of the database.
    Input:      pictures, folder with the groups train and val. run_dir, output. names of the
                objects. size_px, picture height and width. params. device. pretrained, False
                only for tests, which must not download anything.
    Output:     Path of best.pt: the epoch whose weakest object type was found most often.
    Complexity: O(epochs * pictures) passes of the network.
    Hazards:    RuntimeError if the loss is no longer a number, or if the GPU runs out of memory;
                then lower batch_size. Full precision on purpose: GTX 16xx cards are known to
                return NaN with half precision. A stopped run can't be continued, but best.pt
                stays.
    """
    torch.manual_seed(params.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    model = build_model(names, size_px, params, pretrained).to(device)
    loader = DataLoader(
        PictureSet(pictures / Group.TRAIN, names),
        params.batch_size,
        shuffle=True,
        num_workers=params.loader_workers,
        collate_fn=_as_lists,
    )
    held_back = PictureSet(pictures / Group.VAL, names)
    weights = [w for w in model.parameters() if w.requires_grad]
    optimizer = torch.optim.SGD(
        weights, params.learning_rate, params.momentum, weight_decay=params.weight_decay
    )
    factor = partial(
        learning_rate_factor, warmup=params.warmup_batches, total=params.epochs * len(loader)
    )
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    best_path, best, start = run_dir / "best.pt", -1.0, time.monotonic()
    for epoch in range(1, params.epochs + 1):
        model.train()
        total = 0.0
        for images, targets in loader:
            images = [image.to(device) for image in images]
            targets = [{key: value.to(device) for key, value in t.items()} for t in targets]
            loss = sum(model(images, targets).values())
            # NEGATIVE SPACE
            if not torch.isfinite(loss):
                raise RuntimeError(f"the loss became {loss.item()} in epoch {epoch}")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(weights, params.max_grad_norm)
            optimizer.step()
            schedule.step()
            total += loss.item()
        scored, extra = score_model(model, held_back, names, params, device)
        weakest = min(share_found(scored, names).values())
        minutes = (time.monotonic() - start) / 60
        print(
            f"\nepoch {epoch}/{params.epochs}  {minutes:.0f} min  loss {total / len(loader):.3f}"
        )
        print(report(scored, extra), flush=True)
        if weakest > best:
            best = weakest
            save_model(best_path, model, names, size_px)
    return best_path
