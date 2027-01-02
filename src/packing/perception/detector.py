"""
detector.py
What:  The detector: names every item in a picture and outlines it. Mask R-CNN of torchvision.
Core:  none
Shell: load_detector_params, build_model, save_model, Detector (runs on the GPU)
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from torchvision.models.detection import MaskRCNN, MaskRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.ops import nms
from torchvision.transforms.functional import to_tensor

from packing.sim.params import read_block

BACKBONE, TRAINED_LAYERS, MASK_LAYER_SIZE = "resnet50", 3, 256


# TYPED
@dataclass(frozen=True)
class DetectorParams:
    """tunable.detector of params.yaml."""

    min_score: float
    mask_threshold: float
    max_box_overlap: float
    seed: int
    epochs: int
    batch_size: int
    learning_rate: float
    momentum: float
    weight_decay: float
    warmup_batches: int
    max_grad_norm: float
    loader_workers: int
    min_overlap: float
    target_found: float


@dataclass(frozen=True, eq=False)
class Detection:
    """
    One item the detector sees.
    score: how sure it is, 0 to 1.
    mask:  (h, w) bool, True on the pixels of the item.
    """

    name: str
    score: float
    mask: np.ndarray


def load_detector_params(path: str | Path) -> DetectorParams:
    """
    Purpose:    The same settings for training, scoring and packing.
    Input:      path to params.yaml.
    Output:     DetectorParams, validated.
    Complexity: O(file size) time and memory.
    Hazards:    KeyError or TypeError on missing or unknown keys, ValueError on bad values.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    params = read_block(raw["tunable"]["detector"], DetectorParams)
    # CONTRACT
    if min(params.epochs, params.batch_size, params.warmup_batches) < 1:
        raise ValueError("epochs, batch_size and warmup_batches must be at least 1")
    shares = (params.min_score, params.mask_threshold, params.max_box_overlap, params.min_overlap)
    if not all(0 < share < 1 for share in shares):
        raise ValueError("scores, thresholds and overlaps must be between 0 and 1")
    return params


def build_model(
    names: Sequence[str], size_px: tuple[int, int], params: DetectorParams, pretrained: bool
) -> MaskRCNN:
    """
    Purpose:    Mask R-CNN with one output per object of the database.
    Input:      names of the objects. size_px, picture height and width. params. pretrained, True
                starts from weights trained on everyday photos (COCO).
    Output:     Model on the CPU. Output 0 is the background, output k is names[k - 1].
    Complexity: O(weights) time and memory, 44 million of them.
    Hazards:    pretrained downloads about 170 MB once. Pictures keep their size: the default
                would enlarge them and need more GPU memory. The first two of the five
                backbone layers stay as they are, which saves memory too.
    """
    start = MaskRCNN_ResNet50_FPN_Weights.COCO_V1
    backbone = resnet_fpn_backbone(
        backbone_name=BACKBONE, weights=None, trainable_layers=TRAINED_LAYERS
    )
    model = MaskRCNN(
        backbone,
        num_classes=len(start.meta["categories"]),
        min_size=min(size_px),
        max_size=max(size_px),
        box_score_thresh=params.min_score,
    )
    if pretrained:
        model.load_state_dict(start.get_state_dict(check_hash=True))
    outputs, heads = len(names) + 1, model.roi_heads
    heads.box_predictor = FastRCNNPredictor(heads.box_predictor.cls_score.in_features, outputs)
    heads.mask_predictor = MaskRCNNPredictor(
        heads.mask_predictor.conv5_mask.in_channels, MASK_LAYER_SIZE, outputs
    )
    return model


def save_model(
    path: Path, model: MaskRCNN, names: Sequence[str], size_px: tuple[int, int]
) -> None:
    """
    Purpose:    Keeps the weights together with the object names they stand for.
    Input:      path. model. names and size_px as given to build_model().
    Output:     None. Writes the file.
    Complexity: O(weights) time and memory.
    Hazards:    Overwrites an existing file.
    """
    torch.save(
        {"weights": model.state_dict(), "names": list(names), "size_px": list(size_px)}, path
    )


class Detector:
    """
    A trained model, ready to look at pictures.
    names: objects it was trained on. Anything else on the table is missed or gets a wrong name.
    """

    def __init__(self, path: Path, params: DetectorParams, device: str) -> None:
        """
        Purpose:    Loads what train_detector.py saved.
        Input:      path of best.pt. params. device, "cuda" or "cpu".
        Output:     None.
        Complexity: O(weights) time and memory.
        Hazards:    FileNotFoundError before the first training.
        """
        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.names, self._params, self._device = tuple(saved["names"]), params, device
        model = build_model(self.names, tuple(saved["size_px"]), params, pretrained=False)
        model.load_state_dict(saved["weights"])
        self._model = model.to(device).eval()

    def find(self, rgb: np.ndarray) -> list[Detection]:
        """
        Purpose:    Answers "what lies where" from the colour picture alone.
        Input:      rgb (h, w, 3) uint8, as WristCamera gives it.
        Output:     Detections, the surest first.
        Complexity: One pass of the network.
        Hazards:    Outlines of neighbours can overlap by a few pixels.
        """
        return find_items(self._model, self.names, rgb, self._params, self._device)


@torch.inference_mode()
def find_items(
    model: MaskRCNN, names: Sequence[str], rgb: np.ndarray, params: DetectorParams, device: str
) -> list[Detection]:
    """
    Purpose:    One picture through the network, also in the middle of a training.
    Input:      model in eval mode on device. names, as for build_model(). rgb (h, w, 3) uint8.
                params. device.
    Output:     Detections, the surest first.
    Complexity: One pass of the network, plus O(detections * pixels).
    Hazards:    In training mode the model wants labels and fails. Mask R-CNN removes doubles per
                name only, so one item could come back as tomato and as onion; nms() over all
                names stops that.
    """
    answer = model([to_tensor(rgb).to(device)])[0]
    kept = nms(answer["boxes"], answer["scores"], params.max_box_overlap)
    labels, scores = answer["labels"][kept].tolist(), answer["scores"][kept].tolist()
    masks = (answer["masks"][kept, 0] > params.mask_threshold).cpu().numpy()
    return [
        Detection(names[label - 1], score, mask)
        for label, score, mask in zip(labels, scores, masks, strict=True)
        if mask.any()
    ]
