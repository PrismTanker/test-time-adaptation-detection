"""
Builds upon: https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py
Corresponding paper: https://ieeexplore.ieee.org/abstract/document/7780459
"""

import torch
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2,
)

from models.two_stage import TwoStageDetector


def load_resnet50(checkpoint, num_classes, device):
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    if not checkpoint and num_classes != len(weights.meta["categories"]):
        raise ValueError("A custom class count requires MODEL.CHECKPOINT")
    detector = fasterrcnn_resnet50_fpn_v2(
        weights=None if checkpoint else weights, weights_backbone=None, num_classes=num_classes
    )
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(state, "detector.")
        detector.load_state_dict(state)
    return TwoStageDetector(detector).to(device)
