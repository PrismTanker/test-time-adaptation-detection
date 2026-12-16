"""
Builds upon: https://github.com/pytorch/vision/blob/main/torchvision/models/mobilenetv3.py
Corresponding paper: https://ieeexplore.ieee.org/abstract/document/9008835 
"""

import logging
from pathlib import Path

import torch
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.models.detection.transform import resize_boxes

from models.base import DetectionModel

logger = logging.getLogger(__name__)

class SSDLiteDetector(DetectionModel):
    def __init__(self, detector):
        super().__init__()
        self.detector = detector
        self.eval()

    def forward_raw(self, images):
        """
        Return pre-softmax logits and encoded box deltas for every anchor.
        
        For single-image TTA, keep BatchNorm layers operating on 1x1 feature
        maps in evaluation mode with stored running statistics. Computing batch
        statistics at those layers requires at least two images. Gradients
        through the logits remain available in evaluation mode
        """
        images = list(images)
        original_sizes = [image.shape[-2:] for image in images]
        batch, _ = self.detector.transform(images)
        features = self.detector.backbone(batch.tensors)
        levels = list(features.values())
        head = self.detector.head(levels)
        return dict(
            class_logits=head["cls_logits"], box_deltas=head["bbox_regression"],
            anchors=self.detector.anchor_generator(batch, levels), features=features,
            image_sizes=batch.image_sizes, original_sizes=original_sizes,
        )

    def from_raw(self, **raw):
        """
        Decode and suppress boxes, then restore each image's original coordinates.
        """
        head = {"cls_logits": raw["class_logits"], "bbox_regression": raw["box_deltas"]}
        predictions = self.detector.postprocess_detections(head, raw["anchors"], raw["image_sizes"])
        # The transform's postprocess skips resizing in training mode during TTA.
        for prediction, resized, original in zip(predictions, raw["image_sizes"], raw["original_sizes"]):
            prediction["boxes"] = resize_boxes(prediction["boxes"], resized, original)
        return predictions


def load_mobilenet(checkpoint: Path | None, num_classes: int, device: torch.device) -> SSDLiteDetector:
    if checkpoint:
        model = ssdlite320_mobilenet_v3_large(
            weights=None, weights_backbone=None, num_classes=num_classes)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(state, "detector.")
        model.load_state_dict(state)
        logger.info("Successfully restored detection model from %s", checkpoint)
    else:
        weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        if num_classes != len(weights.meta["categories"]):
            raise ValueError("A custom class count requires MODEL.CHECKPOINT")
        model = ssdlite320_mobilenet_v3_large(weights=weights)
    return SSDLiteDetector(model).to(device)
