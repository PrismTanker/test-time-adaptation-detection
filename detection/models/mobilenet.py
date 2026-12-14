from pathlib import Path
from logging import Logger

import torch
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)

def load_mobilenet(
        checkpoint: Path | None, 
        num_classes: int, 
        device: torch.device,
        logger: Logger
) -> ssdlite320_mobilenet_v3_large:
    if checkpoint:
        model = ssdlite320_mobilenet_v3_large(
            weights=None, weights_backbone=None, num_classes=num_classes)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        logger.info("Successfully restored detection model from %s", checkpoint)
    else:
        weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        if num_classes != len(weights.meta["categories"]):
            raise ValueError("A custom class count requires MODEL.CHECKPOINT")
        model = ssdlite320_mobilenet_v3_large(weights=weights)
    return model.to(device)