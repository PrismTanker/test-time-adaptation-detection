import logging
from pathlib import Path

import torch
from torch import nn
from yacs.config import CfgNode as CfgNode

from models.mobilenet import load_mobilenet
from models.resnet50 import load_resnet50
from models.swint import load_swint
from models.swinv2 import load_swinv2
from models.yolo26 import load_yolo26

from methods.source import setup_source


def load_model(cfg: CfgNode, device: torch.device) -> nn.Module:
    """
    Helper to call the correct model constructor.
    Add your model constructor to this junction.

    Args:
        cfg (CfgNode): Model configuration.
        device (torch.device): Device to load model onto.

    Raises:
        ValueError: If model selection is not recognized.

    Returns:
        nn.Module: Loaded model.
    """
    checkpoint = Path(cfg.CHECKPOINT).resolve() if cfg.CHECKPOINT else None
    match cfg.NAME:
        case "mobilenet":
            return load_mobilenet(
                checkpoint=checkpoint,
                num_classes=cfg.NUM_CLASSES,
                device=device,
            )
        case "resnet50":
            return load_resnet50(checkpoint, cfg.NUM_CLASSES, device)
        case "swinv2":
            return load_swinv2(checkpoint, cfg.NUM_CLASSES, device)
        case "swint":
            return load_swint(checkpoint, cfg.NUM_CLASSES, device)
        case "yolo26m" | "yolo26x" | "yolo26n":
            return load_yolo26(checkpoint, cfg.NUM_CLASSES, device, scale=cfg.NAME[-1])
        case _:
            raise ValueError(f"Unknown detector: {cfg.NAME}")

    
def setup_tta(model: nn.Module, cfg: CfgNode, device: torch.device) -> nn.Module:
    """
    Helper to call the correct TTA wrapper.
    Add your method constructor to this junction.

    Args:
        model (nn.Module): Model to wrap.
        method (str): Method to use.
        device (torch.device): inference and training device.

    Raises:
        ValueError: If method selection is not recognised.

    Returns:
        nn.Module: Wrapped model.
    """
    match cfg.TYPE:
        case "source":
            return setup_source(model)
        case _:
            raise ValueError(f"Adaptation method '{cfg.TYPE}' is not supported!")
