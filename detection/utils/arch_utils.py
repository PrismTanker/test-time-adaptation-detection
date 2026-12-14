import logging
from pathlib import Path

import torch
from torch import nn
from yacs.config import CfgNode as CfgNode

from models.mobilenet import load_mobilenet

from methods.source import setup_source


logger = logging.getLogger(__name__)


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
    match cfg.NAME:
        case "mobilenet":
            return load_mobilenet(
                checkpoint=Path(cfg.CHECKPOINT).resolve() if cfg.CHECKPOINT else None,
                num_classes=cfg.NUM_CLASSES,
                device=device,
                logger=logger
            )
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
