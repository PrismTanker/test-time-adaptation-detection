from pathlib import Path

from torch.utils.data import DataLoader
from yacs.config import CfgNode as CfgNode

from datasets.coco import create_coco_loader

def create_data_loader(
        cfg: CfgNode,
        batch_size: int,
        shuffle: bool = False,
) -> DataLoader:
    """
    Helper to construct the appropriate dataloader for the desired dataset.
    Add your dataset to this junction.

    Args:
        cfg (CfgNode): Dataset configuration information.
        batch_size (int): Number of images in loaded batch.
        shuffle (bool, optional): Shuffle dataset before batching. Defaults to False.

    Raises:
        ValueError: If dataset structure selection is unrecognized.

    Returns:
        Dataloader: Data loader to use for TTA evaluation.
    """
    match cfg.TYPE:
        case "coco":
            return create_coco_loader(
                    Path(cfg.DATA_DIR).resolve(),
                    Path(cfg.ANNOTATIONS).resolve(),
                    batch_size,
                    shuffle,
                    cfg.WORKERS,
            )
        case _:
            raise ValueError(f"Dataset type '{cfg.TYPE}' is not supported!")