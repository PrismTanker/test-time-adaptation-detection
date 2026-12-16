import json
import logging
import os
from pathlib import Path

import torch
import wandb

from conf import cfg, load_cfg_fom_args
from utils.data_utils import create_data_loader 
from utils.arch_utils import setup_tta, load_model
from utils.eval_utils import evaluate_sequence

logger = logging.getLogger(__name__)


def main(description="Detection evaluation."):
    load_cfg_fom_args(description)

    # Check available devices.
    if cfg.TEST.DEVICE == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(cfg.TEST.DEVICE)
    logger.info("Model will run on %s", device)

    # Setup wandb logging
    with wandb.init(
        project="GradualDomainAdaptation", 
        name=cfg.EXP_NAME,
        config=dict(cfg), 
        dir=cfg.SAVE_DIR,
        mode=os.getenv("WANDB_MODE", "offline")
    ) as run:
        
        # Setup detection model
        base_model = load_model(
            cfg.MODEL,
            device,
        )

        # Setup test data loader
        test_loader = create_data_loader(
            cfg.DATASET,
            cfg.TEST.BATCH_SIZE,
            cfg.TEST.SHUFFLE,
        )

        # Wrap detection model with adaptation method
        model = setup_tta(
            base_model, 
            cfg.METHOD, 
            device
        )

        # Run experiment
        output = Path(cfg.SAVE_DIR)
        metrics = evaluate_sequence(model, test_loader, device, output, cfg.SAVE_PREDICTIONS)
        (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        run.log(metrics)
        logger.info("Final bbox AP for complete sequence: %s   AP = %.4f",
                    cfg.DATASET.ANNOTATIONS, metrics["AP"])


if __name__ == "__main__":
    main("Evaluation.")
