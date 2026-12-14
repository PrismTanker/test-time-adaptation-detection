# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Configuration file (powered by YACS)."""

import argparse
import os
import sys
import logging
import random
import torch
import numpy as np
from datetime import datetime
from iopath.common.file_io import g_pathmgr
from yacs.config import CfgNode as CfgNode


# Global config object (example usage: from detection.conf import cfg)
_C = CfgNode()
cfg = _C

# ---------------------------------- Misc options --------------------------- #

# Name of experiment
_C.EXP_NAME = ""

# Output directory
_C.SAVE_DIR = "./output/detection"

# Save bounding-box predictions
_C.SAVE_PREDICTIONS = False

# Log destination (in SAVE_DIR)
_C.LOG_DEST = "log.txt"

# Log datetime
_C.LOG_TIME = ''

# Seed to use. If None, seed is not set!
# Note that non-determinism is still present due to non-deterministic GPU ops.
_C.RNG_SEED = 1

# Deterministic experiments.
_C.DETERMINISM = False

# Optional description of a config
_C.DESC = ""

# Config destination (in SAVE_DIR)
_C.CFG_DEST = "config.yaml"

# ---------------------------- Dataset options ------------------------------ #
_C.DATASET = CfgNode()

# Dataset Structure (Which loader to use)
_C.DATASET.TYPE = "coco"

# Root directory for image files
_C.DATASET.DATA_DIR = "./data/val2017"

# instances file/folder
_C.DATASET.ANNOTATIONS = "./data/annotations/instances_val2017.json"

# Number of data loading workers
_C.DATASET.WORKERS = 0

# ----------------------------- Model options ------------------------------- #
_C.MODEL = CfgNode()

# Name of the architecture
_C.MODEL.NAME = "mobilenet"

# Number of output classes, including background
_C.MODEL.NUM_CLASSES = 91

# Local detector state dictionary. Empty selects TorchVision COCO weights.
_C.MODEL.CHECKPOINT = ""

# ------------------------------- Method options ---------------------------- #
_C.METHOD = CfgNode()

# Adaptation Method
_C.METHOD.TYPE = "source"

# ------------------------------- Testing options --------------------------- #
_C.TEST = CfgNode()

# Batch size for evaluation
_C.TEST.BATCH_SIZE = 1

# Shuffle dataset prior to batching, rather than use order of appearance
_C.TEST.SHUFFLE = False

# Evaluation device
_C.TEST.DEVICE = "auto"

# --------------------------------- CUDNN options --------------------------- #
_C.CUDNN = CfgNode()

# Benchmark to select fastest CUDNN algorithms (best for fixed input sizes)
_C.CUDNN.BENCHMARK = False

# --------------------------------- Default config -------------------------- #
_CFG_DEFAULT = _C.clone()
_CFG_DEFAULT.freeze()


def assert_and_infer_cfg():
    """Checks config values invariants."""
    if cfg.MODEL.ADAPTATION != "source":
        raise ValueError(f"Unknown detection adaptation method: {cfg.MODEL.ADAPTATION}")
    if cfg.TEST.BATCH_SIZE < 1 or cfg.TEST.WORKERS < 0:
        raise ValueError("BATCH_SIZE must be positive and WORKERS must be non-negative")


def merge_from_file(cfg_file):
    with g_pathmgr.open(cfg_file, "r") as f:
        cfg = _C.load_cfg(f)
    _C.merge_from_other_cfg(cfg)


def dump_cfg():
    """Dumps the config to the output directory."""
    cfg_file = os.path.join(_C.SAVE_DIR, _C.CFG_DEST)
    with g_pathmgr.open(cfg_file, "w") as f:
        _C.dump(stream=f)


def load_cfg(out_dir, cfg_dest="config.yaml"):
    """Loads config from specified output directory."""
    cfg_file = os.path.join(out_dir, cfg_dest)
    merge_from_file(cfg_file)


def reset_cfg():
    """Reset config to initial state."""
    cfg.defrost()
    cfg.merge_from_other_cfg(_CFG_DEFAULT)


def increment_path(dir_path, name):
    # Reserve the directory so simultaneous runs cannot share their outputs.
    g_pathmgr.mkdirs(dir_path)
    num = 0
    while True:
        candidate = f"{name}_{num}"
        try:
            os.mkdir(os.path.join(dir_path, candidate))
            return candidate
        except FileExistsError:
            num += 1


def load_cfg_from_args(description="Config options."):
    """Load config from command line args and set any specified options."""
    current_time = datetime.now().strftime("%y%m%dT%H%M%S")
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--cfg", dest="cfg_file", type=str, required=True,
                        help="Config file location")
    parser.add_argument("opts", default=None, nargs=argparse.REMAINDER,
                        help="See conf.py for all options")
    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(1)
    args = parser.parse_args()

    reset_cfg()
    merge_from_file(args.cfg_file)
    cfg.merge_from_list(args.opts)
    assert_and_infer_cfg()

    log_dest = os.path.basename(args.cfg_file)
    log_dest = log_dest.replace('.yaml', '_{}.txt'.format(current_time))

    cfg.EXP_NAME = increment_path(cfg.SAVE_DIR, cfg.EXP_NAME or cfg.MODEL.ADAPTATION)
    cfg.SAVE_DIR = os.path.join(cfg.SAVE_DIR, cfg.EXP_NAME)
    cfg.LOG_TIME, cfg.LOG_DEST = current_time, log_dest
    cfg.freeze()
    dump_cfg()

    logging.basicConfig(
        level=logging.INFO,
        force=True,
        format="[%(asctime)s] [%(filename)s: %(lineno)4d]: %(message)s",
        datefmt="%y/%m/%d %H:%M:%S",
        handlers=[
            logging.FileHandler(os.path.join(cfg.SAVE_DIR, cfg.LOG_DEST)),
            logging.StreamHandler()
        ])

    if cfg.RNG_SEED is not None:
        torch.manual_seed(cfg.RNG_SEED)
        torch.cuda.manual_seed(cfg.RNG_SEED)
        np.random.seed(cfg.RNG_SEED)
        random.seed(cfg.RNG_SEED)

    torch.use_deterministic_algorithms(cfg.DETERMINISM)
    torch.backends.cudnn.deterministic = cfg.DETERMINISM
    torch.backends.cudnn.benchmark = cfg.CUDNN.BENCHMARK and not cfg.DETERMINISM

    logger = logging.getLogger(__name__)
    version = [torch.__version__, torch.version.cuda,
               torch.backends.cudnn.version()]
    logger.info(
        "PyTorch Version: torch={}, cuda={}, cudnn={}".format(*version))
    logger.info(cfg)
    return cfg


# Alias to maintain parity with segmentation branch
load_cfg_fom_args = load_cfg_from_args
