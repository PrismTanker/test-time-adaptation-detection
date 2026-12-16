"""Convert a trusted Ultralytics YOLO26 detection checkpoint to the native state dict."""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.yolo26 import YOLO26

# TODO cleanup
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--scale", choices=("n", "m", "x"), default="n")
    args = parser.parse_args()
    from ultralytics import YOLO  # Only needed during conversion.

    source = YOLO(str(args.checkpoint), task="detect").model
    # Keep the one-to-one detector. The one-to-many auxiliary branches are used in training.
    state = {name: tensor.detach().cpu() for name, tensor in source.state_dict().items()
             if not name.startswith(("model.23.cv2.", "model.23.cv3."))}
    model = YOLO26(range(1, source.model[-1].nc + 1), args.scale)
    model.load_state_dict(state, strict=True)
    # Store floating tensors at the precision of the released checkpoints.
    state = {k: v.half() if v.is_floating_point() else v for k, v in state.items()}
    torch.save(state, args.destination)


if __name__ == "__main__":
    main()
