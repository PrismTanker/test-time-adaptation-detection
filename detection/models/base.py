from torch import nn, Tensor
from typing import Iterable


class DetectionModel(nn.Module):
    """
    Standardised interface for the Base Detectors used in TTA experiments.
    Exposes raw detector output prior to processing of final result.

    forward will spit out a dictionary with keys: "boxes", "scores", and "labels" 
    """

    # Mapping as output assists with TTA generalisability between models.
    # TODO making this a dictionary bludgeons performance. Is there a tensor map equivalent?
    def forward_raw(self, images: Iterable) -> dict[str, Tensor]:
        raise NotImplementedError("Abstract detection model should not be used for inference")

    # One dict per image
    def from_raw(self, **raw) -> list[dict[str, Tensor]]:
        raise NotImplementedError("Abstract detection model should not be used for inference")

    def forward(self, images: Iterable) -> list[dict[str, Tensor]]:
        return self.from_raw(**self.forward_raw(images))
    