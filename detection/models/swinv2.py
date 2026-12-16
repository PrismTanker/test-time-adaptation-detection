"""
Builds upon: https://github.com/microsoft/Swin-Transformer
Corresponding Paper: https://ieeexplore.ieee.org/document/9879380
"""


import logging
import re
from collections import OrderedDict

import torch
from torch import nn
from torchvision.models.detection import FasterRCNN
from torchvision.models.swin_transformer import PatchMergingV2, SwinTransformerBlockV2
from torchvision.ops.misc import Permute
from torchvision.ops import FeaturePyramidNetwork
from torchvision.ops.feature_pyramid_network import LastLevelMaxPool

from models.two_stage import TwoStageDetector

WEIGHTS_URL = ("https://github.com/SwinTransformer/storage/releases/download/v2.0.0/"
               "swinv2_large_patch4_window12to24_192to384_22kto1k_ft.pth")

logger = logging.getLogger(__name__)


class SwinV2LargeEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Sequential(
            nn.Conv2d(3, 192, kernel_size=4, stride=4), Permute([0, 2, 3, 1]), nn.LayerNorm(192))
        self.layers = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        depths = (2, 2, 18, 2)
        block_id = 0
        for stage, depth in enumerate(depths):
            dim = 192 * 2**stage
            resolution = 96 // 2**stage
            window = min(24, resolution)
            # The published 384px checkpoint retains the coordinate scale from
            # 192px pretraining, including the smaller final-stage window.
            axis = torch.arange(1 - window, window, dtype=torch.float32)
            coords = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1)
            coords = coords / (window // 2 - 1) * 8
            coords = (coords.sign() * coords.abs().add(1).log2() / 3).unsqueeze(0)
            blocks = []
            for i in range(depth):
                shift = window // 2 if i % 2 and window < resolution else 0
                block = SwinTransformerBlockV2(
                    dim, 6 * 2**stage, [window, window], [shift, shift],
                    stochastic_depth_prob=0.2 * block_id / (sum(depths) - 1)
                )
                block.attn.relative_coords_table.copy_(coords)
                blocks.append(block)
                block_id += 1
            self.layers.append(nn.Sequential(*blocks))
            if stage < len(depths) - 1:
                self.downsamples.append(PatchMergingV2(dim))
        self.norm = nn.LayerNorm(1536)

    def forward(self, x):
        x = self.patch_embed(x)
        features = OrderedDict()
        for i, layer in enumerate(self.layers):
            if i:
                x = self.downsamples[i - 1](x)
            x = layer(x)
            feature = self.norm(x) if i == len(self.layers) - 1 else x
            features[str(i)] = feature.permute(0, 3, 1, 2).contiguous()
        return features


def _convert_encoder(state, encoder, *, microsoft):
    """Translate official or legacy encoder keys into TorchVision block parameters."""
    converted = dict(encoder.named_buffers())
    for key, value in state.items():
        if key.endswith(("attn_mask", "relative_coords_table", "relative_position_index")):
            continue
        if microsoft and key in ("head.weight", "head.bias"):
            continue
        key = key.replace("patch_embed.proj.", "patch_embed.0.")
        key = key.replace("patch_embed.norm.", "patch_embed.2.")
        merge = re.fullmatch(r"layers[.](\d+)[.]downsample[.](.+)", key)
        if merge:
            # Microsoft merges after a stage. The legacy encoder merged before it.
            index = int(merge[1]) if microsoft else int(merge[1]) - 1
            key = f"downsamples.{index}.{merge[2]}"
        if key.endswith(".attn.q_bias"):
            v_key = key.removesuffix("q_bias") + "v_bias"
            value = torch.cat((value, torch.zeros_like(value), state[v_key]))
            key = key.removesuffix("q_bias") + "qkv.bias"
        elif key.endswith(".attn.v_bias"):
            if key.removesuffix("v_bias") + "q_bias" not in state:
                raise ValueError(f"Missing query bias for {key}")
            continue
        key = key.replace(".blocks.", ".")
        key = key.replace(".mlp.fc1.", ".mlp.0.").replace(".mlp.fc2.", ".mlp.3.")
        converted[key] = value
    return converted


class SwinV2Pyramid(nn.Module):
    out_channels = 256

    def __init__(self):
        super().__init__()
        self.encoder = SwinV2LargeEncoder()
        self.fpn = FeaturePyramidNetwork(
            [192, 384, 768, 1536], 
            self.out_channels,
            extra_blocks=LastLevelMaxPool()
        )

    def forward(self, x):
        return self.fpn(self.encoder(x))


def load_swinv2(checkpoint, num_classes, device):
    backbone = SwinV2Pyramid()
    # Preserve aspect ratio and pad the batch to the official 384 x 384 input.
    detector = FasterRCNN(
        backbone, num_classes=num_classes, min_size=384, max_size=384, size_divisible=384
    )
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    else:
        state = torch.hub.load_state_dict_from_url(
            WEIGHTS_URL, map_location="cpu", weights_only=True, check_hash=True,
            file_name="swinv2_large_384-f4e78e3e433f.pth"
        )
    if "model" in state:
        backbone.encoder.load_state_dict(
            _convert_encoder(state["model"], backbone.encoder, microsoft=True)
        )
        logger.warning("Loaded Microsoft's ImageNet SwinV2-L/384 backbone. The FPN, RPN and "
                       "ROI heads are randomly initialised. Train the detector on labelled "
                       "source images before interpreting detection AP or TTA results.")
    else:
        nn.modules.utils.consume_prefix_in_state_dict_if_present(state, "detector.")
        prefix = "backbone.encoder."
        if prefix + "patch_embed.proj.weight" in state:
            old = {k[len(prefix):]: state.pop(k) for k in list(state) if k.startswith(prefix)}
            converted = _convert_encoder(old, backbone.encoder, microsoft=False)
            state.update({prefix + k: v for k, v in converted.items()})
        detector.load_state_dict(state)
    return TwoStageDetector(detector).to(device)
