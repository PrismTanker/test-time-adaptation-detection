"""
Builds upon: https://github.com/microsoft/Swin-Transformer
Corresponding Paper: https://ieeexplore.ieee.org/abstract/document/9710580
"""

import re
from collections import OrderedDict

import torch
from torch import nn
from torchvision.models.swin_transformer import SwinTransformer
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops import FeaturePyramidNetwork, MultiScaleRoIAlign, roi_align
from torchvision.ops.feature_pyramid_network import LastLevelMaxPool

from models.two_stage import COCO_IDS, TwoStageDetector

WEIGHTS_URL = ("https://github.com/SwinTransformer/storage/releases/download/v1.0.3/"
               "mask_rcnn_swin_tiny_patch4_window7_1x.pth")


class SwinPyramid(nn.Module):
    out_channels = 256

    def __init__(self):
        super().__init__()
        self.features = SwinTransformer(
            patch_size=[4, 4], embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
            window_size=[7, 7], stochastic_depth_prob=0.1
        ).features
        widths = [96, 192, 384, 768]
        self.norms = nn.ModuleList(nn.LayerNorm(width) for width in widths)
        self.fpn = FeaturePyramidNetwork(widths, self.out_channels, extra_blocks=LastLevelMaxPool())

    def forward(self, x):
        outputs = OrderedDict()
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i % 2:
                stage = i // 2
                outputs[str(stage)] = self.norms[stage](x).permute(0, 3, 1, 2).contiguous()
        return self.fpn(outputs)


class SwinAnchors(AnchorGenerator):
    def __init__(self):
        super().__init__(
            sizes=((32,), (64,), (128,), (256,), (512,)),
            aspect_ratios=((0.5, 1., 2.),) * 5
        )

    def generate_anchors(self, scales, aspect_ratios, dtype=torch.float32, device="cpu"):
        # The upstream detector keeps fractional anchor widths and heights.
        ratios = torch.tensor(aspect_ratios, device=device, dtype=dtype).sqrt()
        w, h = scales[0] / ratios, scales[0] * ratios
        return torch.stack([-w, -h, w, h], dim=1) / 2

    def grid_anchors(self, grid_sizes, strides):
        # P6 can have an odd parent size. Its stride is still 64 pixels.
        return super().grid_anchors(grid_sizes, [(s, s) for s in (4, 8, 16, 32, 64)])


class AlignedPool(MultiScaleRoIAlign):
    """Match MMDetection's level assignment and aligned, adaptive ROI sampling."""
    def __init__(self):
        super().__init__(["0", "1", "2", "3"], output_size=7, sampling_ratio=0)

    def forward(self, features, boxes, image_shapes):
        rois = torch.cat([nn.functional.pad(b, (1, 0), value=i) for i, b in enumerate(boxes)])
        sizes = (rois[:, 3:5] - rois[:, 1:3]).prod(dim=1).sqrt()
        levels = (sizes / 56 + 1e-6).log2().floor().long().clamp(0, 3)
        pooled = features["0"].new_zeros((len(rois), features["0"].shape[1], 7, 7))
        for level, name in enumerate(self.featmap_names):
            indices = torch.where(levels == level)[0]
            if indices.numel():
                pooled[indices] = roi_align(
                    features[name], rois[indices], 7,
                    1 / (4 * 2 ** level), 0, aligned=True
                )
        return pooled


def convert_upstream(state):
    # The two frameworks implement the same patch-merging channel order.
    rules = [
        (r"backbone\.patch_embed\.proj", "backbone.features.0.0"),
        (r"backbone\.patch_embed\.norm", "backbone.features.0.2"),
        (r"backbone\.layers\.(\d)\.blocks\.", lambda m: f"backbone.features.{2*int(m[1])+1}."),
        (r"backbone\.layers\.(\d)\.downsample\.", lambda m: f"backbone.features.{2*int(m[1])+2}."),
        (r"backbone\.norm(\d)", r"backbone.norms.\1"),
        (r"neck\.lateral_convs\.(\d)\.conv", r"backbone.fpn.inner_blocks.\1.0"),
        (r"neck\.fpn_convs\.(\d)\.conv", r"backbone.fpn.layer_blocks.\1.0"),
        (r"rpn_head\.rpn_conv", "rpn.head.conv.0.0"),
        (r"rpn_head\.rpn_cls", "rpn.head.cls_logits"),
        (r"rpn_head\.rpn_reg", "rpn.head.bbox_pred"),
        (r"roi_head\.bbox_head\.shared_fcs\.0", "roi_heads.box_head.fc6"),
        (r"roi_head\.bbox_head\.shared_fcs\.1", "roi_heads.box_head.fc7"),
        (r"roi_head\.bbox_head\.fc_cls", "roi_heads.box_predictor.cls_score"),
        (r"roi_head\.bbox_head\.fc_reg", "roi_heads.box_predictor.bbox_pred"),
    ]
    result = {}
    for key, value in state.items():
        if key.startswith("roi_head.mask_head."):
            continue
        for pattern, replacement in rules:
            if re.match(pattern, key):
                key = re.sub(pattern, replacement, key, count=1)
                break
        key = key.replace(".mlp.fc1.", ".mlp.0.").replace(".mlp.fc2.", ".mlp.3.")
        if key.endswith("relative_position_index"):
            value = value.flatten()
        if key.startswith("roi_heads.box_predictor.cls_score"):
            value = torch.cat([value[-1:], value[:-1]])  # background last -> first
        if key.startswith("roi_heads.box_predictor.bbox_pred"):
            value = torch.cat([torch.zeros_like(value[:4]), value])
        result[key] = value
    return result


def load_swint(checkpoint, num_classes, device):
    if not checkpoint and num_classes != 91:
        raise ValueError("The upstream Swin-T weights use COCO categories")
    coco = num_classes == 91
    detector = FasterRCNN(
        SwinPyramid(), 
        num_classes=81 if coco else num_classes,
        rpn_anchor_generator=SwinAnchors(),
        box_roi_pool=AlignedPool(), 
        rpn_pre_nms_top_n_test=1000
    )
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    else:
        state = torch.hub.load_state_dict_from_url(
            WEIGHTS_URL, map_location="cpu", weights_only=True, check_hash=True,
            file_name="swin_t_detection-b67f9d6c.pth"
        )
    if "state_dict" in state:
        state = convert_upstream(state["state_dict"])
    nn.modules.utils.consume_prefix_in_state_dict_if_present(state, "detector.")
    detector.load_state_dict(state)
    return TwoStageDetector(detector, (0, *COCO_IDS) if coco else None).to(device)
