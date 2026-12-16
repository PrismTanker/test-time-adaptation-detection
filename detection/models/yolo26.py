"""
Builds upon: https://github.com/ultralytics/ultralytics
(AGPL-3.0). See models/licenses/.
Corresponding Paper: https://arxiv.org/abs/2509.25164
"""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from models.two_stage import COCO_IDS
from models.base import DetectionModel


class Conv(nn.Module):
    def __init__(self, cin, cout, kernel=1, stride=1, groups=1, activate=True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, kernel, stride, kernel // 2, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(cout, eps=0.001, momentum=0.03)
        self.act = nn.SiLU() if activate else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    def __init__(self, channels, hidden):
        super().__init__()
        self.cv1 = Conv(channels, hidden, 3)
        self.cv2 = Conv(hidden, channels, 3)

    def forward(self, x):
        return x + self.cv2(self.cv1(x))


class C3k(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = channels // 2
        self.cv1 = Conv(channels, hidden)
        self.cv2 = Conv(channels, hidden)
        self.m = nn.Sequential(Bottleneck(hidden, hidden), Bottleneck(hidden, hidden))
        self.cv3 = Conv(channels, channels)

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), dim=1))


class Attention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.heads = max(channels // 64, 1)
        self.width = channels // self.heads
        self.key_width = self.width // 2
        self.qkv = Conv(channels, self.heads * (2 * self.key_width + self.width), activate=False)
        self.proj = Conv(channels, channels, activate=False)
        self.pe = Conv(channels, channels, 3, groups=channels, activate=False)

    def forward(self, x):
        batch, channels, height, width = x.shape
        qkv = self.qkv(x).reshape(batch, self.heads, -1, height * width)
        q, k, v = qkv.split((self.key_width, self.key_width, self.width), dim=2)
        weights = ((q * self.key_width ** -0.5).transpose(-2, -1) @ k).softmax(-1)
        attended = (v @ weights.transpose(-2, -1)).reshape_as(x)
        return self.proj(attended + self.pe(v.reshape(batch, channels, height, width)))


class PSABlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.attn = Attention(channels)
        self.ffn = nn.Sequential(Conv(channels, channels * 2), Conv(channels * 2, channels, activate=False))

    def forward(self, x):
        x = x + self.attn(x)
        return x + self.ffn(x)


class C2PSA(nn.Module):
    def __init__(self, channels, repeats):
        super().__init__()
        self.cv1 = Conv(channels, channels)
        self.cv2 = Conv(channels, channels)
        self.m = nn.Sequential(*(PSABlock(channels // 2) for _ in range(repeats)))

    def forward(self, x):
        a, b = self.cv1(x).chunk(2, dim=1)
        return self.cv2(torch.cat((a, self.m(b)), dim=1))


class C3k2(nn.Module):
    def __init__(self, cin, cout, repeats, expansion=0.5, c3k=True, attention=False):
        super().__init__()
        hidden = int(cout * expansion)
        self.cv1 = Conv(cin, 2 * hidden)
        self.cv2 = Conv((2 + repeats) * hidden, cout)
        self.m = nn.ModuleList()
        for _ in range(repeats):
            if attention:
                block = nn.Sequential(Bottleneck(hidden, hidden // 2), PSABlock(hidden))
            elif c3k:
                block = C3k(hidden)
            else:
                block = Bottleneck(hidden, hidden // 2)
            self.m.append(block)

    def forward(self, x):
        parts = list(self.cv1(x).chunk(2, dim=1))
        for block in self.m:
            parts.append(block(parts[-1]))
        return self.cv2(torch.cat(parts, dim=1))


class SPPF(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.cv1 = Conv(channels, channels // 2, activate=False)
        self.cv2 = Conv(2 * channels, channels)
        self.pool = nn.MaxPool2d(5, 1, 2)

    def forward(self, x):
        features = [self.cv1(x)]
        for _ in range(3):
            features.append(self.pool(features[-1]))
        return x + self.cv2(torch.cat(features, dim=1))


class OneToOneHead(nn.Module):
    def __init__(self, classes, widths):
        super().__init__()
        hidden = max(widths[0], min(classes, 100))
        box_width = max(16, widths[0] // 4)
        self.one2one_cv2 = nn.ModuleList()
        self.one2one_cv3 = nn.ModuleList()
        for channels in widths:
            self.one2one_cv2.append(nn.Sequential(
                Conv(channels, box_width, 3), Conv(box_width, box_width, 3), nn.Conv2d(box_width, 4, 1)))
            self.one2one_cv3.append(nn.Sequential(
                nn.Sequential(Conv(channels, channels, 3, groups=channels), Conv(channels, hidden)),
                nn.Sequential(Conv(hidden, hidden, 3, groups=hidden), Conv(hidden, hidden)),
                nn.Conv2d(hidden, classes, 1)))

    def forward(self, features):
        logits, boxes = [], []
        for feature, stride, classify, regress in zip(features, (8, 16, 32), self.one2one_cv3, self.one2one_cv2):
            height, width = feature.shape[-2:]
            yy, xx = torch.meshgrid(
                    torch.arange(height, device=feature.device),
                    torch.arange(width, device=feature.device), 
                    indexing="ij"
            )
            centres = torch.stack((xx, yy)).to(feature.dtype) + 0.5
            left_top, right_bottom = regress(feature).chunk(2, dim=1)
            corners = torch.cat((centres - left_top, centres + right_bottom), dim=1) * stride
            boxes.append(corners.flatten(2))
            logits.append(classify(feature).flatten(2))
        return torch.cat(logits, dim=2).transpose(1, 2), torch.cat(boxes, dim=2).transpose(1, 2)


class Concat(nn.Module):
    def forward(self, inputs):
        return torch.cat(inputs, dim=1)


# Stage widths after applying the published width multiplier and channel cap.
# The repeat count applies to blocks listed twice in the base architecture.
SCALES = {
    "n": ((16, 32, 64, 128, 256), 1),
    "m": ((64, 128, 256, 512, 512), 1),
    "x": ((96, 192, 384, 768, 768), 2),
}


class YOLO26(DetectionModel):
    def __init__(self, category_ids, scale="n"):
        super().__init__()
        self.register_buffer("category_ids", torch.tensor(category_ids), persistent=False)
        (c1, c2, c3, c4, c5), repeats = SCALES[scale]
        early_c3k = scale != "n"
        # Indices retain the upstream YAML routing and state-dict keys.
        self.model = nn.ModuleList([
            Conv(3, c1, 3, 2), Conv(c1, c2, 3, 2),
            C3k2(c2, c3, repeats, 0.25, early_c3k), Conv(c3, c3, 3, 2),
            C3k2(c3, c4, repeats, 0.25, early_c3k), Conv(c4, c4, 3, 2),
            C3k2(c4, c4, repeats), Conv(c4, c5, 3, 2),
            C3k2(c5, c5, repeats), SPPF(c5), C2PSA(c5, repeats),
            nn.Upsample(scale_factor=2), Concat(), C3k2(c5 + c4, c4, repeats),
            nn.Upsample(scale_factor=2), Concat(), C3k2(c4 + c4, c3, repeats),
            Conv(c3, c3, 3, 2), Concat(), C3k2(c3 + c4, c4, repeats),
            Conv(c4, c4, 3, 2), Concat(), C3k2(c4 + c5, c5, 1, attention=True),
            OneToOneHead(len(category_ids), (c3, c4, c5))
        ])
        self.eval()

    def pyramid(self, batch):
        skips = {12: 6, 15: 4, 18: 13, 21: 10}
        saved = {}
        x = batch
        for i, layer in enumerate(self.model[:-1]):
            if i in skips:
                x = layer((x, saved[skips[i]]))
            else:
                x = layer(x)
            if i in (4, 6, 10, 13, 16, 19, 22):
                saved[i] = x
        return [saved[i] for i in (16, 19, 22)]

    def forward_raw(self, images):
        tensors, geometry = [], []
        for image in images:
            h, w = image.shape[-2:]
            gain = 640 / max(h, w)
            nh, nw = max(1, round(h * gain)), max(1, round(w * gain))
            top, left = (640 - nh) // 2, (640 - nw) // 2
            resized = F.interpolate(image[None], size=(nh, nw), mode="bilinear", align_corners=False)
            tensors.append(F.pad(resized, (left, 640 - nw - left, top, 640 - nh - top), value=114/255))
            geometry.append((h, w, nh, nw, top, left))
        features = self.pyramid(torch.cat(tensors))
        logits, boxes = self.model[-1](features)

        return dict(class_logits=logits, boxes=boxes, features=features, geometry=geometry)

    def from_raw(self, **raw):
        results = []
        for logits, boxes, geom in zip(raw["class_logits"], raw["boxes"], raw["geometry"]):
            # NMS-free one-to-one head: retain the 300 highest anchor/class scores.
            classes = logits.shape[-1]
            scores, indices = logits.sigmoid().flatten().topk(min(300, logits.numel()))
            h, w, nh, nw, top, left = geom
            boxes = boxes[indices // classes] - boxes.new_tensor([left, top, left, top])
            boxes = boxes * boxes.new_tensor([w/nw, h/nh, w/nw, h/nh])
            boxes = torch.minimum(boxes.clamp(min=0), boxes.new_tensor([w, h, w, h]))
            results.append(dict(boxes=boxes, scores=scores, labels=self.category_ids[indices % classes]))
        return results


YOLO26n = YOLO26  # Original constructor defaults to the nano architecture.


def load_yolo26(checkpoint, num_classes, device, scale="n"):
    if not checkpoint and num_classes != 91:
        raise ValueError("A custom class count requires MODEL.CHECKPOINT")
    ids = COCO_IDS if num_classes == 91 else range(1, num_classes)
    model = YOLO26(ids, scale)
    path = checkpoint or Path(__file__).with_name("weights") / f"yolo26{scale}-coco.pt"
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model.to(device)
