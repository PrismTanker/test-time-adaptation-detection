import torch
from torch import nn
from torchvision.models.detection.transform import resize_boxes

from models.base import DetectionModel

# COCO instances uses sparse category IDs for its 80 foreground classes.
COCO_IDS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18,
            19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36,
            37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52,
            53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70,
            72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87,
            88, 89, 90) # TODO move this somewhere else


class TwoStageDetector(DetectionModel):
    """
    Splits a standardised torch module two stage target-free detector such that
    ROI logits are available to adaption methods. 
    """

    def __init__(self, detector, category_ids=None):
        super().__init__()
        self.detector = detector
        labels = None if category_ids is None else torch.tensor(category_ids)
        self.register_buffer("category_ids", labels, persistent=False)
        self.eval()

    def train(self, mode=True):
        super().train(mode)
        # The RPN must generate inference proposals without requiring ground truth.
        # The supplied RPN heads have no normalisation or dropout layers.
        self.detector.rpn.eval()
        return self

    def forward_raw(self, images):
        images = list(images) # Prevent generator consumption below
        detector = self.detector
        original_sizes = [image.shape[-2:] for image in images]
        batch, _ = detector.transform(images)
        features = detector.backbone(batch.tensors)
        proposals, _ = detector.rpn(batch, features)
        head = detector.roi_heads
        pooled = head.box_roi_pool(features, proposals, batch.image_sizes)
        logits, deltas = head.box_predictor(head.box_head(pooled))
        
        return dict(class_logits=logits, box_deltas=deltas, features=features,
                    proposals=proposals, image_sizes=batch.image_sizes,
                    original_sizes=original_sizes)

    def from_raw(self, **raw):
        boxes, scores, labels = self.detector.roi_heads.postprocess_detections(
            raw["class_logits"], raw["box_deltas"], raw["proposals"], raw["image_sizes"]
        )
        results = []
        for box, score, label, resized, original in zip(
                boxes, scores, labels, raw["image_sizes"], raw["original_sizes"]
        ):
            if self.category_ids is not None:
                label = self.category_ids[label]
            results.append(dict(boxes=resize_boxes(box, resized, original),
                                scores=score, labels=label))
        return results
