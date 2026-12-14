from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from torch.utils.data import Dataset


class DetectionSequence(Dataset):
    """Read original-resolution RGB images in COCO images-array order."""

    def __init__(self, root, annotations):
        self.root = Path(root)
        self.coco = COCO(annotations)
        self.images = self.coco.dataset["images"]
        if not self.images or len(self.images) != len(self.coco.imgs):
            raise ValueError("Expected a non-empty sequence with unique COCO image IDs")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        record = self.images[index]
        with Image.open(self.root / record["file_name"]) as image:
            if image.size != (record["width"], record["height"]):
                raise ValueError(f"Image dimensions disagree with annotations: {record['file_name']}")
            tensor = self.process_img(image.convert("RGB"))
        return tensor, record["id"]


    def process_img(self, image):
        image = np.asarray(image, np.float32)
        return torch.from_numpy(image.transpose((2, 0, 1)) / 255.)


def collate_images(samples):
    images, ids = zip(*samples)
    return list(images), ids


def create_coco_loader(data_dir, annotations, batch_size, shuffle=False, workers=0):
    dataset = DetectionSequence(data_dir, annotations)
    return torch.utils.data.DataLoader(dataset,
                                       batch_size=batch_size,
                                       num_workers=workers,
                                       shuffle=shuffle,
                                       drop_last=False,
                                       collate_fn=collate_images)
