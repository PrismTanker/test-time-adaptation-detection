import json

import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def coco_rows(image_id, prediction, categories):
    boxes = prediction["boxes"].detach().cpu()
    labels = prediction["labels"].detach().cpu()
    scores = prediction["scores"].detach().cpu()
    if boxes.shape != (len(labels), 4) or scores.shape != labels.shape or labels.ndim != 1:
        raise ValueError(f"Invalid prediction shapes for image {image_id}")
    if not torch.isfinite(boxes).all() or not torch.isfinite(scores).all():
        raise ValueError(f"Non-finite prediction for image {image_id}")
    rows = []
    for (x1, y1, x2, y2), label, score in zip(boxes.tolist(), labels.tolist(), scores.tolist()):
        if x2 < x1 or y2 < y1:
            raise ValueError(f"Invalid box for image {image_id}")
        if label not in categories:
            continue  # COCO evaluates only the categories in the annotation file.
        rows.append(dict(image_id=image_id, category_id=label, score=score,
                         bbox=[x1, y1, x2 - x1, y2 - y1]))
    return rows


def evaluate_sequence(predict, loader, device, output, save_predictions):
    # TODO Generalise to other datasets
    truth = loader.dataset.coco
    rows = []
    for images, ids in loader:
        predictions = predict([image.to(device) for image in images])
        if len(predictions) != len(ids):
            raise ValueError("Expected one prediction dictionary per input image")
        for image_id, prediction in zip(ids, predictions):
            rows.extend(coco_rows(image_id, prediction, truth.cats))

    if save_predictions:
        (output / "predictions.json").write_text(json.dumps(rows))
    if rows:
        detections = truth.loadRes(rows)
    else:
        # COCO.loadRes indexes the first result. Construct its empty equivalent.
        detections = COCO()
        detections.dataset = {"images": truth.dataset["images"],
                              "categories": truth.dataset["categories"], "annotations": []}
        detections.createIndex()
    evaluator = COCOeval(truth, detections, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    names = ("AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large", # TODO move to constant
             "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large")
    return dict(zip(names, evaluator.stats.tolist()))
