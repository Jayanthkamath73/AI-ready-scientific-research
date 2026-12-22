from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from pycocotools.coco import COCO

from rfdetr_benchmark.evaluate import evaluate, save_row, to_coco_results

# image id -> (corner box, category name)
TRUTH = {1: ((10, 20, 60, 80), "person"), 2: ((5, 5, 45, 35), "tie")}


def detections(boxes, scores, names):
    return SimpleNamespace(
        xyxy=np.array(boxes, dtype=float).reshape(-1, 4),
        confidence=np.array(scores),
        data={"class_name": names},
    )


class FakeModel:
    """Returns prepared detections in order, so no weights or GPU are needed."""

    def __init__(self, outputs):
        self.outputs = iter(outputs)

    def predict(self, image, threshold):
        return next(self.outputs)


@pytest.fixture
def tiny_coco(tmp_path):
    coco = COCO()
    ids = {"person": 1, "tie": 32}
    coco.dataset = {
        "info": {},
        "images": [
            {"id": i, "file_name": f"{i}.jpg", "width": 100, "height": 100} for i in TRUTH
        ],
        "categories": [{"id": v, "name": k} for k, v in ids.items()],
        "annotations": [
            {
                "id": i, "image_id": i, "category_id": ids[name], "iscrowd": 0,
                "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1),
            }
            for i, ((x1, y1, x2, y2), name) in TRUTH.items()
        ],
    }  # fmt: skip
    coco.createIndex()
    for i in TRUTH:
        Image.new("RGB", (100, 100)).save(tmp_path / f"{i}.jpg")
    return coco, tmp_path


def test_boxes_become_x_y_width_height():
    result = to_coco_results(
        detections([[10, 20, 60, 80]], [0.91234], ["person"]), 7, {"person": 1}
    )
    assert result == [{"image_id": 7, "category_id": 1, "bbox": [10, 20, 50, 60], "score": 0.9123}]


def test_unknown_classes_are_dropped():
    found = detections([[0, 0, 1, 1], [0, 0, 2, 2]], [0.9, 0.8], ["", "person"])
    assert [r["bbox"] for r in to_coco_results(found, 1, {"person": 1})] == [[0, 0, 2, 2]]


def test_perfect_detector_scores_100(tiny_coco):
    coco, images = tiny_coco
    model = FakeModel([detections([box], [0.9], [name]) for box, name in TRUTH.values()])
    assert evaluate(model, coco, images)["mAP_50_95"] == 100


def test_missing_one_of_two_classes_scores_50(tiny_coco):
    coco, images = tiny_coco
    model = FakeModel([detections([TRUTH[1][0]], [0.9], ["person"]), detections([], [], [])])
    assert evaluate(model, coco, images)["mAP_50_95"] == 50


def test_limit_only_scores_the_images_used(tiny_coco):
    coco, images = tiny_coco
    model = FakeModel([detections([TRUTH[1][0]], [0.9], ["person"])])
    assert evaluate(model, coco, images, limit=1)["mAP_50_95"] == 100


def test_no_detections_raises_a_clear_error(tiny_coco):
    coco, images = tiny_coco
    with pytest.raises(RuntimeError, match="no detections"):
        evaluate(FakeModel([detections([], [], [])] * 2), coco, images)


def test_saving_twice_replaces_the_old_row(tmp_path):
    path = tmp_path / "new" / "results.csv"
    save_row({"model": "A", "mAP_50_95": 1.0}, path)
    save_row({"model": "B", "mAP_50_95": 2.0}, path)
    save_row({"model": "A", "mAP_50_95": 3.0}, path)
    assert dict(pd.read_csv(path).values) == {"A": 3.0, "B": 2.0}
