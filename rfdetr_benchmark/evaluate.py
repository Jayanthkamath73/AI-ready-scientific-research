"""Evaluate one RF-DETR variant on COCO val2017.

Example: python -m rfdetr_benchmark.evaluate --model nano
"""

import argparse
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm import tqdm

from .models import MODELS, load_model

ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
IMAGES_URL = "http://images.cocodataset.org/zips/val2017.zip"

# COCO mAP needs the full precision-recall curve, so almost every box is kept.
SCORE_THRESHOLD = 0.001

# The first six numbers COCOeval reports, in order.
METRICS = ["mAP_50_95", "mAP_50", "mAP_75", "mAP_small", "mAP_medium", "mAP_large"]


def download_coco(data_dir: Path) -> tuple[Path, Path]:
    """Download val2017 if it is missing. Return the annotation file and image folder."""
    annotations = data_dir / "annotations" / "instances_val2017.json"
    images = data_dir / "val2017"
    data_dir.mkdir(parents=True, exist_ok=True)
    for url, target in [(ANNOTATIONS_URL, annotations), (IMAGES_URL, images)]:
        if target.exists():
            continue
        archive = data_dir / url.rsplit("/", 1)[-1]
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, archive)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(data_dir)
        archive.unlink()
    return annotations, images


def to_coco_results(detections, image_id: int, category_ids: dict[str, int]) -> list[dict]:
    """Convert RF-DETR detections to COCO's result format.

    RF-DETR returns corner boxes (x1, y1, x2, y2); COCO expects (x, y, width, height).
    Detections whose class is not a COCO category are dropped.
    """
    results = []
    names = detections.data["class_name"]
    for box, score, name in zip(detections.xyxy, detections.confidence, names, strict=True):
        category_id = category_ids.get(name)
        if category_id is None:
            continue
        x1, y1, x2, y2 = (float(v) for v in box)
        results.append(
            {
                "image_id": image_id,
                "category_id": category_id,
                "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                "score": round(float(score), 4),
            }
        )
    return results


def evaluate(model, coco: COCO, images: Path, limit: int | None = None) -> dict[str, float]:
    """Run the model over the images and return the COCO metrics in percent."""
    image_ids = coco.getImgIds()[:limit]
    category_ids = {c["name"]: c["id"] for c in coco.loadCats(coco.getCatIds())}

    results = []
    for image_id in tqdm(image_ids):
        file_name = coco.loadImgs(image_id)[0]["file_name"]
        with Image.open(images / file_name) as image:
            detections = model.predict(image.convert("RGB"), threshold=SCORE_THRESHOLD)
        results += to_coco_results(detections, image_id, category_ids)
    if not results:
        raise RuntimeError("The model returned no detections for any COCO category.")

    coco_eval = COCOeval(coco, coco.loadRes(results), "bbox")
    coco_eval.params.imgIds = image_ids
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    return {m: round(float(v) * 100, 2) for m, v in zip(METRICS, coco_eval.stats, strict=False)}


def save_row(row: dict, csv_path: Path) -> None:
    """Add a model's row to the CSV, replacing an earlier row for the same model."""
    table = pd.DataFrame([row])
    if csv_path.exists():
        previous = pd.read_csv(csv_path)
        table = pd.concat([previous[previous["model"] != row["model"]], table])
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(csv_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/my_run.csv"))
    parser.add_argument("--limit", type=int, help="only use the first N images (quick check)")
    args = parser.parse_args()

    spec = MODELS[args.model]
    annotations, images = download_coco(args.data_dir)
    metrics = evaluate(load_model(spec), COCO(str(annotations)), images, args.limit)
    dataset = "COCO val2017" if args.limit is None else f"COCO val2017 (first {args.limit} images)"
    row = {"model": spec.name, "params_M": spec.params_m, "dataset": dataset}
    save_row(row | metrics, args.output)
    print(f"{spec.name}: mAP@50:95 = {metrics['mAP_50_95']} (saved to {args.output})")


if __name__ == "__main__":
    main()
