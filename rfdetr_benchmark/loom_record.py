"""Turn benchmark results into machine-readable JSON-LD Loom records.

Example: python -m rfdetr_benchmark.loom_record --csv results/coco_val2017.csv
"""

import argparse
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd
from dtreg.load_datatype import load_datatype
from dtreg.to_jsonld import to_jsonld

from .evaluate import ANNOTATIONS_URL, IMAGES_URL, METRICS, SCORE_THRESHOLD
from .models import BY_NAME

# Data types from the ePIC data type registry
ALGORITHM_EVALUATION = "https://doi.org/21.T11969/5e782e67e70d0b2a022a"
DATA_ANALYSIS = "https://doi.org/21.T11969/feeb33ad3e4440682a4d"
RFDETR_URL = "https://github.com/roboflow/rf-detr"


def installed_rfdetr_version() -> str:
    try:
        return version("rfdetr")
    except PackageNotFoundError:
        return "unknown"


def build_record(row: pd.Series, code_url: str, rfdetr_version: str, python_version: str) -> str:
    """Describe one model's evaluation: software, task, inputs and scores."""
    ae = load_datatype(ALGORITHM_EVALUATION)
    da = load_datatype(DATA_ANALYSIS)
    name = row["model"]
    scores = {m: float(row[m]) for m in METRICS}
    scores["latency_ms_T4_TensorRT_FP16_paper_reported"] = BY_NAME[name].latency_ms

    python = ae.software(
        label="Python", version_info=python_version, has_support_url="https://www.python.org"
    )
    library = ae.software_library(
        label="rfdetr", version_info=rfdetr_version, has_support_url=RFDETR_URL, part_of=python
    )
    evaluation = ae.algorithm_evaluation(
        label=(
            f"{name} object detection on COCO val2017: "
            f"AP@50:95={scores['mAP_50_95']}, AP@50={scores['mAP_50']}"
        ),
        executes=ae.software_method(
            label="predict",
            is_implemented_by=f"model.predict(image, threshold={SCORE_THRESHOLD})",
            has_support_url="https://rfdetr.roboflow.com/learn/run/detection",
            part_of=library,
        ),
        evaluates=ae.algorithm(label=name, see_also=RFDETR_URL),
        evaluates_for=ae.task(label="Object detection (COCO bounding-box mAP)"),
        has_input=[
            ae.data_item(label="MS COCO val2017 images", source_url=IMAGES_URL),
            ae.data_item(label="MS COCO val2017 instance annotations", source_url=ANNOTATIONS_URL),
        ],
        has_output=ae.data_item(
            label=f"{name} COCO val2017 mAP results",
            has_part=[ae.component(label=key) for key in scores],
            has_characteristic=ae.matrix_size(number_of_rows=1, number_of_columns=len(scores)),
            source_table=pd.DataFrame([scores]),
        ),
    )
    return to_jsonld(da.data_analysis(is_implemented_by=code_url, has_part=evaluation))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("results/coco_val2017.csv"))
    parser.add_argument("--outdir", type=Path, default=Path("loom-records"))
    parser.add_argument("--code-url", default="rfdetr_benchmark/evaluate.py")
    parser.add_argument(
        "--rfdetr-version", default=installed_rfdetr_version(), help="version used for the run"
    )
    parser.add_argument(
        "--python-version", default=platform.python_version(), help="version used for the run"
    )
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    for _, row in pd.read_csv(args.csv).iterrows():
        record = build_record(row, args.code_url, args.rfdetr_version, args.python_version)
        path = args.outdir / f"algorithm-evaluation-{row['model'].lower()}.json"
        path.write_text(record, encoding="utf-8")
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
