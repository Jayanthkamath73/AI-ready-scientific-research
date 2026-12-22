import json
from pathlib import Path

import pandas as pd
import pytest

from rfdetr_benchmark.evaluate import METRICS
from rfdetr_benchmark.loom_record import build_record
from rfdetr_benchmark.models import BY_NAME
from rfdetr_benchmark.plot import COLORS, draw, load_series

RESULTS = Path(__file__).parent.parent / "results"


@pytest.mark.parametrize("model", BY_NAME)
def test_loom_record_contains_the_scores(model):
    table = pd.read_csv(RESULTS / "coco_val2017.csv").set_index("model", drop=False)
    row = table.loc[model]
    record = build_record(row, "evaluate.py", "1.9.2", "3.12.13")
    json.loads(record)  # valid JSON
    for metric in METRICS:
        assert f'"{row[metric]}"' in record
    assert "1.9.2" in record and "3.12.13" in record


def test_every_detector_family_is_plotted(tmp_path):
    """The first version of the chart silently left out YOLO11 and YOLO26."""
    series = load_series(RESULTS / "coco_val2017.csv", RESULTS / "published_models.csv")
    assert set(series) == set(COLORS)
    assert all(len(table) >= 4 for table in series.values())
    draw(series, tmp_path / "chart.png")
    assert (tmp_path / "chart.png").stat().st_size > 0


def test_our_results_are_within_half_a_point_of_the_published_ones():
    ours = pd.read_csv(RESULTS / "coco_val2017.csv").set_index("model")["mAP_50_95"]
    published = pd.read_csv(RESULTS / "published_models.csv").query("family == 'RF-DETR'")
    published = published.set_index("size")["AP50_95"]
    for name, score in ours.items():
        assert score == pytest.approx(published[BY_NAME[name].size], abs=0.5)
