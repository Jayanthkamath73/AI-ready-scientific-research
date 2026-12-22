# RF-DETR on COCO: a reproducible benchmark with machine-readable results

[![tests](https://github.com/Jayanthkamath73/AI-ready-scientific-research/actions/workflows/tests.yml/badge.svg)](https://github.com/Jayanthkamath73/AI-ready-scientific-research/actions/workflows/tests.yml)

This project checks whether the published accuracy of [RF-DETR](https://github.com/roboflow/rf-detr), a real-time object detection model, can be reproduced. We evaluated four pretrained variants on all 5,000 COCO val2017 images. **All four scores are within 0.4 points of the published ones.**

The results are also exported as JSON-LD, so software can read them and not only people.

## Results

| Model | Our mAP@50:95 | Published | Difference | Our mAP@50 |
|---|---:|---:|---:|---:|
| RF-DETR-Nano | 48.03 | 48.4 | −0.37 | 67.11 |
| RF-DETR-Small | 52.81 | 53.0 | −0.19 | 71.98 |
| RF-DETR-Medium | 54.69 | 54.7 | −0.01 | 73.53 |
| RF-DETR-Large | 56.55 | 56.5 | +0.05 | 75.16 |

![Accuracy against latency for RF-DETR and four other detector families](figures/accuracy_vs_latency.png)

**What we measured and what we did not:** we measured RF-DETR accuracy. All latency values and all scores for the other detectors are the [published ones](https://rfdetr.roboflow.com/develop/learn/benchmarks/).

These are the scores in our merged Loom records (August 2026, `rfdetr` 1.9.2). An earlier run in July gave 48.42, 52.99, 54.77 and 56.55. Both are in [`results/`](results).

## How it works

1. **Evaluate:** `evaluate.py` runs a model on COCO, converts its boxes to COCO's format and computes mAP with `pycocotools`.
2. **Describe:** `loom_record.py` turns each score into a JSON-LD record that names the model, dataset, software versions and metrics. It uses [`dtreg`](https://pypi.org/project/dtreg/) and the data types of the [TIB Knowledge Loom](https://knowledgeloom.tib.eu).
3. **Plot:** `plot.py` draws the chart above.

## Run it

The tests, chart and records need no GPU:

```bash
pip install -r requirements-dev.txt
pytest
python -m rfdetr_benchmark.plot
python -m rfdetr_benchmark.loom_record --rfdetr-version 1.9.2 --python-version 3.12.13
```

To evaluate a model, use a GPU. The first run downloads COCO val2017 (about 1 GB):

```bash
pip install -r requirements-gpu.txt
python -m rfdetr_benchmark.evaluate --model nano --limit 100   # quick check
python -m rfdetr_benchmark.evaluate --model nano               # full run
```

New scores go to `results/my_run.csv`, so the published results are not overwritten.

## Structure

```
rfdetr_benchmark/   evaluation, JSON-LD export and chart
tests/              automated tests, run on every push
results/            our scores and the published ones
figures/            the chart
notebooks/          original lab notebook, for reference
docs/               lab presentation
```

## Background

This was a two-person project in the laboratory "AI-ready scientific knowledge" at Leibniz Universität Hannover, taught by Markus Stocker (TIB). The reviewed records are in the [TIB GitLab repository](https://gitlab.com/TIBHannover/lki/knowledge-loom/loom-records/robinson-2026-1-1). The code was later restructured here and automated tests were added.

Paper: Robinson et al., [RF-DETR: Neural Architecture Search for Real-Time Detection Transformers](https://arxiv.org/abs/2511.09554), ICLR 2026.

Licensed under [MIT](LICENSE).
