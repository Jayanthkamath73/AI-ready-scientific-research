"""Plot accuracy against latency for our RF-DETR results and published detectors.

Example: python -m rfdetr_benchmark.plot
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .models import BY_NAME

COLORS = {
    "RF-DETR": "#257de0",
    "YOLO11": "#f47230",
    "YOLO26": "#00b894",
    "LW-DETR": "#f2a600",
    "D-FINE": "#ee7fac",
}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
# Label position relative to the last point, in points (default: just right of it)
LABEL_OFFSET = {"RF-DETR": (-6, 16, "right"), "YOLO26": (4, -13, "left")}


def load_series(ours_csv: Path, published_csv: Path) -> dict[str, pd.DataFrame]:
    """Return one latency/accuracy table per family. RF-DETR accuracy is our own result."""
    ours = pd.read_csv(ours_csv)
    specs = ours["model"].map(BY_NAME)
    series = {
        "RF-DETR": pd.DataFrame(
            {
                "size": [s.size for s in specs],
                "latency_ms": [s.latency_ms for s in specs],
                "AP50_95": ours["mAP_50_95"],
            }
        )
    }
    published = pd.read_csv(published_csv)
    for family, group in published.groupby("family", sort=False):
        if family != "RF-DETR":
            series[family] = group[["size", "latency_ms", "AP50_95"]]
    return {name: table.sort_values("latency_ms") for name, table in series.items()}


def draw(series: dict[str, pd.DataFrame], output: Path) -> None:
    plt.rcParams["font.family"] = "sans-serif"
    fig, ax = plt.subplots(figsize=(9, 5.4), facecolor="white")
    for name, table in series.items():
        ours = name == "RF-DETR"
        label = "RF-DETR (our run)" if ours else name
        ax.plot(
            table["latency_ms"], table["AP50_95"], color=COLORS[name], label=label,
            linewidth=2.6 if ours else 2, marker="o", markersize=9 if ours else 7,
            markeredgecolor="white", markeredgewidth=1.5, zorder=4 if ours else 3,
            solid_capstyle="round",
        )  # fmt: skip
        end = table.iloc[-1]
        dx, dy, align = LABEL_OFFSET.get(name, (9, 0, "left"))
        ax.annotate(
            label, (end["latency_ms"], end["AP50_95"]), xytext=(dx, dy), ha=align,
            textcoords="offset points", va="center", color=INK, fontsize=10,
            fontweight="bold" if ours else "normal",
        )  # fmt: skip
    ax.set_xlim(1, 14.8)
    ax.set_ylim(35, 62)
    ax.set_xlabel("Latency in ms, published by the authors (T4, TensorRT FP16)", color=MUTED)
    ax.set_ylabel("COCO mAP@50:95 (%)", color=MUTED)
    ax.set_title(
        "RF-DETR leads at low latency; the gap closes for larger models",
        loc="left", color=INK, fontsize=13, fontweight="bold", pad=12,
    )  # fmt: skip
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    ax.spines[:].set_visible(False)
    ax.legend(loc="lower right", frameon=False, labelcolor=INK)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("results/coco_val2017.csv"))
    parser.add_argument("--published", type=Path, default=Path("results/published_models.csv"))
    parser.add_argument("--output", type=Path, default=Path("figures/accuracy_vs_latency.png"))
    args = parser.parse_args()
    draw(load_series(args.csv, args.published), args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
