#!/usr/bin/env python
"""Generate heatmap figures for ESWA submission.

Produces two heatmap PNGs:
  (a) Validity heatmap: 4 datasets × 4 methods
  (b) Cost heatmap: 4 datasets × 4 methods

Data source: exp/nmi_counterfactual_suite/revision_focus_v1/summary.csv
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import csv


ROOT = Path(__file__).resolve().parents[2]
SUMMARY_CSV = ROOT / "exp" / "nmi_counterfactual_suite" / "revision_focus_v1" / "summary.csv"
FIG_DIR = ROOT / "figures" / "nmi_counterfactual_suite" / "revision_focus_v1"

DATASETS = ["adult", "bank", "breast_cancer", "german"]
DATASET_LABELS = ["Adult", "Bank", "Breast Cancer", "German"]

METHODS = [
    "anchor_line_global",
    "leaf_box_projection_static",
    "leaf_box_projection_safe_global",
    "leaf_box_projection_dynamic",
]
METHOD_LABELS = [
    "Anchor-line\nglobal",
    "Static\nprojection",
    "Safe\nrefinement",
    "Dynamic\nrefinement",
]


def load_summary():
    """Load summary.csv and extract depth-4 core overall results."""
    rows = []
    with open(SUMMARY_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if (row["depth"] == "4" and row["constraint"] == "core"
                    and row["eval_split"] == "overall"):
                rows.append(row)
    return rows


def build_matrix(rows, metric):
    """Build a datasets × methods matrix for the given metric."""
    lookup = {}
    for row in rows:
        key = (row["dataset"], row["method"])
        lookup[key] = float(row[metric])

    matrix = np.full((len(DATASETS), len(METHODS)), np.nan)
    for i, ds in enumerate(DATASETS):
        for j, method in enumerate(METHODS):
            val = lookup.get((ds, method))
            if val is not None:
                matrix[i, j] = val
    return matrix


def plot_heatmap(matrix, title, filename, fmt=".4f", cmap="YlOrRd", vmin=None, vmax=None,
                 mask_inf=False, annotation_fontsize=14):
    """Plot a heatmap and save as PNG."""
    fig, ax = plt.subplots(figsize=(7, 4.5))

    display_matrix = matrix.copy()
    if mask_inf:
        display_matrix = np.where(np.isinf(display_matrix), np.nan, display_matrix)

    if vmin is None:
        vmin = np.nanmin(display_matrix)
    if vmax is None:
        vmax = np.nanmax(display_matrix)

    im = ax.imshow(display_matrix, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)

    # Annotations
    for i in range(display_matrix.shape[0]):
        for j in range(display_matrix.shape[1]):
            val = matrix[i, j]
            if np.isinf(val):
                text = "---"
                color = "gray"
            elif np.isnan(val):
                text = "N/A"
                color = "gray"
            else:
                text = f"{val:{fmt}}"
                # Choose text color based on background brightness
                norm_val = (val - vmin) / (vmax - vmin + 1e-12)
                color = "white" if norm_val > 0.65 else "black"
            ax.text(j, i, text, ha="center", va="center", fontsize=annotation_fontsize,
                    fontweight="bold", color=color)

    ax.set_xticks(np.arange(len(METHODS)))
    ax.set_xticklabels(METHOD_LABELS, fontsize=12)
    ax.set_yticks(np.arange(len(DATASETS)))
    ax.set_yticklabels(DATASET_LABELS, fontsize=13)
    ax.set_title(title, fontsize=15, fontweight="bold", pad=12)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=11)

    plt.tight_layout()
    fig.savefig(filename, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {filename}")


def main():
    rows = load_summary()

    validity_matrix = build_matrix(rows, "mean_valid_rate")
    cost_matrix = build_matrix(rows, "mean_cost")

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # (a) Validity heatmap
    plot_heatmap(
        validity_matrix,
        title="(a) Validity rate — core depth-4",
        filename=str(FIG_DIR / "core_depth4_validity_heatmap.png"),
        fmt=".4f",
        cmap="YlGn",
        vmin=0.0,
        vmax=1.0,
    )

    # (b) Cost heatmap
    plot_heatmap(
        cost_matrix,
        title="(b) Conditional cost — core depth-4",
        filename=str(FIG_DIR / "core_depth4_cost_heatmap.png"),
        fmt=".3f",
        cmap="YlOrRd_r",
        mask_inf=True,
        vmin=0.0,
        vmax=2.0,
    )


if __name__ == "__main__":
    main()
