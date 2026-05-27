#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

try:
    from scipy.stats import wilcoxon
except Exception:  # pragma: no cover
    wilcoxon = None


ROOT = Path(__file__).resolve().parents[2]
EXP_ROOT = ROOT / "exp" / "nmi_counterfactual_suite"


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def paired_wilcoxon(values: np.ndarray) -> float:
    if len(values) == 0 or np.allclose(values, 0.0):
        return 1.0
    if wilcoxon is None:
        return float("nan")
    try:
        return float(wilcoxon(values).pvalue)
    except Exception:
        return float("nan")


def finite_mean(values: np.ndarray) -> float:
    vals = values[np.isfinite(values)]
    if len(vals) == 0:
        return float("nan")
    return float(np.mean(vals))


def paired_diff_mean(left: np.ndarray, right: np.ndarray) -> float:
    mask = np.isfinite(left) & np.isfinite(right)
    if not np.any(mask):
        return float("nan")
    return float(np.mean(left[mask] - right[mask]))


def compute_paired_tests(results: pd.DataFrame) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    comparisons = [
        ("leaf_box_projection_static", "nn_actionable_group"),
        ("leaf_box_projection_static", "anchor_line_global"),
        ("leaf_box_projection_static", "leaf_centroid_masked"),
        ("leaf_box_projection_safe_global", "leaf_box_projection_static"),
    ]
    key_cols = ["dataset", "depth", "constraint", "eval_split", "seed"]
    pivot = results.pivot_table(
        index=key_cols,
        columns="method",
        values=["valid_rate", "mean_cost", "runtime_ms", "coverage_le_1_0", "coverage_le_2_0"],
        aggfunc="first",
    )
    for left, right in comparisons:
        required = [
            ("valid_rate", left),
            ("valid_rate", right),
        ]
        if any(col not in pivot.columns for col in required):
            continue
        for key, part in pivot.groupby(level=[0, 1, 2, 3]):
            dataset, depth, constraint, eval_split = key
            if ("valid_rate", left) not in part or ("valid_rate", right) not in part:
                continue
            valid_left = part[("valid_rate", left)].to_numpy(dtype=float)
            valid_right = part[("valid_rate", right)].to_numpy(dtype=float)
            deltas = valid_left - valid_right
            cost_left = part[("mean_cost", left)].to_numpy(dtype=float) if ("mean_cost", left) in part else np.full_like(valid_left, np.nan)
            cost_right = part[("mean_cost", right)].to_numpy(dtype=float) if ("mean_cost", right) in part else np.full_like(valid_left, np.nan)
            cover1_left = part[("coverage_le_1_0", left)].to_numpy(dtype=float) if ("coverage_le_1_0", left) in part else np.full_like(valid_left, np.nan)
            cover1_right = part[("coverage_le_1_0", right)].to_numpy(dtype=float) if ("coverage_le_1_0", right) in part else np.full_like(valid_left, np.nan)
            cover2_left = part[("coverage_le_2_0", left)].to_numpy(dtype=float) if ("coverage_le_2_0", left) in part else np.full_like(valid_left, np.nan)
            cover2_right = part[("coverage_le_2_0", right)].to_numpy(dtype=float) if ("coverage_le_2_0", right) in part else np.full_like(valid_left, np.nan)
            runtime_left = part[("runtime_ms", left)].to_numpy(dtype=float) if ("runtime_ms", left) in part else np.full_like(valid_left, np.nan)
            runtime_right = part[("runtime_ms", right)].to_numpy(dtype=float) if ("runtime_ms", right) in part else np.full_like(valid_left, np.nan)
            rows.append(
                {
                    "left_method": left,
                    "right_method": right,
                    "dataset": dataset,
                    "depth": int(depth),
                    "constraint": constraint,
                    "eval_split": eval_split,
                    "num_pairs": int(len(deltas)),
                    "mean_valid_rate_delta": float(np.mean(deltas)),
                    "wilcoxon_p_valid_rate": paired_wilcoxon(deltas),
                    "mean_cost_delta": paired_diff_mean(cost_left, cost_right),
                    "mean_coverage_le_1_0_delta": paired_diff_mean(cover1_left, cover1_right),
                    "mean_coverage_le_2_0_delta": paired_diff_mean(cover2_left, cover2_right),
                    "mean_runtime_ratio": finite_mean(runtime_left / np.maximum(runtime_right, 1e-9)),
                    "num_seed_wins_on_validity": int(np.sum(deltas > 0)),
                }
            )
    return rows


def compute_failure_digest(diag: pd.DataFrame) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    for _, row in diag.iterrows():
        num_queries = max(float(row["mean_num_queries"]), 1.0)
        out.append(
            {
                "dataset": row["dataset"],
                "depth": int(row["depth"]),
                "constraint": row["constraint"],
                "eval_split": row["eval_split"],
                "no_compatible_leaf_rate": float(row["mean_no_compatible_positive_leaf"] / num_queries),
                "static_valid_rate_diag": float(row["mean_static_valid"] / num_queries),
                "static_high_cost_share": float(row["mean_static_high_cost_ge_1_0"] / max(float(row["mean_static_valid"]), 1.0)),
                "dynamic_collapse_rate_after_static": float(row["mean_dynamic_invalid_after_valid_static"] / max(float(row["mean_static_valid"]), 1.0)),
                "dynamic_repair_recovery_rate": float(row["mean_dynamic_repair_recovered"] / max(float(row["mean_dynamic_invalid_after_valid_static"]), 1.0)),
                "safe_global_accept_rate": float(row["mean_safe_global_accepted"] / num_queries),
                "safe_group_accept_rate": float(row["mean_safe_group_accepted"] / num_queries),
                "mean_compatible_positive_leaves": float(row["mean_mean_compatible_positive_leaves"]),
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    args = parser.parse_args()

    run_dir = EXP_ROOT / args.run_name
    results = pd.read_csv(run_dir / "results.csv")
    diag = pd.read_csv(run_dir / "diagnostic_summary.csv")

    paired_rows = compute_paired_tests(results)
    failure_rows = compute_failure_digest(diag)

    write_csv(run_dir / "paired_tests.csv", paired_rows)
    write_csv(run_dir / "failure_digest.csv", failure_rows)
    print({"run_dir": str(run_dir), "paired_rows": len(paired_rows), "failure_rows": len(failure_rows)})


if __name__ == "__main__":
    main()
