#!/usr/bin/env python
"""Ablation: unfiltered positive-leaf projection vs compatible-filtered projection.

This script compares:
- Static projection (default): filters positive leaves by immutable-coordinate
  compatibility BEFORE projection.
- Unfiltered projection: projects into ALL positive leaves regardless of immutable
  compatibility, then repairs immutable coordinates after projection.

The purpose is to show that compatibility-before-projection is a necessary mechanism,
not a minor implementation detail.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "script" / "nmi"))
import run_counterfactual_suite as rcs

sys.path.insert(0, str(ROOT / "script" / "mve"))
import exploration_mode as em


def unfiltered_projection(
    x: np.ndarray,
    lbs: np.ndarray,
    ubs: np.ndarray,
    mask: np.ndarray,
    action_lower: np.ndarray | None = None,
    action_upper: np.ndarray | None = None,
) -> np.ndarray | None:
    """Project into ALL positive leaves without checking immutable compatibility first.
    
    After projection, force immutable coordinates back to original values.
    This may produce an invalid point if the leaf region requires different 
    immutable coordinate values.
    """
    if lbs is None or ubs is None or lbs.size == 0:
        return None
    eps = 1e-6

    # Apply action bounds to leaf bounds if directional constraints exist
    lbs_work = lbs.copy()
    ubs_work = ubs.copy()
    if action_lower is not None:
        lbs_work[:, mask] = np.maximum(lbs_work[:, mask], action_lower[mask])
        ubs_work[:, mask] = np.minimum(ubs_work[:, mask], action_upper[mask])
        still_valid = np.all(lbs_work[:, mask] <= ubs_work[:, mask], axis=1)
        if not np.any(still_valid):
            return None
        lbs_work = lbs_work[still_valid]
        ubs_work = ubs_work[still_valid]

    # Project into each leaf (no immutable filtering!)
    clipped = np.repeat(x.reshape(1, -1), lbs_work.shape[0], axis=0)
    lower = np.where(np.isfinite(lbs_work[:, mask]), lbs_work[:, mask] + eps, lbs_work[:, mask])
    clipped[:, mask] = np.minimum(np.maximum(x[mask], lower), ubs_work[:, mask])

    # Compute cost only on actionable coordinates
    sq_dist = np.sum((clipped[:, mask] - x[mask]) ** 2, axis=1)
    best_idx = int(np.argmin(sq_dist))
    candidate = clipped[best_idx]

    # Force immutable coordinates back (repair step)
    immutable = ~mask
    candidate[immutable] = x[immutable]

    return candidate


def run_ablation(
    datasets: List[str] = ["adult", "bank", "breast_cancer", "german"],
    depth: int = 4,
    seeds: List[int] = [7, 13, 19, 29, 37],
    constraint: str = "core",
) -> List[Dict]:
    """Run the ablation comparing filtered vs unfiltered projection."""
    results = []

    for ds_name in datasets:
        static_valid_rates = []
        unfiltered_valid_rates = []
        unfiltered_invalid_after_repair_rates = []

        for seed in seeds:
            train_rows, test_rows, cfg = rcs.load_dataset_rows(ds_name, seed)
            Xtr, Xte, ytr, yte, feature_names = rcs.rows_to_xy(train_rows, test_rows, cfg)

            clf = DecisionTreeClassifier(max_depth=depth, random_state=seed)
            clf.fit(Xtr, ytr)
            pred_te = clf.predict(Xte)

            neg_idx = np.where(pred_te == 0)[0]
            if len(neg_idx) == 0:
                continue

            leaf_boxes = em.get_leaf_boxes(clf)
            pos_leaf_nodes = [ln for ln in leaf_boxes.keys() if np.argmax(clf.tree_.value[ln][0]) == 1]
            leaf_lbs, leaf_ubs = em.build_leaf_bound_matrices(leaf_boxes, pos_leaf_nodes, Xtr.shape[1])

            mask = rcs.actionable_mask(feature_names, cfg.actionability[constraint])

            n_static_valid = 0
            n_unfiltered_valid = 0
            n_unfiltered_invalid_after_repair = 0
            n_total = len(neg_idx)

            for i in neg_idx:
                x0 = Xte[i].copy()

                # Standard compatible projection (static)
                candidate_static = rcs.project_to_closest_box_masked_vectorized(
                    x0, leaf_lbs, leaf_ubs, mask
                )
                if rcs.valid_positive(clf, candidate_static):
                    n_static_valid += 1

                # Unfiltered projection (no compatibility check)
                candidate_unfiltered = unfiltered_projection(
                    x0, leaf_lbs, leaf_ubs, mask
                )
                if candidate_unfiltered is not None:
                    if rcs.valid_positive(clf, candidate_unfiltered):
                        n_unfiltered_valid += 1
                    else:
                        n_unfiltered_invalid_after_repair += 1

            static_vr = n_static_valid / n_total if n_total > 0 else 0.0
            unfiltered_vr = n_unfiltered_valid / n_total if n_total > 0 else 0.0
            n_unfiltered_returned = n_unfiltered_valid + n_unfiltered_invalid_after_repair
            invalid_rate = n_unfiltered_invalid_after_repair / n_unfiltered_returned if n_unfiltered_returned > 0 else 0.0

            static_valid_rates.append(static_vr)
            unfiltered_valid_rates.append(unfiltered_vr)
            unfiltered_invalid_after_repair_rates.append(invalid_rate)

        results.append({
            "dataset": ds_name,
            "static_validity": np.mean(static_valid_rates),
            "unfiltered_validity": np.mean(unfiltered_valid_rates),
            "invalid_after_repair_rate": np.mean(unfiltered_invalid_after_repair_rates),
        })
        print(f"{ds_name}: static={np.mean(static_valid_rates):.4f}, "
              f"unfiltered={np.mean(unfiltered_valid_rates):.4f}, "
              f"invalid_after_repair={np.mean(unfiltered_invalid_after_repair_rates):.4f}")

    return results


if __name__ == "__main__":
    out_dir = ROOT / "exp" / "nmi_counterfactual_suite" / "ablation_compatibility"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = run_ablation()

    out_path = out_dir / "ablation_results.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset", "static_validity", "unfiltered_validity", "invalid_after_repair_rate"])
        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to {out_path}")
