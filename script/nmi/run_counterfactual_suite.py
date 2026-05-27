#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(r"D:\data")
EXP_ROOT = ROOT / "exp" / "nmi_counterfactual_suite"
FIG_ROOT = ROOT / "figures" / "nmi_counterfactual_suite"

sys.path.insert(0, str(ROOT / "script" / "mve"))
import exploration_mode as em  # noqa: E402


BASE_FONT = 18
BUDGET_THRESHOLDS = (0.5, 1.0, 2.0)


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    label_name: str
    positive_label: str
    numeric_fields: Tuple[str, ...]
    categorical_fields: Tuple[str, ...]
    protected_fields: Tuple[str, ...]
    actionability: Dict[str, Tuple[str, ...]]
    directional_policies: Dict[str, str]
    max_step_std: Dict[str, float]
    shift_field: str
    shift_mode: str
    shift_value: str | float
    max_rows: int | None = None


DATASET_CONFIGS: Dict[str, DatasetConfig] = {
    "breast_cancer": DatasetConfig(
        name="breast_cancer",
        label_name="target",
        positive_label="1",
        numeric_fields=(
            "mean radius",
            "mean texture",
            "mean perimeter",
            "mean area",
            "mean smoothness",
            "mean compactness",
            "mean concavity",
            "mean concave points",
            "mean symmetry",
            "mean fractal dimension",
            "radius error",
            "texture error",
            "perimeter error",
            "area error",
            "smoothness error",
            "compactness error",
            "concavity error",
            "concave points error",
            "symmetry error",
            "fractal dimension error",
            "worst radius",
            "worst texture",
            "worst perimeter",
            "worst area",
            "worst smoothness",
            "worst compactness",
            "worst concavity",
            "worst concave points",
            "worst symmetry",
            "worst fractal dimension",
        ),
        categorical_fields=(),
        protected_fields=(),
        actionability={
            "flexible": (
                "mean radius",
                "mean texture",
                "mean perimeter",
                "mean area",
                "mean smoothness",
                "mean compactness",
                "mean concavity",
                "mean concave points",
                "mean symmetry",
                "mean fractal dimension",
            ),
            "core": (
                "mean radius",
                "mean texture",
                "mean perimeter",
                "mean area",
                "mean compactness",
                "mean concavity",
            ),
            "strict": (
                "mean radius",
                "mean texture",
                "mean perimeter",
                "mean area",
            ),
        },
        directional_policies={
            "mean radius": "decrease",
            "mean texture": "decrease",
            "mean perimeter": "decrease",
            "mean area": "decrease",
            "mean smoothness": "decrease",
            "mean compactness": "decrease",
            "mean concavity": "decrease",
            "mean concave points": "decrease",
            "mean symmetry": "decrease",
            "mean fractal dimension": "decrease",
        },
        max_step_std={
            "mean radius": 2.5,
            "mean texture": 2.5,
            "mean perimeter": 2.5,
            "mean area": 2.5,
            "mean smoothness": 2.0,
            "mean compactness": 2.0,
            "mean concavity": 2.0,
            "mean concave points": 2.0,
            "mean symmetry": 2.0,
            "mean fractal dimension": 2.0,
        },
        shift_field="mean radius",
        shift_mode="quantile_ge",
        shift_value=0.75,
    ),
    "adult": DatasetConfig(
        name="adult",
        label_name="income",
        positive_label=">50K",
        numeric_fields=(
            "age",
            "fnlwgt",
            "education_num",
            "capital_gain",
            "capital_loss",
            "hours_per_week",
        ),
        categorical_fields=(
            "workclass",
            "education",
            "marital_status",
            "occupation",
            "relationship",
            "race",
            "sex",
            "native_country",
        ),
        protected_fields=("sex", "race"),
        actionability={
            "flexible": ("education_num", "capital_gain", "capital_loss", "hours_per_week"),
            "core": ("education_num", "capital_gain", "hours_per_week"),
            "strict": ("capital_gain", "hours_per_week"),
        },
        directional_policies={
            "education_num": "increase",
            "capital_gain": "increase",
            "capital_loss": "decrease",
            "hours_per_week": "increase",
        },
        max_step_std={
            "education_num": 2.0,
            "capital_gain": 2.5,
            "capital_loss": 2.0,
            "hours_per_week": 1.5,
        },
        shift_field="age",
        shift_mode="ge",
        shift_value=50.0,
    ),
    "bank": DatasetConfig(
        name="bank",
        label_name="y",
        positive_label="yes",
        numeric_fields=("age", "balance", "day", "campaign", "pdays", "previous"),
        categorical_fields=(
            "job",
            "marital",
            "education",
            "default",
            "housing",
            "loan",
            "contact",
            "month",
            "poutcome",
        ),
        protected_fields=("marital",),
        actionability={
            "flexible": ("balance", "campaign", "pdays", "previous"),
            "core": ("balance", "campaign", "previous"),
            "strict": ("balance", "campaign"),
        },
        directional_policies={
            "balance": "increase",
            "campaign": "decrease",
            "pdays": "decrease",
            "previous": "increase",
        },
        max_step_std={
            "balance": 2.0,
            "campaign": 1.5,
            "pdays": 1.5,
            "previous": 1.5,
        },
        shift_field="age",
        shift_mode="ge",
        shift_value=50.0,
        max_rows=12000,
    ),
    "german": DatasetConfig(
        name="german",
        label_name="target",
        positive_label="1",
        numeric_fields=(
            "duration",
            "credit_amount",
            "installment_rate",
            "residence_since",
            "age",
            "existing_credits",
            "dependents",
        ),
        categorical_fields=(
            "status",
            "credit_history",
            "purpose",
            "savings",
            "employment_since",
            "personal_status_sex",
            "other_debtors",
            "property",
            "other_installment_plans",
            "housing",
            "job",
            "telephone",
            "foreign_worker",
        ),
        protected_fields=("personal_status_sex",),
        actionability={
            "flexible": ("credit_amount", "installment_rate", "residence_since", "existing_credits"),
            "core": ("credit_amount", "installment_rate", "existing_credits"),
            "strict": ("credit_amount", "installment_rate"),
        },
        directional_policies={
            "credit_amount": "decrease",
            "installment_rate": "decrease",
            "residence_since": "increase",
            "existing_credits": "decrease",
        },
        max_step_std={
            "credit_amount": 2.0,
            "installment_rate": 1.5,
            "residence_since": 1.5,
            "existing_credits": 1.0,
        },
        shift_field="age",
        shift_mode="ge",
        shift_value=45.0,
    ),
}


def adult_rows() -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    field_names = [
        "age",
        "workclass",
        "fnlwgt",
        "education",
        "education_num",
        "marital_status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "capital_gain",
        "capital_loss",
        "hours_per_week",
        "native_country",
        "income",
    ]

    def parse_line(line: str) -> Dict[str, object] | None:
        line = line.strip()
        if not line or line.startswith("|"):
            return None
        parts = [p.strip().rstrip(".") for p in line.split(",")]
        if len(parts) != len(field_names):
            return None
        row: Dict[str, object] = {}
        for name, value in zip(field_names, parts):
            if name in DATASET_CONFIGS["adult"].numeric_fields:
                row[name] = float(value)
            else:
                row[name] = value
        return row

    train_rows: List[Dict[str, object]] = []
    test_rows: List[Dict[str, object]] = []
    with (DATA_ROOT / "adult" / "adult.data").open("r", encoding="utf-8") as f:
        for line in f:
            row = parse_line(line)
            if row is not None:
                train_rows.append(row)
    with (DATA_ROOT / "adult" / "adult.test").open("r", encoding="utf-8") as f:
        for line in f:
            row = parse_line(line)
            if row is not None:
                test_rows.append(row)
    return train_rows, test_rows


def bank_rows() -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with (DATA_ROOT / "bank" / "bank-full.csv").open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            parsed: Dict[str, object] = {}
            for key, value in row.items():
                value = value.strip().strip('"')
                if key in DATASET_CONFIGS["bank"].numeric_fields or key == "duration":
                    parsed[key] = float(value)
                else:
                    parsed[key] = value
            rows.append(parsed)
    return rows


def german_rows() -> List[Dict[str, object]]:
    field_names = [
        "status",
        "duration",
        "credit_history",
        "purpose",
        "credit_amount",
        "savings",
        "employment_since",
        "installment_rate",
        "personal_status_sex",
        "other_debtors",
        "residence_since",
        "property",
        "age",
        "other_installment_plans",
        "housing",
        "existing_credits",
        "job",
        "dependents",
        "telephone",
        "foreign_worker",
        "target",
    ]
    rows: List[Dict[str, object]] = []
    with (DATA_ROOT / "german" / "german.data").open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            parsed: Dict[str, object] = {}
            for key, value in zip(field_names, parts):
                if key in DATASET_CONFIGS["german"].numeric_fields:
                    parsed[key] = float(value)
                else:
                    parsed[key] = value
            rows.append(parsed)
    return rows


def breast_cancer_rows() -> List[Dict[str, object]]:
    ds = load_breast_cancer()
    rows: List[Dict[str, object]] = []
    for features, target in zip(ds.data, ds.target):
        row = {name: float(value) for name, value in zip(ds.feature_names, features)}
        row["target"] = str(int(target))
        rows.append(row)
    return rows


def load_dataset_rows(name: str, seed: int) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], DatasetConfig]:
    cfg = DATASET_CONFIGS[name]
    if name == "adult":
        train_rows, test_rows = adult_rows()
        return train_rows, test_rows, cfg
    if name == "bank":
        rows = bank_rows()
    elif name == "german":
        rows = german_rows()
    elif name == "breast_cancer":
        rows = breast_cancer_rows()
    else:
        raise ValueError(f"Unknown dataset: {name}")

    if cfg.max_rows is not None and len(rows) > cfg.max_rows:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(rows), size=cfg.max_rows, replace=False)
        rows = [rows[int(i)] for i in idx]

    y = np.array([1 if str(r[cfg.label_name]) == cfg.positive_label else 0 for r in rows], dtype=int)
    idx_all = np.arange(len(rows))
    tr_idx, te_idx = train_test_split(idx_all, test_size=0.35, stratify=y, random_state=seed)
    train_rows = [rows[int(i)] for i in tr_idx]
    test_rows = [rows[int(i)] for i in te_idx]
    return train_rows, test_rows, cfg


def rows_to_xy(
    train_rows: List[Dict[str, object]],
    test_rows: List[Dict[str, object]],
    cfg: DatasetConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    train_records = [{k: v for k, v in row.items() if k != cfg.label_name} for row in train_rows]
    test_records = [{k: v for k, v in row.items() if k != cfg.label_name} for row in test_rows]

    vec = DictVectorizer(sparse=False)
    Xtr = vec.fit_transform(train_records)
    Xte = vec.transform(test_records)
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr)
    Xte = scaler.transform(Xte)

    ytr = np.array([1 if str(r[cfg.label_name]) == cfg.positive_label else 0 for r in train_rows], dtype=int)
    yte = np.array([1 if str(r[cfg.label_name]) == cfg.positive_label else 0 for r in test_rows], dtype=int)
    feature_names = vec.get_feature_names_out().tolist()
    return Xtr, Xte, ytr, yte, feature_names


def feature_to_field(feature_name: str) -> str:
    if "=" in feature_name:
        return feature_name.split("=", 1)[0]
    return feature_name


def base_constraint_name(name: str) -> str:
    return name[:-4] if name.endswith("_dir") else name


def directional_constraint(name: str) -> bool:
    return name.endswith("_dir")


def actionable_mask(feature_names: Sequence[str], fields: Sequence[str]) -> np.ndarray:
    allowed = set(fields)
    return np.array([feature_to_field(name) in allowed for name in feature_names], dtype=bool)


def action_bounds(
    x0: np.ndarray,
    feature_names: Sequence[str],
    cfg: DatasetConfig,
    constraint: str,
    mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    lower = np.full_like(x0, -np.inf, dtype=float)
    upper = np.full_like(x0, np.inf, dtype=float)
    if not directional_constraint(constraint):
        return lower, upper

    for idx, feat_name in enumerate(feature_names):
        if not mask[idx]:
            continue
        field = feature_to_field(feat_name)
        direction = cfg.directional_policies.get(field, "free")
        step = float(cfg.max_step_std.get(field, np.inf))
        if direction == "increase":
            lower[idx] = x0[idx]
            upper[idx] = x0[idx] + step
        elif direction == "decrease":
            lower[idx] = x0[idx] - step
            upper[idx] = x0[idx]
        else:
            lower[idx] = x0[idx] - step
            upper[idx] = x0[idx] + step
    return lower, upper


def protected_lookup(
    rows: Sequence[Dict[str, object]],
    cfg: DatasetConfig,
    y: np.ndarray,
) -> Dict[Tuple[object, ...], np.ndarray]:
    mapping: Dict[Tuple[object, ...], List[int]] = defaultdict(list)
    if not cfg.protected_fields:
        return {}
    for idx, row in enumerate(rows):
        if int(y[idx]) != 1:
            continue
        key = tuple(row[field] for field in cfg.protected_fields)
        mapping[key].append(idx)
    return {key: np.array(values, dtype=int) for key, values in mapping.items()}


def shift_mask(rows: Sequence[Dict[str, object]], cfg: DatasetConfig) -> np.ndarray:
    values = np.array([float(row[cfg.shift_field]) for row in rows], dtype=float)
    if cfg.shift_mode == "ge":
        return values >= float(cfg.shift_value)
    if cfg.shift_mode == "quantile_ge":
        thr = float(np.quantile(values, float(cfg.shift_value)))
        return values >= thr
    raise ValueError(f"Unsupported shift mode: {cfg.shift_mode}")


def compatible_leaf_projection_matrices(
    x: np.ndarray,
    lbs: np.ndarray | None,
    ubs: np.ndarray | None,
    mask: np.ndarray,
    action_lower: np.ndarray | None = None,
    action_upper: np.ndarray | None = None,
) -> Tuple[np.ndarray | None, np.ndarray | None]:
    if lbs is None or ubs is None or lbs.size == 0:
        return None, None
    eps = 1e-6
    immutable = ~mask
    compatible = np.ones(lbs.shape[0], dtype=bool)
    if np.any(immutable):
        compatible &= np.all(x[immutable] >= (lbs[:, immutable] - eps), axis=1)
        compatible &= np.all(x[immutable] <= ubs[:, immutable], axis=1)
    if not np.any(compatible):
        return None, None
    lbs_sel = lbs[compatible]
    ubs_sel = ubs[compatible]
    if action_lower is not None:
        lbs_sel = lbs_sel.copy()
        ubs_sel = ubs_sel.copy()
        lbs_sel[:, mask] = np.maximum(lbs_sel[:, mask], action_lower[mask])
        ubs_sel[:, mask] = np.minimum(ubs_sel[:, mask], action_upper[mask])
        still_valid = np.all(lbs_sel[:, mask] <= ubs_sel[:, mask], axis=1)
        if not np.any(still_valid):
            return None, None
        lbs_sel = lbs_sel[still_valid]
        ubs_sel = ubs_sel[still_valid]
    return lbs_sel, ubs_sel


def project_to_closest_box_masked_vectorized(
    x: np.ndarray,
    lbs: np.ndarray | None,
    ubs: np.ndarray | None,
    mask: np.ndarray,
    action_lower: np.ndarray | None = None,
    action_upper: np.ndarray | None = None,
) -> np.ndarray | None:
    eps = 1e-6
    lbs_sel, ubs_sel = compatible_leaf_projection_matrices(
        x=x,
        lbs=lbs,
        ubs=ubs,
        mask=mask,
        action_lower=action_lower,
        action_upper=action_upper,
    )
    if lbs_sel is None or ubs_sel is None:
        return None
    clipped = np.repeat(x.reshape(1, -1), lbs_sel.shape[0], axis=0)
    lower = np.where(np.isfinite(lbs_sel[:, mask]), lbs_sel[:, mask] + eps, lbs_sel[:, mask])
    clipped[:, mask] = np.minimum(np.maximum(x[mask], lower), ubs_sel[:, mask])
    sq_dist = np.sum((clipped[:, mask] - x[mask]) ** 2, axis=1)
    best_idx = int(np.argmin(sq_dist))
    return clipped[best_idx]


def apply_action_bounds(candidate: np.ndarray, x0: np.ndarray, mask: np.ndarray, action_lower: np.ndarray | None, action_upper: np.ndarray | None) -> np.ndarray:
    bounded = candidate.copy()
    if action_lower is not None and action_upper is not None:
        bounded[mask] = np.minimum(np.maximum(bounded[mask], action_lower[mask]), action_upper[mask])
    return bounded


def masked_transfer(
    x0: np.ndarray,
    source: np.ndarray,
    mask: np.ndarray,
    action_lower: np.ndarray | None = None,
    action_upper: np.ndarray | None = None,
) -> np.ndarray:
    candidate = x0.copy()
    candidate[mask] = source[mask]
    return apply_action_bounds(candidate, x0, mask, action_lower, action_upper)


def repair_to_positive_prediction_masked(
    clf: DecisionTreeClassifier,
    x0: np.ndarray,
    candidate: np.ndarray,
    reference: np.ndarray | None,
    mask: np.ndarray,
    steps: int,
    action_lower: np.ndarray | None = None,
    action_upper: np.ndarray | None = None,
) -> np.ndarray | None:
    if int(clf.predict(candidate.reshape(1, -1))[0]) == 1:
        return candidate
    if reference is None:
        return None
    ref_masked = masked_transfer(x0, reference, mask, action_lower, action_upper)
    if int(clf.predict(ref_masked.reshape(1, -1))[0]) != 1:
        return None
    lo, hi = 0.0, 1.0
    best = ref_masked.copy()
    for _ in range(max(1, int(steps))):
        mid = 0.5 * (lo + hi)
        probe = x0.copy()
        probe[mask] = (1.0 - mid) * candidate[mask] + mid * ref_masked[mask]
        probe = apply_action_bounds(probe, x0, mask, action_lower, action_upper)
        if int(clf.predict(probe.reshape(1, -1))[0]) == 1:
            best = probe
            hi = mid
        else:
            lo = mid
    return best


def contract_to_positive_boundary_masked(
    clf: DecisionTreeClassifier,
    x0: np.ndarray,
    candidate: np.ndarray | None,
    mask: np.ndarray,
    coarse_steps: int = 20,
    refine_steps: int = 20,
) -> np.ndarray | None:
    if candidate is None:
        return None
    if int(clf.predict(candidate.reshape(1, -1))[0]) != 1:
        return None

    best = candidate.copy()
    hi = 1.0
    lo = 0.0
    found = False
    for alpha in np.linspace(0.0, 1.0, max(2, coarse_steps + 1)):
        probe = x0.copy()
        probe[mask] = x0[mask] + alpha * (candidate[mask] - x0[mask])
        if int(clf.predict(probe.reshape(1, -1))[0]) == 1:
            best = probe
            hi = float(alpha)
            lo = float(max(0.0, alpha - 1.0 / max(1, coarse_steps)))
            found = True
            break
    if not found:
        return candidate

    for _ in range(max(1, refine_steps)):
        mid = 0.5 * (lo + hi)
        probe = x0.copy()
        probe[mask] = x0[mask] + mid * (candidate[mask] - x0[mask])
        if int(clf.predict(probe.reshape(1, -1))[0]) == 1:
            best = probe
            hi = mid
        else:
            lo = mid
    return best


def cost_on_mask(x0: np.ndarray, candidate: np.ndarray | None, mask: np.ndarray) -> float:
    if candidate is None:
        return float("inf")
    return float(np.linalg.norm(candidate[mask] - x0[mask]))


def valid_positive(clf: DecisionTreeClassifier, candidate: np.ndarray | None) -> bool:
    return candidate is not None and int(clf.predict(candidate.reshape(1, -1))[0]) == 1


def choose_best_valid_candidate(
    clf: DecisionTreeClassifier,
    x0: np.ndarray,
    mask: np.ndarray,
    candidates: Sequence[np.ndarray | None],
) -> np.ndarray | None:
    best = None
    best_cost = float("inf")
    for candidate in candidates:
        if not valid_positive(clf, candidate):
            continue
        cand_cost = cost_on_mask(x0, candidate, mask)
        if cand_cost < best_cost:
            best = candidate
            best_cost = cand_cost
    return best


def maybe_accept_better_candidate(
    clf: DecisionTreeClassifier,
    x0: np.ndarray,
    mask: np.ndarray,
    base: np.ndarray | None,
    proposal: np.ndarray | None,
) -> np.ndarray | None:
    if valid_positive(clf, proposal):
        prop_cost = cost_on_mask(x0, proposal, mask)
        base_cost = cost_on_mask(x0, base, mask)
        if prop_cost < base_cost:
            return proposal
    return base if valid_positive(clf, base) else proposal


def anchor_line_search(
    clf: DecisionTreeClassifier,
    x0: np.ndarray,
    anchors: np.ndarray | None,
    mask: np.ndarray,
    action_lower: np.ndarray | None,
    action_upper: np.ndarray | None,
    coarse_points: int = 24,
    refine_steps: int = 12,
) -> np.ndarray | None:
    if anchors is None or len(anchors) == 0:
        return None
    best = None
    best_cost = float("inf")
    alpha_grid = np.linspace(0.0, 1.0, max(3, coarse_points + 1))[1:]
    for source in anchors:
        target = masked_transfer(x0, source, mask, action_lower, action_upper)
        prev_alpha = 0.0
        prev_probe = x0
        prev_positive = False
        for alpha in alpha_grid:
            probe = x0.copy()
            probe[mask] = (1.0 - alpha) * x0[mask] + alpha * target[mask]
            probe = apply_action_bounds(probe, x0, mask, action_lower, action_upper)
            is_positive = int(clf.predict(probe.reshape(1, -1))[0]) == 1
            if is_positive:
                lo = prev_alpha
                hi = float(alpha)
                candidate = probe.copy()
                if not prev_positive:
                    for _ in range(max(1, refine_steps)):
                        mid = 0.5 * (lo + hi)
                        mid_probe = x0.copy()
                        mid_probe[mask] = (1.0 - mid) * x0[mask] + mid * target[mask]
                        mid_probe = apply_action_bounds(mid_probe, x0, mask, action_lower, action_upper)
                        if int(clf.predict(mid_probe.reshape(1, -1))[0]) == 1:
                            candidate = mid_probe
                            hi = mid
                        else:
                            lo = mid
                cand_cost = cost_on_mask(x0, candidate, mask)
                if cand_cost < best_cost:
                    best = candidate
                    best_cost = cand_cost
                break
            prev_alpha = float(alpha)
            prev_probe = probe
            prev_positive = is_positive
    return best


def summarize_group(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    groups: Dict[Tuple[object, ...], List[Dict[str, object]]] = defaultdict(list)
    keys = ("dataset", "depth", "constraint", "eval_split", "method")
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)

    out: List[Dict[str, object]] = []
    for key, part in sorted(groups.items()):
        valid_rates = [float(r["valid_rate"]) for r in part]
        mean_costs = [float(r["mean_cost"]) for r in part if math.isfinite(float(r["mean_cost"]))]
        med_costs = [float(r["median_cost"]) for r in part if math.isfinite(float(r["median_cost"]))]
        runtimes = [float(r["runtime_ms"]) for r in part]
        accuracies = [float(r["accuracy"]) for r in part]
        bal_accuracies = [float(r["balanced_accuracy"]) for r in part]
        change_counts = [float(r["mean_changed_features"]) for r in part if math.isfinite(float(r["mean_changed_features"]))]
        coverage_values = {
            thr: [float(r[f"coverage_le_{str(thr).replace('.', '_')}"]) for r in part]
            for thr in BUDGET_THRESHOLDS
        }
        out.append(
            {
                "dataset": key[0],
                "depth": key[1],
                "constraint": key[2],
                "eval_split": key[3],
                "method": key[4],
                "num_runs": len(part),
                "mean_valid_rate": float(np.mean(valid_rates)),
                "std_valid_rate": float(np.std(valid_rates)),
                "mean_cost": float(np.mean(mean_costs)) if mean_costs else float("inf"),
                "std_cost": float(np.std(mean_costs)) if mean_costs else float("inf"),
                "median_of_median_cost": float(np.median(med_costs)) if med_costs else float("inf"),
                "mean_runtime_ms": float(np.mean(runtimes)),
                "std_runtime_ms": float(np.std(runtimes)),
                "mean_accuracy": float(np.mean(accuracies)),
                "mean_balanced_accuracy": float(np.mean(bal_accuracies)),
                "mean_changed_features": float(np.mean(change_counts)) if change_counts else float("inf"),
                **{
                    f"mean_coverage_le_{str(thr).replace('.', '_')}": float(np.mean(values))
                    for thr, values in coverage_values.items()
                },
            }
        )
    return out


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_figures(summary_rows: List[Dict[str, object]], run_fig_dir: Path) -> None:
    run_fig_dir.mkdir(parents=True, exist_ok=True)
    focus = [
        r
        for r in summary_rows
        if r["constraint"] == "core"
        and r["depth"] == 4
        and r["method"] in {
            "nn_actionable_group",
            "anchor_line_global",
            "leaf_box_projection_static",
            "leaf_box_projection_safe_global",
            "leaf_box_projection_portfolio_oracle",
        }
    ]
    if not focus:
        return

    methods = [
        "nn_actionable_group",
        "anchor_line_global",
        "leaf_box_projection_static",
        "leaf_box_projection_safe_global",
        "leaf_box_projection_portfolio_oracle",
    ]
    labels = {
        "nn_actionable_group": "Group NN",
        "anchor_line_global": "Anchor Line",
        "leaf_box_projection_static": "Static Projection",
        "leaf_box_projection_safe_global": "Safe Global",
        "leaf_box_projection_portfolio_oracle": "Portfolio Oracle",
    }

    for metric, ylabel, filename in [
        ("mean_valid_rate", "Mean valid rate", "core_depth4_valid_rate.png"),
        ("mean_cost", "Mean actionable L2 cost", "core_depth4_cost.png"),
    ]:
        subsets = ["overall", "shift"]
        datasets = sorted({str(r["dataset"]) for r in focus})
        x = np.arange(len(datasets))
        width = 0.14
        plt.figure(figsize=(10, 6))
        for split_idx, split in enumerate(subsets):
            for method_idx, method in enumerate(methods):
                vals = []
                for dataset in datasets:
                    row = next(
                        (
                            r
                            for r in focus
                            if r["dataset"] == dataset and r["eval_split"] == split and r["method"] == method
                        ),
                        None,
                    )
                    if row is None:
                        vals.append(np.nan)
                    else:
                        value = float(row[metric])
                        vals.append(value if math.isfinite(value) else np.nan)
                offset = (split_idx * len(methods) + method_idx - 4.5) * width
                plt.bar(x + offset, vals, width=width, label=f"{split}:{labels[method]}")
        plt.xticks(x, datasets)
        plt.ylabel(ylabel, fontsize=BASE_FONT)
        plt.title(f"Core Constraint, Depth 4, {ylabel}", fontsize=BASE_FONT)
        plt.legend(fontsize=12)
        plt.tick_params(axis="both", labelsize=16)
        plt.tight_layout()
        plt.savefig(run_fig_dir / filename, dpi=100)
        plt.close()


def query_indices(mask: np.ndarray, max_queries: int) -> np.ndarray:
    idx = np.where(mask)[0]
    if len(idx) <= max_queries:
        return idx
    return idx[:max_queries]


def evaluate_dataset(
    dataset_name: str,
    seeds: Sequence[int],
    depths: Sequence[int],
    constraints: Sequence[str],
    eval_splits: Sequence[str],
    max_queries: int,
    idea_id: str,
) -> Dict[str, List[Dict[str, object]]]:
    all_rows: List[Dict[str, object]] = []
    case_rows: List[Dict[str, object]] = []
    diagnostic_rows: List[Dict[str, object]] = []
    profile = em.dynamic_runner_profile(idea_id)
    dynamic_alpha = float(profile["counterfactual_blend_alpha"])
    anchor_k = 24

    for seed in seeds:
        train_rows, test_rows, cfg = load_dataset_rows(dataset_name, seed)
        Xtr, Xte, ytr, yte, feature_names = rows_to_xy(train_rows, test_rows, cfg)
        shift = shift_mask(test_rows, cfg)
        protected_pos_lookup = protected_lookup(train_rows, cfg, ytr)

        for depth in depths:
            clf = DecisionTreeClassifier(max_depth=depth, random_state=seed)
            clf.fit(Xtr, ytr)
            pred_te = clf.predict(Xte)
            neg_mask = pred_te == 0
            acc = float(accuracy_score(yte, pred_te))
            bal_acc = float(balanced_accuracy_score(yte, pred_te))

            pos_train_idx = np.where(ytr == 1)[0]
            if len(pos_train_idx) == 0:
                continue
            pos_train = Xtr[pos_train_idx]
            leaf_boxes = em.get_leaf_boxes(clf)
            leaf_ids = clf.apply(Xtr)
            pos_leaf_nodes = [ln for ln in leaf_boxes.keys() if np.argmax(clf.tree_.value[ln][0]) == 1]
            leaf_lbs, leaf_ubs = em.build_leaf_bound_matrices(leaf_boxes, pos_leaf_nodes, Xtr.shape[1])

            positive_leaf_centroids: List[np.ndarray] = []
            for leaf in pos_leaf_nodes:
                members = Xtr[leaf_ids == leaf]
                if len(members) == 0:
                    continue
                positive_leaf_centroids.append(np.mean(members, axis=0))
            leaf_centroids = np.vstack(positive_leaf_centroids) if positive_leaf_centroids else None

            for constraint in constraints:
                mask = actionable_mask(feature_names, cfg.actionability[base_constraint_name(constraint)])
                if not np.any(mask):
                    continue
                global_k = min(anchor_k, len(pos_train))
                nn_all = NearestNeighbors(n_neighbors=1, algorithm="auto")
                nn_all.fit(pos_train[:, mask])
                nn_anchor_all = NearestNeighbors(n_neighbors=global_k, algorithm="auto")
                nn_anchor_all.fit(pos_train[:, mask])

                protected_group_nns: Dict[Tuple[object, ...], NearestNeighbors] = {}
                protected_group_anchor_nns: Dict[Tuple[object, ...], Tuple[NearestNeighbors, np.ndarray]] = {}
                for group_key, indices in protected_pos_lookup.items():
                    if len(indices) == 0:
                        continue
                    nn_model = NearestNeighbors(n_neighbors=1, algorithm="auto")
                    nn_model.fit(Xtr[indices][:, mask])
                    protected_group_nns[group_key] = nn_model
                    group_k = min(anchor_k, len(indices))
                    anchor_model = NearestNeighbors(n_neighbors=group_k, algorithm="auto")
                    anchor_model.fit(Xtr[indices][:, mask])
                    protected_group_anchor_nns[group_key] = (anchor_model, indices)

                centroid_nn = None
                if leaf_centroids is not None and len(leaf_centroids) > 0:
                    centroid_nn = NearestNeighbors(n_neighbors=1, algorithm="auto")
                    centroid_nn.fit(leaf_centroids[:, mask])

                for eval_split in eval_splits:
                    split_mask = neg_mask.copy()
                    if eval_split == "shift":
                        split_mask &= shift
                    chosen_idx = query_indices(split_mask, max_queries)
                    if len(chosen_idx) == 0:
                        continue

                    method_stats: Dict[str, Dict[str, object]] = {
                        "nn_actionable_global": {"costs": [], "changed": [], "valid": 0},
                        "nn_actionable_group": {"costs": [], "changed": [], "valid": 0},
                        "leaf_centroid_masked": {"costs": [], "changed": [], "valid": 0},
                        "leaf_box_projection_static": {"costs": [], "changed": [], "valid": 0},
                        "anchor_line_global": {"costs": [], "changed": [], "valid": 0},
                        "anchor_line_group": {"costs": [], "changed": [], "valid": 0},
                        "leaf_box_projection_boundary": {"costs": [], "changed": [], "valid": 0},
                        "leaf_box_projection_norepair": {"costs": [], "changed": [], "valid": 0},
                        "leaf_box_projection_dynamic": {"costs": [], "changed": [], "valid": 0},
                        "leaf_box_projection_safe_global": {"costs": [], "changed": [], "valid": 0},
                        "leaf_box_projection_safe_group": {"costs": [], "changed": [], "valid": 0},
                        "leaf_box_projection_portfolio_oracle": {"costs": [], "changed": [], "valid": 0},
                    }
                    method_time = {name: 0.0 for name in method_stats}
                    coverage_hits = {
                        name: {thr: 0 for thr in BUDGET_THRESHOLDS}
                        for name in method_stats
                    }
                    diagnostics = {
                        "num_queries": int(len(chosen_idx)),
                        "no_compatible_positive_leaf": 0,
                        "static_valid": 0,
                        "static_high_cost_ge_1_0": 0,
                        "dynamic_invalid_after_valid_static": 0,
                        "dynamic_repair_recovered": 0,
                        "dynamic_repair_failed": 0,
                        "safe_global_accepted": 0,
                        "safe_group_accepted": 0,
                        "mean_compatible_positive_leaves": 0.0,
                    }
                    compatible_counts: List[float] = []
                    captured_case = False

                    for q_idx in chosen_idx:
                        x0 = Xte[int(q_idx)]
                        group_key = tuple(test_rows[int(q_idx)][field] for field in cfg.protected_fields) if cfg.protected_fields else tuple()
                        t_global = 0.0
                        t_group = 0.0
                        t_centroid = 0.0
                        t_static = 0.0
                        t_anchor_global = 0.0
                        t_anchor_group = 0.0
                        t_boundary = 0.0
                        t_norepair = 0.0
                        t_dynamic = 0.0
                        t_safe_global = 0.0
                        t_safe_group = 0.0
                        t_portfolio = 0.0
                        _, nn_idx = nn_all.kneighbors(x0[mask].reshape(1, -1), return_distance=True)
                        ref_global = pos_train[int(nn_idx[0][0])]
                        _, anchor_idx = nn_anchor_all.kneighbors(x0[mask].reshape(1, -1), return_distance=True)
                        anchors_global = pos_train[anchor_idx[0]]

                        ref_group = None
                        anchors_group = None
                        if group_key in protected_group_nns:
                            group_model = protected_group_nns[group_key]
                            group_candidates = protected_pos_lookup[group_key]
                            _, grp_idx = group_model.kneighbors(x0[mask].reshape(1, -1), return_distance=True)
                            ref_group = Xtr[int(group_candidates[int(grp_idx[0][0])])]
                        if group_key in protected_group_anchor_nns:
                            anchor_model, group_candidates = protected_group_anchor_nns[group_key]
                            _, grp_anchor_idx = anchor_model.kneighbors(x0[mask].reshape(1, -1), return_distance=True)
                            anchors_group = Xtr[group_candidates[grp_anchor_idx[0]]]

                        action_lower, action_upper = action_bounds(x0, feature_names, cfg, constraint, mask)

                        def update(name: str, candidate: np.ndarray | None) -> None:
                            if candidate is None:
                                return
                            changed = int(np.sum(np.abs(candidate[mask] - x0[mask]) > 1e-9))
                            ycf = int(clf.predict(candidate.reshape(1, -1))[0])
                            if ycf == 1:
                                cand_cost = float(np.linalg.norm(candidate[mask] - x0[mask]))
                                method_stats[name]["valid"] += 1
                                method_stats[name]["costs"].append(cand_cost)
                                method_stats[name]["changed"].append(float(changed))
                                for thr in BUDGET_THRESHOLDS:
                                    if cand_cost <= thr + 1e-9:
                                        coverage_hits[name][thr] += 1

                        t0 = time.perf_counter()
                        candidate_global = masked_transfer(x0, ref_global, mask, action_lower, action_upper)
                        t_global = time.perf_counter() - t0
                        method_time["nn_actionable_global"] += t_global
                        update("nn_actionable_global", candidate_global)

                        t0 = time.perf_counter()
                        candidate_group = masked_transfer(x0, ref_group, mask, action_lower, action_upper) if ref_group is not None else None
                        t_group = time.perf_counter() - t0
                        method_time["nn_actionable_group"] += t_group
                        update("nn_actionable_group", candidate_group)

                        t0 = time.perf_counter()
                        candidate_centroid = None
                        if centroid_nn is not None:
                            _, centroid_idx = centroid_nn.kneighbors(x0[mask].reshape(1, -1), return_distance=True)
                            candidate_centroid = masked_transfer(x0, leaf_centroids[int(centroid_idx[0][0])], mask)
                        t_centroid = time.perf_counter() - t0
                        method_time["leaf_centroid_masked"] += t_centroid
                        update("leaf_centroid_masked", candidate_centroid)

                        t0 = time.perf_counter()
                        compat_lbs, compat_ubs = compatible_leaf_projection_matrices(
                            x=x0,
                            lbs=leaf_lbs,
                            ubs=leaf_ubs,
                            mask=mask,
                            action_lower=action_lower,
                            action_upper=action_upper,
                        )
                        compatible_count = 0 if compat_lbs is None else int(compat_lbs.shape[0])
                        compatible_counts.append(float(compatible_count))
                        candidate_static = project_to_closest_box_masked_vectorized(
                            x0,
                            compat_lbs,
                            compat_ubs,
                            mask,
                            action_lower=action_lower,
                            action_upper=action_upper,
                        )
                        t_static = time.perf_counter() - t0
                        if compatible_count == 0:
                            diagnostics["no_compatible_positive_leaf"] += 1
                        method_time["leaf_box_projection_static"] += t_static
                        update("leaf_box_projection_static", candidate_static)
                        if valid_positive(clf, candidate_static):
                            diagnostics["static_valid"] += 1
                            if cost_on_mask(x0, candidate_static, mask) >= 1.0:
                                diagnostics["static_high_cost_ge_1_0"] += 1

                        t0 = time.perf_counter()
                        candidate_anchor_global = anchor_line_search(
                            clf=clf,
                            x0=x0,
                            anchors=anchors_global,
                            mask=mask,
                            action_lower=action_lower,
                            action_upper=action_upper,
                        )
                        t_anchor_global = time.perf_counter() - t0
                        method_time["anchor_line_global"] += t_anchor_global
                        update("anchor_line_global", candidate_anchor_global)

                        t0 = time.perf_counter()
                        candidate_anchor_group = anchor_line_search(
                            clf=clf,
                            x0=x0,
                            anchors=anchors_group,
                            mask=mask,
                            action_lower=action_lower,
                            action_upper=action_upper,
                        )
                        t_anchor_group = time.perf_counter() - t0
                        method_time["anchor_line_group"] += t_anchor_group
                        update("anchor_line_group", candidate_anchor_group)

                        t0 = time.perf_counter()
                        candidate_boundary = contract_to_positive_boundary_masked(
                            clf=clf,
                            x0=x0,
                            candidate=candidate_static,
                            mask=mask,
                        )
                        t_boundary = time.perf_counter() - t0
                        method_time["leaf_box_projection_boundary"] += t_static + t_boundary
                        update("leaf_box_projection_boundary", candidate_boundary)

                        t0 = time.perf_counter()
                        candidate_norepair = None
                        if candidate_static is not None:
                            candidate_norepair = candidate_static.copy()
                            candidate_norepair[mask] = dynamic_alpha * candidate_static[mask] + (1.0 - dynamic_alpha) * ref_global[mask]
                            candidate_norepair = apply_action_bounds(candidate_norepair, x0, mask, action_lower, action_upper)
                        t_norepair = time.perf_counter() - t0
                        method_time["leaf_box_projection_norepair"] += t_static + t_norepair
                        update("leaf_box_projection_norepair", candidate_norepair)

                        t0 = time.perf_counter()
                        candidate_dynamic = None
                        if candidate_static is not None:
                            blended = candidate_static.copy()
                            blended[mask] = dynamic_alpha * candidate_static[mask] + (1.0 - dynamic_alpha) * ref_global[mask]
                            candidate_dynamic = repair_to_positive_prediction_masked(
                                clf=clf,
                                x0=x0,
                                candidate=blended,
                                reference=ref_global,
                                mask=mask,
                                steps=8,
                                action_lower=action_lower,
                                action_upper=action_upper,
                            )
                        t_dynamic = time.perf_counter() - t0
                        method_time["leaf_box_projection_dynamic"] += t_static + t_dynamic
                        update("leaf_box_projection_dynamic", candidate_dynamic)
                        if valid_positive(clf, candidate_static) and not valid_positive(clf, candidate_norepair):
                            diagnostics["dynamic_invalid_after_valid_static"] += 1
                            if valid_positive(clf, candidate_dynamic):
                                diagnostics["dynamic_repair_recovered"] += 1
                            else:
                                diagnostics["dynamic_repair_failed"] += 1

                        t0 = time.perf_counter()
                        candidate_safe_global = maybe_accept_better_candidate(
                            clf=clf,
                            x0=x0,
                            mask=mask,
                            base=candidate_static,
                            proposal=candidate_dynamic,
                        )
                        t_safe_global = time.perf_counter() - t0
                        method_time["leaf_box_projection_safe_global"] += t_static + t_dynamic + t_safe_global
                        update("leaf_box_projection_safe_global", candidate_safe_global)
                        if candidate_safe_global is not None and candidate_static is not None:
                            if valid_positive(clf, candidate_safe_global) and cost_on_mask(x0, candidate_safe_global, mask) + 1e-9 < cost_on_mask(x0, candidate_static, mask):
                                diagnostics["safe_global_accepted"] += 1

                        t0 = time.perf_counter()
                        candidate_group_dynamic = None
                        if candidate_static is not None and ref_group is not None:
                            blended_group = candidate_static.copy()
                            blended_group[mask] = dynamic_alpha * candidate_static[mask] + (1.0 - dynamic_alpha) * ref_group[mask]
                            candidate_group_dynamic = repair_to_positive_prediction_masked(
                                clf=clf,
                                x0=x0,
                                candidate=blended_group,
                                reference=ref_group,
                                mask=mask,
                                steps=8,
                                action_lower=action_lower,
                                action_upper=action_upper,
                            )
                        candidate_safe_group = maybe_accept_better_candidate(
                            clf=clf,
                            x0=x0,
                            mask=mask,
                            base=candidate_static,
                            proposal=candidate_group_dynamic,
                        )
                        t_safe_group = time.perf_counter() - t0
                        method_time["leaf_box_projection_safe_group"] += t_static + t_safe_group
                        update("leaf_box_projection_safe_group", candidate_safe_group)
                        if candidate_safe_group is not None and candidate_static is not None:
                            if valid_positive(clf, candidate_safe_group) and cost_on_mask(x0, candidate_safe_group, mask) + 1e-9 < cost_on_mask(x0, candidate_static, mask):
                                diagnostics["safe_group_accepted"] += 1

                        t0 = time.perf_counter()
                        candidate_portfolio = choose_best_valid_candidate(
                            clf=clf,
                            x0=x0,
                            mask=mask,
                            candidates=[
                                candidate_static,
                                candidate_boundary,
                                candidate_safe_global,
                                candidate_safe_group,
                                candidate_centroid,
                                candidate_group,
                            ],
                        )
                        t_portfolio = time.perf_counter() - t0
                        method_time["leaf_box_projection_portfolio_oracle"] += (
                            t_static + t_boundary + t_dynamic + t_safe_global + t_safe_group + t_centroid + t_group + t_portfolio
                        )
                        update("leaf_box_projection_portfolio_oracle", candidate_portfolio)

                        case_candidate = candidate_portfolio if valid_positive(clf, candidate_portfolio) else candidate_boundary
                        case_method = "leaf_box_projection_portfolio_oracle" if valid_positive(clf, candidate_portfolio) else "leaf_box_projection_boundary"
                        if not captured_case and valid_positive(clf, case_candidate):
                            delta = case_candidate - x0
                            changed_fields = []
                            for feat_name, feat_delta, is_actionable in zip(feature_names, delta, mask):
                                if is_actionable and abs(float(feat_delta)) > 1e-9:
                                    changed_fields.append(f"{feat_name}:{feat_delta:.3f}")
                            case_rows.append(
                                {
                                    "dataset": dataset_name,
                                    "seed": seed,
                                    "depth": depth,
                                    "constraint": constraint,
                                    "eval_split": eval_split,
                                    "method": case_method,
                                    "query_index": int(q_idx),
                                    "num_changed_features": len(changed_fields),
                                    "changed_features": " | ".join(changed_fields[:12]),
                                }
                            )
                            captured_case = True

                    for method_name, stats in method_stats.items():
                        costs = [float(x) for x in stats["costs"]]
                        changed = [float(x) for x in stats["changed"]]
                        all_rows.append(
                            {
                                "dataset": dataset_name,
                                "seed": seed,
                                "depth": depth,
                                "constraint": constraint,
                                "eval_split": eval_split,
                                "method": method_name,
                                "n_queries": int(len(chosen_idx)),
                                "valid_rate": float(stats["valid"] / max(len(chosen_idx), 1)),
                                "mean_cost": float(np.mean(costs)) if costs else float("inf"),
                                "median_cost": float(np.median(costs)) if costs else float("inf"),
                                "runtime_ms": float(1000.0 * method_time[method_name]),
                                "accuracy": acc,
                                "balanced_accuracy": bal_acc,
                                "mean_changed_features": float(np.mean(changed)) if changed else float("inf"),
                                **{
                                    f"coverage_le_{str(thr).replace('.', '_')}": float(coverage_hits[method_name][thr] / max(len(chosen_idx), 1))
                                    for thr in BUDGET_THRESHOLDS
                                },
                            }
                        )
                    diagnostic_rows.append(
                        {
                            "dataset": dataset_name,
                            "seed": seed,
                            "depth": depth,
                            "constraint": constraint,
                            "eval_split": eval_split,
                            **diagnostics,
                            "mean_compatible_positive_leaves": float(np.mean(compatible_counts)) if compatible_counts else 0.0,
                        }
                    )

    return {"results": all_rows, "cases": case_rows, "diagnostics": diagnostic_rows}


def aggregate_pairwise(summary_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    index = {
        (
            row["dataset"],
            row["depth"],
            row["constraint"],
            row["eval_split"],
            row["method"],
        ): row
        for row in summary_rows
    }
    out: List[Dict[str, object]] = []
    route_methods = [
        "leaf_box_projection_dynamic",
        "leaf_box_projection_boundary",
        "leaf_box_projection_safe_global",
        "leaf_box_projection_safe_group",
        "leaf_box_projection_portfolio_oracle",
    ]
    for row in summary_rows:
        if row["method"] not in route_methods:
            continue
        base_key = (row["dataset"], row["depth"], row["constraint"], row["eval_split"])
        for baseline in ["nn_actionable_group", "leaf_box_projection_static", "leaf_box_projection_norepair"]:
            base = index.get(base_key + (baseline,))
            if base is None:
                continue
            base_cost = float(base["mean_cost"])
            dyn_cost = float(row["mean_cost"])
            cost_reduction = float((base_cost - dyn_cost) / base_cost) if math.isfinite(base_cost) and base_cost > 0 else float("nan")
            out.append(
                {
                    "method": row["method"],
                    "dataset": row["dataset"],
                    "depth": row["depth"],
                    "constraint": row["constraint"],
                    "eval_split": row["eval_split"],
                    "baseline": baseline,
                    "dynamic_valid_rate": float(row["mean_valid_rate"]),
                    "baseline_valid_rate": float(base["mean_valid_rate"]),
                    "valid_rate_delta": float(row["mean_valid_rate"]) - float(base["mean_valid_rate"]),
                    "dynamic_mean_cost": dyn_cost,
                    "baseline_mean_cost": base_cost,
                    "cost_reduction_vs_baseline": cost_reduction,
                    "dynamic_runtime_ms": float(row["mean_runtime_ms"]),
                    "baseline_runtime_ms": float(base["mean_runtime_ms"]),
                    "runtime_ratio": float(row["mean_runtime_ms"]) / max(float(base["mean_runtime_ms"]), 1e-9),
                }
            )
    return out


def summarize_diagnostics(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    groups: Dict[Tuple[object, ...], List[Dict[str, object]]] = defaultdict(list)
    keys = ("dataset", "depth", "constraint", "eval_split")
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)

    out: List[Dict[str, object]] = []
    metrics = [
        "num_queries",
        "no_compatible_positive_leaf",
        "static_valid",
        "static_high_cost_ge_1_0",
        "dynamic_invalid_after_valid_static",
        "dynamic_repair_recovered",
        "dynamic_repair_failed",
        "safe_global_accepted",
        "safe_group_accepted",
        "mean_compatible_positive_leaves",
    ]
    for key, part in sorted(groups.items()):
        row = {
            "dataset": key[0],
            "depth": key[1],
            "constraint": key[2],
            "eval_split": key[3],
            "num_runs": len(part),
        }
        for metric in metrics:
            values = [float(r[metric]) for r in part]
            row[f"mean_{metric}"] = float(np.mean(values))
            row[f"std_{metric}"] = float(np.std(values))
        out.append(row)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run an NMI-oriented counterfactual experiment suite.")
    parser.add_argument("--run-name", default="phase1", help="Subdirectory name under exp/ and figures/.")
    parser.add_argument("--datasets", nargs="+", default=["breast_cancer", "adult", "bank", "german"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 13, 19, 29, 37])
    parser.add_argument("--depths", nargs="+", type=int, default=[3, 4, 5])
    parser.add_argument("--constraints", nargs="+", default=["flexible", "core", "strict"])
    parser.add_argument("--eval-splits", nargs="+", default=["overall", "shift"])
    parser.add_argument("--max-queries", type=int, default=256)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--idea-id", default="idea_dynamic_counterfactual_461271")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = EXP_ROOT / args.run_name
    fig_dir = FIG_ROOT / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    all_results: List[Dict[str, object]] = []
    all_cases: List[Dict[str, object]] = []
    all_diagnostics: List[Dict[str, object]] = []

    workers = max(1, int(args.workers))
    if workers == 1 or len(args.datasets) == 1:
        for dataset in args.datasets:
            payload = evaluate_dataset(
                dataset_name=dataset,
                seeds=args.seeds,
                depths=args.depths,
                constraints=args.constraints,
                eval_splits=args.eval_splits,
                max_queries=int(args.max_queries),
                idea_id=args.idea_id,
            )
            all_results.extend(payload["results"])
            all_cases.extend(payload["cases"])
            all_diagnostics.extend(payload["diagnostics"])
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = {
                ex.submit(
                    evaluate_dataset,
                    dataset,
                    args.seeds,
                    args.depths,
                    args.constraints,
                    args.eval_splits,
                    int(args.max_queries),
                    args.idea_id,
                ): dataset
                for dataset in args.datasets
            }
            for future in as_completed(futures):
                payload = future.result()
                all_results.extend(payload["results"])
                all_cases.extend(payload["cases"])
                all_diagnostics.extend(payload["diagnostics"])

    summary_rows = summarize_group(all_results)
    pairwise_rows = aggregate_pairwise(summary_rows)
    diagnostic_summary_rows = summarize_diagnostics(all_diagnostics)

    write_csv(run_dir / "results.csv", all_results)
    write_csv(run_dir / "summary.csv", summary_rows)
    write_csv(run_dir / "pairwise.csv", pairwise_rows)
    write_csv(run_dir / "case_studies.csv", all_cases)
    write_csv(run_dir / "diagnostics.csv", all_diagnostics)
    write_csv(run_dir / "diagnostic_summary.csv", diagnostic_summary_rows)

    meta = {
        "run_name": args.run_name,
        "datasets": args.datasets,
        "seeds": args.seeds,
        "depths": args.depths,
        "constraints": args.constraints,
        "eval_splits": args.eval_splits,
        "max_queries": int(args.max_queries),
        "workers": workers,
        "idea_id": args.idea_id,
        "dynamic_profile": em.dynamic_runner_profile(args.idea_id),
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    save_figures(summary_rows, fig_dir)
    print(json.dumps({"run_dir": str(run_dir), "fig_dir": str(fig_dir), "num_rows": len(all_results)}, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    main()
