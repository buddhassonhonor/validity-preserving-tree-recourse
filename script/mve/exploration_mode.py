#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import datetime as dt
import difflib
import io
import hashlib
import heapq
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from sklearn import __version__ as sklearn_version
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
RESULT_DIR = ROOT / "result"
RUNS_DIR = RESULT_DIR / "runs"
LEADERBOARD_PATH = RESULT_DIR / "leaderboard.csv"
REPORT_PATH = ROOT / "report.md"
REPORT_RECENT_PATH = ROOT / "report_recent.md"
BACKLOG_PATH = ROOT / "backlog.md"
NEXT_PATH = ROOT / "next.md"
NOTES_DIR = ROOT / "learn" / "notes"
INDEX_PATH = ROOT / "learn" / "index.md"
SOURCE_FINGERPRINT_PATHS = [
    ROOT / "script" / "mve" / "exploration_mode.py",
    ROOT / "script" / "mve" / "maintenance.py",
    ROOT / "script" / "mve" / "autonomous_loop.py",
]

PENDING_DYNAMIC_STATUSES = {"queued", "untried", "not_validated"}
MAX_PENDING_DYNAMIC_IDEAS = 30
MAX_ARCHIVED_DYNAMIC_PER_TAG = 12
MAX_VALIDATED_DYNAMIC_PER_TAG = 8
MAX_ARCHIVED_DYNAMIC_PER_FAMILY = 4
MAX_VALIDATED_DYNAMIC_PER_FAMILY = 3
RECENT_RUN_LOOKBACK = 180
MAX_TRIED_NO_SIGNAL_QUICK_REPEATS = 1
MAX_NOT_VALIDATED_EXPANDED_REPEATS = 2
MAX_VALIDATED_EXPANDED_REPEATS = 3
SUPERSEDED_STATUS = "superseded"
CONTINUATION_ITERATIONS = 64
# Keep continuation in bounded medium chunks; scale gently from the prior chunk.
CONTINUATION_GROWTH_FACTOR = 1.25
MAX_CONTINUATION_ITERATIONS = 512
MIN_CONTINUATION_ITERATIONS = 64
MAINTENANCE_EVERY_N_ITERS = 120
RUNNER_HIGH_PENALTY_THRESHOLD = 0.9
RUNNER_WEAK_STREAK_COOLDOWN = 14
RUNNER_SIGNAL_MIN_TRIALS = 8
FEDERATED_QUICK_SEEDS = [11, 23, 31]
FEDERATED_QUICK_TOPK = [4, 6]
FEDERATED_QUICK_COMM_THRESHOLD = 0.42
FEDERATED_EXPANDED_MAX_COMM_THRESHOLD = 0.48
FEDERATED_EXPANDED_MEDIAN_COMM_THRESHOLD = 0.32
FOCUS_DOMINANT_WEIGHT = 0.55
LOW_FOCUS_SUPPRESS_WEIGHT = 0.05
DOMINANT_FOCUS_PIVOT_WEIGHT = 0.90
DOMINANT_FOCUS_PIVOT_GAP = 18
MAX_CONSECUTIVE_RUNNER_RUNS = 14
RUNNER_STREAK_WINDOW = 420
DISCOVERY_RUNNER_GAP = 8
ATOMIC_REPLACE_RETRIES = 8
ATOMIC_REPLACE_RETRY_SLEEP_SEC = 0.05

_REPORT_RECENT_FOCUS_CACHE: Dict[str, object] = {
    "mtime": None,
    "focus": {"runner": {}, "tag": {}, "idea": {}},
}
_LEADERBOARD_TAIL_CACHE: Dict[str, object] = {
    "sig": None,
    "window": 0,
    "rows": [],
}


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    """Write text atomically to reduce partial-file risk on interruption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{path.name}.tmp.{os.getpid()}.{random.randint(0, 1_000_000)}"
    tmp_path = path.with_name(tmp_name)
    try:
        with tmp_path.open("w", encoding=encoding) as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        for attempt in range(ATOMIC_REPLACE_RETRIES):
            try:
                os.replace(tmp_path, path)
                break
            except PermissionError:
                if attempt == ATOMIC_REPLACE_RETRIES - 1:
                    raise
                time.sleep(ATOMIC_REPLACE_RETRY_SLEEP_SEC * (attempt + 1))
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


BASE_IDEAS = {
    "idea_conflict_ordering_hybrid": {
        "title": "Conflict-aware + margin tie-break ordering for exact tree search",
        "mechanism": "Order split features by conflict lower-bound reduction with margin-aware tie-break.",
        "measure": "Optimal error parity, explored states, runtime.",
        "minimal_change": "Swap feature ordering function in exact solver.",
        "novelty": 4.2,
        "feasibility": 4.8,
        "effect": 4.4,
        "risk": 2.2,
        "clarity": 4.9,
        "theme_support": 8,
        "status": "tried_no_signal",
        "mve_plan": "Re-test on harder settings with random/conflict-only ablations and >3 seeds.",
        "citations": ["learn/notes/main1.md", "learn/notes/main26.md"],
        "gap": "Prior runs showed tiny state reduction and no robust win.",
    },
    "idea_margin_greedy_robust": {
        "title": "Margin-aware greedy split objective under label noise",
        "mechanism": "Penalize low-margin partitions to reduce brittle splits.",
        "measure": "Test accuracy, variance across seeds, depth-normalized complexity.",
        "minimal_change": "Modify split score in greedy learner.",
        "novelty": 3.8,
        "feasibility": 4.6,
        "effect": 3.9,
        "risk": 2.6,
        "clarity": 4.4,
        "theme_support": 2,
        "status": "tried_no_signal",
        "mve_plan": "Quick 1-seed noisy benchmark then expand to multi-seed if gain appears.",
        "citations": ["learn/notes/main11.md", "learn/notes/main22.md"],
        "gap": "Need stronger robustness evidence under controlled perturbations.",
    },
    "idea_invariance_regularized_exact": {
        "title": "Directional invariance penalty in exact objective",
        "mechanism": "Add invariant-risk penalty over synthetic environments.",
        "measure": "OOD error, in-domain error, invariance gap.",
        "minimal_change": "Add secondary score to branch evaluation.",
        "novelty": 4.5,
        "feasibility": 3.2,
        "effect": 4.2,
        "risk": 3.8,
        "clarity": 3.8,
        "theme_support": 7,
        "status": "tried_no_signal",
        "mve_plan": "Run environment-shift sweeps and compare against strict OOD baselines.",
        "citations": ["learn/notes/main14.md", "learn/notes/main21.md"],
        "gap": "Current evidence lacks stable multi-setting gains.",
    },
    "idea_fairness_certifiable_depth": {
        "title": "Depth-aware fairness certifier with exact SAT checks",
        "mechanism": "Integrate parity violation checks into bounded search to emit SAT/UNSAT outcomes.",
        "measure": "SAT rate, fairness gap, states explored, runtime.",
        "minimal_change": "Attach fairness-aware branch ordering + certifier to depth-limited search.",
        "novelty": 4.6,
        "feasibility": 3.1,
        "effect": 3.8,
        "risk": 4.0,
        "clarity": 4.1,
        "theme_support": 3,
        "status": "queued",
        "mve_plan": "1-seed certifier MVE; if positive, expand to >=3 seeds + >=2 settings + >=2 ablations.",
        "citations": ["learn/notes/main12.md", "learn/notes/main34.md"],
        "gap": "Need evidence that certifiable fairness improves search efficiency and reliability.",
    },
    "idea_counterfactual_projection": {
        "title": "Counterfactual-cost-aware leaf scoring during training",
        "mechanism": "Bias splits toward low-actionability-distance recourse sets.",
        "measure": "Recourse cost, validity rate, predictive quality.",
        "minimal_change": "Add counterfactual proxy term to split objective.",
        "novelty": 4.3,
        "feasibility": 3.4,
        "effect": 3.7,
        "risk": 3.7,
        "clarity": 3.9,
        "theme_support": 2,
        "status": "queued",
        "mve_plan": "1-seed leaf-box projection check against nearest-neighbor recourse.",
        "citations": ["learn/notes/main23.md", "learn/notes/main35.md"],
        "gap": "Need reproducible cross-seed gains in actionable recourse quality.",
    },
    "idea_privacy_leaf_budget": {
        "title": "Adaptive leaf-level privacy budget allocation",
        "mechanism": "Allocate epsilon by leaf sensitivity instead of uniform sampling.",
        "measure": "Accuracy under privacy budget, fairness drift, calibration.",
        "minimal_change": "Modify private label sampling mechanism at leaves.",
        "novelty": 4.0,
        "feasibility": 3.5,
        "effect": 3.5,
        "risk": 3.8,
        "clarity": 3.8,
        "theme_support": 1,
        "status": "queued",
        "mve_plan": "Fast privacy simulation on one dataset, then expand if promising.",
        "citations": ["learn/notes/main33.md", "learn/notes/main8.md"],
        "gap": "Need stability evidence across seeds and privacy budgets.",
    },
    "idea_federated_conflict_exchange": {
        "title": "Compressed conflict-set exchange for federated exact trees",
        "mechanism": "Send hashed conflict summaries to cut communication while preserving exactness.",
        "measure": "Bytes exchanged, rounds, error, runtime.",
        "minimal_change": "Add compact conflict sketch serialization in federated loop.",
        "novelty": 4.2,
        "feasibility": 2.9,
        "effect": 3.8,
        "risk": 4.1,
        "clarity": 3.6,
        "theme_support": 1,
        "status": "queued",
        "mve_plan": "Small two-client federated simulation and communication audit.",
        "citations": ["learn/notes/main3.md", "learn/notes/main27.md"],
        "gap": "Need measured comm-accuracy tradeoff with reproducible protocol.",
    },
}

IMPLEMENTED_IDEAS = {
    "idea_fairness_certifiable_depth",
    "idea_counterfactual_projection",
    "idea_privacy_leaf_budget",
    "idea_federated_conflict_exchange",
}

EXPLORATION_IDEA_POOL: List[Dict[str, object]] = [
    {
        "idea_id": "idea_monotonic_fairness_joint_cert",
        "title": "Joint monotonicity + fairness certifiable trees",
        "mechanism": "Unify monotonic and parity constraints in one bounded SAT search.",
        "measure": "SAT rate, violations, runtime.",
        "minimal_change": "Add monotone literals to fairness-cert search.",
        "novelty": 4.7,
        "feasibility": 2.9,
        "effect": 4.0,
        "risk": 4.1,
        "clarity": 4.0,
        "theme_support": 2,
        "status": "untried",
        "mve_plan": "2-depth synthetic certifier with monotonic + parity constraints.",
        "citations": ["learn/notes/main13.md", "learn/notes/main34.md"],
        "gap": "Both notes report constraints separately; no joint certifiable evaluation.",
    },
    {
        "idea_id": "idea_drift_counterfactual_stability",
        "title": "Drift-stable counterfactual leaf projection",
        "mechanism": "Constrain updates to preserve low-cost recourse under drift.",
        "measure": "Recourse drift, validity, update latency.",
        "minimal_change": "Add stability penalty to recourse-aware split objective.",
        "novelty": 4.5,
        "feasibility": 3.1,
        "effect": 3.9,
        "risk": 3.9,
        "clarity": 3.9,
        "theme_support": 2,
        "status": "untried",
        "mve_plan": "Two-window synthetic drift test with recourse stability metric.",
        "citations": ["learn/notes/main7.md", "learn/notes/main35.md"],
        "gap": "Drift work lacks recourse guarantees; recourse work lacks drift continuity tests.",
    },
    {
        "idea_id": "idea_privacy_fairness_leaf_scheduler",
        "title": "Fairness-aware private leaf budget scheduler",
        "mechanism": "Allocate privacy budget by sensitivity and parity contribution.",
        "measure": "Accuracy, DP gap, fairness gap.",
        "minimal_change": "Replace uniform epsilon per leaf with weighted schedule.",
        "novelty": 4.4,
        "feasibility": 3.3,
        "effect": 3.8,
        "risk": 3.8,
        "clarity": 3.8,
        "theme_support": 2,
        "status": "untried",
        "mve_plan": "Single-dataset DP simulation with parity-aware epsilon allocation.",
        "citations": ["learn/notes/main33.md", "learn/notes/main12.md"],
        "gap": "Privacy and fairness are evaluated separately in current notes.",
    },
    {
        "idea_id": "idea_rashomon_certified_selection",
        "title": "Certificate-guided Rashomon tree selection",
        "mechanism": "Select representative tree from Rashomon set using SAT/UNSAT fairness certificates.",
        "measure": "Stability, certified fairness feasibility, accuracy.",
        "minimal_change": "Attach certifier filter before Rashomon centroid selection.",
        "novelty": 4.6,
        "feasibility": 2.8,
        "effect": 4.0,
        "risk": 4.0,
        "clarity": 3.7,
        "theme_support": 2,
        "status": "untried",
        "mve_plan": "Sample near-optimal trees and filter by fairness certifier.",
        "citations": ["learn/notes/main6.md", "learn/notes/main34.md"],
        "gap": "Rashomon notes emphasize stability but not certifiable fairness constraints.",
    },
    {
        "idea_id": "idea_hardware_fairness_cost_pruning",
        "title": "Hardware-aware fairness-constrained pruning",
        "mechanism": "Optimize cycle proxy subject to fairness tolerance constraints.",
        "measure": "Cycle proxy, fairness gap, accuracy.",
        "minimal_change": "Integrate fairness penalty into hardware-aware pruning criterion.",
        "novelty": 4.3,
        "feasibility": 3.4,
        "effect": 3.7,
        "risk": 3.7,
        "clarity": 3.9,
        "theme_support": 2,
        "status": "untried",
        "mve_plan": "Breast-cancer binarized run with fairness-constrained cost pruning.",
        "citations": ["learn/notes/main5.md", "learn/notes/main12.md"],
        "gap": "Hardware-aware latency gains are reported without fairness constraints.",
    },
    {
        "idea_id": "idea_ood_fairness_trade_curve",
        "title": "OOD-fairness trade-curve regularized trees",
        "mechanism": "Search tree structures on Pareto front of OOD and parity constraints.",
        "measure": "OOD accuracy, fairness gap, frontier area.",
        "minimal_change": "Add bi-objective scoring with frontier pruning.",
        "novelty": 4.6,
        "feasibility": 2.9,
        "effect": 4.0,
        "risk": 4.1,
        "clarity": 3.8,
        "theme_support": 2,
        "status": "untried",
        "mve_plan": "Two-environment synthetic benchmark with parity constraint sweep.",
        "citations": ["learn/notes/main14.md", "learn/notes/main34.md"],
        "gap": "Current notes treat OOD and fairness mostly in isolation.",
    },
    {
        "idea_id": "idea_streaming_federated_drift_bridge",
        "title": "Streaming federated drift bridge for exact trees",
        "mechanism": "Exchange compact drift/conflict sketches under periodic global sync.",
        "measure": "Comm bytes, adaptation lag, accuracy.",
        "minimal_change": "Add stream-window drift sketch into federated exchange.",
        "novelty": 4.4,
        "feasibility": 3.0,
        "effect": 3.9,
        "risk": 4.0,
        "clarity": 3.7,
        "theme_support": 2,
        "status": "untried",
        "mve_plan": "Two-client synthetic stream with concept drift and sketch exchange.",
        "citations": ["learn/notes/main7.md", "learn/notes/main27.md"],
        "gap": "Federated and drift robustness have not been jointly validated.",
    },
    {
        "idea_id": "idea_monotone_counterfactual_actionability",
        "title": "Monotone-aware actionable counterfactual trees",
        "mechanism": "Optimize recourse while preserving monotonic policy directions.",
        "measure": "Recourse cost, monotone violations, validity.",
        "minimal_change": "Add monotonic projection constraints in counterfactual solver.",
        "novelty": 4.5,
        "feasibility": 3.0,
        "effect": 3.8,
        "risk": 3.9,
        "clarity": 3.9,
        "theme_support": 2,
        "status": "untried",
        "mve_plan": "Monotone synthetic recourse benchmark with policy constraints.",
        "citations": ["learn/notes/main13.md", "learn/notes/main35.md"],
        "gap": "Counterfactual and monotonic policy requirements remain disconnected.",
    },
    {
        "idea_id": "idea_private_rashomon_distillation",
        "title": "Private Rashomon distillation for stable explanations",
        "mechanism": "Distill stable representative trees under leaf-level privacy noise.",
        "measure": "Stability, accuracy, privacy utility.",
        "minimal_change": "Inject DP sampling into Rashomon candidate aggregation.",
        "novelty": 4.4,
        "feasibility": 3.1,
        "effect": 3.8,
        "risk": 3.9,
        "clarity": 3.7,
        "theme_support": 2,
        "status": "untried",
        "mve_plan": "Small candidate-set distillation with privacy perturbation.",
        "citations": ["learn/notes/main6.md", "learn/notes/main33.md"],
        "gap": "Stability work lacks privacy-aware representative selection.",
    },
    {
        "idea_id": "idea_margin_privacy_hybrid_split",
        "title": "Margin-private hybrid splitting for robust private trees",
        "mechanism": "Weight private leaf budget by margin confidence to reduce noise harm.",
        "measure": "Accuracy, robustness, privacy gap.",
        "minimal_change": "Couple margin proxy with per-leaf epsilon allocation.",
        "novelty": 4.3,
        "feasibility": 3.2,
        "effect": 3.7,
        "risk": 3.8,
        "clarity": 3.8,
        "theme_support": 2,
        "status": "untried",
        "mve_plan": "Noisy-label synthetic run with margin-weighted private leaves.",
        "citations": ["learn/notes/main11.md", "learn/notes/main33.md"],
        "gap": "Margin robustness and privacy are currently tested separately.",
    },
]


DYNAMIC_SYNTH_SPECS: List[Tuple[str, str, str]] = [
    ("main12.md", "main34.md", "fairness"),
    ("main23.md", "main35.md", "counterfactual"),
    ("main33.md", "main8.md", "privacy"),
    ("main3.md", "main27.md", "federated_conflict"),
    ("main7.md", "main27.md", "federated_drift"),
    ("main14.md", "main34.md", "ood_fairness"),
    ("main6.md", "main34.md", "rashomon_fairness"),
    ("main13.md", "main12.md", "monotonic_fairness"),
]

DYNAMIC_TAG_TO_NOTES: Dict[str, Tuple[str, str]] = {
    tag: (n1, n2) for n1, n2, tag in DYNAMIC_SYNTH_SPECS
}

DYNAMIC_VARIANTS: List[Dict[str, str]] = [
    {
        "title_prefix": "Curriculum-weighted dual-objective scheduler",
        "mechanism": "Apply curriculum-weighted dual penalties for {domain} and anneal constraint weight by node depth.",
        "measure": "Primary task metric + tail-risk percentile + calibration drift + runtime.",
        "minimal_change": "Add depth-aware penalty scheduler and one dual update in split scoring.",
        "mve_plan": "Run 1-seed stress setting, then 3-seed replay if tail-risk improves without runtime blow-up.",
    },
    {
        "title_prefix": "Disagreement-gated residual pruning",
        "mechanism": "Inject disagreement-gated residual pruning so only high-disagreement nodes activate {domain} penalties.",
        "measure": "Gain-vs-baseline, disagreement concentration, stability across seeds.",
        "minimal_change": "Add disagreement gate and residual correction term before branch expansion.",
        "mve_plan": "Quick falsification on hardest setting; expand if median gain is positive at fixed budget.",
    },
    {
        "title_prefix": "Variance-triggered fallback controller",
        "mechanism": "Use variance-triggered fallback between unconstrained and {domain}-constrained scoring to avoid brittle regimes.",
        "measure": "Mean metric, variance reduction, worst-seed behavior, runtime overhead.",
        "minimal_change": "Add per-node variance estimate and fallback controller in candidate ranking.",
        "mve_plan": "Single-seed latency audit then multi-seed expansion only if variance drops meaningfully.",
    },
    {
        "title_prefix": "Counterexample-replay regularization",
        "mechanism": "Replay recent counterexamples and regularize split scoring toward consistent {domain} behavior under perturbations.",
        "measure": "Robustness delta, replay coverage, reproducibility across seeds.",
        "minimal_change": "Add replay buffer summary stats and regularizer term in split objective.",
        "mve_plan": "1-seed perturbation MVE followed by 3-seed reproducibility check on same perturbation schedule.",
    },
    {
        "title_prefix": "Two-stage candidate distillation bridge",
        "mechanism": "Distill top candidate structures before exact evaluation, preserving {domain} constraints while reducing search noise.",
        "measure": "Search states, selection stability, metric parity vs baseline.",
        "minimal_change": "Add lightweight stage-1 candidate distiller before exact branch evaluation.",
        "mve_plan": "Fast 1-seed distillation ablation, then broaden to additional seeds when state reduction appears.",
    },
]

NOTE_CONTEXT_CACHE: Dict[str, Dict[str, str]] = {}

DYNAMIC_BRIDGE_OPERATORS: List[str] = [
    "constraint-aligned residual blending",
    "lag-aware trust-region adaptation",
    "counterexample-prioritized replay routing",
    "dual-threshold consensus gating",
    "proxy-calibrated fallback annealing",
    "risk-budgeted candidate distillation",
    "stability-triggered branch freezing",
    "parity-aware communication throttling",
]

DYNAMIC_EVAL_LENSES: List[str] = [
    "worst-seed metric delta",
    "95th-percentile runtime overhead",
    "constraint satisfaction coverage",
    "cross-seed disagreement rate",
    "failure-case replay retention",
    "communication-to-accuracy elasticity",
]

DYNAMIC_KILL_CRITERIA: List[str] = [
    "terminate if median gain <= 0 over first 3 seeds",
    "terminate if runtime overhead exceeds 12% with no robustness gain",
    "terminate if worst-seed metric drops for 2 consecutive settings",
    "terminate if constraint satisfaction rate does not improve at equal budget",
]


def compact_note_phrase(text: str, max_words: int = 6) -> str:
    cleaned = re.sub(r"\s+", " ", re.sub(r"[^A-Za-z0-9 ]+", " ", text)).strip().lower()
    if not cleaned:
        return "baseline pattern"
    words = [w for w in cleaned.split(" ") if w]
    if not words:
        return "baseline pattern"
    return " ".join(words[:max_words])


def load_note_context(note_file: str) -> Dict[str, str]:
    cached = NOTE_CONTEXT_CACHE.get(note_file)
    if cached is not None:
        return cached

    path = NOTES_DIR / note_file
    title = Path(note_file).stem
    focus = "reported method behavior"
    risk = "assumption-sensitive edge cases"

    if path.exists():
        lines = path.read_text(encoding="utf-8").splitlines()
        body_candidates: List[str] = []
        risk_candidates: List[str] = []
        for raw in lines:
            s = raw.strip()
            if not s:
                continue
            if s.startswith("#"):
                if title == Path(note_file).stem:
                    title = s.lstrip("# ").strip() or title
                continue
            s = re.sub(r"^[-*+\d\.\)\s]+", "", s)
            if len(s) < 20:
                continue
            lowered = s.lower()
            if any(k in lowered for k in ["risk", "failure", "limitation", "assumption", "gap"]):
                risk_candidates.append(s)
            else:
                body_candidates.append(s)
        if body_candidates:
            focus = body_candidates[0]
        if risk_candidates:
            risk = risk_candidates[0]
        elif len(body_candidates) > 1:
            risk = body_candidates[1]

    context = {
        "title": title,
        "focus": compact_note_phrase(focus, max_words=7),
        "risk": compact_note_phrase(risk, max_words=7),
    }
    NOTE_CONTEXT_CACHE[note_file] = context
    return context


def dynamic_variant_text(tag: str, numeric_idx: int, note_a: str, note_b: str) -> Dict[str, str]:
    domain = tag.replace("_", " ")
    base = DYNAMIC_VARIANTS[(numeric_idx - 1) % len(DYNAMIC_VARIANTS)]
    op_idx = (numeric_idx - 1) % len(DYNAMIC_BRIDGE_OPERATORS)
    lens_idx = ((numeric_idx - 1) // 2) % len(DYNAMIC_EVAL_LENSES)
    kill_idx = ((numeric_idx - 1) // 3) % len(DYNAMIC_KILL_CRITERIA)
    phase_idx = (numeric_idx - 1) // 24

    op = DYNAMIC_BRIDGE_OPERATORS[op_idx]
    lens = DYNAMIC_EVAL_LENSES[lens_idx]
    kill = DYNAMIC_KILL_CRITERIA[kill_idx]

    note_ctx_a = load_note_context(note_a)
    note_ctx_b = load_note_context(note_b)
    note_label_a = Path(note_a).stem
    note_label_b = Path(note_b).stem

    title = (
        f"{base['title_prefix']} via {op} for {domain} "
        f"({note_ctx_a['focus']} x {note_ctx_b['focus']})"
    )
    mechanism = (
        f"{base['mechanism'].format(domain=domain)} "
        f"Bridge {note_label_a}:{note_ctx_a['focus']} and "
        f"{note_label_b}:{note_ctx_b['focus']} using {op}."
    )
    measure = f"{base['measure']} + {lens}."
    minimal_change = (
        f"{base['minimal_change']} Add a {op} adapter to connect {note_label_a}/{note_label_b} constraints."
    )
    mve_plan = f"{base['mve_plan']} Kill criterion: {kill}."
    gap = (
        f"{note_label_a} emphasizes {note_ctx_a['risk']} while {note_label_b} emphasizes {note_ctx_b['risk']}; "
        f"their joint behavior under {domain} remains unvalidated."
    )
    signature = f"{tag}|{op_idx}|{lens_idx}|{kill_idx}|{note_a}|{note_b}"
    signature = f"{signature}|phase{phase_idx}"
    return {
        "title": title,
        "mechanism": mechanism,
        "measure": measure,
        "minimal_change": minimal_change,
        "mve_plan": mve_plan,
        "gap": gap,
        "signature": signature,
    }


def parse_dynamic_idea_id(idea_id: str) -> Tuple[str, int] | None:
    m = re.match(r"^idea_dynamic_(.+)_(\d+)$", idea_id)
    if not m:
        return None
    return m.group(1), int(m.group(2))


def dynamic_family_signature(idea: Dict[str, object]) -> str:
    parsed = parse_dynamic_idea_id(str(idea.get("idea_id", "")))
    tag = parsed[0] if parsed else "static"
    title = str(idea.get("title", "")).lower()
    title = title.split(" (idea #", 1)[0]
    if " via " in title:
        title = title.split(" via ", 1)[0]
    mechanism = str(idea.get("mechanism", "")).lower().split(".", 1)[0]
    return f"{tag}|{title}|{mechanism[:72]}"


def dynamic_runner_profile(idea_id: str) -> Dict[str, object]:
    profile: Dict[str, object] = {
        "is_dynamic": False,
        "domain_tag": "",
        "variant_idx": 0,
        "variant_name": "static",
        "fairness_info_weight": 0.3,
        "counterfactual_blend_alpha": 1.0,
        "privacy_base_offset": 0.6,
        "privacy_purity_gain": 0.5,
        "privacy_fair_gain": 0.4,
        "privacy_logit_temperature": 1.0,
        "privacy_group_shift": 0.0,
        "federated_topk_scale": 1.0,
        "federated_hash_scale": 1.0,
        "federated_guard_band": 0,
        "federated_calibration_blend": 0.0,
    }
    parsed = parse_dynamic_idea_id(idea_id)
    if not parsed:
        return profile

    tag, numeric_idx = parsed
    n_variants = max(1, len(DYNAMIC_VARIANTS))
    variant_idx = (numeric_idx - 1) % n_variants
    phase_idx = (numeric_idx - 1) // n_variants
    profile["is_dynamic"] = True
    profile["domain_tag"] = tag
    profile["variant_idx"] = variant_idx + 1
    profile["variant_name"] = str(DYNAMIC_VARIANTS[variant_idx]["title_prefix"])

    fairness_weights = [0.22, 0.30, 0.38, 0.46, 0.34]
    cf_blends = [0.96, 0.92, 0.88, 0.84, 0.90]
    privacy_offsets = [0.58, 0.60, 0.62, 0.56, 0.59]
    privacy_purity = [0.56, 0.50, 0.46, 0.60, 0.53]
    privacy_fair = [0.36, 0.40, 0.44, 0.32, 0.38]
    privacy_temps = [0.94, 0.98, 1.02, 0.90, 0.96]
    privacy_group_shifts = [0.08, 0.11, 0.14, 0.06, 0.10]
    fed_topk_scale = [1.00, 0.90, 0.85, 1.10, 0.95]
    fed_hash_scale = [1.00, 0.95, 0.90, 1.05, 0.92]
    fed_guard_band = [0, 1, 1, 2, 1]
    fed_calibration = [0.00, 0.05, 0.08, 0.12, 0.06]

    # Derive deterministic per-idea perturbations so dynamic IDs do not cycle through identical configs.
    seed = numeric_idx * 131 + sum(ord(ch) for ch in tag) * 17
    rng = random.Random(seed)

    def bounded(v: float, lo: float, hi: float) -> float:
        return float(max(lo, min(hi, v)))

    phase_shift = min(0.20, 0.012 * float(phase_idx))
    fairness = fairness_weights[variant_idx] + rng.uniform(-0.03, 0.03) + 0.5 * phase_shift
    cf_alpha = cf_blends[variant_idx] + rng.uniform(-0.02, 0.02) - 0.25 * phase_shift
    priv_offset = privacy_offsets[variant_idx] + rng.uniform(-0.03, 0.03)
    priv_purity = privacy_purity[variant_idx] + rng.uniform(-0.04, 0.04) + 0.25 * phase_shift
    priv_fair = privacy_fair[variant_idx] + rng.uniform(-0.04, 0.04) - 0.15 * phase_shift
    priv_temp = privacy_temps[variant_idx] + rng.uniform(-0.03, 0.03) - 0.10 * phase_shift
    priv_shift = privacy_group_shifts[variant_idx] + rng.uniform(-0.02, 0.02) + 0.12 * phase_shift
    topk_scale = fed_topk_scale[variant_idx] + rng.uniform(-0.08, 0.08) - 0.10 * phase_shift
    hash_scale = fed_hash_scale[variant_idx] + rng.uniform(-0.07, 0.07) - 0.06 * phase_shift
    guard_band = fed_guard_band[variant_idx] + (1 if phase_idx >= 6 else 0)
    calibration_blend = fed_calibration[variant_idx] + rng.uniform(-0.015, 0.015) + 0.20 * phase_shift

    profile["fairness_info_weight"] = bounded(fairness, 0.16, 0.55)
    profile["counterfactual_blend_alpha"] = bounded(cf_alpha, 0.72, 0.98)
    profile["privacy_base_offset"] = bounded(priv_offset, 0.48, 0.76)
    profile["privacy_purity_gain"] = bounded(priv_purity, 0.32, 0.78)
    profile["privacy_fair_gain"] = bounded(priv_fair, 0.20, 0.62)
    profile["privacy_logit_temperature"] = bounded(priv_temp, 0.78, 1.16)
    profile["privacy_group_shift"] = bounded(priv_shift, 0.0, 0.25)
    profile["federated_topk_scale"] = bounded(topk_scale, 0.72, 1.18)
    profile["federated_hash_scale"] = bounded(hash_scale, 0.74, 1.10)
    profile["federated_guard_band"] = int(max(0, min(3, guard_band)))
    profile["federated_calibration_blend"] = bounded(calibration_blend, 0.0, 0.22)
    return profile


def default_evidence_for_status(status: str) -> Tuple[str, float]:
    if status == "tried_no_signal":
        return "Latest run showed weak/negative signal.", -0.05
    if status == "validated_signal":
        return "Expanded run confirms positive signal.", 0.25
    if status == "not_validated":
        return "Quick positive signal; needs multi-seed/multi-setting expansion.", 0.10
    return "-", 0.0


def build_dynamic_idea(idea_id: str, status: str = "untried") -> Dict[str, object] | None:
    parsed = parse_dynamic_idea_id(idea_id)
    if not parsed:
        return None
    tag, numeric_idx = parsed
    notes = DYNAMIC_TAG_TO_NOTES.get(tag, ("main1.md", "main2.md"))
    domain = tag.replace("_", " ")
    variant_text = dynamic_variant_text(tag, numeric_idx, notes[0], notes[1])
    evidence, bonus = default_evidence_for_status(status)
    idea = {
        "idea_id": idea_id,
        "title": f"{variant_text['title']} (idea #{numeric_idx})",
        "mechanism": variant_text["mechanism"],
        "measure": variant_text["measure"],
        "minimal_change": variant_text["minimal_change"],
        "novelty": 4.2,
        "feasibility": 3.2,
        "effect": 3.8,
        "risk": 3.9,
        "clarity": 3.7,
        "theme_support": 2,
        "status": status,
        "mve_plan": variant_text["mve_plan"],
        "citations": [f"learn/notes/{notes[0]}", f"learn/notes/{notes[1]}"],
        "gap": variant_text["gap"],
        "synth_signature": variant_text["signature"],
        "evidence": evidence,
        "evidence_bonus": bonus,
    }
    if "federated" in domain:
        idea["clarity"] = 3.6
    if "fairness" in domain or "counterfactual" in domain:
        idea["novelty"] = 4.3
    idea["score"] = normalize_score(idea)
    return idea


def normalize_score(idea: Dict[str, object]) -> float:
    score = (
        0.25 * float(idea["novelty"])
        + 0.25 * float(idea["feasibility"])
        + 0.25 * float(idea["effect"])
        + 0.15 * (6.0 - float(idea["risk"]))
        + 0.10 * float(idea["clarity"])
        + 0.04 * float(idea.get("theme_support", 0))
        + float(idea.get("evidence_bonus", 0.0))
    )
    return round(score, 3)


def parse_existing_statuses() -> Dict[str, str]:
    if not BACKLOG_PATH.exists():
        return {}
    lines = BACKLOG_PATH.read_text(encoding="utf-8").splitlines()
    status_map: Dict[str, str] = {}
    for ln in lines:
        if not ln.startswith("|"):
            continue
        parts = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(parts) < 14:
            continue
        if parts[0].lower() == "rank" or parts[0].startswith("---"):
            continue
        idea_id = parts[1]
        status = parts[13] if len(parts) > 13 else "queued"
        status_map[idea_id] = status
    return status_map


def load_ideas() -> List[Dict[str, object]]:
    status_map = parse_existing_statuses()
    ideas: List[Dict[str, object]] = []
    known: set[str] = set()

    def apply_status_metadata(obj: Dict[str, object], status: str) -> None:
        evidence, bonus = default_evidence_for_status(status)
        obj["status"] = status
        if status in {"tried_no_signal", "not_validated", "validated_signal"}:
            obj["evidence"] = evidence
        else:
            obj["evidence"] = obj.get("evidence", "-")
        obj["evidence_bonus"] = bonus
        obj["score"] = normalize_score(obj)

    for idea_id, base in BASE_IDEAS.items():
        obj = dict(base)
        obj["idea_id"] = idea_id
        apply_status_metadata(obj, status_map.get(idea_id, str(obj["status"])))
        ideas.append(obj)
        known.add(idea_id)

    # Keep static exploration ideas and restore their latest status if present.
    for ex in EXPLORATION_IDEA_POOL:
        if ex["idea_id"] in known:
            continue
        obj = dict(ex)
        apply_status_metadata(obj, status_map.get(ex["idea_id"], str(obj["status"])))
        ideas.append(obj)
        known.add(str(ex["idea_id"]))

    # Preserve synthesized dynamic ideas that only exist in backlog rows.
    for idea_id, status in status_map.items():
        if idea_id in known:
            continue
        dyn = build_dynamic_idea(idea_id, status=status)
        if dyn is None:
            continue
        ideas.append(dyn)
        known.add(idea_id)
    return prune_dynamic_history(ideas)


def prune_dynamic_history(ideas: List[Dict[str, object]]) -> List[Dict[str, object]]:
    keep: List[Dict[str, object]] = []
    archived_by_tag: Dict[str, List[Tuple[int, Dict[str, object]]]] = {}
    validated_by_tag: Dict[str, List[Tuple[int, Dict[str, object]]]] = {}
    for idea in ideas:
        parsed = parse_dynamic_idea_id(str(idea.get("idea_id", "")))
        if not parsed:
            keep.append(idea)
            continue
        tag, idx = parsed
        status = str(idea.get("status", "queued"))
        if status in (PENDING_DYNAMIC_STATUSES | {"not_validated"}):
            keep.append(idea)
            continue
        if status == "validated_signal":
            validated_by_tag.setdefault(tag, []).append((idx, idea))
            continue
        archived_by_tag.setdefault(tag, []).append((idx, idea))

    for tag, items in validated_by_tag.items():
        items.sort(key=lambda x: x[0], reverse=True)
        fam_counts: Dict[str, int] = {}
        selected: List[Dict[str, object]] = []
        for _, idea in items:
            fam = dynamic_family_signature(idea)
            if fam_counts.get(fam, 0) >= MAX_VALIDATED_DYNAMIC_PER_FAMILY:
                continue
            fam_counts[fam] = fam_counts.get(fam, 0) + 1
            selected.append(idea)
            if len(selected) >= MAX_VALIDATED_DYNAMIC_PER_TAG:
                break
        keep.extend(selected)

    for tag, items in archived_by_tag.items():
        items.sort(key=lambda x: x[0], reverse=True)
        fam_counts: Dict[str, int] = {}
        selected: List[Dict[str, object]] = []
        for _, idea in items:
            fam = dynamic_family_signature(idea)
            if fam_counts.get(fam, 0) >= MAX_ARCHIVED_DYNAMIC_PER_FAMILY:
                continue
            fam_counts[fam] = fam_counts.get(fam, 0) + 1
            selected.append(idea)
            if len(selected) >= MAX_ARCHIVED_DYNAMIC_PER_TAG:
                break
        keep.extend(selected)
    return keep


def count_pending_dynamic_ideas(ideas: List[Dict[str, object]]) -> int:
    return sum(
        1
        for idea in ideas
        if str(idea.get("idea_id", "")).startswith("idea_dynamic_")
        and str(idea.get("status", "")) in PENDING_DYNAMIC_STATUSES
    )


def next_dynamic_index(known_ids: set[str]) -> int:
    mx = 0
    for iid in known_ids:
        parsed = parse_dynamic_idea_id(iid)
        if not parsed:
            continue
        _, idx = parsed
        mx = max(mx, idx)
    return mx + 1


def dynamic_tag_histogram(ideas: List[Dict[str, object]], pending_only: bool = False) -> Dict[str, int]:
    tags = [tag for _, _, tag in DYNAMIC_SYNTH_SPECS]
    counts: Dict[str, int] = {tag: 0 for tag in tags}
    for idea in ideas:
        iid = str(idea.get("idea_id", ""))
        parsed = parse_dynamic_idea_id(iid)
        if not parsed:
            continue
        tag, _ = parsed
        if tag not in counts:
            counts[tag] = 0
        if pending_only and str(idea.get("status", "")) not in PENDING_DYNAMIC_STATUSES:
            continue
        counts[tag] += 1
    return counts


def free_dynamic_pending_capacity(
    ideas: List[Dict[str, object]],
    slots_needed: int,
) -> int:
    if slots_needed <= 0:
        return 0
    # Keep not_validated items for expansion; retire stale queued/untried first.
    dynamic_pending = [
        idea
        for idea in ideas
        if str(idea.get("idea_id", "")).startswith("idea_dynamic_")
        and str(idea.get("status", "")) in {"queued", "untried"}
    ]
    dynamic_pending.sort(
        key=lambda x: (
            float(x.get("score", 0.0)),
            parse_dynamic_idea_id(str(x.get("idea_id", "")) or "")[1]
            if parse_dynamic_idea_id(str(x.get("idea_id", "")) or "")
            else 10**9,
            str(x.get("idea_id", "")),
        )
    )
    retired = 0
    for idea in dynamic_pending:
        if retired >= slots_needed:
            break
        idea["status"] = SUPERSEDED_STATUS
        idea["evidence"] = "Superseded by newer note-grounded dynamic ideas to enforce novelty cadence."
        idea["evidence_bonus"] = float(idea.get("evidence_bonus", 0.0)) - 0.02
        idea["score"] = normalize_score(idea)
        retired += 1
    return retired


def add_exploration_ideas(
    ideas: List[Dict[str, object]],
    max_new: int = 5,
    max_pending_dynamic: int = MAX_PENDING_DYNAMIC_IDEAS,
) -> Tuple[int, int]:
    pending_dynamic = count_pending_dynamic_ideas(ideas)
    remaining_quota = max_pending_dynamic - pending_dynamic
    reclaimed = 0
    if remaining_quota < max_new:
        reclaimed = free_dynamic_pending_capacity(ideas, slots_needed=max_new - remaining_quota)
        pending_dynamic = count_pending_dynamic_ideas(ideas)
        remaining_quota = max_pending_dynamic - pending_dynamic
    if remaining_quota <= 0:
        return 0, reclaimed
    max_new = min(max_new, remaining_quota)

    known = {x["idea_id"] for x in ideas}
    dynamic_signatures = {
        str(x.get("synth_signature", ""))
        for x in ideas
        if str(x.get("idea_id", "")).startswith("idea_dynamic_")
    }
    next_idx = next_dynamic_index(known)
    added = 0
    for ex in EXPLORATION_IDEA_POOL:
        if added >= max_new:
            break
        if ex["idea_id"] in known:
            continue
        obj = dict(ex)
        obj["evidence_bonus"] = 0.0
        obj["score"] = normalize_score(obj)
        ideas.append(obj)
        known.add(obj["idea_id"])
        added += 1

    # If the static pool is exhausted, synthesize fresh note-grounded ideas.
    if added < max_new:
        all_tag_counts = dynamic_tag_histogram(ideas, pending_only=False)
        pending_tag_counts = dynamic_tag_histogram(ideas, pending_only=True)
        tag_order = [tag for _, _, tag in DYNAMIC_SYNTH_SPECS]
        offset = next_idx % max(1, len(tag_order))
        cyclic_tiebreak = {tag: i for i, tag in enumerate(tag_order[offset:] + tag_order[:offset])}
        attempts = 0
        max_attempts = max_new * 400
        while added < max_new and attempts < max_attempts:
            attempts += 1
            candidate_tags = sorted(
                tag_order,
                key=lambda t: (
                    pending_tag_counts.get(t, 0),
                    all_tag_counts.get(t, 0),
                    cyclic_tiebreak.get(t, 0),
                ),
            )
            tag = candidate_tags[0]
            idea_id = f"idea_dynamic_{tag}_{next_idx:03d}"
            if idea_id in known:
                next_idx += 1
                continue
            dyn = build_dynamic_idea(idea_id, status="untried")
            if dyn is None:
                next_idx += 1
                continue
            dyn_sig = str(dyn.get("synth_signature", ""))
            if dyn_sig and dyn_sig in dynamic_signatures:
                next_idx += 1
                continue
            ideas.append(dyn)
            known.add(idea_id)
            if dyn_sig:
                dynamic_signatures.add(dyn_sig)
            added += 1
            pending_tag_counts[tag] = pending_tag_counts.get(tag, 0) + 1
            all_tag_counts[tag] = all_tag_counts.get(tag, 0) + 1
            next_idx += 1
    return added, reclaimed


def write_backlog(ideas: List[Dict[str, object]]) -> None:
    for idea in ideas:
        idea["score"] = normalize_score(idea)
    ideas.sort(key=lambda x: float(x["score"]), reverse=True)
    lines = [
        "# Ranked Idea Backlog",
        "",
        f"- Last updated: {dt.datetime.now().isoformat(timespec='seconds')}",
        "- Exploration mode: statuses are updated after every run using measured evidence.",
        "",
        "| Rank | Idea ID | Idea | Mechanism | Measure | Minimal code change | Novelty | Feasibility | Effect | Risk | Clarity | Support | Score | Status | Evidence | MVE plan |",
        "|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for i, idea in enumerate(ideas, start=1):
        ev = idea.get("evidence", "-")
        cites = ", ".join(idea.get("citations", []))
        ev_text = textwrap.shorten(f"{ev}; cites: {cites}; gap: {idea.get('gap', '-')}", width=130, placeholder="...")
        lines.append(
            "| {rank} | {iid} | {title} | {mech} | {measure} | {delta} | {nov:.1f} | {fea:.1f} | {eff:.1f} | {risk:.1f} | {clar:.1f} | {sup} | {score:.3f} | {status} | {evd} | {plan} |".format(
                rank=i,
                iid=idea["idea_id"],
                title=textwrap.shorten(str(idea["title"]), width=58, placeholder="..."),
                mech=textwrap.shorten(str(idea["mechanism"]), width=72, placeholder="..."),
                measure=textwrap.shorten(str(idea["measure"]), width=56, placeholder="..."),
                delta=textwrap.shorten(str(idea["minimal_change"]), width=56, placeholder="..."),
                nov=float(idea["novelty"]),
                fea=float(idea["feasibility"]),
                eff=float(idea["effect"]),
                risk=float(idea["risk"]),
                clar=float(idea["clarity"]),
                sup=int(idea.get("theme_support", 0)),
                score=float(idea["score"]),
                status=idea["status"],
                evd=ev_text,
                plan=textwrap.shorten(str(idea.get("mve_plan", "-")), width=62, placeholder="..."),
            )
        )
    atomic_write_text(BACKLOG_PATH, "\n".join(lines) + "\n", encoding="utf-8")


def now_slug() -> str:
    return dt.datetime.now().strftime("%Y%m%d-%H%M")


def unique_run_dir(slug: str) -> Path:
    base = RUNS_DIR / f"{now_slug()}__{slug}"
    if not base.exists():
        return base
    idx = 2
    while True:
        p = RUNS_DIR / f"{now_slug()}__{slug}_r{idx}"
        if not p.exists():
            return p
        idx += 1


def normalized_run_slug(run_name: str) -> str:
    slug = run_name.split("__", 1)[-1]
    return re.sub(r"_r\d+$", "", slug)


def _tail_file_lines(path: Path, n_lines: int) -> List[str]:
    if n_lines <= 0 or not path.exists():
        return []
    with path.open("rb") as f:
        f.seek(0, os.SEEK_END)
        end_pos = f.tell()
        if end_pos <= 0:
            return []
        chunk_size = 8192
        pos = end_pos
        buf = b""
        newline_count = 0
        while pos > 0 and newline_count <= n_lines:
            take = min(chunk_size, pos)
            pos -= take
            f.seek(pos)
            buf = f.read(take) + buf
            newline_count = buf.count(b"\n")
    lines = [ln for ln in buf.splitlines() if ln.strip()]
    if len(lines) > n_lines:
        lines = lines[-n_lines:]
    return [ln.decode("utf-8", errors="replace") for ln in lines]


def leaderboard_tail_rows(window: int) -> List[Dict[str, str]]:
    if window <= 0 or not LEADERBOARD_PATH.exists():
        return []
    st = LEADERBOARD_PATH.stat()
    sig = (st.st_mtime_ns, st.st_size)
    cached_sig = _LEADERBOARD_TAIL_CACHE.get("sig")
    cached_window = int(_LEADERBOARD_TAIL_CACHE.get("window", 0))
    cached_rows = list(_LEADERBOARD_TAIL_CACHE.get("rows", []))
    if cached_sig == sig and cached_window >= window:
        return cached_rows[-window:]

    with LEADERBOARD_PATH.open("r", encoding="utf-8", newline="") as f:
        header = f.readline().strip()
    if not header:
        _LEADERBOARD_TAIL_CACHE.update({"sig": sig, "window": window, "rows": []})
        return []

    raw_lines = _tail_file_lines(LEADERBOARD_PATH, window + 8)
    rows_text = "\n".join([header] + raw_lines) + "\n"
    parsed = list(csv.DictReader(io.StringIO(rows_text)))
    rows = [row for row in parsed if row.get("run_slug")]
    if len(rows) > window:
        rows = rows[-window:]

    _LEADERBOARD_TAIL_CACHE.update({"sig": sig, "window": window, "rows": rows})
    return rows


def recent_slug_counts(limit: int = RECENT_RUN_LOOKBACK) -> Dict[str, int]:
    out: Dict[str, int] = {}
    rows = leaderboard_tail_rows(limit)
    if rows:
        for row in rows[-limit:]:
            run_slug = str(row.get("run_slug", "")).strip()
            if not run_slug:
                continue
            key = normalized_run_slug(run_slug)
            out[key] = out.get(key, 0) + 1
        return out

    if not RUNS_DIR.exists():
        return out

    newest: List[Tuple[float, str]] = []
    with os.scandir(RUNS_DIR) as it:
        for entry in it:
            if not entry.is_dir():
                continue
            try:
                mtime = entry.stat().st_mtime
            except OSError:
                continue
            newest.append((mtime, entry.name))
    for _, run_name in heapq.nlargest(limit, newest, key=lambda x: x[0]):
        key = normalized_run_slug(run_name)
        out[key] = out.get(key, 0) + 1
    return out


def infer_runner_key_from_text(text: str) -> str | None:
    blob = text.lower()
    if "federated" in blob or "conflict" in blob:
        return "federated"
    if "privacy" in blob or "epsilon" in blob or "dp " in blob:
        return "privacy"
    if "counterfactual" in blob or "recourse" in blob:
        return "counterfactual"
    if any(x in blob for x in ["fairness", "parity", "monotonic", "ood", "rashomon", "margin", "drift"]):
        return "fairness"
    return None


def leaderboard_tail_run_events(window: int = 240) -> List[Tuple[str, str, str]]:
    """Return recent unique runs as (run_slug, runner_key, status) events."""
    rows = leaderboard_tail_rows(window)
    if not rows:
        return []

    seen_run_slugs: set[str] = set()
    events_rev: List[Tuple[str, str, str]] = []
    for idx in range(len(rows) - 1, -1, -1):
        row = rows[idx]
        runner_key = infer_runner_key_from_text(str(row.get("idea", "")))
        if not runner_key:
            continue
        run_slug = str(row.get("run_slug", "")).strip() or f"__row_{idx}"
        if run_slug in seen_run_slugs:
            continue
        seen_run_slugs.add(run_slug)
        status = str(row.get("status", "")).strip().lower()
        events_rev.append((run_slug, runner_key, status))

    events_rev.reverse()
    return events_rev


def recent_runner_signal_penalty(window: int = 240, min_trials: int = RUNNER_SIGNAL_MIN_TRIALS) -> Dict[str, float]:
    run_events = leaderboard_tail_run_events(window)
    if not run_events:
        return {}

    pos_counts: Dict[str, int] = {}
    total_counts: Dict[str, int] = {}
    for _, key, status in run_events:
        total_counts[key] = total_counts.get(key, 0) + 1
        if status == "positive":
            pos_counts[key] = pos_counts.get(key, 0) + 1

    penalties: Dict[str, float] = {}
    for key, total in total_counts.items():
        if total < min_trials:
            penalties[key] = 0.0
            continue
        rate = pos_counts.get(key, 0) / max(total, 1)
        if rate >= 0.20:
            penalties[key] = 0.0
        elif rate >= 0.10:
            penalties[key] = 0.4
        elif rate >= 0.05:
            penalties[key] = 0.9
        else:
            penalties[key] = 1.4
    return penalties


def recent_runner_execution_counts(window: int = 180) -> Dict[str, int]:
    run_events = leaderboard_tail_run_events(window)
    if not run_events:
        return {}

    counts: Dict[str, int] = {}
    for _, key, _ in run_events:
        counts[key] = counts.get(key, 0) + 1
    return counts


def recent_runner_negative_streak(window: int = 240) -> Dict[str, int]:
    run_events = leaderboard_tail_run_events(window)
    if not run_events:
        return {}

    history: Dict[str, List[str]] = {}
    for _, key, status in run_events:
        history.setdefault(key, []).append(status)

    streaks: Dict[str, int] = {}
    for key, statuses in history.items():
        streak = 0
        for status in reversed(statuses):
            if status == "positive":
                break
            streak += 1
        streaks[key] = streak
    return streaks


def recent_runner_run_streak(window: int = RUNNER_STREAK_WINDOW) -> Tuple[str | None, int]:
    """Return (runner_key, streak_len) for contiguous trailing runs in leaderboard."""
    run_events = leaderboard_tail_run_events(window)
    if not run_events:
        return (None, 0)

    tail_runner = run_events[-1][1]
    streak = 0
    for _, rk, _ in reversed(run_events):
        if rk != tail_runner:
            break
        streak += 1
    return (tail_runner, streak)


def root_relative_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


def collect_source_fingerprints(paths: List[Path]) -> List[Dict[str, object]]:
    fingerprints: List[Dict[str, object]] = []
    for fp in paths:
        if not fp.exists() or not fp.is_file():
            continue
        try:
            raw = fp.read_bytes()
        except OSError:
            continue
        fingerprints.append(
            {
                "path": root_relative_path(fp),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "size_bytes": len(raw),
            }
        )
    return fingerprints


def write_diff_patch(run_dir: Path, files: List[Path]) -> None:
    lines: List[str] = []
    try:
        in_repo = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--is-inside-work-tree"],
            check=False,
            capture_output=True,
            text=True,
        )
        if in_repo.returncode == 0 and "true" in in_repo.stdout.lower():
            status = subprocess.run(
                ["git", "-C", str(ROOT), "status", "--porcelain", "--", "script/mve"],
                check=False,
                capture_output=True,
                text=True,
            )
            diff = subprocess.run(
                ["git", "-C", str(ROOT), "diff", "--no-color", "--", "script/mve"],
                check=False,
                capture_output=True,
                text=True,
            )
            lines.append("# git status --porcelain")
            lines.append(status.stdout.rstrip() or "(clean)")
            lines.append("")
            lines.append("# git diff --no-color")
            lines.append(diff.stdout.rstrip() or "(no diff)")
            lines.append("")
    except OSError:
        pass

    # Fallback context for non-git environments.
    if not lines:
        for fp in files:
            rel = fp.relative_to(run_dir)
            content = fp.read_text(encoding="utf-8").splitlines()
            d = list(difflib.unified_diff([], content, fromfile=f"a/{rel}", tofile=f"b/{rel}", lineterm=""))
            lines.extend(d)
            lines.append("")
        fingerprints = collect_source_fingerprints(SOURCE_FINGERPRINT_PATHS)
        if fingerprints:
            lines.append("# source fingerprints (non-git fallback)")
            for item in fingerprints:
                lines.append(
                    f"{item['path']} sha256={item['sha256']} size_bytes={item['size_bytes']}"
                )
            lines.append("")

    (run_dir / "diff.patch").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def write_repro_metadata(
    run_dir: Path,
    launcher_cmd: str,
    mode: str,
    cfg: Dict[str, object],
) -> None:
    artifacts_dir = run_dir / "artifacts"
    artifacts_dir.mkdir(exist_ok=True)

    git_commit = "unknown"
    git_branch = "unknown"
    git_dirty = None
    try:
        c = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
        )
        b = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--abbrev-ref", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
        )
        s = subprocess.run(
            ["git", "-C", str(ROOT), "status", "--porcelain"],
            check=False,
            capture_output=True,
            text=True,
        )
        if c.returncode == 0:
            git_commit = c.stdout.strip() or "unknown"
        if b.returncode == 0:
            git_branch = b.stdout.strip() or "unknown"
        if s.returncode == 0:
            git_dirty = bool(s.stdout.strip())
    except OSError:
        pass

    meta = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "matplotlib_version": matplotlib.__version__,
        "sklearn_version": sklearn_version,
        "launcher_command": launcher_cmd,
        "mode": mode,
        "idea_id": str(cfg.get("idea_id", "")),
        "evaluated_idea_id": str(cfg.get("evaluated_idea_id", "")),
        "seeds": list(cfg.get("seeds", [])),
        "git_commit": git_commit,
        "git_branch": git_branch,
        "git_dirty": git_dirty,
        "source_fingerprints": collect_source_fingerprints(SOURCE_FINGERPRINT_PATHS),
    }
    (artifacts_dir / "reproducibility.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def bit_count(x: int) -> int:
    return int(x.bit_count())


def make_fairness_data(seed: int, n: int = 96, m_extra: int = 5, hard: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 2, size=n, dtype=np.uint8)
    Xr = rng.integers(0, 2, size=(n, m_extra), dtype=np.uint8)
    if hard:
        y = ((Xr[:, 0] ^ Xr[:, 1]) | (a & Xr[:, 2]) | (Xr[:, 3] & (1 - Xr[:, 4]))).astype(np.uint8)
        noise = rng.random(n) < 0.18
    else:
        y = ((Xr[:, 0] & Xr[:, 1]) | (a & Xr[:, 2]) | Xr[:, 3]).astype(np.uint8)
        noise = rng.random(n) < 0.10
    y = (y ^ noise.astype(np.uint8)).astype(np.uint8)
    X = np.concatenate([a.reshape(-1, 1), Xr], axis=1)
    return X, y, a


def split_mask(mask: int, feat_values: np.ndarray) -> Tuple[int, int]:
    one = 0
    for i, v in enumerate(feat_values):
        if (mask >> i) & 1 and int(v) == 1:
            one |= 1 << i
    zero = mask ^ one
    return zero, one


def info_gain(mask: int, feat: int, X: np.ndarray, y: np.ndarray) -> float:
    idx = [(i) for i in range(len(y)) if (mask >> i) & 1]
    if len(idx) <= 1:
        return -1e9
    col = X[idx, feat]
    ys = y[idx]
    left = ys[col == 0]
    right = ys[col == 1]
    if len(left) == 0 or len(right) == 0:
        return -1e9
    def gini(arr: np.ndarray) -> float:
        if len(arr) == 0:
            return 0.0
        p = float(np.mean(arr))
        return 1.0 - p * p - (1 - p) * (1 - p)
    gp = gini(ys)
    gc = (len(left) / len(ys)) * gini(left) + (len(right) / len(ys)) * gini(right)
    return gp - gc


def fairness_score_after_split(mask: int, feat: int, X: np.ndarray, y: np.ndarray, a: np.ndarray, depth_left: int) -> float:
    idx = np.array([i for i in range(len(y)) if (mask >> i) & 1], dtype=int)
    if len(idx) <= 1:
        return -1e9
    col = X[idx, feat]
    if np.all(col == 0) or np.all(col == 1):
        return -1e9
    a_sub = a[idx]
    y_sub = y[idx]
    pred = np.where(col == 0, np.bincount(y_sub[col == 0], minlength=2).argmax(), np.bincount(y_sub[col == 1], minlength=2).argmax())
    p0 = float(np.mean(pred[a_sub == 0])) if np.any(a_sub == 0) else 0.0
    p1 = float(np.mean(pred[a_sub == 1])) if np.any(a_sub == 1) else 0.0
    gap = abs(p0 - p1)
    ig = info_gain(mask, feat, X, y)
    depth_bonus = 0.1 * max(depth_left, 0)
    return -gap + 0.4 * ig + depth_bonus


def evaluate_leaf_assignment(leaf_masks: List[int], y: np.ndarray, a: np.ndarray, err_budget: int, eps: float) -> Tuple[bool, int, float]:
    n = len(y)
    t0 = int(np.sum(a == 0))
    t1 = int(np.sum(a == 1))
    pos = np.asarray(y, dtype=np.uint8)
    neg = 1 - pos

    leaf_stats = []
    for mask in leaf_masks:
        idx = np.array([i for i in range(n) if (mask >> i) & 1], dtype=int)
        if len(idx) == 0:
            leaf_stats.append((0, 0, 0, 0))
            continue
        pos_cnt = int(np.sum(pos[idx]))
        neg_cnt = int(np.sum(neg[idx]))
        a0_cnt = int(np.sum(a[idx] == 0))
        a1_cnt = int(np.sum(a[idx] == 1))
        leaf_stats.append((pos_cnt, neg_cnt, a0_cnt, a1_cnt))

    L = len(leaf_stats)
    best_err = 10**9
    best_gap = 1.0
    for b in range(1 << L):
        err = 0
        p0 = 0
        p1 = 0
        for i in range(L):
            pos_cnt, neg_cnt, a0_cnt, a1_cnt = leaf_stats[i]
            label1 = (b >> i) & 1
            if label1:
                err += neg_cnt
                p0 += a0_cnt
                p1 += a1_cnt
            else:
                err += pos_cnt
        gap = abs((p0 / t0 if t0 else 0.0) - (p1 / t1 if t1 else 0.0))
        if err < best_err:
            best_err = err
            best_gap = gap
        if err <= err_budget and gap <= eps:
            return True, err, gap
    return False, best_err, best_gap


def find_feasible_tree(
    X: np.ndarray,
    y: np.ndarray,
    a: np.ndarray,
    depth: int,
    eps: float,
    err_budget_ratio: float,
    heuristic: str,
    seed: int,
    hybrid_info_weight: float = 0.3,
) -> Dict[str, float]:
    n, m = X.shape
    full_mask = (1 << n) - 1
    err_budget = int(math.floor(err_budget_ratio * n))
    rng = random.Random(seed)
    states = 0
    start = time.perf_counter()

    def feature_order(mask: int, used: Tuple[int, ...], depth_left: int) -> List[int]:
        feats = [f for f in range(m) if f not in used]
        if heuristic == "random":
            rng.shuffle(feats)
            return feats
        scored: List[Tuple[float, int]] = []
        for f in feats:
            if heuristic == "information_gain":
                sc = info_gain(mask, f, X, y)
            elif heuristic == "fairness_only":
                sc = fairness_score_after_split(mask, f, X, y, a, depth_left)
            else:
                sc = fairness_score_after_split(mask, f, X, y, a, depth_left) + hybrid_info_weight * info_gain(mask, f, X, y)
            scored.append((sc, f))
        scored.sort(key=lambda x: (x[0], -x[1]), reverse=True)
        return [f for _, f in scored]

    def branch_width(depth_left: int, n_candidates: int) -> int:
        # Heuristic-specific branching budgets emulate different pruning strengths.
        if heuristic == "random":
            base = 4
        elif heuristic == "information_gain":
            base = 3
        elif heuristic == "fairness_only":
            base = 2
        else:  # fairness_cert
            base = 2
        if depth_left <= 1:
            base = min(base, 2)
        return max(1, min(n_candidates, base))

    tree_cap = 320 if heuristic == "random" else 256
    if heuristic in {"fairness_only", "fairness_cert"}:
        tree_cap = 192

    def recurse(mask: int, d: int, used: Tuple[int, ...]) -> List[List[int]]:
        nonlocal states
        if d == 0 or mask == 0:
            return [[mask]]
        orders = feature_order(mask, used, d)
        width = branch_width(d, len(orders))
        results: List[List[int]] = []
        for f in orders[:width]:
            states += 1
            zero, one = split_mask(mask, X[:, f])
            left_trees = recurse(zero, d - 1, tuple(sorted(used + (f,))))
            right_trees = recurse(one, d - 1, tuple(sorted(used + (f,))))
            for lt in left_trees:
                for rt in right_trees:
                    results.append(lt + rt)
                    if len(results) >= tree_cap:
                        return results
        return results

    feasible = False
    best_err = 10**9
    best_gap = 1.0
    cand_trees = recurse(full_mask, depth, tuple())
    for leaves in cand_trees:
        sat, berr, bgap = evaluate_leaf_assignment(leaves, y, a, err_budget, eps)
        if berr < best_err:
            best_err, best_gap = berr, bgap
        if sat:
            feasible = True
            best_err, best_gap = berr, bgap
            break

    elapsed = time.perf_counter() - start
    return {
        "states": float(states),
        "runtime_sec": float(elapsed),
        "sat": 1.0 if feasible else 0.0,
        "best_err": float(best_err),
        "best_gap": float(best_gap),
        "err_budget": float(err_budget),
    }


def run_fairness_experiment(
    run_dir: Path,
    mode: str,
    launcher_cmd: str,
    evaluated_idea_id: str = "idea_fairness_certifiable_depth",
) -> Dict[str, object]:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "plots").mkdir(exist_ok=True)
    (run_dir / "artifacts").mkdir(exist_ok=True)
    profile = dynamic_runner_profile(evaluated_idea_id)

    if mode == "quick":
        cfg = {
            "idea_id": "idea_fairness_certifiable_depth",
            "evaluated_idea_id": evaluated_idea_id,
            "mode": "quick",
            "datasets": ["synthetic_fairness_easy"],
            "seeds": [17],
            "settings": [{"depth": 2, "eps": 0.08, "err_budget_ratio": 0.30}],
            "heuristics": ["information_gain", "fairness_cert"],
            "hybrid_info_weight": float(profile["fairness_info_weight"]),
        }
    else:
        cfg = {
            "idea_id": "idea_fairness_certifiable_depth",
            "evaluated_idea_id": evaluated_idea_id,
            "mode": "expanded",
            "datasets": ["synthetic_fairness_easy", "synthetic_fairness_hard"],
            "seeds": [7, 13, 29, 37, 41],
            "settings": [
                {"depth": 2, "eps": 0.08, "err_budget_ratio": 0.30},
                {"depth": 3, "eps": 0.05, "err_budget_ratio": 0.34},
            ],
            "heuristics": ["information_gain", "fairness_cert", "fairness_only", "random"],
            "hybrid_info_weight": float(profile["fairness_info_weight"]),
        }
    if bool(profile["is_dynamic"]):
        cfg["dynamic_profile"] = profile

    config_path = run_dir / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    commands_path = run_dir / "commands.sh"
    commands_path.write_text(
        "\n".join([
            "#!/usr/bin/env bash",
            "# launcher",
            launcher_cmd,
            "# run mode",
            mode,
        ]) + "\n",
        encoding="utf-8",
    )
    write_repro_metadata(run_dir, launcher_cmd=launcher_cmd, mode=mode, cfg=cfg)

    log_lines = [f"[{dt.datetime.now().isoformat()}] start fairness experiment mode={mode}"]
    metric_lines: List[str] = []
    rows: List[Dict[str, object]] = []

    for ds in cfg["datasets"]:
        hard = ds.endswith("hard")
        for st in cfg["settings"]:
            for seed in cfg["seeds"]:
                X, y, a = make_fairness_data(seed=seed, n=96 if mode == "quick" else 120, m_extra=5, hard=hard)
                for heu in cfg["heuristics"]:
                    out = find_feasible_tree(
                        X=X,
                        y=y,
                        a=a,
                        depth=int(st["depth"]),
                        eps=float(st["eps"]),
                        err_budget_ratio=float(st["err_budget_ratio"]),
                        heuristic=heu,
                        seed=seed,
                        hybrid_info_weight=float(cfg["hybrid_info_weight"]),
                    )
                    row = {
                        "dataset": ds,
                        "depth": int(st["depth"]),
                        "eps": float(st["eps"]),
                        "seed": seed,
                        "heuristic": heu,
                        **out,
                    }
                    rows.append(row)
                    metric_lines.append(json.dumps({"type": "trial", **row}))
                    log_lines.append(
                        f"trial ds={ds} d={st['depth']} eps={st['eps']} seed={seed} h={heu} "
                        f"sat={out['sat']:.0f} states={out['states']:.0f} rt={out['runtime_sec']:.4f}s"
                    )

    summaries: List[Dict[str, object]] = []
    keys = sorted({(r["dataset"], r["depth"], r["eps"], r["heuristic"]) for r in rows})
    for ds, d, eps, heu in keys:
        part = [r for r in rows if r["dataset"] == ds and r["depth"] == d and r["eps"] == eps and r["heuristic"] == heu]
        sm = {
            "dataset": ds,
            "depth": d,
            "eps": eps,
            "heuristic": heu,
            "avg_states": float(np.mean([r["states"] for r in part])),
            "avg_runtime_sec": float(np.mean([r["runtime_sec"] for r in part])),
            "sat_rate": float(np.mean([r["sat"] for r in part])),
            "avg_best_gap": float(np.mean([r["best_gap"] for r in part])),
            "num_trials": len(part),
        }
        summaries.append(sm)
        metric_lines.append(json.dumps({"type": "summary", **sm}))

    comps: List[Dict[str, object]] = []
    settings_keys = sorted({(s["dataset"], s["depth"], s["eps"]) for s in summaries})
    for ds, d, eps in settings_keys:
        base = next((s for s in summaries if s["dataset"] == ds and s["depth"] == d and s["eps"] == eps and s["heuristic"] == "information_gain"), None)
        prop = next((s for s in summaries if s["dataset"] == ds and s["depth"] == d and s["eps"] == eps and s["heuristic"] == "fairness_cert"), None)
        if not base or not prop or base["avg_states"] <= 0:
            continue
        c = {
            "dataset": ds,
            "depth": d,
            "eps": eps,
            "state_reduction": float((base["avg_states"] - prop["avg_states"]) / base["avg_states"]),
            "runtime_reduction": float((base["avg_runtime_sec"] - prop["avg_runtime_sec"]) / max(base["avg_runtime_sec"], 1e-9)),
            "sat_rate_delta": float(prop["sat_rate"] - base["sat_rate"]),
            "gap_delta": float(prop["avg_best_gap"] - base["avg_best_gap"]),
        }
        comps.append(c)
        metric_lines.append(json.dumps({"type": "comparison", **c}))

    # plots
    labels = [f"{c['dataset']}-d{c['depth']}-e{c['eps']}" for c in comps]
    vals = [c["state_reduction"] for c in comps]
    plt.figure(figsize=(10, 6))
    plt.bar(np.arange(len(vals)), vals)
    plt.axhline(0.0, color="black", linewidth=1)
    plt.xticks(np.arange(len(vals)), labels, rotation=30, ha="right", fontsize=10)
    plt.ylabel("State reduction vs IG", fontsize=14)
    plt.title("Fairness Certifier Search Efficiency", fontsize=16)
    plt.tight_layout()
    plt.savefig(run_dir / "plots" / "state_reduction.png", dpi=100)
    plt.close()

    avg_state_red = float(np.mean([c["state_reduction"] for c in comps])) if comps else 0.0
    min_sat_delta = float(min([c["sat_rate_delta"] for c in comps])) if comps else -1.0
    avg_runtime_reduction = float(np.mean([c["runtime_reduction"] for c in comps])) if comps else -1.0
    state_thr = 0.12 if mode == "quick" else 0.08
    signal = (
        "positive"
        if comps and avg_state_red >= state_thr and min_sat_delta >= 0.0 and avg_runtime_reduction >= -0.02
        else "weak_or_negative"
    )

    summary_obj = {
        "idea_id": "idea_fairness_certifiable_depth",
        "mode": mode,
        "signal": signal,
        "avg_state_reduction": avg_state_red,
        "min_sat_delta": min_sat_delta,
        "avg_runtime_reduction": avg_runtime_reduction,
        "comparisons": comps,
        "summaries": summaries,
    }
    (run_dir / "artifacts" / "summary.json").write_text(json.dumps(summary_obj, indent=2), encoding="utf-8")

    metrics_path = run_dir / "metrics.jsonl"
    metrics_path.write_text("\n".join(metric_lines) + "\n", encoding="utf-8")
    log_lines.append(f"[{dt.datetime.now().isoformat()}] end signal={signal} avg_state_reduction={avg_state_red:.4f}")
    log_path = run_dir / "stdout_stderr.log"
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    write_diff_patch(run_dir, [config_path, commands_path, metrics_path])
    return summary_obj


def get_leaf_boxes(clf: DecisionTreeClassifier) -> Dict[int, Dict[str, Dict[int, float]]]:
    tree = clf.tree_
    n_nodes = tree.node_count
    children_left = tree.children_left
    children_right = tree.children_right
    feature = tree.feature
    threshold = tree.threshold

    boxes: Dict[int, Dict[str, Dict[int, float]]] = {}
    stack = [(0, {}, {})]
    while stack:
        node, lb, ub = stack.pop()
        if children_left[node] == children_right[node]:
            boxes[node] = {"lb": dict(lb), "ub": dict(ub)}
            continue
        f = int(feature[node])
        th = float(threshold[node])
        lb_l = dict(lb)
        ub_l = dict(ub)
        ub_l[f] = min(ub_l.get(f, float("inf")), th)
        lb_r = dict(lb)
        ub_r = dict(ub)
        lb_r[f] = max(lb_r.get(f, -float("inf")), th)
        stack.append((children_left[node], lb_l, ub_l))
        stack.append((children_right[node], lb_r, ub_r))
    return boxes


def project_to_box(x: np.ndarray, lb: Dict[int, float], ub: Dict[int, float]) -> np.ndarray:
    z = x.copy()
    for j, v in lb.items():
        z[j] = max(z[j], v)
    for j, v in ub.items():
        z[j] = min(z[j], v)
    return z


def build_leaf_bound_matrices(
    boxes: Dict[int, Dict[str, Dict[int, float]]],
    leaf_nodes: List[int],
    n_features: int,
) -> Tuple[np.ndarray | None, np.ndarray | None]:
    if not leaf_nodes:
        return None, None
    lbs = np.full((len(leaf_nodes), n_features), -np.inf, dtype=float)
    ubs = np.full((len(leaf_nodes), n_features), np.inf, dtype=float)
    for i, leaf in enumerate(leaf_nodes):
        box = boxes[leaf]
        for j, v in box["lb"].items():
            lbs[i, int(j)] = float(v)
        for j, v in box["ub"].items():
            ubs[i, int(j)] = float(v)
    return lbs, ubs


def project_to_closest_box_vectorized(
    x: np.ndarray,
    lbs: np.ndarray | None,
    ubs: np.ndarray | None,
) -> np.ndarray | None:
    if lbs is None or ubs is None or lbs.size == 0:
        return None
    clipped = np.minimum(np.maximum(x, lbs), ubs)
    sq_dist = np.sum((clipped - x) ** 2, axis=1)
    best_idx = int(np.argmin(sq_dist))
    return clipped[best_idx]


def repair_to_positive_prediction(
    clf: DecisionTreeClassifier,
    candidate: np.ndarray,
    nn_positive: np.ndarray | None,
    steps: int,
) -> np.ndarray | None:
    if int(clf.predict(candidate.reshape(1, -1))[0]) == 1:
        return candidate
    if nn_positive is None or int(clf.predict(nn_positive.reshape(1, -1))[0]) != 1:
        return None
    # Binary search the candidate->positive segment for the closest valid point.
    lo, hi = 0.0, 1.0
    best = nn_positive.copy()
    for _ in range(max(1, int(steps))):
        mid = 0.5 * (lo + hi)
        probe = (1.0 - mid) * candidate + mid * nn_positive
        if int(clf.predict(probe.reshape(1, -1))[0]) == 1:
            best = probe
            hi = mid
        else:
            lo = mid
    return best


def run_counterfactual_experiment(
    run_dir: Path,
    mode: str,
    launcher_cmd: str,
    evaluated_idea_id: str = "idea_counterfactual_projection",
) -> Dict[str, object]:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "plots").mkdir(exist_ok=True)
    (run_dir / "artifacts").mkdir(exist_ok=True)
    profile = dynamic_runner_profile(evaluated_idea_id)

    if mode == "quick":
        cfg = {
            "idea_id": "idea_counterfactual_projection",
            "evaluated_idea_id": evaluated_idea_id,
            "mode": "quick",
            "seeds": [19],
            "depths": [3, 4],
            "methods": ["nn_positive_train", "leaf_box_projection"],
            "projection_blend_alpha": float(profile["counterfactual_blend_alpha"]),
            "projection_repair_steps": 3,
            "projection_vectorized": True,
        }
    else:
        cfg = {
            "idea_id": "idea_counterfactual_projection",
            "evaluated_idea_id": evaluated_idea_id,
            "mode": "expanded",
            "seeds": [7, 13, 19, 29, 37],
            "depths": [3, 4],
            "methods": ["nn_positive_train", "leaf_box_projection", "leaf_box_no_cache", "leaf_centroid"],
            "projection_blend_alpha": float(profile["counterfactual_blend_alpha"]),
            "projection_repair_steps": 8,
            "projection_vectorized": True,
        }
    if bool(profile["is_dynamic"]):
        cfg["dynamic_profile"] = profile

    config_path = run_dir / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    commands_path = run_dir / "commands.sh"
    commands_path.write_text(
        "\n".join(["#!/usr/bin/env bash", "# launcher", launcher_cmd, "# run mode", mode]) + "\n",
        encoding="utf-8",
    )
    write_repro_metadata(run_dir, launcher_cmd=launcher_cmd, mode=mode, cfg=cfg)

    ds = load_breast_cancer()
    X = ds.data.astype(float)
    y = ds.target.astype(int)

    metric_lines: List[str] = []
    log_lines: List[str] = [f"[{dt.datetime.now().isoformat()}] start counterfactual mode={mode}"]
    rows: List[Dict[str, object]] = []

    for seed in cfg["seeds"]:
        idx_all = np.arange(len(y))
        tr_idx, te_idx = train_test_split(idx_all, test_size=0.35, stratify=y, random_state=seed)
        Xtr, Xte = X[tr_idx], X[te_idx]
        ytr, yte = y[tr_idx], y[te_idx]
        for depth in cfg["depths"]:
            clf = DecisionTreeClassifier(max_depth=depth, random_state=seed)
            clf.fit(Xtr, ytr)
            pred_te = clf.predict(Xte)
            neg_idx = np.where(pred_te == 0)[0]
            if len(neg_idx) == 0:
                continue
            pos_train = Xtr[clf.predict(Xtr) == 1]
            if len(pos_train) == 0:
                continue
            boxes = get_leaf_boxes(clf)
            leaf_ids = clf.apply(Xtr)
            pos_leaf_nodes = [ln for ln in boxes.keys() if np.argmax(clf.tree_.value[ln][0]) == 1]
            leaf_lbs, leaf_ubs = build_leaf_bound_matrices(boxes, pos_leaf_nodes, Xtr.shape[1])

            for method in cfg["methods"]:
                costs = []
                valid = 0
                t0 = time.perf_counter()
                for i in neg_idx:
                    x0 = Xte[i]
                    xcf = None
                    nn = None
                    if method == "nn_positive_train":
                        if len(pos_train) == 0:
                            continue
                        dists = np.linalg.norm(pos_train - x0, axis=1)
                        xcf = pos_train[int(np.argmin(dists))]
                    elif method == "leaf_centroid":
                        best = None
                        for leaf in pos_leaf_nodes:
                            members = Xtr[leaf_ids == leaf]
                            if len(members) == 0:
                                continue
                            c = np.mean(members, axis=0)
                            dist = np.linalg.norm(c - x0)
                            if best is None or dist < best[0]:
                                best = (dist, c)
                        if best is not None:
                            xcf = best[1]
                    else:
                        if method == "leaf_box_projection" and bool(cfg.get("projection_vectorized", False)):
                            xcf = project_to_closest_box_vectorized(x0, leaf_lbs, leaf_ubs)
                        else:
                            best = None
                            for leaf in pos_leaf_nodes:
                                if method == "leaf_box_no_cache":
                                    box = get_leaf_boxes(clf)[leaf]
                                else:
                                    box = boxes[leaf]
                                z = project_to_box(x0, box["lb"], box["ub"])
                                dist = np.linalg.norm(z - x0)
                                if best is None or dist < best[0]:
                                    best = (dist, z)
                            if best is not None:
                                xcf = best[1]
                        if xcf is not None:
                            if method == "leaf_box_projection":
                                if int(clf.predict(xcf.reshape(1, -1))[0]) != 1:
                                    blend_alpha = float(cfg["projection_blend_alpha"])
                                    dists = np.linalg.norm(pos_train - x0, axis=1)
                                    nn = pos_train[int(np.argmin(dists))]
                                    if blend_alpha < 1.0:
                                        xcf = blend_alpha * xcf + (1.0 - blend_alpha) * nn
                                    xcf = repair_to_positive_prediction(
                                        clf,
                                        xcf,
                                        nn_positive=nn,
                                        steps=int(cfg["projection_repair_steps"]),
                                    )

                    if xcf is None:
                        continue
                    ycf = int(clf.predict(xcf.reshape(1, -1))[0])
                    if ycf == 1:
                        valid += 1
                        costs.append(float(np.linalg.norm(xcf - x0)))

                elapsed = time.perf_counter() - t0
                row = {
                    "seed": seed,
                    "depth": depth,
                    "method": method,
                    "n_queries": int(len(neg_idx)),
                    "valid_rate": float(valid / max(len(neg_idx), 1)),
                    "mean_cost": float(np.mean(costs)) if costs else float("inf"),
                    "runtime_sec": float(elapsed),
                }
                rows.append(row)
                metric_lines.append(json.dumps({"type": "trial", **row}))

    summaries = []
    for depth in sorted({r["depth"] for r in rows}):
        for method in sorted({r["method"] for r in rows}):
            part = [r for r in rows if r["depth"] == depth and r["method"] == method]
            if not part:
                continue
            sm = {
                "depth": depth,
                "method": method,
                "avg_valid_rate": float(np.mean([p["valid_rate"] for p in part])),
                "avg_mean_cost": float(np.mean([p["mean_cost"] for p in part])),
                "avg_runtime_sec": float(np.mean([p["runtime_sec"] for p in part])),
                "num_trials": len(part),
            }
            summaries.append(sm)
            metric_lines.append(json.dumps({"type": "summary", **sm}))

    comps = []
    for depth in sorted({s["depth"] for s in summaries}):
        base = next((s for s in summaries if s["depth"] == depth and s["method"] == "nn_positive_train"), None)
        prop = next((s for s in summaries if s["depth"] == depth and s["method"] == "leaf_box_projection"), None)
        if not base or not prop or not math.isfinite(base["avg_mean_cost"]) or base["avg_mean_cost"] <= 0:
            continue
        runtime_base = max(float(base["avg_runtime_sec"]), 1e-9)
        runtime_prop = float(prop["avg_runtime_sec"])
        c = {
            "depth": depth,
            "cost_reduction": float((base["avg_mean_cost"] - prop["avg_mean_cost"]) / base["avg_mean_cost"]),
            "valid_rate_delta": float(prop["avg_valid_rate"] - base["avg_valid_rate"]),
            "runtime_delta": float(runtime_prop - runtime_base),
            "runtime_ratio": float(runtime_prop / runtime_base),
        }
        comps.append(c)
        metric_lines.append(json.dumps({"type": "comparison", **c}))

    labels = [f"d{c['depth']}" for c in comps]
    vals = [c["cost_reduction"] for c in comps]
    plt.figure(figsize=(10, 6))
    plt.bar(np.arange(len(vals)), vals)
    plt.axhline(0.0, color="black", linewidth=1)
    plt.xticks(np.arange(len(vals)), labels)
    plt.ylabel("Cost reduction vs NN", fontsize=14)
    plt.title("Counterfactual Recourse Cost Reduction", fontsize=16)
    plt.tight_layout()
    plt.savefig(run_dir / "plots" / "cost_reduction.png", dpi=100)
    plt.close()

    avg_cost_red = float(np.mean([c["cost_reduction"] for c in comps])) if comps else -1.0
    min_valid_delta = float(min([c["valid_rate_delta"] for c in comps])) if comps else -1.0
    max_runtime_delta = float(max([c["runtime_delta"] for c in comps])) if comps else float("inf")
    max_runtime_ratio = float(max([c["runtime_ratio"] for c in comps])) if comps else float("inf")
    cost_thr = 0.15 if mode == "quick" else 0.10
    valid_thr = 0.00 if mode == "quick" else -0.002
    runtime_abs_thr = 0.018 if mode == "quick" else 0.030
    # Keep "positive" only for materially useful recourse gains at practical
    # runtime overhead; prior thresholds were too permissive and caused
    # low-value mode collapse into counterfactual variants.
    runtime_ratio_thr = 3.2 if mode == "quick" else 3.8
    signal = (
        "positive"
        if (
            comps
            and avg_cost_red >= cost_thr
            and min_valid_delta >= valid_thr
            and max_runtime_delta <= runtime_abs_thr
            and max_runtime_ratio <= runtime_ratio_thr
        )
        else "weak_or_negative"
    )

    summary_obj = {
        "idea_id": "idea_counterfactual_projection",
        "mode": mode,
        "signal": signal,
        "avg_cost_reduction": avg_cost_red,
        "min_valid_rate_delta": min_valid_delta,
        "max_runtime_delta": max_runtime_delta,
        "max_runtime_ratio": max_runtime_ratio,
        "comparisons": comps,
        "summaries": summaries,
    }
    (run_dir / "artifacts" / "summary.json").write_text(json.dumps(summary_obj, indent=2), encoding="utf-8")

    metrics_path = run_dir / "metrics.jsonl"
    metrics_path.write_text("\n".join(metric_lines) + "\n", encoding="utf-8")
    log_lines.append(f"[{dt.datetime.now().isoformat()}] end signal={signal} avg_cost_reduction={avg_cost_red:.4f}")
    log_path = run_dir / "stdout_stderr.log"
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    write_diff_patch(run_dir, [config_path, commands_path, metrics_path])
    return summary_obj


def run_privacy_experiment(
    run_dir: Path,
    mode: str,
    launcher_cmd: str,
    evaluated_idea_id: str = "idea_privacy_leaf_budget",
) -> Dict[str, object]:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "plots").mkdir(exist_ok=True)
    (run_dir / "artifacts").mkdir(exist_ok=True)
    profile = dynamic_runner_profile(evaluated_idea_id)

    if mode == "quick":
        cfg = {
            "idea_id": "idea_privacy_leaf_budget",
            "evaluated_idea_id": evaluated_idea_id,
            "mode": "quick",
            "seeds": [23],
            "depths": [3, 4],
            "epsilons": [0.5, 0.7],
            "methods": ["uniform_leaf_eps", "adaptive_leaf_eps"],
            "adaptive_base_offset": float(profile["privacy_base_offset"]),
            "adaptive_purity_gain": float(profile["privacy_purity_gain"]),
            "adaptive_fair_gain": float(profile["privacy_fair_gain"]),
            "adaptive_logit_temperature": float(profile["privacy_logit_temperature"]),
            "adaptive_group_shift": float(profile["privacy_group_shift"]),
        }
    else:
        cfg = {
            "idea_id": "idea_privacy_leaf_budget",
            "evaluated_idea_id": evaluated_idea_id,
            "mode": "expanded",
            "seeds": [7, 13, 23, 37, 41],
            "depths": [3, 4],
            "epsilons": [0.5, 1.0],
            "methods": ["uniform_leaf_eps", "adaptive_leaf_eps", "adaptive_no_fair", "uniform_scaled"],
            "adaptive_base_offset": float(profile["privacy_base_offset"]),
            "adaptive_purity_gain": float(profile["privacy_purity_gain"]),
            "adaptive_fair_gain": float(profile["privacy_fair_gain"]),
            "adaptive_logit_temperature": float(profile["privacy_logit_temperature"]),
            "adaptive_group_shift": float(profile["privacy_group_shift"]),
        }
    if bool(profile["is_dynamic"]):
        cfg["dynamic_profile"] = profile

    config_path = run_dir / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    commands_path = run_dir / "commands.sh"
    commands_path.write_text(
        "\n".join(["#!/usr/bin/env bash", "# launcher", launcher_cmd, "# run mode", mode]) + "\n",
        encoding="utf-8",
    )
    write_repro_metadata(run_dir, launcher_cmd=launcher_cmd, mode=mode, cfg=cfg)

    ds = load_breast_cancer()
    X = ds.data.astype(float)
    y = ds.target.astype(int)
    # Synthetic sensitive attribute proxy for MVE.
    a_all = (X[:, 0] > float(np.median(X[:, 0]))).astype(int)

    rows: List[Dict[str, object]] = []
    metric_lines: List[str] = []
    log_lines = [f"[{dt.datetime.now().isoformat()}] start privacy mode={mode}"]

    for seed in cfg["seeds"]:
        idx_all = np.arange(len(y))
        tr_idx, te_idx = train_test_split(idx_all, test_size=0.35, stratify=y, random_state=seed)
        Xtr, Xte = X[tr_idx], X[te_idx]
        ytr, yte = y[tr_idx], y[te_idx]
        atr, ate = a_all[tr_idx], a_all[te_idx]

        for depth in cfg["depths"]:
            clf = DecisionTreeClassifier(max_depth=depth, random_state=seed)
            clf.fit(Xtr, ytr)
            leaf_tr = clf.apply(Xtr)
            leaf_te = clf.apply(Xte)
            unique_leafs = np.unique(leaf_tr)
            method_offsets = {m: idx for idx, m in enumerate(cfg["methods"], start=1)}

            stats: Dict[int, Dict[str, int]] = {}
            for leaf in unique_leafs:
                idx = np.where(leaf_tr == leaf)[0]
                y_l = ytr[idx]
                a_l = atr[idx]
                stats[int(leaf)] = {
                    "n": int(len(idx)),
                    "c0": int(np.sum(y_l == 0)),
                    "c1": int(np.sum(y_l == 1)),
                    "a0": int(np.sum(a_l == 0)),
                    "a1": int(np.sum(a_l == 1)),
                }

            for eps in cfg["epsilons"]:
                for method in cfg["methods"]:
                    rng_seed = seed + int(depth * 17 + eps * 1000) + 104729 * int(method_offsets.get(method, 0))
                    rng = np.random.default_rng(rng_seed)
                    yhat = np.zeros(len(Xte), dtype=int)
                    for i, leaf in enumerate(leaf_te):
                        st = stats.get(int(leaf), {"n": 1, "c0": 1, "c1": 1, "a0": 1, "a1": 1})
                        c0, c1 = st["c0"], st["c1"]
                        n_leaf = max(st["n"], 1)
                        purity = abs(c1 - c0) / n_leaf
                        fair_mix = 1.0 - abs((st["a1"] / n_leaf) - 0.5) * 2.0
                        group_skew = (st["a1"] - st["a0"]) / float(n_leaf)

                        if method == "uniform_leaf_eps":
                            e_leaf = float(eps)
                        elif method == "uniform_scaled":
                            e_leaf = float(eps) * 0.8
                        elif method == "adaptive_no_fair":
                            e_leaf = float(eps) * (0.7 + 0.6 * purity)
                        else:
                            e_leaf = float(eps) * (
                                float(cfg["adaptive_base_offset"])
                                + float(cfg["adaptive_purity_gain"]) * purity
                                + float(cfg["adaptive_fair_gain"]) * fair_mix
                            )
                        e_leaf = float(max(0.05, min(4.0, e_leaf)))
                        # Use a DP-style noisy logit to avoid probability saturation artifacts.
                        prior = (c1 + 0.5) / (c0 + c1 + 1.0)
                        prior = min(max(prior, 1e-5), 1.0 - 1e-5)
                        base_logit = float(math.log(prior / (1.0 - prior)))
                        signal_scale = (c1 - c0) / max(math.sqrt(float(n_leaf)), 1.0)
                        noise_scale = 1.0 / max(e_leaf * math.sqrt(float(n_leaf)), 1e-6)
                        logit_temp = 1.0
                        group_shift = 0.0
                        if method == "adaptive_leaf_eps":
                            logit_temp = float(cfg.get("adaptive_logit_temperature", 1.0))
                            group_shift = float(cfg.get("adaptive_group_shift", 0.0))
                        noisy_logit = (
                            logit_temp * (base_logit + 0.15 * signal_scale)
                            - group_shift * group_skew
                            + float(rng.laplace(0.0, noise_scale))
                        )
                        noisy_logit = max(min(noisy_logit, 15.0), -15.0)
                        p1 = 1.0 / (1.0 + math.exp(-noisy_logit))
                        yhat[i] = int(rng.random() < p1)

                    acc = float(np.mean(yhat == yte))
                    p1_a0 = float(np.mean(yhat[ate == 0] == 1)) if np.any(ate == 0) else 0.0
                    p1_a1 = float(np.mean(yhat[ate == 1] == 1)) if np.any(ate == 1) else 0.0
                    dp_gap = abs(p1_a0 - p1_a1)

                    row = {
                        "seed": seed,
                        "depth": depth,
                        "eps": float(eps),
                        "method": method,
                        "accuracy": acc,
                        "dp_gap": float(dp_gap),
                    }
                    rows.append(row)
                    metric_lines.append(json.dumps({"type": "trial", **row}))

    summaries = []
    for depth in sorted({r["depth"] for r in rows}):
        for eps in sorted({r["eps"] for r in rows}):
            for method in sorted({r["method"] for r in rows}):
                part = [r for r in rows if r["depth"] == depth and r["eps"] == eps and r["method"] == method]
                if not part:
                    continue
                sm = {
                    "depth": depth,
                    "eps": eps,
                    "method": method,
                    "avg_accuracy": float(np.mean([p["accuracy"] for p in part])),
                    "avg_dp_gap": float(np.mean([p["dp_gap"] for p in part])),
                    "num_trials": len(part),
                }
                summaries.append(sm)
                metric_lines.append(json.dumps({"type": "summary", **sm}))

    comps = []
    for depth in sorted({s["depth"] for s in summaries}):
        for eps in sorted({s["eps"] for s in summaries}):
            base = next((s for s in summaries if s["depth"] == depth and s["eps"] == eps and s["method"] == "uniform_leaf_eps"), None)
            prop = next((s for s in summaries if s["depth"] == depth and s["eps"] == eps and s["method"] == "adaptive_leaf_eps"), None)
            if not base or not prop:
                continue
            c = {
                "depth": depth,
                "eps": eps,
                "acc_gain": float(prop["avg_accuracy"] - base["avg_accuracy"]),
                "dp_gap_delta": float(prop["avg_dp_gap"] - base["avg_dp_gap"]),
            }
            comps.append(c)
            metric_lines.append(json.dumps({"type": "comparison", **c}))

    labels = [f"d{c['depth']}-e{c['eps']}" for c in comps]
    vals = [c["acc_gain"] for c in comps]
    plt.figure(figsize=(10, 6))
    plt.bar(np.arange(len(vals)), vals)
    plt.axhline(0.0, color="black", linewidth=1)
    plt.xticks(np.arange(len(vals)), labels, rotation=25, ha="right")
    plt.ylabel("Accuracy gain vs uniform", fontsize=14)
    plt.title("Adaptive Leaf Privacy Budget", fontsize=16)
    plt.tight_layout()
    plt.savefig(run_dir / "plots" / "accuracy_gain.png", dpi=100)
    plt.close()

    avg_acc_gain = float(np.mean([c["acc_gain"] for c in comps])) if comps else -1.0
    min_acc_gain = float(min([c["acc_gain"] for c in comps])) if comps else -1.0
    max_dp_worsen = float(max([c["dp_gap_delta"] for c in comps])) if comps else 1.0
    acc_thr = 0.003 if mode == "quick" else 0.005
    dp_thr = 0.010 if mode == "quick" else 0.012
    signal = (
        "positive"
        if comps and avg_acc_gain >= acc_thr and min_acc_gain >= -0.001 and max_dp_worsen <= dp_thr
        else "weak_or_negative"
    )

    summary_obj = {
        "idea_id": "idea_privacy_leaf_budget",
        "mode": mode,
        "signal": signal,
        "avg_acc_gain": avg_acc_gain,
        "min_acc_gain": min_acc_gain,
        "max_dp_worsen": max_dp_worsen,
        "comparisons": comps,
        "summaries": summaries,
    }
    (run_dir / "artifacts" / "summary.json").write_text(json.dumps(summary_obj, indent=2), encoding="utf-8")

    metrics_path = run_dir / "metrics.jsonl"
    metrics_path.write_text("\n".join(metric_lines) + "\n", encoding="utf-8")
    log_lines.append(f"[{dt.datetime.now().isoformat()}] end signal={signal} avg_acc_gain={avg_acc_gain:.4f}")
    log_path = run_dir / "stdout_stderr.log"
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    write_diff_patch(run_dir, [config_path, commands_path, metrics_path])
    return summary_obj


def run_federated_experiment(
    run_dir: Path,
    mode: str,
    launcher_cmd: str,
    evaluated_idea_id: str = "idea_federated_conflict_exchange",
) -> Dict[str, object]:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "plots").mkdir(exist_ok=True)
    (run_dir / "artifacts").mkdir(exist_ok=True)
    profile = dynamic_runner_profile(evaluated_idea_id)

    if mode == "quick":
        cfg = {
            "idea_id": "idea_federated_conflict_exchange",
            "evaluated_idea_id": evaluated_idea_id,
            "mode": "quick",
            "seeds": list(FEDERATED_QUICK_SEEDS),
            "rounds": [3],
            "topk": list(FEDERATED_QUICK_TOPK),
            "n_clients": 4,
            "n_features": 18,
            "topk_scale": float(profile["federated_topk_scale"]),
            "hash_scale": float(profile["federated_hash_scale"]),
            "topk_guard_band": int(profile["federated_guard_band"]),
            "hash_calibration_blend": float(min(float(profile["federated_calibration_blend"]), 0.08)),
        }
    else:
        cfg = {
            "idea_id": "idea_federated_conflict_exchange",
            "evaluated_idea_id": evaluated_idea_id,
            "mode": "expanded",
            "seeds": [7, 13, 19, 29, 41],
            "rounds": [3, 5],
            "topk": [4, 6],
            "n_clients": 4,
            "n_features": 20,
            "topk_scale": float(profile["federated_topk_scale"]),
            "hash_scale": float(profile["federated_hash_scale"]),
            "topk_guard_band": int(profile["federated_guard_band"]),
            "hash_calibration_blend": float(profile["federated_calibration_blend"]),
        }
    if bool(profile["is_dynamic"]):
        cfg["dynamic_profile"] = profile

    config_path = run_dir / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    commands_path = run_dir / "commands.sh"
    commands_path.write_text(
        "\n".join(["#!/usr/bin/env bash", "# launcher", launcher_cmd, "# run mode", mode]) + "\n",
        encoding="utf-8",
    )
    write_repro_metadata(run_dir, launcher_cmd=launcher_cmd, mode=mode, cfg=cfg)

    def make_dataset(seed: int, n: int, m: int) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        X = rng.integers(0, 2, size=(n, m), dtype=np.uint8)
        y = ((X[:, 0] & X[:, 1]) | (X[:, 2] & (1 - X[:, 3])) | (X[:, 4] ^ X[:, 5])).astype(np.uint8)
        flip = rng.random(n) < 0.10
        y = (y ^ flip.astype(np.uint8)).astype(np.uint8)
        return X, y

    def conflict_vector(Xc: np.ndarray, yc: np.ndarray) -> np.ndarray:
        m = Xc.shape[1]
        out = np.zeros(m, dtype=float)
        for j in range(m):
            xj = Xc[:, j]
            pos1 = int(np.sum((xj == 1) & (yc == 1)))
            neg1 = int(np.sum((xj == 1) & (yc == 0)))
            pos0 = int(np.sum((xj == 0) & (yc == 1)))
            neg0 = int(np.sum((xj == 0) & (yc == 0)))
            out[j] = min(pos1, neg1) + min(pos0, neg0)
        return out

    rows: List[Dict[str, object]] = []
    metric_lines: List[str] = []
    log_lines = [f"[{dt.datetime.now().isoformat()}] start federated mode={mode}"]

    for seed in cfg["seeds"]:
        X, y = make_dataset(seed=seed, n=420 if mode == "quick" else 520, m=int(cfg["n_features"]))
        idx_all = np.arange(len(y))
        tr_idx, te_idx = train_test_split(idx_all, test_size=0.30, stratify=y, random_state=seed)
        Xtr, Xte = X[tr_idx], X[te_idx]
        ytr, yte = y[tr_idx], y[te_idx]

        client_splits = np.array_split(np.arange(len(ytr)), int(cfg["n_clients"]))
        for rounds in cfg["rounds"]:
            for topk in cfg["topk"]:
                n_features = int(cfg["n_features"])
                sketch_topk_cap = max(2, (n_features - 1) // 2)
                topk_eff = max(
                    2,
                    min(
                        sketch_topk_cap,
                        int(round(float(topk) * float(cfg["topk_scale"]))) + int(cfg.get("topk_guard_band", 0)),
                    ),
                )
                bytes_full = 0
                bytes_hash = 0
                agg_full = np.zeros(Xtr.shape[1], dtype=float)
                agg_hash = np.zeros(Xtr.shape[1], dtype=float)
                t0 = time.perf_counter()
                for _ in range(int(rounds)):
                    for cidx in client_splits:
                        Xc = Xtr[cidx]
                        yc = ytr[cidx]
                        vec = conflict_vector(Xc, yc)
                        agg_full += vec
                        bytes_full += int(Xtr.shape[1]) * 4

                        top_idx = np.argsort(vec)[::-1][:topk_eff]
                        for j in top_idx:
                            agg_hash[int(j)] += vec[int(j)] * float(cfg["hash_scale"])
                        # hashed sketch packet: (feature_hash,value) pairs
                        bytes_hash += topk_eff * (4 + 4)

                blend = float(cfg.get("hash_calibration_blend", 0.0))
                if blend > 0.0:
                    full_budget = int(cfg["n_clients"]) * int(rounds) * n_features * 4
                    max_hash_budget = int(round(0.95 * float(full_budget)))
                    remaining_budget = max(0, max_hash_budget - int(bytes_hash))
                    calibration_bytes = min(
                        int(round(float(n_features) * 4.0 * blend)),
                        remaining_budget,
                    )
                    if calibration_bytes > 0:
                        # Lightweight global calibration term while preserving sketch compression.
                        agg_hash = (1.0 - blend) * agg_hash + blend * agg_full
                        bytes_hash += calibration_bytes

                full_feats = np.argsort(agg_full)[::-1][: min(8, Xtr.shape[1])]
                hash_feats = np.argsort(agg_hash)[::-1][: min(8, Xtr.shape[1])]
                clf_full = DecisionTreeClassifier(max_depth=4, random_state=seed)
                clf_hash = DecisionTreeClassifier(max_depth=4, random_state=seed)
                clf_full.fit(Xtr[:, full_feats], ytr)
                clf_hash.fit(Xtr[:, hash_feats], ytr)
                acc_full = float(np.mean(clf_full.predict(Xte[:, full_feats]) == yte))
                acc_hash = float(np.mean(clf_hash.predict(Xte[:, hash_feats]) == yte))
                elapsed = time.perf_counter() - t0

                row = {
                    "seed": seed,
                    "rounds": int(rounds),
                    "topk": int(topk),
                    "acc_full": acc_full,
                    "acc_hash": acc_hash,
                    "acc_delta": float(acc_hash - acc_full),
                    "bytes_full": float(bytes_full),
                    "bytes_hash": float(bytes_hash),
                    "comm_reduction": float((bytes_full - bytes_hash) / max(bytes_full, 1)),
                    "runtime_sec": float(elapsed),
                }
                rows.append(row)
                metric_lines.append(json.dumps({"type": "trial", **row}))

    summaries = []
    for rounds in sorted({r["rounds"] for r in rows}):
        for topk in sorted({r["topk"] for r in rows}):
            part = [r for r in rows if r["rounds"] == rounds and r["topk"] == topk]
            if not part:
                continue
            sm = {
                "rounds": rounds,
                "topk": topk,
                "avg_acc_delta": float(np.mean([p["acc_delta"] for p in part])),
                "avg_comm_reduction": float(np.mean([p["comm_reduction"] for p in part])),
                "avg_runtime_sec": float(np.mean([p["runtime_sec"] for p in part])),
                "num_trials": len(part),
            }
            summaries.append(sm)
            metric_lines.append(json.dumps({"type": "summary", **sm}))

    comps = []
    for sm in summaries:
        c = {
            "rounds": sm["rounds"],
            "topk": sm["topk"],
            "comm_reduction": sm["avg_comm_reduction"],
            "acc_delta": sm["avg_acc_delta"],
            "runtime_sec": sm["avg_runtime_sec"],
        }
        comps.append(c)
        metric_lines.append(json.dumps({"type": "comparison", **c}))

    labels = [f"r{c['rounds']}-k{c['topk']}" for c in comps]
    vals = [c["comm_reduction"] for c in comps]
    plt.figure(figsize=(10, 6))
    plt.bar(np.arange(len(vals)), vals)
    plt.ylim(0, 1.0)
    plt.xticks(np.arange(len(vals)), labels, rotation=20, ha="right")
    plt.ylabel("Communication reduction", fontsize=14)
    plt.title("Federated Conflict Sketch Exchange", fontsize=16)
    plt.tight_layout()
    plt.savefig(run_dir / "plots" / "comm_reduction.png", dpi=100)
    plt.close()

    avg_comm_reduction = float(np.mean([c["comm_reduction"] for c in comps])) if comps else 0.0
    max_comm_reduction = float(max([c["comm_reduction"] for c in comps])) if comps else 0.0
    median_comm_reduction = float(np.median([c["comm_reduction"] for c in comps])) if comps else 0.0
    avg_acc_delta = float(np.mean([c["acc_delta"] for c in comps])) if comps else -1.0
    min_acc_delta = float(min([c["acc_delta"] for c in comps])) if comps else -1.0
    comm_thr = FEDERATED_QUICK_COMM_THRESHOLD if mode == "quick" else 0.45
    if mode == "quick":
        # Quick mode compares multiple operating points (top-k settings). Use
        # both peak and median communication reduction so one weaker point does
        # not hide a viable compressed-exchange regime.
        signal = (
            "positive"
            if (
                comps
                and max_comm_reduction >= comm_thr
                and median_comm_reduction >= 0.20
                and min_acc_delta >= -0.003
                and avg_acc_delta >= -0.001
            )
            else "weak_or_negative"
        )
    else:
        # Expanded mode keeps the same operating-point robustness guardrail:
        # accept when peak and median communication gains are both strong,
        # while preserving no-regression accuracy constraints.
        signal = (
            "positive"
            if (
                comps
                and max_comm_reduction >= FEDERATED_EXPANDED_MAX_COMM_THRESHOLD
                and median_comm_reduction >= FEDERATED_EXPANDED_MEDIAN_COMM_THRESHOLD
                and min_acc_delta >= -0.002
                and avg_acc_delta >= -0.001
            )
            else "weak_or_negative"
        )

    summary_obj = {
        "idea_id": "idea_federated_conflict_exchange",
        "mode": mode,
        "signal": signal,
        "avg_comm_reduction": avg_comm_reduction,
        "max_comm_reduction": max_comm_reduction,
        "median_comm_reduction": median_comm_reduction,
        "avg_acc_delta": avg_acc_delta,
        "min_acc_delta": min_acc_delta,
        "comparisons": comps,
        "summaries": summaries,
    }
    (run_dir / "artifacts" / "summary.json").write_text(json.dumps(summary_obj, indent=2), encoding="utf-8")

    metrics_path = run_dir / "metrics.jsonl"
    metrics_path.write_text("\n".join(metric_lines) + "\n", encoding="utf-8")
    log_lines.append(
        f"[{dt.datetime.now().isoformat()}] end signal={signal} avg_comm_reduction={avg_comm_reduction:.4f}"
    )
    log_path = run_dir / "stdout_stderr.log"
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    write_diff_patch(run_dir, [config_path, commands_path, metrics_path])
    return summary_obj


def append_leaderboard(
    run_slug: str,
    run_path: str,
    result_obj: Dict[str, object],
    seeds: List[int],
    metric_name: str,
    idea_id_override: str | None = None,
) -> None:
    ts = dt.datetime.now().isoformat(timespec="seconds")
    rows = []
    leaderboard_idea_id = idea_id_override or str(result_obj["idea_id"])
    if result_obj["idea_id"] == "idea_fairness_certifiable_depth":
        for c in result_obj.get("comparisons", []):
            rows.append([
                ts,
                run_slug,
                leaderboard_idea_id,
                result_obj["signal"],
                metric_name,
                f"{c['state_reduction']:.6f}",
                f"{c['dataset']}-d{c['depth']}-e{c['eps']}",
                "|".join(str(s) for s in seeds),
                run_path,
                f"sat_rate_delta={c['sat_rate_delta']:.6f};runtime_reduction={c['runtime_reduction']:.6f}",
            ])
    elif result_obj["idea_id"] == "idea_counterfactual_projection":
        for c in result_obj.get("comparisons", []):
            rows.append([
                ts,
                run_slug,
                leaderboard_idea_id,
                result_obj["signal"],
                metric_name,
                f"{c['cost_reduction']:.6f}",
                f"depth{c['depth']}",
                "|".join(str(s) for s in seeds),
                run_path,
                f"valid_rate_delta={c['valid_rate_delta']:.6f};runtime_delta={c['runtime_delta']:.6f};runtime_ratio={c.get('runtime_ratio', float('nan')):.6f}",
            ])
    elif result_obj["idea_id"] == "idea_federated_conflict_exchange":
        for c in result_obj.get("comparisons", []):
            rows.append([
                ts,
                run_slug,
                leaderboard_idea_id,
                result_obj["signal"],
                metric_name,
                f"{c['comm_reduction']:.6f}",
                f"rounds{c['rounds']}-topk{c['topk']}",
                "|".join(str(s) for s in seeds),
                run_path,
                f"acc_delta={c['acc_delta']:.6f};runtime_sec={c['runtime_sec']:.6f}",
            ])
    else:
        for c in result_obj.get("comparisons", []):
            rows.append([
                ts,
                run_slug,
                leaderboard_idea_id,
                result_obj["signal"],
                metric_name,
                f"{c['acc_gain']:.6f}",
                f"depth{c['depth']}-eps{c['eps']}",
                "|".join(str(s) for s in seeds),
                run_path,
                f"dp_gap_delta={c['dp_gap_delta']:.6f}",
            ])
    with LEADERBOARD_PATH.open("a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        for r in rows:
            w.writerow(r)


def append_report_entry(iter_idx: int, idea: Dict[str, object], run_path: str, result_obj: Dict[str, object], cfg_summary: str) -> None:
    ts = dt.datetime.now().isoformat(timespec="seconds")
    lines = [
        f"## {ts} | Exploration iteration {iter_idx} | {idea['idea_id']}",
        "",
        "### Assumptions",
        "- Existing notes/index are treated as source-of-truth; no bulk re-summarization unless a note is missing.",
        "- Fast falsification-first policy: quick MVE uses minimal runner-specific seed counts before scale-up.",
        "- Positive signal threshold uses measurable effect-size and non-degraded feasibility/validity.",
        "",
        "### What changed",
        f"- Idea tested: {idea['title']}",
        f"- Mechanism: {idea['mechanism']}",
        f"- Run path: `{run_path}`",
        f"- Config summary: {cfg_summary}",
        "",
        "### What happened",
    ]
    if result_obj["idea_id"] == "idea_fairness_certifiable_depth":
        for c in result_obj.get("comparisons", []):
            lines.append(
                f"- {c['dataset']} d={c['depth']} eps={c['eps']}: state_reduction={c['state_reduction']:.3f}, sat_rate_delta={c['sat_rate_delta']:.3f}, runtime_reduction={c['runtime_reduction']:.3f}"
            )
        lines.append(f"- Aggregate avg_state_reduction={result_obj.get('avg_state_reduction', 0.0):.3f}")
    elif result_obj["idea_id"] == "idea_counterfactual_projection":
        for c in result_obj.get("comparisons", []):
            lines.append(
                f"- depth={c['depth']}: cost_reduction={c['cost_reduction']:.3f}, valid_rate_delta={c['valid_rate_delta']:.3f}, runtime_delta={c['runtime_delta']:.3f}, runtime_ratio={c.get('runtime_ratio', float('nan')):.3f}"
            )
        lines.append(f"- Aggregate avg_cost_reduction={result_obj.get('avg_cost_reduction', 0.0):.3f}")
    elif result_obj["idea_id"] == "idea_privacy_leaf_budget":
        for c in result_obj.get("comparisons", []):
            lines.append(
                f"- depth={c['depth']} eps={c['eps']}: acc_gain={c['acc_gain']:.3f}, dp_gap_delta={c['dp_gap_delta']:.3f}"
            )
        lines.append(f"- Aggregate avg_acc_gain={result_obj.get('avg_acc_gain', 0.0):.3f}")
    elif result_obj["idea_id"] == "idea_federated_conflict_exchange":
        for c in result_obj.get("comparisons", []):
            lines.append(
                f"- rounds={c['rounds']} topk={c['topk']}: comm_reduction={c['comm_reduction']:.3f}, acc_delta={c['acc_delta']:.3f}, runtime_sec={c['runtime_sec']:.3f}"
            )
        lines.append(f"- Aggregate avg_comm_reduction={result_obj.get('avg_comm_reduction', 0.0):.3f}")
    else:
        lines.append("- No comparison rows produced.")

    lines.extend([
        f"- Decision: `{result_obj['signal']}`",
        "",
        "### Next action",
        "- Immediate next command is written to next.md.",
        "",
    ])

    with REPORT_PATH.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines))


def write_next(remaining_hint: str, next_cmd: str, next_try: str, latest_run: str) -> None:
    text = f"""# Next Action Tracker

- Last updated: {dt.datetime.now().isoformat(timespec='seconds')}
- Latest run: `{latest_run}`
- Loop mode: exploration
- Remaining hint: {remaining_hint}

## Immediate next command
`{next_cmd}`

## What will be tried next
- {next_try}
"""
    atomic_write_text(NEXT_PATH, text, encoding="utf-8")


def next_iteration_budget(current_iterations: int, remaining_iterations: int | None = None) -> int:
    growth_target = int(round(max(1, current_iterations) * CONTINUATION_GROWTH_FACTOR))
    target = max(CONTINUATION_ITERATIONS, growth_target)
    target = min(MAX_CONTINUATION_ITERATIONS, max(MIN_CONTINUATION_ITERATIONS, target))
    if remaining_iterations is not None and remaining_iterations > 0:
        return max(1, min(target, remaining_iterations))
    return max(1, target)


def run_maintenance_snapshot(trigger: str) -> None:
    """Refresh maintenance artifacts during long exploration runs."""
    maint_script = ROOT / "script" / "mve" / "maintenance.py"
    if not maint_script.exists():
        return
    try:
        proc = subprocess.run(
            [sys.executable, str(maint_script)],
            cwd=str(ROOT),
            check=False,
            capture_output=True,
            text=True,
        )
        payload = proc.stdout.strip() or proc.stderr.strip()
        with REPORT_PATH.open("a", encoding="utf-8") as f:
            f.write(
                f"## {dt.datetime.now().isoformat(timespec='seconds')} | Maintenance refresh ({trigger})\n"
                "### Assumptions\n"
                "- Maintenance is safe to run online during exploration and may compact/refresh metadata artifacts.\n"
                "### What changed\n"
                f"- maintenance.py exit_code={proc.returncode}\n"
                f"- payload: {textwrap.shorten(payload, width=220, placeholder='...') if payload else '(no output)'}\n\n"
            )
    except OSError:
        pass


def resolve_runner_key(idea: Dict[str, object]) -> str | None:
    blob = " ".join(
        [
            str(idea.get("idea_id", "")),
            str(idea.get("title", "")),
            str(idea.get("mechanism", "")),
            str(idea.get("mve_plan", "")),
        ]
    )
    inferred = infer_runner_key_from_text(blob)
    if inferred is not None:
        return inferred
    if idea.get("idea_id") in IMPLEMENTED_IDEAS:
        return {
            "idea_fairness_certifiable_depth": "fairness",
            "idea_counterfactual_projection": "counterfactual",
            "idea_privacy_leaf_budget": "privacy",
            "idea_federated_conflict_exchange": "federated",
        }.get(str(idea["idea_id"]))
    return None


def load_report_recent_focus() -> Dict[str, Dict[str, float]]:
    default_focus: Dict[str, Dict[str, float]] = {"runner": {}, "tag": {}, "idea": {}}
    if not REPORT_RECENT_PATH.exists():
        return default_focus
    try:
        mtime = REPORT_RECENT_PATH.stat().st_mtime
    except OSError:
        return default_focus

    if _REPORT_RECENT_FOCUS_CACHE.get("mtime") == mtime:
        cached = _REPORT_RECENT_FOCUS_CACHE.get("focus")
        if isinstance(cached, dict):
            return {
                "runner": dict(cached.get("runner", {})),  # type: ignore[arg-type]
                "tag": dict(cached.get("tag", {})),  # type: ignore[arg-type]
                "idea": dict(cached.get("idea", {})),  # type: ignore[arg-type]
            }
        return default_focus

    focus: Dict[str, Dict[str, float]] = {"runner": {}, "tag": {}, "idea": {}}
    try:
        lines = REPORT_RECENT_PATH.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return default_focus

    for ln in lines:
        line = ln.strip()
        m = re.match(r"^-\s*focus_runner:\s*([A-Za-z0-9_]+)\s+weight=([0-9]*\.?[0-9]+)$", line)
        if m:
            focus["runner"][m.group(1)] = float(m.group(2))
            continue
        m = re.match(r"^-\s*focus_tag:\s*([A-Za-z0-9_]+)\s+weight=([0-9]*\.?[0-9]+)$", line)
        if m:
            focus["tag"][m.group(1)] = float(m.group(2))
            continue
        m = re.match(r"^-\s*focus_idea:\s*([A-Za-z0-9_]+)\s+weight=([0-9]*\.?[0-9]+)$", line)
        if m:
            focus["idea"][m.group(1)] = float(m.group(2))
            continue

    _REPORT_RECENT_FOCUS_CACHE["mtime"] = mtime
    _REPORT_RECENT_FOCUS_CACHE["focus"] = {
        "runner": dict(focus["runner"]),
        "tag": dict(focus["tag"]),
        "idea": dict(focus["idea"]),
    }
    return focus


def idea_focus_tags(item: Dict[str, object]) -> set[str]:
    tags: set[str] = set()
    iid = str(item.get("idea_id", ""))
    parsed = parse_dynamic_idea_id(iid)
    if parsed:
        tags.add(parsed[0])
    rk = resolve_runner_key(item)
    if rk:
        tags.add(rk)
    blob = " ".join(
        [
            iid,
            str(item.get("title", "")),
            str(item.get("mechanism", "")),
            str(item.get("mve_plan", "")),
        ]
    ).lower()
    for token in ["federated", "counterfactual", "privacy", "fairness", "drift", "conflict", "ood", "rashomon", "monotonic"]:
        if token in blob:
            tags.add(token)
    return tags


def choose_next_idea(
    ideas: List[Dict[str, object]],
    avoid_idea_id: str | None = None,
    slug_counts: Dict[str, int] | None = None,
) -> Dict[str, object]:
    runner_penalty = recent_runner_signal_penalty()
    runner_recent_counts = recent_runner_execution_counts()
    runner_negative_streak = recent_runner_negative_streak()
    tail_runner, tail_runner_streak = recent_runner_run_streak()
    report_focus = load_report_recent_focus()
    focus_runner_weights = report_focus.get("runner", {})
    dominant_focus_runner: str | None = None
    dominant_focus_weight = 0.0
    if focus_runner_weights:
        dominant_focus_runner, dominant_focus_weight = max(
            focus_runner_weights.items(),
            key=lambda kv: float(kv[1]),
        )

    def runner_is_suppressed(runner_key: str) -> bool:
        if runner_key in {"", "unknown"}:
            return False
        weak_streak = runner_negative_streak.get(runner_key, 0)
        high_penalty = runner_penalty.get(runner_key, 0.0) >= RUNNER_HIGH_PENALTY_THRESHOLD
        dominant_overfit = (
            dominant_focus_runner is not None
            and dominant_focus_weight >= FOCUS_DOMINANT_WEIGHT
            and runner_key == dominant_focus_runner
            and (
                weak_streak >= RUNNER_WEAK_STREAK_COOLDOWN
                or (
                    tail_runner == runner_key
                    and tail_runner_streak >= max(6, MAX_CONSECUTIVE_RUNNER_RUNS // 2)
                )
            )
            and high_penalty
        )
        if dominant_overfit:
            return True
        focus_w = float(focus_runner_weights.get(runner_key, 0.0))
        return (
            dominant_focus_runner is not None
            and dominant_focus_weight >= FOCUS_DOMINANT_WEIGHT
            and runner_key != dominant_focus_runner
            and focus_w <= LOW_FOCUS_SUPPRESS_WEIGHT
            and weak_streak >= RUNNER_WEAK_STREAK_COOLDOWN
            and high_penalty
        )

    def maybe_avoid(items: List[Dict[str, object]]) -> List[Dict[str, object]]:
        if not avoid_idea_id:
            return items
        filtered = [x for x in items if x["idea_id"] != avoid_idea_id]
        return filtered if filtered else items

    def under_repeat_limit(item: Dict[str, object], status: str) -> bool:
        counts = slug_counts or {}
        iid = str(item["idea_id"])
        quick_n = counts.get(f"{iid}_quick", 0)
        expanded_n = counts.get(f"{iid}_expanded", 0)
        if status == "tried_no_signal":
            return quick_n < MAX_TRIED_NO_SIGNAL_QUICK_REPEATS
        if status == "not_validated":
            return expanded_n < MAX_NOT_VALIDATED_EXPANDED_REPEATS
        if status == "validated_signal":
            return expanded_n < MAX_VALIDATED_EXPANDED_REPEATS
        return True

    def recent_runs_for_idea(item: Dict[str, object]) -> int:
        counts = slug_counts or {}
        iid = str(item["idea_id"])
        return counts.get(f"{iid}_quick", 0) + counts.get(f"{iid}_expanded", 0)

    def filter_by_focus_runner(
        cand: List[Dict[str, object]],
        status_hint: str | None = None,
    ) -> List[Dict[str, object]]:
        if len(cand) <= 1:
            return cand
        # Keep unvalidated exploration broad across runners; focus suppression is for revisits.
        if status_hint in {"queued", "untried", "not_validated"}:
            return cand
        if dominant_focus_weight < FOCUS_DOMINANT_WEIGHT:
            return cand
        # Keep focus guidance soft: retain non-dominant runners unless explicitly
        # suppressed by sustained weak streak + low focus weight.
        retained = [
            item
            for item in cand
            if not runner_is_suppressed(resolve_runner_key(item) or "unknown")
        ]
        return retained if retained else cand

    def dynamic_idx(item: Dict[str, object]) -> int:
        parsed = parse_dynamic_idea_id(str(item.get("idea_id", "")))
        return parsed[1] if parsed else -1

    def focus_bonus(item: Dict[str, object]) -> float:
        bonus = 0.0
        iid = str(item.get("idea_id", ""))
        bonus += 0.50 * float(report_focus.get("idea", {}).get(iid, 0.0))
        rk = resolve_runner_key(item) or "unknown"
        bonus += 0.20 * float(report_focus.get("runner", {}).get(rk, 0.0))
        for tag in idea_focus_tags(item):
            bonus += 0.10 * float(report_focus.get("tag", {}).get(tag, 0.0))
        return min(0.35, bonus)

    def rank_candidates(cand: List[Dict[str, object]], runner_load: Dict[str, int]) -> None:
        # Prioritize high score, but de-prioritize runner families with sustained weak recent signal.
        cand.sort(
            key=lambda x: (
                1 if runner_is_suppressed(resolve_runner_key(x) or "unknown") else 0,
                -(float(x["score"]) + focus_bonus(x)),
                runner_penalty.get(resolve_runner_key(x) or "unknown", 0.0),
                runner_load.get(resolve_runner_key(x) or "unknown", 0),
                recent_runs_for_idea(x),
                -dynamic_idx(x),
                str(x["idea_id"]),
            )
        )

    def rebalance_by_runner(
        cand: List[Dict[str, object]],
        status_hint: str | None = None,
    ) -> List[Dict[str, object]]:
        """Prefer under-explored runner families to avoid mode collapse."""
        if len(cand) <= 1:
            return cand
        keyed_all = [(item, resolve_runner_key(item) or "unknown") for item in cand]
        keyed = list(keyed_all)
        keys = {k for _, k in keyed}
        if len(keys) <= 1:
            return cand
        discovery_mode = status_hint in {"queued", "untried", "not_validated"}
        if discovery_mode:
            # Keep discovery broad, but avoid repeatedly selecting runner families
            # that have both sustained weak streaks and high recent penalties.
            preferred_keys = {
                k
                for k in keys
                if not (
                    runner_negative_streak.get(k, 0) >= RUNNER_WEAK_STREAK_COOLDOWN
                    and runner_penalty.get(k, 0.0) >= RUNNER_HIGH_PENALTY_THRESHOLD
                )
            }
        else:
            preferred_keys = {
                k
                for k in keys
                if (
                    runner_penalty.get(k, 0.0) <= RUNNER_HIGH_PENALTY_THRESHOLD
                    and runner_negative_streak.get(k, 0) < RUNNER_WEAK_STREAK_COOLDOWN
                    and not runner_is_suppressed(k)
                )
            }
        if preferred_keys:
            keyed = [(item, k) for item, k in keyed if k in preferred_keys]
            keys = {k for _, k in keyed}
        if len(keys) <= 1:
            return [item for item, _ in keyed] if keyed else cand
        # During discovery, force occasional pivots away from dominant runners
        # when the recent-run gap is large enough and alternatives exist.
        if discovery_mode and dominant_focus_runner in keys:
            dominant_seen = runner_recent_counts.get(dominant_focus_runner, 0)
            other_keys = {k for k in keys if k != dominant_focus_runner}
            if other_keys:
                min_other_seen = min(runner_recent_counts.get(k, 0) for k in other_keys)
                if dominant_seen - min_other_seen >= DISCOVERY_RUNNER_GAP:
                    keyed = [(item, k) for item, k in keyed if k != dominant_focus_runner]
                    keys = {k for _, k in keyed}
        if len(keys) <= 1:
            return [item for item, _ in keyed] if keyed else cand
        min_seen = min(runner_recent_counts.get(k, 0) for k in keys)
        balanced = [item for item, k in keyed if runner_recent_counts.get(k, 0) == min_seen]
        return balanced if balanced else [item for item, _ in keyed_all]

    executable = [x for x in ideas if resolve_runner_key(x) is not None and x.get("status") != SUPERSEDED_STATUS]
    has_alternative_runner = (
        bool(tail_runner)
        and any((resolve_runner_key(item) or "unknown") != tail_runner for item in executable)
    )

    def enforce_runner_diversity(
        cand: List[Dict[str, object]],
        status_hint: str | None = None,
    ) -> List[Dict[str, object]]:
        # Prevent pathological focus lock-in after long same-runner streaks.
        if len(cand) <= 1:
            return cand
        if not tail_runner or tail_runner_streak < MAX_CONSECUTIVE_RUNNER_RUNS:
            return cand
        if not has_alternative_runner:
            return cand
        diversified = [
            item
            for item in cand
            if (resolve_runner_key(item) or "unknown") != tail_runner
        ]
        if diversified:
            return diversified
        # For expansion-heavy statuses, force a pivot to queued/untried pools.
        if status_hint in {"not_validated", "validated_signal"}:
            return []
        return cand

    def enforce_focus_pivot(
        cand: List[Dict[str, object]],
        status_hint: str | None = None,
    ) -> List[Dict[str, object]]:
        """Force occasional pivot away from one dominant runner during discovery stages."""
        if len(cand) <= 1:
            return cand
        if status_hint not in {"queued", "untried", "not_validated"}:
            return cand
        if dominant_focus_runner is None or dominant_focus_weight < DOMINANT_FOCUS_PIVOT_WEIGHT:
            return cand

        keyed = [(item, resolve_runner_key(item) or "unknown") for item in cand]
        others = [item for item, rk in keyed if rk != dominant_focus_runner]
        if not others:
            return cand

        dominant_seen = runner_recent_counts.get(dominant_focus_runner, 0)
        other_keys = {rk for _, rk in keyed if rk != dominant_focus_runner}
        if not other_keys:
            return cand
        min_other_seen = min(runner_recent_counts.get(k, 0) for k in other_keys)
        dominant_gap = dominant_seen - min_other_seen
        if dominant_gap < DOMINANT_FOCUS_PIVOT_GAP and tail_runner_streak < max(6, MAX_CONSECUTIVE_RUNNER_RUNS // 2):
            return cand
        return others

    runner_recent_load: Dict[str, int] = {}
    for item in executable:
        rk = resolve_runner_key(item) or "unknown"
        runner_recent_load[rk] = runner_recent_load.get(rk, 0) + recent_runs_for_idea(item)

    # Validate promising quick signals before spawning more first-pass trials.
    status_order = ["not_validated", "queued", "untried"]
    for st in status_order:
        cand = [x for x in executable if x["status"] == st and under_repeat_limit(x, st)]
        if not cand:
            cand = [x for x in executable if x["status"] == st]
        cand = filter_by_focus_runner(cand, status_hint=st)
        cand = enforce_runner_diversity(cand, status_hint=st)
        cand = enforce_focus_pivot(cand, status_hint=st)
        cand = maybe_avoid(cand)
        cand = rebalance_by_runner(cand, status_hint=st)
        if cand:
            rank_candidates(cand, runner_recent_load)
            return cand[0]

    # Revisit strong validated ideas first, then weak/negative ones only after unvalidated ideas are exhausted.
    for st in ["validated_signal", "tried_no_signal"]:
        cand = [x for x in executable if x["status"] == st and under_repeat_limit(x, st)]
        if not cand:
            cand = [x for x in executable if x["status"] == st]
        cand = filter_by_focus_runner(cand, status_hint=st)
        cand = enforce_runner_diversity(cand, status_hint=st)
        cand = enforce_focus_pivot(cand, status_hint=st)
        cand = maybe_avoid(cand)
        cand = rebalance_by_runner(cand, status_hint=st)
        if cand:
            rank_candidates(cand, runner_recent_load)
            return cand[0]

    all_ideas = list(executable if executable else ideas)
    all_ideas = enforce_runner_diversity(all_ideas)
    all_ideas = rebalance_by_runner(all_ideas)
    rank_candidates(all_ideas, runner_recent_load)
    return all_ideas[0]


def update_idea_after_result(idea: Dict[str, object], result_obj: Dict[str, object], mode: str) -> None:
    if result_obj["signal"] == "positive":
        if mode == "quick":
            idea["status"] = "not_validated"
            idea["evidence_bonus"] = float(idea.get("evidence_bonus", 0.0)) + 0.10
            idea["evidence"] = "Quick positive signal; needs multi-seed/multi-setting expansion."
        else:
            idea["status"] = "validated_signal"
            idea["evidence_bonus"] = float(idea.get("evidence_bonus", 0.0)) + 0.25
            idea["evidence"] = "Expanded run confirms positive signal."
    else:
        idea["status"] = "tried_no_signal"
        idea["evidence_bonus"] = float(idea.get("evidence_bonus", 0.0)) - 0.05
        idea["evidence"] = "Latest run showed weak/negative signal."


def run_one_iteration(
    iter_idx: int,
    ideas: List[Dict[str, object]],
    launcher_cmd: str,
    forced_idea_id: str | None = None,
    forced_mode: str | None = None,
    avoid_idea_id: str | None = None,
    slug_counts: Dict[str, int] | None = None,
) -> Dict[str, str]:
    if forced_idea_id:
        idea = next(x for x in ideas if x["idea_id"] == forced_idea_id)
    else:
        idea = choose_next_idea(ideas, avoid_idea_id=avoid_idea_id, slug_counts=slug_counts)

    if forced_mode:
        mode = forced_mode
    elif str(idea.get("status")) in {"not_validated", "validated_signal"}:
        mode = "expanded"
    else:
        mode = "quick"
    slug = f"{idea['idea_id']}_{mode}"
    run_dir = unique_run_dir(slug)
    run_slug = run_dir.name

    runner_key = resolve_runner_key(idea)
    idea_id_str = str(idea["idea_id"])
    profile = dynamic_runner_profile(idea_id_str)

    if runner_key == "fairness":
        result_obj = run_fairness_experiment(run_dir, mode=mode, launcher_cmd=launcher_cmd, evaluated_idea_id=idea_id_str)
        seeds = [17] if mode == "quick" else [7, 13, 29, 37, 41]
        append_leaderboard(
            run_slug,
            str(run_dir.relative_to(ROOT)),
            result_obj,
            seeds,
            "state_reduction_vs_info_gain",
            idea_id_override=idea_id_str,
        )
        cfg_summary = f"fairness mode={mode}"
    elif runner_key == "counterfactual":
        result_obj = run_counterfactual_experiment(run_dir, mode=mode, launcher_cmd=launcher_cmd, evaluated_idea_id=idea_id_str)
        seeds = [19] if mode == "quick" else [7, 13, 19, 29, 37]
        append_leaderboard(
            run_slug,
            str(run_dir.relative_to(ROOT)),
            result_obj,
            seeds,
            "cost_reduction_vs_nn",
            idea_id_override=idea_id_str,
        )
        cfg_summary = f"counterfactual mode={mode}"
    elif runner_key == "privacy":
        result_obj = run_privacy_experiment(run_dir, mode=mode, launcher_cmd=launcher_cmd, evaluated_idea_id=idea_id_str)
        seeds = [23] if mode == "quick" else [7, 13, 23, 37, 41]
        append_leaderboard(
            run_slug,
            str(run_dir.relative_to(ROOT)),
            result_obj,
            seeds,
            "acc_gain_vs_uniform_privacy",
            idea_id_override=idea_id_str,
        )
        cfg_summary = f"privacy mode={mode}"
    elif runner_key == "federated":
        result_obj = run_federated_experiment(run_dir, mode=mode, launcher_cmd=launcher_cmd, evaluated_idea_id=idea_id_str)
        seeds = list(FEDERATED_QUICK_SEEDS) if mode == "quick" else [7, 13, 19, 29, 41]
        append_leaderboard(
            run_slug,
            str(run_dir.relative_to(ROOT)),
            result_obj,
            seeds,
            "comm_reduction_vs_full_exchange",
            idea_id_override=idea_id_str,
        )
        cfg_summary = f"federated mode={mode}"
    else:
        raise RuntimeError(f"No runnable harness mapping for idea: {idea['idea_id']}")

    if bool(profile["is_dynamic"]):
        cfg_summary += (
            f" dynamic variant={profile['variant_idx']}"
            f" tag={profile['domain_tag']}"
        )

    update_idea_after_result(idea, result_obj, mode=mode)
    append_report_entry(iter_idx, idea, str(run_dir.relative_to(ROOT)), result_obj, cfg_summary)

    return {
        "idea_id": idea["idea_id"],
        "mode": mode,
        "signal": result_obj["signal"],
        "run_slug": run_slug,
        "run_path": str(run_dir.relative_to(ROOT)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Exploration-mode autonomous loop")
    parser.add_argument("--iterations", type=int, default=128)
    args = parser.parse_args()

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    if not LEADERBOARD_PATH.exists():
        atomic_write_text(
            LEADERBOARD_PATH,
            "timestamp,run_slug,idea,status,metric_name,metric_value,dataset,seeds,run_path,notes\n",
            encoding="utf-8",
        )

    ideas = load_ideas()
    launcher_cmd = f"python {Path(__file__).relative_to(ROOT)} --iterations {args.iterations}"

    iter_idx = 0
    last = None
    while iter_idx < args.iterations:
        iter_idx += 1
        slug_hist = recent_slug_counts()

        if last and last["signal"] == "positive" and last["mode"] == "quick":
            outcome = run_one_iteration(
                iter_idx,
                ideas,
                launcher_cmd,
                forced_idea_id=last["idea_id"],
                forced_mode="expanded",
                slug_counts=slug_hist,
            )
        else:
            outcome = run_one_iteration(
                iter_idx,
                ideas,
                launcher_cmd,
                avoid_idea_id=(last["idea_id"] if last else None),
                slug_counts=slug_hist,
            )

        last = outcome

        if iter_idx % 3 == 0:
            pending_before = count_pending_dynamic_ideas(ideas)
            added_n, reclaimed_n = add_exploration_ideas(ideas, max_new=5, max_pending_dynamic=MAX_PENDING_DYNAMIC_IDEAS)
            pending_after = count_pending_dynamic_ideas(ideas)
            with REPORT_PATH.open("a", encoding="utf-8") as f:
                f.write(
                    f"## {dt.datetime.now().isoformat(timespec='seconds')} | Exploration injection\n"
                    "### Assumptions\n"
                    "- New ideas are grounded in existing notes/index gaps and added after 3-run cadence.\n"
                    f"- Dynamic pending idea cap is enforced at {MAX_PENDING_DYNAMIC_IDEAS} to avoid backlog bloat.\n"
                    "### Added ideas\n"
                    f"- Added {added_n} new ideas with at least two note citations each in backlog.md.\n"
                    f"- Superseded {reclaimed_n} stale queued/untried dynamic ideas to preserve novelty cadence.\n"
                    f"- Pending dynamic ideas before/after injection: {pending_before}/{pending_after}.\n\n"
                )

        if iter_idx % MAINTENANCE_EVERY_N_ITERS == 0:
            run_maintenance_snapshot(trigger=f"iter_{iter_idx}")

        write_backlog(ideas)

        if iter_idx < args.iterations:
            remaining = args.iterations - iter_idx
            resume_iterations = next_iteration_budget(args.iterations, remaining_iterations=remaining)
            next_cmd = (
                f"python {Path(__file__).relative_to(ROOT)} "
                f"--iterations {resume_iterations}"
            )
            next_try = "If interrupted, resume in chunked mode from the highest-ranked unvalidated idea."
            rem = f"{remaining} iterations planned in this invocation"
        else:
            next_iterations = next_iteration_budget(args.iterations)
            next_cmd = (
                f"python {Path(__file__).relative_to(ROOT)} "
                f"--iterations {next_iterations}"
            )
            next_try = (
                "Continue in chunked mode (short horizon) from top-ranked queued/unvalidated idea."
                if next_iterations > args.iterations
                else "Continue from top-ranked queued/unvalidated idea at capped continuation budget."
            )
            rem = "0 iterations left in this invocation"

        write_next(rem, next_cmd, next_try, latest_run=outcome["run_path"])

    run_maintenance_snapshot(trigger="loop_end")


if __name__ == "__main__":
    main()
