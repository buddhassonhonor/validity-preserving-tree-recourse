#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import exploration_mode as em


def runner_from_idea(idea_id: str) -> str:
    blob = idea_id.lower()
    if "federated" in blob or "conflict" in blob:
        return "federated"
    if "counterfactual" in blob or "recourse" in blob:
        return "counterfactual"
    if "privacy" in blob or "dp" in blob:
        return "privacy"
    return "fairness"


def safe_slug(text: str, max_len: int = 72) -> str:
    out = []
    for ch in text:
        if ch.isalnum() or ch in {"_", "-"}:
            out.append(ch)
        else:
            out.append("_")
    return "".join(out)[:max_len].strip("_") or "repro"


def ensure_leaderboard_header() -> None:
    if em.LEADERBOARD_PATH.exists():
        return
    em.atomic_write_text(
        em.LEADERBOARD_PATH,
        "timestamp,run_slug,idea,status,metric_name,metric_value,dataset,seeds,run_path,notes\n",
        encoding="utf-8",
    )


def run_once(idea_id: str, mode: str, source_run: str | None) -> Dict[str, str]:
    runner = runner_from_idea(idea_id)
    slug = safe_slug(f"repro_{idea_id}_{mode}")
    run_dir = em.unique_run_dir(slug)
    run_slug = run_dir.name
    launcher_cmd = (
        f"python {Path(__file__).relative_to(em.ROOT)} "
        f"--idea {idea_id} --mode {mode}"
        + (f" --source-run {source_run}" if source_run else "")
    )

    if runner == "fairness":
        result_obj = em.run_fairness_experiment(
            run_dir,
            mode=mode,
            launcher_cmd=launcher_cmd,
            evaluated_idea_id=idea_id,
        )
        seeds: List[int] = [17] if mode == "quick" else [7, 13, 29, 37, 41]
        metric_name = "state_reduction_vs_info_gain"
    elif runner == "counterfactual":
        result_obj = em.run_counterfactual_experiment(
            run_dir,
            mode=mode,
            launcher_cmd=launcher_cmd,
            evaluated_idea_id=idea_id,
        )
        seeds = [19] if mode == "quick" else [7, 13, 19, 29, 37]
        metric_name = "cost_reduction_vs_nn"
    elif runner == "privacy":
        result_obj = em.run_privacy_experiment(
            run_dir,
            mode=mode,
            launcher_cmd=launcher_cmd,
            evaluated_idea_id=idea_id,
        )
        seeds = [23] if mode == "quick" else [7, 13, 23, 37, 41]
        metric_name = "acc_gain_vs_uniform_privacy"
    else:
        result_obj = em.run_federated_experiment(
            run_dir,
            mode=mode,
            launcher_cmd=launcher_cmd,
            evaluated_idea_id=idea_id,
        )
        seeds = [31] if mode == "quick" else [7, 13, 19, 29, 41]
        metric_name = "comm_reduction_vs_full_exchange"

    em.append_leaderboard(
        run_slug,
        str(run_dir.relative_to(em.ROOT)),
        result_obj,
        seeds,
        metric_name,
        idea_id_override=idea_id,
    )
    return {
        "run_slug": run_slug,
        "run_path": str(run_dir.relative_to(em.ROOT)),
        "idea": idea_id,
        "mode": mode,
        "runner": runner,
        "signal": str(result_obj.get("signal", "unknown")),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce one paper candidate run into a fresh run folder.")
    parser.add_argument("--idea", required=True, help="Idea ID, e.g. idea_dynamic_counterfactual_116186.")
    parser.add_argument("--mode", choices=["quick", "expanded"], required=True)
    parser.add_argument("--repeat", type=int, default=1, help="How many independent reruns to execute.")
    parser.add_argument("--source-run", default="", help="Optional source run slug for traceability.")
    args = parser.parse_args()

    em.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    ensure_leaderboard_header()
    repeat = max(1, int(args.repeat))
    source_run = args.source_run.strip() or None
    outputs: List[Dict[str, str]] = []
    for _ in range(repeat):
        outputs.append(run_once(idea_id=args.idea, mode=args.mode, source_run=source_run))
    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()

