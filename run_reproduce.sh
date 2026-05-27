#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
python ./script/mve/reproduce_candidate.py --idea idea_dynamic_counterfactual_461271 --mode expanded --source-run 20260312-0022__idea_dynamic_counterfactual_461271_expanded --repeat 1
