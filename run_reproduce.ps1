$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
python .\script\mve\reproduce_candidate.py --idea idea_dynamic_counterfactual_461271 --mode expanded --source-run 20260312-0022__idea_dynamic_counterfactual_461271_expanded --repeat 1
