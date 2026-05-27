# Validity-Preserving Algorithmic Recourse for Transparent Expert Decision Trees via Exact Leaf-Region Projection

This repository contains the official implementation, experimental suite, and reproducibility assets for the paper **"Validity-Preserving Algorithmic Recourse for Transparent Expert Decision Trees via Exact Leaf-Region Projection"**.

## Overview

The repository includes:
- Core implementation of the **Leaf-Region Projection** method and the **Safe Refinement** route.
- Experiment runner and ablation scripts.
- Benchmark datasets and processed result files.
- Visualizations (generated heatmaps and cost figures).

## Repository Structure

- `script/`
  - `mve/reproduce_candidate.py`: Rerun entrypoint.
  - `nmi/run_counterfactual_suite.py`: Core counterfactual evaluation suite.
  - `nmi/run_ablation_compatibility.py`: Compatibility filtering ablation script.
  - `nmi/plot_heatmaps.py`: Script to generate heatmaps and figures.
- `exp/`: Configuration and data files for benchmarks.
- `result/`: Saved experimental outputs and leaderboard data.
- `figures/`: Generated figures and heatmaps.

## Getting Started

### Prerequisites

Install dependencies:
```bash
pip install -r requirements.txt
```

### Reproducing Experiments

To reproduce the experimental results and regenerate the leaderboard, execute:

- **Bash (Linux/macOS):**
  ```bash
  bash ./run_reproduce.sh
  ```

- **PowerShell (Windows):**
  ```powershell
  powershell -File .\run_reproduce.ps1
  ```
