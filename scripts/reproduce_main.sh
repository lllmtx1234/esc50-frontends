#!/usr/bin/env bash
# Full chain: data -> features -> 5-fold metrics -> figures -> CSV tables.
# Usage:  bash scripts/reproduce_main.sh
set -euo pipefail
cd "$(dirname "$0")/.."

python src/01_data/split_folds.py
python src/01_data/build_mel_mfcc.py
python src/01_data/build_yamnet.py

python src/06_metrics_figures/final_metrics.py perturb   # ~2 min: SNR / RIR audit
python src/06_metrics_figures/final_metrics.py mel       # 1-1.5 h on CPU
python src/06_metrics_figures/final_metrics.py mfcc      # 1-1.5 h on CPU
python src/06_metrics_figures/final_metrics.py lr        # 10-20 min
python src/06_metrics_figures/final_metrics.py yamnet    # 10-20 min
python src/06_metrics_figures/final_metrics.py report    # ~1 min: tables + Figures 1-3

python src/06_metrics_figures/make_results_csv.py
python src/06_metrics_figures/plot_robustness.py          # Figure 4 (needs logs/results_day15*.txt)
echo "done -- see results/"
