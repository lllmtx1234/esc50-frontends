# Full chain: data -> features -> 5-fold metrics -> figures -> CSV tables.
# Usage:  powershell -ExecutionPolicy Bypass -File scripts/reproduce_main.ps1
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

python src/01_data/split_folds.py
python src/01_data/build_mel_mfcc.py
python src/01_data/build_yamnet.py

python src/06_metrics_figures/final_metrics.py perturb
python src/06_metrics_figures/final_metrics.py mel
python src/06_metrics_figures/final_metrics.py mfcc
python src/06_metrics_figures/final_metrics.py lr
python src/06_metrics_figures/final_metrics.py yamnet
python src/06_metrics_figures/final_metrics.py report

python src/06_metrics_figures/make_results_csv.py
python src/06_metrics_figures/plot_robustness.py
Write-Host "done -- see results/"
