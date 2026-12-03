# Log-mel vs MFCC for Small-Budget Environmental Sound Classification

A controlled, reproducible comparison of two input representations — **log-mel
spectrograms** and **MFCCs** — for a small CNN trained on **ESC-50**, with two
additional references: linear classifiers on the same features, and a frozen
**YAMNet** transfer baseline. The study asks which front-end is more accurate
*and* more robust when the training budget is small and the recording
conditions shift (additive noise, reverberation).

**Course:** CPS 5801 (Adv Artfcl Intell), Wenzhou-Kean University, Fall 2026.
**Author:** Fan Yuhang (student ID 1619060).
**Reproducibility package for:** *CPS 5801 Research Progress and Experiment Log
(19 Nov 2026)*.

---

## 1. Research problem and objective

Environmental sound classifiers are often trained on few clips and deployed on
recordings whose channel and noise differ from the training set. Practitioners
choose between log-mel and MFCC largely by convention, and published
comparisons usually confound the front-end with differences in model size,
augmentation or training budget. This project fixes everything except the
front-end and asks:

1. With an identical architecture, split, seed and training budget, how much
   accuracy does MFCC gain or lose relative to log-mel?
2. Is that difference statistically reliable across the five official folds?
3. Under additive noise and reverberation, does either front-end degrade
   differently — and is a gain in accuracy bought at the cost of calibration?

**Reported answer (details in §7):** MFCC-CNN is 3.5 pp more accurate
(55.1% vs 51.6%, pooled Macro-F1 54.4 vs 50.4) but the paired test over five
folds gives t(4)=1.90, p=0.13 — not significant at this sample size.
Both front-ends collapse under strong noise (about a 95% relative drop at
−5 dB). MFCC loses less at +10 dB (−37.5 pp vs −40.9 pp) and under
reverberation (−24.1 pp vs −26.7 pp); log-mel is markedly worse calibrated
(ECE 8.59% vs 2.93%).

## 2. Repository structure

```
esc50-frontends/
├── README.md                  this file
├── requirements.txt           dependency bounds (exact env: logs/env.txt)
├── LICENSE                    MIT
├── AI_DISCLOSURE.md           what AI was used for and how it was checked
├── configs/
│   ├── esc50_5fold.yaml       the fixed protocol: split, model, hyperparameters, perturbation
│   └── paths.example.yaml     optional alternative to the CPS_BASE env var
├── data/
│   └── README.md              how to obtain ESC-50 and lay out the feature cache
├── src/
│   ├── common.py              paths, seeds, front-end and perturbation constants
│   ├── 01_data/               split_folds, build_mel_mfcc, build_yamnet, build_us8k_features, build_dimatch_features, dataset, test_dataset, feature_demo
│   ├── 02_model/              cnn.py (SmallCNN 383k, WideCNN ~1.50M), train_fold.py, baselines.py
│   ├── 03_fivefold/           fivefold_cnn.py, fivefold_yamnet.py, multiseed_cnn.py, augment_cnn.py, dimmatch_cnn.py, learnproj_cnn.py, us8k_cnn.py, us8k_multiseed_cnn.py
│   ├── 04_analysis/           learning_curve, diagnose_folds, probe_mfcc, per_class_metrics, cost_profile
│   ├── 05_perturbation/       robustness_mel.py, robustness_mfcc.py, robustness_snr_sweep.py
│   ├── 06_metrics_figures/    final_metrics.py, make_results_csv.py, plot_progress.py, plot_robustness.py, multiseed_stats.py, augment_stats.py, us8k_stats.py, us8k_multiseed_stats.py, dimmatch_stats.py, learnproj_stats.py, holm_correction.py, calibration_analysis.py, cost_profile.py, plot_robustness_snr.py
│   ├── 07_stage3/             multi-seed/augmentation/dimension/capacity scans, per-fold probability extraction and dimension-curve plotting
│   └── legacy/                early exploration + the failed TF-YAMNet attempt (provenance only)
├── scripts/                   one-command chains + environment recorder
├── results/                   metrics, tidy CSVs, checkpoints, per-fold probabilities
│   ├── metrics_summary.txt      the authoritative metric dump (Tables 3-5 of the report)
│   ├── summary.csv            one row per pipeline (acc mean/SD, pooled F1, ECE)
│   ├── per_fold.csv           one row per pipeline and fold
│   ├── experiment_log.csv     run -> script -> command -> log -> where the number appears
│   ├── perturb_audit.txt      measured SNR per condition (audit, not hand-written)
│   ├── weights/               per-fold checkpoints (mel/MFCC CNN, YAMNet+MLP)
│   ├── preds/                 per-fold probabilities (all five pipelines)
│   ├── confusion/             pooled confusion matrices (input of Figure 2)
│   └── figs/                  figures re-produced by the scripts (created at run time)
├── figures/                   final copies of Figures 1-4 used in the report
└── logs/                      raw run logs + env.txt
```

Every number in the report traces back to a file here; the mapping is in
`results/experiment_log.csv`.

## 3. Hardware

| Item | What was actually used |
|---|---|
| GPU | **None.** All reported runs were CPU-only (no GPU was available on the machine used for the project). |
| CPU | Laptop CPU; the five CNN folds took ≈2 h per front-end (mel 19:58–22:00, MFCC 22:24–22:59 in `logs/`). |
| GPU-compatible design | Every script selects `cuda` automatically when present (`device = "cuda" if torch.cuda.is_available() else "cpu"`). On the course-provided **RTX A5000** the same protocol runs in a few minutes per fold; no code change is required. |
| RAM | < 8 GB (feature cache is read per batch) |

This is stated explicitly rather than assumed: the hardware in the report and in
this README is what the experiments actually ran on.

## 4. Software

Python 3.9+ (Anaconda base environment was used). Minimum versions are in
`requirements.txt`; the exact environment of the reported runs is recorded in
`logs/env.txt` (`scripts/record_env.sh` / `record_env.ps1`).

Notable choice: YAMNet embeddings come from **`torch-vggish-yamnet`**, a
pure-PyTorch port. The official TensorFlow-Hub version failed to load on
Windows (`DLL ImportError`); this is documented as implementation note P1 in the
report, and the failed attempt is kept in `src/legacy/yamnet_tf_attempt.py`.

## 5. Installation

```bash
git clone https://github.com/YOUR-USERNAME/esc50-frontends.git
cd esc50-frontends
python -m pip install -r requirements.txt
```

Windows and Linux are both supported; paths are never hard-coded (see §6).

## 6. Data

ESC-50 (Piczak, 2015): 50 classes × 40 clips, 5 s, 22050 Hz, five official folds.

```bash
git clone https://github.com/karolpiczak/ESC-50.git data/ESC-50-master
```

Expected layout and cache sizes are in [`data/README.md`](data/README.md).
Point the code at your data with the environment variable `CPS_BASE`
(default: `<repo>/data`):

```bash
export CPS_BASE=/abs/path/to/data           # Linux / macOS
setx CPS_BASE "D:\abs\path\to\data"         # Windows, new shell needed
```

The dataset is not redistributed here (licence); the feature cache is
regenerated, not uploaded.

## 7. Preprocessing

All parameters come from `src/common.py` / `configs/esc50_5fold.yaml`:

| Front-end | Parameters | Shape per clip |
|---|---|---|
| log-mel | sr 22050, n_fft 1024, hop 512, 128 mels | 1 × 128 × 216 |
| MFCC | sr 22050, n_fft 1024, hop 512, 40 coefficients | 1 × 40 × 216 |
| YAMNet | frozen embeddings | 1024-d vector |

Normalization statistics (mean/std) are computed **on the training split only**
and reused for validation/test. No augmentation is applied — deliberately, so
that the front-end is the only variable.

```bash
python src/01_data/split_folds.py       # inspect the official fold table
python src/01_data/build_mel_mfcc.py    # cache log-mel + MFCC
python src/01_data/build_yamnet.py      # cache YAMNet embeddings
```

## 8. Training

Model: **SmallCNN**, 383,410 parameters — three conv blocks (64/128/256 channels,
3×3, BN, ReLU, 2×2 max-pool), global average pooling, linear 256→50.

Protocol: Adam lr 1e-3, batch 32, max 30 epochs, early stopping on validation
loss with patience 5, `torch.manual_seed(42)` per fold, train pool split 80/20
inside each official fold (`random_state=42`). Test folds never take part in
training, validation or model selection.

```bash
python src/02_model/train_fold.py                                  # single fold, sanity check
python src/03_fivefold/fivefold_cnn.py                             # 5-fold, both front-ends
python src/03_fivefold/fivefold_yamnet.py                          # frozen YAMNet + MLP head
python src/02_model/baselines.py                                   # LR baselines (refit per fold)
python src/03_fivefold/us8k_cnn.py                                  # Stage 3: US8K 10-fold, both front-ends
python src/03_fivefold/learnproj_cnn.py                            # learned linear projection 128->40, 3 seeds × 5 folds
```

## 9. Evaluation

```bash
python src/06_metrics_figures/final_metrics.py perturb   # ~2 min: SNR / RIR audit
python src/06_metrics_figures/final_metrics.py mel       # 1-1.5 h on CPU (skips finished folds)
python src/06_metrics_figures/final_metrics.py mfcc
python src/06_metrics_figures/final_metrics.py lr        # 10-20 min
python src/06_metrics_figures/final_metrics.py yamnet
python src/06_metrics_figures/final_metrics.py report    # tables + Figures 1-3 -> results/figs/, ~1 min
python src/06_metrics_figures/make_results_csv.py        # -> results/summary.csv, per_fold.csv
python src/06_metrics_figures/plot_robustness.py         # Figure 4
python src/06_metrics_figures/us8k_stats.py             # Stage 3: US8K summary + paired test + cross-dataset check
python src/06_metrics_figures/multiseed_stats.py         # multi-seed paired comparison + Nadeau-Bengio correction
python src/06_metrics_figures/augment_stats.py           # augmentation paired comparison
python src/06_metrics_figures/dimmatch_stats.py          # factorial dimensionality sweep + Holm adjustment
python src/06_metrics_figures/learnproj_stats.py       # learned linear projection vs PCA / mel-40 / mfcc-40, paired NB tests
python src/06_metrics_figures/calibration_analysis.py    # ECE / Brier / MCE + temperature scaling
python src/07_stage3/dimcurve_plot.py                    # dimension-curve figure (DIMCURVE_CSV / FIG_DIR optional)
python src/07_stage3/capacity_sweep_cnn.py --smoke       # capacity sweep: one fold first to check peak memory
python src/07_stage3/capacity_sweep_cnn.py               # WideCNN × mel-40/128 × 3 seeds × 5 folds = 30 runs
python src/07_stage3/capacity_stats.py                    # capacity × dimension summary + paired NB-corrected tests
```

Metrics: per-fold accuracy, pooled Macro-F1 over the 2000 test predictions,
ECE with 10 bins, per-class F1, paired two-sided t-test across the five folds.
`--force` re-runs folds that are already on disk; without it the stage resumes.

Robustness: white Gaussian noise at +10 / 0 / −5 dB (scaled by
`sqrt(P_signal/10^(SNR/10)/P_noise)`, seed 42) and a synthetic 0.40 s
exponential-decay RIR (decay 2.2, unit-energy, seed 42), applied **before**
feature extraction.

## 10. Reported results

Five official folds, test folds held out (from `results/summary.csv`):

| Pipeline | Accuracy (%) mean ± SD | Pooled Macro-F1 (%) | ECE (%) |
|---|---|---|---|
| log-mel CNN | 51.6 ± 3.1 | 50.4 | 8.59 |
| MFCC CNN | 55.1 ± 3.6 | 54.4 | 2.93 |
| LR (log-mel) | 26.3 ± 1.7 | 26.0 | 59.74 |
| LR (MFCC) | 28.5 ± 2.1 | 28.3 | 56.41 |
| Frozen YAMNet + MLP | 80.9 ± 2.8 | 81.1 | 2.98 |

Paired difference (MFCC − mel) over folds: accuracy +3.5 pp, sd 4.2,
**t(4)=1.89, p=0.13**; Macro-F1 +3.4 pp, **t(4)=1.67, p=0.17**.

Robustness (accuracy %, mean ± population SD over folds):

| Condition | log-mel | MFCC |
|---|---|---|
| clean | 51.5 ± 3.1 | 55.1 ± 3.6 |
| +10 dB noise | 10.6 ± 1.8 | 17.6 ± 3.3 |
| 0 dB noise | 3.0 ± 0.3 | 5.2 ± 1.5 |
| −5 dB noise | 2.3 ± 0.4 | 2.6 ± 0.6 |
| fixed synthetic RIR | 24.8 ± 1.2 | 31.0 ± 4.7 |

Expected outputs: `results/metrics_summary.txt`, `results/summary.csv`,
`results/per_fold.csv`, `results/perturb_audit.txt`, plus the regenerated
figures in `results/figs/` (`fig1`-`fig3` from `report`, `fig4` from
`plot_robustness.py`). The `figures/` folder holds the final copies that were
used in the report.

## 11. Checkpoints and predictions

| Path | Contents |
|---|---|
| `results/weights/mel_cnn_fold*.pt`, `mfcc_cnn_fold*.pt` | 10 CNN checkpoints (1.54 MB each) |
| `results/weights/yamnet_mlp_fold*.pt` | 5 MLP-head checkpoints (1.10 MB each) |
| `results/preds/*_fold*.npz` | 25 per-fold probability files — recompute any metric without retraining |
| `results/confusion/cm_*.npy` | 5 pooled confusion matrices |
| `results/perturb_audit.txt` | noise type, RIR parameters, achieved SNR per condition |

Linear baselines have no checkpoints (they refit in seconds); their per-fold
probabilities are included, so all reported metrics are recomputable offline.

## 12. Minimum reproducibility check

```bash
git clone <repo> && cd esc50-frontends
pip install -r requirements.txt
export CPS_BASE=/path/to/data          # ESC-50 + feature cache
python src/06_metrics_figures/final_metrics.py perturb
python src/06_metrics_figures/final_metrics.py report   # reproduces Tables 3-4 from the shipped preds
python src/06_metrics_figures/make_results_csv.py
```

| Question | Answer |
|---|---|
| Where is the code? | `src/` (six stages) |
| How is the environment installed? | `pip install -r requirements.txt`; exact env in `logs/env.txt` |
| Where does the data come from? | `data/README.md` (ESC-50, Piczak 2015) |
| How is the data prepared? | `src/01_data/build_mel_mfcc.py`, `build_yamnet.py` |
| Which config reproduces the main experiment? | `configs/esc50_5fold.yaml` |
| How is the model trained? | `src/03_fivefold/fivefold_cnn.py` |
| How is it evaluated? | `src/06_metrics_figures/final_metrics.py` |
| Where are the metrics stored? | `results/metrics_summary.txt`, `results/summary.csv` |
| Do they match the paper? | Yes — `results/experiment_log.csv` maps every table row to a run |

## 13. Attribution

| Component | Source / licence |
|---|---|
| ESC-50 dataset | Piczak, K. J. (2015). *ESC: Dataset for Environmental Sound Classification*. Interspeech. <https://github.com/karolpiczak/ESC-50> (CC BY-NC) |
| SmallCNN, training loop, robustness sweep, metric/figure code | Written by the author for this project |
| YAMNet embeddings | `torch-vggish-yamnet` (PyPI), a PyTorch port of Google's VGGish/YAMNet; model weights via the package |
| Libraries | PyTorch, torchaudio, librosa, NumPy, pandas, SciPy, scikit-learn, Matplotlib (BSD/Apache-style licences) |
| Code written with AI assistance | See [`AI_DISCLOSURE.md`](AI_DISCLOSURE.md) |

If you use this code, please cite the dataset above and link this repository.

## 14. AI-use disclosure

Summary: the research question, experimental design, all runs and the
interpretation are the author's; an AI assistant was used for code drafting,
refactoring and text/figure editing, and every AI-assisted output was executed,
checked against the logs and, where numeric, regenerated from
`results/metrics_summary.txt`. Full statement:
[`AI_DISCLOSURE.md`](AI_DISCLOSURE.md).

## 15. Known limitations

- One dataset (ESC-50), one architecture, five folds, a single seed per fold:
  differences below ~5 pp are not resolvable at this sample size (p = 0.13).
- CPU-only runs limited the number of conditions; a GPU would allow multiple
  seeds and more SNR points.
- The reverberation condition uses one synthetic RIR, not measured room
  responses; it tests a single colouration, not a distribution of rooms.
