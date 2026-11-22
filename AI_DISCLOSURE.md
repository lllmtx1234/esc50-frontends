# AI-use disclosure

## Tools used

- **A general-purpose generative AI assistant** (chat-based commercial LLM
  service) — conversational assistant used during the project.
- Standard library documentation (`pytorch.org`, `librosa.org`, `matplotlib.org`).

## What it was used for

| Area | AI involvement | Human involvement |
|---|---|---|
| Research question, hypotheses, experimental design | None | Author defined them |
| Code drafting (scripts in `src/`, plotting code) | Drafts proposed by the assistant; author ran, debugged and revised every file | Author |
| Refactoring for this repository (paths, module layout, docstrings) | Drafts proposed by the assistant | Author reviewed and executed |
| Running all experiments | None | Author (every number comes from a run on the author's machine) |
| Metric definitions, figure captions, tables | Assistant proposed wording | Author checked against the logs |
| Report and paper text | Assistant proposed structure and phrasing | Author wrote and verified the analysis |
| Literature search | Assistant suggested candidates | Author opened and verified every reference |

## How the output was checked

1. Every script was executed locally by the author; results were read from the
   log files in `logs/`, never from assistant output.
2. Numbers in the report are cross-checked against `results/metrics_summary.txt`
   and regenerated as `results/summary.csv` by
   `src/06_metrics_figures/make_results_csv.py`.
3. Every reference in the paper was opened by the author before submission.
4. The SNR audit (`results/perturb_audit.txt`) is produced by code, not written
   by hand, so the perturbation claims are reproducible.

## What remained entirely student-conducted

The research question, the choice of baselines, the training protocol, all
experiment runs, the interpretation of the results, the limitations analysis
and the final text are the author's own work. No AI system produced, altered or
selected any experimental result.

## Responsibility

The author can explain and reproduce every submitted file, and accepts full
responsibility for its content.
