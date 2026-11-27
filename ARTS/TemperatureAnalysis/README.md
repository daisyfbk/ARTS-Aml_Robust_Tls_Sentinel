# New temperature analysis (label-free ARTS)

This folder contains the **simplified temperature robustness check** for the fully
label-free ARTS pipeline. It supersedes the old `../TemperatureAnalysis/TemperatureOrchestrator.py`
and `TemperatureGraph.py`, which implement an obsolete three-phase optimum search.

No file is executed here automatically. Run the scripts on the server when ready.

## Why the analysis changed

With the new architecture (frozen Transformer encoder, 512-d embeddings,
2-component GMM benign-region scorer, label-free benign-region quantile
threshold), the response to the InfoNCE temperature is not flat. The current
results (all nine runs regenerated after the alignment with `../ARTS.py`) are:

- `tau = 0.01`: collapse (Clean F1 0.0221, AUC 0.5373);
- `tau = 0.02`: Clean F1 0.9565, AUC 0.9949 for seed 7; mean 0.9617 +/- 0.0045
  (AUC 0.9970 +/- 0.0018) over seeds 7, 13, 29;
- `tau = 0.15`: Clean F1 0.9646, AUC 0.9983 for seed 7; mean 0.9654 +/- 0.0033
  (AUC 0.9980 +/- 0.0005) over seeds 7, 13, 29;
- `tau = 3`: Clean F1 0.7095 although AUC is still 0.9907;
- `tau = 10`: strong degradation (Clean F1 0.6537, AUC 0.9355), not a full collapse.

The summary also reports the mean F1 over the 6 non-Clean scenarios and the
`Full_Combined` F1: they track Clean F1 inside the usable region (e.g. for
`tau = 0.15`, seed 7, they are 0.9655 and 0.9662; over the three seeds the CSV
reports 0.9660 and 0.9656), but diverge at the extremes.

The old design (19-point screening + 23-point refinement in `[0.40, 1.50]`) spent
most of its runs in a region that is no longer informative after the GMM
saturation fix. Its `f1_std = 0` was an artifact of storing one run per
temperature, not evidence of determinism: the trainer reseeds augmentation
workers with PID and `urandom` entropy, so run-to-run variation is real. The
three replicates at each end of the usable region confirm it (std 0.0045 at
`tau = 0.02` and 0.0033 at `tau = 0.15`; per-seed Clean F1 in `[0.9565, 0.9645]`
and `[0.9626, 0.9691]`, respectively). Therefore:

- no refinement phase, no argmax ranking, no Friedman/Wilcoxon test;
- one 5-point grid (collapse / usable region / degradation / collapse) + two
  extra seeds at **both** ends of the usable region (`0.02` and `0.15`) to
  measure the run-to-run spread;
- `tau = 0.15` is kept as a **representative default** for consistency with the
  rest of the experiments, not as an estimated optimum.

## Files

| File | Role |
|---|---|
| `TemperatureARTS.py` | Vendored label-free trainer with `TEMPERATURE` bound via `--temperature`; called once per `(tau, seed)` |
| `NewTemperatureOrchestrator.py` | Runs the grid and replicates, collects results, writes the summary CSV, launches the plot script |
| `NewTemperatureGraph.py` | Reads the CSV or the raw `.pkl` files and produces the log-x plot (PNG + PDF) and a TXT summary |
| `Results/` | Created at runtime: `results_eval_temp_<tau>_s<seed>.pkl` |
| `temperature_robustness_summary.csv` | Created at runtime: one row per temperature with mean and sample std |
| `temperature_robustness.{png,pdf,txt}` | Created by the graph script |

`TemperatureARTS.py` is a copy of the training pipeline aligned with `../ARTS.py`
(the only functional delta is the explicit `temperature` argument passed to
`run_contrastive_pretraining_with_recycling`), with the same `RUN_TAG` scheme
plus a `_t<tau>` suffix and the same dataset resolution (`../../Dataset/Data`
from this folder, derived from `__file__` so the caller's `cwd` is irrelevant).
Keep it in sync with `../ARTS.py` when the training/scoring logic changes.

`ARTS_MIX_SEED` changes the sampling of the contaminating malicious flows
(`mix_rng`) and the per-batch augmentation schedule (`aug_rng`); network weight
initialization stays fixed at seed 42. Augmentation workers are re-seeded with
`PID + urandom`, so identical seeds are not bit-identical runs. In the paper,
describe this as variability with respect to **stream composition and
augmentation sampling**, not as weight-initialization seed.

## Configuration (edit the constants at the top of the orchestrator)

| Constant | Value | Meaning |
|---|---|---|
| `TEMPERATURE_GRID` | `[0.01, 0.02, 0.15, 3.00, 10.00]` | 5 points: collapse, usable region, default, F1 degradation, strong degradation |
| `REPLICATE_TEMPS` | `[0.02, 0.15]` | both ends of the usable region are replicated |
| `REPLICATE_SEEDS` | `[13, 29]` | two extra seeds per replicated temperature; seed 7 is already in the grid |
| `DEFAULT_SEED` | `7` | seed for the remaining grid points |
| `DEFAULT_TEMP` | `0.15` | reported default (representative, not argmax) |
| `OPERATING_LOW`, `OPERATING_HIGH` | `0.02`, `0.15` | shaded usable region in the plot |
| `FORCE_RERUN` | `False` | if `True`, delete artifacts and retrain even when a result file exists |
| `SKIP_TRAINING` | `False` | if `True`, summarize existing results only |
| `GENERATE_PLOT` | `True` | run `NewTemperatureGraph.py` at the end |

Total: 5 grid runs + 4 extra replicates = **9 distinct trainings**, down from
38. The three runs at each of `tau = 0.02` and `tau = 0.15` (seeds 7, 13, 29)
provide the run-to-run standard deviation; `0.01`, `3` and `10` have a single
run each. All nine artifacts currently in `Results/` come from this configuration.
The saved budget is no longer spent on the old refinement sweep.

The validation and test pools are reserved with fixed local seeds 0 and 1 in
`TemperatureARTS.py`, so changing `ARTS_MIX_SEED` only changes the training
mixture: the evaluation pools stay invariant and the test pool is never used
for selection.

## Launch

```bash
cd ARTS/NewTemperatureAnalysis
python NewTemperatureOrchestrator.py
```

The driver is safe to relaunch: existing `Results/results_eval_temp_<tau>_s<seed>.pkl`
files are skipped unless `FORCE_RERUN = True`. The nine files currently in
`Results/` were regenerated after the trainer was aligned with `../ARTS.py` and
are the ones reported in the paper. **If the trainer changes again, set
`FORCE_RERUN = True` for one run**: otherwise old and new `.pkl` files would be
mixed. To only regenerate the plot from existing results, set `SKIP_TRAINING = True`
in the orchestrator and rerun it, or run `python NewTemperatureGraph.py` directly.

## Output schema

Each `Results/results_eval_temp_<tau>_s<seed>.pkl` is the compatibility result
dictionary written by `TemperatureARTS.py` (`architecture = "zerolabel"`,
`f1_mean`, `auc_mean`, `f1_scores` with a single entry, and
`phase4_val_test.per_strategy` with all 7 validation scenarios). The summary CSV
has columns:

```
temperature,n_runs,seeds,f1_mean,f1_std,auc_mean,auc_std,obf_mean,obf_std,comb_mean,comb_std
```

`f1`/`auc` are the `Clean` scenario; `obf` is the mean over the 6 obfuscation
scenarios; `comb` is `Full_Combined`. `*_std` are sample standard deviations
(`ddof=1`), written as `nan` for single-run temperatures. The plot uses error
bars only on `0.02` and `0.15`.

The threshold is calibrated on the same validation scores used for reporting,
so the validation F1/AUC are slightly optimistic. The never-seen test pool is
never used for selection: report final numbers on it only after `tau` is fixed.

## Plot interpretation

- x-axis: log-scaled temperature; shaded band: usable region `[0.02, 0.15]`;
- blue circles: Clean F1, green squares: Clean AUC (validation pool);
- purple dashed line: mean obfuscation F1; orange dashed line: `Full_Combined` F1;
- error bars: mean ± std over the three replicate seeds at `tau = 0.02` and `tau = 0.15`;
- red dashed line: `tau = 0.15`, representative default;
- annotations mark the collapse at `tau = 0.01`, the F1 degradation at
  `tau = 3` while AUC remains high, and the strong degradation at `tau = 10`.

No ranking or significance statement should be derived from this figure: the
point of the analysis is to show where the calibrated decision becomes unstable,
not to select a single optimal `tau`.
