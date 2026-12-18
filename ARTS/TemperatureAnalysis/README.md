# Temperature analysis (label-free ARTS)

This folder contains the label-free temperature check for ARTS. It supersedes the
old optimum search (kept in `OldScripts/`): no argmax ranking, refinement phase or
significance test. Selection uses only the contrastive ratio; no labels, F1 or AUC
are used.

## Metric

```
ratio = s(x,x') / (mean_y s(x,y) + mean_y s(x',y)),   s = (1+cos)/2
```

`x'` is the augmented view of `x` and `y` are the other flows of the same 256-flow
batch (the diagonal is masked). The flows come from the validation pools with
their labels discarded, shuffled with seed `12345`; embeddings are L2-normalized
encoder outputs. Higher is better.

## Files

| File | Role |
|---|---|
| `TemperatureARTS.py` | Vendored trainer with `--temperature`, one artifact set per `(tau, seed)`; writes `results_eval_temp_<tau>.pkl` with `label_free_ratio` |
| `TemperatureOrchestrator.py` | Runs the grid at a single seed, collects the ratios, writes the summary CSV, launches the plot script |
| `TemperatureRatio.py` | Recomputes the same ratio on the **already saved** encoders (seed 7 only); no retraining |
| `TemperatureGraph.py` | Log-x plot (PNG + PDF) and text summary from the CSV, falling back to the raw `.pkl` files |
| `Results/` | Created at runtime: `results_eval_temp_<tau>_s<seed>.pkl` |

`TemperatureARTS.py` is kept in sync with `../ARTS.py`; the only functional delta
is the explicit temperature passed to contrastive pretraining and the ratio
computed after it.

## Configuration (constants at the top of the orchestrator)

| Constant | Value | Meaning |
|---|---|---|
| `TEMPERATURE_GRID` | `[0.01, 0.02, 0.15, 3.00, 10.00]` | collapse / usable region / default / degradation / strong degradation |
| `DEFAULT_SEED` | `7` | single seed for all five grid points |
| `FORCE_RERUN` | `False` | if `True`, delete artifacts and retrain even when a result file exists |
| `SKIP_TRAINING` | `False` | if `True`, summarize existing results only |
| `GENERATE_PLOT` | `True` | run `TemperatureGraph.py` at the end |

Total: **5 trainings**, one per temperature, all with seed 7. There are no
replicate seeds, so no cross-seed mean or standard deviation is computed.
`ARTS_MIX_SEED` controls the contaminated training mixture and the per-batch
augmentation schedule (weight initialization stays at seed 42); augmentation
workers reseed from PID and `urandom`, so even identical seeds are not
bit-identical. Validation and test pools are reserved with fixed local seeds,
so changing the seed does not change the evaluation data.

## Launch

```bash
cd ARTS/TemperatureAnalysis
python TemperatureOrchestrator.py
```

The driver is safe to relaunch: existing `Results/results_eval_temp_<tau>_s7.pkl`
files are skipped unless `FORCE_RERUN = True`. Older files from other seeds are
ignored, and records without a valid `label_free_ratio` are skipped with a
warning. After a change to the trainer, set `FORCE_RERUN = True` for one run so
old and new result files are not mixed. To only rebuild the CSV and the plot,
set `SKIP_TRAINING = True`.

## Outputs

- `Results/results_eval_temp_<tau>_s7.pkl`: compatibility record written by the trainer;
- `temperature_robustness_summary.csv`: columns `temperature,seed,ratio`;
- `temperature_robustness.{png,pdf,txt}`: produced by `TemperatureGraph.py`.

## Cross-check with `TemperatureRatio.py`

```bash
python TemperatureRatio.py
```

This writes `temperature_ratio.csv` with the same schema, using only the saved
`ARTS_pretrained.pth` checkpoints. Since the two scripts use the same weights and
the same deterministic evaluation views, their ratios should agree for all five
temperatures. Differences appear only if the encoders were retrained in between
(the augmentation workers are not bit-reproducible).

## Existing artifacts

The `.pkl` files currently in `Results/` and `temperature_robustness_summary.csv`
come from the old F1/AUC pipeline and do not contain `label_free_ratio`: regenerate
them with `FORCE_RERUN = True` before using the summary. `temperature_labelfree.csv`
is from an older ratio implementation; use `temperature_ratio.csv` as the reference.
