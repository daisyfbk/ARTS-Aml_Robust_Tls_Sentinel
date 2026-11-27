# Temperature analysis

This page describes the **temperature robustness check** in `ARTS/NewTemperatureAnalysis/`. It supersedes the obsolete optimum search in the old `ARTS/TemperatureAnalysis/` folder (deleted): there is no argmax ranking, refinement phase or Friedman/Wilcoxon significance test. The benign/malicious decision is taken by a 2-component GMM scorer on frozen embeddings with a label-free benign-region quantile threshold.

| File | Description |
|---|---|
| `TemperatureARTS.py` | Vendored copy of `ARTS.py` with `--temperature`; each `(tau, seed)` run produces its own tagged artifacts |
| `NewTemperatureOrchestrator.py` | Runs the minimal grid and the replicates, collects the results, writes the summary CSV and launches the plot script |
| `NewTemperatureGraph.py` | Produces the log-x robustness plot (PNG + PDF) and a text summary from the CSV, falling back to the raw `.pkl` files |

No file is executed on import. Run the driver from its own folder:

```bash
cd ARTS/NewTemperatureAnalysis
python NewTemperatureOrchestrator.py
```

## 1. `TemperatureARTS.py` - vendored trainer

```bash
python TemperatureARTS.py --temperature 0.15
```

This is a ~3200-line copy of `ARTS.py` with an `argparse` option `--temperature` (default `0.15`, must be positive). `TEMPERATURE` is bound when the contrastive loss is defined, so it cannot be changed by simply importing `ARTS.py`. The copy must therefore be kept in sync with `../ARTS.py` whenever the training or scoring logic changes.

`ARTS_MIX_SEED` selects the training mixture; the validation and test pools are reserved with fixed local seeds 0 and 1, so they stay invariant across temperatures. The run tag appends `_t<temperature>` (for example `_t0p15`), giving each tau its own `TrainedModel_…_t<τ>/`, `Data_…_t<τ>/` and `TrainingGraphs_…_t<τ>/` folders. Paths are resolved from `__file__` as `REPO_ROOT/Dataset/Data`, which works because this folder is a sibling of `ARTS.py`.

Outputs: the usual tagged model, normalization dictionary, scorer and checkpoints, plus a compatibility dictionary `results_eval_temp_<tau>.pkl` in the working directory, containing `architecture="zerolabel"`, `f1_mean`, `auc_mean`, `f1_scores` with a single entry, and the validation per-scenario metrics. Unlike the main pipeline, Phase 4b uses the **validation** pool; the never-seen test pool is never used.

## 2. `NewTemperatureOrchestrator.py` - robustness driver

The orchestrator is self-contained: `BASE_DIR`, `TRAINER`, `RESULTS_DIR` and the plot script are all resolved relative to its own location (`HERE`). It calls the vendored trainer via `subprocess` with `cwd=HERE` and `ARTS_MIX_SEED=<seed>`, then moves each produced `.pkl` into `Results/results_eval_temp_<tau>_s<seed>.pkl`. Only dictionaries with `architecture == "zerolabel"` are accepted.

The plan is **9 trainings in total**, not an optimum search:

- grid at seed `7`: `TEMPERATURE_GRID = [0.01, 0.02, 0.15, 3.00, 10.00]` (collapse / usable region / default / F1 degradation / strong degradation);
- replicates at both ends of the usable region: `REPLICATE_TEMPS = [0.02, 0.15]`, `REPLICATE_SEEDS = [13, 29]`.

`DEFAULT_TEMP = 0.15` is a **representative default** kept for consistency with the rest of the experiments, not an argmax. `OPERATING_LOW = 0.02` and `OPERATING_HIGH = 0.15` define the shaded band in the plot. There is no refinement phase, no ranking and no Friedman/Holm–Wilcoxon significance test.

`FORCE_RERUN = False`, `SKIP_TRAINING = False` and `GENERATE_PLOT = True`. Existing result files are skipped, so re-launching after an interruption is safe. `FORCE_RERUN = True` removes both the `.pkl` and the matching `TrainedModel_*`, `Data_*`, `TrainingGraphs_*` folders before retraining. `SKIP_TRAINING = True` only rebuilds the summary and the plot from existing results.

## 3. `NewTemperatureGraph.py` - robustness plot

The graph script reads `temperature_robustness_summary.csv` if present, otherwise the individual `Results/*.pkl` files. It writes:

- `temperature_robustness.png` and `.pdf`: log-scaled x-axis, shaded usable region `[0.02, 0.15]`, F1 and AUC curves, a purple dashed mean-obfuscation F1 curve and an orange dashed `Full_Combined` F1 curve; error bars only at `tau = 0.02` and `tau = 0.15`, a red dashed reference line at `tau = 0.15`;
- `temperature_robustness.txt`: compact summary.

The columns of the summary CSV are `temperature,n_runs,seeds,f1_mean,f1_std,auc_mean,auc_std,obf_mean,obf_std,comb_mean,comb_std`. `f1`/`auc` refer to the `Clean` scenario, `obf` is the mean F1 over the six non-Clean scenarios (including `Full_Combined`), and `comb` is the `Full_Combined` F1. The deviations are **sample** standard deviations (`ddof=1`) and exist only for `tau = 0.02` and `tau = 0.15` (seeds 7, 13, 29); all other temperatures have a single run and print `-`/`nan`. The old `f1_std = 0` values were an artifact of storing one run per temperature: augmentation workers are reseeded with PID and `urandom` entropy, so identical seeds are not bit-identical.

Current values from `temperature_robustness_summary.csv`:

| tau | runs | Clean F1 | Clean AUC | obf F1 | comb F1 |
|---|---|---|---|---|---|
| 0.01 | 1 | 0.0221 | 0.5373 | 0.1878 | 0.4488 |
| 0.02 | 3 | 0.9617 ± 0.0045 | 0.9970 ± 0.0018 | 0.9627 ± 0.0043 | 0.9616 ± 0.0042 |
| 0.15 | 3 | 0.9654 ± 0.0033 | 0.9980 ± 0.0005 | 0.9660 ± 0.0036 | 0.9656 ± 0.0038 |
| 3 | 1 | 0.7095 | 0.9907 | 0.7084 | 0.7033 |
| 10 | 1 | 0.6537 | 0.9355 | 0.6534 | 0.6528 |

## Generated folders

| Path | Description |
|---|---|
| `ARTS/NewTemperatureAnalysis/Results/` | One `results_eval_temp_<tau>_s<seed>.pkl` per training (9 files) |
| `ARTS/NewTemperatureAnalysis/temperature_robustness_summary.csv` | One row per temperature: runs, seeds, mean and sample std of F1/AUC/obf/comb |
| `ARTS/NewTemperatureAnalysis/temperature_robustness.{png,pdf,txt}` | Plot and text summary |
| `ARTS/NewTemperatureAnalysis/TrainedModel_zerolabel_*_t<τ>/` | Encoder, dictionary, scorer and checkpoints for that tau/seed |
| `ARTS/NewTemperatureAnalysis/Data_zerolabel_*_t<τ>/` and `TrainingGraphs_zerolabel_*_t<τ>/` | Optional split exports and robustness plots |

The **reference model for the [decision analysis](DecisionAnalysis.md) is not one of these temperature-suffixed folders**: it is `ARTS/TrainedModel_zerolabel_mix0.5_ms7_scgmm2_mean/`, produced by the main `ARTS.py` run with `TEMPERATURE = 0.15` and the base `RUN_TAG`.

## Notes

- F1 and AUC are computed on the validation pool with the label-free benign-region quantile threshold; they are reported to characterize stability, not as selected optima.
- `tau = 0.01` collapses; `tau = 3` degrades F1 (0.7095) while AUC stays high (0.9907); `tau = 10` degrades further (F1 0.6537, AUC 0.9355). The usable region is the low-temperature range `0.02 <= tau <= 0.15`.
- With one run per temperature outside the replicated points, no per-temperature variability claim is made for those values.
