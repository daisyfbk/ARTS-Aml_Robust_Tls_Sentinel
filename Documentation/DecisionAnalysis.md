# Decision analysis

This page documents the **post-hoc decision analysis** in `ARTS/NewDecisionAnalysis/`. It studies the two decision-critical components of the label-free pipeline: the quantile threshold `theta` and the 2-component diagonal GMM scorer. No model is retrained.

| File | Description |
|---|---|
| `DecisionOrchestrator.py` | Loads the reference artifacts, caches embeddings, sweeps the threshold and `reg_covar`, writes CSV/JSON summaries and launches the plot script |
| `DecisionGraph.py` | Produces the score-distribution and sweep plots from the saved CSV files |

The driver reuses the encoder, normalization statistics and scorer saved by the main `ARTS.py` run (`TEMPERATURE = 0.15`, `ARTS_MIX_SEED = 7`):

```
ARTS/TrainedModel_zerolabel_mix0.5_ms7_scgmm2_mean/
```

These are the base-tag artifacts, not the temperature-suffixed folders under `ARTS/NewTemperatureAnalysis/`. It sets `ARTS_MIX_SEED=7` before importing `ARTS.py` and changes to `ARTS/` so the raw dataset paths (`../Dataset/Data/...`) resolve correctly. The sanity check compares `arts.RUN_TAG` with `zerolabel_mix0.5_ms7_scgmm2_mean`. The saved reference values are `logit_scale ≈ 693.6` and `theta ≈ 0.2146` at `TARGET_FPR = 0.01`.

```bash
cd ARTS/NewDecisionAnalysis
python DecisionOrchestrator.py
```

Rerun `ARTS/ARTS.py` first if these reference artifacts are missing.

## Configuration

| Constant | Value | Meaning |
|---|---|---|
| `TARGET_FPR_VALUES` | `[0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20]` | nominal FPR levels swept post-hoc |
| `DEFAULT_TARGET_FPR` | `0.01` | label-free rule used in the paper |
| `REG_COVAR_VALUES` | `[1e-5, 1e-4, 1e-3, 1e-2]` | GMM regularisation refits; default `1e-4` |
| `TRAIN_EMBED_SUBSAMPLE` | `None` | `None` = full training pool for the refits |
| `CACHE_EMBEDDINGS` | `False` | reuse cached embeddings and scores on re-runs when enabled |
| `EVALUATE_TEST` | `False` | keep the never-seen test pool untouched |
| `GENERATE_PLOT` | `True` | run `DecisionGraph.py` at the end |

`n_components=2`, `covariance_type="diag"`, `random_state=42`, `n_init=5` and the `gmm2_mean` benign heuristic are **not** swept: they stay as in `ARTS.py`. For each `reg_covar` the benign component is re-identified with the same cosine rule, so a component swap is reported rather than silently accepted.

## What is computed

For each `alpha` in `TARGET_FPR_VALUES`: `theta_alpha = Q_{1-alpha}(S_B)` with `S_B = {s in s_val : s < 0.5}` (the scores assigned to the benign GMM component), plus F1, precision, recall, AUC, the realized FPR `FP/(FP+TN)` on validation, the number of flagged flows and the fraction of scores numerically equal to 0 or 1 (residual saturation).

For each `reg_covar`: a GMM refit on cached training embeddings, benign-component re-identification, validation scores, `theta` at `alpha = 0.01`, F1/AUC/realized FPR and score-saturation statistics.

Ground-truth labels are used **only for reporting** metrics and realized FPR. They never enter threshold calibration or scorer selection; this is a descriptive analysis, not parameter tuning. The benign subset is chosen by the fitted scorer, not by labels. With the current reference artifacts the nominal 1% target is not necessarily the realized FPR, which is why the realized value is reported explicitly.

## Outputs

| File | Content |
|---|---|
| `ARTS/NewDecisionAnalysis/Results/threshold_sweep.csv` | one row per alpha |
| `ARTS/NewDecisionAnalysis/Results/gmm_regcovar_sweep.csv` | one row per `reg_covar` |
| `ARTS/NewDecisionAnalysis/Results/analysis_metadata.json` | base and reference run tags, pool sizes, defaults, versions |
| `ARTS/NewDecisionAnalysis/Results/score_distribution.pdf` | validation scores with the `theta` lines (generated only when the score cache is available) |
| `ARTS/NewDecisionAnalysis/Results/threshold_sweep.pdf` | F1/precision/recall and realized FPR versus alpha |
| `ARTS/NewDecisionAnalysis/Results/gmm_regcovar_sweep.pdf` | F1, realized FPR and saturation versus `reg_covar` |
| `ARTS/NewDecisionAnalysis/Results/decision_analysis.txt` | compact text summary |

Cached embeddings and scores are stored in `ARTS/NewDecisionAnalysis/Cache/`; delete the corresponding files to force recomputation. No training is performed: the cost is one pass over the validation and training flows for embedding caching, followed by four GMM refits.
