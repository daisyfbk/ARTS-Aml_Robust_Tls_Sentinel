# New decision analysis (label-free ARTS)

Post-hoc analysis of the **two decision-critical components** of the label-free
pipeline: the quantile threshold $\theta$ and the 2-component GMM scorer.

**No model is retrained.** The scripts reload the frozen encoder and scorer
produced by `../ARTS.py` with the default `TEMPERATURE = 0.15` and
`ARTS_MIX_SEED = 7`.

Nothing is executed automatically. Run the driver on the server when ready.

## Why this analysis exists

The temperature sweep showed that F1/AUC are stable in the usable region
$0.02\le\tau\le0.15$ and degrade at $\tau = 3$ and $\tau = 10$: $\tau$
is a training-loss parameter whose effect on the final decision is largely
absorbed by the label-free quantile threshold. The final decision is instead

$$
\text{flagged} \iff s \ge \theta,\qquad
\theta = Q_{1-\alpha}\big(s_{\text{val}} \mid s_{\text{val}} < 0.5\big),
\quad \alpha=\texttt{TARGET\_FPR}=0.01,
$$

with a fallback $\theta=0.5$ (native GMM boundary) when fewer than 100
validation scores fall in the benign region.

`ARTS.py` now scores flows as $s=\operatorname{expit}((\Delta-c)/k)$ from the
GMM log-odds $\Delta$, with $k$ estimated label-free from the training pool, so
the scores no longer saturate to 0/1 (reference run: $k\approx693.6$,
$\theta\approx0.2146$). This folder measures that operating point and the
residual saturation, without using labels to choose either $\theta$ or the GMM
setting. The reference artifacts must be regenerated with the aligned
`../ARTS.py`: scorer states older than the log-odds scaling are rejected by the
driver.

## Files

| File | Role |
|---|---|
| `DecisionOrchestrator.py` | Loads artifacts, caches embeddings/scores, runs the threshold and GMM sweeps, writes CSV/JSON, launches the graph script |
| `DecisionGraph.py` | Produces the PDF plots and the TXT summary |
| `Cache/` | Created at runtime: `val_embeddings.npy`, `val_scores.npy`, `val_labels.npy`, `train_embeddings.npy` |
| `Results/` | Created at runtime: CSV/JSON/PDF/TXT outputs |

## Reference artifacts

```
../TrainedModel_zerolabel_mix0.5_ms7_scgmm2_mean/
├── ARTS_model.pth
├── ARTS_dictionary.pkl
└── ARTS_scorer.pkl
```

These are the **base-tag** artifacts produced by the main `../ARTS.py` run, not
the temperature-suffixed folders under `../NewTemperatureAnalysis/`. The driver
sets `ARTS_MIX_SEED=7` before importing `ARTS.py` and changes to the `ARTS/`
directory so that the raw dataset paths (`../Dataset/Data/...`) resolve
correctly. It asserts that `arts.RUN_TAG` equals
`zerolabel_mix0.5_ms7_scgmm2_mean`. If the check fails, stop and check the
environment.

Validation/test pools are rebuilt deterministically by `ARTS.py` with fixed
local seeds 0 and 1. The never-seen test pool is **not** used by default
(`EVALUATE_TEST=False`).

## Configuration (constants at the top of the orchestrator)

| Constant | Value | Meaning |
|---|---|---|
| `TARGET_FPR_VALUES` | `[0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20]` | nominal FPR levels swept post-hoc |
| `DEFAULT_TARGET_FPR` | `0.01` | label-free rule used in the paper |
| `REG_COVAR_VALUES` | `[1e-5, 1e-4, 1e-3, 1e-2]` | `reg_covar` refit values; default is `1e-4` |
| `TRAIN_EMBED_SUBSAMPLE` | `None` | optional deterministic subsample for the GMM refit; `None` = full training pool |
| `CACHE_EMBEDDINGS` | `False` | do not reuse stale embeddings/scores; embeddings are recomputed from the reference artifacts |
| `EVALUATE_TEST` | `False` | keep the test pool untouched |
| `GENERATE_PLOT` | `True` | run `DecisionGraph.py` at the end |

`n_components=2`, `covariance_type="diag"`, `random_state=42`, `n_init=5` and
the `gmm2_mean` benign heuristic are **not** swept: they stay as in `ARTS.py`.
The benign component is re-identified with the same cosine rule for every
`reg_covar`, so a component swap is detected rather than silently accepted.

## Launch

```bash
cd ARTS/NewDecisionAnalysis
python DecisionOrchestrator.py
```

`CACHE_EMBEDDINGS=False`: embeddings/scores are recomputed at each run, so stale
cache files are never reused. If you switch it to `True`, delete the whole
`Cache/` directory after regenerating the reference artifacts; in particular
`Cache/train_embeddings.npy` must be `float64` (as in `ARTS.py`), never the
old `float32` version, otherwise the GMM refit can differ from the saved scorer.
The driver rejects scorer pickles that do not contain `logit_center`/`logit_scale`.

## What is computed

For every $\alpha\in\texttt{TARGET\_FPR\_VALUES}$:

- $\theta_\alpha=Q_{1-\alpha}(s_{\text{val}} \mid s_{\text{val}}<0.5)$;
- F1, precision, recall, AUC (AUC **is** constant across $\alpha$: the threshold
  does not change the ranking);
- **realized FPR** $=FP/(FP+TN)$ on validation;
- number of flagged flows;
- fraction of scores numerically equal to 0 or 1 (residual saturation), and number of distinct scores.

For every `reg_covar`:

- GMM refit on cached training embeddings with the original settings;
- benign component re-identified with `gmm2_mean`;
- validation scores, $\theta$ at $\alpha=0.01$, F1/realized FPR;
- **AUC is recomputed for each `reg_covar`**: refitting changes the component
  variances and therefore the score ranking, so it is *not* constant here;
- residual saturation statistics and the refitted `logit_scale`.

Validation scores are cast to `float32` before calibration and reporting, as in
`ARTS.py`; training embeddings stay `float64` for the GMM fit.

Ground-truth labels are used **only for reporting** metrics and realized FPR.
They never enter threshold calibration or GMM selection.

## Outputs

| File | Content |
|---|---|
| `Results/threshold_sweep.csv` | one row per alpha |
| `Results/gmm_regcovar_sweep.csv` | one row per reg_covar |
| `Results/analysis_metadata.json` | run tag, pool sizes, defaults, versions |
| `Results/score_distribution.pdf` | validation scores with $\theta$ lines |
| `Results/threshold_sweep.pdf` | F1/precision/recall and realized FPR vs alpha |
| `Results/gmm_regcovar_sweep.pdf` | F1, realized FPR and saturation vs reg_covar |
| `Results/decision_analysis.txt` | compact text summary |

## Sanity checks performed by the driver

- `arts.RUN_TAG == BASE_RUN_TAG`;
- the default `reg_covar=1e-4` must reproduce the saved benign component and
  the reference $\theta$;
- a warning is printed if the default GMM refit changes the component or theta.

## Cost

No training. One pass over 12k validation flows and 791k training flows for
embedding caching, then four GMM refits. This is the reason this analysis is
preferred to spending more temperature runs: all its information is obtained
with encoder and scorer frozen.
