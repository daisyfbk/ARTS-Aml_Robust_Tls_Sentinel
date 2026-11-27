# Robustness and evaluation (Phase 4)

Phase 4 has two parts: a **label-free threshold calibration** on the validation pool, then seven evaluation scenarios on the never-seen test pool. Ground-truth labels are used only for metrics and plots.

Code: Phase 4a of `__main__` for the threshold, its donor-pool block for the attackers' reference traffic, `complete_test` for the scenarios, Phase 4b of `__main__` for the call, and `evaluate_behaviour_matrices`, `plot_confusion_matrix`, `print_confusion_matrices_per_source`, `plot_scenario_distributions` for metrics and figures.

**Why the rule works:** benign traffic dominates the validation pool, so the upper tail of the score distribution corresponds to anomalous flows. No label is inspected. The calibrated threshold is then applied unchanged to the never-seen test pool (Phase 4b), and per-scenario F1, recall and AUC are stored in `ARTS_results.pkl`.

## 1. Evaluation pools

```python
val_flows  = val_benign_from_pool + val_malicious_pool
test_flows = test_benign_from_pool + test_malicious_pool
```

Both were reserved at module level before training (benign: 10k test, 10k validation - MetaSploit: 2k test with `Random(0)`, 2k validation with `Random(1)`). They are disjoint from `training_pool` and from the donor pools used in Phase 2.

## 2. Label-free threshold calibration

With `CALIBRATION_MODE = "benign_region_quantile"` the threshold is the upper quantile of the validation scores assigned to the benign GMM component:

```python
benign_region_scores = val_scores[val_scores < 0.5]
calibrated_threshold = float(np.quantile(benign_region_scores, 1.0 - TARGET_FPR))
```

`TARGET_FPR = 0.01` (override `ARTS_TARGET_FPR`), so the 99th percentile of benign-component scores is used. The subset is selected by the fitted scorer, not by ground-truth labels, so calibration remains label-free; validation labels are used afterwards only for the printed AUC and, if `ENABLE_PLOTS`, for `plot_confusion_matrix(..., "Calibration_Validation")`.

## 3. Phase 4 donor pools

By default the obfuscations draw donor packets and handshake profiles from `train_benign_pool` via `build_benign_pool(..., num_samples=100)` and `build_benign_handshake_pool(..., handshake_limit=8)`. If `ARTS_DONOR_REFINEMENT_FROM_CLUSTER=1`, donors are taken from training flows whose score is below the calibrated threshold. If fewer than 32 remain, the code falls back to `train_benign_pool`.

## 4. `complete_test`

```python
complete_test(
    pretrained_model, test_flows, test_labels, normalization_stats,
    benign_pool=phase4_benign_pool,
    handshake_pool=phase4_handshake_pool,
    threshold=calibrated_threshold,
    graph_dir=GRAPHS_DIR if ENABLE_PLOTS else None,
    score_fn=scorer.score_batch,
    sources=test_sources,
)
```

`score_fn` is mandatory: raising `ValueError` if missing. `sources` enables per-source confusion matrices via `print_confusion_matrices_per_source`. The helper `_obfuscate_and_eval` applies the obfuscation **only to flows with `label == 1`**, leaving benign flows untouched, then normalizes, scores with the frozen encoder + scorer and computes F1, recall and AUC with `evaluate_behaviour_matrices`. Tensors are deleted and VRAM freed between scenarios.

## 5. The seven scenarios

| Scenario | Function | Current parameters |
|---|---|---|
| `Clean` | none | no obfuscation - zero-day evaluation on never-seen traffic |
| `IDP_Dummy` | `obfuscate_flow_idp` | `q = 0.45` - NewSessionTicket-like records and dummy bursts |
| `APR_Delay` | `obfuscate_flow_apr` | IAT log-factor in `[0.05, 12.0]` (compression/dilation regimes) |
| `INP_Noise` | `obfuscate_flow_inp` | `p = 0.75` - length morphing via Inner Plaintext bucket padding |
| `IBP_Benign` | `obfuscate_flow_ibp` | `p_b = 0.45`, 1–3 donor packets per insertion |
| `Handshake_Morphing` | `obfuscate_flow_handshake_padding` | RFC 7685 ClientHello padding, S2C record split/coalesce, CCS toggle, chaff |
| `Full_Combined` | `obfuscate_flow_combined` | HPO $\rightarrow$ IDP $\rightarrow$ APR $\rightarrow$ INP $\rightarrow$ IBP together |

`Clean` is evaluated first, then `IDP_Dummy`, `APR_Delay`, `INP_Noise`, `IBP_Benign`, `Handshake_Morphing` and finally `Full_Combined`. `IBP_Benign` and `Handshake_Morphing` are skipped with a log message if their donor pool is empty. All transformations operate on raw packet dictionaries **before** normalization.

## 6. Plots and results

With `ENABLE_PLOTS=True`, each scenario produces:

- a score-distribution histogram with the threshold line (`plot_scenario_distributions`);
- a confusion matrix (`plot_confusion_matrix`);
- per-source confusion matrices printed to the log.

Files go to `TrainingGraphs_<RUN_TAG>/Distributions/` and `TrainingGraphs_<RUN_TAG>/ConfusionMatrices/`.

`complete_test` returns `strategy_results`, a dict `{scenario: {"f1": ..., "recall": ..., "auc": ...}}` stored under `results["phase4_wild_test"]["per_strategy"]` together with the applied threshold.
