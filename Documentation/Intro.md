# ARTS pipeline documentation

This folder documents the scripts in this repository: `ARTS/ARTS.py`, the analysis drivers under `ARTS/`, and the dataset and baseline drivers in the other folders.

The detector is **fully label-free**: no label is passed to any loss or to the fitted scorer. Ground-truth labels exist only for the reserved validation/test pools and are used exclusively for reporting (AUC, confusion matrices) and for exporting the splits.

---

## Pipeline at a glance

| Phase | What happens | Stable entry point in `ARTS.py` |
|---|---|---|
| 0 - Setup | Load flows, reserve disjoint test/validation pools, build the label-free training stream, configure logging and `RUN_TAG` | module-level code - `_configure_reliable_file_logging_output()` |
| 1 - Normalization | `log1p` + z-score statistics computed on the **mixed training pool**, flows converted to `(20, 3)` tensors | `build_normalization_stats`, `normalize_flow_features`, `precompute_normalized_flows` - Phase 1 of `__main__` |
| 2 - Contrastive pre-training | NT-Xent (InfoNCE) loss on original/augmented views of the same flow, encoder is then frozen | `run_contrastive_pretraining_with_recycling`, `contrastive_loss`, `EarlyStopping` - Phase 2 of `__main__` |
| 3 - Label-free scoring | Embed flows with the frozen encoder, fit a 2-component GMM on the training embeddings, score by a logit-scaled transform of the GMM log-odds | `BenignRegionScorer`, `fit_scorer_on_training_pool` - Phase 3 of `__main__` |
| 4 - Evaluation | Label-free benign-region quantile threshold, then 7 robustness scenarios on never-seen flows | Phase 4a of `__main__`, `complete_test` - Phase 4b of `__main__` |
| 5 - Saving | Tagged model, scorer, stats, results and exported splits | final block of `__main__` |

```
setup / splits
       │
       ├── never-seen TEST pool (10k benign + 2k MetaSploit)
       ├── VALIDATION pool     (10k benign + 2k MetaSploit)
       └── TRAINING pool       (all remaining benign + p of remaining MetaSploit)
                  │
                  ▼
Phase 1  normalization stats ──► ARTS_dictionary.pkl
                  ▼
Phase 2  contrastive encoder ──► ARTS_pretrained.pth
                  ▼
Phase 3  GMM benign-region scorer ──► ARTS_scorer.pkl
                  ▼
Phase 4  benign_region_quantile threshold + 7 scenarios ──► ARTS_results.pkl
```

## Current default configuration

| Parameter | Value | Notes |
|---|---|---|
| `K` | 20 | packets per flow - input shape `(20, 3)` |
| `TEMPERATURE` | 0.15 | NT-Xent temperature |
| `MALICIOUS_MIX_FRACTION` | 0.5 | environment-overridable (`ARTS_MALICIOUS_MIX_FRACTION`) |
| `MIX_SEED` | 7 | local RNG for the contaminated subset |
| `PRETRAIN_MAX_EPOCHS` | 150 | `ARTS_PRETRAIN_EPOCHS` |
| `EPOCH_TOTAL_FLOWS` / `PRETRAIN_BATCH_SIZE` | 12500 / 256 | 48 batches, 12288 flows actually used (`drop_last=True`) |
| `SCORING_METHOD` | `gmm2_mean` | see [Label-free scoring](LabelFreeScoring.md) |
| `CALIBRATION_MODE` / `TARGET_FPR` | `benign_region_quantile` / 0.01 | threshold = 99th percentile of benign-component validation scores |
| `IDP_Q` / `INP_P` / `IBP_PB` | 0.45 / 0.75 / 0.45 | augmentation and obfuscation strengths |
| `APR_FACTOR_MIN` / `APR_FACTOR_MAX` | 0.05 / 12.0 | IAT compression / dilation |
| `AUG_PROB_MIN` / `AUG_PROB_MAX` | 0.75 / 1.0 | per-batch activation probability |
| `HANDSHAKE_LIMIT` | 8 | first 8 packets treated as handshake zone |
| `RUN_TAG` | `zerolabel_mix0.5_ms7_scgmm2_mean` | suffix of every output directory |

## Pages

This overview page (`Intro.md`) is the index itself, the other 14 pages are listed below (15 in total).

### Core pipeline
1. [Setup: configuration, data and splits](Setup.md)
2. [Normalization](Normalization.md)
3. [Contrastive pre-training](ContrastivePretraining.md)
4. [Label-free benign-region discovery and scoring](LabelFreeScoring.md)
5. [Robustness and evaluation](RobustnessWildTest.md)
6. [Results and artifacts](ResultsSaving.md)

### Other scripts
7. [Scripts index](ScriptsIndex.md)
8. [Entry points](EntryPoints.md)
9. [Ablation study](AblationStudy.md)
10. [Sensitivity analysis](SensitivityAnalysis.md)
11. [Temperature analysis](TemperatureAnalysis.md)
12. [Decision analysis](DecisionAnalysis.md)
13. [Dataset scripts](DatasetScripts.md)
14. [Baseline effectiveness check](Baselines.md)
