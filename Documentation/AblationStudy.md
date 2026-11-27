# Ablation study

`ARTS/AblationStudy/ARTS_ablation_study.py` runs one-at-a-time ablations of the **current label-free** pipeline. Following the *Don't Repeat Yourself* principle, it does not duplicate the model: it imports `../ARTS.py` as a module (`arts`), temporarily monkey-patches its functions and restores every attribute in a `finally` block. The source file is never modified.

## Launch

```bash
cd ARTS/AblationStudy
python ARTS_ablation_study.py
```

There is no CLI: configuration is by constants at the top of the file. For background execution:

```bash
nohup python ARTS_ablation_study.py > AblationStudy.log 2>&1 &
```

## Directory layout and import mechanism

```
ARTS/
├── ARTS.py                              # Main pipeline (unchanged)
├── TrainedModel_<RUN_TAG>/              # Baseline encoder, scorer, stats and results
│   ├── ARTS_dictionary.pkl
│   ├── ARTS_pretrained.pth
│   ├── ARTS_model.pth
│   ├── ARTS_scorer.pkl
│   └── ARTS_results.pkl
└── AblationStudy/
    ├── ARTS_ablation_study.py           # The script
    ├── ARTS_ablation.log                # Execution log
    └── Outputs/                         # Results, checkpoints and plots
```

At startup the script resolves `SCRIPT_DIR` (its own folder), `PARENT_DIR` (`../`) and `OUTPUT_DIR` (`AblationStudy/Outputs`). It inserts `PARENT_DIR` into `sys.path`, changes the working directory there and imports `ARTS as arts` (lines 60–62). The data loading and deterministic split construction performed at module level in `ARTS.py` are inherited directly. `BASE_MODEL_DIR` points to `TrainedModel_<arts.RUN_TAG>/`. Dataset paths in `ARTS.py` are absolute from the repository root, so loading works regardless of the original working directory. Before the import, multiprocessing is forced to use the `fork` start method (where available) so that worker processes inherit the already-loaded datasets instead of re-importing them and duplicating memory.

## Internal architecture

The script is organized in five logical blocks:

1. **Variant registry** - `ABLATION_VARIANTS` maps 10 variant names to labels, descriptions, module switches and `scorer_mode`. `SELECTED_VARIANTS` runs all of them.
2. **Ablation hooks** - replacements for individual modules, augmentation branches and scorers.
3. **Phase 2–4 helpers** - pre-training dispatch, scorer fitting, label-free calibration and evaluation.
4. **Reporting** - grouped plots, heatmap and CSV summary.
5. **`main()`** - caching, multi-seed execution loop and outputs.

### Module replacements

| Helper | Effect |
|---|---|
| `_behaviour_generator_forward_no_transformer` | Returns only the initial linear projection `[batch, 20, 100]`, skipping positional encoding and the Transformer encoder. Used by `no_transformer` without changing the class types. |
| `_replace_encoder_mlp_with_linear` | Replaces the non-linear encoder MLP with a single `nn.Linear` of equal input/output size. Used by `no_encoder_mlp`. |
| `_gaussian_jitter_worker` | Normalizes flows and adds i.i.d. Gaussian noise (`sigma = 0.05`) instead of running C2-aware augmentation. Used by `no_c2_aug_and_hpo`. |
| `_noop_handshake_morphing` | Returns the flow unchanged. Used by `no_handshake_morph` and by `no_c2_aug_and_hpo`. |
| `_hpo_only_c2_aug` / `_hpo_only_worker` | Keep handshake morphing with the same probabilistic `scale` gate as `ARTS.c2_aware_augmentation_k20`, but skip all data-zone primitives. Used by `no_data_zone_aug` in Phase 2 only. |
| `GlobalCentroidScorer` | Unimodal scorer used by `no_gmm_scorer`: distance from the global training centroid, mapped to `[0,1]` with "higher = more malicious". The sign is deterministically `-1` (by definition of `gmm2_mean` the benign component is the one closest to `global_mean`), so the scorer never reads the base GMM. |
| `SingleGaussianScorer` | Fair unimodal control used by `no_gmm_scorer_mahalanobis`: one diagonal Gaussian fitted on all training embeddings, scored by temperature-scaled `-log p(h)`. |

### `apply_architecture_hooks(cfg)` and `apply_pretraining_aug_hooks(cfg)`

The one-at-a-time changes are split into two context managers with different lifetimes:

- **`apply_architecture_hooks(cfg)`** stays active for the **whole seed loop and Phase 4**: `use_transformer = False` replaces `DynamicBehaviourGenerator.forward`, and `use_nonlinear_mlp = False` wraps `ARTSModel.__init__` to swap `encoder_mlp`. Evaluation must use the same architecture as pre-training.
- **`apply_pretraining_aug_hooks(cfg)`** is opened **inside the seed loop, around `run_arts_phase2_pretraining(...)` only**, and is closed before Phase 3/4. It handles: `use_c2_aug = False` (generic Gaussian jitter), `use_handshake_morph = False` (no-op HPO only), and `use_data_zone_aug = False` (HPO-only augmentation with the original `scale` gate).

`arts.HANDSHAKE_LIMIT` is never modified. Setting it to `0` made `find_tls13_handshake_end` return `-1` for flows without a detected Client Finished, which silently disabled most data-zone augmentation as well: the no-op on `obfuscate_flow_handshake_padding` alone is sufficient to isolate HPO.

Closing the augmentation context before scoring is essential: `arts.complete_test` and `arts.obfuscate_flow_combined` resolve `obfuscate_flow_handshake_padding` as a module global at call time; leaving it monkeypatched during evaluation would silently disable the attacker's HPO in `Handshake_Morphing` and `Full_Combined`, making those rows incomparable with `full`. Because the context is re-entered for **every** seed, seeds 7 and 43 train the ablated model rather than `ARTS Full`. `evaluate_model_phase4` warns when those scenarios have exactly the same F1/recall/AUC as `Clean`, which is the signature of a disabled obfuscation. All original attributes are restored in `finally`, guaranteeing isolation between variants.

## Variants

Every variant removes or alters one component with respect to the complete `full` baseline. The registry order is the execution order. There is no CLI.

| Variant | What is removed or changed | Pre-training |
|---|---|---|
| `full` | Baseline: all components active | Seed 42 reuses `TrainedModel_<RUN_TAG>/ARTS_pretrained.pth`; seeds 7/43 are dedicated runs with tag `standard` |
| `no_contrastive` | Contrastive pre-training (Phase 2) - Fit the scorer on a randomly initialized encoder | None - Averages 10 random initializations (seeds 42–51) |
| `no_transformer` | Transformer encoder and positional encoding in the behaviour generator | Dedicated run at 150 epochs, weights in `Outputs/ARTS_pretrained_<RUN_TAG>_no_transformer_s<seed>.pth` |
| `no_encoder_mlp` | Non-linear encoder MLP (replaced by one linear projection) | Dedicated run, `..._no_encoder_mlp_s<seed>.pth` |
| `no_c2_aug_and_hpo` | **Both** data-zone C2-aware primitives and handshake morphing / HPO (only Gaussian jitter remains) | Dedicated run, `..._no_c2_aug_and_hpo_s<seed>.pth` |
| `no_data_zone_aug` | Data-zone primitives IDP/APR/INP/IBP only; HPO stays active | Dedicated run, `..._no_data_zone_aug_s<seed>.pth` |
| `no_handshake_morph` | Handshake morphing / HPO only; data-zone perturbations remain | Dedicated run, `..._no_handshake_morph_s<seed>.pth` |
| `no_gmm_scorer` | Two-component GMM - Unimodal distance score from the global training centroid (fixed `sign = -1`, no GMM access) | Reuses the `standard` encoder of the same seed |
| `no_gmm_scorer_mahalanobis` | Two-component GMM - Fair unimodal control: one diagonal Gaussian fitted on all training embeddings, temperature-scaled `-log p(h)` | Reuses the `standard` encoder of the same seed |
| `no_quantile_calib` | `benign_region_quantile` threshold calibration - Fixed threshold of 0.50 | Reuses the `standard` encoder of the same seed |

`RANDOM_INIT_SEEDS = list(range(42, 52))` applies to `no_contrastive`; `PRETRAIN_SEEDS = [42, 7, 43]` applies to every other variant (42 is the global init seed of the baseline encoder, 7 is `MIX_SEED`). `ABLATION_SCHEMA_VERSION = 7`: no result is migrated, because FPR is a new metric and every variant must be recomputed with the same definition. Valid pre-training weights are still reused, so the cost is Phase 3/4 only. Phase 2 pre-training uses `PRETRAIN_MAX_EPOCHS` (150) and `PRETRAIN_BATCH_SIZE` (256), matching `ARTS.py`.
`EXPECTED_PHASE4_STRATEGIES` lists the seven current scenarios (`Clean`, `IDP_Dummy`, `APR_Delay`, `INP_Noise`, `IBP_Benign`, `Handshake_Morphing`, `Full_Combined`).

## Calibration, evaluation and metrics

Per variant the script executes Phases 3 and 4 of the main pipeline:

1. **`fit_variant_scorer`** builds a `BenignRegionScorer` on the training-pool embeddings, or reuses the persisted one for `full` seed 42. For the two unimodal controls it additionally builds `GlobalCentroidScorer` (cosine distance from the global centroid, deterministic `sign = -1` without reading the GMM) or `SingleGaussianScorer` (one diagonal Gaussian, `-log p(h)` with anti-saturation temperature scaling).
2. **`calibrate_label_free_threshold`** scores the dedicated validation pool (`arts.val_benign_from_pool + arts.val_malicious_pool`, 10,000 benign + 2,000 malicious flows). For the GMM it computes the upper quantile of `val_scores[val_scores < 0.5]`. For the unimodal scorers (`calibration_mode = "full_quantile"`) it computes the `(1 - TARGET_FPR)` quantile on **all** validation scores: truncating at the median would give roughly the 49.5th percentile globally and an FPR of about 0.4. Under the benign-majority assumption the full quantile is a conservative bound on the benign FPR. Only `no_quantile_calib` substitutes a fixed 0.50 threshold. No label enters this step.
3. **`build_phase4_donor_pools`** creates the benign donor pools used by the obfuscations from `arts.train_benign_pool`, or from low-scoring training flows when `DONOR_REFINEMENT_FROM_CLUSTER` is enabled (falling back if fewer than 32 remain).
4. **`evaluate_model_phase4`** calls `arts.complete_test(..., graph_dir=None, score_fn=<capturing wrapper>, sources=...)`, so the evaluation uses exactly the same seven scenarios and the same scoring function as the main pipeline. The wrapper accumulates the scores emitted for each scenario; since benign flows precede malicious ones and obfuscation touches only malicious flows, the first `len(arts.test_benign_from_pool)` scores of each `len(test_flows)` block give the empirical `fpr = mean(scores >= threshold)`. The test pool is never used for calibration. If the captured count does not match `n_scenarios × len(test_flows)`, a warning is printed and FPR is left unset.

For each scenario the results store F1, recall, AUC, `fnr = 1 - recall`, `fpr` and `auc_oriented = max(AUC, 1 - AUC)` (useful when an ablation inverts the score sign). `no_contrastive` repeats the full pipeline for each of the 10 random initializations; every other variant repeats it for the 3 pre-training seeds. `aggregate_random_init_results` reports means and standard deviations across seeds and keeps every seed in `per_init`. For the obfuscation-mean plots, the error bars are the mean over scenarios of the per-scenario standard deviations, not the standard deviation of the aggregated mean.

## Plots and summary tables

`generate_ablation_plots` writes four 300-DPI PDF files into `Outputs/graphs/`:

| File | Content |
|---|---|
| `ablation_histogram_phase4_clean.pdf` | F1, FNR and FPR on the clean never-seen test set |
| `ablation_histogram_phase4_obfuscated.pdf` | Mean F1, FNR and FPR over the six obfuscation scenarios |
| `ablation_histogram_phase4_full_combined.pdf` | F1, FNR and FPR under `Full_Combined` |
| `ablation_heatmap_all_scenarios.pdf` | F1 heatmap, 10 variants × 7 scenarios |

`export_summary_csv` writes `Outputs/ablation_summary_<RUN_TAG>.csv` with one row per variant and scenario, including threshold, F1, recall, FNR, FPR, AUC, oriented AUC and their standard deviations. A human-readable summary with Clean FPR and Mean Obfuscation FPR is also printed at the end of the run.

## Execution, caching and fault tolerance

The script always runs all variants in registry order. A variant is loaded from cache when `Outputs/ARTS_results_<RUN_TAG>_<variant>.pkl` has `schema_version == 7`, the current `run_tag`, all seven expected scenarios with an `fpr` field, and the expected seed list (`42–51` for `no_contrastive`, `42, 7, 43` for all others). Variants that disable HPO/C2-aware augmentation (`no_handshake_morph`, `no_c2_aug_and_hpo`, `no_data_zone_aug`) additionally require `eval_hooks_restored == True`. **No result is migrated from older schemas**: FPR is a new metric, so all variants are recomputed while reusing valid pre-training weights. `FORCE_RERUN` is not available: remove the result file to force a recomputation.

- **Phase 2 checkpoints**: interrupted dedicated pre-trainings resume from `Outputs/checkpoints/pretrain_<RUN_TAG>_<tag>_s<seed>_latest.pt`. If a pre-training was run before schema 7 with the augmentation hooks applied only to the first seed, delete the `_s7` / `_s43` weights and checkpoints of `no_c2_aug_and_hpo`, `no_data_zone_aug` and `no_handshake_morph` before relaunching.
- **Random-initialization progress**: after each seed of `no_contrastive`, the row is saved to `Outputs/checkpoints/random_init_<RUN_TAG>_no_contrastive_s7.pkl` (the suffix is the schema version, so old progress is ignored). Completed seeds are skipped on relaunch and the file is removed once the variant is aggregated.
- **Intermediate weights**: dedicated encoder weights are stored under `Outputs/` with the `ARTS_pretrained_<RUN_TAG>_<tag>_s<seed>.pth` naming scheme. The old unsuffixed files (500-epoch pre-training) are deliberately ignored.
- **Final results**: `Outputs/ARTS_results_<RUN_TAG>_<variant>.pkl` per variant, plus the CSV and the four PDF figures described above.

Inputs are the dataset/splits inherited from `arts`, the baseline model in `TrainedModel_<arts.RUN_TAG>/`, the validation pool and the never-seen test pool. All outputs live under `ARTS/AblationStudy/Outputs/`.
