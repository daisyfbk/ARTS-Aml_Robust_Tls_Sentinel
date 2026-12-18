# Sensitivity analysis

`ARTS/Sensitivity/run_phase4_plots_sensitivity.py` reloads a trained model and scorer and reproduces Phase 4 calibration, robustness evaluation and parameter sweeps. It imports `ARTS.py` as `arts` and uses the same `RUN_TAG` conventions. Re-running it regenerates all sensitivity curves, heatmaps, confusion matrices and distribution plots. All figures are PDF (300 dpi).

## Launch

```bash
cd ARTS/Sensitivity
python run_phase4_plots_sensitivity.py
```

There is no CLI. Model, dictionary and scorer are resolved from `TrainedModel_<RUN_TAG>/`, where `RUN_TAG` defaults to `arts.RUN_TAG` (the artifacts of the current `ARTS.py` run). Set `ARTS_SENSITIVITY_RUN_TAG` to consume another reference, e.g. `zerolabel_mix0.5_ms7_scgmm2_mean_t0p15`.

| Setting | Default | Meaning |
|---|---|---|
| `SENSITIVITY_ANALYSIS` | `True` | run the Phase 4d sweeps at all |
| `RUN_PER_MODULE_SWEEPS` | `True` | also run the per-module sensitivity curves |
| `ARTS_SENSITIVITY_SPLIT` | `test` | pool used for the Phase 4d metrics (`test` or `val`); Phase 4a calibration always uses the validation set |
| `ACTIVATION_VALUES` | `[0.05, 0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.95, 1.00]` | activation values in the 2-D grid |
| `GLOBAL_INTENSITIES` | `[0.25, 0.50, 0.75, 1.00, 1.25]` | global intensity multipliers in the 2-D grid |
| `PLOT_ALL_GRID_CASES` | `False` | confusion matrices/distributions for every grid cell instead of `intensity = 1.00` only |
| `PLOT_PER_MODULE_CELL_DETAILS` | `False` | per-cell confusion matrices/distributions for each per-module sweep point |

## Workflow

1. **Inputs.** From `TrainedModel_<RUN_TAG>/` (lines 54–92, `RUN_TAG` overridable via `ARTS_SENSITIVITY_RUN_TAG`): `ARTS_dictionary.pkl`, `ARTS_model.pth` or `ARTS_pretrained.pth`, and `ARTS_scorer.pkl`.
2. **Phase 4a - threshold calibration.** `load_fitted_scorer` (lines 110–145) loads the persisted `BenignRegionScorer`. `build_phase4_donor_pools` (lines 148–178) rebuilds the benign-only donor pools. The validation pool (`val_benign_from_pool` + `val_malicious_pool`, 10,000 benign + 2,000 malicious) is scored and the same label-free rule as the main pipeline is applied: scores are cast back to `float32` and the quantile is taken over `val_scores[val_scores < 0.5]`, i.e. the scores assigned to the benign GMM component (lines 806–817). This makes the threshold bit-for-bit identical to `ARTS.py`. Score distributions with the threshold and the validation confusion matrix are saved as PDF.
3. **Phase 4b - robustness tests.** `arts.complete_test(..., graph_dir=OUTPUT_DIR, score_fn=scorer.score_batch, sources=test_sources)` (lines 855–866) evaluates the seven scenarios `Clean`, `IDP_Dummy`, `APR_Delay`, `INP_Noise`, `IBP_Benign`, `Handshake_Morphing` and `Full_Combined` on the never-seen test pool. See [Robustness and evaluation](RobustnessWildTest.md).
4. **Phase 4d - parameter sweeps.** Scaled obfuscation (`scaled_obfuscation`, lines 249–261), training-style augmentation (`training_style_augmentation`, lines 264–322), activation grid (`run_activation_grid`, lines 384–435), scaled Full Combined (`scaled_full_combined`, lines 441–554) and per-module curves (`run_per_module_sensitivity`, lines 557–760).

Plotting and normalization are delegated to the ARTS helpers. `arts.GRAPHS_DIR` is redirected to `Sensitivity/Graphs`, so every PDF produced by ARTS lands in the structure below.

## Phase 4d: augmentation parameters in the current `ARTS.py`

The augmentation pipeline uses `AUG_PROB_MIN = 0.75` and `AUG_PROB_MAX = 1.00` as the **per-batch activation probability** drawn in `run_contrastive_pretraining_with_recycling`. In `augmented_normalized_worker` this `act_prob` modulates:

- the activation gates of each module (`np.random.rand() < act_prob`), and
- the intensities: `eff_inp_p = INP_P * act_prob`, `eff_idp_q = IDP_Q * act_prob`, `eff_ibp_pb = IBP_PB * act_prob`, the APR bounds and the `scale` argument of `c2_aware_augmentation_k20`.

The configured maxima `IDP_Q = 0.45`, `INP_P = 0.75`, `IBP_PB = 0.45`, `APR_FACTOR_MIN = 0.05`, `APR_FACTOR_MAX = 12.0` are also the defaults used by `complete_test`, i.e. the reference attacker strength.

### The two sweep axes

| Axis | Meaning | Values |
|---|---|---|
| Activation intensity | Per-batch `act_prob` passed to the same augmentation logic used in pre-training; it opens the module gates and scales the configured maxima | `[0.05, 0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.95, 1.00]` |
| Global obfuscation intensity | Multiplier applied to the configured maxima *before* `act_prob` is applied | `[0.25, 0.50, 0.75, 1.00, 1.25]` (`1.00` = ARTS defaults, `1.25` is an out-of-training stress test) |

The axes are **partially coupled but not redundant**: `act_prob` both opens the module gates (`np.random.rand() < a`, `0.6a`, `0.5a`, ...) and scales the configured maxima, so the per-record strength of the gated modules grows roughly as `P_max × intensity × a²`. Equal products `intensity × a` therefore do **not** give the same perturbation: for example `(0.5, 1.0)` and `(1.0, 0.5)` share the same scaled maximum but have different activation gates. The 10 × 5 cells are not near-duplicates; the grid separates *how strong* the modules are (intensity) from *how often* they fire (activation).

Low activation values (`< 0.75`) are outside the training distribution: they are useful as a stress test, while the shaded band `[AUG_PROB_MIN, AUG_PROB_MAX]` in the slice plots marks the regime actually seen during pre-training. The grid defaults to the test pool (the split reported in the paper). Set `ARTS_SENSITIVITY_SPLIT=val` to avoid test-set peeking during exploratory runs. Phase 4a calibration always uses the validation set to keep the threshold label-free and test-independent. For each grid cell the augmentation is applied to malicious flows only (benign flows are untouched) with a deterministic seed per cell, and the resulting flows are scored with the frozen encoder + fitted scorer.

### Per-module sweeps

`RUN_PER_MODULE_SWEEPS = True` also runs one-at-a-time sweeps on the selected split, using the current inference functions:

| Parameter | Sweep values |
|---|---|
| C2-Aware augmentation (`scale`) | `[0.05, 0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.95, 1.00]` |
| IDP (dummy packets) | `q` in `[0.00, 0.10, 0.20, 0.30, 0.45, 0.60, 0.75, 0.90, 1.00]` |
| INP (noise padding) | `p` in `[0.00, 0.15, 0.30, 0.45, 0.60, 0.75, 0.85, 1.00]` |
| IBP (benign packets) | `p_b` in `[0.00, 0.10, 0.20, 0.30, 0.45, 0.60, 0.75, 0.90, 1.00]` |
| HPO (handshake morphing) | multiplier `v` in `[0.00, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.00]` applied to the defaults of `obfuscate_flow_handshake_padding`, i.e. `(0.50, 0.60, 0.65, 0.40, 0.30, 0.45)`; `v=1` is the ARTS default |
| APR (altered packet rate) | max IAT scale factor in `[1.0, 2.0, 4.0, 6.0, 9.0, 12.0, 15.0]`; the min is interpolated so that `v=12` gives the default pair `(0.05, 12.0)` |
| Full Combined | global activation factor `alpha` in `[0.00, 0.20, 0.40, 0.60, 0.80, 1.00]`; `alpha=1` reproduces evaluation scenario 7 exactly |

The Full Combined sweep uses `scaled_full_combined`, which multiplies every configured probability of `obfuscate_flow_combined` by a single factor: `alpha=1` reproduces scenario 7 verbatim, `alpha=0` returns the unmodified flow.

Donor pools are deliberately split in two:

- the **activation grid** and the **C2-Aware 1-D sweep** reproduce Phase-2-style augmentation: `training_style_augmentation` and `c2_aware_augmentation_k20` read the global `arts.worker_benign_pool` / `arts.worker_handshake_pool`, rebuilt from the unlabeled (contaminated) `training_pool`;
- the **IBP, HPO and Full Combined 1-D sweeps** are Phase 4 evasion scenarios, so they receive the benign-only `benign_pool` / `handshake_pool` from `build_phase4_donor_pools` explicitly, exactly like scenarios 5, 6 and 7 of `complete_test`.

The per-module curves are parametric stress tests: only the marked default points coincide with ARTS.py.

## Outputs

All generated plots are saved under `ARTS/Sensitivity/Graphs/`:

```
Graphs/
├── calibration_scores_SD.pdf          # Validation score distributions + threshold
├── confusion_matrix_Calibration_Validation.pdf
├── ConfusionMatrices/                 # Per-scenario / per-sweep confusion matrices
├── Distributions/                     # Per-scenario / per-sweep score histograms
└── Sensitivity/
    ├── grid_heatmap_f1.pdf
    ├── grid_heatmap_recall.pdf
    ├── grid_heatmap_auc.pdf
    ├── grid_activation_intensity_*.pdf
    ├── grid_metrics.csv               # One row per grid cell
    ├── per_module_sensitivity.csv
    └── sensitivity_<parameter>.pdf     # Per-module curves
```
