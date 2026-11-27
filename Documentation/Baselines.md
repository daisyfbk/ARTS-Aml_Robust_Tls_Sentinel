# Baseline effectiveness check

The scripts under `BaselinesEffectivenessCheck/` evaluate three classical detectors (C-BEHAV, C-CERT and LUCID) on the same zero-label splits and the same seven obfuscation scenarios as the main pipeline. None of them is invoked by `ARTS.py`.

All drivers read the splits from `ARTS/Data_zerolabel_mix0.5_ms7_scgmm2_mean/`, resolved **relative to the repository root** from `__file__`. The default can be overridden with `ARTS_SPLITS_DIR`; LUCID also accepts `LUCID_ARTS_SPLITS_DIR` and `-s/--splits_dir`. The folder must contain `Train.pkl`, `Val.pkl` and `Test.pkl`.

## Scope of the adaptations

The drivers were adapted so that they consume the same exported splits, feature conventions, preprocessing statistics and obfuscation scenarios as ARTS. The purpose is comparability, not a different detector:

- C-BEHAV keeps the same feature definition, training noise and classifiers as its reference implementation.
- C-CERT keeps the certificate-size surrogate feature, the empirical handshake-residual augmentation and the classical classifier families.
- LUCID keeps the same CNN family, loss, hyper-parameter search space and decision threshold as its reference implementation.

The adaptations do change the input pipeline, the split policy and the evaluation protocol. For LUCID they also change the instantiated input and kernel width, add a training-time augmentation mode and replace the training-selection driver, while adapting the optimizer call to current Keras APIs. None of these choices introduces a new model family, but they can affect the fitted weights and the measured scores. Every such choice is listed below so that the comparison with ARTS can be interpreted correctly.

Unlike ARTS, all three baselines are trained with ground-truth labels. The comparison is therefore a stress test of their decision features under obfuscation, not a like-for-like label-free comparison.

## `Barradas/C-BEHAV.py`

```bash
python BaselinesEffectivenessCheck/Barradas/C-BEHAV.py
```

It reads `Train.pkl` and `Test.pkl` and uses the keys `train_benign_pool`, `train_malicious_mixed`, `test_benign_from_pool` and `test_malicious_pool`.

Key settings: `N_PACKETS=10`, `PAD_VALUE=-1.0`, `USE_CBEHAV_TRAIN_NOISE=True`, `TRAIN_MALICIOUS_KEY="train_malicious_mixed"` (the alternative `train_malicious_full` is available by editing the constant). Features are built by `flows_to_cbehav_features`, training augmentation by `apply_cbehav_training_augmentation`, and scenario evaluation by `run_complete_obfuscation_test` in the shared `arts_obfuscations.py` module.

Two classifiers are trained: Decision Tree (`criterion="entropy"`, `max_depth=16`, `splitter="best"`, `class_weight=None`, `random_state=42`) and Random Forest (`n_estimators=70`, `max_depth=20`, `max_features="sqrt"`, `class_weight="balanced"`, `random_state=42`, `n_jobs=-1`). The seven scenarios are `Clean`, `IDP_Dummy`, `APR_Delay`, `INP_Noise`, `IBP_Benign`, `Handshake_Morphing` and `Full_Combined`; obfuscation is applied only to malicious flows, with donors rebuilt from `train_benign_pool` and seed 42. Results are written to `ARTS/Data_<RUN_TAG>/CBEHAV_obfuscation_results.pkl`.

### ARTS compatibility adaptations for C-BEHAV

The reference C-BEHAV implementation explored C2 detection over CSV exports with grouped cross-validation and fixed the winning hyperparameters. `C-BEHAV.py` reuses those settings instead of rerunning the search.

| Area | Reference implementation | ARTS-adapted driver |
|---|---|---|
| Data source | CSV exports of TLS 1.2/1.3 benign and C2 traffic | `Train.pkl` and `Test.pkl` exported by ARTS |
| Training split | CSV training frame with grouped split | `train_benign_pool` + `train_malicious_mixed`, the same training stream used by ARTS |
| Feature vector | `tls_b_0..9` followed by `tls_dir_0..9`, missing records `-1` | `flows_to_cbehav_features`: first 10 `length` values, then first 10 `direction` values, padding `-1` |
| Training noise | `noncentral_chisquare(3, 10) - 10` on the first 10 columns only, seed 42, noisy plus clean copies | `apply_cbehav_training_augmentation` reproduces the same mask, draw, concatenation and shuffle |
| Classifiers | Decision Tree and Random Forest with the parameters selected by the search | The same hyperparameters - `random_state=42` is explicit for the tree and `n_jobs=-1` for the forest (seeding and runtime only) |
| Decision rule | `predict()` at the scikit-learn default threshold | The same rule - `predict_proba()` is used only for AUC |
| Evaluation | Multiple per-dataset CSV test sets | Reserved ARTS test pool: `test_benign_from_pool` + `test_malicious_pool` |
| Obfuscation | Added by the ARTS-adapted driver | Seven ARTS Phase 4 scenarios, applied only to malicious flows, with donor pools rebuilt from `train_benign_pool` |
| Output | Printed tables and cross-validation summaries | F1, recall and AUC per scenario, saved to `CBEHAV_obfuscation_results.pkl` |

What stays unchanged: the 20-dimensional feature layout, the `-1` padding, the chi-square noise construction, the two model families and all selected hyperparameters. Only the data source, split policy and evaluation protocol were adapted for comparability with ARTS.

## `Barradas/C-CERT.py`

```bash
python BaselinesEffectivenessCheck/Barradas/C-CERT.py
```

C-CERT reduces a TLS flow to a single feature: the estimated length of the certificate chain in the TLS 1.3 server flight. `estimate_tls13_cert_size` sums the encrypted server-to-client payloads between ServerHello and the handshake end, subtracts `NON_CERT_HS_OVERHEAD = 150.0` for the non-certificate handshake messages and clamps the result at zero; flows with fewer than three records get `PAD_VALUE = -1.0`. `flows_to_ccert_features` therefore returns an `(N, 1)` matrix.

The reference training augmentation is preserved: `apply_ccert_training_augmentation` subtracts a random residual from `DIFF_LIST` (empirical Curl handshake residuals) from flows with a valid certificate, concatenates the perturbed copies with the originals and shuffles with seed 42 (`USE_CCERT_TRAIN_AUG = True`). Two classifiers are trained: Decision Tree (`criterion="gini"`, `max_depth=1`, `class_weight="balanced"`, `random_state=42`) and Random Forest (`n_estimators=40`, `max_depth=5`, `criterion="entropy"`, `class_weight="balanced"`, `random_state=42`, `n_jobs=-1`).

Evaluation reuses the same `run_complete_obfuscation_test` helper and the same seven scenarios as C-BEHAV, with `TRAIN_MALICIOUS_KEY = "train_malicious_mixed"` and the reserved test pool. Results are written to `ARTS/Data_<RUN_TAG>/CCERT_obfuscation_results.pkl`.

### ARTS compatibility adaptations for C-CERT

| Area | Reference implementation | ARTS-adapted driver |
|---|---|---|
| Data source | TLS certificate chains captured from original Curl experiments | `Train.pkl` / `Test.pkl` exported by ARTS |
| Feature | Empirical certificate size residual | `estimate_tls13_cert_size` on TLS 1.3 record lengths, with fixed non-certificate overhead |
| Training augmentation | Subtraction of a sampled `DIFF_LIST` residual | The same residual pool and concatenation, with `np.random.default_rng(0)` |
| Classifiers | Shallow tree and forest selected by the reference study | The same families and hyperparameters |
| Evaluation | Per-dataset test sets | Reserved ARTS test pool, seven Phase 4 scenarios, obfuscation only on malicious flows |
| Output | Printed tables | F1, recall and AUC per scenario in `CCERT_obfuscation_results.pkl` |

## `Barradas/arts_obfuscations.py`

Shared module imported by both Barradas drivers. It contains the TLS 1.3 record-size constants, the benign and benign-handshake donor-pool builders, the seven obfuscation strategies and `run_complete_obfuscation_test`, which trains/evaluates the given model dictionary and prints the summary table. Its augmentation constants mirror `ARTS.py`: `K=20`, `HANDSHAKE_LIMIT=8`, `IDP_Q=0.45`, `INP_P=0.75`, `IBP_PB=0.45`, `APR_FACTOR_MIN=0.05`, `APR_FACTOR_MAX=12.0`. The adjacent `04-C-BEHAV.ipynb` is the historical notebook of the reference implementation and is not part of the ARTS pipeline.

## `Lucid/lucid_cnn.py`

```bash
python BaselinesEffectivenessCheck/Lucid/lucid_cnn.py --train --train_mode augmented --aug_malicious_ratio 0.5
python BaselinesEffectivenessCheck/Lucid/lucid_cnn.py -r -m ./output/20t-3n-<run-tag>-LUCID.h5
python BaselinesEffectivenessCheck/Lucid/lucid_cnn.py -s /path/to/splits --max_train_flows 1000 --train arts
```

TensorFlow/Keras baseline adapted to ARTS. `--splits_dir` defaults to `ARTS_SPLITS_DIR` (override with `LUCID_ARTS_SPLITS_DIR` or `-s/--splits_dir`) and must contain `Train.pkl`, `Val.pkl` and `Test.pkl`. `flows_to_lucid_array` produces `(N, 20, 3, 1)` arrays from `log1p(length)`, `log1p(iat)` and direction.

`--train`/`-t` takes an optional value (`arts` by default). In clean mode it trains on the raw ARTS splits; in augmented mode (`--train_mode augmented`) a configurable fraction of malicious flows is replaced by dual-branch ARTS-style augmented views. The ratio must lie in `(0, 1)` (`--aug_malicious_ratio`, default `0.5`); `--augment_val` applies the same split to the validation malicious pool and is enabled by default (`--no_augment_val` / `--no-augment_val` to disable). Augmented model names get an `-aug<ratio>` suffix.

Other CLI options: `-e/--epochs` (default 1000), `-cv`, `-a`, `-v`, `-p`, `-pl`, `-i`, `-m`, `-y`, `-s/--splits_dir`, `-r/--robustness`, `--max_train_flows`. Outputs: `./output/20t-3n-<run_tag>-LUCID.h5` and `.csv` for training, `./output/robustness-<timestamp>.csv` for robustness. `run_robustness_scenarios` uses seed 1, a `>0.5` decision threshold and the same seven scenarios. `--predict_live` requires `lucid_dataset_parser`, which is absent; the script exits with an error if requested.

The adjacent `README.md` is the **upstream LUCID README** (Python 3.9/TF 2.7.1). It documents an HDF5 workflow and a dropout grid of `[None, 0.5]`. Both the reference implementation and the ARTS-adapted driver actually use `[None, 0.2]`. The local integration is documented below.

### ARTS compatibility adaptations for LUCID

| Area | Reference implementation | ARTS-adapted driver |
|---|---|---|
| Data source | Preprocessed HDF5 files produced by the upstream PCAP parser | Exported ARTS splits `Train.pkl`, `Val.pkl`, `Test.pkl` - The parser remains optional and is used only by live prediction |
| Input shape | `(N, time_window, max_flow_len, 1)`, with both dimensions inferred from the HDF5 filename | `(N, 20, 3, 1)`: 20 records, three ARTS features, one channel |
| Conv2D kernel | `(3, max_flow_len)` because `kernel_col = X_train.shape[2]` | `(3, 3)` because the third dimension is now the number of ARTS features |
| Preprocessing | `load_dataset` plus upstream min/max scaling and padding | ARTS `normalization_stats`: z-score of `log1p(length)` and `log1p(iat)`, raw `direction` - Missing records remain zero |
| Training data | Dataset-specific HDF5 training/validation files | `train_benign_pool` + `train_malicious_mixed` and `val_benign_from_pool` + `val_malicious_pool`, optionally with ARTS-style augmented malicious views |
| Hyper-parameter grid | Learning rate `[0.1, 0.01]`, batch size `[1024, 2048]`, kernels `[32, 64]`, regularization `[None, 'l1']`, dropout `[None, 0.2]` | The same values - Only the driver that evaluates them changes |
| Search driver | `KerasClassifier` + `GridSearchCV`, `refit=True` | `_evaluate_grid_config` + `train_best_model` with `ProcessPoolExecutor`, followed by a refit on the full ARTS training split |
| Cross-validation semantics | CV folds managed by `GridSearchCV` - With `-cv <= 1` a single all-data split and the external HDF5 validation set for early stopping | `StratifiedKFold(shuffle=True, random_state=SEED)` on the ARTS training split - With `-cv <= 1` the full training split provides the validation signal |
| Optimizer call | `Adam(..., epsilon=None, decay=0.0, amsgrad=False)` | `Adam(..., beta_1=0.9, beta_2=0.999, amsgrad=False)` - `epsilon=None` selected the backend default and `decay=0.0` disabled decay, so the effective configuration is preserved |
| Model naming | `<time_window>t-<max_flow_len>n-<dataset>-LUCID` | `20t-3n-<run_tag>-LUCID`, with `-aug<ratio>` in augmented mode |
| Robustness | Dataset-specific perturbations | The seven Phase 4b scenarios of `ARTS.py`, via `arts_obfuscations.py` |
| Metrics | Accuracy and F1 | Accuracy, F1, TPR, FPR, TNR, FNR and AUC per scenario |
| Split selection | Dataset folders passed to `--train` | `--splits_dir` / `LUCID_ARTS_SPLITS_DIR`, `--train arts` |

#### Data loading and conversion

- `ARTS_SPLITS_DIR` defaults to `ARTS/Data_zerolabel_mix0.5_ms7_scgmm2_mean` relative to the repository root. Override it with `ARTS_SPLITS_DIR`, `LUCID_ARTS_SPLITS_DIR` or `-s/--splits_dir`.
- `load_arts_split(filename, splits_dir=None)` reads one of these pickles and raises `FileNotFoundError` when it is missing.
- `flows_to_lucid_array(flows, normalization_stats, flow_len=ARTS_FLOW_LEN)` produces a `(N, 20, 3, 1)` `float32` array:

  | Channel | Value |
  |---|---|
  | 0 | `z-score(log1p(length))` using ARTS `mean_len` / `std_len` |
  | 1 | `z-score(log1p(iat))` using ARTS `mean_iat` / `std_iat` |
  | 2 | packet `direction` (`+1` / `-1`) |

  Missing records remain zero, matching the padding of `ARTS.py`. The last axis is the channel dimension expected by the Conv2D layers.
- `build_arts_dataset(split, benign_key, malicious_key, normalization_stats)` assembles `X`, `y` and the raw flows from the ARTS keys listed above.
- `ARTS_FLOW_LEN = 20` and `ARTS_FEATURE_COUNT = 3` replace the upstream `MAX_FLOW_LEN = 100` and time-window assumptions for ARTS data. `util_functions.py` also defines `SEED = 1`, `MAX_FLOW_LEN = 100` and `TIME_WINDOW = 10`, but they are not used for the ARTS arrays.

#### Training changes

- `-t/--train` is an optional-argument option (`nargs='?', const='arts'`): `--train arts` trains on the ARTS splits. Other dataset names are not supported by this path.
- The hyper-parameter grid is defined in `hyperparamters`: learning rate `[0.1, 0.01]`, batch size `[1024, 2048]`, kernels `[32, 64]`, regularization `[None, 'l1']` and **dropout `[None, 0.2]`**. The upstream README still documents `0.5`.
- `_evaluate_grid_config` evaluates a single configuration on one CPU core, optionally with `StratifiedKFold` cross-validation (`-cv/--cross_validation`), using `EarlyStopping(patience=10)` on validation loss.
- `train_best_model` evaluates the whole grid in parallel with a `ProcessPoolExecutor` (`spawn` context, one thread per worker, GPUs hidden from workers via `CUDA_VISIBLE_DEVICES=-1`), then refits the best configuration on the full training split with GPU/CPU resources available.
- In augmented mode, `split_and_augment_malicious_flows` divides the malicious flows according to `--aug_malicious_ratio` and calls `augment_flow_contrastive_style` (imported from `arts_obfuscations.py`) on the selected fraction; `build_augmented_lucid_arrays` concatenates benign, clean and augmented malicious flows with matching labels. The same operation can be applied to the validation malicious pool (`--augment_val`, default on).
- `--max_train_flows` optionally subsamples the training flows (useful for smoke tests).
- The model name is derived from the `run_tag` stored in `Train.pkl`, producing `./output/20t-3n-<run-tag>-LUCID.h5` and the matching `.csv` with validation metrics and selected hyper-parameters.

#### Robustness evaluation

`run_robustness_scenarios()` (invoked with `-r/--robustness`) replaces the upstream per-dataset tests with the ARTS Phase 4b protocol:

1. It imports `arts_obfuscations.py`, a literal copy of the ARTS obfuscation functions with identical constants (`K = 20`, `HANDSHAKE_LIMIT = 8`, `IDP_Q = 0.45`, `INP_P = 0.75`, `IBP_PB = 0.45`, `APR_FACTOR_MIN = 0.05`, `APR_FACTOR_MAX = 12.0`) and TLS 1.3 record-size limits.
2. It loads the ARTS `Train.pkl` and `Test.pkl`, builds the test arrays from `test_benign_from_pool` + `test_malicious_pool`, and rebuilds the donor pools from `train_benign_pool` (`build_benign_pool(..., num_samples=100)` and `build_benign_handshake_pool(...)`), exactly as in ARTS Phase 4.
3. It evaluates seven scenarios: `Clean`, `IDP_Dummy`, `APR_Delay`, `INP_Noise`, `IBP_Benign`, `Handshake_Morphing` (current handshake probabilities: 0.90 padding, 0.90 coalescing/splitting, 0.65 chaff, 0.50 CCS toggle, 0.75 post-handshake chaff) and `Full_Combined`.
4. Obfuscation is applied **only to malicious flows**. Benign flows are untouched. Both `random` and `numpy.random` are reseeded with `ROBUSTNESS_SEED = 1` before each scenario for reproducibility.
5. Predictions use the standard LUCID threshold `> 0.5`. For each scenario the script reports samples, packets, accuracy, F1, TPR, FPR, TNR, FNR and AUC, printing them and appending a row to `./output/robustness-<timestamp>.csv`.

#### Command-line interface

| Option | Local behavior |
|---|---|
| `-t`, `--train` | Start training on the ARTS splits (`arts`) - No dataset folder is required |
| `-e`, `--epochs` | Maximum epochs per grid configuration (default 1000) |
| `-cv`, `--cross_validation` | Number of stratified CV folds (0 disables CV) |
| `-s`, `--splits_dir` | Folder containing `Train.pkl`, `Val.pkl`, `Test.pkl` |
| `-r`, `--robustness` | Run the seven ARTS obfuscation scenarios |
| `-m`, `--model` | Model `.h5` to evaluate - If omitted for `-r`, the newest `.h5` in `./output/` is used |
| `--max_train_flows` | Optional cap on the number of training flows |
| `--train_mode` | `clean` (default) or `augmented` ARTS-style training views |
| `--aug_malicious_ratio` | Fraction of malicious flows to augment in augmented mode (default 0.5, must be in `(0, 1)`) |
| `--augment_val` / `--no_augment_val` | Apply the same augmentation split to validation malicious flows (default on) |
| `-p`, `--predict` | HDF5 prediction path from upstream LUCID (unchanged) |
| `-pl`, `--predict_live` | Requires `lucid_dataset_parser`, which is **absent** locally: the script exits with an error if this option is used |

The parser import is wrapped in `try/except ImportError`, so the adapted script runs without the upstream PCAP parser. Only the live-prediction path depends on it. Results of the current runs are in `BaselinesEffectivenessCheck/Lucid/LucidResults.log`.

#### What stays unchanged in LUCID

- The layer sequence in `Conv2DModel`: `Conv2D` → optional `Dropout` → `ReLU` → `GlobalMaxPooling2D` → `Flatten` → `Dense(1, sigmoid)`. The instantiated kernel width follows the three ARTS features, as shown in the table.
- The loss (`binary_crossentropy`), the Adam optimizer family, `PATIENCE = 10`, `DEFAULT_EPOCHS = 1000` and the whole hyper-parameter grid.
- The `> 0.5` decision threshold and the use of seed 1.
- The reference implementation (`lucid_cnn_original.py`) is left untouched - All changes are local to the ARTS driver and its helpers.

## Support modules

- `Barradas/arts_obfuscations.py`: shared obfuscation definitions and test driver used by C-BEHAV and C-CERT. Constants match `ARTS.py`.
- `Lucid/arts_obfuscations.py`: literal copy of the ARTS Phase 4 obfuscations, imported by `lucid_cnn.py::run_robustness_scenarios` and by the augmented training path.
- `Lucid/util_functions.py`: generic LUCID preprocessing helpers (`load_dataset`, `scale_linear_bycolumn`, `normalize_and_padding`, `padding`, ...), with constants `SEED=1`, `MAX_FLOW_LEN=100`, `TIME_WINDOW=10`, `TRAIN_SIZE=0.90`. `lucid_cnn.py` overrides the flow length to 20 for ARTS data.
