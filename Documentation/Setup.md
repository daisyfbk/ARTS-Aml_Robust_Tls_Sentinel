# Setup: configuration, data and splits

This page describes the module-level setup executed when `ARTS/ARTS.py` is imported/run, before the `if __name__ == "__main__":` block that drives the pipeline stages.

## 1. Imports and headless logging

Libraries: `numpy`, `torch` (`nn`, `functional`, `optim`, `DataLoader`, `TensorDataset`), `sklearn` metrics and `GaussianMixture`, `pickle`, `multiprocessing`, `matplotlib` (with `matplotlib.use("Agg")`) and `seaborn`.

`_configure_reliable_file_logging_output()` is called at module level and configures logging for `nohup`:

- stdout/stderr reconfigured with `line_buffering=True`, `write_through=True`;
- `builtins.print` overridden to add `[YYYY-MM-DD HH:MM:SS]` and force `flush=True`;
- `faulthandler.enable(all_threads=True)`;
- `sys.excepthook` and `threading.excepthook` log unhandled exceptions.

## 2. Constants and environment overrides

### Run configuration

| Constant | Default | Env override | Meaning |
|---|---|---|---|
| `K` | 20 | - | packets per flow |
| `MALICIOUS_MIX_FRACTION` | 0.5 | `ARTS_MALICIOUS_MIX_FRACTION` | fraction of remaining malicious flows mixed into training - must be in `(0, 1]` |
| `MIX_SEED` | 7 | `ARTS_MIX_SEED` | local seed for drawing the mixed subset and per-batch augmentation intensities |
| `EPOCH_TOTAL_FLOWS` | 12500 | - | flows sampled per pre-training epoch |
| `PRETRAIN_BATCH_SIZE` | 256 | - | 48 batches - 12288 flows used (`drop_last`) |
| `PRETRAIN_MAX_EPOCHS` | 150 | `ARTS_PRETRAIN_EPOCHS` | maximum contrastive epochs |
| `SCORING_METHOD` | `gmm2_mean` | - | label-free scoring heuristic |
| `TARGET_FPR` | 0.01 | `ARTS_TARGET_FPR` | quantile level for threshold calibration |
| `CALIBRATION_MODE` | `benign_region_quantile` | - | label-free calibration mode (99th percentile of benign-component scores) |
| `DONOR_REFINEMENT_FROM_CLUSTER` | `False` | `ARTS_DONOR_REFINEMENT_FROM_CLUSTER=1` | optionally rebuild Phase 4 donors from the discovered benign region |
| `BENIGN_TEST_POOL_SIZE` | 10000 | - | never-seen benign test flows |
| `TEST_MALICIOUS_TARGET` | 2000 | - | never-seen malicious test flows |
| `VAL_BENIGN_POOL_SIZE` | 10000 | - | benign validation flows |
| `VAL_MALICIOUS_TARGET` | 2000 | - | malicious validation flows |

### Augmentation and obfuscation

| Constant | Value |
|---|---|
| `IDP_Q` | 0.45 |
| `INP_P` | 0.75 |
| `IBP_PB` | 0.45 |
| `APR_FACTOR_MIN` / `APR_FACTOR_MAX` | 0.05 / 12.0 |
| `AUG_PROB_MIN` / `AUG_PROB_MAX` | 0.75 / 1.0 (`ARTS_AUG_PROB_MIN`, `ARTS_AUG_PROB_MAX`) |
| `HANDSHAKE_LIMIT` | 8 |
| `ENABLE_PLOTS` | `True` |

TLS 1.3 record-size constants used by the protocol-aware obfuscations: `TLS13_MIN_ENC_LEN=17`, `TLS13_MIN_HS_ENC_LEN=18`, `TLS13_MAX_ENC_LEN=16401`, `TLS13_OVERHEAD=17`, `TLS13_CLOSE_NOTIFY=19`, `TLS13_CCS_LEN=1`, plus `BENIGN_SIZE_BUCKETS = [64, 128, 256, 512, 1024, 1380, 1460, 2048, 4096, 8192]`.

### Architecture constants

`BEHAVIOUR_EMBED_DIM=100`, `DYNAMIC_BEHAVIOUR_NUM_HEADS=10`, `DYNAMIC_BEHAVIOUR_NUM_LAYERS=4`, `DYNAMIC_BEHAVIOUR_DROPOUT=0.1`, `ENCODER_FEATURE_DIM=512`, `PROJECTION_DIM=128`, `PROJECTION_HIDDEN=256`.

## 3. Run tag and output directories

```python
RUN_TAG = (
    f"zerolabel_mix{MALICIOUS_MIX_FRACTION}"
    f"_ms{MIX_SEED}"
    f"_sc{SCORING_METHOD}"
)
```

With defaults: `zerolabel_mix0.5_ms7_scgmm2_mean`. The tag is appended to every output directory so that different configurations never overwrite each other:

- `TrainedModel_<RUN_TAG>/` (`model_dir`, relative to the working directory)
- `Data_<RUN_TAG>/` (`data_dir`, under the script directory)
- `TrainingGraphs_<RUN_TAG>/` (`GRAPHS_DIR`, suffixed at module level)

At the start of `__main__`, `ARTS_PRETRAIN_CHECKPOINT` is set to `TrainedModel_<RUN_TAG>/checkpoints/pretraining_latest.pt`, giving each run its own resume state.

## 4. Data loading

**Benign flows** are loaded at module level from six `.pkl` files under `Dataset/Data/`:

- CipherSpectrum: `aes-128-gcm`, `aes-256-gcm`, `chacha20-poly1305` flows;
- DoH benign, Real, Tranco.

Every file is read with the key `benign_flows`.

**Malicious flows**: **MetaSploit** is loaded from `Dataset/Data/ms/ms_flows.pkl` using the key `malicious_flows`.

## 5. Splitting

Global seed 42 is set on `random`, `numpy` and `torch` (plus CUDA). Local generators keep the allocation deterministic without disturbing the global RNG.

1. **Benign**: shuffled with seed 42 $\rightarrow$ first 10000 to test, next 10000 to validation, all remaining to training.
2. **Malicious test**: 2000 MetaSploit flows drawn with `random.Random(0)`, removed from the remainder.
3. **Malicious validation**: 2000 flows drawn with `random.Random(1)` from what remains, removed again.
4. **Training stream**:
   - `train_benign_pool` = every remaining benign flow;
   - `train_malicious_full` = every remaining MetaSploit flow;
   - `train_malicious_mixed` = `round(p * len(train_malicious_full))` flows drawn with `random.Random(MIX_SEED)` (at least 1 if any are available);
   - `train_malicious_unused` = the rest, exported for analysis only;
   - `training_pool = train_benign_pool + train_malicious_mixed`;
   - `background_traffic = training_pool`.

No label list is built for training: membership in `train_malicious_mixed` is only logged/exported. Evaluation labels are created in Phase 3 of `__main__`, solely for metrics.

## 6. Anti-leak guarantees

- Test flows are reserved before any training allocation and never used for fitting, scoring or donor pools.
- Validation flows are reserved next; they serve threshold calibration and reporting, never scorer fitting.
- Normalization statistics are computed on the label-free `training_pool`, not on benign-only traffic - requiring known-benign data would leak label information in deployment.
- The mixed malicious share in training is bounded by `MALICIOUS_MIX_FRACTION`; the scorer never sees which flows were mixed.
