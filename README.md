# ARTS — AML Robust TLS Sentinel

ARTS is a **fully label-free** detector of malicious command-and-control (C2) traffic over TLS 1.3. It uses only observable flow metadata — packet length, inter-arrival time (IAT) and direction of the first 20 TLS records — and requires no packet decryption.

No ground-truth label enters normalization, contrastive pre-training, scoring or threshold calibration. Labels exist only on reserved validation/test pools, where they are used to report metrics.

The repository also contains:

- an effectiveness check of three classical detectors (C-BEHAV, C-CERT, LUCID) on the same splits and obfuscation scenarios;
- sensitivity, temperature-robustness, post-hoc decision and ablation analyses;
- PCAP-to-PKL dataset converters, with licensing and citation notes;
- the LaTeX sources of the related paper.

---

## Method

### Architecture

1. **Dynamic Behaviour Generator** — linear projection `3 → 32 → 100` (GELU + LayerNorm), sinusoidal positional encoding and 4 Transformer layers (10 heads, dropout 0.1), producing a contextual behaviour matrix of shape `(20, 100)`.
2. **Encoder MLP** — global max pooling over the 20 record positions, then `Linear(100 → 512)`, LayerNorm, ReLU and Dropout(0.2). The 512-d embedding is L2-normalized.
3. **Projection head** — `Linear(512 → 256) → ReLU → Linear(256 → 128)`, used only during contrastive pre-training and discarded before scoring.
4. **Benign-region scorer** — a 2-component diagonal Gaussian mixture fitted once on the training embeddings. The benign component is identified by the `gmm2_mean` heuristic (centroid closest to the global mean under the benign-majority assumption). The score is `expit((log-odds − logit_center) / logit_scale)`, with the scale fitted label-free to avoid posterior saturation.
5. **Decision rule** — flag a flow when `score ≥ θ`, where `θ` is the `(1 − TARGET_FPR)` quantile of validation scores assigned to the benign component (`s < 0.5`), with `TARGET_FPR = 0.01`.

### Pipeline

| Phase | What happens | Stable entry point |
|---|---|---|
| 0 — Setup | Load flows, reserve disjoint test/validation pools, build the label-free training stream, configure logging and `RUN_TAG` | module-level code in `ARTS/ARTS.py` |
| 1 — Normalization | `log1p` + z-score statistics computed on the mixed training pool; flows become `(20, 3)` tensors | `build_normalization_stats`, `normalize_flow_features`, `precompute_normalized_flows` |
| 2 — Contrastive pre-training | Symmetric NT-Xent (InfoNCE) loss on original/augmented views of the same flow; encoder then frozen | `run_contrastive_pretraining_with_recycling`, `contrastive_loss` |
| 3 — Label-free scoring | Embed flows with the frozen encoder, fit the 2-component GMM, compute logit-scaled scores | `BenignRegionScorer`, `fit_scorer_on_training_pool` |
| 4 — Calibration and evaluation | Benign-region quantile threshold, then 7 scenarios on never-seen flows | `complete_test` |
| 5 — Saving | Tagged model, scorer, statistics, results and exported splits | final block of `__main__` |

Data pools: 10,000 benign + 2,000 MetaSploit flows for test, the same for validation, and all remaining benign flows plus 50% of the remaining MetaSploit flows (seed 7) for training. The malicious share in training is used only to contaminate the stream; the scorer is never told which flows were mixed.

### Augmentation and obfuscation

Training-time augmentation (raw packets, before normalization) uses a protocol-aware C2-aware base view plus handshake morphing (HPO), IDP, APR, INP and IBP. A per-batch activation probability is drawn from `U[0.75, 1.0]`; configured maxima are `IDP_Q = 0.45`, `INP_P = 0.75`, `IBP_PB = 0.45` and APR IAT factors in `[0.05, 12.0]`.

Evaluation applies seven scenarios to the never-seen test pool; obfuscations touch malicious flows only:

`Clean` · `IDP_Dummy` · `APR_Delay` · `INP_Noise` · `IBP_Benign` · `Handshake_Morphing` · `Full_Combined`

### Key configuration

| Parameter | Default |
|---|---|
| `K` / `HANDSHAKE_LIMIT` | 20 / 8 |
| `TEMPERATURE` | 0.15 |
| `MALICIOUS_MIX_FRACTION` / `MIX_SEED` | 0.5 / 7 |
| `PRETRAIN_MAX_EPOCHS` | 150 |
| `EPOCH_TOTAL_FLOWS` / `PRETRAIN_BATCH_SIZE` | 12,500 / 256 (12,288 used with `drop_last`) |
| `SCORING_METHOD` | `gmm2_mean` |
| `CALIBRATION_MODE` / `TARGET_FPR` | `benign_region_quantile` / 0.01 |
| `RUN_TAG` | `zerolabel_mix0.5_ms7_scgmm2_mean` |

Most thresholds can be overridden with `ARTS_*` environment variables; see [Setup](Documentation/Setup.md).

### Results and analyses

- Final run: validation AUC `0.9995`, calibrated threshold `θ ≈ 0.2146` (`logit_scale ≈ 693.6`). On the never-seen test pool, F1 ranges from `0.9762` to `0.9790` across the seven scenarios; the clean F1 is `0.9767`. The label-trained Barradas baselines drop to F1 ≤ 0.45 under handshake morphing and ≤ 0.32 under the combined attack.
- [Temperature robustness](Documentation/TemperatureAnalysis.md): 5 temperatures (`0.01, 0.02, 0.15, 3, 10`) and 9 trainings. `τ = 0.15` is a representative default, not an argmax; no significance test is used.
- [Sensitivity](Documentation/SensitivityAnalysis.md): a 10 × 5 activation/intensity grid plus one-at-a-time per-module sweeps, on validation by default.
- [Decision analysis](Documentation/DecisionAnalysis.md): post-hoc sweeps of `θ` and GMM `reg_covar`, with encoder and scorer frozen.
- [Ablation study](Documentation/AblationStudy.md): 10 one-at-a-time variants (no contrastive pre-training, no Transformer, no encoder MLP, no C2-aware/HPO/data-zone augmentation, two unimodal scorers, fixed threshold).

---

## Repository layout

```text
.
├── ARTS/                              # Label-free pipeline and analyses
│   ├── ARTS.py                        # Main entry point
│   ├── AblationStudy/                 # 10-variant ablation driver
│   ├── DecisionAnalysis/              # Threshold and GMM refit sweeps
│   ├── TemperatureAnalysis/           # Temperature robustness check
│   ├── Sensitivity/                   # Phase 4 sensitivity sweeps
│   ├── Data_<RUN_TAG>/                # Exported Train/Val/Test splits
│   └── TrainingGraphs_<RUN_TAG>/      # Confusion matrices and distributions
├── BaselinesEffectivenessCheck/
│   └── Barradas/                      # C-BEHAV.py, C-CERT.py, shared obfuscations
├── Dataset/
│   ├── ArtsScriptDatasets/            # PCAP → PKL converters (require tshark)
│   ├── Analysis/                      # Distribution report generator
│   └── Data/                          # Processed PKL files (RealDataset is local only)
└── Documentation/                     # Detailed guides
```

---

## Getting started

### Prerequisites

- Python 3.8+, `pip install -r requirements.txt`;
- `tshark` on `PATH` only if you need to regenerate the `.pkl` files from raw PCAPs;
- TensorFlow for the LUCID baseline;
- an NVIDIA GPU with CUDA is recommended for training.

The processed `.pkl` datasets are committed except for the RealDataset portion, which cannot be redistributed. See [Dataset scripts](Documentation/DatasetScripts.md) for raw-data placement, converters and the required dataset citations.

### Train ARTS

Run from the `ARTS/` directory, because the dataset paths in `ARTS.py` are relative (`../Dataset/...`):

```bash
cd ARTS
python ARTS.py
```

Outputs are written to `TrainedModel_<RUN_TAG>/`, `Data_<RUN_TAG>/`, `TrainingGraphs_<RUN_TAG>/` and `ARTS.log` inside `ARTS/`. The full pipeline can also be launched together with every analysis via `bash runner.sh` from `ARTS/`.

Individual analyses (each documented in its own folder or in `Documentation/`):

```bash
cd ARTS/NewTemperatureAnalysis && python NewTemperatureOrchestrator.py
cd ../NewDecisionAnalysis && python DecisionOrchestrator.py
cd ../AblationStudy && python ARTS_ablation_study.py
cd ../Sensitivity && python run_phase4_plots_sensitivity.py
```

### Baseline effectiveness check

Baselines consume the splits exported by ARTS. By default they read `ARTS/Data_zerolabel_mix0.5_ms7_scgmm2_mean` relative to the repository root; override it with `ARTS_SPLITS_DIR` (or `-s/--splits_dir` for LUCID).

```bash
python BaselinesEffectivenessCheck/Barradas/C-BEHAV.py
python BaselinesEffectivenessCheck/Barradas/C-CERT.py

python BaselinesEffectivenessCheck/Lucid/lucid_cnn.py --train --train_mode augmented --aug_malicious_ratio 0.5
python BaselinesEffectivenessCheck/Lucid/lucid_cnn.py -r -m ./output/20t-3n-<run-tag>-LUCID.h5
```

See [Baselines](Documentation/Baselines.md) for feature definitions, adapted training protocols and output files.

---

## Documentation

Core pipeline: [overview](Documentation/Intro.md) · [setup](Documentation/Setup.md) · [normalization](Documentation/Normalization.md) · [contrastive pre-training](Documentation/ContrastivePretraining.md) · [label-free scoring](Documentation/LabelFreeScoring.md) · [robustness evaluation](Documentation/RobustnessWildTest.md) · [results and artifacts](Documentation/ResultsSaving.md).

Scripts and analyses: [scripts index](Documentation/ScriptsIndex.md) · [entry points](Documentation/EntryPoints.md) · [ablation](Documentation/AblationStudy.md) · [sensitivity](Documentation/SensitivityAnalysis.md) · [temperature](Documentation/TemperatureAnalysis.md) · [decision](Documentation/DecisionAnalysis.md) · [dataset scripts](Documentation/DatasetScripts.md) · [baselines](Documentation/Baselines.md).

Analysis-specific notes: [temperature README](ARTS/NewTemperatureAnalysis/README.md) · [decision README](ARTS/NewDecisionAnalysis/README.md).

---

## Acknowledgements

If you use ARTS's code for scientific research, please cite the related paper:

E. Ziviani, S. Manfredi, R. Germenia, and R. Doriguzzi-Corin, "Beyond the Handshake: C2 Detection in TLS 1.3," 2026.

When using the processed datasets, also preserve the citations listed in [Dataset scripts](Documentation/DatasetScripts.md).

This work was supported by Ministero delle Imprese e del Made in Italy (IPCEI Cloud DM 27 giugno 2022 - IPCEI-CL-0000007) and European Union (Next Generation EU).

## License

The code is released under the Apache License, Version 2.0. Dataset-derived files remain subject to their own licenses; see [Dataset scripts](Documentation/DatasetScripts.md).
