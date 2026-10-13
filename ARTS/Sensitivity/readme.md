# Sensitivity Analysis

This folder contains the sensitivity analysis framework for the ARTS model's augmentation and obfuscation parameters. The analysis justifies the activation thresholds used during training and quantifies model robustness across the full operational range of each parameter.

---

Re-running the script with `SENSITIVITY_ANALYSIS = True` (default) regenerates all sensitivity curves, confusion matrices, and distribution plots, allowing visual inspection of how each parameter choice impacts model metrics and confirming the selection rationale.

---

## Script

### `run_phase4_plots_sensitivity.py`

This script loads a trained ARTS model and executes a unified evaluation pipeline comprising four phases:

- **Phase 4a — Threshold Calibration**: Computes the optimal decision threshold via Precision-Recall curve analysis, targeting a precision of at least 0.95.
- **Phase 4b — Robustness Tests**: Evaluates the model against six scenarios at their default training values: the clean baseline plus five obfuscation strategies:
  - Clean (no obfuscation)
  - IDP — Intelligent Dummy Packets insertion (q=0.3)
  - APR — Altered Packet Rate / IAT jitter
  - INP — Inserting Noise into each Packet (p=0.5)
  - IBP — Inserting Benign Packets (p_b=0.3)
  - Handshake Morphing (handshake_limit=8)
- **Phase 4c — Wild / Zero-Day Test**: Evaluates on the held-out test pool (10k benign + malicious flows not seen during training).
- **Phase 4d — Parametric Sensitivity Analysis**: Sweeps each augmentation parameter across its full range to map the model's performance curve and identify stable regimes.

For each parameter value, the script generates confusion matrices, probability distribution plots, and a summary sensitivity curve (F1, Recall, AUC vs. parameter value).

#### Sensitivity Sweeps

| Parameter | Sweep Range | Description |
|---|---|---|
| C2 Augmentation (Dummy Probability) | q ∈ {0.1, 0.3, 0.5, 0.7, 0.9} | Probability of inserting dummy packets in the data phase |
| C2 Augmentation (Handshake Limit) | {2, 4, 6, 8, 10} | Number of handshake packets subject to traffic morphing |
| IDP (Dummy Packets) | q ∈ {0.1, 0.3, 0.5, 0.7, 0.9} | Flow-level dummy packet insertion probability |
| INP (Noise-Padding) | p ∈ {0.1, 0.3, 0.5, 0.7, 0.9} | Per-packet noise injection probability |
| IBP (Benign Packets) | p_b ∈ {0.1, 0.3, 0.5, 0.7, 0.9} | Per-packet benign insertion probability |
| APR (Altered Packet Rate) | max_alt ∈ {0.1, 0.3, 0.5, 0.7, 0.9} | Maximum IAT jitter magnitude (±%) |
| Handshake Morphing | packets ∈ {2, 4, 6, 8, 10} | Number of handshake packets padded to benign profiles |

---

## Rationale for Selected Training Thresholds

The sensitivity analysis reveals two distinct behaviors among the augmentation strategies, leading to the selection of activation thresholds for training:

### APR (IAT Jitter) — Selected: 0.30

APR and INP exhibit consistently high metrics across the entire sweep range (0.1 to 0.9):
- APR: F1 remains within [0.975, 0.978], Recall within [0.979, 0.987]
- INP: F1 is constant at 0.978, Recall within [0.986, 0.987]
- At q=0.30, both metrics are within 0.001 of the clean baseline (F1=0.978, Rec=0.987)

This stability justifies an aggressive activation probability of **0.30**, forcing the model to learn timing-invariant representations without measurable degradation.

### INP (Noise) — Selected: 0.30

Same behavior as APR: the model is inherently robust to packet-level noise injection across the whole sweep range. The threshold of **0.30** maximizes augmentation diversity while keeping metrics at baseline levels.

### IBP (Benign Packet Insertion) — Selected: 0.20

IBP presents a clear degradation boundary:
- At p_b=0.10: near-baseline metrics (F1=0.971, Rec=0.972)
- At p_b=0.30: F1 drops to 0.960 (Rec=0.952)
- At p_b≥0.50: metrics decline more steeply (F1=0.926, 0.866, and 0.698 at p_b=0.5, 0.7, 0.9)

A conservative flow-level activation threshold of **0.20** is selected, ensuring that only 20% of training flows undergo IBP. Combined with the per-packet insertion probability of 0.30, it yields an expected perturbation well below the measured stable point (p_b=0.10), keeping the effective perturbation in the stable region before the degradation onset.

### Summary of Selected Values

| Augmentation | Sweep Range (F1) | Selected Threshold | F1 at Threshold | Recall at Threshold |
|---|---|---|---|---|
| Baseline | — | — | 0.978 | 0.987 |
| APR (IAT jitter) | [0.975, 0.978] | 0.30 | 0.978 | 0.987 |
| INP (noise) | [0.978, 0.978] | 0.30 | 0.978 | 0.986 |
| IBP (benign ins.) | [0.698, 0.971] | 0.20 | 0.971 | 0.972 |

> **Note:** The sweep varies the per-perturbation intensity (max IAT jitter magnitude for APR, per-packet noise probability for INP, per-packet insertion probability $p_b$ for IBP), applied to 100% of the malicious flows. The selected thresholds are instead flow-level activation probabilities ($0.30$ / $0.30$ / $0.20$). For IBP, F1/Recall are reported at $p_b=0.10$, the closest measured point to the selected flow-level configuration.

---

## Output

All generated plots are saved under `Graphs/` with the following structure:

```
Graphs/
├── ConfusionMatrices/       # Confusion matrices for each scenario and sweep value
├── Distributions/           # Probability distribution histograms
└── Sensitivity/             # Aggregated sensitivity curves (metric vs. parameter)
```
