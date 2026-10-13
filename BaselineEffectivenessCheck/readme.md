# BaselineEffectivenessCheck

## Purpose

This folder provides the **empirical justification for why a robust approach is necessary**, showing that two established traffic-classification baselines correctly recognize the traffic when it is sent as-is, but **fail on exactly the same traffic once it is obfuscated**.

Two classical baselines are evaluated:

1. **C-BEHAV**: classical baseline operating on raw flow features (packet lengths and directions), modeled with Decision Tree (DTC) and Random Forest (RF).
2. **C-CERT**: specialized baseline isolating a single engineered feature (inferred TLS certificate size), trained with DTC and RF.

Both methods are trained and tested on the **same shared datasets** (`Data/Train.pkl` / `Data/Test.pkl`) and are evaluated in **two scenarios over identical flows**: a *clean* scenario (traffic as captured) and an *obfuscated* scenario (the same malicious flows, transformed by the evasion technique each baseline is meant to be robust to).

The result is the motivation behind this work: on clean traffic the baselines are near-perfect, while under obfuscation their detection collapses. This gap is the starting point for the development of **ARTS**, a more robust approach designed to withstand exactly these evasions.

---

## Shared Datasets

`Data/Train.pkl` and `Data/Test.pkl` are **pre-made, fixed splits** shared by every script in this folder:

- `Data/Train.pkl` — training splits (background, pre-training and few-shot pools) used to fit both baselines.
- `Data/Test.pkl` — test splits (10,000 benign + 2,000 malicious DoH flows; MetaSploit disabled, DoH-only protocol).

They are used **unchanged in both scenarios**: the same splits feed the clean evaluation and the obfuscated evaluation, so both baselines see exactly the same traffic in both cases and the only variable is the obfuscation itself.

---

## File Structure

```
BaselineEffectivenessCheck/
├── readme.md                          # This file
│
├── C-BEHAV_train.py                   # DTC/RF training on raw behavioural features
├── C-CERT_train.py                    # DTC/RF training on inferred certificate size
│
├── test_cbehav_augmentation.py        # C-BEHAV vs C2-aware augmentation
├── test_ccert_augmentation.py         # C-CERT vs certificate padding augmentation
│
├── Data/
│   ├── Train.pkl                      # Training splits (background, pre-train, few-shot)
│   └── Test.pkl                       # Test splits (10k benign + 2,000 DoH; MetaSploit disabled — DoH-only protocol)
│
├── Graphs/
│   ├── Graph_CBEHAV/                  # C-BEHAV plots
│   └── Graph_CCERT/                   # C-CERT plots
│
└── TrainedModels/                     (Generated after training)
    ├── C-BEHAV/                       # dtc_model.pkl + rf_model.pkl
    └── C-CERT/                        # dtc_model.pkl + rf_model.pkl
```

---

## Baseline Approach Overview

### C-BEHAV (`C-BEHAV_train.py`)

Baseline approach operating directly on raw flow features:
- **Features**: packet lengths (`doh_b_0`..`doh_b_9`) and directions (`doh_dir_0`..`doh_dir_9`) of the first 10 packets → 20 features total.
- **Models**: Decision Tree (DTC) with grid search over `max_depth`, `criterion`, `splitter`, `class_weight`; Random Forest (RF) with grid search over `n_estimators`, `max_depth`, `max_features`, `class_weight`.
- **Validation**: StratifiedGroupKFold with 10 folds, refit on F1-score.
- **Output**: Best models saved to `TrainedModels/C-BEHAV/`.

### C-CERT (`C-CERT_train.py`)

Baseline approach based on TLS certificate size inference (from the C-CERT paper):
- **Single feature**: `cert_size_guess_simple` — a scalar inferred from server packet sizes during the TLS handshake, using TLS 1.3 parsing heuristics (directional heuristic and content-type simulation).
- **Noise injection**: The training set is duplicated — one clean copy and one with additive noise from `diff_list` (recorded cURL tolerances) — to simulate fingerprinting variability.
- **Models**: DTC and RF with grid search (same as C-BEHAV but on a single feature).
- **Output**: Best models saved to `TrainedModels/C-CERT/`.

---

## Reproducing Experiments

### Prerequisites

- Python 3.8+
- Dependencies installed by the `requirements.txt` file: `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`
- The pre-made shared splits already available in `Data/` (`Train.pkl`, `Test.pkl`)

### 1. Train Baselines

Run from the `BaselineEffectivenessCheck/` directory:

```bash
python C-BEHAV_train.py     # Train DTC and RF on behavioural features
python C-CERT_train.py      # Train DTC and RF on inferred certificate size
```

Both read `Data/Train.pkl` and `Data/Test.pkl`, perform grid search with cross-validation, and save models to `TrainedModels/`.

### 2. Robustness Evaluation

Run from the `BaselineEffectivenessCheck/` directory:

**Behavioural test (C2-aware augmentation — traffic morphing + dummy insertion):**

```bash
python test_cbehav_augmentation.py       # C-BEHAV vs C2-aware augment
```

**Certificate-based test (certificate extension padding):**

```bash
python test_ccert_augmentation.py        # C-CERT vs cert padding
```

Each test:
1. Loads the trained model and the shared test splits.
2. Runs a **clean** evaluation (unaugmented flows).
3. Applies the **obfuscation** to the malicious flows and re-computes metrics on the same splits.
4. Generates **confusion matrices** and **probability distributions** in `Graphs/`.

### Metrics

Each scenario (clean and obfuscated) reports:
- `accuracy`: Overall accuracy
- `f1`: F1-score
- `recall`: Overall recall
- `benign_recall`: True Negative Rate (TNR)
- `malicious_recall`: True Positive Rate (TPR)
- `confusion_matrix`: TN, FP, FN, TP

### Test Configuration

- The random seed is fixed at 42 for reproducibility.
- Both tests only process DoH flows (not MetaSploit), consistent with the inference capabilities of these baseline methods.

---

## Results: Clean vs. Obfuscated

The two baselines recognize the malicious traffic almost perfectly when it is clean, and lose it entirely under obfuscation:

| Baseline | Model | Scenario | Benign recall | Malicious recall | Accuracy | F1 |
|---|---|---|---|---|---|---|
| C-BEHAV | DTC | Clean | 1.000 | **1.000** | 1.000 | 1.000 |
| C-BEHAV | RF | Clean | 1.000 | **1.000** | 1.000 | 1.000 |
| C-BEHAV | DTC | Obfuscated | 1.000 | **0.000** | 0.833 | 0.000 |
| C-BEHAV | RF | Obfuscated | 1.000 | **0.000** | 0.833 | 0.000 |
| C-CERT | DTC | Clean | 0.903 | **0.999** | 0.929 | 0.884 |
| C-CERT | RF | Clean | 0.836 | **0.999** | 0.880 | 0.819 |
| C-CERT | DTC | Obfuscated | 0.903 | **0.009** | 0.654 | 0.015 |
| C-CERT | RF | Obfuscated | 0.836 | **0.010** | 0.606 | 0.014 |

Additional notes:
- **C-BEHAV**: perfect on clean traffic (TN=10000, FP=0, FN=0, TP=2000), but under C2-aware augmentation it classifies **all** malicious flows as benign (FN=2000, TP=0).
- **C-CERT**: certificate-size inference fails on a large share of flows, which are discarded before scoring (≈5,505 benign and ≈327 malicious in the clean scenario). Even among the flows it can process, obfuscation pushes malicious recall from ≈0.999 down to ≈0.01.

This clean-to-obfuscated collapse is the empirical evidence motivating the development of a more robust detector.

---

## Generated Plots

For each scenario (e.g., `Baseline_Clean`, `Augmented`), every test produces:

| Folder | Content |
|---|---|
| `ConfusionMatrices/` | Confusion matrix (absolute TN/FP/FN/TP counts) |
| `Distributions/` | Histograms of malicious-class probabilities (split by all, true benign, true malicious) with threshold highlighted |

---

## References

- **C-CERT**: certificate-size inference baseline; the `diff_list` noise and the inference algorithm in `C-CERT_train.py` are taken from the C-CERT `tls_paper_funcs.py`.
