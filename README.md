# ARTS - AML Robust TLS Sentinel

Implementation of **ARTS**, a malicious C2 detector on TLS 1.3 encrypted traffic based on contrastive learning with a Transformer-based Dynamic Behaviour Matrix.

The approach is accompanied by an effectiveness check of two classical baselines (C-BEHAV and C-CERT), which motivates ARTS, and includes systematic sensitivity and temperature hyperparameter analyses.

---

## Approach Overview

ARTS detects malicious command-and-control (C2) traffic over TLS 1.3 by learning behavioural representations from raw packet metadata (length, inter-arrival time, direction). Since TLS 1.3 encrypts the handshake, traditional deep-packet inspection is ineffective; ARTS instead leverages the fact that C2 traffic exhibits distinctive patterns in packet sizes, timing, and direction that persist even under encryption.

### Architecture

The model is composed of three modules:

1. **Dynamic Behaviour Generator** - A Transformer encoder with positional encoding that projects the 3 raw packet features into a 100-dimensional embedding space for each of the first 20 packets, producing a contextual *Behaviour Matrix* of shape `[20, 100]`.

2. **Encoder MLP** - A single fully-connected projection (100→512) followed by LayerNorm, ReLU and Dropout(0.2), that processes the Behaviour Matrix after global max pooling into a deep 512-dim representation.

3. **Classifier Head** - A fully connected layer trained during few-shot fine-tuning for binary classification (benign vs. malicious).

A fourth module, the **Projection Head**, is used only during contrastive pre-training to map the encoder representations into the InfoNCE space; it is discarded before few-shot fine-tuning.

### Training Pipeline

The training follows 4 phases:

| Phase | Description | Data |
|---|---|---|
| **1 - Normalization** | Compute mean/std of packet length and IAT from benign background traffic | All benign training flows |
| **2 - Contrastive Pre-training** | Unsupervised InfoNCE loss; learn representations where augmented views of the same flow are pulled together and different flows are pushed apart | 4:1 benign-to-malicious ratio per epoch (~10k benign, ~2.5k malicious per block) |
| **3 - Few-Shot Fine-tuning** | Train classifier head (and encoder at 0.1× LR) on N=25 labeled samples per class + 200 benign disaligned support, repeated 100 times | Support set from held-out labeled pool |
| **4 - Robustness Evaluation** | Threshold calibration (target precision ≥ 0.95), baseline test, and augmented tests with 5 obfuscation strategies | 10k benign + ~2k malicious test flows |

### Augmentation Strategies

Two classes of augmentation are used:

**Training-time augmentations** (applied during contrastive pre-training to create positive pairs):
- **APR** (Altered Packet Rate) - IAT jitter by a random factor in [0.5, 1.5], activation probability 0.30
- **INP** (Inserting Noise into each Packet) - Perturb length by ±50 bytes and IAT by ±0.01 s, activation probability 0.30
- **IBP** (Inserting Benign Packets) - Insert packets sampled from benign flows, activation probability 0.20

**Inference-time obfuscations** (applied to malicious flows during robustness evaluation to simulate an adaptive attacker):
- **IDP** (Intelligent Dummy Packets) - Flow-level dummy packet insertion (q=0.3)
- **APR** (Altered Packet Rate) - Packet rate alteration / IAT delay (random factor in [0.5, 1.5])
- **INP** (Inserting Noise into each Packet) - Perturb packet length and IAT (p=0.5)
- **IBP** (Inserting Benign Packets) - Insert packets sampled from benign flows (p_b=0.3)
- **Handshake Morphing** - Targeted handshake packet size padding to benign profiles

C2-aware augmentation (traffic morphing + dummy insertion) is applied to every flow during contrastive pre-training, and is also used as a **test-time** obfuscation during the ARTS robustness evaluation (Phase 4). The same obfuscations are used to probe the classical baselines in `BaselineEffectivenessCheck/` (`test_cbehav_augmentation.py` and `test_ccert_augmentation.py`), where they cause a clean-to-obfuscated collapse that motivates ARTS.

### Hyperparameter Selection

- **Temperature τ = 0.55**: Selected via a three-phase grid search (log-spaced screening over [0.01, 10.0], refinement over [0.40, 1.50], and statistical significance testing). τ = 0.55 is the statistically best configuration (F1=0.9602, AUC=0.9915), confirmed via Friedman and Wilcoxon tests.

- **Augmentation thresholds**: Determined via parametric sensitivity analysis sweeping each parameter over [0.1, 0.9]. APR and INP are stable across the full range (selected q=0.30). IBP shows degradation at p_b ≥ 0.30 (selected conservative p_b=0.20).

---

## Repository Structure

```
.
├── ARTS/                          # Core model: training + all analyses
│   ├── ARTS.py                    # Main training script (Phases 1–4)
│   ├── ARTS.ipynb                 # Interactive training notebook
│   ├── TrainingGraphs/            # Confusion matrices, distributions, PR curve
│   ├── PostTrainAnalysis/
│   │   ├── DistributionAnalysis/  # Few-shot run metrics (AUC/F1/recall)
│   │   ├── ErrorAnalysis/         # Error breakdown: CSV, summary, graphs
│   │   ├── FewShotResultsAnalysis # Few-shot repetitions (AUC/F1/recall)
│   │   └── TrainingLossAnalysis/  # Contrastive loss during pre-training
│   ├── Sensitivity/               # Augmentation parameter sweep (0.1–0.9)
│   │   └── Graphs/                # {ConfusionMatrices, Distributions, Sensitivity}/
│   └── TemperatureAnalysis/       # Temperature τ selection (grid search + tests)
│       └── temperature_sensitivity_analysis.{png,txt}  # Plot + results
│
├── BaselineEffectivenessCheck/    # Baseline failure under obfuscation → motivates ARTS
│   ├── C-BEHAV_train.py / C-CERT_train.py
│   ├── test_cbehav_augmentation.py / test_ccert_augmentation.py
│   ├── Data/                      # Pre-made shared DoH-only splits (Train/Test.pkl)
│   └── Graphs/                    # CMs + distributions per baseline
│
├── Dataset/
│   ├── readme.md
│   ├── ScriptDatasets/            # PCAP/CSV → .pkl converters
│   ├── Analysis/                  # analyzer.py + PieChart + ResultTable
│   └── Data/                      # Committed .pkl datasets
│       └── DoH/ ms/ tranco/ cipherspectrum/ CSTNet/ IoT/
│
└── Documentation/                 # Guides (setup, training, normalization…)
```

---

## Reproducing the Experiments

### Prerequisites

- Python 3.8+
- NVIDIA GPU with CUDA recommended
- Install dependencies:
  ```bash
  pip install -r requirements.txt
  ```

### Step 1 - Dataset Preparation

Place raw PCAP/CSV files as described in `Dataset/readme.md`, then run the conversion scripts:

```bash
cd Dataset/ScriptDatasets
python doh_script.py
python ms_script.py
python real_script.py
python tranco_script.py
python cipherspectrum_script.py
python CSTNet_Script.py
cd ../..
```

This populates `Dataset/Data/` with the `.pkl` files used by all training scripts.

### Step 2 - Hyperparameter Selection (Optional, already conducted)

Before training the final model, the temperature and augmentation thresholds must be determined. These analyses can be run on a pre-trained model checkpoint to evaluate the impact of each parameter.

**Temperature analysis** (three-phase selection: log-spaced screening over [0.01, 10.0], refinement over [0.40, 1.50], Friedman/Wilcoxon significance testing):
```bash
cd ARTS/TemperatureAnalysis
python TemperatureOrchestrator.py    # Three-phase temperature selection (screening + refinement + statistical tests)
python TemperatureGraph.py           # Aggregate results and generate the sensitivity plot
cd ../..
```
The results identify τ = 0.55 as the optimal value (statistically best configuration).

**Sensitivity analysis** (sweep augmentation parameters over [0.1, 0.9]):
```bash
cd ARTS/Sensitivity
python run_phase4_plots_sensitivity.py
cd ../..
```
This maps the performance curve of each augmentation strategy and justifies the chosen thresholds: APR = 0.30, INP = 0.30, IBP = 0.20.

These values are already set as defaults in the training scripts.

### Step 3 - Train ARTS

```bash
cd ARTS
python ARTS.py
cd ..
```

This trains the ARTS model through all 4 phases using the selected hyperparameters, saves the model to `TrainedModel/`, and produces plots in `TrainingGraphs/`.

### Step 4 - Baseline Effectiveness Check (Training)

The `BaselineEffectivenessCheck/` folder contains self-contained scripts that share the same pre-made dataset splits. They show that classical detectors recognize clean traffic but fail once it is obfuscated, which motivates ARTS. Note that the protocol is **DoH-only**: the shared splits hold only DoH benign and DoH malicious flows (MetaSploit and the other benign sources are disabled), so `Data/Test.pkl` holds 10k benign + 2,000 DoH malicious test flows. `Data/Train.pkl` and `Data/Test.pkl` are used unchanged in both the clean and the obfuscated scenario.

```bash
cd BaselineEffectivenessCheck
python C-BEHAV_train.py       # Train Decision Tree / Random Forest on behavioural features
python C-CERT_train.py        # Train Decision Tree / Random Forest on certificate size
cd ..
```

### Step 5 - Baseline Effectiveness Check (Obfuscated Evaluation)

```bash
cd BaselineEffectivenessCheck
python test_cbehav_augmentation.py       # C-BEHAV vs C2-aware augmentation
python test_ccert_augmentation.py        # C-CERT vs certificate padding
cd ..
```

---
## Acknowledgements

If you are using ARTS's code for scientific research, please cite the related paper in your manuscript as follows:

E. Ziviani, S. Manfredi, R. Germenia e R. Doriguzzi-Corin, "Beyond the Handshake: C2 Detection in TLS 1.3," Center for Cybersecurity, Fondazione Bruno Kessler, Italy, 2026.

This work has been partially supported by the European Union's Horizon Europe Programme under grant agreement No 101070473 (project FLUIDOS).

## License

The code is released under the Apache License, Version 2.0.