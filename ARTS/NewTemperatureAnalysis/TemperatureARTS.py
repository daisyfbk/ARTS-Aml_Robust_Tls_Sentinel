# %% [markdown]
# # ARTS - Aml Robust Tls Sentinel
# 
# Implementation of the **ARTS** system for robust encrypted traffic detection using **fully label-free contrastive learning** and **unsupervised benign-region discovery**. This notebook contains the end-to-end pipeline, covering data splitting, feature normalization, model definition, self-supervised pre-training, clustering-based scoring, label-free threshold calibration, and adversarial robustness evaluation.
# 
# **Core Deployment Assumption:** **Zero labels of any kind** are available during training, normalization, scoring, or calibration (neither known-clean benign traffic nor labeled malicious samples). The training stream (`training_pool`) consists of an unlabeled, benign-dominated traffic mixture contaminated by an unknown fraction $p$ of malicious flows (`MALICIOUS_MIX_FRACTION`). Ground-truth labels are strictly isolated for post-hoc evaluation and diagnostic reporting.
# 
# ---
# 
# ## Methodology Overview
# 
# ### 1. Flow representation & Label-free normalization (Phase 1)
# * **Packet-level side-channel features:** Each encrypted TLS 1.3 flow is represented by its first $K = 20$ records (zero-padded if shorter). For each record $t \in \{1, \dots, K\}$, three encryption-invariant features are extracted:
#   $$x_t = \big[\text{length}_t,\; \text{iat}_t,\; \text{direction}_t\big]$$
#   where $\text{length}_t$ is the record size in bytes, $\text{iat}_t$ is the inter-arrival time, and $\text{direction}_t \in \{+1, -1\}$ encodes client-to-server (C2S) vs. server-to-client (S2C) direction.
# * **Leak-free statistics estimation:** To accommodate heavy-tailed packet size and timing distributions without leaking class information, mean and standard deviation are computed over the entire unlabeled `training_pool` after applying $\log(1 + \cdot)$ to `length` and `iat`. Features are Z-score standardized while preserving raw `direction`.
# 
# ### 2. Model architecture (`ARTSModel`)
# 1. **Dynamic behaviour generator (`DynamicBehaviourGenerator`):**
#    * Projects raw packet features $[B, 20, 3]$ into a $D = 100$-dimensional latent space via a two-layer MLP ($\text{Linear}(3 \rightarrow 32) \rightarrow \text{GELU} \rightarrow \text{LayerNorm} \rightarrow \text{Linear}(32 \rightarrow 100)$).
#    * Adds sinusoidal **positional encoding** ($\text{max\_len} = 20$) to preserve record ordering.
#    * Applies a multi-layer **transformer encoder** ($4$ layers, $10$ self-attention heads, feedforward dimension $200$, dropout $0.1$) to capture inter-packet dependencies, producing a contextual **behaviour matrix** $\mathbf{M} \in \mathbb{R}^{B \times 20 \times 100}$.
# 2. **Position-invariant aggregation & Deep encoder (`encoder_mlp`):**
#    * Applies **global max pooling** across the $K = 20$ packet positions ($\max_{t=1\dots K} \mathbf{M}_{:, t, :} \in \mathbb{R}^{B \times 100}$) to obtain a position-invariant flow summary.
#    * Maps the pooled vector through a single-layer encoder ($\text{Linear}(100 \rightarrow 512) \rightarrow \text{LayerNorm} \rightarrow \text{ReLU} \rightarrow \text{Dropout}(0.2)$) to extract the deep representation $h \in \mathbb{R}^{512}$.
# 3. **Contrastive projection head (`projection_head`):**
#    * A two-layer MLP ($\text{Linear}(512 \rightarrow 256) \rightarrow \text{ReLU} \rightarrow \text{Linear}(256 \rightarrow 128)$) used exclusively during Phase 2 contrastive pre-training and discarded at inference time. No supervised classification head is used.
# 
# ### 3. Self-supervised contrastive pre-training (Phase 2)
# * **Protocol-compliant traffic augmentation:** Donor pools (S2C handshake length profiles and post-handshake record sequences) are built directly from the unlabeled `training_pool`. At each epoch, every sampled flow $x_i$ is paired with a stochastically obfuscated view $\tilde{x}_i$ generated at the raw record level prior to normalization via `c2_aware_augmentation_k20` (50% branch, optionally chained with INP/IBP) or via an independent stochastic composition of five **TLS 1.3 (RFC 8446 / RFC 7685) compliant** modules (`HPO`, `INP`, `APR`, `IDP`, `IBP`), scaled by a per-batch activation intensity drawn from $[\text{AUG\_PROB\_MIN}, \text{AUG\_PROB\_MAX}]$.
# * **NT-Xent objective:** Given L2-normalized projections $z_i, z'_i \in \mathbb{R}^{128}$ for a batch of $N$ flow pairs ($2N$ views total), the encoder is trained end-to-end by minimizing the normalized temperature-scaled cross-entropy (**NT-Xent**) loss with temperature $\tau = 0.15$ (selected with an apposite temperature analysis):
#   $$\mathcal{L}_{\text{NT-Xent}}(i) = -\log \frac{\exp\big(\text{sim}(z_i, z'_i) / \tau\big)}{\sum_{k=1,\, k \neq i}^{2N} \exp\big(\text{sim}(z_i, z_k) / \tau\big)}$$
#   where $\text{sim}(u, v) = \frac{u^\top v}{\|u\|_2 \|v\|_2}$ denotes cosine similarity. Training runs with cyclic epoch sampling (`EPOCH_TOTAL_FLOWS = 12500`, `PRETRAIN_BATCH_SIZE = 256`), Adam (`lr = 1e-3`), mixed precision (AMP), and early stopping.
# 
# ### 4. Unsupervised benign-region discovery (Phase 3)
# * **Clustering in embedding space:** Once pre-training converges, the encoder is frozen and L2-normalized 512-dimensional embeddings $\hat{h} = h / \|h\|_2$ are extracted for all flows in `training_pool`.
# * **2-component GMM & `gmm2_mean` heuristic:** A 2-component diagonal-covariance gaussian mixture model is fitted once on the training embeddings without gradients or labels. Under the `gmm2_mean` heuristic, the **benign component** $c_{\text{benign}}$ is identified as the gaussian component whose L2-normalized centroid $\hat{\mu}_c$ maximizes cosine similarity with the normalized global mean $\hat{\mu}_{\text{global}}$ of the training pool:
#   $$c_{\text{benign}} = \arg\max_{c \in \{0, 1\}} \big(\hat{\mu}_c^\top \hat{\mu}_{\text{global}}\big), \qquad c_{\text{malicious}} = 1 - c_{\text{benign}}$$
# * **Continuous anomaly score:** Any flow with normalized embedding $\hat{h}$ is assigned a maliciousness score $s(\hat{h}) = P(c = c_{\text{malicious}} \mid \hat{h}) \in [0, 1]$.
# 
# ### 5. Label-free calibration & Robustness evaluation (Phase 4)
# * **Phase 4a - Quantile threshold calibration (`benign_region_quantile`):** On an unlabeled validation set (`val_flows`), the binary decision threshold $\theta$ is set without ground-truth labels to the $(1 - \text{TARGET\_FPR})$ empirical quantile of the scores assigned to the benign GMM component (default $\text{TARGET\_FPR} = 0.01$).
# * **Phase 4b - Never-seen test & Evasion scenarios:** Generalization and adversarial resilience are evaluated on a strictly disjoint test pool (`test_flows`) across **7 scenarios**: unmodified traffic (`Clean`) and **6 TLS 1.3 compliant obfuscation strategies** applied exclusively to raw malicious flows prior to normalization. They starts from the basic obfuscation approaches, that are mixed together to build up two attacks that can be realistically conducted by a potential attacker  (`IDP_Dummy`, `APR_Delay`, `INP_Noise`, `IBP_Benign`, `Handshake_Morphing`, and `Full_Combined`).

# %% [markdown]
# ### Imports of all the libraries/modules needed for the ARTS system

# %%
# ==============================================================================
# Libraries and imports (grouped by purpose)
# ==============================================================================

# --- System, OS & Runtime ---
import os
import sys
import builtins

# --- Logging, timestamps & Crash Diagnostics ---
from datetime import datetime
import traceback
import faulthandler

# --- Concurrency & Data serialization ---
import multiprocessing
import threading
import pickle

# --- Math, randomness & Numerical computing ---
import math
import random
import numpy as np

# --- Deep learning (PyTorch) ---
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# --- Unsupervised scoring & Evaluation metrics (scikit-learn) ---
from sklearn.mixture import GaussianMixture
from sklearn.metrics import f1_score, roc_auc_score, recall_score, confusion_matrix

# --- Visualization ---
import matplotlib
matplotlib.use("Agg")  # Headless backend: required when running under nohup / without a display
import matplotlib.pyplot as plt
import seaborn as sns

# --- Unsupervised scoring & Evaluation metrics (scikit-learn) ---
from scipy.special import expit
from sklearn.mixture import GaussianMixture
from sklearn.metrics import f1_score, roc_auc_score, recall_score, confusion_matrix

# %% [markdown]
# ### InfoNCE temperature (tau) -- grid-search knob
# The temperature is the ONLY hyperparameter changed by this script with respect to ARTS.py.
# It must be assigned before `contrastive_loss` is defined: the loss uses
# `TEMPERATURE=TEMPERATURE` as a default argument, which is bound at definition time.

# %%
import argparse

parser = argparse.ArgumentParser(description="ARTS temperature tuning (zero-label architecture)")
parser.add_argument(
    '--temperature', type=float, default=0.15,
    help='InfoNCE/NT-Xent temperature (tau). Default matches ARTS.py (0.15).',
)
args, _ = parser.parse_known_args()
if not (args.temperature > 0):
    raise ValueError(f"--temperature must be > 0, got {args.temperature}")
TEMPERATURE_CLI = args.temperature

# %% [markdown]
# ### Parameters and configuration for dataset splits, training, and augmentation strategies

# %%
# ==============================================================================
# 1. FLOW REPRESENTATION & TLS 1.3 PARSING
# ==============================================================================
K = 20                    # Number of initial packets/records retained per flow
HANDSHAKE_LIMIT = 8       # Fallback packet index limit when Client Finished is not detected


# ==============================================================================
# 2. DATASET SPLITS & ZERO-LABEL CONTAMINATION
# Key sweep parameters below can be overridden via environment variables (os.getenv) without editing the notebook.
# ==============================================================================
# Fraction p in (0, 1] of the remaining malicious flows mixed into the unlabeled training_pool. Controls contamination without ever exposing class labels.
MALICIOUS_MIX_FRACTION = float(os.getenv("ARTS_MALICIOUS_MIX_FRACTION", "0.5"))
if not (0.0 < MALICIOUS_MIX_FRACTION <= 1.0):
    raise ValueError(
        f"ARTS_MALICIOUS_MIX_FRACTION must be in (0, 1], got {MALICIOUS_MIX_FRACTION}"
    )

# Local RNG seed used to sample the contaminating malicious subset (and per-batch augmentation intensities in Phase 2) without altering the global RNG state.
MIX_SEED = int(os.getenv("ARTS_MIX_SEED", "7"))

# Fixed reservation sizes for the disjoint validation and test pools
VAL_BENIGN_POOL_SIZE = 10000
VAL_MALICIOUS_TARGET = 2000
BENIGN_TEST_POOL_SIZE = 10000
TEST_MALICIOUS_TARGET = 2000


# ==============================================================================
# 3. MODEL ARCHITECTURE (ARTSModel)
# ==============================================================================
BEHAVIOUR_EMBED_DIM = 100
DYNAMIC_BEHAVIOUR_NUM_HEADS = 10
DYNAMIC_BEHAVIOUR_NUM_LAYERS = 4
DYNAMIC_BEHAVIOUR_DROPOUT = 0.1
ENCODER_FEATURE_DIM = 512
PROJECTION_DIM = 128
PROJECTION_HIDDEN = 256


# ==============================================================================
# 4. PHASE 2: CONTRASTIVE PRE-TRAINING (NT-Xent)
# ==============================================================================
# Flows sampled per epoch from training_pool. With PRETRAIN_BATCH_SIZE=256 and drop_last=True, this yields 48 batches (12,288 flows actually used per epoch).
EPOCH_TOTAL_FLOWS = 12500
PRETRAIN_BATCH_SIZE = 256
PRETRAIN_MAX_EPOCHS = int(os.getenv("ARTS_PRETRAIN_EPOCHS", "150"))
TEMPERATURE = TEMPERATURE_CLI       # From --temperature; bound before contrastive_loss is defined


# ==============================================================================
# 5. TRAFFIC AUGMENTATION & OBFUSCATION (Phase 2 & Phase 4)
# ==============================================================================
IDP_Q = 0.45              # Max probability of injecting dummy TLS 1.3 records/bursts
INP_P = 0.75              # Max probability of record length zero-padding & IAT jitter
IBP_PB = 0.45             # Max probability of injecting benign donor packet bursts
APR_FACTOR_MIN = 0.05     # Minimum IAT scaling factor (up to 20x temporal compression)
APR_FACTOR_MAX = 12.0     # Maximum IAT scaling factor (up to 12x temporal dilation)

# Per-batch activation intensity range during Phase 2 augmentation.
# Kept strictly > 0.0 so augmented views never collapse into identical originals.
AUG_PROB_MIN = float(os.getenv("ARTS_AUG_PROB_MIN", str(0.75)))
AUG_PROB_MAX = float(os.getenv("ARTS_AUG_PROB_MAX", str(1.00)))

TLS13_MIN_ENC_LEN = 17        # 0B payload + 1B inner ContentType + 16B AEAD tag (chaff AppData, RFC 8446 § 5.4)
TLS13_MIN_HS_ENC_LEN = 18     # 1B min handshake payload + 17B overhead (RFC 8446 § 5.4)
TLS13_MAX_ENC_LEN = 16401     # 16384B max plaintext + 1B ContentType + 16B AEAD tag (RFC 8446 § 5.2 & App. B.4)
TLS13_OVERHEAD = 17           # 1B inner ContentType + 16B AEAD tag
TLS13_CLOSE_NOTIFY = 19       # 2B alert + 1B inner ContentType + 16B AEAD tag
TLS13_CCS_LEN = 1             # ChangeCipherSpec single-byte 0x01 (RFC 8446 § 5 & App. D.4)

# Profili di lunghezza tipici del traffico Web/TLS legittimo (byte)
BENIGN_SIZE_BUCKETS = [64, 128, 256, 512, 1024, 1380, 1460, 2048, 4096, 8192]


# ==============================================================================
# 6. PHASE 3 & PHASE 4: SCORING, CALIBRATION & DONOR REFINEMENT
# ==============================================================================
# Phase 3 unsupervised benign-region scoring
SCORING_METHOD = "gmm2_mean"

# Phase 4a label-free threshold calibration
CALIBRATION_MODE = "benign_region_quantile"
TARGET_FPR = float(os.getenv("ARTS_TARGET_FPR", "0.01"))

# Phase 4 optional refinement of donor pools using the cluster-discovered benign region (disabled by default; uses full train_benign_pool when off).
DONOR_REFINEMENT_FROM_CLUSTER = os.getenv("ARTS_DONOR_REFINEMENT_FROM_CLUSTER", "0") == "1"


# ==============================================================================
# 7. HARDWARE, CHECKPOINTING & VISUALIZATION
# ==============================================================================
MAX_CPU_WORKERS = os.cpu_count() or 1
CHECKPOINT_EVERY_EPOCHS = 1
DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
USE_CUDA = DEVICE.type == "cuda"

# Phase 4 robustness plots (directory is later suffixed with RUN_TAG)
# Plotting is OFF by default during the grid: each tau would otherwise write ~16 PDFs.
# Re-enable with ARTS_ENABLE_PLOTS=1 when the robustness plots are actually needed.
ENABLE_PLOTS = os.getenv("ARTS_ENABLE_PLOTS", "0") == "1"
GRAPHS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "TrainingGraphs")

# %% [markdown]
# ### Runtime logging & Crash diagnostics
# Configures unbuffered console streams and global fault handlers so that logs redirected to disk (e.g., via `nohup`) remain real-time, timestamped, and complete in the event of crashes or silent exits:
# - **Unbuffered streams & Timestamped `print`:** Enables line buffering on `stdout`/`stderr` and wraps `builtins.print` to prepend timestamps and enforce `flush=True`.
# - **Crash & Exception hooks:** Activates `faulthandler` and registers custom `sys.excepthook` and `threading.excepthook` handlers to write full tracebacks to `stderr` on unhandled errors.

# %%
# ==============================================================================
# RUNTIME LOGGING, STREAM FLUSHING & CRASH DIAGNOSTICS
# ==============================================================================
def _configure_reliable_file_logging_output():
    """
    Configures unbuffered stdout/stderr, timestamped auto-flushing print(),
    faulthandler, and main/thread exception hooks for reliable background logging.
    """
    # --- 1. Stream buffering (stdout / stderr) ---
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is None:
            continue
        try:
            stream.reconfigure(line_buffering=True, write_through=True)
        except Exception:
            pass

    # --- 2. Timestamped & Auto-flushed print() ---
    if not getattr(builtins.print, "_is_timestamped", False):
        _original_print = builtins.print

        def _print_flush(*args, **kwargs):
            kwargs.setdefault("flush", True)
            timestamp = datetime.now().strftime("[%Y-%m-%d %H:%M:%S]")
            return _original_print(timestamp, *args, **kwargs)

        _print_flush._is_timestamped = True
        builtins.print = _print_flush

    # --- 3. Native crash diagnostics (faulthandler) ---
    try:
        faulthandler.enable(all_threads=True, file=sys.stderr)
    except Exception:
        pass

    # --- 4. Unhandled exception hooks (Main & Worker threads) ---
    def _log_unhandled_exception(exc_type, exc_value, exc_tb):
        print("[UNHANDLED EXCEPTION]", file=sys.stderr)
        traceback.print_exception(exc_type, exc_value, exc_tb, file=sys.stderr)

    def _thread_excepthook(args):
        print(f"[THREAD EXCEPTION] thread={args.thread.name}", file=sys.stderr)
        traceback.print_exception(args.exc_type, args.exc_value, args.exc_traceback, file=sys.stderr)

    sys.excepthook = _log_unhandled_exception
    if hasattr(threading, "excepthook"):
        threading.excepthook = _thread_excepthook


_configure_reliable_file_logging_output()

# %% [markdown]
# # Datasets Import & Splitting Configuration
# 
# Loads pre-processed TLS 1.3 traffic flows from disk (`.pkl` files) and constructs disjoint **Training**, **Validation**, and **Test** pools under a **strictly label-free** assumption: no benign or malicious labels are ever used during normalization, contrastive pre-training, GMM scorer fitting, or quantile threshold calibration.
# 
# ### Loaded Datasets (Default Configuration)
# * **Benign traffic sources:**
#   * **CipherSpectrum** (`aes-128-gcm`, `aes-256-gcm`, `chacha20-poly1305`)
#   * **DoH Benign** (`DoHBenign-NonDoH`)
#   * **Real Dataset** (`realDataset_tls13`)
#   * **Tranco** (`TLS13_tranco`)
# * **Malicious traffic source:**
#   * **MetaSploit** (TLS 1.3 Command-and-Control traffic)
# 
# ### Disjoint splitting & Zero-label contamination protocol
# 1. **Evaluation reservation first:** Fixed-size **Test** and **Validation** pools are carved out deterministically from both benign and malicious collections before assembling the training set, ensuring zero overlap with evaluation data.
# 2. **Contaminated training stream (`training_pool`):** All remaining benign flows (`train_benign_pool`) are combined with a fraction $p = \text{MALICIOUS\_MIX\_FRACTION}$ of the remaining malicious flows (`train_malicious_mixed`) into a single unlabeled stream used for Phase 1 normalization, Phase 2 contrastive pre-training, and Phase 3 GMM fitting. Ground-truth membership is retained exclusively for diagnostic logging and dataset export.

# %%
# ==============================================================================
# 1. LOAD BENIGN DATASETS
# ==============================================================================
# Resolve the Dataset directory from this file's location. The trainer is
# vendored in NewTemperatureAnalysis/, which is a sibling of ARTS.py under
# ARTS/ARTS/, so two dirname() levels reach the ARTS/ repository root.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DATASET_DIR = os.path.join(REPO_ROOT, "Dataset", "Data")

all_benign_flows = []    # Combined benign flows before splitting
all_benign_sources = []  # Parallel list tracking the source dataset of each benign flow

benign_datasets = [
    ('CipherSpectrumAes128', os.path.join(DATASET_DIR, 'cipherspectrum', 'aes-128-gcm_flows.pkl')),
    ('CipherSpectrumAes256', os.path.join(DATASET_DIR, 'cipherspectrum', 'aes-256-gcm_flows.pkl')),
    ('CipherSpectrumChaCha20', os.path.join(DATASET_DIR, 'cipherspectrum', 'chacha20-poly1305_flows.pkl')),
    ('DohBenign', os.path.join(DATASET_DIR, 'DoH', 'DoHBenign-NonDoH_flows.pkl')),
    ('Real', os.path.join(DATASET_DIR, 'realDataset', 'realDataset_tls13_flows.pkl')),
    ('Tranco', os.path.join(DATASET_DIR, 'tranco', 'TLS13_tranco_flows.pkl')),
]

for name, path in benign_datasets:
    try:
        with open(path, 'rb') as f:
            data = pickle.load(f)
        flows = data.get('benign_flows', []) if isinstance(data, dict) else data
        all_benign_flows.extend(flows)
        all_benign_sources.extend([name] * len(flows))
        print(f"  {name} loaded: {len(flows)} benign flows")
    except FileNotFoundError:
        print(f"  {name} dataset not found. Continuing without it.")


# ==============================================================================
# 2. LOAD MALICIOUS DATASET (MetaSploit TLS 1.3 C2)
# Used across all pipeline phases: Phase 1 normalization (mixed subset), Phase 2 pre-training, Phase 3 scorer fitting/val AUC, and Phase 4 evaluation.
# ==============================================================================
malicious_ms_flows = []

print("Loading MetaSploit dataset (New Attack - C2 traffic)")
try:
    with open(os.path.join(DATASET_DIR, 'ms', 'ms_flows.pkl'), 'rb') as f:
        ms_data = pickle.load(f)
    malicious_ms_flows = ms_data.get('malicious_flows', []) if isinstance(ms_data, dict) else ms_data
    print(f"  MetaSploit loaded: {len(malicious_ms_flows)} malicious flows")
except FileNotFoundError:
    print("  MetaSploit dataset not found.")


# ==============================================================================
# 3. RUN TAGGING & ARTIFACT DIRECTORY CONFIGURATION
# Tags every run-specific output so different sweep configurations never overwrite or silently reuse each other's models, scorers, graphs, or splits.
# ==============================================================================
RUN_TAG = (
    f"zerolabel_mix{MALICIOUS_MIX_FRACTION}"
    f"_ms{MIX_SEED}"
    f"_sc{SCORING_METHOD}"
    f"_t{str(TEMPERATURE).replace('.', 'p')}"   # one artifact set / checkpoint per tau
)
_BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
GRAPHS_DIR = os.path.join(_BASE_DIR, f"TrainingGraphs_{RUN_TAG}")


# ==============================================================================
# 4. BENIGN DATASET SPLITTING (Test -> Validation -> Training)
# ==============================================================================
print(f"{'='*60}")
print("Computing dataset splits")
print(f"{'='*60}")

# Fix global random seeds for deterministic dataset splitting
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

all_benign_indices = list(range(len(all_benign_flows)))
random.shuffle(all_benign_indices)

# 4a. Never-seen test pool (reserved first)
test_benign_count = min(BENIGN_TEST_POOL_SIZE, len(all_benign_indices))
test_benign_indices = all_benign_indices[:test_benign_count]

# 4b. Dedicated validation pool (reserved immediately after Test)
remaining_benign_indices = all_benign_indices[test_benign_count:]
val_benign_count = min(VAL_BENIGN_POOL_SIZE, len(remaining_benign_indices))
val_benign_indices = remaining_benign_indices[:val_benign_count]

# 4c. Training pool (all remaining benign flows)
training_benign_indices = remaining_benign_indices[val_benign_count:]

test_benign_from_pool = [all_benign_flows[i] for i in test_benign_indices]
test_benign_sources = [all_benign_sources[i] for i in test_benign_indices]
val_benign_from_pool = [all_benign_flows[i] for i in val_benign_indices]
training_benign_flows = [all_benign_flows[i] for i in training_benign_indices]


# ==============================================================================
# 5. MALICIOUS DATASET SPLITTING (Test -> Validation -> Contamination Mix)
# Evaluation pools are reserved first using isolated local RNGs so they remain strictly disjoint from the training stream and invariant to MIX_SEED.
# ==============================================================================
remaining_malicious = list(malicious_ms_flows)

# 5a. Never-seen malicious test pool (fixed local seed=0)
test_malicious_pool = []
test_malicious_source_names = []
sampled_test_ms = []

if remaining_malicious:
    test_rng = random.Random(0)
    test_ms_sample = min(len(remaining_malicious), TEST_MALICIOUS_TARGET)
    sampled_test_ms = test_rng.sample(remaining_malicious, test_ms_sample)
    test_malicious_pool = list(sampled_test_ms)
    test_malicious_source_names = ['MetaSploit'] * len(sampled_test_ms)
    selected_test_ids = {id(x) for x in test_malicious_pool}
    remaining_malicious = [x for x in remaining_malicious if id(x) not in selected_test_ids]

print(f"  Reserved never-seen malicious test pool: {len(test_malicious_pool)} flows "
      f"(MetaSploit={len(sampled_test_ms)})")

# 5b. Dedicated validation malicious pool (fixed local seed=1)
val_ms_pool = list(remaining_malicious)
val_malicious_pool = []
sampled_val_ms = []

if val_ms_pool:
    val_rng = random.Random(1)
    val_ms_sample = min(len(val_ms_pool), VAL_MALICIOUS_TARGET)
    sampled_val_ms = val_rng.sample(val_ms_pool, val_ms_sample) if val_ms_sample > 0 else []
    val_malicious_pool = list(sampled_val_ms)
    selected_val_ids = {id(x) for x in val_malicious_pool}
    remaining_malicious = [x for x in val_ms_pool if id(x) not in selected_val_ids]

print(f"  Reserved validation malicious pool: {len(val_malicious_pool)} flows "
      f"(MetaSploit={len(sampled_val_ms)})")


# ==============================================================================
# 6. LABEL-FREE TRAINING STREAM ASSEMBLY
# - train_benign_pool      : All remaining benign flows
# - train_malicious_full   : All remaining MetaSploit flows after Test/Val splits
# - train_malicious_mixed  : Fraction p=MALICIOUS_MIX_FRACTION of train_malicious_full
# - train_malicious_unused : Excluded malicious remainder (saved for export/audit only)
# - training_pool          : Combined unlabeled stream (benign + mixed malicious)
# ==============================================================================
train_benign_pool = list(training_benign_flows)
train_malicious_full = list(remaining_malicious)

# Draw contaminating malicious flows using a local RNG (global RNG state untouched)
target_mixed = int(round(MALICIOUS_MIX_FRACTION * len(train_malicious_full)))
target_mixed = min(target_mixed, len(train_malicious_full))
if train_malicious_full and target_mixed < 1:
    target_mixed = 1

mix_rng = random.Random(MIX_SEED)
train_malicious_mixed = mix_rng.sample(train_malicious_full, target_mixed) if target_mixed > 0 else []
chosen_ids = {id(x) for x in train_malicious_mixed}
train_malicious_unused = [x for x in train_malicious_full if id(x) not in chosen_ids]

# Single unlabeled stream used across Phase 1 (normalization), Phase 2 (pre-training), and Phase 3 (GMM benign-region discovery)
# No labels are attached
training_pool = list(train_benign_pool) + list(train_malicious_mixed)
background_traffic = training_pool

n_benign_train = len(train_benign_pool)
n_malicious_mixed_total = len(train_malicious_mixed)
malicious_share = n_malicious_mixed_total / max(len(training_pool), 1)


# ==============================================================================
# 7. FINAL DATASET SPLIT & PIPELINE SUMMARY
# Ground-truth counts are displayed strictly for diagnostic logging.
# ==============================================================================
print("")
print(f"Final dataset configuration (ZERO LABELS):")
print(f"  Malicious source: {'MetaSploit' if malicious_ms_flows else 'none'}")
print(f"  Phase 1 - Normalization Background (training_pool): {len(background_traffic)} flows")
print(f"    Reserved benign test pool: {len(test_benign_from_pool)} flows")
print(f"    Reserved benign validation pool: {len(val_benign_from_pool)} flows")
print(f"  Phase 2 - Label-free contrastive pre-training pool: {len(training_pool)} flows")
print(f"    Benign flows: {n_benign_train} flows")
print(f"    Mixed malicious flows: {n_malicious_mixed_total} flows ({malicious_share * 100:.1f}% of pool)")
print(f"    Unused malicious flows (export only): {len(train_malicious_unused)} flows")
print(f"    Malicious mix fraction p={MALICIOUS_MIX_FRACTION} (MIX_SEED={MIX_SEED})")
print(f"    Epoch budget: {EPOCH_TOTAL_FLOWS} requested / "
      f"{(EPOCH_TOTAL_FLOWS // PRETRAIN_BATCH_SIZE) * PRETRAIN_BATCH_SIZE} used "
      f"({EPOCH_TOTAL_FLOWS // PRETRAIN_BATCH_SIZE} batches x {PRETRAIN_BATCH_SIZE}; drop_last)")
print(f"  Phase 3 - Label-free clustering-based scoring: {SCORING_METHOD}")
print(f"  Validation Set:")
print(f"    Benign flows: {len(val_benign_from_pool)}")
print(f"    Malicious flows: {len(val_malicious_pool)}")
print(f"  Phase 4 - Evaluation on never-seen flows:")
print(f"    Reserved benign test pool: {len(test_benign_from_pool)} flows")
print(f"    Reserved malicious test pool: {len(test_malicious_pool)} flows")
print(f"{'='*60}")

# %% [markdown]
# ## Dynamic Behaviour Matrix Generation Modules
# 
# Transforms raw packet-level side-channel sequences into contextual **behaviour matrices** ($\mathbb{R}^{B \times K \times D}$, with $K = 20$ and $D = 100$) learned end-to-end via self-attention:
# 
# * **Why a contextual behaviour Mmatrix:** Even when TLS 1.3 payloads are encrypted, packet sizes, inter-arrival times (IAT), and directions retain structural signatures. Unlike static statistical summaries or fixed-window heuristics, learned multi-head self-attention models global inter-packet dependencies across the entire flow prefix, improving resilience against dummy packet injection and timing perturbations.
# * **Module pipeline:**
#   1. **Feature projection MLP:** Maps the 3 normalized packet features (`[length, iat, direction]`) into a $D$-dimensional latent space (`3 -> 32 -> 100` with `GELU` and `LayerNorm`).
#   2. **Sinusoidal positional encoding (`PositionalEncoding`):** Injects deterministic sequence-order information so the permutation-equivariant Transformer distinguishes packet positions $1 \dots K$.
#   3. **Transformer encoder (`DynamicBehaviourGenerator`):** Applies multi-head self-attention (`num_heads=10`, `num_layers=4`, `dim_feedforward=200`, `dropout=0.1`) to produce the contextual Behaviour Matrix.

# %%
# ==============================================================================
# DYNAMIC BEHAVIOUR MATRIX GENERATION (Positional Encoding + Transformer)
# ==============================================================================

class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding module for the Transformer encoder.
    Injects deterministic sequence-order signals into packet embeddings.
    """
    def __init__(self, d_model, max_len=K):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # Shape: [1, max_len, d_model]
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Args:
            x: Packet embedding tensor of shape [batch_size, seq_len, d_model]
        Returns:
            Tensor of shape [batch_size, seq_len, d_model] with positional encoding added
        """
        return x + self.pe[:, :x.size(1), :]


class DynamicBehaviourGenerator(nn.Module):
    """
    Generates contextual Behaviour Matrix embeddings via a Transformer encoder.
    Maps raw packet feature sequences [B, K, 3] to contextual embeddings [B, K, D],
    replacing fixed-window context heuristics with learned multi-head self-attention.
    """
    def __init__(
        self,
        input_features=3,
        embed_dim=BEHAVIOUR_EMBED_DIM,
        num_heads=DYNAMIC_BEHAVIOUR_NUM_HEADS,
        num_layers=DYNAMIC_BEHAVIOUR_NUM_LAYERS,
        dropout=DYNAMIC_BEHAVIOUR_DROPOUT,
        max_len=K,
    ):
        """
        Args:
            input_features: Raw features per packet (3: normalized_length, normalized_iat, direction)
            embed_dim: Output packet embedding dimension (default: BEHAVIOUR_EMBED_DIM = 100)
            num_heads: Number of self-attention heads (default: DYNAMIC_BEHAVIOUR_NUM_HEADS = 10)
            num_layers: Number of Transformer encoder layers (default: DYNAMIC_BEHAVIOUR_NUM_LAYERS = 4)
            dropout: Dropout probability in Transformer layers (default: DYNAMIC_BEHAVIOUR_DROPOUT = 0.1)
            max_len: Maximum supported packet sequence length (default: K = 20)
        """
        super(DynamicBehaviourGenerator, self).__init__()

        # 1. Feature projection MLP: maps 3 raw packet features into embed_dim space
        self.linear_projection = nn.Sequential(
            nn.Linear(input_features, 32),
            nn.GELU(),
            nn.LayerNorm(32),
            nn.Linear(32, embed_dim),
        )

        # 2. Positional encoding: injects packet order information
        self.pos_encoder = PositionalEncoding(embed_dim, max_len=max_len)

        # 3. Transformer encoder: captures global inter-packet context via self-attention
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            batch_first=True,  # Tensor layout: [batch, seq, features]
            dropout=dropout,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

    def forward(self, raw_packets):
        """
        Args:
            raw_packets: Tensor of shape [batch_size, K, 3]
                - batch_size: Number of flows in the batch
                - K: Number of initial packets per flow (default: 20)
                - 3: Packet features [normalized_length, normalized_iat, direction]
        Returns:
            behaviour_matrix: Contextual Behaviour Matrix of shape [batch_size, K, embed_dim]
        """
        projected = self.linear_projection(raw_packets)        # [batch_size, K, embed_dim]
        projected = self.pos_encoder(projected)                # [batch_size, K, embed_dim]
        behaviour_matrix = self.transformer_encoder(projected) # [batch_size, K, embed_dim]
        return behaviour_matrix

# %% [markdown]
# ### Model Definition (`ARTSModel`)
# 
# Combines the contextual sequence generator, position-invariant pooling, deep feature encoder, and contrastive projection head into a single end-to-end architecture without any supervised classification head:
# 
# * **Forward paths:**
#   * `forward_contrastive(x)`: Used exclusively during **Phase 2** pre-training; passes flows through the encoder and `projection_head` ($512 \rightarrow 256 \rightarrow 128$) to compute the NT-Xent contrastive loss.
#   * `forward_encoder(x)`: Used in **Phases 3 and 4** with frozen weights; extracts the $512$-dimensional flow representation $h$ (subsequently L2-normalized by `BenignRegionScorer`) for unsupervised GMM scoring.

# %%
# ==============================================================================
# ARTS MODEL ARCHITECTURE (Behaviour generator + Encoder MLP + Projection Head)
# ==============================================================================
class ARTSModel(nn.Module):
    """
    End-to-end label-free architecture for encrypted traffic representation learning.
    Comprises:
      1. DynamicBehaviourGenerator: Transformer producing [B, K, D] Behaviour Matrices.
      2. Global Max Pooling + encoder_mlp: Position-invariant aggregation into 512-d embeddings.
      3. projection_head: 2-layer MLP projecting 512-d embeddings to 128-d for NT-Xent loss
         (used only during Phase 2 pre-training; no supervised classifier head is included).
    """

    def __init__(self, projection_dim=PROJECTION_DIM, behaviour_embed_dim=BEHAVIOUR_EMBED_DIM):
        super(ARTSModel, self).__init__()

        # --- 1. Dynamic behaviour generator ---
        self.behaviour_generator = DynamicBehaviourGenerator(
            input_features=3,
            embed_dim=behaviour_embed_dim,
            num_heads=DYNAMIC_BEHAVIOUR_NUM_HEADS,
            num_layers=DYNAMIC_BEHAVIOUR_NUM_LAYERS,
            dropout=DYNAMIC_BEHAVIOUR_DROPOUT,
        )

        # --- 2. Deep feature encoder MLP (applied after global max pooling) ---
        # Accepts pooled [B, behaviour_embed_dim] vectors (no flattening required) and outputs compact 512-d representations (vs. 2048-d in ResNet baselines).
        self.encoder_mlp = nn.Sequential(
            nn.Linear(behaviour_embed_dim, ENCODER_FEATURE_DIM),
            nn.LayerNorm(ENCODER_FEATURE_DIM),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.feature_dim = ENCODER_FEATURE_DIM

        # --- 3. Contrastive projection head (Phase 2 pre-training only) ---
        self.projection_head = nn.Sequential(
            nn.Linear(self.feature_dim, PROJECTION_HIDDEN),
            nn.ReLU(),
            nn.Linear(PROJECTION_HIDDEN, projection_dim),
        )

        # NOTE: No classifier head is defined.
        # Benign/malicious decisions are produced in Phase 3 by fitting an unsupervised GMM scorer on frozen encoder embeddings.

    def forward_encoder(self, raw_packets):
        """
        Extracts deep flow representations for downstream clustering and inference.

        Args:
            raw_packets: Normalized flow tensor of shape [batch_size, K, 3].
        Returns:
            Tensor of shape [batch_size, ENCODER_FEATURE_DIM] (unnormalized 512-d embeddings).
        """
        # Contextual packet embeddings: [batch_size, K, behaviour_embed_dim]
        behaviour_matrix = self.behaviour_generator(raw_packets)

        # Position-invariant global max pooling across packet positions: [batch_size, behaviour_embed_dim]
        x, _ = torch.max(behaviour_matrix, dim=1)

        # Deep representation extraction: [batch_size, ENCODER_FEATURE_DIM]
        x = self.encoder_mlp(x)
        return x

    def forward_contrastive(self, x):
        """
        Computes contrastive projections for NT-Xent pre-training (Phase 2).

        Args:
            x: Normalized flow tensor of shape [batch_size, K, 3].
        Returns:
            Projection tensor of shape [batch_size, projection_dim] (unnormalized 128-d vectors).
        """
        h = self.forward_encoder(x)
        z = self.projection_head(h)
        return z

# %% [markdown]
# ### CPU/GPU Pipeline Optimization: Multiprocessing Workers & Cyclic Sampling
# 
# To keep GPU training and inference throughput high without exhausting host RAM or VRAM, raw flow preprocessing is decoupled from model execution:
# - **Chunked inference & Scoring (Phases 3–4):** Flows are normalized on CPU in bounded chunks (`batch_size=16384`) and transferred to GPU in batches, avoiding full-dataset materialization.
# - **Synchronous per-epoch pre-computation (Phase 2):** At the start of each contrastive pre-training epoch, `CyclicFlowSampler` draws a fixed budget of flows without replacement (reshuffling once the pool is exhausted), and a `multiprocessing.Pool` computes both original and augmented normalized tensors in parallel on CPU before GPU forward/backward passes.
# - **Per-worker isolation (`init_worker`):** Initializes process-local references (`worker_shared_stats`, `worker_handshake_pool`, `worker_benign_pool`) and reseeds both `numpy` and `random` per worker PID so forked Linux processes do not generate identical stochastic augmentations.

# %%
# ==============================================================================
# MULTIPROCESSING WORKER STATE & CYCLIC FLOW SAMPLER
# ==============================================================================

# Process-local globals populated once per worker via `init_worker`
worker_shared_stats = None
worker_handshake_pool = None
worker_benign_pool = None


def init_worker(shared_stats, handshake_pool=None, benign_pool=None):
    """
    Worker initializer executed once when each multiprocessing child spawns.
    Binds shared read-only statistics/donor pools to process-local globals and reseeds both `numpy` and `random` RNGs with a PID-unique entropy seed.
    """
    global worker_shared_stats, worker_handshake_pool, worker_benign_pool
    worker_shared_stats = shared_stats
    worker_handshake_pool = handshake_pool
    worker_benign_pool = benign_pool

    # Critical under Linux `fork`: reseed every worker independently to prevent
    # duplicate stochastic augmentations across parallel processes
    seed = (os.getpid() ^ int.from_bytes(os.urandom(4), "little")) & 0xFFFFFFFF
    np.random.seed(seed)
    random.seed(seed)


class CyclicFlowSampler:
    """
    Deterministic sampler that draws flows without replacement until the pool is exhausted, then reshuffles and wraps around seamlessly.
    """

    def __init__(self, flows, seed=42):
        """
        Args:
            flows (Sequence): Source flow collection to sample from.
            seed (int): Local RNG seed for reproducible epoch ordering.
        """
        self.flows = list(flows)
        self.rng = random.Random(seed)
        self._order = []
        self._cursor = 0
        self._reshuffle()

    def _reshuffle(self):
        """Creates a fresh shuffled permutation of the flow pool and resets the cursor."""
        self._order = list(self.flows)
        self.rng.shuffle(self._order)
        self._cursor = 0

    def sample(self, count):
        """
        Draws `count` flows across one or more full shuffled passes over the pool.

        Args:
            count (int): Number of flows to draw.
        Returns:
            list: Sampled flows of length `count` (or empty list if pool is empty).
        """
        if count <= 0 or not self.flows:
            return []

        sampled = []
        while len(sampled) < count:
            if self._cursor >= len(self._order):
                self._reshuffle()

            take = min(count - len(sampled), len(self._order) - self._cursor)
            sampled.extend(self._order[self._cursor:self._cursor + take])
            self._cursor += take

        return sampled

# %% [markdown]
# ### Feature Normalization & Parallel Pre-computation (Phase 1)
# 
# Transforms raw packet sequences into fixed-size, standardized tensors of shape `(N, K, 3)` ready for the Transformer encoder:
# - **Log-transform & Z-score statistics (`build_normalization_stats`):** Applies $\log(1 + x)$ to packet `length` and `iat` across all packets in the unlabeled `training_pool` to compress heavy-tailed distributions, computing global mean and standard deviation without class labels.
# - **Per-flow standardization & Padding (`normalize_flow_features`):** Truncates or zero-pads each flow to the first $K = 20$ packets, standardizes `length` and `iat` via Z-score, and preserves raw packet `direction` ($\pm 1$).
# - **Parallel CPU pre-computation (`precompute_normalized_flows`):** Distributes flow normalization across `MAX_CPU_WORKERS` using `multiprocessing.Pool`, passing `normalization_stats` once per worker at startup to avoid per-task serialization overhead.

# %%
# ==============================================================================
# PHASE 1: LOG-Z-SCORE FEATURE NORMALIZATION & PARALLEL PRE-COMPUTATION
# ==============================================================================

def build_normalization_stats(background_flows):
    """
    Computes global log-transformed mean and standard deviation for packet length and inter-arrival time (IAT) over an unlabeled background flow collection.

    Args:
        background_flows (Sequence[list[dict]]): Unlabeled flows (typically `training_pool`).

    Returns:
        dict: Dictionary containing `'mean_len'`, `'std_len'`, `'mean_iat'`, and `'std_iat'`.
    """
    all_lengths = []
    all_iats = []

    for flow in background_flows:
        for pkt in flow:
            # Apply log(1 + x) to compress heavy-tailed length and IAT distributions
            all_lengths.append(np.log1p(pkt['length']))
            all_iats.append(np.log1p(pkt['iat']))

    stats = {
        'mean_len': np.mean(all_lengths) if all_lengths else 0,
        'std_len': np.std(all_lengths) if all_lengths else 1,
        'mean_iat': np.mean(all_iats) if all_iats else 0,
        'std_iat': np.std(all_iats) if all_iats else 1,
    }
    return stats


def normalize_flow_features(flow, stats, K=K):
    """
    Normalizes a single raw packet flow into a fixed-size (K, 3) feature array.
    Truncates flows longer than K packets and zero-pads shorter flows.

    Args:
        flow (list[dict]): Sequence of packet dicts with `'length'`, `'iat'`, `'direction'`.
        stats (dict): Pre-computed log-mean and log-std statistics.
        K (int): Number of initial packets retained per flow (default: K = 20).

    Returns:
        np.ndarray: Array of shape (K, 3) with columns [z_log_length, z_log_iat, direction].
    """
    normalized_flow = []
    for i in range(K):
        if i < len(flow):
            pkt = flow[i]
            # Z-score standardization on log1p-transformed length and IAT
            log_l = np.log1p(pkt['length'])
            log_t = np.log1p(pkt['iat'])

            l_norm = (log_l - stats['mean_len']) / (stats['std_len'] + 1e-9)
            t_norm = (log_t - stats['mean_iat']) / (stats['std_iat'] + 1e-9)
            d_norm = pkt['direction']
            normalized_flow.append([l_norm, t_norm, d_norm])
        else:
            # Zero-pad flows shorter than K packets
            normalized_flow.append([0.0, 0.0, 0.0])

    return np.array(normalized_flow)


def normalize_worker(flow):
    """Multiprocessing worker wrapper normalizing a single flow using `worker_shared_stats`."""
    return normalize_flow_features(flow, worker_shared_stats, K=K)


def precompute_normalized_flows(flows, normalization_stats, label=""):
    """
    Pre-computes normalized raw feature tensors for a list of flows in parallel across all available CPU workers.

    Args:
        flows (Sequence[list[dict]]): Raw traffic flows to normalize.
        normalization_stats (dict): Dictionary with log-mean/std for length and IAT.
        label (str, optional): Descriptive tag printed in progress logs.

    Returns:
        torch.Tensor: Float32 tensor of shape (N, K, 3) where N = len(flows),
                      K = 20 packets, and 3 = [length, iat, direction].
    """
    n = len(flows)
    n_jobs = MAX_CPU_WORKERS
    chunksize = max(1, n // (n_jobs * 4))
    print(f"Pre-computing {n} normalized flows{' (' + label + ')' if label else ''} using {n_jobs} CPU cores")

    # Distribute normalization across CPU workers; `initargs` serializes
    # `normalization_stats` once per worker process rather than on every task.
    with multiprocessing.Pool(
        processes=n_jobs,
        initializer=init_worker,
        initargs=(normalization_stats,),
        maxtasksperchild=200,
    ) as pool:
        normalized_flows = pool.map(normalize_worker, flows, chunksize=chunksize)

    tensor = torch.from_numpy(np.array(normalized_flows)).float()
    print(f"  Done. Tensor shape: {tensor.shape}, Size: {tensor.nbytes / 1e6:.1f} MB")
    return tensor

# %% [markdown]
# ### TLS 1.3 Protocol Helpers (shared: Phase 1 / 2 / 4)
# 
# Low-level utilities used by both the flow-level obfuscation strategies and the donor-pool builders to parse and manipulate RFC 8446 / RFC 7685 TLS 1.3 records safely:
# - **Handshake boundary detection (`find_tls13_handshake_end`, `has_completed_tls13_handshake`):** Locate the end of the cleartext handshake (after `Client Finished`) and detect whether the handshake completed.
# - **Immutable-record protection (`is_immutable_record`):** Guards `ClientHello`, `ChangeCipherSpec` and `close_notify` records from being altered.
# - **Record (de)coalescing & splitting (`_coalesce_handshake_records`, `split_tls13_record_multi`, `merge_consecutive_tls13_records`, `_sample_realistic_ch_length`):** Split, merge and re-size encrypted records within the valid TLS 1.3 record-length bounds.

# %%
# ==============================================================================
# 1. TLS 1.3 HANDSHAKE PARSING & RECORD MANIPULATION HELPERS
# ==============================================================================
def find_tls13_handshake_end(flow, fallback_limit=HANDSHAKE_LIMIT):
    """
    Finds the inclusive packet index of 'Client Finished' in a TLS 1.3 flow:
    the first encrypted C2S record (>= 18B) occurring after ServerHello and at least one encrypted S2C record (>= 18B). Avoids false positives on HelloRetryRequest + second ClientHello sequences.
    """
    seen_server_hello = False
    seen_s2c_encrypted = False
    for i, pkt in enumerate(flow):
        if i == 0:
            continue
        if pkt['length'] == TLS13_CCS_LEN:
            continue
        if pkt['direction'] == -1:
            if not seen_server_hello:
                seen_server_hello = True
            elif pkt['length'] >= TLS13_MIN_HS_ENC_LEN:
                seen_s2c_encrypted = True
        elif seen_server_hello and seen_s2c_encrypted and pkt['direction'] == 1 and pkt['length'] >= TLS13_MIN_HS_ENC_LEN:
            return i
    return min(len(flow) - 1, fallback_limit - 1)


def has_completed_tls13_handshake(flow, hs_end):
    """Verifies that `hs_end` corresponds to a valid encrypted C2S Client Finished post-S2C."""
    if not flow or hs_end <= 0 or hs_end >= len(flow):
        return False
    cf = flow[hs_end]
    if cf['direction'] != 1 or cf['length'] < TLS13_MIN_HS_ENC_LEN:
        return False
    return any(p['direction'] == -1 and p['length'] >= TLS13_MIN_HS_ENC_LEN for p in flow[1:hs_end])


def is_immutable_record(pkt, idx, hs_end):
    """
    Returns True if a TLS 1.3 record must not be padded or split:
      - ClientHello (idx == 0)
      - ChangeCipherSpec (length == 1)
      - Close Notify alert (length == 19)
      - Any record smaller than the minimum 17B AEAD wrapper
    """
    if idx == 0:
        return True
    if pkt['length'] == TLS13_CCS_LEN or pkt['length'] < TLS13_MIN_ENC_LEN or pkt['length'] == TLS13_CLOSE_NOTIFY:
        return True
    return False


def _sample_realistic_ch_length(current_len):
    """
    Samples a valid RFC 7685 ClientHello padded length:
      - Enforces delta == 0 or delta >= 4 (minimum 4B header of padding extension 0x0015)
      - Never exceeds 2^14 = 16384B (max single TLSPlaintext record size, RFC 8446 § 5.1)
    """
    mode = np.random.choice(['boringssl_512', 'extended_mss', 'pq_ech'], p=[0.45, 0.35, 0.20])
    if mode == 'boringssl_512':
        target = 512
    elif mode == 'extended_mss':
        target = int(np.random.randint(513, 1456))
    else:
        target = int(np.random.randint(1545, 2146))

    if target <= current_len:
        return current_len
    if target - current_len < 4:
        target = current_len + 4
    return min(16384, target)


def _coalesce_handshake_records(records, max_len=TLS13_MAX_ENC_LEN):
    """
    Coalesces consecutive same-direction encrypted handshake records (RFC 8446 § 5.1), reclaiming 17B of AEAD overhead per merged record without exceeding 16401B.
    """
    if len(records) <= 1:
        return [r.copy() for r in records]

    merged = [records[0].copy()]
    for nxt in records[1:]:
        cur = merged[-1]
        net_hs_payload = max(1, nxt['length'] - TLS13_OVERHEAD)
        if cur['length'] + net_hs_payload <= max_len:
            cur['length'] = int(cur['length'] + net_hs_payload)
        else:
            merged.append(nxt.copy())
    return merged


def split_tls13_record_multi(pkt, max_parts=4, exact_parts=None):
    """
    Splits an encrypted TLS 1.3 record into N RFC 8446 § 5.4 compliant fragments:
      - Each fragment carries at least 1B inner payload + 17B AEAD overhead (>= 18B)
      - Requires source record >= 64B to avoid splitting padding-dominated records
    """
    if pkt['length'] < 64:
        return [pkt.copy()]

    hs_payload_len = pkt['length'] - TLS13_OVERHEAD
    max_possible = min(max_parts, hs_payload_len // 16)
    if max_possible < 2:
        return [pkt.copy()]

    if exact_parts is not None:
        n_parts = int(np.clip(exact_parts, 2, max_possible))
    else:
        n_parts = int(np.random.randint(2, max_possible + 1))

    cuts = sorted(random.sample(range(1, hs_payload_len), n_parts - 1))
    boundaries = [0] + cuts + [hs_payload_len]

    fragments = []
    for idx in range(len(boundaries) - 1):
        frag_payload = boundaries[idx + 1] - boundaries[idx]
        frag_iat = pkt['iat'] if idx == 0 else (
            0.0 if np.random.random() < 0.75 else float(np.random.uniform(0.0001, 0.0015))
        )
        fragments.append({
            'length': int(min(TLS13_MAX_ENC_LEN, frag_payload + TLS13_OVERHEAD)),
            'direction': pkt['direction'],
            'iat': frag_iat
        })
    return fragments


def merge_consecutive_tls13_records(flow, hs_end, merge_prob=0.45):
    """
    Post-handshake Record Coalescing (RFC 8446 § 5.1):
      - Merges only consecutive same-direction Application Data records (>= 32B and after hs_end + 2) so distinct ContentTypes (NewSessionTicket/KeyUpdate 0x16 vs. AppData 0x17) are not mixed.
      - Respects directional half-closure after close_notify (RFC 8446 § 6.1) and the 16401B cap.
    """
    if not has_completed_tls13_handshake(flow, hs_end) or len(flow) <= hs_end + 2:
        return [p.copy() for p in flow]

    result = [p.copy() for p in flow[:hs_end + 1]]
    closed_dirs = set()
    i = hs_end + 1
    while i < len(flow):
        curr = flow[i].copy()
        if curr['length'] == TLS13_CLOSE_NOTIFY:
            closed_dirs.add(curr['direction'])

        can_merge_curr = (
            i >= hs_end + 3
            and curr['direction'] not in closed_dirs
            and not is_immutable_record(curr, i, hs_end)
            and curr['length'] >= 32
        )

        if (
            can_merge_curr
            and i + 1 < len(flow)
            and flow[i + 1]['direction'] == curr['direction']
            and not is_immutable_record(flow[i + 1], i + 1, hs_end)
            and flow[i + 1]['length'] >= 32
            and (curr['length'] + flow[i + 1]['length'] - TLS13_OVERHEAD) <= TLS13_MAX_ENC_LEN
            and np.random.random() < merge_prob
        ):
            nxt = flow[i + 1]
            curr['length'] = int(curr['length'] + nxt['length'] - TLS13_OVERHEAD)
            if np.random.random() < 0.5:
                curr['iat'] = float(curr['iat'] + nxt['iat'])
            result.append(curr)
            i += 2
        else:
            result.append(curr)
            i += 1
    return result

# %% [markdown]
# ### Donor Pool Builders (shared: Phase 1 / 2 / 4)
# 
# Extracts realistic donor material from the unlabeled `training_pool` (never from labels) to drive stochastic augmentation and attacker simulation:
# - **`build_benign_pool`:** Samples post-handshake data-zone packet sequences (record length >= 17B, excluding `ClientHello`, `ChangeCipherSpec` and `close_notify`) used by the `IBP` benign-packet insertion strategy.
# - **`build_benign_handshake_pool`:** Extracts per-flow encrypted S2C handshake record-length profiles used by `HPO` handshake morphing.
# - Consumed by Phase 2 (`worker_handshake_pool` / `worker_benign_pool`) and by the Phase 4 robustness benchmark.

# %%
def build_benign_pool(background_traffic, num_samples=100):
    """
    Extracts post-handshake packet sequences (Data Zone, after Client Finished) with record length >= 17B for use in the IBP obfuscation strategy, avoiding in-stream injection of ClientHello, ChangeCipherSpec (1B), or close_notify (19B).

    Args:
        background_traffic (Sequence[list[dict]]): Source flow collection.
        num_samples (int): Maximum number of donor subsequences to extract (default: 100).

    Returns:
        list[list[dict]]: List of contiguous post-handshake packet slices (up to 8 packets each).
    """
    benign_pool = []
    sampled_flows = random.sample(background_traffic, k=min(num_samples * 2, len(background_traffic)))

    for flow in sampled_flows:
        if len(flow) < 4:
            continue
        hs_end = find_tls13_handshake_end(flow)
        app_data_records = [
            pkt.copy() for pkt in flow[hs_end + 1:]
            if pkt['length'] >= TLS13_MIN_ENC_LEN and pkt['length'] != TLS13_CLOSE_NOTIFY
        ]
        if len(app_data_records) > 0:
            start_idx = np.random.randint(0, max(1, len(app_data_records) - 8))
            end_idx = min(len(app_data_records), start_idx + 8)
            benign_pool.append(app_data_records[start_idx:end_idx])
            if len(benign_pool) >= num_samples:
                break

    return benign_pool


def build_benign_handshake_pool(benign_flows, handshake_limit=HANDSHAKE_LIMIT):
    """
    Extracts record length sequences of encrypted S2C handshake records (EncryptedExtensions, Certificate, CertificateVerify, Server Finished) from TLS 1.3 flows for use in HPO handshake morphing.

    Args:
        benign_flows (Sequence[list[dict]]): Source flow collection.
        handshake_limit (int): Fallback packet index when Client Finished is not detected.

    Returns:
        list[list[int]]: Per-flow lists of encrypted S2C handshake record lengths (bytes).
    """
    pool = []
    for flow in benign_flows:
        if len(flow) < 4:
            continue
        hs_end = find_tls13_handshake_end(flow, fallback_limit=handshake_limit)
        s2c_seen = 0
        s2c_enc_lengths = []
        for i in range(1, hs_end + 1):
            if flow[i]['direction'] == -1:
                s2c_seen += 1
                # Exclude the first S2C record (cleartext ServerHello) and CCS records (1B)
                if s2c_seen > 1 and flow[i]['length'] >= TLS13_MIN_ENC_LEN:
                    s2c_enc_lengths.append(int(flow[i]['length']))
        if s2c_enc_lengths:
            pool.append(s2c_enc_lengths)
    return pool


# %% [markdown]
# ### Flow-Level Obfuscation Strategies (Phase 2 Augmentation & Phase 4 Robustness)
# 
# Implements **6 TLS 1.3 protocol-compliant (RFC 8446 / RFC 7685) obfuscation strategies** applied at the **raw packet flow level before normalization**, preserving record-level structural validity:
# 
# * **Protocol-aware guardrails:** Dedicated helpers dynamically locate the end of the TLS 1.3 handshake (`Client Finished`), enforce encrypted record size bounds (`17B` minimum AEAD overhead up to `16,401B` max record length), protect immutable records (`ClientHello`, `ChangeCipherSpec`, `close_notify`), and prevent post-`close_notify` injections in closed directions.
# * **Implemented obfuscation strategies:**
#   1. **Insertion of Dummy Packets (`IDP` - `obfuscate_flow_idp`):** Injects post-handshake `NewSessionTicket` records (S2C) and context-aware dummy bursts (`keepalive_pingpong`, `mtu_decoy_burst`, or `coalesced_noise`) with probability `IDP_Q = 0.45`.
#   2. **Alteration of Packet Rate (`APR` - `obfuscate_flow_apr`):** Reshapes inter-arrival times across three traffic regimes (`bimodal_web`, `heavy_log_jitter`, `de_and_re_coalesce`) using scaling factors in `[APR_FACTOR_MIN, APR_FACTOR_MAX]` (`[0.05, 12.0]`) while avoiding zero RTTs on direction reversals.
#   3. **Insertion of Noise into Packets (`INP` - `obfuscate_flow_inp`):** Applies TLS 1.3 inner-plaintext zero-padding (`bucket_align`, `mtu_or_jumbo`, or `heavy_random`) and multiplicative/additive IAT jitter to post-handshake records with probability `INP_P = 0.75`.
#   4. **Insertion of Benign Packets (`IBP` - `obfuscate_flow_ibp`):** Inserts bursts of 1–3 post-handshake records sampled from legitimate benign donor flows before existing data packets with probability `IBP_PB = 0.45` (without replacing original records).
#   5. **Handshake Padding & Morphing (`HPO` - `obfuscate_flow_handshake_padding`):** Pads `ClientHello` (RFC 7685) and `Client Finished`, morphs/splits/coalesces encrypted S2C handshake records against benign handshake profiles, toggles `ChangeCipherSpec`, and emits post-handshake chaff.
#   6. **Full combined obfuscation (`Full_Combined` - `obfuscate_flow_combined`):** Sequentially chains `HPO`, post-handshake record coalescing, `NewSessionTicket` injection, budgeted `IBP`/`IDP`/record-splitting in the data zone (preserving real payload slots within the $K=20$ window), `INP`, and `APR`.

# %%
# ==============================================================================
# 2. FLOW-LEVEL OBFUSCATION STRATEGIES (6 RFC 8446 / RFC 7685 Compliant Strategies)
# ==============================================================================
def obfuscate_flow_idp(flow, q=IDP_Q, nst_prob=0.5):
    """
    Strategy 1 - IDP (Inserting Dummy Records), RFC 8446 Compliant:
      - Injects post-handshake NewSessionTicket records (S2C) only after a confirmed Client Finished.
      - Inserts keepalive ping-pong, MTU decoy bursts, or coalesced noise in the data zone.
      - Never injects records in a direction after it has sent close_notify (RFC 8446 § 6.1).
    """
    if not flow:
        return []
    hs_end = find_tls13_handshake_end(flow)
    if not has_completed_tls13_handshake(flow, hs_end):
        return [pkt.copy() for pkt in flow]

    augmented = [pkt.copy() for pkt in flow[:hs_end + 1]]

    if np.random.random() < nst_prob:
        n_tickets = int(np.random.randint(1, 3))
        for t_idx in range(n_tickets):
            augmented.append({
                'length': int(np.random.randint(180, 320)),
                'direction': -1,
                'iat': float(np.random.uniform(0.0005, 0.015)) if t_idx == 0 else 0.0
            })

    closed_dirs = set()
    for pkt in flow[hs_end + 1:]:
        pkt_copy = pkt.copy()
        is_cn = (pkt_copy['length'] == TLS13_CLOSE_NOTIFY)

        if not is_cn and np.random.random() < q:
            burst_len = int(np.random.choice([1, 2, 3], p=[0.45, 0.35, 0.20]))
            mode = np.random.choice(['keepalive_pingpong', 'mtu_decoy_burst', 'coalesced_noise'])

            for b in range(burst_len):
                if mode == 'keepalive_pingpong':
                    target_dir = pkt_copy['direction'] * (-1 if b % 2 == 0 else 1)
                    if target_dir in closed_dirs:
                        continue
                    d_iat = float(np.random.uniform(0.0002, 0.008))
                    dummy = {
                        'length': int(np.random.randint(TLS13_MIN_ENC_LEN, 90)),
                        'direction': target_dir,
                        'iat': d_iat
                    }
                    if pkt_copy['iat'] > d_iat:
                        pkt_copy['iat'] = max(0.0001, pkt_copy['iat'] - d_iat)

                elif mode == 'mtu_decoy_burst':
                    if pkt_copy['direction'] in closed_dirs:
                        continue
                    dummy = {
                        'length': int(np.random.randint(1100, 4096)),
                        'direction': pkt_copy['direction'],
                        'iat': float(np.random.uniform(0.001, 0.025)) if b == 0 else 0.0
                    }

                else:  # coalesced_noise
                    if pkt_copy['direction'] in closed_dirs:
                        continue
                    dummy = {
                        'length': int(np.random.randint(64, 1400)),
                        'direction': pkt_copy['direction'],
                        'iat': pkt_copy['iat'] if b == 0 else 0.0
                    }
                    pkt_copy['iat'] = 0.0

                augmented.append(dummy)

        if is_cn:
            closed_dirs.add(pkt_copy['direction'])
        augmented.append(pkt_copy)
    return augmented


def obfuscate_flow_apr(flow, factor_min=APR_FACTOR_MIN, factor_max=APR_FACTOR_MAX):
    """
    Strategy 2 - APR (Altered Packet Rate), Multi-Regime Timing Shaping:
      - Perturbs inter-arrival times under one of three regimes ('bimodal_web', 'heavy_log_jitter', or 'de_and_re_coalesce') using [factor_min, factor_max].
      - Ensures non-zero RTT delays (iat > 0) across direction reversals.
    """
    if not flow:
        return []
    augmented = []
    hs_end = find_tls13_handshake_end(flow)
    regime = np.random.choice(['bimodal_web', 'heavy_log_jitter', 'de_and_re_coalesce'])

    for i, pkt in enumerate(flow):
        pkt_copy = pkt.copy()
        if i == 0:
            pkt_copy['iat'] = 0.0
        elif i <= hs_end:
            if pkt_copy['iat'] > 0.0:
                pkt_copy['iat'] = pkt_copy['iat'] * float(np.random.uniform(0.2, 4.0))
        else:
            prev_dir = augmented[-1]['direction'] if augmented else pkt_copy['direction']
            dir_changed = (pkt_copy['direction'] != prev_dir)

            if regime == 'bimodal_web':
                if dir_changed and np.random.random() < 0.65:
                    pkt_copy['iat'] = float(np.random.uniform(0.08, 1.8))
                elif dir_changed:
                    pkt_copy['iat'] = float(np.random.uniform(0.0002, 0.008))
                else:
                    pkt_copy['iat'] = 0.0 if np.random.random() < 0.4 else float(np.random.uniform(0.0001, 0.004))

            elif regime == 'heavy_log_jitter':
                if pkt_copy['iat'] > 0.0:
                    log_factor = float(np.exp(np.random.uniform(np.log(factor_min), np.log(factor_max))))
                    additive_spike = float(np.random.exponential(0.15)) if np.random.random() < 0.35 else 0.0
                    pkt_copy['iat'] = max(1e-5, pkt_copy['iat'] * log_factor + additive_spike)
                elif np.random.random() < 0.35 or dir_changed:
                    pkt_copy['iat'] = float(np.random.uniform(0.001, 0.025))

            else:  # de_and_re_coalesce
                if pkt_copy['iat'] == 0.0 and (np.random.random() < 0.5 or dir_changed):
                    pkt_copy['iat'] = float(np.random.uniform(0.002, 0.05))
                elif pkt_copy['iat'] > 0.0 and not dir_changed and np.random.random() < 0.5:
                    pkt_copy['iat'] = 0.0
                elif pkt_copy['iat'] > 0.0:
                    pkt_copy['iat'] = pkt_copy['iat'] * float(np.random.uniform(factor_min, factor_max))

        augmented.append(pkt_copy)
    return augmented


def obfuscate_flow_inp(flow, p=INP_P):
    """
    Strategy 3 - INP (TLS 1.3 Inner Plaintext Zero-Padding & IAT Noise):
      - Pads post-handshake mutable records up to TLS13_MAX_ENC_LEN (16401B, RFC 8446 § 5.4) using 'bucket_align', 'mtu_or_jumbo', or 'heavy_random' strategies, plus IAT jitter.
    """
    if not flow:
        return []
    hs_end = find_tls13_handshake_end(flow)
    augmented = []
    pad_strategy = np.random.choice(['bucket_align', 'mtu_or_jumbo', 'heavy_random'])

    for i, pkt in enumerate(flow):
        pkt_copy = pkt.copy()
        if i > hs_end and not is_immutable_record(pkt_copy, i, hs_end):
            if np.random.random() < p:
                curr_len = pkt_copy['length']

                if pad_strategy == 'bucket_align':
                    larger_buckets = [b for b in BENIGN_SIZE_BUCKETS if b > curr_len + 64]
                    if larger_buckets:
                        target = int(random.choice(larger_buckets[:3]))
                        jitter_b = int(np.random.randint(-15, 32))
                        pkt_copy['length'] = int(min(TLS13_MAX_ENC_LEN, max(curr_len, target + jitter_b)))
                    else:
                        pkt_copy['length'] = int(min(TLS13_MAX_ENC_LEN, curr_len + int(np.random.randint(256, 2048))))

                elif pad_strategy == 'mtu_or_jumbo':
                    if curr_len < 1300 and np.random.random() < 0.7:
                        pkt_copy['length'] = int(np.random.randint(1340, 1461))
                    else:
                        pkt_copy['length'] = int(min(TLS13_MAX_ENC_LEN, curr_len + int(np.random.randint(1024, 6000))))

                else:  # heavy_random
                    pad_bytes = int(np.random.randint(200, 3500))
                    pkt_copy['length'] = int(min(TLS13_MAX_ENC_LEN, curr_len + pad_bytes))

                if pkt_copy['iat'] > 0.0:
                    jitter = float(np.exp(np.random.uniform(np.log(0.25), np.log(4.0))))
                    micro_noise = float(np.random.uniform(0.0, 0.04))
                    pkt_copy['iat'] = max(1e-5, pkt_copy['iat'] * jitter + micro_noise)

        augmented.append(pkt_copy)
    return augmented


def obfuscate_flow_ibp(flow, benign_pool, p_b=IBP_PB, burst_min=1, burst_max=3):
    """
    Strategy 4 - IBP (Inserting Benign Packets), RFC 8446 Compliant:
      - Injects bursts of 1–3 post-handshake records sampled from `benign_pool` before existing data records (without replacing them), respecting close_notify.
    """
    if not flow or not benign_pool:
        return [pkt.copy() for pkt in flow]

    hs_end = find_tls13_handshake_end(flow)
    if not has_completed_tls13_handshake(flow, hs_end):
        return [pkt.copy() for pkt in flow]

    augmented = [pkt.copy() for pkt in flow[:hs_end + 1]]
    closed_dirs = set()

    for pkt in flow[hs_end + 1:]:
        pkt_copy = pkt.copy()
        is_cn = (pkt_copy['length'] == TLS13_CLOSE_NOTIFY)

        if not is_cn and np.random.random() < p_b:
            donor_seq = random.choice(benign_pool)
            if donor_seq:
                burst_size = min(len(donor_seq), int(np.random.randint(burst_min, burst_max + 1)))
                start_idx = int(np.random.randint(0, max(1, len(donor_seq) - burst_size + 1)))
                for b_idx, b_pkt in enumerate(donor_seq[start_idx:start_idx + burst_size]):
                    if b_pkt['direction'] in closed_dirs:
                        continue
                    benign_copy = b_pkt.copy()
                    benign_copy['length'] = int(np.clip(benign_copy['length'], TLS13_MIN_ENC_LEN, TLS13_MAX_ENC_LEN))
                    if b_idx == 0 and benign_copy['iat'] <= 0.0:
                        benign_copy['iat'] = float(np.random.uniform(0.001, 0.025))
                    augmented.append(benign_copy)

        if is_cn:
            closed_dirs.add(pkt_copy['direction'])
        augmented.append(pkt_copy)
    return augmented


def obfuscate_flow_handshake_padding(
    flow,
    handshake_pool,
    handshake_limit=HANDSHAKE_LIMIT,
    ch_pad_prob=0.5,
    cf_pad_prob=0.6,
    s2c_morph_prob=0.65,
    coalesce_prob=0.40,
    ccs_toggle_prob=0.30,
    post_hs_chaff_prob=0.45,
):
    """
    Strategy 5 - HPO (Handshake Padding, Flight Coalescing/Splitting, CCS Toggle & Post-HS Chaff), 100% compliant with RFC 8446 and RFC 7685.
    """
    if not flow:
        return []

    target_profile = random.choice(handshake_pool) if handshake_pool else None
    hs_end = find_tls13_handshake_end(flow, fallback_limit=handshake_limit)
    augmented = [pkt.copy() for pkt in flow]

    # Verify explicitly that `hs_end` is a valid encrypted C2S Client Finished
    has_valid_cf = (
        0 < hs_end < len(augmented)
        and augmented[hs_end]['direction'] == 1
        and augmented[hs_end]['length'] >= TLS13_MIN_HS_ENC_LEN
    )

    # 1. ClientHello padding extension (RFC 7685 § 3: delta == 0 or >= 4, max 16384B)
    if augmented[0]['direction'] == 1 and np.random.random() < ch_pad_prob:
        augmented[0]['length'] = int(_sample_realistic_ch_length(augmented[0]['length']))

    # 2. Client Finished record padding (RFC 8446 § 5.4: max 16401B)
    if has_valid_cf and np.random.random() < cf_pad_prob:
        augmented[hs_end]['length'] = int(min(
            TLS13_MAX_ENC_LEN,
            augmented[hs_end]['length'] + int(np.random.randint(64, 900))
        ))

    # Locate cleartext ServerHello (first S2C), existing CCS records, and encrypted S2C handshake records
    s2c_cleartext_idx = None
    s2c_enc_indices = []
    has_any_c2s_ccs = False
    has_any_s2c_ccs = False

    for i in range(1, min(hs_end + 1, len(augmented))):
        pkt = augmented[i]
        if pkt['length'] == TLS13_CCS_LEN:
            if pkt['direction'] == 1:
                has_any_c2s_ccs = True
            elif pkt['direction'] == -1:
                has_any_s2c_ccs = True
            continue

        if pkt['direction'] == -1:
            if s2c_cleartext_idx is None:
                s2c_cleartext_idx = i
            elif pkt['length'] >= TLS13_MIN_HS_ENC_LEN:
                s2c_enc_indices.append(i)

    # 3. Reshape encrypted S2C handshake flight (only records >= 18B; never 0-byte AppData before Client Finished)
    morphed_s2c = []
    unmatched_prof_lengths = []

    if s2c_enc_indices:
        s2c_records = [augmented[idx].copy() for idx in s2c_enc_indices]

        if target_profile:
            if len(s2c_records) > 1 and len(target_profile) < len(s2c_records) and np.random.random() < coalesce_prob:
                s2c_records = _coalesce_handshake_records(s2c_records)

            prof_cursor = 0
            max_s2c_records = max(len(s2c_records), K - 6)

            for idx_r, rec in enumerate(s2c_records):
                remaining_prof = len(target_profile) - prof_cursor
                remaining_src = len(s2c_records) - idx_r
                room_left = max_s2c_records - (len(morphed_s2c) + remaining_src - 1)

                if (
                    remaining_prof > remaining_src
                    and room_left > 1
                    and rec['length'] >= 64
                    and np.random.random() < s2c_morph_prob
                ):
                    desired_parts = min(remaining_prof - remaining_src + 1, room_left, 4)
                    frags = split_tls13_record_multi(rec, max_parts=desired_parts, exact_parts=desired_parts)
                else:
                    frags = [rec.copy()]

                for f_pkt in frags:
                    if prof_cursor < len(target_profile):
                        t_len = int(target_profile[prof_cursor])
                        if f_pkt['length'] < t_len:
                            f_pkt['length'] = int(min(TLS13_MAX_ENC_LEN, t_len))
                        prof_cursor += 1
                    morphed_s2c.append(f_pkt)

            # Any remaining target profile lengths are emitted AFTER Client Finished as AppData chaff
            if prof_cursor < len(target_profile):
                unmatched_prof_lengths = [int(x) for x in target_profile[prof_cursor:]]
        else:
            for rec in s2c_records:
                r_mod = rec.copy()
                if np.random.random() < s2c_morph_prob:
                    r_mod['length'] = int(min(TLS13_MAX_ENC_LEN, r_mod['length'] + int(np.random.randint(128, 2048))))
                morphed_s2c.append(r_mod)

    # Reconstruct flow with single-CCS toggles and post-Finished chaff
    new_flow = []
    enc_set = set(s2c_enc_indices)
    s2c_inserted = False

    for i, pkt in enumerate(augmented):
        # Toggle single C2S CCS right after ClientHello (only if no C2S CCS already exists)
        if i == 0:
            new_flow.append(pkt.copy())
            if has_valid_cf and not has_any_c2s_ccs and np.random.random() < ccs_toggle_prob:
                new_flow.append({
                    'length': TLS13_CCS_LEN,
                    'direction': 1,
                    'iat': 0.0 if np.random.random() < 0.85 else float(np.random.uniform(0.0001, 0.001))
                })
            continue

        # Toggle single S2C CCS right after ServerHello (only if no S2C CCS already exists)
        if i == s2c_cleartext_idx:
            new_flow.append(pkt.copy())
            if has_valid_cf and not has_any_s2c_ccs and np.random.random() < ccs_toggle_prob:
                new_flow.append({
                    'length': TLS13_CCS_LEN,
                    'direction': -1,
                    'iat': 0.0 if np.random.random() < 0.85 else float(np.random.uniform(0.0001, 0.001))
                })
            continue

        # Optional removal of existing handshake CCS (always valid in TLS 1.3, RFC 8446 App. D.4)
        if pkt['length'] == TLS13_CCS_LEN and i <= hs_end and np.random.random() < ccs_toggle_prob:
            continue

        if i in enc_set:
            if not s2c_inserted:
                new_flow.extend(morphed_s2c)
                s2c_inserted = True
        else:
            new_flow.append(pkt.copy())

            # 4. Only AFTER confirmed Client Finished: zero-payload Application Data chaff (RFC 8446 § 5.4)
            if has_valid_cf and i == hs_end:
                # 4a. Post-Finished C2S chaff
                if len(new_flow) < K - 2 and np.random.random() < post_hs_chaff_prob:
                    new_flow.append({
                        'length': int(np.random.randint(TLS13_MIN_ENC_LEN, 320)),
                        'direction': 1,
                        'iat': 0.0 if np.random.random() < 0.75 else float(np.random.uniform(0.0001, 0.002))
                    })
                # 4b. Post-Finished S2C chaff (NewSessionTicket / 0-byte AppData, RFC 8446 § 4.6.1 & § 5.4)
                for extra_len in unmatched_prof_lengths:
                    if len(new_flow) >= K - 1:
                        break
                    if np.random.random() < post_hs_chaff_prob:
                        new_flow.append({
                            'length': int(np.clip(extra_len, TLS13_MIN_ENC_LEN, TLS13_MAX_ENC_LEN)),
                            'direction': -1,
                            'iat': float(np.random.uniform(0.0002, 0.005))
                        })

    return new_flow


def obfuscate_flow_combined(flow, benign_pool=None, handshake_pool=None):
    """
    Strategy 6 - Full Combined Obfuscation (Evaluation Scenario 7), 100% TLS 1.3 Compliant:
      - Chains HPO, post-handshake record coalescing, NewSessionTicket injection, budget-capped IBP/IDP/record-splitting (preserving real application records within K=20), global INP length padding, and APR timing shaping.
    """
    if not flow:
        return []

    # 1. HPO (strong but non-saturating probabilities)
    aug = obfuscate_flow_handshake_padding(
        flow, handshake_pool, handshake_limit=HANDSHAKE_LIMIT,
        ch_pad_prob=0.70, cf_pad_prob=0.70, s2c_morph_prob=0.70,
        coalesce_prob=0.45, ccs_toggle_prob=0.35, post_hs_chaff_prob=0.45
    )
    hs_end = find_tls13_handshake_end(aug, fallback_limit=HANDSHAKE_LIMIT)

    if not has_completed_tls13_handshake(aug, hs_end):
        return obfuscate_flow_apr(aug, factor_min=APR_FACTOR_MIN, factor_max=APR_FACTOR_MAX)[:K]

    if np.random.random() < 0.45:
        aug = merge_consecutive_tls13_records(aug, hs_end, merge_prob=0.45)
        hs_end = find_tls13_handshake_end(aug, fallback_limit=HANDSHAKE_LIMIT)

    combined_stream = [pkt.copy() for pkt in aug[:hs_end + 1]]

    # 2. Post-handshake NewSessionTicket (only if sufficient room remains within K)
    if len(combined_stream) <= K - 5 and np.random.random() < 0.45:
        combined_stream.append({
            'length': int(np.random.randint(180, 340)),
            'direction': -1,
            'iat': float(np.random.uniform(0.0005, 0.015))
        })

    # 3. Data Zone: budgeted IBP + IDP + record splitting
    closed_dirs = set()
    injected_count = 0
    max_data_injections = 5  # Prevent dummy/benign bursts from crowding out all K=20 slots

    for pkt in aug[hs_end + 1:]:
        if len(combined_stream) >= K + 2:
            break

        pkt_copy = pkt.copy()
        is_close_notify = (pkt_copy['length'] == TLS13_CLOSE_NOTIFY)

        if not is_close_notify and injected_count < max_data_injections and np.random.random() < 0.45:
            if benign_pool and np.random.random() < 0.50:
                donor_seq = random.choice(benign_pool)
                if donor_seq:
                    burst_size = min(len(donor_seq), int(np.random.randint(1, 3)))
                    start_idx = int(np.random.randint(0, max(1, len(donor_seq) - burst_size + 1)))
                    for b_idx, b_pkt in enumerate(donor_seq[start_idx:start_idx + burst_size]):
                        if b_pkt['direction'] in closed_dirs or injected_count >= max_data_injections:
                            continue
                        b_copy = b_pkt.copy()
                        b_copy['length'] = int(np.clip(b_copy['length'], TLS13_MIN_ENC_LEN, TLS13_MAX_ENC_LEN))
                        if b_idx == 0 and b_copy['iat'] <= 0.0:
                            b_copy['iat'] = float(np.random.uniform(0.001, 0.02))
                        combined_stream.append(b_copy)
                        injected_count += 1
            else:
                if np.random.random() < 0.5:
                    target_dir = pkt_copy['direction'] * -1
                    if target_dir not in closed_dirs:
                        combined_stream.append({
                            'length': int(np.random.randint(TLS13_MIN_ENC_LEN, 110)),
                            'direction': target_dir,
                            'iat': float(np.random.uniform(0.0002, 0.006))
                        })
                        injected_count += 1
                elif pkt_copy['direction'] not in closed_dirs:
                    combined_stream.append({
                        'length': int(np.random.randint(300, 1420)),
                        'direction': pkt_copy['direction'],
                        'iat': float(np.random.uniform(0.001, 0.025))
                    })
                    injected_count += 1

        if is_close_notify:
            closed_dirs.add(pkt_copy['direction'])

        if not is_close_notify and pkt_copy['length'] >= 64 and np.random.random() < 0.35:
            frags = split_tls13_record_multi(pkt_copy, max_parts=2)
            combined_stream.extend(frags)
        else:
            combined_stream.append(pkt_copy)

    # 4. Global length padding (INP) and timing shaping (APR)
    combined_stream = obfuscate_flow_inp(combined_stream, p=0.65)
    combined_stream = obfuscate_flow_apr(
        combined_stream,
        factor_min=APR_FACTOR_MIN,
        factor_max=APR_FACTOR_MAX
    )

    return combined_stream[:K]

# %% [markdown]
# ### C2-Aware Traffic Augmentation Strategy (Phase 2 Contrastive Pre-Training)
# 
# Generates protocol-compliant positive views (`c2_aware_augmentation_k20`) for self-supervised contrastive learning in **Phase 2** by simulating realistic TLS 1.3 evasion techniques (RFC 8446 / RFC 7685) at the raw packet flow level:
# 
# - **Intensity scaling (`scale`):** Modulates all transformation probabilities and timing ranges according to the per-batch activation intensity (`AUG_PROB_MIN`–`AUG_PROB_MAX`), preventing over-invariance on clean traffic.
# - **Window budget preservation:** Caps dummy insertions (`max_data_dummies = max(2, K // 4)`) and gates `NewSessionTicket` injection so that at least ~75% of the $K = 20$ observation window remains available for genuine flow records.
# - **Multi-stage augmentation pipeline:**
#   1. **Handshake morphing (`HPO`):** Applies moderate `ClientHello` / `Client Finished` padding, S2C handshake morphing against `worker_handshake_pool`, `ChangeCipherSpec` toggling, and post-handshake chaff (falling back to timing-only `APR` if the handshake is incomplete).
#   2. **Post-handshake record shaping:** Optionally coalesces consecutive same-direction Application Data records and injects a synthetic S2C `NewSessionTicket`.
#   3. **Budgeted dummy burst injection:** Inserts 1–2 bidirectional or same-direction dummy records in the data zone while respecting directional `close_notify` half-closures.
#   4. **Multi-scale IAT jitter & Structural record perturbation:** Applies log-uniform timing jitter (enforcing positive RTT delays on direction reversals) alongside either multi-fragment record splitting (`split_tls13_record_multi`) or RFC 8446 bucket/random padding.

# %%
# ==============================================================================
# C2-AWARE TRAFFIC AUGMENTATION (Phase 2 Contrastive Pre-Training)
# ==============================================================================
def c2_aware_augmentation_k20(flow, k=K, handshake_limit=HANDSHAKE_LIMIT, scale=1.0):
    """
    TLS 1.3 compliant (RFC 8446 / RFC 7685) C2-aware traffic augmentation calibrated for Phase 2 contrastive pre-training:
      - Scales HPO and data-zone perturbation probabilities by `scale` to avoid over-invariance on unmodified traffic.
      - Reserves ~75% of the K=20 packet window for genuine flow records.
      - Strictly respects handshake completion state and directional `close_notify` closures.

    Args:
        flow (list[dict]): Raw packet sequence of a single traffic flow. 
        k (int): Maximum number of packets retained in the output window (default: K = 20).
        handshake_limit (int): Fallback packet index when Client Finished is not detected.
        scale (float): Activation intensity multiplier clipped to [0.05, 1.0].

    Returns:
        list[dict]: Augmented raw packet sequence truncated to at most `k` records.
    """
    if not flow:
        return []

    scale = float(np.clip(scale, 0.05, 1.0))

    # 1. Handshake morphing (HPO) with moderate, scale-modulated probabilities (safely handles an empty `worker_handshake_pool`)
    if np.random.random() < scale:
        morphed_flow = obfuscate_flow_handshake_padding(
            flow,
            worker_handshake_pool,
            handshake_limit=handshake_limit,
            ch_pad_prob=0.50 * scale,
            cf_pad_prob=0.60 * scale,
            s2c_morph_prob=0.65 * scale,
            coalesce_prob=0.35 * scale,
            ccs_toggle_prob=0.25 * scale,
            post_hs_chaff_prob=0.30 * scale,
        )
    else:
        morphed_flow = [pkt.copy() for pkt in flow]

    hs_end = find_tls13_handshake_end(morphed_flow, fallback_limit=handshake_limit)

    # If the handshake is incomplete (truncated capture or HelloRetryRequest), restrict to timing jitter
    if not has_completed_tls13_handshake(morphed_flow, hs_end):
        return obfuscate_flow_apr(
            morphed_flow,
            factor_min=1.0 - scale * (1.0 - APR_FACTOR_MIN),
            factor_max=1.0 + scale * (APR_FACTOR_MAX - 1.0),
        )[:k]

    # 2. Post-handshake Record Coalescing (homogeneous Application Data only, scaled)
    if np.random.random() < (0.35 * scale):
        morphed_flow = merge_consecutive_tls13_records(morphed_flow, hs_end, merge_prob=0.50 * scale)
        hs_end = find_tls13_handshake_end(morphed_flow, fallback_limit=handshake_limit)

    augmented = [pkt.copy() for pkt in morphed_flow[:hs_end + 1]]

    # 3. Optional post-handshake NewSessionTicket (S2C) when ample room remains in window `k`
    if len(augmented) <= k - 6 and np.random.random() < (0.35 * scale):
        augmented.append({
            'length': int(np.random.randint(180, 350)),
            'direction': -1,
            'iat': float(np.random.uniform(0.0005, 0.015))
        })

    # Scale data-zone perturbation parameters by `scale`
    eff_idp_q = IDP_Q * scale
    eff_apr_min = 1.0 - scale * (1.0 - APR_FACTOR_MIN)
    eff_apr_max = 1.0 + scale * (APR_FACTOR_MAX - 1.0)

    closed_dirs = set()
    dummies_inserted = 0
    max_data_dummies = max(2, k // 4)  # Reserve at least ~75% of window `k` for genuine records

    # 4. DATA ZONE (Post-handshake)
    for pkt in morphed_flow[hs_end + 1:]:
        if len(augmented) >= k:
            break

        pkt_copy = pkt.copy()
        is_close_notify = (pkt_copy['length'] == TLS13_CLOSE_NOTIFY)

        # 4a. Dummy Burst Injection (respects per-direction close_notify and window budget `k`)
        if (
            not is_close_notify
            and dummies_inserted < max_data_dummies
            and np.random.random() < eff_idp_q
        ):
            n_dummies = int(np.random.choice([1, 2], p=[0.65, 0.35]))
            for _ in range(n_dummies):
                if len(augmented) >= k or dummies_inserted >= max_data_dummies:
                    break
                if np.random.random() < 0.5:
                    target_dir = pkt_copy['direction'] * -1
                    if target_dir in closed_dirs:
                        continue
                    d_iat = float(np.random.uniform(0.0002, 0.006))
                    dummy = {
                        'length': int(np.random.randint(TLS13_MIN_ENC_LEN, 120)),
                        'direction': target_dir,
                        'iat': d_iat
                    }
                else:
                    if pkt_copy['direction'] in closed_dirs:
                        continue
                    d_iat = float(np.random.uniform(0.001, 0.03))
                    dummy = {
                        'length': int(np.random.randint(256, 1460)),
                        'direction': pkt_copy['direction'],
                        'iat': d_iat
                    }
                if pkt_copy['iat'] > d_iat:
                    pkt_copy['iat'] = max(0.0001, pkt_copy['iat'] - d_iat)
                augmented.append(dummy)
                dummies_inserted += 1

            if len(augmented) >= k:
                break

        if is_close_notify:
            closed_dirs.add(pkt_copy['direction'])

        # 4b. Multi-scale IAT jitter (enforces IAT > 0 across direction reversals)
        prev_dir = augmented[-1]['direction'] if augmented else pkt_copy['direction']
        dir_changed = (pkt_copy['direction'] != prev_dir)
        if pkt_copy['iat'] > 0.0:
            log_jitter = float(np.exp(np.random.uniform(np.log(eff_apr_min), np.log(eff_apr_max))))
            pkt_copy['iat'] = max(1e-5, pkt_copy['iat'] * log_jitter)
        elif np.random.random() < (0.25 * scale) or dir_changed:
            pkt_copy['iat'] = float(np.random.uniform(0.0005, 0.01))

        # 4c. Structural record action: Multi-split (records >= 64B) or RFC 8446 padding
        if (
            not is_close_notify
            and pkt_copy['length'] >= 64
            and np.random.random() < (0.35 * scale)
            and len(augmented) + 1 < k
        ):
            fragments = split_tls13_record_multi(pkt_copy, max_parts=3)
            for frag in fragments:
                if len(augmented) >= k:
                    break
                if np.random.random() < (0.40 * scale):
                    frag['length'] = int(min(TLS13_MAX_ENC_LEN, frag['length'] + int(np.random.randint(32, 512))))
                augmented.append(frag)
        else:
            if not is_close_notify and pkt_copy['length'] >= TLS13_MIN_ENC_LEN and np.random.random() < (0.50 * scale):
                target_bucket = random.choice(BENIGN_SIZE_BUCKETS)
                if target_bucket > pkt_copy['length']:
                    pkt_copy['length'] = int(min(TLS13_MAX_ENC_LEN, target_bucket + int(np.random.randint(0, 64))))
                else:
                    pkt_copy['length'] = int(min(TLS13_MAX_ENC_LEN, pkt_copy['length'] + int(np.random.randint(128, 1500))))
            augmented.append(pkt_copy)

    return augmented[:k]

# %% [markdown]
# ### Augmented Flows Pre-Computation (Phase 2 Positive Views)
# 
# Generates normalized positive views `(N, K, 3)` in parallel on CPU at the start of each Phase 2 contrastive pre-training epoch:
# 
# - **Per-batch intensity modulation (`flow_act_probs`):** Scales perturbation probabilities and timing ranges according to each flow's assigned batch activation probability `act_prob` (clipped to `[0.05, 1.0]`).
# - **Dual-branch stochastic augmentation (`augmented_normalized_worker`):**
#   - **Branch A (`50%` probability):** Applies `c2_aware_augmentation_k20` scaled by `act_prob`, optionally chained with `INP` length/IAT noise and `IBP` benign packet injection.
#   - **Branch B (`50%` probability):** Independently samples and composes individual TLS 1.3 modules (`HPO`, `INP`, `APR`, `IDP`, `IBP`) instead of calling `obfuscate_flow_combined` directly, avoiding literal memorization of the Phase 4 **Scenario 7 (`Full_Combined`)** evaluation pipeline. A lightweight `INP` fallback guarantees that at least one transformation is always applied so the augmented view never collapses into an identical copy of the original flow.
# - **Synchronous parallel execution (`precompute_augmented_normalized_flows`):** Distributes raw-flow augmentation and Log-Z-score normalization across `MAX_CPU_WORKERS` via `multiprocessing.Pool` before feeding the aligned tensors into the GPU training loop.

# %%
# ==============================================================================
# PHASE 2: PARALLEL AUGMENTED VIEW GENERATION & NORMALIZATION
# ==============================================================================
def augmented_normalized_worker(task):
    """
    Multiprocessing worker that applies stochastic TLS 1.3 traffic augmentation to a single raw flow and returns its Log-Z-score normalized (K, 3) feature array.

    Args:
        task (tuple[list[dict], float] | list[dict]): Either a `(flow, act_prob)` pair with a batch-specific activation probability, or a raw `flow` (in which case `act_prob` is sampled uniformly from `[AUG_PROB_MIN, AUG_PROB_MAX]`).

    Returns:
        np.ndarray: Normalized augmented feature array of shape (K, 3).
    """
    # Support both a (flow, act_prob) tuple and a standalone flow (fallback)
    if isinstance(task, tuple):
        flow, act_prob = task
    else:
        flow = task
        act_prob = float(np.random.uniform(AUG_PROB_MIN, AUG_PROB_MAX))

    act_prob = float(np.clip(act_prob, 0.05, 1.0))

    # Scale perturbation probabilities and timing bounds by the batch activation intensity
    eff_inp_p = INP_P * act_prob
    eff_idp_q = IDP_Q * act_prob
    eff_ibp_pb = IBP_PB * act_prob
    eff_apr_min = 1.0 - act_prob * (1.0 - APR_FACTOR_MIN)
    eff_apr_max = 1.0 + act_prob * (APR_FACTOR_MAX - 1.0)

    r = np.random.rand()

    if r < 0.50:
        # Branch 1: Scale-modulated C2-aware augmentation + optional extra INP/IBP shaping
        aug_flow = c2_aware_augmentation_k20(flow, k=K, scale=act_prob)
        if np.random.rand() < (0.5 * act_prob):
            aug_flow = obfuscate_flow_inp(aug_flow, p=eff_inp_p)
        if np.random.rand() < (0.4 * act_prob) and worker_benign_pool:
            aug_flow = obfuscate_flow_ibp(aug_flow, worker_benign_pool, p_b=eff_ibp_pb)
    else:
        # Branch 2: Independent stochastic composition of individual obfuscation modules.
        # NOTE: It is avoided calling `obfuscate_flow_combined()` directly here so that Phase 4 Scenario 7 (Full_Combined) is not memorized verbatim during pre-training.
        aug_flow = [pkt.copy() for pkt in flow]
        applied_any = False

        if np.random.rand() < act_prob:
            aug_flow = obfuscate_flow_handshake_padding(
                aug_flow,
                worker_handshake_pool,
                ch_pad_prob=0.50 * act_prob,
                cf_pad_prob=0.60 * act_prob,
                s2c_morph_prob=0.65 * act_prob,
                coalesce_prob=0.35 * act_prob,
                ccs_toggle_prob=0.25 * act_prob,
                post_hs_chaff_prob=0.30 * act_prob,
            )
            applied_any = True
        if np.random.rand() < act_prob:
            aug_flow = obfuscate_flow_inp(aug_flow, p=eff_inp_p)
            applied_any = True
        if np.random.rand() < act_prob:
            aug_flow = obfuscate_flow_apr(aug_flow, factor_min=eff_apr_min, factor_max=eff_apr_max)
            applied_any = True
        if np.random.rand() < (0.6 * act_prob):
            aug_flow = obfuscate_flow_idp(aug_flow, q=eff_idp_q)
            applied_any = True
        if worker_benign_pool and np.random.rand() < (0.5 * act_prob):
            aug_flow = obfuscate_flow_ibp(aug_flow, worker_benign_pool, p_b=eff_ibp_pb)
            applied_any = True

        # Guarantee: if no module fired (e.g., at low `act_prob`), apply a light INP perturbation so the augmented view is never identical to the original flow
        if not applied_any:
            aug_flow = obfuscate_flow_inp(aug_flow, p=max(0.15, eff_inp_p))

    return normalize_flow_features(aug_flow[:K], worker_shared_stats, K=K)


def precompute_augmented_normalized_flows(flows, normalization_stats, label="augmented", flow_act_probs=None):
    """
    Pre-computes augmented and normalized feature tensors for all flows in parallel across CPU workers. Called synchronously at the start of each pre-training epoch.

    Args:
        flows (Sequence[list[dict]]): Raw traffic flows to augment.
        normalization_stats (dict): Log-mean and log-std normalization statistics.
        label (str, optional): Descriptive tag printed in progress logs.
        flow_act_probs (Sequence[float], optional): Per-flow activation probabilities aligned with `flows`.

    Returns:
        torch.Tensor: Float32 tensor of shape (N, K, 3) containing normalized augmented views.
    """
    n = len(flows)
    n_jobs = MAX_CPU_WORKERS
    chunksize = max(1, n // (n_jobs * 4))
    print(f"  Pre-computing {n} augmented normalized flows ({label}) using {n_jobs} CPU cores ...")

    # Pair each flow with its assigned batch activation probability when provided
    if flow_act_probs is not None:
        tasks = list(zip(flows, flow_act_probs))
    else:
        tasks = flows

    with multiprocessing.Pool(
        processes=n_jobs,
        initializer=init_worker,
        initargs=(normalization_stats, worker_handshake_pool, worker_benign_pool),
        maxtasksperchild=200,
    ) as pool:
        augmented_flows = pool.map(augmented_normalized_worker, tasks, chunksize=chunksize)

    tensor = torch.from_numpy(np.array(augmented_flows)).float()
    print(f"  Done ({label}). Shape: {tensor.shape}, Size: {tensor.nbytes / 1e6:.1f} MB")
    return tensor

# %% [markdown]
# ### Early Stopping Utility
# 
# Monitors the average epoch-level NT-Xent training loss during Phase 2 contrastive pre-training to prevent overfitting and unnecessary compute:
# - **Improvement criterion:** Triggers a reset of the stagnation counter whenever the current epoch loss improves by at least `min_delta` (`current_loss < best_loss - min_delta`).
# - **CPU weight snapshotting:** Clones the best `model.state_dict()` onto CPU memory to avoid extra GPU VRAM overhead, restoring the optimal weights via `restore_best()` once training stops or reaches `patience` epochs without improvement.

# %%
# ==============================================================================
# EARLY STOPPING & BEST-WEIGHT CHECKPOINTING
# ==============================================================================
class EarlyStopping:
    """
    Tracks epoch-level training loss, snapshots the best model weights on CPU, and signals when training should halt after `patience` non-improving epochs.
    """

    def __init__(self, patience=5, min_delta=1e-4):
        """
        Args:
            patience (int): Consecutive epochs without sufficient improvement before stopping.
            min_delta (float): Minimum loss decrease required to qualify as an improvement.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float('inf')
        self.counter = 0
        self.best_state = None

    def step(self, current_loss, model):
        """
        Evaluates the current epoch loss and updates internal tracking state.

        Args:
            current_loss (float): Average loss for the completed epoch.
            model (nn.Module): Model whose weights are snapshotted upon improvement.

        Returns:
            bool: True if stagnation counter reached `patience` and training should stop.
        """
        if current_loss < self.best_loss - self.min_delta:
            # Improvement found: update best loss, reset counter, and snapshot weights on CPU
            self.best_loss = current_loss
            self.counter = 0
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            # No sufficient improvement: increment stagnation counter
            self.counter += 1

        return self.counter >= self.patience

    def restore_best(self, model):
        """Restores the best model weights snapshotted during training."""
        if self.best_state is not None:
            model.load_state_dict(self.best_state)

# %% [markdown]
# ### Contrastive Loss (NT-Xent)
# 
# Serves as the **sole training objective** during Phase 2 pre-training, operating entirely without class labels:
# - **Symmetric positive pairs:** Given a batch of $N$ flows, original projections $z_i$ and augmented projections $z'_i$ are L2-normalized and concatenated into $2N$ views. Both directional pairs $(z_i, z'_i)$ and $(z'_i, z_i)$ act as positives, while the remaining $2N - 2$ views in the batch act as negatives.
# - **Temperature scaling:** Cosine similarities are scaled by $\tau = \text{TEMPERATURE}$ (`0.15`) to sharpen separation between positive pairs and negative distractors.

# %%
# ==============================================================================
# CONTRASTIVE LOSS FUNCTION (Symmetric NT-Xent)
# ==============================================================================
def contrastive_loss(z_i, z_j, TEMPERATURE=TEMPERATURE):
    """
    Computes the symmetric normalized temperature-scaled cross-entropy (NT-Xent) loss over a batch of original and augmented flow projections.

    Args:
        z_i (torch.Tensor): Projections of original flows, shape (N, projection_dim).
        z_j (torch.Tensor): Projections of augmented flows, shape (N, projection_dim).
        TEMPERATURE (float): Temperature scaling parameter tau (default: TEMPERATURE).

    Returns:
        torch.Tensor: Scalar mean NT-Xent loss across all 2N views in the batch.
    """
    batch_size = z_i.shape[0]

    # Concatenate original and augmented views: [Orig_1, ..., Orig_N, Aug_1, ..., Aug_N]
    z = torch.cat([z_i, z_j], dim=0)        # Shape: (2*N, projection_dim)
    z = F.normalize(z, dim=1)               # L2-normalize rows for cosine similarity

    # Compute temperature-scaled exponential similarity matrix (2N x 2N)
    sim_matrix = torch.mm(z, z.T)
    sim_matrix = torch.exp(sim_matrix / TEMPERATURE)

    # Mask out self-similarity along the main diagonal (k != i)
    diag_mask = torch.eye(sim_matrix.size(0), dtype=torch.bool, device=sim_matrix.device)
    sim_matrix = sim_matrix.masked_fill(diag_mask, 0)

    # Denominator: sum over all non-self views k != i, shape (2*N,)
    denom = torch.sum(sim_matrix, dim=1)

    # Numerator: exp(sim(z_i, z'_i) / tau) for both (orig -> aug) and (aug -> orig)
    pos_sim_1 = torch.diag(torch.mm(z[:batch_size], z[batch_size:].T))  # sim(orig, aug)
    pos_sim_2 = torch.diag(torch.mm(z[batch_size:], z[:batch_size].T))  # sim(aug, orig)

    numerator_1 = torch.exp(pos_sim_1 / TEMPERATURE)
    numerator_2 = torch.exp(pos_sim_2 / TEMPERATURE)
    numerators = torch.cat([numerator_1, numerator_2], dim=0)  # Shape: (2*N,)

    # Mean negative log-likelihood across all 2N positive pairs
    loss = -torch.log(numerators / denom)
    return torch.mean(loss)

# %% [markdown]
# ### Contrastive Pre-Training Function (Phase 2)
# 
# Trains `ARTSModel` end-to-end without any class labels on the single contaminated `training_pool` (benign + mixed malicious flows) using symmetric NT-Xent loss:
# 
# - **Cyclic epoch sampling (`CyclicFlowSampler`):** Draws `flows_per_epoch = (EPOCH_TOTAL_FLOWS // batch_size) * batch_size` flows per epoch (`12,288` flows across `48` batches by default) without replacement across passes, reshuffling automatically once the pool wraps around.
# - **Batch-level augmentation scheduling:** Draws a per-batch activation probability from `[AUG_PROB_MIN, AUG_PROB_MAX]` using a deterministic epoch-seeded RNG (`MIX_SEED + epoch * 1000`). Normalized original and augmented views are pre-computed synchronously on CPU, and `DataLoader(..., shuffle=False)` preserves contiguous `batch_size` blocks so each batch matches its assigned augmentation intensity (global ordering is already randomized by `CyclicFlowSampler`).
# - **AMP training, checkpointing & early stopping:** Optimizes `ARTSModel` via `Adam` and Automatic Mixed Precision (`AMP`), supports mid-run resumption from `ARTS_PRETRAIN_CHECKPOINT`, tracks epoch loss with `EarlyStopping`, and restores the lowest-loss weights upon completion.

# %%
# ==============================================================================
# PHASE 2: SELF-SUPERVISED CONTRASTIVE PRE-TRAINING LOOP
# ==============================================================================
def run_contrastive_pretraining_with_recycling(
    training_pool,
    normalization_stats,
    epochs=PRETRAIN_MAX_EPOCHS,
    batch_size=PRETRAIN_BATCH_SIZE,
    learning_rate=1e-3,
    patience=10,
    malicious_id_set=None,
    temperature=TEMPERATURE,
):
    """
    Runs fully unsupervised contrastive pre-training over the single label-free `training_pool` stream using symmetric NT-Xent loss on (original, augmented) views.

    Synchronous per-epoch pipeline:
      1. Draws `(EPOCH_TOTAL_FLOWS // batch_size) * batch_size` flows from a single `CyclicFlowSampler` and assigns each batch an augmentation activation probability.
      2. Pre-computes normalized original and augmented tensors in parallel on CPU.
      3. Trains with `DataLoader(num_workers=0, shuffle=False, drop_last=True)` and Automatic Mixed Precision (AMP) on GPU, saving periodic checkpoints and restoring the best `EarlyStopping` weights at the end.

    Args:
        training_pool (Sequence[list[dict]]): Unlabeled raw flows (benign + mixed malicious).
        normalization_stats (dict): Pre-computed log-mean/std statistics for normalization.
        epochs (int): Maximum number of pre-training epochs (default: PRETRAIN_MAX_EPOCHS).
        batch_size (int): Mini-batch size (default: PRETRAIN_BATCH_SIZE = 256).
        learning_rate (float): Learning rate for the Adam optimizer (default: 1e-3).
        patience (int): Early stopping patience in epochs (default: 10).
        malicious_id_set (set[int], optional): Object `id()` set of mixed malicious flows, used strictly for per-epoch diagnostic logging and never inside the loss.

    Returns:
        ARTSModel: Trained model with best early-stopping weights restored.
    """
    print(f"--- Phase 2: Fully Unsupervised Contrastive Pre-training with Epoch Recycling (Max Epochs: {epochs}, Patience: {patience}) ---")

    if not training_pool:
        raise ValueError("run_contrastive_pretraining_with_recycling requires a non-empty training_pool")

    # --- 1. Sampler & Epoch Budget Setup ---
    # Single cyclic sampler over the entire unlabeled training stream (no labeled/unlabeled split)
    sampler = CyclicFlowSampler(training_pool, seed=42)

    if USE_CUDA:
        torch.backends.cudnn.benchmark = True

    n_batches_target = max(1, EPOCH_TOTAL_FLOWS // batch_size)  # e.g., 12500 // 256 = 48 batches
    flows_per_epoch = n_batches_target * batch_size             # e.g., 12288 flows used (remainder dropped)
    print(f"Resource config: MAX_CPU_WORKERS={MAX_CPU_WORKERS}")
    print(
        f"Epoch budget: EPOCH_TOTAL_FLOWS={EPOCH_TOTAL_FLOWS}, batch_size={batch_size}, "
        f"batches={n_batches_target}, flows_used={flows_per_epoch} (drop_last=True)"
    )
    print(f"Training pool size: {len(training_pool)} flows (no labels passed to the loss)")

    # --- 2. Model, Optimizer, AMP & Checkpoint Resumption ---
    model = ARTSModel().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scaler = torch.amp.GradScaler('cuda', enabled=USE_CUDA)
    early_stopping = EarlyStopping(patience=patience)

    checkpoint_path = os.getenv("ARTS_PRETRAIN_CHECKPOINT", "").strip()
    start_epoch = 0
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"Found pre-training checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scaler_state = checkpoint.get("scaler_state")
        if scaler_state is not None:
            scaler.load_state_dict(scaler_state)
        start_epoch = int(checkpoint.get("epoch", 0))
        early_stopping.best_loss = float(checkpoint.get("best_loss", float("inf")))
        early_stopping.counter = int(checkpoint.get("early_counter", 0))
        best_state = checkpoint.get("best_state")
        if best_state is not None:
            early_stopping.best_state = best_state
        print(f"Resuming contrastive pre-training from epoch {start_epoch + 1}")

    model.train()

    # --- 3. Epoch Training Loop ---
    for epoch in range(start_epoch, epochs):
        # Sample all flows for the epoch at once so CPU workers can normalize/augment
        # the full epoch in a single multiprocessing pool pass
        epoch_flows = sampler.sample(flows_per_epoch)
        if len(epoch_flows) < flows_per_epoch:
            print(
                f"  NOTE: epoch {epoch + 1} is reusing flows because the available pool is smaller than "
                f"the requested {flows_per_epoch} samples"
            )

        # Diagnostic logging only (ground-truth IDs are never passed to the model or loss)
        if malicious_id_set is not None:
            n_malicious_epoch = sum(1 for flow in epoch_flows if id(flow) in malicious_id_set)
            n_benign_epoch = len(epoch_flows) - n_malicious_epoch
            malicious_share_epoch = n_malicious_epoch / max(len(epoch_flows), 1)
        else:
            n_benign_epoch, n_malicious_epoch, malicious_share_epoch = len(epoch_flows), 0, 0.0

        # Draw a per-batch augmentation activation probability for this epoch
        aug_rng = np.random.default_rng(MIX_SEED + epoch * 1000)
        batch_act_probs = aug_rng.uniform(AUG_PROB_MIN, AUG_PROB_MAX, size=n_batches_target)

        # Assign each contiguous block of `batch_size` flows its batch activation probability
        epoch_act_probs = []
        for b in range(n_batches_target):
            epoch_act_probs.extend([float(batch_act_probs[b])] * batch_size)

        print(
            f"Building normalized flows for epoch {epoch} (recycled sampling): "
            f"benign={n_benign_epoch}, malicious={n_malicious_epoch} "
            f"(malicious share={malicious_share_epoch * 100:.1f}%) | "
            f"Batch aug prob: [{batch_act_probs.min():.2f}, {batch_act_probs.max():.2f}] "
            f"(mean={batch_act_probs.mean():.2f})"
        )
        flows_orig = precompute_normalized_flows(epoch_flows, normalization_stats, label=f"epoch {epoch} original")
        flows_aug = precompute_augmented_normalized_flows(
            epoch_flows,
            normalization_stats,
            label=f"epoch {epoch}",
            flow_act_probs=epoch_act_probs,
        )

        # Keep original and augmented tensors row-aligned; `shuffle=False` preserves the contiguous `batch_size` blocks paired with `batch_act_probs[b]` (flow order is already shuffled upstream by `CyclicFlowSampler`).
        dataset = TensorDataset(flows_orig, flows_aug)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=USE_CUDA,
            drop_last=True,
        )

        total_loss = 0.0
        n_batches_seen = 0

        for batch_orig, batch_aug in dataloader:
            batch_orig = batch_orig.to(DEVICE, non_blocking=True)
            batch_aug = batch_aug.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=DEVICE.type, enabled=USE_CUDA):
                z_i = model.forward_contrastive(batch_orig)
                z_j = model.forward_contrastive(batch_aug)
                # Symmetric NT-Xent over all flows in the batch (no supervised term or labels)
                loss = contrastive_loss(z_i, z_j, TEMPERATURE=temperature)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            n_batches_seen += 1

        avg_loss = total_loss / max(n_batches_seen, 1)
        stop = early_stopping.step(avg_loss, model)
        stop_marker = " [best]" if early_stopping.counter == 0 else f" [no improvement {early_stopping.counter}/{patience}]"
        print(f"Epoch [{epoch + 1}/{epochs}] | Contrastive Loss: {avg_loss:.4f}{stop_marker}")

        if checkpoint_path and ((epoch + 1) % CHECKPOINT_EVERY_EPOCHS == 0 or stop):
            checkpoint_payload = {
                "epoch": epoch + 1,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scaler_state": scaler.state_dict() if USE_CUDA else None,
                "best_loss": early_stopping.best_loss,
                "early_counter": early_stopping.counter,
                "best_state": early_stopping.best_state,
            }
            torch.save(checkpoint_payload, checkpoint_path)
            print(f"  Checkpoint saved: {checkpoint_path}")

        if stop:
            print(f"Early stopping triggered at epoch {epoch + 1}. Restoring best weights.")
            break

    # --- 4. Best-Weight Restoration ---
    if USE_CUDA:
        torch.cuda.empty_cache()

    early_stopping.restore_best(model)
    print("Pre-training Complete - Encoder weights learned")
    return model

# %% [markdown]
# ### Label-Free Scoring: Discovery of the Benign Region in Embedding Space (Phase 3)
# 
# Once contrastive pre-training completes, the encoder is frozen and an unsupervised **2-component gaussian mixture model (`gmm2_mean`)** is fitted **once** on the L2-normalized embeddings of `training_pool` (benign + mixed malicious, without any labels):
# 
# - **Model specification:** A 2-component `GaussianMixture` with diagonal covariance (`covariance_type="diag"`, `reg_covar=1e-4`) is fitted in the $512$-dimensional embedding space.
# - **Benign component identification (`gmm2_mean`):** Under a benign-dominated traffic stream, the benign cluster is identified without labels as the gaussian component whose L2-normalized mean $\hat{\mu}_c$ has the highest cosine similarity with the normalized global mean $\hat{\mu}_{\text{global}}$ of `training_pool`:
#   $$c_{\text{benign}} = \arg\max_{c \in \{0, 1\}} \big(\hat{\mu}_c^\top \hat{\mu}_{\text{global}}\big), \qquad c_{\text{malicious}} = 1 - c_{\text{benign}}$$
# - **Maliciousness score:** Each flow embedding $\hat{h}$ is scored in $[0, 1]$ via its posterior probability of belonging to the non-benign component, $s(\hat{h}) = P(c = c_{\text{malicious}} \mid \hat{h})$.
# - **Scorer interface:** Exposes `score_batch` (for pre-normalized GPU/CPU tensors) and `score_flows` (for chunked normalization and scoring of raw flows), returning scores in $[0, 1]$ consumed by Phase 4 calibration and evaluation.

# %%
# ==============================================================================
# PHASE 3: UNSUPERVISED BENIGN-REGION DISCOVERY & GMM SCORER (gmm2_mean)
# ==============================================================================

def _normalize_embedding_rows(x):
    """L2-normalize a 2D numpy embedding matrix row-wise (safe for zero-norm rows)."""
    x = np.asarray(x, dtype=np.float64)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    # Skip full copy when embeddings are already L2-normalized at extraction time
    nonzero = norm > 0
    if np.allclose(norm[nonzero], 1.0, atol=1e-5):
        return x
    return x / np.maximum(norm, 1e-12)


class BenignRegionScorer:
    """
    Unsupervised 2-component GMM scorer fitted on `training_pool` embeddings.

    Holds a reference to the frozen encoder so that `score_batch` (for already-normalized tensors)
    and `score_flows` (for raw traffic flows) can compute embeddings and return a temperature-scaled
    maliciousness score in [0, 1] without posterior sigmoid saturation.
    """

    def __init__(self, method, model, device=None):
        self.method = method
        self.model = model
        self.device = device if device is not None else next(model.parameters()).device
        self.global_mean = None
        self.benign_component = None
        self.malicious_component = None
        self.gmm = None
        self.logit_center = 0.0
        self.logit_scale = 1.0
        self.fitted = False

    # ------------------------------------------------------------------
    # Embedding Helpers
    # ------------------------------------------------------------------
    def embed_normalized_batch(self, normalized_batch):
        """Embed an already-normalized (N, K, 3) tensor and return L2-normalized float64 embeddings."""
        self.model.eval()
        device = normalized_batch.device
        use_cuda = device.type == "cuda"
        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, enabled=use_cuda):
                h = self.model.forward_encoder(normalized_batch)
            h = F.normalize(h.float(), dim=1)
        return h.detach().cpu().numpy().astype(np.float64)

    def embed_flows(self, flows, normalization_stats, batch_size=16384, label="scorer-embedding"):
        """Normalize and embed raw flows in chunks to bound CPU/GPU memory usage."""
        n = len(flows)
        if n == 0:
            return np.zeros((0, ENCODER_FEATURE_DIM), dtype=np.float64)
        chunks = []
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            normalized = precompute_normalized_flows(
                flows[start:end], normalization_stats, label=f"{label} [{start + 1}-{end}]"
            ).to(self.device)
            chunks.append(self.embed_normalized_batch(normalized))
            del normalized
            if USE_CUDA:
                torch.cuda.empty_cache()
        return np.concatenate(chunks, axis=0)

    # ------------------------------------------------------------------
    # Unsupervised Fitting (training_pool only)
    # ------------------------------------------------------------------
    def fit(self, embeddings):
        """Fit a 2-component diagonal GMM and identify the benign component via `gmm2_mean`."""
        H = _normalize_embedding_rows(embeddings)
        if H.shape[0] < 2:
            raise ValueError("BenignRegionScorer.fit requires at least 2 training embeddings")
        self.global_mean = H.mean(axis=0)

        # Diagonal covariance is faster and numerically more stable in 512-d than full covariance
        gmm = GaussianMixture(
            n_components=2,
            covariance_type="diag",
            reg_covar=1e-4,
            random_state=42,
            n_init=5,
            max_iter=300,
        )
        gmm.fit(H)

        # Benign heuristic (gmm2_mean): component whose mean has highest cosine similarity to global_mean
        means = _normalize_embedding_rows(gmm.means_)
        global_unit = self.global_mean / max(np.linalg.norm(self.global_mean), 1e-12)
        benign = int(np.argmax(means @ global_unit))

        self.gmm = gmm
        self.benign_component = benign
        self.malicious_component = 1 - benign
        self.fitted = True

        # Label-free temperature scaling on training_pool log-odds to prevent [0, 1] saturation
        delta_train = self._log_odds(H)
        self.logit_center = 0.0
        self.logit_scale = float(max(np.quantile(np.abs(delta_train), 0.999) / 6.0, 1e-6))
        return self

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------
    def _log_odds(self, H):
        """Compute log-odds log(pi_m * N(h|mu_m, Sigma_m)) - log(pi_b * N(h|mu_b, Sigma_b)) in float64."""
        wlp = self.gmm._estimate_weighted_log_prob(H)
        return wlp[:, self.malicious_component] - wlp[:, self.benign_component]

    def score_embeddings(self, embeddings):
        """Map embeddings to temperature-scaled maliciousness scores in [0, 1]."""
        if not self.fitted:
            raise RuntimeError("BenignRegionScorer must be fitted before scoring")
        H = _normalize_embedding_rows(embeddings)
        z = (self._log_odds(H) - self.logit_center) / self.logit_scale
        return expit(z)

    def score_batch(self, normalized_batch):
        """Score an already-normalized (N, K, 3) tensor; returns a float32 tensor on the input device."""
        embeddings = self.embed_normalized_batch(normalized_batch)
        scores = self.score_embeddings(embeddings)
        return torch.from_numpy(scores.astype(np.float32)).to(normalized_batch.device)

    def score_flows(self, flows, normalization_stats, batch_size=16384, label="scorer"):
        """Score raw flows (normalization -> embedding -> GMM log-odds score) in memory-bounded chunks."""
        n = len(flows)
        if n == 0:
            return np.zeros((0,), dtype=np.float32)
        all_scores = []
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            normalized = precompute_normalized_flows(
                flows[start:end], normalization_stats, label=f"{label} [{start + 1}-{end}]"
            ).to(self.device)
            all_scores.append(self.score_batch(normalized).detach().cpu().numpy())
            del normalized
            if USE_CUDA:
                torch.cuda.empty_cache()
        return np.concatenate(all_scores).astype(np.float32)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def state_dict(self):
        """Serializable scorer state (fitted GMM, component indices, scaling params, and metadata)."""
        return {
            "scoring_method": self.method,
            "benign_component": self.benign_component,
            "malicious_component": self.malicious_component,
            "global_mean": self.global_mean,
            "gmm": self.gmm,
            "logit_center": self.logit_center,
            "logit_scale": self.logit_scale,
            "target_fpr": TARGET_FPR,
        }


def fit_scorer_on_training_pool(model, training_pool_embeddings, method):
    """Fit the label-free GMM scorer on `training_pool` embeddings and return it."""
    scorer = BenignRegionScorer(method, model=model, device=next(model.parameters()).device)
    scorer.fit(training_pool_embeddings)
    print(
        f"  [Scorer:{method}] benign_component={scorer.benign_component} "
        f"malicious_component={scorer.malicious_component} "
        f"logit_scale={scorer.logit_scale:.4f}"
    )
    return scorer

# %% [markdown]
# ## Model Evaluation & Adversarial Robustness (Phase 4)
# 
# Evaluates the frozen encoder and fitted `BenignRegionScorer` (`gmm2_mean`) on the **disjoint, never-seen test pool** (`test_benign_from_pool` + `test_malicious_pool`). Binary predictions are produced using the **label-free `benign_region_quantile` decision threshold** calibrated on the validation pool at `TARGET_FPR = 0.01`, while ground-truth labels are used **exclusively at this final reporting step** to compute `F1`, `Recall`, `ROC-AUC`, and the confusion matrix (`TP`, `TN`, `FP`, `FN`).
# 
# ### Evaluation scenarios (Clean baseline + 6 TLS 1.3 obfuscation strategies)
# * **Baseline - Clean test:** Unmodified never-seen benign and malicious test flows.
# * **Robustness benchmark (6 protocol-compliant obfuscation strategies applied prior to normalization):**
#   1. **IDP (Inserting Dummy Packets, `IDP_Q = 0.45`):** Injects post-handshake `NewSessionTicket` records and decoy bursts (`keepalive_pingpong`, `mtu_decoy_burst`, `coalesced_noise`).
#   2. **APR (Altered Packet Rate, `APR_FACTOR` $\in$ `[0.05, 12.0]`):** Reshapes inter-arrival times across three traffic regimes (`bimodal_web`, `heavy_log_jitter`, `de_and_re_coalesce`).
#   3. **INP (Inserting Noise into Packets, `INP_P = 0.75`):** Applies RFC 8446 inner-plaintext zero-padding (`bucket_align`, `mtu_or_jumbo`, `heavy_random`) combined with IAT jitter.
#   4. **IBP (Inserting Benign Packets, `IBP_PB = 0.45`):** Inserts bursts of 1–3 post-handshake records sampled from legitimate benign donor flows.
#   5. **HPO (Handshake Padding & Morphing):** Applies RFC 7685 `ClientHello` padding, `Client Finished` padding, S2C handshake record splitting/coalescing/morphing, `ChangeCipherSpec` toggling, and post-handshake chaff.
#   6. **Full combined (`Full_Combined`):** Sequentially chains `HPO`, post-handshake record coalescing, `NewSessionTicket` injection, budget-capped `IBP`/`IDP`/record-splitting, `INP`, and `APR`.

# %%
# ==============================================================================
# PHASE 4: BATCHED INFERENCE & EVALUATION METRICS
# ==============================================================================
def evaluate_behaviour_matrices(
    model,
    behaviour_gpu,
    labels_gpu,
    eval_batch_size=256,
    threshold=0.5,
    return_probs=False,
    score_fn=None,
):
    """
    Runs batched inference on pre-normalized flow tensors using the label-free scorer and computes classification metrics (F1, Recall, ROC-AUC, and Confusion Matrix).

    Args:
        model (ARTSModel): Frozen ARTS model (kept for interface compatibility).
        behaviour_gpu (torch.Tensor): Pre-normalized flow tensor of shape (N, K, 3) on device.
        labels_gpu (torch.Tensor): Ground-truth binary labels of shape (N,) (reporting only).
        eval_batch_size (int): Batch size for forward passes (default: 256).
        threshold (float): Decision threshold in [0, 1] applied to maliciousness scores.
        return_probs (bool): If True, also returns the 1D numpy array of predicted scores.
        score_fn (callable): Required callable mapping a (B, K, 3) tensor to scores in [0, 1].

    Returns:
        tuple: `(f1, recall, auc)` or `(f1, recall, auc, all_probs_np)` if `return_probs=True`.
    """
    if score_fn is None:
        raise ValueError("evaluate_behaviour_matrices requires a score_fn (embeddings -> score)")

    model.eval()
    n = behaviour_gpu.shape[0]

    all_preds = []
    all_probs = []

    # Batched inference loop (no gradients required)
    with torch.no_grad():
        for i in range(0, n, eval_batch_size):
            batch = behaviour_gpu[i:i + eval_batch_size]
            scores = score_fn(batch).detach().float().view(-1)  # Label-free score in [0, 1]
            all_probs.append(scores.cpu())
            all_preds.append((scores.cpu() >= threshold).long())

    # Concatenate batch outputs on CPU and convert to NumPy for scikit-learn metrics
    all_probs_np = torch.cat(all_probs).cpu().numpy()
    all_preds_np = torch.cat(all_preds).cpu().numpy()
    all_targets_np = labels_gpu.cpu().numpy()

    # Compute F1, Recall, and ROC-AUC against ground-truth evaluation labels
    f1 = f1_score(all_targets_np, all_preds_np, zero_division=0)
    recall = recall_score(all_targets_np, all_preds_np, zero_division=0)
    try:
        auc = roc_auc_score(all_targets_np, all_probs_np)
        if np.isnan(auc):
            auc = 0.0
    except ValueError:
        auc = 0.0

    print(f"Evaluation Results:\nF1: {f1:.4f}\nRecall: {recall:.4f}\nAUC: {auc:.4f}")

    tn, fp, fn, tp = confusion_matrix(all_targets_np, all_preds_np, labels=[0, 1]).ravel()
    print(f"Confusion Matrix: TP={tp}, TN={tn}, FP={fp}, FN={fn}")

    if return_probs:
        return f1, recall, auc, all_probs_np
    return f1, recall, auc

# %% [markdown]
# ### Robustness Benchmark & Diagnostic Visualization Utilities (Phase 4)
# 
# Orchestrates the end-to-end Phase 4 evaluation across the clean baseline and all 6 TLS 1.3 obfuscation scenarios, generating per-source diagnostic breakdowns and publication-ready PDF figures under `GRAPHS_DIR`:
# 
# * **Visualization & Per-source diagnostics:**
#   * `plot_confusion_matrix`: Renders and exports the $2 \times 2$ confusion matrix at the calibrated `benign_region_quantile` threshold to `GRAPHS_DIR/ConfusionMatrices/confusion_matrix_<scenario>.pdf`.
#   * `plot_scenario_distributions`: Exports a 3-panel maliciousness score histogram (Global, ground-truth benign, and ground-truth malicious) with the decision threshold overlaid to `GRAPHS_DIR/Distributions/distribution_<scenario>.pdf`.
#   * `print_confusion_matrices_per_source`: Logs per-dataset/per-family (`one-vs-rest`) confusion counts, `FPR`, `Recall`, and `Precision` so individual benign or C2 traffic sources can be audited separately.
# * **End-to-end evaluation suite (`complete_test`):**
#   * Evaluates 7 scenarios sequentially: `Clean`, `IDP_Dummy`, `APR_Delay`, `INP_Noise`, `IBP_Benign`, `Handshake_Morphing`, and `Full_Combined`.
#   * **Crucial protocol rule:** Obfuscation is applied **exclusively to malicious test flows (`label == 1`)** at the raw packet level prior to normalization, while benign test flows retain their original features to measure false-positive stability accurately.

# %%
# ==============================================================================
# PHASE 4: VISUALIZATION, PER-SOURCE DIAGNOSTICS & ROBUSTNESS BENCHMARK
# ==============================================================================

def plot_confusion_matrix(labels_np, probs_np, threshold, scenario_name):
    """Generates and saves a PDF confusion matrix heatmap at the calibrated decision threshold."""
    preds = (np.array(probs_np) >= threshold).astype(int)
    labels = np.array(labels_np)

    cm = confusion_matrix(labels, preds, labels=[0, 1])

    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['Benign (Pred)', 'Malicious (Pred)'],
        yticklabels=['Benign (True)', 'Malicious (True)'],
        annot_kws={"size": 14},
    )

    plt.title(f'Confusion Matrix - {scenario_name}\n(Threshold: {threshold:.4f})', fontsize=14, fontweight='bold')
    plt.ylabel('True Class (Ground Truth)', fontsize=12)
    plt.xlabel('Model Predicted Class', fontsize=12)
    plt.tight_layout()

    output_filename = f"confusion_matrix_{scenario_name}.pdf"
    plt.savefig(os.path.join(GRAPHS_DIR, "ConfusionMatrices", output_filename), dpi=300, format='pdf')
    plt.close()
    print(f"  [+] Confusion Matrix saved: {output_filename}")


def _per_source_display_name(source_name):
    """Maps internal traffic source identifiers to human-readable labels for logging."""
    return {
        'DohBenign': 'DoH benign',
    }.get(source_name, source_name)


def print_confusion_matrices_per_source(labels, probs, sources, threshold, scenario_name):
    """
    Prints per-source confusion matrix breakdowns (console log only, no plots) to inspect false-positive rates on individual benign sources and recall on individual malicious C2 families.
    """
    labels = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    sources = np.asarray(sources, dtype=str)

    if labels.shape[0] != probs.shape[0] or labels.shape[0] != sources.shape[0]:
        print(
            f"  [WARNING] Cannot print per-source confusion matrices for {scenario_name}: "
            f"labels={labels.shape[0]}, probs={probs.shape[0]}, sources={sources.shape[0]}"
        )
        return

    preds = (probs >= threshold).astype(np.int64)
    benign_mask = labels == 0
    malicious_mask = labels == 1
    benign_sources = sorted({str(s) for s in sources[benign_mask]})
    malicious_sources = sorted({str(s) for s in sources[malicious_mask]})

    def _format_line(source_name, subset_mask):
        y = labels[subset_mask]
        p = preds[subset_mask]
        if y.size == 0:
            return f"    - {_per_source_display_name(source_name)}: no flows"
        tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()

        # Compute source-specific correct/incorrect counts for the isolated source
        if source_name in benign_sources:
            # Benign source: evaluate negative class predictions (TN vs. FP)
            source_correct = tn
            source_wrong = fp
        else:
            # Malicious source: evaluate positive class predictions (TP vs. FN)
            source_correct = tp
            source_wrong = fn

        fpr = fp / max(tn + fp, 1)
        recall = tp / max(tp + fn, 1)
        precision = tp / max(tp + fp, 1)

        return (
            f"    - {_per_source_display_name(source_name)}: "
            f"TN={tn} FP={fp} FN={fn} TP={tp} | "
            f"Source Correct={source_correct} Source Wrong={source_wrong} | "
            f"FPR={fpr:.4f} Recall={recall:.4f} Precision={precision:.4f}"
        )

    print(f"  Per-source confusion matrices - {scenario_name} (threshold={threshold:.6f}):")

    print("  Benign confusion matrices:")
    if benign_sources:
        for source_name in benign_sources:
            subset_mask = ((labels == 0) & (sources == source_name)) | malicious_mask
            print(_format_line(source_name, subset_mask))
    else:
        print("    - none")

    print("  Malicious confusion matrices:")
    if malicious_sources:
        for source_name in malicious_sources:
            subset_mask = benign_mask | ((labels == 1) & (sources == source_name))
            print(_format_line(source_name, subset_mask))
    else:
        print("    - none")


def plot_scenario_distributions(probs, labels, threshold, scenario_name):
    """Generates and saves a 3-panel PDF histogram of maliciousness scores for a test scenario."""
    probs = np.array(probs)
    labels = np.array(labels)

    probs_benign = probs[labels == 0]
    probs_malicious = probs[labels == 1]

    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"Probability Distribution - Scenario: {scenario_name.upper()}", fontsize=16, fontweight='bold')

    axs[0].hist(probs, bins=50, range=(0, 1), color='steelblue', edgecolor='black', alpha=0.8)
    axs[0].axvline(threshold, color='red', linestyle='dashed', linewidth=2, label=f'Threshold ({threshold:.4f})')
    axs[0].set_title("1. All Predictions (Global)", fontsize=13)
    axs[0].set_xlabel("Probability of Malicious Traffic")
    axs[0].set_ylabel("Number of Flows")
    axs[0].legend()
    axs[0].grid(True, linestyle='--', alpha=0.5)

    axs[1].hist(probs_benign, bins=50, range=(0, 1), color='mediumseagreen', edgecolor='black', alpha=0.8)
    axs[1].axvline(threshold, color='red', linestyle='dashed', linewidth=2, label=f'Threshold ({threshold:.4f})')
    axs[1].set_title("2. Ground Truth: BENIGN Traffic", fontsize=13)
    axs[1].set_xlabel("Probability (Ideal: close to 0.0)")
    axs[1].legend()
    axs[1].grid(True, linestyle='--', alpha=0.5)

    axs[2].hist(probs_malicious, bins=50, range=(0, 1), color='indianred', edgecolor='black', alpha=0.8)
    axs[2].axvline(threshold, color='red', linestyle='dashed', linewidth=2, label=f'Threshold ({threshold:.4f})')
    axs[2].set_title("3. Ground Truth: MALICIOUS Traffic", fontsize=13)
    axs[2].set_xlabel("Probability (Ideal: close to 1.0)")
    axs[2].legend()
    axs[2].grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    output_filename = f"distribution_{scenario_name}.pdf"
    plt.savefig(os.path.join(GRAPHS_DIR, "Distributions", output_filename), dpi=300, format='pdf')
    plt.close()
    print(f"  [+] Plot saved: {output_filename}")


def complete_test(
    model,
    flows,
    labels,
    normalization_stats,
    benign_pool=None,
    handshake_pool=None,
    threshold=0.5,
    graph_dir=None,
    score_fn=None,
    sources=None,
):
    """
    Runs the full Phase 4 evaluation suite on the held-out test set across the unmodified baseline ('Clean') and 6 TLS 1.3 obfuscation scenarios ('IDP_Dummy', 'APR_Delay', 'INP_Noise', 'IBP_Benign', 'Handshake_Morphing', 'Full_Combined').

    CRITICAL: Obfuscation is applied ONLY to malicious flows (label == 1) at the raw packet level BEFORE normalization; benign flows remain unmodified.

    Args:
        model (ARTSModel): Frozen trained ARTS model.
        flows (Sequence[list[dict]]): Raw held-out test flows.
        labels (Sequence[int]): Ground-truth binary labels (0 = benign, 1 = malicious).
        normalization_stats (dict): Pre-computed log-mean/std normalization statistics.
        benign_pool (Sequence[list[dict]], optional): Benign donor flows for IBP / Full_Combined.
        handshake_pool (Sequence[list[int]], optional): Benign handshake profiles for HPO / Full_Combined.
        threshold (float): Calibrated maliciousness threshold in [0, 1].
        graph_dir (str, optional): When not None, generates PDF distribution plots and confusion matrices for every evaluated scenario under `GRAPHS_DIR`.
        score_fn (callable): Required callable mapping a (B, K, 3) tensor to scores in [0, 1].
        sources (Sequence[str], optional): Per-flow source identifiers for per-source reporting.

    Returns:
        dict[str, dict[str, float]]: Per-scenario metrics (`{'f1', 'recall', 'auc'}`).
    """
    device = next(model.parameters()).device
    use_cuda = device.type == "cuda"
    if score_fn is None:
        raise ValueError("complete_test requires a score_fn (embeddings -> score)")

    labels_gpu = torch.tensor(labels, dtype=torch.long, device=device)
    strategy_results = {}

    def _obfuscate_and_eval(strategy_name, obfuscate_fn):
        """Applies `obfuscate_fn` exclusively to malicious flows, normalizes, scores, and logs metrics."""
        obfuscated_flows = []
        for i, flow in enumerate(flows):
            if labels[i] == 1:  # Obfuscate only malicious traffic; keep benign flows intact
                obfuscated_flows.append(obfuscate_fn(flow))
            else:
                obfuscated_flows.append(flow)

        normalized = precompute_normalized_flows(obfuscated_flows, normalization_stats, label=f"test-{strategy_name}")
        normalized_gpu = normalized.to(device)
        f1, recall, auc, probs_np = evaluate_behaviour_matrices(
            model, normalized_gpu, labels_gpu, threshold=threshold, return_probs=True, score_fn=score_fn
        )
        if sources is not None:
            print_confusion_matrices_per_source(labels, probs_np, sources, threshold, strategy_name)
        strategy_results[strategy_name] = {'f1': float(f1), 'recall': float(recall), 'auc': float(auc)}

        if graph_dir is not None:
            labels_np = np.array(labels)
            plot_scenario_distributions(probs_np, labels_np, threshold, strategy_name)
            plot_confusion_matrix(labels_np, probs_np, threshold, strategy_name)

        del normalized, normalized_gpu
        if use_cuda:
            torch.cuda.empty_cache()

    # --- Sequential Scenario Evaluation ---
    # 1. Clean baseline (no obfuscation)
    print("1. Standard Test (No Obfuscation):")
    normalized_clean = precompute_normalized_flows(flows, normalization_stats, label="test-clean")
    normalized_clean_gpu = normalized_clean.to(device)
    f1, recall, auc, clean_probs_np = evaluate_behaviour_matrices(
        model, normalized_clean_gpu, labels_gpu, threshold=threshold, return_probs=True, score_fn=score_fn
    )
    if sources is not None:
        print_confusion_matrices_per_source(labels, clean_probs_np, sources, threshold, "Clean")
    strategy_results['Clean'] = {'f1': float(f1), 'recall': float(recall), 'auc': float(auc)}
    if graph_dir is not None:
        clean_labels_np = np.array(labels)
        plot_scenario_distributions(clean_probs_np, clean_labels_np, threshold, "Clean")
        plot_confusion_matrix(clean_labels_np, clean_probs_np, threshold, "Clean")
    del normalized_clean, normalized_clean_gpu

    # 2. IDP (Inserting Dummy Packets)
    print(f"2. Test with IDP (Dummy Packets, q={IDP_Q}):")
    _obfuscate_and_eval("IDP_Dummy", lambda f: obfuscate_flow_idp(f, q=IDP_Q))

    # 3. APR (Altered Packet Rate)
    print("3. Test with APR (Altered Packet Rate):")
    _obfuscate_and_eval("APR_Delay", obfuscate_flow_apr)

    # 4. INP (Inserting Noise into Packets)
    print(f"4. Test with INP (Noise Injection, p={INP_P}):")
    _obfuscate_and_eval("INP_Noise", lambda f: obfuscate_flow_inp(f, p=INP_P))

    # 5. IBP (Inserting Benign Packets)
    print(f"5. Test with IBP (Inserting Benign Packets, p={IBP_PB}):")
    if benign_pool:
        _obfuscate_and_eval("IBP_Benign", lambda f: obfuscate_flow_ibp(f, benign_pool, p_b=IBP_PB))

    # 6. HPO (Targeted Handshake Padding & Morphing)
    print("6. Test with Targeted Handshake Padding (Simulating fake cert size):")
    if handshake_pool:
        _obfuscate_and_eval("Handshake_Morphing", lambda f: obfuscate_flow_handshake_padding(f, handshake_pool))
    else:
        print("  SKIPPED: No handshake pool provided for targeted handshake padding")

    # 7. Full combined obfuscation (all strategies chained)
    print("7. Test with FULL COMBINED Obfuscation (HPO + INP + IDP + IBP + APR):")
    _obfuscate_and_eval(
        "Full_Combined",
        lambda f: obfuscate_flow_combined(f, benign_pool=benign_pool, handshake_pool=handshake_pool),
    )

    # Cleanup
    del labels_gpu
    if use_cuda:
        torch.cuda.empty_cache()

    return strategy_results

# %% [markdown]
# ## Main Execution Pipeline (4 Phases)
# 
# Orchestrates the end-to-end label-free training, benign-region discovery, threshold calibration, and adversarial robustness evaluation pipeline, isolating all outputs under run-specific `TrainedModel_<RUN_TAG>/` and `Data_<RUN_TAG>/` directories:
# 
# * **Phase 1 - Normalization statistics & Training donor pools:**
#   * Computes log-transformed ($\log(1 + x)$) Z-score statistics from the unlabeled `training_pool` (`benign + mixed malicious`) and persists them to `ARTS_dictionary.pkl`.
#   * Extracts `worker_handshake_pool` and `worker_benign_pool` from `training_pool` for Phase 2 augmentation without relying on ground-truth benign labels.
# * **Phase 2 - Label-free contrastive pre-training:**
#   * Trains `ARTSModel` (`DynamicBehaviourGenerator` + `encoder_mlp` + `projection_head`) via symmetric NT-Xent loss on `training_pool` with synchronous per-epoch CPU pre-computation and mid-run checkpointing (`checkpoints/pretraining_latest.pt`), saving the pre-trained weights to `ARTS_pretrained.pth`.
# * **Phase 3 - Label-free benign-region discovery & scoring:**
#   * Freezes the encoder, extracts $512$-d L2-normalized embeddings for `training_pool` and the validation split, fits `BenignRegionScorer` (`gmm2_mean`) **once** on `training_pool` embeddings, and persists the fitted GMM state to `ARTS_scorer.pkl`.
# * **Phase 4 - Threshold calibration, split export & robustness benchmark:**
#   * **Phase 4a (Calibration):** Computes the decision threshold as the `1.0 - TARGET_FPR` quantile of the validation scores assigned to the benign GMM component, without consuming validation labels.
#   * **Donor pools & Dataset export:** Builds Phase 4 attacker-simulation donor pools (`train_benign_pool`, or the cluster-discovered benign subset when `DONOR_REFINEMENT_FROM_CLUSTER` is enabled) and exports `Train.pkl`, `Val.pkl`, and `Test.pkl` to `Data_<RUN_TAG>/`.
#   * **Phase 4b (Evaluation):** Evaluates `Clean` + 6 TLS 1.3 obfuscation scenarios on never-seen test flows via `complete_test`, saving `ARTS_model.pth` and `ARTS_results.pkl`.

# %%
# ==============================================================================
# MAIN EXECUTION PIPELINE (4 PHASES)
# ==============================================================================


# ==============================================================================
# MAIN ENTRY POINT
# ==============================================================================
if __name__ == "__main__":
    # Verify that dataset splits from the data-loading cell are available
    if not training_pool or not train_benign_pool or not val_benign_from_pool or not test_benign_from_pool:
        print("ERROR: Dataset splits not loaded! Please run the dataset loading cell first")
        exit(1)

    base_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()

    print(f"{'='*60}")
    print("Starting ARTS Label-Free Training Pipeline (4-Phase)")
    print(f"  RUN_TAG: {RUN_TAG}")
    print(f"{'='*60}\n")

    # --- Tagged Folders and Artifact Paths (prevents cross-run overwrites) ---
    model_dir = f"TrainedModel_{RUN_TAG}"
    checkpoint_dir = f"{model_dir}/checkpoints"
    data_dir = os.path.join(base_dir, f"Data_{RUN_TAG}")

    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    # Plot output directories (Phase 4 robustness figures)
    if ENABLE_PLOTS:
        os.makedirs(os.path.join(GRAPHS_DIR, "ConfusionMatrices"), exist_ok=True)
        os.makedirs(os.path.join(GRAPHS_DIR, "Distributions"), exist_ok=True)
        print(f"[*] Plot generation enabled. Graphs will be saved to: {GRAPHS_DIR}")

    model_save_path = os.path.join(model_dir, "ARTS_model.pth")
    pretrained_save_path = os.path.join(model_dir, "ARTS_pretrained.pth")
    dict_save_path = os.path.join(model_dir, "ARTS_dictionary.pkl")
    scorer_save_path = os.path.join(model_dir, "ARTS_scorer.pkl")
    results_save_path = os.path.join(model_dir, "ARTS_results.pkl")
    pretrain_ckpt_path = os.path.join(checkpoint_dir, "pretraining_latest.pt")

    # Scope pre-training checkpoint path per run so concurrent jobs do not collide
    os.environ["ARTS_PRETRAIN_CHECKPOINT"] = pretrain_ckpt_path

    print(f"[*] Run tag: {RUN_TAG}")
    print(f"[*] Model directory: {model_dir}")
    print(f"[*] Data directory: {data_dir}")

    # --- Hardware / GPU Diagnostics ---
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("WARNING: No GPU detected, running on CPU")

    # ===================================================================
    # Phase 1: Normalization Statistics & Training Donor Pools
    # ===================================================================
    print(f"{'='*60}")
    print("Phase 1: Building normalization statistics")
    print(f"  Label-free training pool: {len(training_pool)} flows "
          f"(benign={len(train_benign_pool)}, mixed malicious={len(train_malicious_mixed)})")
    print(f"{'='*60}")

    if os.path.exists(dict_save_path):
        print(f"Normalization checkpoint found, loading: {dict_save_path}")
        with open(dict_save_path, 'rb') as f:
            normalization_stats = pickle.load(f)
    else:
        normalization_stats = build_normalization_stats(training_pool)
        with open(dict_save_path, 'wb') as f:
            pickle.dump(normalization_stats, f)
        print(f"Normalization statistics checkpoint saved: {dict_save_path}")

    # Build Phase 2 augmentation donor pools from the unlabeled `training_pool` (no benign-only leakage; contamination is bounded by MALICIOUS_MIX_FRACTION and donors only generate positive views of the same flow).
    print("Building training donor pools from training_pool...")
    worker_handshake_pool = build_benign_handshake_pool(training_pool, handshake_limit=8)
    print(f"  Created {len(worker_handshake_pool)} training handshake profiles for C2-aware augmentation")
    worker_benign_pool = build_benign_pool(training_pool, num_samples=100)
    print(f"  Created {len(worker_benign_pool)} training benign donor flows for IBP augmentation")

    # ===================================================================
    # Phase 2: Label-Free Contrastive Pre-Training
    # ===================================================================
    print(f"{'='*60}")
    print("Phase 2: Label-free contrastive pre-training")
    print(f"  Training pool: {len(training_pool)} flows (no labels passed to the loss)")
    print(f"  Max epochs: {PRETRAIN_MAX_EPOCHS} | batch: {PRETRAIN_BATCH_SIZE} | "
          f"epoch flows: {EPOCH_TOTAL_FLOWS} ({(EPOCH_TOTAL_FLOWS // PRETRAIN_BATCH_SIZE) * PRETRAIN_BATCH_SIZE} used)")
    print(f"{'='*60}")

    if os.path.exists(pretrained_save_path):
        print(f"Pre-trained model checkpoint found, loading: {pretrained_save_path}")
        pretrained_model = ARTSModel().to(DEVICE)
        pretrained_model.load_state_dict(torch.load(pretrained_save_path, map_location=DEVICE))
    else:
        # Ground-truth IDs used strictly for per-epoch diagnostic logging
        malicious_id_set = {id(flow) for flow in train_malicious_mixed}
        pretrained_model = run_contrastive_pretraining_with_recycling(
            training_pool,
            normalization_stats,
            epochs=PRETRAIN_MAX_EPOCHS,
            batch_size=PRETRAIN_BATCH_SIZE,
            malicious_id_set=malicious_id_set,
            temperature=TEMPERATURE,
        )
        torch.save(pretrained_model.state_dict(), pretrained_save_path)
        print(f"Pre-trained encoder checkpoint saved: {pretrained_save_path}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ===================================================================
    # Phase 3: Label-Free Benign-Region Discovery & GMM Scoring
    # ===================================================================
    print(f"{'='*60}")
    print("Phase 3: Label-free benign-region discovery and scoring")
    print(f"  Selected scoring method: {SCORING_METHOD}")
    print(f"{'='*60}")

    # Assemble validation and test pools (labels used strictly for reporting/export)
    val_flows = val_benign_from_pool + val_malicious_pool
    val_labels = [0] * len(val_benign_from_pool) + [1] * len(val_malicious_pool)
    test_flows = test_benign_from_pool + test_malicious_pool
    test_labels = [0] * len(test_benign_from_pool) + [1] * len(test_malicious_pool)
    test_sources = test_benign_sources + test_malicious_source_names

    embedding_scorer = BenignRegionScorer(SCORING_METHOD, model=pretrained_model, device=DEVICE)

    print("Phase 3a: Embedding training_pool (fitting pool only)...")
    training_embeddings = embedding_scorer.embed_flows(training_pool, normalization_stats, label="phase3-training")
    print(f"  Training embeddings: {training_embeddings.shape}")

    print("Phase 3b: Embedding validation set...")
    val_embeddings = embedding_scorer.embed_flows(val_flows, normalization_stats, label="phase3-validation")
    print(f"  Validation embeddings: {val_embeddings.shape}")

    print("Phase 3c: Fitting the selected scorer on training_pool embeddings...")
    scorer = fit_scorer_on_training_pool(pretrained_model, training_embeddings, SCORING_METHOD)

    # Compute validation scores (used for label-free calibration and AUC reporting)
    val_scores = scorer.score_embeddings(val_embeddings).astype(np.float32)

    d_val = scorer._log_odds(_normalize_embedding_rows(val_embeddings))
    p_old = scorer.gmm.predict_proba(_normalize_embedding_rows(val_embeddings))[:, scorer.malicious_component]
    non_sat = np.abs(d_val) < 30
    if np.any(non_sat):
        assert np.allclose(expit(d_val[non_sat]), p_old[non_sat], atol=1e-6)
    print(
        f"  [Sanity] logit_scale={scorer.logit_scale:.4f} | "
        f"frac(|Delta|>16.6, float32 sat)={np.mean(np.abs(d_val) > 16.6):.3f} | "
        f"unique val_scores={len(np.unique(val_scores))}/{len(val_scores)}"
    )

    try:
        val_auc = float(roc_auc_score(val_labels, val_scores)) if len(np.unique(val_labels)) > 1 else 0.0
        if np.isnan(val_auc):
            val_auc = 0.0
    except ValueError:
        val_auc = 0.0
    print(f"  Validation AUC ({SCORING_METHOD}): {val_auc:.4f}")

    with open(scorer_save_path, 'wb') as f:
        pickle.dump(scorer.state_dict(), f)
    print(f"Fitted scorer state saved to: {scorer_save_path}")

    del embedding_scorer
    if USE_CUDA:
        torch.cuda.empty_cache()

    # ===================================================================
    # Phase 4a: Label-Free Threshold Calibration on Validation Set
    # ===================================================================
    print(f"{'='*60}")
    print("Phase 4a: Calibration on the DEDICATED VALIDATION SET")
    print(f"  Label-free {CALIBRATION_MODE} calibration is applied.")
    print(f"{'='*60}")

    benign_region_scores = val_scores[val_scores < 0.5]  # Delta < 0: assigned to benign GMM component
    if benign_region_scores.size >= 100:
        calibrated_threshold = float(np.quantile(benign_region_scores, 1.0 - TARGET_FPR))
    else:
        calibrated_threshold = 0.5  # Fallback to native GMM decision boundary (Delta = 0)

    flagged_val_share = float(np.mean(val_scores >= calibrated_threshold)) if val_scores.size else 0.0
    print(
        "  Selected calibration details: "
        f"mode={CALIBRATION_MODE}, "
        f"target_fpr={TARGET_FPR:.4f}, "
        f"benign_region_flows={benign_region_scores.size}/{val_scores.size}, "
        f"flagged_val_share={flagged_val_share * 100:.2f}%, "
        f"threshold={calibrated_threshold:.6f}"
    )

    if ENABLE_PLOTS:
        plot_confusion_matrix(np.asarray(val_labels), val_scores, calibrated_threshold, "Calibration_Validation")

    # ===================================================================
    # Phase 4 Donor Pools (Legitimate Reference for Evasion Simulation)
    # ===================================================================
    if DONOR_REFINEMENT_FROM_CLUSTER:
        training_scores = scorer.score_embeddings(training_embeddings)
        refinement_threshold = calibrated_threshold
        benign_donor_flows = [
            flow for flow, score in zip(training_pool, training_scores)
            if score < refinement_threshold
        ]
        donor_source = "cluster-discovered benign region"
        if len(benign_donor_flows) < 32:
            print(f"  WARNING: refined benign region too small ({len(benign_donor_flows)} flows); "
                  "falling back to train_benign_pool")
            benign_donor_flows = list(train_benign_pool)
            donor_source = "train_benign_pool (fallback)"
    else:
        # Phase 4 simulates an attacker mimicking legitimate traffic, so donor pools are drawn from the clean benign training reference (`train_benign_pool`).
        benign_donor_flows = list(train_benign_pool)
        donor_source = "train_benign_pool (full benign training pool)"

    print(f"Building Phase 4 donor pools from {donor_source}...")
    phase4_benign_pool = build_benign_pool(benign_donor_flows, num_samples=100)
    phase4_handshake_pool = build_benign_handshake_pool(benign_donor_flows, handshake_limit=8)
    print(f"  Created {len(phase4_benign_pool)} benign donor flows for IBP")
    print(f"  Created {len(phase4_handshake_pool)} legitimate handshake profiles for handshake padding")

    if os.getenv('ARTS_EXPORT_DATA_SPLITS', '0') == '1':
        # ===================================================================
        # Dataset Split Export (Data_<RUN_TAG>/Train.pkl, Val.pkl, Test.pkl)
        # ===================================================================
        print(f"{'='*60}")
        print(f"Exporting dataset splits to disk ({data_dir})")
        print(f"{'='*60}")

        test_malicious_ms = list(test_malicious_pool)
        val_malicious_ms = list(val_malicious_pool)

        try:
            train_path = os.path.join(data_dir, 'Train.pkl')
            val_path = os.path.join(data_dir, 'Val.pkl')
            test_path = os.path.join(data_dir, 'Test.pkl')

            # 1. Training split (label-free pool + provenance metadata for audit/reproducibility)
            train_data = {
                'run_tag': RUN_TAG,
                'temperature': float(TEMPERATURE),
                'malicious_mix_fraction': MALICIOUS_MIX_FRACTION,
                'mix_seed': MIX_SEED,
                'training_pool': training_pool,
                'train_benign_pool': train_benign_pool,
                'train_malicious_full': train_malicious_full,
                'train_malicious_mixed': train_malicious_mixed,
                'train_malicious_unused': train_malicious_unused,
                'train_malicious_full_by_source': {'MetaSploit': train_malicious_full},
                'mixed_per_source': {'MetaSploit': train_malicious_mixed},
                'unused_per_source': {'MetaSploit': train_malicious_unused},
                'normalization_stats': normalization_stats,
            }

            # 2. Validation split (used for threshold calibration and validation reporting)
            val_data = {
                'val_benign_from_pool': val_benign_from_pool,
                'val_malicious_pool': val_malicious_pool,
                'val_malicious_ms': val_malicious_ms,
            }

            # 3. Held-out test split (never-seen flows for final robustness evaluation)
            test_data = {
                'test_benign_from_pool': test_benign_from_pool,
                'test_malicious_pool': test_malicious_pool,
                'test_malicious_ms': test_malicious_ms,
            }

            with open(train_path, 'wb') as f:
                pickle.dump(train_data, f)
            with open(val_path, 'wb') as f:
                pickle.dump(val_data, f)
            with open(test_path, 'wb') as f:
                pickle.dump(test_data, f)

            print(f"  [+] Train split saved: {train_path}")
            print(f"  [+] Validation split saved: {val_path}")
            print(f"  [+] Test split saved: {test_path}")

        except Exception as e:
            print(f"  [-] Failed to save dataset splits: {e}")

    # ===================================================================
    # Phase 4b: Robustness Evaluation on Validation Pool (temperature selection)
    # ===================================================================
    print(f"{'='*60}")
    print("Phase 4b: Robustness evaluation on the VALIDATION pool (temperature selection)")
    print(f"  Validation pool: {len(val_flows)} flows "
          f"(benign={len(val_benign_from_pool)}, malicious={len(val_malicious_pool)})")
    print(f"  Selection metric: Clean F1 (label-free benign_region_quantile threshold)")
    print(f"  Applied threshold ({CALIBRATION_MODE}): {calibrated_threshold:.6f}")
    print(f"{'='*60}")

    val_test_summary = complete_test(
        pretrained_model,
        val_flows,
        val_labels,
        normalization_stats,
        benign_pool=phase4_benign_pool,
        handshake_pool=phase4_handshake_pool,
        threshold=calibrated_threshold,
        graph_dir=GRAPHS_DIR if ENABLE_PLOTS else None,
        score_fn=scorer.score_batch,
        sources=None,
    )

    print(f"{'='*60}")
    print("Phase 4 per-strategy results on validation (saved into ARTS_results.pkl):")
    print(f"{'='*60}")
    for _name, _metrics in val_test_summary.items():
        print(f"  {_name:20s}  F1={_metrics['f1']:.4f}  Recall={_metrics['recall']:.4f}  AUC={_metrics['auc']:.4f}")

    # ===================================================================
    # Save Trained Detector & Run Summary Results
    # ===================================================================
    print(f"{'='*60}")
    print("Saving model and results")
    print(f"{'='*60}\n")

    torch.save(pretrained_model.state_dict(), model_save_path)
    print(f"Detector encoder saved to: {model_save_path}")

    results = {
        'run_tag': RUN_TAG,
        'config': {
            'temperature': float(TEMPERATURE),
            'active_malicious_sources': ['MetaSploit'],
            'malicious_mix_fraction': MALICIOUS_MIX_FRACTION,
            'mix_seed': MIX_SEED,
            'epoch_total_flows': EPOCH_TOTAL_FLOWS,
            'pretrain_batch_size': PRETRAIN_BATCH_SIZE,
            'pretrain_max_epochs': PRETRAIN_MAX_EPOCHS,
            'scoring_method': SCORING_METHOD,
            'calibration_mode': CALIBRATION_MODE,
            'target_fpr': TARGET_FPR,
            'donor_refinement_from_cluster': DONOR_REFINEMENT_FROM_CLUSTER,
        },
        'split_composition': {
            'training_pool_flows': len(training_pool),
            'train_benign_flows': len(train_benign_pool),
            'train_malicious_full_flows': len(train_malicious_full),
            'train_malicious_mixed_flows': len(train_malicious_mixed),
            'train_malicious_unused_flows': len(train_malicious_unused),
            'realized_malicious_share': n_malicious_mixed_total / max(len(training_pool), 1),
            'available_malicious_by_source': {'MetaSploit': len(train_malicious_full)},
            'mixed_per_source': {'MetaSploit': len(train_malicious_mixed)},
            'unused_per_source': {'MetaSploit': len(train_malicious_unused)},
            'val_benign_flows': len(val_benign_from_pool),
            'val_malicious_flows': len(val_malicious_pool),
            'test_benign_flows': len(test_benign_from_pool),
            'test_malicious_flows': len(test_malicious_pool),
        },
        'phase3_scoring': {
            'selected_method': SCORING_METHOD,
            'validation_auc_selected': float(val_auc),
        },
        'phase4_calibration': {
            'mode': CALIBRATION_MODE,
            'target_fpr': TARGET_FPR,
            'selected_threshold': float(calibrated_threshold),
        },
        'phase4_val_test': {
            'threshold': float(calibrated_threshold),
            'per_strategy': val_test_summary,
        },
    }
    with open(results_save_path, 'wb') as f:
        pickle.dump(results, f)
    print(f"Results saved to: {results_save_path}")

    # Compatibility record consumed by NewTemperatureOrchestrator.py.
    clean_metrics = val_test_summary['Clean']
    clean_f1 = float(clean_metrics['f1'])
    clean_auc = float(clean_metrics['auc'])
    compat_results = {
        'architecture': 'zerolabel',
        'temperature': float(TEMPERATURE),
        'run_tag': RUN_TAG,
        'selection_metric': 'clean_f1_validation',
        'f1_scores': [clean_f1],
        'f1_mean': clean_f1,
        'f1_std': 0.0,
        'f1_min': clean_f1,
        'f1_max': clean_f1,
        'recall_scores': [float(clean_metrics['recall'])],
        'auc_scores': [clean_auc],
        'auc_mean': clean_auc,
        'auc_std': 0.0,
        'n_repetitions': 1,
        'phase3_scoring': {
            'selected_method': SCORING_METHOD,
            'validation_auc_selected': float(val_auc),
        },
        'phase4_val_test': {
            'val_benign_flows': len(val_benign_from_pool),
            'val_malicious_flows': len(val_malicious_pool),
            'threshold': float(calibrated_threshold),
            'per_strategy': val_test_summary,
        },
    }
    compat_path = f"results_eval_temp_{TEMPERATURE}.pkl"
    with open(compat_path, 'wb') as f:
        pickle.dump(compat_results, f)
    print(f"Temperature-tuning results saved to: {compat_path} "
          f"(Clean validation F1={clean_f1:.4f}, AUC={clean_auc:.4f})")

    print(f"{'='*60}")
    print("ARTS Label-Free Training Pipeline Completed")
    print(f"{'='*60}")
