# %% [markdown]
# # ARTS - Advanced Traffic Classification via Contrastive Learning
# Implementation of the ARTS system for robust encrypted traffic classification using contrastive learning and few-shot adaptation. This notebook contains the complete codebase for the ARTS architecture, including data loading, model definition, training, and evaluation.

# %% [markdown]
# ### Imports of all the libraries/modules needed for the ARTS system

# %%
# Libraries and imports
import numpy as np
import multiprocessing
import os
import sys
import builtins
import traceback
import faulthandler
from datetime import datetime
import threading
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score, roc_auc_score, recall_score, confusion_matrix, precision_recall_curve
import pickle
import random
from collections import defaultdict
import io
import contextlib
import math
import matplotlib
matplotlib.use("Agg")  # Headless backend: required when running under nohup / without a display
import matplotlib.pyplot as plt
import seaborn as sns

# %% [markdown]
# ### Parameters and configuration for dataset splits, training, and augmentation strategies

# %%
K = 20
N_SHOT = 25
BENIGN_MALICIOUS_RATIO = 4
N_REPETITIONS = 100
FEWSHOT_SUPPORT_BENIGN_TARGET = 200
FOCAL_LOSS_GAMMA = 2.0
BENIGN_TEST_POOL_SIZE = 10000

PRETRAIN_EPOCH_MALICIOUS_TARGET = 2500
PRETRAIN_EPOCH_BENIGN_TARGET = BENIGN_MALICIOUS_RATIO * PRETRAIN_EPOCH_MALICIOUS_TARGET
FEWSHOT_BENIGN_POOL = 2000
FEWSHOT_MALICIOUS_POOL = 2000
TEST_MALICIOUS_TARGET = 2000

TEMPERATURE = 0.55

MAX_CPU_WORKERS = os.cpu_count() or 1
CHECKPOINT_EVERY_EPOCHS = 1
DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
USE_CUDA = DEVICE.type == "cuda"

# Augmentation aliases
IDP_Q = 0.3
INP_P = 0.5
IBP_PB = 0.3
APR_FACTOR_MIN = 0.5
APR_FACTOR_MAX = 1.5
HANDSHAKE_LIMIT = 8

# Plot generation configuration (Phase 4 robustness graphs, mirrors run_phase4_plots_sensitivity.py)
ENABLE_PLOTS = True
GRAPHS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "TrainingGraphs")

# Model aliases
BEHAVIOUR_EMBED_DIM = 100
DYNAMIC_BEHAVIOUR_NUM_HEADS = 10
DYNAMIC_BEHAVIOUR_NUM_LAYERS = 4
DYNAMIC_BEHAVIOUR_DROPOUT = 0.1
ENCODER_FEATURE_DIM = 512
PROJECTION_DIM = 128
PROJECTION_HIDDEN = 256
CLASSIFIER_HIDDEN = 128

# %% [markdown]
# ### Helper function that allows to capture all the console outputs to compose correctly the nohup log

# %%
def _configure_reliable_file_logging_output():
    # Disable stdout and stderr buffering to ensure logs are written immediately
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is None:
            continue
        try:
            stream.reconfigure(line_buffering=True, write_through=True)
        except Exception:
            pass

    # Definition of a new print function that adds the timestamp at each print and flushes the output stream
    _original_print = builtins.print
    def _print_flush(*args, **kwargs):
        # With flush=True, print statements will be immediately flushed to the output stream, ensuring that logs are not lost in case of crashes or silent exits
        kwargs.setdefault("flush", True)
        # Composition of the timestamp
        timestamp = datetime.now().strftime("[%Y-%m-%d %H:%M:%S]")
        return _original_print(timestamp, *args, **kwargs)
    
    builtins.print = _print_flush

    # Activation of faulthandler that intercepts all the low level faults and prints the stack trace to stderr, which is crucial for debugging crashes and silent exits
    try:
        faulthandler.enable(all_threads=True, file=sys.stderr)
    except Exception:
        pass

    # Definition of a custom exception handler that logs unhandled exceptions to stderr, which is crucial for debugging crashes and silent exits
    def _log_unhandled_exception(exc_type, exc_value, exc_tb):
        print("[UNHANDLED EXCEPTION]", file=sys.stderr)
        traceback.print_exception(exc_type, exc_value, exc_tb, file=sys.stderr)

    sys.excepthook = _log_unhandled_exception

    # Definition of a custom thread exception handler that logs unhandled exceptions in threads to stderr, which is crucial for debugging crashes and silent exits in multi-threaded applications
    def _thread_excepthook(args):
        print(f"[THREAD EXCEPTION] thread={args.thread.name}", file=sys.stderr)
        traceback.print_exception(args.exc_type, args.exc_value, args.exc_traceback, file=sys.stderr)

    if hasattr(threading, "excepthook"):
        threading.excepthook = _thread_excepthook

# Calling of the function to configure reliable file logging output
_configure_reliable_file_logging_output()

# %% [markdown]
# # Datasets import and configuration
# The used dataset is composed of both benign and malicious traffic flows, which are used in different phases of the ARTS training and evaluation pipeline. The datasets are loaded from pre-processed pickle files containing the flow data.
# These datasets are composed by the similar amount of data (~10k flows - 53,2% of benign and 46,8% of malicious) to ensure a balanced representation of benign and malicious traffic for training and evaluation.
# The splits instead are designed to ensure that the training and evaluation phases are disjoint, with no overlap between the flows used in pre-training, few-shot fine-tuning, and testing. This is crucial to prevent data leakage and ensure that the model's performance is evaluated on unseen traffic patterns.
# 
# ### Used datasets:
# **Benign traffic**:
# - Cipherspectrum
# - DoH (Benign part)
# - Real dataset
# - Tranco
# 
# **Malicious traffic**:
# - DoH (Malicious part)
# - Metasploit

# %%
all_benign_flows = []                                                                                                                   # Benign traffic for background statistics, pre-training, and few-shot

# Malicious pools used in both Pre-training (Phase 2) and Few-shot/Test (Phase 3/4)
malicious_doh_flows = []                                                                                                                # Malicious flows included in the DoHBrw-2020 dataset (Only TLS 1.3)
malicious_ms_flows = []                                                                                                                 # Malicious flows included in the MetaSploit C2 dataset (Only TLS 1.3)

# ==================================================================================================
#  1. Loading of all the benign flows from the various datasets (Real, DoH, Tranco, CipherSpectrum)
# ==================================================================================================
benign_datasets = [
    ('CipherSpectrumAes128', '../Dataset/Data/cipherspectrum/aes-128-gcm_flows.pkl'),
    ('CipherSpectrumAes256', '../Dataset/Data/cipherspectrum/aes-256-gcm_flows.pkl'),
    ('CipherSpectrumChaCha20', '../Dataset/Data/cipherspectrum/chacha20-poly1305_flows.pkl'),
    ('DohBenign', '../Dataset/Data/DoH/benign_flows.pkl'),
    ('Real', '../Dataset/Data/realDataset/realDataset_tls13_flows.pkl'),
    ('Tranco', '../Dataset/Data/tranco/TLS13_tranco_flows.pkl'),
]

for name, path in benign_datasets:
    try:
        with open(path, 'rb') as f:
            data = pickle.load(f)
        flows = data.get('benign_flows', []) if isinstance(data, dict) else data
        if name == 'Real':
            flows = data.get('all_flows', []) if isinstance(data, dict) else data
        all_benign_flows.extend(flows)
        print(f"  {name} loaded: {len(flows)} benign flows")
    except FileNotFoundError:
        print(f"  {name} dataset not found. Continuing without it.")

# ================================================================================
#  2. Loading of the malicious flows from the DoHBrw-2020 and MetaSploit datasets 
#     used in both Pre-training (Phase 2) and Few-shot/Test (Phase 3/4)
# ================================================================================

# Load DoHBrw-2020
print("Loading DoHBrw-2020 dataset (New Attack - DNS Tunneling)")
try:
    with open('../Dataset/Data/DoH/malicious_flows.pkl', 'rb') as f:
        doh_data = pickle.load(f)
    malicious_doh_flows = doh_data.get('malicious_flows', []) if isinstance(doh_data, dict) else doh_data
    print(f"  DoHBrw-2020 loaded: {len(malicious_doh_flows)} malicious flows")
except FileNotFoundError:
    print("  DoHBrw-2020 dataset not found.")

# Load MetaSploit
print("Loading MetaSploit dataset (New Attack - C2 traffic)")
try:
    with open('../Dataset/Data/ms/ms_flows.pkl', 'rb') as f:
        ms_data = pickle.load(f)
    malicious_ms_flows = ms_data.get('all_flows', []) if isinstance(ms_data, dict) else ms_data
    print(f"  MetaSploit loaded: {len(malicious_ms_flows)} malicious flows")
except FileNotFoundError:
    print("  MetaSploit dataset not found.")


# ===============
#  Configuration
# ===============
print(f"{'='*60}")
print("Computing dataset splits")
print(f"{'='*60}")

# Set a fixed random seed for reproducibility of the splits and sampling across all phases
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# Reserve a fixed benign-only test pool so training data is not reused at evaluation time
all_benign_indices = list(range(len(all_benign_flows)))                                                                                 # Obtain all the indices of the benign flows to perform the split
random.shuffle(all_benign_indices)                                                                                                      # Shuffle the indices to ensure randomness in test and training pools selection
test_benign_count = min(BENIGN_TEST_POOL_SIZE, len(all_benign_indices))                                                                 # Determine the number of benign flows to include in the test pool (Minimum between 10000 and total number of benign flows available)
test_benign_indices = all_benign_indices[:test_benign_count]                                                                            # Obtain the indices of the benign flows reserved for testing (First N indices after shuffling)
training_benign_indices = all_benign_indices[test_benign_count:]                                                                        # Obtain the indices of the benign flows reserved for training (Remaining indices after reserving the test pool)

test_benign_from_pool = [all_benign_flows[i] for i in test_benign_indices]                                                              # Obtain the benign flows reserved for testing using the selected indices
training_benign_flows = [all_benign_flows[i] for i in training_benign_indices]                                                          # Obtain the benign flows reserved for training using the selected indices

# ===============================================
#  Phase 1: Background Traffic for Normalization
# ===============================================
background_traffic = training_benign_flows                                                                                              # Use all the training benign flows as background traffic for normalization statistics

# =================================================================================================
#  Phase 2: Contrastive Pre-Training (4:1 per-epoch ratio)
#   - Malicious: Flows from DoH + MetaSploit
#   - Benign: Real traffic
#   - The pre-training POOL contains ALL flows not reserved for few-shot or never-seen testing.
#   - Per-epoch batches keep a fixed 4:1 ratio (PRETRAIN_EPOCH_BENIGN_TARGET : PRETRAIN_EPOCH_MALICIOUS_TARGET)
#     by cycling through the pool with CyclicFlowSampler (different subsets per epoch, no repetition until exhausted).
# =================================================================================================
pretrain_attack_summary = {}                                                                                                            # Summary of the number of malicious flows selected from each source for pre-training, used for reporting and debugging

# Available malicious sources
malicious_sources = [
    ('DoH', malicious_doh_flows),
    ('MetaSploit', malicious_ms_flows),
]
active_sources = [(name, flows) for name, flows in malicious_sources if len(flows) > 0]                                                 # Filter out sources that have no malicious flows available to avoid sampling from empty pools

# Keep source-specific pools; never-seen test and few-shot reservations are removed first so that
# the pre-training pool can be composed of ALL remaining flows (disjoint from few-shot and testing)
remaining_malicious_by_source = {name: list(flows) for name, flows in active_sources}                                                  # Full malicious source pools before test/few-shot reservations

# ============================================================================================
# Dedicated Never-Seen Test Pool (reserved FIRST from the malicious sources)
#  - Malicious: DoH + MetaSploit flows never used in pre-training or few-shot
#  - Disjoint from every training phase and never scored during the few-shot repetitions
#  - Fixed seed (0) guarantees deterministic, reproducible allocation
# ============================================================================================
test_doh_pool = remaining_malicious_by_source.get('DoH', [])                                                                            # DoH malicious flows available for the never-seen test pool
test_ms_pool = remaining_malicious_by_source.get('MetaSploit', [])                                                                      # MetaSploit malicious flows available for the never-seen test pool
n_test_sources = (len(test_doh_pool) > 0) + (len(test_ms_pool) > 0)                                                                     # Number of malicious sources with at least one flow available for the never-seen test pool
test_malicious_pool = []                                                                                                                # Final never-seen malicious test pool composed of sampled DoH and MetaSploit flows for testing
test_malicious_attack_labels = []                                                                                                       # Labels for never-seen malicious test pool with 1 for DoH and 2 for MetaSploit
if n_test_sources > 0:
    test_rng = random.Random(0)                                                                                                        # Local random generator with fixed seed for deterministic, reproducible allocation of the never-seen test pool, leaving the global random state untouched so that the subsequent training phases remain identical to the baseline run
    per_source_test = TEST_MALICIOUS_TARGET // n_test_sources                                                                          # Target number of never-seen malicious test flows to sample from each source
    test_doh_sample = min(len(test_doh_pool), per_source_test)                                                                         # Number of DoH malicious flows to reserve for the test pool (Minimum between DoH flows available and target per source)
    test_ms_sample = min(len(test_ms_pool), TEST_MALICIOUS_TARGET - test_doh_sample)                                                   # Number of MetaSploit malicious flows to reserve for the test pool (Minimum between MetaSploit flows available and remaining target)
    sampled_test_doh = test_rng.sample(test_doh_pool, test_doh_sample) if test_doh_sample > 0 else []                                  # DoH malicious flows reserved for the never-seen test pool
    sampled_test_ms = test_rng.sample(test_ms_pool, test_ms_sample) if test_ms_sample > 0 else []                                      # MetaSploit malicious flows reserved for the never-seen test pool
    test_malicious_pool = sampled_test_doh + sampled_test_ms                                                                           # Final never-seen malicious test pool combining the reserved DoH and MetaSploit flows
    test_malicious_attack_labels = [1] * len(sampled_test_doh) + [2] * len(sampled_test_ms)                                            # Labels of the never-seen malicious test pool with 1 for DoH and 2 for MetaSploit
    selected_test_ids = {id(x) for x in test_malicious_pool}                                                                           # IDs of the malicious flows reserved for the never-seen test pool to exclude them from few-shot and pre-training
    # Remove reserved test flows from the available pools to keep every phase disjoint
    remaining_malicious_by_source['DoH'] = [x for x in test_doh_pool if id(x) not in selected_test_ids]                                # DoH malicious flows remaining after the never-seen test reservation
    remaining_malicious_by_source['MetaSploit'] = [x for x in test_ms_pool if id(x) not in selected_test_ids]                          # MetaSploit malicious flows remaining after the never-seen test reservation

print(f"  Reserved never-seen malicious test pool: {len(test_malicious_pool)} flows "
      f"(DoH={len(sampled_test_doh) if n_test_sources > 0 else 0}, "
      f"MetaSploit={len(sampled_test_ms) if n_test_sources > 0 else 0})")

# ======================================================================
#  Phase 3: Few-Shot Fine-tuning
#   - Benign: 2000 flows
#   - Malicious: DoH e MetaSploit (Only flows not reserved for the never-seen test pool)
# ======================================================================
doh_remaining = remaining_malicious_by_source.get('DoH', [])                                                                            # Remaining DoH malicious flows after reserving the test pool, used for few-shot sampling (Flows from DoH not selected for the never-seen test)
ms_remaining = remaining_malicious_by_source.get('MetaSploit', [])                                                                      # Remaining MetaSploit malicious flows after reserving the test pool, used for few-shot sampling (Flows from MetaSploit not selected for the never-seen test)
n_doh_avail = len(doh_remaining)                                                                                                        # Number of DoH malicious flows available for few-shot fine-tuning (Number of flows from DoH not used in the test pool)
n_ms_avail = len(ms_remaining)                                                                                                          # Number of MetaSploit malicious flows available for few-shot fine-tuning (Number of flows from MetaSploit not used in the test pool)
n_sources = (n_doh_avail > 0) + (n_ms_avail > 0)                                                                                        # Number of malicious sources available for few-shot fine-tuning (Count of sources that have at least one flow available for few-shot after reserving the test pool)
if n_sources > 0:
    per_source = FEWSHOT_MALICIOUS_POOL // n_sources                                                                                    # Target number of malicious flows to sample from each source for few-shot fine-tuning
    doh_sample = min(n_doh_avail, per_source)                                                                                           # Number of DoH malicious flows to sample for few-shot fine-tuning (Minimum between DoH flows and target per source)
    ms_sample = min(n_ms_avail, FEWSHOT_MALICIOUS_POOL - doh_sample)

    # Shuffle and sample malicious flows for few-shot fine-tuning from each source, ensuring randomness and disjoint samples between test and few-shot phases
    sampled_doh = random.sample(doh_remaining, doh_sample) if doh_sample > 0 else []
    sampled_ms = random.sample(ms_remaining, ms_sample) if ms_sample > 0 else []

    # Top-up from the remaining malicious pool if one source is small
    selected_ids = {id(x) for x in (sampled_doh + sampled_ms)}                                                                          # IDs of flows from both sources that have been selected for few-shot fine-tuning
    leftover_doh = [x for x in doh_remaining if id(x) not in selected_ids]                                                              # Remaining DoH flows not selected for few-shot fine-tuning used for potential top-up if needed
    leftover_ms = [x for x in ms_remaining if id(x) not in selected_ids]                                                                # Remaining MetaSploit flows not selected for few-shot fine-tuning used for potential top-up if needed
    extra_needed = FEWSHOT_MALICIOUS_POOL - (len(sampled_doh) + len(sampled_ms))                                                        # Additional malicious flows needed to meet the target
    if extra_needed > 0:
        leftover_all = [('DoH', x) for x in leftover_doh] + [('MetaSploit', x) for x in leftover_ms]                                    # Combined pool of remaining malicious flows from both sources for potential top-up if initial sampling did not meet the target
        if leftover_all:
            extra = random.sample(leftover_all, min(extra_needed, len(leftover_all)))                                                  # Randomly sample additional malicious flows from combined leftover pool to meet few-shot target if needed
            for src, flow in extra:
                # Add extra flows to respective source's sampled list
                if src == 'DoH':
                    sampled_doh.append(flow)
                else:
                    sampled_ms.append(flow)
# If there are no sources with malicious flows available for few-shot fine-tuning, initialize sampled lists as empty to avoid errors in later processing
else:
    sampled_doh, sampled_ms = [], []

# =================================================================================================
#  Pre-training pool: ALL remaining flows (not reserved for few-shot or never-seen testing)
#  - Malicious: all DoH/MetaSploit flows left after the test and few-shot reservations
#  - Benign: all training benign flows left after the few-shot reservation
# =================================================================================================
selected_fewshot_ids = {id(x) for x in (sampled_doh + sampled_ms)}                                                                      # IDs of the flows already selected for few-shot fine-tuning to exclude them from the pre-training pool
pretrain_malicious = []                                                                                                                 # Malicious flows selected for pre-training (all flows not reserved for few-shot or testing)
for source_name, source_flows in active_sources:
    source_pool = remaining_malicious_by_source.get(source_name, [])                                                                    # Source pool after the never-seen test reservation
    leftover = [x for x in source_pool if id(x) not in selected_fewshot_ids]                                                            # Source flows not used in few-shot or testing, available for pre-training
    pretrain_malicious.extend(leftover)                                                                                                 # Add the remaining flows to the pre-training malicious pool
    pretrain_attack_summary[source_name] = len(leftover)                                                                                # Update the summary with the number of malicious flows available for pre-training from the current source
pretrain_malicious_traffic = list(pretrain_malicious)                                                                                   # Malicious flows reserved for the pre-training pool

# Benign splits: reserve the few-shot pool FIRST, then ALL remaining benign flows go to pre-training
benign_indices = list(range(len(training_benign_flows)))                                                                                # Indices of training benign flows to perform pre-training and few-shot pools splits
random.shuffle(benign_indices)                                                                                                         # Shuffle indices of training benign flows to ensure randomness in selection for pre-training and few-shot pools
n_fewshot_benign = min(FEWSHOT_BENIGN_POOL, len(benign_indices))                                                                        # Number of benign flows to include in the few-shot fine-tuning pool (Minimum between FEWSHOT_BENIGN_POOL and the available benign flows)
fewshot_benign_idx = benign_indices[:n_fewshot_benign]                                                                                  # Indices of benign flows selected for few-shot fine-tuning (First N indices after shuffling based on the benign flows for few-shot)
pretrain_benign_idx = benign_indices[n_fewshot_benign:]                                                                                 # Indices of ALL remaining benign flows for pre-training (Everything not reserved for few-shot)

pretrain_benign_traffic = [training_benign_flows[i] for i in pretrain_benign_idx]                                                      # Benign flows reserved for the pre-training pool (all remaining flows)
pretrain_traffic = pretrain_benign_traffic + pretrain_malicious_traffic                                                                # Final pre-training traffic pool composed of all remaining benign and malicious flows
n_benign_pretrain = len(pretrain_benign_traffic)                                                                                        # Final number of benign flows in the pre-training pool (All flows not reserved for few-shot or testing)
n_malicious_pretrain = len(pretrain_malicious_traffic)                                                                                  # Final number of malicious flows in the pre-training pool (All flows not reserved for few-shot or testing)

all_new_attacks = sampled_doh + sampled_ms                                                                                              # Final few-shot malicious pool composed of the sampled DoH and MetaSploit flows for few-shot fine-tuning
all_new_attack_labels = [1] * len(sampled_doh) + [2] * len(sampled_ms)                                                                  # Labels for few-shot malicious pool with 1 for DoH and 2 for MetaSploit to distinguish between attack types in few-shot fine-tuning and testing

labeled_flows = [training_benign_flows[i] for i in fewshot_benign_idx] + all_new_attacks                                                # Final few-shot fine-tuning pool composed of selected benign flows and all new attack flows for few-shot fine-tuning
labels = [0] * len(fewshot_benign_idx) + [1] * len( all_new_attacks)                                                                    # Labels for few-shot fine-tuning pool with 0 for benign and 1 for all new attacks used in few-shot fine-tuning phase where model learns to distinguish between benign and malicious without differentiating attack types
fewshot_sampling_labels = [0] * len(fewshot_benign_idx) + all_new_attack_labels                                                         # Labels for few-shot fine-tuning pool with 0 for benign and specific labels for each attack type (1 for DoH and 2 for MetaSploit)

n_new_attack_sources = len(set(all_new_attack_labels))                                                                                  # Count of unique labels in few-shot malicious pool
n_malicious_support_total = N_SHOT * n_new_attack_sources
n_benign_support_total = min(FEWSHOT_SUPPORT_BENIGN_TARGET, len(fewshot_benign_idx))                                                    # Number of benign samples to include in few-shot support set (Minimum between FEWSHOT_SUPPORT_BENIGN_TARGET and number of benign flows selected for few-shot fine-tuning)

# ======================
# Phase 4: Testing flows
# ======================
# Summary
print("")
print(f"Final dataset configuration:")
print(f"  Phase 1 — Normalization Background: {len(background_traffic)} flows (Real/Benign Traffic)")
print(f"    Reserved benign test pool: {len(test_benign_from_pool)} flows")
print(f"  Phase 2 — Pre-training Contrastive: pool of {len(pretrain_traffic)} flows")
print(f"    Benign pool (Real Traffic): {n_benign_pretrain} flows")
print(f"    Malicious pool (DoH + MetaSploit): {n_malicious_pretrain} flows")
print(f"    Epoch batch: {PRETRAIN_EPOCH_BENIGN_TARGET} benign / {PRETRAIN_EPOCH_MALICIOUS_TARGET} malicious "
      f"({PRETRAIN_EPOCH_BENIGN_TARGET / max(PRETRAIN_EPOCH_MALICIOUS_TARGET, 1):.1f}:1)")
print(f"  Phase 3 — Few-Shot Fine-tuning:")
print(f"    Benign pool (Real Traffic): {len(fewshot_benign_idx)} flows")
print(f"    New Attacks pool: DoH={len(sampled_doh)}, MetaSploit={len(sampled_ms)}")
print(f"    N-shot per class: {N_SHOT}")
print(f"  Phase 4 — Testing:")
print(f"    Reserved benign test pool: {len(test_benign_from_pool)} flows")
print(f"{'='*60}")

# %% [markdown]
# # ARTS Architecture
# Composed of 3 main modules:
# 
# 1. **Dynamic Behaviour Generator**: Transformer-based architecture that generates Behaviour Matrices
#     - Projects raw packet features [length, IAT, direction] to 100-dimensional embeddings
#     - Uses positional encoding and multi-head self-attention to capture contextual patterns
#     - Replaces fixed-window context with learned self-attention mechanisms
# 
# 2. **Encoder-Decoder Components**:
#     - **Encoder MLP (unfrozen with 0.1x learning rate during fine-tuning)**: processes Behaviour matrices for deep feature extraction
#     - **Projection Head**: For contrastive learning during pre-training phase
#     - **Classifier Head**: Fully connected layer trained during few-shot fine-tuning
# 
# 3. **C2-Aware Traffic Augmentation**: Sophisticated obfuscation strategies
#     - **Traffic Morphing**: Matches C2 handshake patterns to benign profiles (first 8 packets)
#     - **Intelligent Dummy Insertion**: Context-aware fake packets (ACK/Fragment types)
#     - **Augmentation Pipeline**: Combined with APR, INP, IBP, and handshake padding
# 
# ### Training Pipeline (4 Phases)
# - **Phase 1**: Build normalization statistics from background traffic
# - **Phase 2**: Contrastive pre-training on unlabeled traffic (4:1 benign:malicious ratio)
# - **Phase 3**: Few-shot fine-tuning (N-shot per class, 100 repetitions)
# - **Phase 4**: Robustness evaluation and wild/zero-day testing with 6 obfuscation strategies
# 
# ### Encoder Behavior During Fine-tuning
# Unlike standard implementations:
# - **Behaviour Generator**: FROZEN (Transformer weights preserved)
# - **Encoder MLP**: UNLOCKED with reduced learning rate (0.1x classifier rate) for gradual adaptation
# - **Classifier Head**: UNFROZEN with normal learning rate for task-specific learning

# %% [markdown]
# ### Traffic Classifier Construction
# 
# Designed to distinguish between benign and malicious traffic with limited labeled samples
# 
# Process is divided into two distinct phases: Unsupervised Contrastive Pre-training and Supervised Fine-tuning
# 
# #### Contrastive Learning (Pre-training Phase)
# 
# Is used contrastive learning to train an encoder using a large volume of unlabeled traffic samples
# - Goal: Learn a "deep representation" where the original traffic flow and its augmented version are close to each other while dissimilar flows are pushed apart
# 
# **Encoder Architecture**
# Encoder built using a single-layer MLP with 512-dim output, LayerNorm and ReLU activations for feature extraction from Behaviour matrices
# - Input: Behaviour Matrix (20 packets × 100-dim embeddings) after global max pooling → 100-dim feature vector
# - Output: 512-dim deep representation via MLP encoder
# - Design: Lightweight and efficient, optimized for transformer-based embeddings
# 
# **Similarity Calculation**
# For a given batch of traffic samples the model calculates the cosine similarity between the representation of an original flow ($s_i$) and its augmented counterpart ($s'_j$)
# 
# The similarity formula is defined as:
# 
# $$
# sim(s_{i},s_{j}^{\prime})=\frac{s_{i}^{T}s_{j}^{\prime}}{||s_{i}||||s_{j}^{\prime}||}
# $$
# 
# Where $s_i$ and $s'_j$ represent the deep representations extracted by the encoder
# 
# **Loss Function**
# To optimize the model is minimized a contrastive loss function that maximizes the similarity between positive pairs (original and augmented versions of the same flow) while minimizing the similarity with negative pairs (other samples in the batch)
# 
# The loss function for a specific flow sample is defined as:
# $$
# \mathcal{L} = -\log \frac{\exp(sim(s_i, s'_i))}{\sum_{k=1, k \neq i}^{2Q} \exp(sim(s_i, s_k))}
# $$
# 
# **Where:**
# * $2Q$: Total number of samples in the batch (including original and augmented views)
# * Denominator sums over all samples $k$ in the batch where $k \neq i$
# 
# #### Supervised Learning (Fine-tuning Phase)
# Once the deep representation is learned the second phase involves training a classifier using a small set of labeled data
# * **Behaviour Generator:** Frozen to preserve learned feature transformation via transformer
# * **Encoder MLP:** Unfrozen with reduced learning rate (0.1x) for gradual adaptation on limited labeled samples
# * **Classifier Head:** Fully connected layer with normal learning rate (1x) for task-specific learning
# * **Few-Shot Adaptation:** Limited labeled data (N-shot per class) with differential learning rates prevents feature collapse and catastrophic forgetting of pre-trained representations

# %% [markdown]
# # Dynamic Behaviour Matrix Generation Modules
# Positional Encoding + Self-Attention Transformer for end-to-end learning
# This matrix is used to effectively differentiate between benign and malicious encrypted network traffic, allowing the ARTS system to learn deep representations from unlabeled data through contrastive learning
# 
# **Core Purpose and Function**
# 
# The primary goal of the Behaviour Matrix is to capture distinctive behavioral patterns that remain visible even when packet payloads are encrypted. Unlike traditional methods that might rely on simple statistical averages, the Behaviour Matrix preserves fine-grained contextual and temporal information, making it resilient to traffic obfuscation strategies like dummy packet injection or random delays.

# %%
class PositionalEncoding(nn.Module):
    """
    Positional encoding module for Transformer encoder.
    Injects positional information into the embeddings so the model knows the order of packets.
    """
    def __init__(self, d_model, max_len=20):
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
            x: Tensor of shape [batch_size, seq_len, d_model]
        Returns:
            x with positional encoding added
        """
        x = x + self.pe[:, :x.size(1), :]
        return x


class DynamicBehaviourGenerator(nn.Module):
    """
    Generates dynamic Behaviour Matrix embeddings with a Transformer encoder.
    Takes raw packet features [20, 3] and generates a contextual Behaviour Matrix [20, 100].
    
    The 3 features are: [Normalized_Length, Normalized_IAT, Direction]
    The output is a 100-dimensional embedding for each packet, learned via self-attention.
    """
    def __init__(self, input_features=3, embed_dim=100, num_heads=4, num_layers=2, dropout=0.1):
        """
        Args:
            input_features: Number of raw features per packet (3: length, iat, direction)
            embed_dim: Output embedding dimension (B = 100 in the paper)
            num_heads: Number of attention heads
            num_layers: Number of Transformer encoder layers
            dropout: Dropout rate
        """
        super(DynamicBehaviourGenerator, self).__init__()
        
        # 1. Linear projection: maps 3 raw features to embed_dim dimensions
        #    Projects raw packet features into the embedding space
        self.linear_projection = nn.Sequential(
            nn.Linear(input_features, 32),
            nn.GELU(),
            nn.LayerNorm(32),
            nn.Linear(32, embed_dim)
        )
        
        # 2. Positional encoding: injects temporal/positional information
        self.pos_encoder = PositionalEncoding(embed_dim, max_len=20)
        
        # 3. Transformer encoder: applies self-attention to capture global context
        #    Replaces fixed-window context with self-attention
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            batch_first=True,  # Input/output format: [batch, seq, features]
            dropout=dropout
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

    def forward(self, raw_packets):
        """
        Args:
            raw_packets: Tensor of shape [batch_size, 20, 3]
                        - batch_size: number of flows
                        - 20: K packets
                        - 3: features (length, iat, direction)
        
        Returns:
            behaviour_matrix: Tensor of shape [batch_size, 20, 100]
                       This is the contextual Behaviour Matrix, learned end-to-end
        """
        # 1. Project raw features to embedding space
        projected = self.linear_projection(raw_packets)  # [batch, 20, 100]
        
        # 2. Add positional information
        projected = self.pos_encoder(projected)  # [batch, 20, 100]
        
        # 3. Apply self-attention context
        behaviour_matrix = self.transformer_encoder(projected)  # [batch, 20, 100]
        
        return behaviour_matrix

# %% [markdown]
# ### Early Stopping Utility

# %%
# Helper class that implements the early stopping utility
class EarlyStopping:

    # Definition of the initialization method for the EarlyStopping class, which sets the parameters for patience and minimum delta to determine when to stop training based on the monitored metric
    #
    # Args:
    #     patience (int): Epochs to wait after last improvement before stopping
    #     min_delta (float): Minimum change to qualify as an improvement
    def __init__(self, patience=5, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float('inf')
        self.counter = 0
        self.best_state = None


    # Definition of the step method for the EarlyStopping class, which should be called at the end of each epoch during training to check if the monitored metric has improved sufficiently compared to the best recorded value
    # and to update the internal state accordingly to determine if training should be stopped based on the patience and minimum delta criteria
    # 
    # Returns:
    #     bool: True if training should stop
    def step(self, current_loss, model):
        # Check if any improvement
        if current_loss < self.best_loss - self.min_delta:
            # If improvements: Sets all teh new parameters
            self.best_loss = current_loss
            self.counter = 0
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            # Otherwise continue with the counter
            self.counter += 1

        return self.counter >= self.patience

    # Load the best model weights found during training
    def restore_best(self, model):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)

# %% [markdown]
# ### Model definition

# %%
# Model Definition 
class ARTSModel(nn.Module):

    def __init__(self, projection_dim=PROJECTION_DIM, num_classes=2, behaviour_embed_dim=BEHAVIOUR_EMBED_DIM):
        super(ARTSModel, self).__init__()

        # --- 1. Dynamic Behaviour Generator ---
        self.behaviour_generator = DynamicBehaviourGenerator(
            input_features=3,
            embed_dim=behaviour_embed_dim,
            num_heads=DYNAMIC_BEHAVIOUR_NUM_HEADS,
            num_layers=DYNAMIC_BEHAVIOUR_NUM_LAYERS,
            dropout=DYNAMIC_BEHAVIOUR_DROPOUT
        )

        # --- 2. Encoder: Position-invariant aggregation ---
        self.encoder_mlp = nn.Sequential(
            # No flattening needed - accepts [Batch, 100] from global max pooling
            nn.Linear(behaviour_embed_dim, ENCODER_FEATURE_DIM),
            nn.LayerNorm(ENCODER_FEATURE_DIM),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # Output feature dimension: 512 (vs. 2048 from traditional ResNet architecture)
        self.feature_dim = ENCODER_FEATURE_DIM

        # --- 3. Projection Head (For Contrastive Learning) ---
        self.projection_head = nn.Sequential(
            nn.Linear(self.feature_dim, PROJECTION_HIDDEN),
            nn.ReLU(),
            nn.Linear(PROJECTION_HIDDEN, projection_dim)
        )

        # --- 4. Classifier Head (For Supervised Learning) ---
        self.classifier_head = nn.Sequential(
            nn.Linear(self.feature_dim, CLASSIFIER_HIDDEN),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(CLASSIFIER_HIDDEN, num_classes)
        )

    def forward_encoder(self, raw_packets):
        behaviour_matrix = self.behaviour_generator(raw_packets)  # Shape: [batch, 20, 100]
        
        # GLOBAL MAX POOLING: Select strongest feature regardless of packet origin
        x, _ = torch.max(behaviour_matrix, dim=1)           # Shape: [batch, 100]
        
        # Pass through MLP encoder
        x = self.encoder_mlp(x)                # Shape: [batch, 512]
        return x

    def forward_contrastive(self, x):
        h = self.forward_encoder(x)
        z = self.projection_head(h)
        return z

    def forward_classifier(self, x):
        h = self.forward_encoder(x)
        logits = self.classifier_head(h)
        return logits

# %% [markdown]
# ### Focal Loss implementation

# %%
# Focal loss class for handling class imbalance during fine-tuning, especially in few-shot scenarios where the number of malicious samples is limited compared to benign samples
# It focuses training on hard examples and down-weights easy examples, which can help improve performance when there is a significant class imbalance
class FocalLoss(nn.Module):

    # Initialization function
    #   It sets alpha (class weighting factor), gamma (focusing parameter), and reduction method for the loss output
    def __init__(self, alpha=None, gamma=FOCAL_LOSS_GAMMA, reduction="mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    # Forward function to compute focal loss given model's logits and true targets
    def forward(self, logits, targets):
        log_probs = F.log_softmax(logits, dim=1)                                                                                # Compute log probabilities from logits using softmax for numerical stability
        log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)                                                           # Gather log probabilities corresponding to the true class labels for each sample in the batch resulting in a tensor of shape (Batch,) where each element is the log probability of the true class for that sample
        pt = torch.exp(log_pt)                                                                                                  # Convert log probabilities back to probabilities for true class labels by exponentiating the gathered log probabilities, resulting in a tensor of shape (Batch,) where each element is the probability of the true class for that sample

        # Management of the alpha weighting factor for class imbalance: If alpha is provided, it is used to weight the loss for each class based on the true labels, otherwise a default weight of 1.0 is used for all samples
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
        else:
            alpha_t = 1.0

        # Focal loss computation by using the formula FL(pt) = -alpha_t * (1 - pt)^gamma * log(pt)
        loss = -alpha_t * ((1.0 - pt) ** self.gamma) * log_pt

        # Management of the reduction method
        if self.reduction == "mean":
            return loss.mean()                                                                                                  # Return the mean of the loss across the batch if reduction is set to "mean"
        if self.reduction == "sum":
            return loss.sum()                                                                                                   # Return the sum of the loss across the batch if reduction is set to "sum"
        return loss

# Contrastive loss function
# Calculates NT-Xent loss (Contrastive Loss) for a batch of positive pairs
# 
# Args:
#     z_i: Projections of original samples (Batch, Proj_Dim)
#     z_j: Projections of augmented samples (Batch, Proj_Dim)
#     temperature: Temperature scaling parameter (tau)
def contrastive_loss(z_i, z_j, TEMPERATURE=TEMPERATURE):
    batch_size = z_i.shape[0]                                                                                                   # Obtainement of the batch size from the projection of the original samples
    
    # Concatenation: [Original_1, ..., Original_N, Aug_1, ..., Aug_N]
    # Shape: (2*Batch, Proj_Dim)
    z = torch.cat([z_i, z_j], dim=0)
    z = F.normalize(z, dim=1)                                                                                                   # Embedding normalization for Cosine Similarity
    sim_matrix = torch.mm(z, z.T)                                                                                               # Similarity matrix computation (2N x 2N)
    sim_matrix = torch.exp(sim_matrix / TEMPERATURE)                                                                            # Exponentiation divided by temperature
    
    # Creation of the mask that remove self-similarity (diagonal)
    diag_mask = torch.eye(sim_matrix.size(0), dtype=torch.bool, device=sim_matrix.device)
    sim_matrix = sim_matrix.masked_fill(diag_mask, 0)
    
    # Computation of the sums for denominator (sum over all k != i)
    # shape: (2*Batch)
    denom = torch.sum(sim_matrix, dim=1)
    
    # Numerator: exp(sim(s_i, s'_i) / tau)
    # Are needed specific pairs: 
    #  - For index i (original): Positive pair at index i + batch_size
    #  - For index i + batch_size (augmented): Positive pair at index i
    
    pos_sim_1 = torch.diag(torch.mm(z[:batch_size], z[batch_size:].T)) # sim(orig, aug)
    pos_sim_2 = torch.diag(torch.mm(z[batch_size:], z[:batch_size].T)) # sim(aug, orig)
    
    numerator_1 = torch.exp(pos_sim_1 / TEMPERATURE)
    numerator_2 = torch.exp(pos_sim_2 / TEMPERATURE)
    
    numerators = torch.cat([numerator_1, numerator_2], dim=0)                                                                   # Numerators concatenation to match 2*Batch structure
    
    loss = -torch.log(numerators / denom)                                                                                       # Log Probability
    
    return torch.mean(loss)                                                                                                     # Batch mean

# %% [markdown]
# ### GPU Optimization: Pre-computation of Normalized Raw Features
# 
# - Normalizing raw features is a computationally intensive step, especially for large datasets.
# - During few-shot, all flows are normalized once and kept as a float32 tensor of shape (N, K, 3) on CPU, then moved to GPU for training and inference.
# - During contrastive pre-training, original and augmented views are recomputed synchronously at the start of each epoch (multiprocessing), so no double-buffer is needed.

# %%
worker_shared_stats = None
worker_handshake_pool = None # Per-worker globals populated by init_worker
worker_benign_pool = None

def init_worker(shared_stats, handshake_pool=None, benign_pool=None):
    """
    Initialization function executed ONCE per worker when it is born.
    Populates the worker's global variables.
    """
    global worker_shared_stats, worker_handshake_pool, worker_benign_pool
    worker_shared_stats = shared_stats
    worker_handshake_pool = handshake_pool
    worker_benign_pool = benign_pool


class CyclicFlowSampler:
    """
    Deterministic sampler that cycles through a pool without replacement until
    the pool is exhausted, then reshuffles and starts reusing flows.
    """

    def __init__(self, flows, seed=42):
        self.flows = list(flows)
        self.rng = random.Random(seed)
        self._order = []
        self._cursor = 0
        self._reshuffle()

    def _reshuffle(self):
        self._order = list(self.flows)
        self.rng.shuffle(self._order)
        self._cursor = 0

    def sample(self, count):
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
# ### Raw normalized features pre-computation

# %%
def build_normalization_stats(background_flows):
    all_lengths = []
    all_iats = []
    
    for flow in background_flows:
        for pkt in flow:
            # APPLY LOGARITHM to handle the heavy-tail distribution
            all_lengths.append(np.log1p(pkt['length']))
            all_iats.append(np.log1p(pkt['iat']))
            
    stats = {
        'mean_len': np.mean(all_lengths) if all_lengths else 0,
        'std_len': np.std(all_lengths) if all_lengths else 1,
        'mean_iat': np.mean(all_iats) if all_iats else 0,
        'std_iat': np.std(all_iats) if all_iats else 1
    }
    return stats

def normalize_flow_features(flow, stats, K=20):
    normalized_flow = []
    for i in range(K):
        if i < len(flow):
            pkt = flow[i]
            # Z-score normalization ON LOGARITHMIC VALUES
            log_l = np.log1p(pkt['length'])
            log_t = np.log1p(pkt['iat'])
            
            l_norm = (log_l - stats['mean_len']) / (stats['std_len'] + 1e-9)
            t_norm = (log_t - stats['mean_iat']) / (stats['std_iat'] + 1e-9)
            d_norm = pkt['direction']
            normalized_flow.append([l_norm, t_norm, d_norm])
        else:
            normalized_flow.append([0.0, 0.0, 0.0])
            
    return np.array(normalized_flow)

# Definition of the worker function used by multiprocessing.Pool to normalize raw packet features for a single flow
def normalize_worker(flow):
    return normalize_flow_features(flow, worker_shared_stats, K=K)


# Pre-computes normalized raw features for all flows in parallel using all available CPU cores
# On Linux the pool is forked, so the statistics are inherited by each worker without being pickled/unpickled for every task
#    
# Args:
#  - flows: List of raw traffic flows
#  - normalization_stats: Dictionary with mean/std for length and IAT
#  - label: Optional label for progress printing
# Returns:
#  - torch.Tensor of shape (N, K, 3) with dtype float32
#    Dimension meanings: N=number of flows, K=20 packets, 3=features (length, iat, direction)
def precompute_normalized_flows(flows, normalization_stats, label=""):

    n = len(flows)                                                                                                                  # Number of flows to be processed
    n_jobs = MAX_CPU_WORKERS                                                                                                        # Number of CPU cores available
    chunksize = max(1, n // (n_jobs * 4))                                                                                           # Chunksize for efficient load balancing
    print(f"Pre-computing {n} normalized flows{' (' + label + ')' if label else ''} using {n_jobs} CPU cores")

    # Parallel normalization using multiprocessing Pool
    with multiprocessing.Pool(
        processes=n_jobs, 
        initializer=init_worker,     # Initialize each worker with normalization statistics
        initargs=(normalization_stats,),  # Pass statistics to each worker
        maxtasksperchild=200
    ) as pool:
        normalized_flows = pool.map(normalize_worker, flows, chunksize=chunksize)

    tensor = torch.from_numpy(np.array(normalized_flows)).float()                                                                 # Convert list to tensor with shape (N, K, 3)
    print(f"  Done. Tensor shape: {tensor.shape}, Size: {tensor.nbytes / 1e6:.1f} MB")
    return tensor

# %% [markdown]
# ### Flow-level obfuscation strategies for robustness evaluation
# - 5 obfuscation strategies that cover the most common evasion techniques used by C2 malware to evade detection
# - Obfuscation is applied at the RAW TRAFFIC FLOW level BEFORE normalization, preserving the raw sequence structure
# 
# Proposed obfuscation strategies:
# 1. **Insertion of Dummy Packets (IDP)**: Randomly inserts dummy packets into the flow to disrupt the original packet sequence and timing patterns
# 2. **Alteration of Packet Rate (APR)**: Modifies the inter-arrival times of packets to mimic benign traffic patterns
# 3. **Insertion of Noise into the Packets (INP)**: Perturbation of packet lengths and inter-arrival times to introduce noise into the flow
# 4. **Insertion of Benign Packets (IBP)**: Replaces a fraction of the packets with packets drawn from benign donor flows
# 5. **Handshake Padding Obfuscation (HPO)**: Morphs the first handshake packets to match a target legitimate handshake profile, applied before Behaviour Matrix construction
# 

# %%

# Flow-level Inserting Dummy Packets (IDP)
#   Inserts dummy packets into the raw traffic flow with probability q
#   Applied BEFORE Behaviour Matrix construction to preserve embedding semantics
def obfuscate_flow_idp(flow, q=IDP_Q):
    augmented = []
    for pkt in flow:
        if np.random.random() < q:
            # Create context-aware dummy packet (fake ACK or data fragment)
            dummy_type = np.random.choice(['fake_ack', 'fake_fragment'])
            
            if dummy_type == 'fake_ack':
                dummy = {
                    'length': np.random.uniform(40, 100),
                    'direction': pkt['direction'] * -1,
                    'iat': np.random.uniform(0.0001, 0.005)
                }
            else:
                dummy = {
                    'length': np.random.uniform(100, 1200),
                    'direction': pkt['direction'],
                    'iat': np.random.uniform(0.01, 0.05)
                }
            augmented.append(dummy)
            
        augmented.append(pkt.copy())
    return augmented


# Flow-level Altered Packet Rate (APR)
#   Modifies the IAT of each packet by a random factor in [factor_min, factor_max]
#   Default [0.5, 1.5] (up to +/-50%) to match ARTS configuration
#   Applied BEFORE Behaviour Matrix construction
def obfuscate_flow_apr(flow, factor_min=APR_FACTOR_MIN, factor_max=APR_FACTOR_MAX):
    augmented = []
    for pkt in flow:
        pkt_copy = pkt.copy()
        # Modification of the IAT by a random factor between factor_min and factor_max to simulate altered packet rates
        factor = np.random.uniform(factor_min, factor_max)
        pkt_copy['iat'] = pkt_copy['iat'] * factor
        augmented.append(pkt_copy)                                                                                              # Append the modified packet to the augmented flow
    return augmented


# Flow-level Inserting Noise into each Packet (INP)
#  Perturbs packet length and IAT (not direction) with probability p
#  Applied BEFORE Behaviour Matrix construction
def obfuscate_flow_inp(flow, p=INP_P):
    augmented = []
    for pkt in flow:
        pkt_copy = pkt.copy()
        if np.random.random() < p:
            pkt_copy['length'] = max(0, pkt_copy['length'] + np.random.uniform(-50, 50))                                        # Noise modifies byte content -> affects packet length
            pkt_copy['iat'] = max(0, pkt_copy['iat'] + np.random.uniform(-0.01, 0.01))                                          # Noise also perturbs inter-arrival time
        augmented.append(pkt_copy)
    return augmented


# Flow-level Inserting Benign Packets (IBP)
#  Inserts packets sampled from benign traffic into the malicious flow with probability p_b.
#  Paper: "inserting benign traffic packets into the malicious traffic to mislead detection"
#  Applied BEFORE Behaviour Matrix construction
def obfuscate_flow_ibp(flow, benign_pool, p_b=IBP_PB):
    augmented = []
    for pkt in flow:
        if np.random.random() < p_b and benign_pool:
            donor_flow = random.choice(benign_pool)                                                                             # Random selection of a donor flow from the benign pool
            if donor_flow:
                benign_pkt = random.choice(donor_flow).copy()                                                                   # Random choiche of a packet from the donor flow to be inserted into the malicious flow
                augmented.append(benign_pkt)                                                                                    # Append the benign packet to the augmented flow
        augmented.append(pkt.copy())                                                                                            # Append a copy of the original packet to the augmented flow to avoid modifying the original flow   
    return augmented

# Flow-level Obfuscation of Handshake Padding (OHP)
#   Morphs the first handshake packets to match a target legitimate handshake profile
#   Applied BEFORE Behaviour Matrix construction
def obfuscate_flow_handshake_padding(flow, handshake_pool, handshake_limit=HANDSHAKE_LIMIT):
    augmented = []

    # Select target legitimate handshake profile as reference for morphing
    target_profile = random.choice(handshake_pool) if handshake_pool else None

    for i, pkt in enumerate(flow):
        pkt_copy = pkt.copy()
        # Apply padding masking only to first handshake packets
        if i < handshake_limit and target_profile and i < len(target_profile):
            target_len = target_profile[i]
            if pkt_copy['length'] < target_len:
                pkt_copy['length'] = target_len
        augmented.append(pkt_copy)

    return augmented

# %% [markdown]
# ### C2-Aware Traffic Augmentation Strategy
# Simulation of C2 malware evasion techniques through traffic augmentation, obtained by combining Traffic Morphing with Intelligent Dummy Packet Insertion
# It applies a specific obfuscation that combines:
# - Handshake Morphing: Matches handshake packet sizes to benign profiles
# - Intelligent Dummy Insertion: Context-aware fake packets in data phase
# - Jitter Application: Random inter-arrival time modification

# %%
# C2-Aware Traffic Augmentation: Simulates C2 traffic obfuscation by combining Traffic Morphing with intelligent dummy packet insertion
#
# Args:
#     flow: Raw traffic flow as list of packet dictionaries with keys: length, iat, direction
#     k: Number of packets to process (default K=20)
#     handshake_limit: Number of handshake packets to apply morphing (default 8)
#
# Returns:
#     Augmented traffic flow with morphing and dummy packets applied

def c2_aware_augmentation_k20(flow, k=K, handshake_limit=HANDSHAKE_LIMIT):
    augmented = []
    
    # Select target benign handshake profile for Traffic Morphing
    target_profile = None
    if worker_handshake_pool:
        target_profile = random.choice(worker_handshake_pool)
    
    for i, pkt in enumerate(flow):
        if i >= k: 
            break
            
        pkt_copy = pkt.copy()
        
        # --- HANDSHAKE ZONE (First packets) - TRAFFIC MORPHING ---
        # Morph C2 handshake to match legitimate profile sizes
        if i < handshake_limit:
            if target_profile and i < len(target_profile):
                target_len = target_profile[i]
                # C2 attacker can only ADD padding to reach target size
                # If their packet is already larger than target, leave unchanged
                if pkt_copy['length'] < target_len:
                    pkt_copy['length'] = target_len
            else:
                # Fallback if no profiles available: random padding
                pkt_copy['length'] = min(1500, pkt_copy['length'] + np.random.uniform(0, 1000))
                
            augmented.append(pkt_copy)
            
        # --- DATA ZONE (C2 Payload) - INTELLIGENT DUMMY INSERTION ---
        # Insert context-aware fake packets to blend with benign traffic
        else:
            if np.random.random() < IDP_Q:
                # Choose dummy type to mimic benign patterns
                dummy_type = np.random.choice(['fake_ack', 'fake_fragment'])
                
                if dummy_type == 'fake_ack':
                    # Disguised as TCP/TLS Acknowledgment packet
                    dummy = {
                        'length': np.random.uniform(40, 100),         # Very small
                        'direction': pkt_copy['direction'] * -1,      # Opposite direction
                        'iat': np.random.uniform(0.0001, 0.005)       # Almost instantaneous
                    }
                else:
                    # Disguised as Data Fragment (same sender continues sending)
                    dummy = {
                        'length': np.random.uniform(100, 1000),       # Payload-like size
                        'direction': pkt_copy['direction'],           # Same direction
                        'iat': np.random.uniform(0.01, 0.05)          # Slight delay
                    }
                augmented.append(dummy)
                
            # Apply inter-arrival time jitter to original packet
            jitter_factor = np.random.uniform(APR_FACTOR_MIN, APR_FACTOR_MAX)
            pkt_copy['iat'] = pkt_copy['iat'] * jitter_factor
            
            augmented.append(pkt_copy)
            
    return augmented

# %% [markdown]
# ### Augmented flows pre-computation
# This phase computes the augmented view of each flow starting from the original one by applying the C2-aware augmentation (traffic morphing + dummy insertion) together with the APR, INP and IBP obfuscation strategies to generate a diverse set of augmented flows for contrastive learning. The augmentation is performed in parallel to ensure efficient processing and to keep the GPU utilized during training.

# %%
# Definition of the worker function used by multiprocessing.Pool to augment and normalize a single flow
def augmented_normalized_worker(flow):
    # 1. Base C2 Augmentation (Morphing + Dummy)
    aug_flow = c2_aware_augmentation_k20(flow, k=K)
    
    # 2. Apply additional stochastic perturbations to immunize model against various obfuscation strategies
    if np.random.rand() < 0.3:
        aug_flow = obfuscate_flow_apr(aug_flow)  # Robustness against packet rate alteration
    if np.random.rand() < 0.3:
        aug_flow = obfuscate_flow_inp(aug_flow)  # Robustness against noise injection
    if np.random.rand() < 0.2 and worker_benign_pool:  # Conditional on benign pool availability
        aug_flow = obfuscate_flow_ibp(aug_flow, worker_benign_pool)  # Robustness against benign packet insertion
        
    return normalize_flow_features(aug_flow, worker_shared_stats, K=K)

# Pre-compute augmented normalized flows for all flows in parallel.
# Each flow is independently augmented (stochastic) and then normalized.
# Called synchronously at the start of each epoch.
#
# Args:
#  - flows: List of raw traffic flows
#  - normalization_stats: Dictionary with normalization statistics
#  - label: Label for progress printing
# Returns:
#  - torch.Tensor of shape (N, K, 3) with dtype float32
def precompute_augmented_normalized_flows(flows, normalization_stats, label="augmented"):
    n = len(flows)                                                                                              # Number of flows to be processed
    n_jobs = MAX_CPU_WORKERS                                                                                    # Number of CPU cores available
    chunksize = max(1, n // (n_jobs * 4))                                                                       # Chunksize for load balancing
    print(f"  Pre-computing {n} augmented normalized flows ({label}) using {n_jobs} CPU cores ...")

    with multiprocessing.Pool(
            processes=n_jobs, 
            initializer=init_worker,                                                                            
            initargs=(normalization_stats, worker_handshake_pool, worker_benign_pool),                                                                 
            maxtasksperchild=200
        ) as pool:
            augmented_flows = pool.map(augmented_normalized_worker, flows, chunksize=chunksize)                # Parallel augmentation and normalization


    tensor = torch.from_numpy(np.array(augmented_flows)).float()                                                # Convert list to tensor with shape (N, K, 3)
    print(f"  Done ({label}). Shape: {tensor.shape}, Size: {tensor.nbytes / 1e6:.1f} MB")
    return tensor

# %% [markdown]
# # Few-shot data splitting
# The logic is to train on $N$ samples and test on the rest (In the paper: Section VI-C)

# %%
# Few-Shot data splitting: Selects N samples per attack class and a fixed number of benign samples for disaligned support (default: 200 benign)
# Paper Section VI-C: N-shot labeled samples used to train the classifier
# Args:
#     labels: List of labels (0=benign, 1+=malicious attack classes)
#     n: Number of samples per malicious class for few-shot training
# Returns:
#     support_idx: Indices for the support set (training)
#     query_idx: Indices for the query set (evaluation)

def get_n_shot_indices(labels, n=10, benign_target=FEWSHOT_SUPPORT_BENIGN_TARGET):
    support_idx, query_idx = [], []                                                         # Initialization of support and query indices lists

    class_indices = defaultdict(list)                                                       # Dictionary to hold indices for each class label, where keys are class labels and values are lists of indices corresponding to samples of that class in the input labels list
    for idx, label in enumerate(labels):
        class_indices[label].append(idx)                                                    # Populate the class_indices dictionary by iterating through the input labels list and appending the index of each sample to the corresponding list in the dictionary based on its label

    for label, indices in class_indices.items():
        np.random.shuffle(indices)

        # Benign flows management: Disaligned few-shot support with a fixed number of benign samples for a realistic scenario where there are limited benign examples in the support set, while the query set contains the remaining benign samples for evaluation
        if label == 0:
            # Disaligned few-shot support: fixed benign target (e.g. 200)
            n_benign = min(len(indices), benign_target)
            support_idx.extend(indices[:n_benign])
            query_idx.extend(indices[n_benign:])

        # Malicious flows management: N-shot per class for the support set, with the remaining samples for the query set to evaluate generalization to unseen samples of the same attack class
        else:
            # Apply Few-Shot logic (n samples per attack class)
            # Create the query set only if there are enough samples for the support set, otherwise use all samples for support to maximize training data for that class
            if len(indices) >= n:
                support_idx.extend(indices[:n])
                query_idx.extend(indices[n:])
            else:
                support_idx.extend(indices)

    return support_idx, query_idx

# %% [markdown]
# ### Contrastive Pre-training Function
# - Performs contrastive pre-training of the encoder using the original and augmented normalized flows to learn representations that are invariant to the applied augmentations, which helps the model learn robust features for traffic flow classification
# - The function trains the encoder over multiple epochs using a contrastive loss on pairs of (original, augmented) views: it learns to keep the representations of a flow and its augmented version close while pushing apart dissimilar flows in the representation space

# %%
# Phase 1: Encoder Pre-training with unlabeled traffic and augmentation
#
# Args:
#  - unlabeled_flows: List of raw traffic flows (list of packets)
#  - normalization_stats: Mean/std statistics used to normalize raw flows
#  - epochs: Maximum number of training epochs
#  - patience: Early stopping patience (epochs without improvement before stopping)
#  - precomputed_flows: Optional pre-computed normalized flow tensor to avoid recomputation
#
# Correct augmentation pipeline (per paper Algorithm 2):
#  - Original normalized flows are pre-computed once
#  - Augmented views are generated per-epoch at the FLOW level (CPU):
#     flow -> traffic_flow_augmentation() -> normalize_flow_features() -> tensor
#  - This ensures augmentation happens BEFORE the model sees the data
#
# Synchronous per-epoch recomputation (no double-buffer):
#  - Each epoch samples a new block of flows (recycled sampling) and recomputes the original + augmented normalized views synchronously on CPU before training
#  - DataLoader with num_workers=0 (all CPU work done before the training step starts)
#  - Mixed Precision (AMP) for GPU throughput
def run_contrastive_pretraining_with_recycling(pretrain_benign_pool, pretrain_malicious_pool, normalization_stats, epochs=500, batch_size=256, learning_rate=1e-3, patience=10, benign_epoch_target=PRETRAIN_EPOCH_BENIGN_TARGET, malicious_epoch_target=PRETRAIN_EPOCH_MALICIOUS_TARGET):
    print(f"--- Phase 1: Unsupervised Contrastive Pre-training with Epoch Recycling (Max Epochs: {epochs}, Patience: {patience}) ---")

    benign_sampler = CyclicFlowSampler(pretrain_benign_pool, seed=42)
    malicious_sampler = CyclicFlowSampler(pretrain_malicious_pool, seed=1337)

    if USE_CUDA:
        torch.backends.cudnn.benchmark = True

    print(f"Resource config: MAX_CPU_WORKERS={MAX_CPU_WORKERS}")
    print(
        f"Epoch sampling targets: benign={benign_epoch_target}, malicious={malicious_epoch_target}, "
        f"total={benign_epoch_target + malicious_epoch_target}"
    )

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

    for epoch in range(start_epoch, epochs):
        epoch_benign_flows = benign_sampler.sample(benign_epoch_target)
        epoch_malicious_flows = malicious_sampler.sample(malicious_epoch_target)
        epoch_flows = epoch_benign_flows + epoch_malicious_flows

        if len(epoch_benign_flows) < benign_epoch_target or len(epoch_malicious_flows) < malicious_epoch_target:
            print(
                f"  NOTE: epoch {epoch + 1} is reusing flows because the available pool is smaller than "
                f"the requested {benign_epoch_target + malicious_epoch_target} samples"
            )

        print(f"Building augmented normalized flows for epoch {epoch} (recycled sampling)")
        flows_orig = precompute_normalized_flows(epoch_flows, normalization_stats, label=f"epoch {epoch} original")
        flows_aug = precompute_augmented_normalized_flows(epoch_flows, normalization_stats, label=f"epoch {epoch}")

        dataset = TensorDataset(flows_orig, flows_aug)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=USE_CUDA,
            drop_last=True,
        )

        total_loss = 0.0
        n_batches = 0

        for batch_orig, batch_aug in dataloader:
            batch_orig = batch_orig.to(DEVICE, non_blocking=True)
            batch_aug = batch_aug.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=DEVICE.type, enabled=USE_CUDA):
                z_i = model.forward_contrastive(batch_orig)
                z_j = model.forward_contrastive(batch_aug)
                loss = contrastive_loss(z_i, z_j)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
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

    if USE_CUDA:
        torch.cuda.empty_cache()

    early_stopping.restore_best(model)
    print("Pre-training Complete - Encoder weights learned")
    return model

# %% [markdown]
# ### Supervised Fine-tuning Function
# - After contrastive pre-training, this function fine-tunes a fully connected layer on top of the frozen encoder using a small set of labeled samples, allowing the model to adapt to the specific classification task with limited labeled data while leveraging the robust feature representations learned during the pre-training phase

# %%
# Phase 2: Model fine tuning on a few labeled samples
# Behaviour Generator FROZEN -> Encoder MLP (0.1x lr) + classifier head trained
#   
# Args:
#  - pretrained_model: Model returned from Phase 1
#  - labeled_flows: List of raw traffic flows
#  - labels: List of integers (0: Benign, 1: Malicious)
#  - normalization_stats: Mean/std statistics used to normalize raw flows
#  - patience: Early stopping patience (epochs without improvement before stopping)
#  - precomputed_flows: Optional pre-computed normalized flow tensor to avoid recomputation
#    
# GPU-FIRST design (no DataLoader / no CPU work during training):
#  - Support set loaded entirely in VRAM (typically ~250 samples = N-shot per class + 200 benign)
#  - Direct tensor indexing on GPU — zero CPU involvement per epoch
#  - Mixed Precision (AMP) for Tensor Core acceleration

def run_supervised_finetuning(pretrained_model, labeled_flows, labels, normalization_stats, epochs=500, batch_size=32, learning_rate=5e-5, patience=10, precomputed_flows=None):
    print(f"--- Starting Phase 2: Supervised Fine-tuning (Few-Shot) (Max Epochs: {epochs}, Patience: {patience}) ---")
    
    model = pretrained_model.to(DEVICE)                                                                                                             # Device setup and model preparation
    
    # Fine-tuning strategy: Selective unfreezing for improved few-shot generalization
    # Freeze Behaviour Generator (Transformer) to preserve learned feature extraction
    for param in model.behaviour_generator.parameters():
        param.requires_grad = False
        
    # Unfreeze Encoder MLP with reduced learning rate (0.1x classifier rate)
    # Gradual adaptation prevents overfitting on limited labeled samples
    for param in model.encoder_mlp.parameters():
        param.requires_grad = True
        
    # Unfreeze Classifier Head (fully connected layer) with normal learning rate
    # Task-specific adaptation on few-shot support set
    for param in model.classifier_head.parameters():
        param.requires_grad = True
        
    # Optimizer: differential learning rates with weight decay regularization
    # Encoder gets reduced LR to prevent feature collapse on small N-shot sets
    optimizer = optim.Adam([
        {'params': model.encoder_mlp.parameters(), 'lr': learning_rate * 0.1},
        {'params': model.classifier_head.parameters(), 'lr': learning_rate}
    ], weight_decay=1e-3)
    
    # Class imbalance management with Focal Loss: Compute class weights based on the distribution of labels in the support set to handle potential class imbalance in few-shot scenarios where there are significantly fewer malicious samples compared to benign ones
    label_t = torch.tensor(labels, dtype=torch.long)                                                                                                # Conversion of the list of labels into a torch tensor for easier manipulation and computation of class weights
    counts = torch.bincount(label_t, minlength=2).float().clamp(min=1.0)                                                                            # Computation of the count of samples for each class (benign and malicious) using torch.bincount that counts occurrences number of each class label in the support set, and clamping the counts to a minimum of 1.0 to avoid division by zero when calculating class weights
    class_alpha = len(labels) / (counts * len(counts))                                                                                              # Calculation of the class weights (alpha) for focal loss based on the inverse frequency of each class in the support set, where the weight for each class is proportional to the total number of samples divided by the count of samples for that class
    class_alpha = class_alpha / class_alpha.mean()                                                                                                  # Normalization of the class weights so that their mean is 1.0: Maintain a balanced contribution of each class to the loss during training while still addressing class imbalance effectively
    criterion = FocalLoss(alpha=class_alpha.to(DEVICE), gamma=FOCAL_LOSS_GAMMA)                                                                     # Initialization of the FocalLoss criterion with the computed class weights (alpha) and a specified gamma value to handle class imbalance during fine-tuning
    
    # Pre-compute normalized flows if not provided
    if precomputed_flows is not None:
        flows_tensor = precomputed_flows
    else:
        flows_tensor = precompute_normalized_flows(labeled_flows, normalization_stats, label="fine-tuning")
    
    # Move entire support set to GPU VRAM
    flows_gpu = flows_tensor.to(DEVICE)                                                                                                             # Move the normalized flows tensor to the specified device 
    labels_gpu = torch.tensor(labels, dtype=torch.long, device=DEVICE)                                                                              # Move the labels tensor to the specified device for training
    n_samples = flows_gpu.shape[0]                                                                                                                  # Get the number of samples in the support set from the shape of the flows tensor to report the size of the dataset being used for fine-tuning
    del flows_tensor                                                                                                                                 # Free CPU memory as the flows tensor is now on GPU
    
    scaler = torch.amp.GradScaler('cuda', enabled=USE_CUDA)                                                                                            # Initialization of the GradScaler for automatic mixed precision training during fine-tuning
    
    early_stopping = EarlyStopping(patience=patience)                                                                                               # Initialization of the EarlyStopping utility for monitoring the supervised loss during fine-tuning and determining when to stop training if there is no improvement
    
    n_batches = max(1, n_samples // batch_size)                                                                                                     # Calculation of the number of batches per epoch based on the number of samples in the support set and the specified batch size for training (At least 1 batch even if the support set is smaller than the batch size)
    
    model.train()                                                                                                                                   # Set to train mode
    
    # Training loop for supervised fine-tuning
    for epoch in range(epochs):
        # Parameters for tracking loss and accuracy
        total_loss = 0.0
        correct = 0
        total = 0
        
        perm = torch.randperm(n_samples, device=DEVICE)                                                                                             # Shuffle indices on GPU (no CPU round-trip)
        
        # Loop over batches
        for b in range(n_batches):
            idx = perm[b * batch_size : (b + 1) * batch_size]                                                                                       # Batch indexing using shuffled indices to create batches of data for training
            inputs = flows_gpu[idx]                                                                                                                 # Select inputs for the current batch
            targets = labels_gpu[idx]                                                                                                               # Select targets for the current batch
            
            optimizer.zero_grad(set_to_none=True)                                                                                                   # Zero gradients for the optimizer before the backward pass
            
            # Forward pass with AMP
            with torch.amp.autocast(device_type=DEVICE.type, enabled=USE_CUDA):
                outputs = model.forward_classifier(inputs)                                                                                          # Forward pass through the classifier head of the model to obtain the output logits for the current batch of inputs
                loss = criterion(outputs, targets)                                                                                                  # Computation of the loss using the FocalLoss criterion
            
            scaler.scale(loss).backward()                                                                                                           # Backward pass with gradient scaling to handle mixed precision training and prevent underflow issues when using float16 precision on GPUs
            scaler.step(optimizer)                                                                                                                  # Update model weights based on the computed gradients and the optimization algorithm
            scaler.update()                                                                                                                         # Update the scaler for the next iteration
            
            total_loss += loss.item()                                                                                                               # Accumulation of the total loss for the epoch by adding the loss from the current batch
            
            _, predicted = torch.max(outputs.data, 1)                                                                                               # Get predicted class labels taking the index of the maximum logit for each sample in the batch
            total += targets.size(0)                                                                                                                # Update total count of samples processed for accuracy calculation
            correct += (predicted == targets).sum().item()                                                                                          # Update count of correct predictions for accuracy calculation
            
        avg_loss = total_loss / n_batches                                                                                                           # Calculation of the average loss for the epoch
        accuracy = 100 * correct / total if total > 0 else 0                                                                                        # Calculation of the accuracy for the epoch based on the total number of correct predictions and the total number of samples processed
        
        # Early stopping check
        stop = early_stopping.step(avg_loss, model)
        stop_marker = " [best]" if early_stopping.counter == 0 else f" [no improvement {early_stopping.counter}/{patience}]"
        print(f"Epoch [{epoch+1}/{epochs}] | Loss: {avg_loss:.4f} | Accuracy: {accuracy:.2f}%{stop_marker}")
        
        # If early stopping is triggered break training loop and restore best weights
        if stop:
            print(f"Early stopping triggered at epoch {epoch+1}. Restoring best weights.")
            break
    
    # Cleanup GPU memory
    del flows_gpu, labels_gpu
    if USE_CUDA:
        torch.cuda.empty_cache()
    
    # Restore best model weights found during fine-tuning
    early_stopping.restore_best(model)
    
    print("Fine-tuning Complete")
    return model

# %% [markdown]
# # Model Evaluation
# Comprehensive robustness evaluation with 6 obfuscation strategies:
# 
# **Standard Evaluation**
# - Clean test: F1, recall, AUC on unmodified traffic
# 
# **Robustness Evaluation (6 Obfuscation Strategies):**
# 1. **IDP (Inserting Dummy Packets)**: q=0.3, context-aware fake ACKs/fragments
# 2. **APR (Altered Packet Rate)**: IAT modification by factor ±50%
# 3. **INP (Inserting Noise)**: Perturb packet length and IAT with p=0.5
# 4. **IBP (Inserting Benign Packets)**: Mix benign traffic packets with p_b=0.3
# 5. **Handshake Padding**: Match legitimate certificate sizes for first 8 packets
# 
# All metrics computed on query set with PR-calibrated decision threshold (target precision 0.95+)

# %%
# Calibrate a decision threshold from the Precision-Recall curve.
#
# Strategy:
#  1. Prefer thresholds that satisfy precision >= target_precision.
#  2. Among them, pick the threshold with maximum recall.
#  3. If none satisfy the precision target, fallback to max F1 point on PR curve.
#
# Returns:
#  - threshold (float), calibration_info (dict)
def find_best_threshold(labels_np, probs_np, target_precision=0.95, min_threshold=0.5):
    precision, recall, thresholds = precision_recall_curve(labels_np, probs_np)                                                         # Compute precision-recall curve using sklearn, which returns arrays of precision, recall, and thresholds for different decision thresholds based on the true labels and predicted probabilities for the positive class

    # If no thresholds, return default 0.5 with zero metrics
    if thresholds.size == 0:
        print("Warning: No thresholds found in precision-recall curve. Returning default threshold 0.5 with zero metrics")
        return 0.5, {
            "method": "fallback-empty-pr",
            "target_precision": float(target_precision),
            "threshold": 0.5,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "tp": 0,
        }

    # Skip the first point to align with thresholds 
    precision_t = precision[1:]
    recall_t = recall[1:]

    valid = np.where((precision_t >= target_precision) & (thresholds >= min_threshold))[0]                                              # Find indices of thresholds that satisfy the target precision and minimum threshold constraints

    # If valid thresholds exist pick the one with maximum recall, otherwise fallback to max F1 point on PR curve
    if valid.size > 0:
        best_idx = int(valid[np.argmax(recall_t[valid])])
        method = "max-recall-at-target-precision"
    else:
        f1_t = (2.0 * precision_t * recall_t) / (precision_t + recall_t + 1e-12)
        best_idx = int(np.nanargmax(f1_t))
        method = "fallback-max-f1-pr"

    best_t = float(thresholds[best_idx])                                                                                                # Get the best threshold based on the selected index from the thresholds array
    preds = (probs_np >= best_t).astype(int)                                                                                            # Generate binary predictions based on best threshold by comparing predicted probabilities to threshold and converting them to integer class labels (0 or 1)
    tn, fp, fn, tp = confusion_matrix(labels_np, preds, labels=[0, 1]).ravel()                                                          # Confusion matrix computation
    precision_best = tp / max(tp + fp, 1)                                                                                               # Calculation of the precision at the best threshold based on the confusion matrix values
    recall_best = tp / max(tp + fn, 1)                                                                                                  # Calculation of the recall at the best threshold based on the confusion matrix values
    f1_best = (2.0 * precision_best * recall_best) / max(precision_best + recall_best, 1e-12)                                           # Calculation of the F1 score at the best threshold based on the precision and recall values

    # Compile calibration info for reporting and analysis
    info = {
        "method": method,
        "target_precision": float(target_precision),
        "min_threshold": float(min_threshold),
        "threshold": best_t,
        "precision": float(precision_best),
        "recall": float(recall_best),
        "f1": float(f1_best),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "n_points": int(thresholds.size),
    }

    return best_t, info


# Method for inference on Behaviour matrices already in VRAM
# Avoids CPU round-trips until the final metric computation.
# 
# Args:
#  - model: ARTSModel on GPU
#  - behaviour_gpu: (N, K, 3) tensor already on GPU
#  - labels_gpu: (N,) long tensor already on GPU
#  - eval_batch_size: batch size for inference (no gradients = can be large)
#  - threshold: probability threshold for positive class (default 0.5)
# Returns:
#  (f1, recall, auc) tuple
def evaluate_behaviour_matrices(model, behaviour_gpu, labels_gpu, eval_batch_size=256, threshold=0.5, return_probs=False):
    model.eval()                                                                                                                        # Set model to evaluation mode
    device = behaviour_gpu.device                                                                                                            # Get the device of the Behaviour tensor to ensure that inference is run on the same device
    use_cuda = device.type == "cuda"                                                                                                    # Determine if CUDA is being used based on the device type for potential optimizations during inference
    n = behaviour_gpu.shape[0]                                                                                                               # Get the number of samples from the shape of the Behaviour tensor to determine how many samples will be evaluated during inference
    
    # Definition of lists to accumulate predictions and probabilities for the entire dataset during inference
    all_preds = []
    all_probs = []
    
    # Inference loop: Process the Behaviour matrices in batches to manage GPU memory usage and accumulate predicted probabilities and binary predictions for the positive class based on the specified threshold
    with torch.no_grad():
        for i in range(0, n, eval_batch_size):
            batch = behaviour_gpu[i:i + eval_batch_size]                                                                                     # Select a batch of Behaviour matrices for inference based on the current index and the specified evaluation batch size
            
            # Forward pass with Automatic Mixed Precision for potential performance improvement on GPUs
            with torch.amp.autocast(device_type=device.type, enabled=use_cuda):
                logits = model.forward_classifier(batch)
            
            # Compute probabilities using softmax and accumulate the probability of the positive class (index 1) and the binary predictions based on the specified threshold for the entire dataset
            probs = torch.softmax(logits.float(), dim=1)
            all_probs.append(probs[:, 1])
            all_preds.append((probs[:, 1] >= threshold).long())
    
    # Concatenate on GPU, then single transfer to CPU for sklearn metrics
    all_probs_np = torch.cat(all_probs).cpu().numpy()
    all_preds_np = torch.cat(all_preds).cpu().numpy()
    all_targets_np = labels_gpu.cpu().numpy()
    
    # Compute metrics using sklearn based on the true labels and predicted probabilities and binary predictions for the positive class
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


# Evaluates a large set of flows without ever materialising the full Behaviour tensor
# Flows are processed in chunks of `batch_size`: Behaviour matrices are computed, moved to GPU, inference is run, then memory is freed before the next chunk
# This avoids OOM when evaluating hundreds-of-thousands of flows.
def evaluate_flows_batched(model, flows, labels, normalization_stats, label="batched", batch_size=5000, threshold=0.5, return_probs=False):
    device = next(model.parameters()).device                                                                                            # Get the device used for the training
    use_cuda = device.type == "cuda"                                                                                                    # Select cuda if used in the training phase

    n = len(flows)                                                                                                                      # Number of flows to be considered
    
    # Arrays to hold predictions and probabilities
    all_preds = []
    all_probs = []

    print(f"  Batched evaluation of {n} flows ({label}), chunk_size={batch_size}")

    # Cycle all the flows per batch size
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)                                                                                                # Obtain the end of the batch (Minimum between the batch size with respect to the beginning and the entire length for the last one)
        chunk_flows  = flows[start:end]                                                                                                 # Obtainement of the flows that compose the considered chunk
        chunk_normalized = precompute_normalized_flows(chunk_flows, normalization_stats, label=f"{label} [{start+1}-{end}]")            # Computations of the normalized flows for the batch
        chunk_normalized = chunk_normalized.to(device)                                                                                   # Normalized flows sent to the device used for training

        model.eval()                                                                                                                    # Model setted to evaluation mode
        with torch.no_grad():                                                                                                           # torch.no_grad() because in inference mode and there is no need to compute gradients
            for i in range(0, len(chunk_flows), 256):                                                                                   # Cycle the flows of the batch per 256 samples to avoid OOM during inference
                batch = chunk_normalized[i:i + 256]                                                                                     # Creation of the batch of normalized flows for inference
                with torch.amp.autocast(device_type=device.type, enabled=use_cuda):                                                     # torch.amp.autocast for potential performance improvement on GPUs during inference
                    logits = model.forward_classifier(batch)                                                                            # Forward pass through the classifier head of the model to obtain the output logits for the current batch of normalized flows
                probs = torch.softmax(logits.float(), dim=1)                                                                            # Probabilities computation using softmax based on the output logits from the model for the current batch of normalized flows
                all_probs.append(probs[:, 1].cpu())                                                                                     # Accumulation of the probabilities for the positive class (index 1) for the entire dataset by appending them to the all_probs list and moving them to CPU
                all_preds.append((probs[:, 1].cpu() >= threshold).long())                                                               # Accumulation of the binary predictions for the positive class based on the specified threshold for the entire dataset by appending them to the all_preds list and moving them to CPU

        # Free GPU memory before next chunk
        del chunk_normalized
        if use_cuda:
            torch.cuda.empty_cache()

    # Concatenation of all predictions, probabilities, and labels into single numpy arrays for metric computation using sklearn
    all_probs_np  = torch.cat(all_probs).numpy()
    all_preds_np  = torch.cat(all_preds).numpy()
    all_labels_np = np.array(labels)

    f1 = f1_score(all_labels_np, all_preds_np, zero_division=0)                                                                         # Calculation of the F1 score based on the true labels and binary predictions for the positive class using sklearn's f1_score function, with zero_division=0 to handle cases where there are no positive predictions
    recall = recall_score(all_labels_np, all_preds_np, zero_division=0)                                                                 # Calculation of the recall score based on the true labels and binary predictions for the positive class using sklearn's recall_score function, with zero_division=0 to handle cases where there are no positive predictions
    # Computation of the AUC score based on the true labels and predicted probabilities for the positive class using sklearn's roc_auc_score function, with error handling to return 0.0 if there is a ValueError or if the computed AUC is NaN
    try:
        auc = roc_auc_score(all_labels_np, all_probs_np)
        if np.isnan(auc):
            auc = 0.0
    except ValueError:
        auc = 0.0

    print(f"Evaluation Results:\nF1: {f1:.4f}\nRecall: {recall:.4f}\nAUC: {auc:.4f}")

    # Print confusion matrix
    tn, fp, fn, tp = confusion_matrix(all_labels_np, all_preds_np, labels=[0, 1]).ravel()
    print(f"Confusion Matrix:\nTN: {tn} | FP: {fp}\nFN: {fn} | TP: {tp}")

    if return_probs:
        return f1, recall, auc, all_probs_np
    return f1, recall, auc


# %% [markdown]
# ### Plot generation utilities
# Mirrors run_phase4_plots_sensitivity.py: distribution plots and confusion matrices
# for the Phase 4 robustness evaluation, saved under GRAPHS_DIR.

# %%
def plot_confusion_matrix(labels_np, probs_np, threshold, scenario_name):
    """Generate and save the confusion matrix based on the calibrated threshold."""
    preds = (np.array(probs_np) >= threshold).astype(int)
    labels = np.array(labels_np)

    cm = confusion_matrix(labels, preds, labels=[0, 1])

    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Benign (Pred)', 'Malicious (Pred)'],
                yticklabels=['Benign (True)', 'Malicious (True)'],
                annot_kws={"size": 14})

    plt.title(f'Confusion Matrix - {scenario_name}\n(Threshold: {threshold:.4f})', fontsize=14, fontweight='bold')
    plt.ylabel('True Class (Ground Truth)', fontsize=12)
    plt.xlabel('Model Predicted Class', fontsize=12)
    plt.tight_layout()

    output_filename = f"confusion_matrix_{scenario_name}.png"
    plt.savefig(os.path.join(GRAPHS_DIR, "ConfusionMatrices", output_filename), dpi=300)
    plt.close()
    print(f"  [+] Confusion Matrix saved: {output_filename}")


def plot_pr_curve(labels_np, probs_np, best_threshold, best_precision, best_recall, output_filename="pr_curve_calibration_SD.png"):
    """Generates and saves the Precision-Recall curve."""
    precision, recall, thresholds = precision_recall_curve(labels_np, probs_np)

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='navy', lw=2, label='PR Curve')
    plt.plot(best_recall, best_precision, marker='o', markersize=8, color='red',
                           label=f'Selected Threshold ({best_threshold:.3f})\nPrecision: {best_precision:.3f}, Recall: {best_recall:.3f}')

    plt.title('Precision-Recall Curve (Calibration)', fontsize=14, fontweight='bold')
    plt.xlabel('Recall (True Positive Rate)', fontsize=12)
    plt.ylabel('Precision (Positive Predictive Value)', fontsize=12)
    plt.legend(loc='lower left')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPHS_DIR, output_filename), dpi=300)
    plt.close()
    print(f"  [+] Plot saved: {output_filename}")


def plot_scenario_distributions(probs, labels, threshold, scenario_name):
    """Generates 3 plots to analyze the probability distribution of a scenario."""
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
    output_filename = f"distribution_{scenario_name}.png"
    plt.savefig(os.path.join(GRAPHS_DIR, "Distributions", output_filename), dpi=300)
    plt.close()
    print(f"  [+] Plot saved: {output_filename}")


# Robustness evaluation with obfuscation strategies
# Evaluates robustness by applying obfuscation strategies to the TEST set
# Replicates the experiments in Section VI-E of the paper
# 
# CRITICAL: Obfuscation strategies are applied ONLY to malicious traffic at the RAW FLOW level BEFORE normalization. Benign traffic retains original features.
# 
# Pipeline per strategy:
#  1. Apply obfuscation to raw malicious flows (CPU)
#  2. Normalize the obfuscated flows (CPU, parallelized)
#  3. Move to GPU and evaluate
# 
# Args:
#  - model: Trained ARTSModel
#  - flows: List of raw traffic flows
#  - labels: List of labels (0=benign, 1=malicious)
#  - normalization_stats: Mean/std statistics used to normalize raw flows
#  - benign_pool: Pool of benign packet sequences for IBP strategy
#  - handshake_pool: Pool of legitimate handshake profiles for the handshake-padding strategy
#  - threshold: Probability threshold for positive-class prediction (default 0.5)
#  - graph_dir: If not None, distribution plots and confusion matrices are generated for every
#               strategy (mirroring run_phase4_plots_sensitivity.py)
def complete_test(model, flows, labels, normalization_stats, benign_pool=None, handshake_pool=None, threshold=0.5, graph_dir=None):
    device = next(model.parameters()).device                                                                                            # Get the device used for the training
    use_cuda = device.type == "cuda"                                                                                                    # Select cuda if used in the training phase
    
    labels_gpu = torch.tensor(labels, dtype=torch.long, device=device)                                                                  # Move labels to GPU for evaluation

    strategy_results = {}                                                                                                               # Per-strategy metrics (F1, recall, AUC) collected for persistence into the results pickle

    # Helper function to apply obfuscation, build normalized flows, and evaluate for a given strategy
    def _obfuscate_and_eval(strategy_name, obfuscate_fn):
        obfuscated_flows = []                                                                                                           # List of the obfuscated flows that needs to be evaluated for the current obfuscation strategy

        # --- Obfuscation rule ---
        #  - For each flow passed to the function, if it is a malcious one (label == 1) it is applyed the obfuscation strategy, otherwise it is left unchanged
        #  - So only malicious flows are obfuscated, while benign flows are left unchanged to retain their original features and characteristics for evaluation
        for i, flow in enumerate(flows):
            if labels[i] == 1:  # Only obfuscate malicious traffic
                obfuscated_flows.append(obfuscate_fn(flow))
            else:
                obfuscated_flows.append(flow)
        # --- ---
        normalized = precompute_normalized_flows(obfuscated_flows, normalization_stats, label=f"test-{strategy_name}")                  # Computations of the normalized flows for the obfuscated flows of the batch
        normalized_gpu = normalized.to(device)                                                                                          # The computed normalized flows are sent to the device used for training
        f1, recall, auc, probs_np = evaluate_behaviour_matrices(model, normalized_gpu, labels_gpu, threshold=threshold, return_probs=True)  # Evaluation of the model on the normalized flows computing F1 score, recall, and AUC based on the true labels and predicted probabilities for the positive class
        strategy_results[strategy_name] = {'f1': float(f1), 'recall': float(recall), 'auc': float(auc)}                                # Persistence of the current strategy metrics for the results pickle
        if graph_dir is not None:                                                                                                       # Generation of the distribution and confusion matrix plots for the current strategy
            labels_np = np.array(labels)
            plot_scenario_distributions(probs_np, labels_np, threshold, strategy_name)
            plot_confusion_matrix(labels_np, probs_np, threshold, strategy_name)
        # Cleaning of the memory
        del normalized, normalized_gpu
        if use_cuda:
            torch.cuda.empty_cache()


    # --- Test phase ------------------------------------------------------------------------
    # For each test:
    #  1. Are computed the normalized flows for the considered flows (obfuscated or not depending on the test)
    #  2. The computed normalized flows are sent to the device used for training
    #  3. The evaluation is run on the normalized flows by computing F1 score, recall, and AUC based on the true labels and predicted probabilities for the positive class
    #  4. GPU memory is freed before the next test to avoid OOM issues when evaluating multiple obfuscation strategies sequentially on large datasets
    
    # 1. Test on clean data
    print("1. Standard Test (No Obfuscation):")
    normalized_clean = precompute_normalized_flows(flows, normalization_stats, label="test-clean")
    normalized_clean_gpu = normalized_clean.to(device)
    f1, recall, auc, clean_probs_np = evaluate_behaviour_matrices(model, normalized_clean_gpu, labels_gpu, threshold=threshold, return_probs=True)  # Evaluation of the model on the clean flows computing F1 score, recall, and AUC based on the true labels and predicted probabilities for the positive class
    strategy_results['Clean'] = {'f1': float(f1), 'recall': float(recall), 'auc': float(auc)}                                            # Persistence of the clean strategy metrics for the results pickle
    if graph_dir is not None:
        clean_labels_np = np.array(labels)
        plot_scenario_distributions(clean_probs_np, clean_labels_np, threshold, "Clean")
        plot_confusion_matrix(clean_labels_np, clean_probs_np, threshold, "Clean")
    del normalized_clean, normalized_clean_gpu
    
    # 2. Test with dummy packets (IDP) — flow-level obfuscation
    print("2. Test with IDP (Dummy Packets, q=0.3):")
    _obfuscate_and_eval("IDP_Dummy", lambda f: obfuscate_flow_idp(f, q=0.3))

    # 3. Test with Packet Rate Alteration (APR) — flow-level obfuscation
    print("3. Test with APR (Altered Packet Rate):")
    _obfuscate_and_eval("APR_Delay", obfuscate_flow_apr)

    # 4. Test with Inserting Noise into each Packet (INP) — flow-level obfuscation
    print("4. Test with INP (Noise Injection, p=0.5):")
    _obfuscate_and_eval("INP_Noise", lambda f: obfuscate_flow_inp(f, p=0.5))

    # 5. Test inserting benign packets (IBP) — flow-level obfuscation
    print("5. Test with IBP (Inserting Benign Packets, p=0.3):")
    if benign_pool:
        _obfuscate_and_eval("IBP_Benign", lambda f: obfuscate_flow_ibp(f, benign_pool, p_b=0.3))
    else:
        print("  SKIPPED: No benign pool provided for IBP strategy")

    # 6. Targeted Handshake Padding
    print("6. Test with Targeted Handshake Padding (Simulating fake cert size):")
    if handshake_pool:
        _obfuscate_and_eval("Handshake_Morphing", lambda f: obfuscate_flow_handshake_padding(f, handshake_pool))
    else:
        print("  SKIPPED: No handshake pool provided for targeted handshake padding")

    # ---------------------------------------------------------------------------------------
    
    # Cleanup
    del labels_gpu
    if use_cuda:
        torch.cuda.empty_cache()

    return strategy_results                                                                                                            # Return of the per-strategy metrics for persistence into the results pickle

# %% [markdown]
# # Main Execution Pipeline (4 Phases)
# 
# **Phase 1: Normalization Statistics Building**
# - Extracts mean/std from background traffic (all benign datasets combined)
# - Applies log-transformation for heavy-tail packet length/IAT distributions
# - Z-score normalization across all flows
# - Saves checkpoint for resumption
# 
# **Phase 2: Contrastive Pre-training**
# - Input: ~2500 malicious (DoH + MetaSploit) + ~10000 benign (4:1 ratio)
# - Architecture: DynamicBehaviourGenerator + Encoder + Projection head
# - Loss: NT-Xent (Contrastive) loss with temperature=0.55
# - Features: synchronous per-epoch recomputation of original+augmented views
# - Output: Pre-trained encoder weights frozen for Phase 3
# 
# **Phase 3: Few-Shot Fine-tuning (100 Repetitions)**
# - Input: N-shot per malicious class + 200 benign samples ("asymmetric" few-shot)
# - Training: Only MLP encoder (0.1x lr) + classifier head (1x lr) unfrozen
# - Loss: Focal Loss for class imbalance handling
# - Per-repetition: Support/query split, train, evaluate on query set
# - Saves progress after each rep for resumption on interruption
# 
# **Phase 4: Robustness & Zero-Day Evaluation**
# - 6 obfuscation strategies on the dedicated never-seen test pool (10,000 benign + 2,000 malicious)
# - The standard (no-obfuscation) scenario provides the zero-day generalisation evaluation
# - Threshold calibration: PR-curve based (target precision 0.95+)
# - All results saved with detailed statistics

# %%
# Helper method to obtain a pool of benign packet sequences from the background traffic for use in the IBP obfuscation strategy
# Constructs a pool of benign packet sequences for the IBP strategy
# 
# Args:
#  - background_traffic: List of flows (each flow is a list of packet dictionaries)
#  - num_samples: Number of benign sequences to extract for the pool
def build_benign_pool(background_traffic, num_samples=100):
    benign_pool = []
    
    # Randomly sample flows from background traffic
    # np.random.choice cannot handle ragged lists; use random.sample instead
    sampled_flows = random.sample(background_traffic, k=min(num_samples, len(background_traffic)))
    
    for flow in sampled_flows:
        # Extract a sequence of packets (could be the entire flow or a random fragment)
        if len(flow) > 0:
            start_idx = np.random.randint(0, max(1, len(flow) - 10)) # Pick a start that leaves room for up to 10 packets
            end_idx = min(len(flow), start_idx + 10) # Sample up to 10 packets
            benign_pool.append(flow[start_idx:end_idx])
    
    return benign_pool

def build_benign_handshake_pool(benign_flows, handshake_limit=8):
    """
    Extract exact packet length sequences from first 'handshake_limit' packets
    of legitimate traffic flows. Creates a catalog of legitimate certificate sizes for morphing.
    """
    pool = []
    for flow in benign_flows:
        if len(flow) >= handshake_limit:
            # Save handshake profile: list of packet lengths for traffic morphing
            profile = [pkt['length'] for pkt in flow[:handshake_limit]]
            pool.append(profile)
    return pool

# Main execution entry point
if __name__ == "__main__":
    # Check if data is loaded
    if not background_traffic or not pretrain_traffic or not labeled_flows or not labels:
        print("ERROR: Data not loaded! Please run the dataset loading cell first")
        exit(1)
    
    print(f"{'='*60}")
    print("Starting ARTS Training Pipeline (4-Phase)")
    print(f"{'='*60}\n")

    # --- Specification of folders and other parameters for model saving, checkpoints, and results ---
    model_dir = "TrainedModel"
    checkpoint_dir = f"{model_dir}/checkpoints"
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)

    # Plot generation folders (Phase 4 robustness graphs)
    if ENABLE_PLOTS:
        os.makedirs(os.path.join(GRAPHS_DIR, "ConfusionMatrices"), exist_ok=True)
        os.makedirs(os.path.join(GRAPHS_DIR, "Distributions"), exist_ok=True)
        print(f"[*] Plot generation enabled. Graphs will be saved to: {GRAPHS_DIR}")

    model_save_path = f"{model_dir}/ARTS_finetuned_best.pth"
    pretrained_save_path = f"{model_dir}/ARTS_pretrained.pth"
    dict_save_path = f"{model_dir}/ARTS_dictionary.pkl"
    results_save_path = f"{model_dir}/ARTS_results.pkl"
    fewshot_progress_path = f"{model_dir}/fewshot_progress.pkl"
    pretrain_ckpt_path = f"{checkpoint_dir}/pretraining_latest.pt"

    os.environ.setdefault("ARTS_PRETRAIN_CHECKPOINT", pretrain_ckpt_path)
    # ------------------------------------------------------------------------------------------------
    
    # --- GPU informations logging ---
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("WARNING: No GPU detected, running on CPU")
    # --------------------------------
    
    # ===================================================================
    # Phase 1: Build normalization statistics from ALL background traffic
    # ===================================================================
    print(f"{'='*60}")
    print("Phase 1: Building normalization statistics")
    print(f"  Background traffic: {len(background_traffic)} flows")
    print(f"{'='*60}")
    # If a checkpoint exists for the normalization statistics, load it to save time
    if os.path.exists(dict_save_path):
        print(f"Normalization checkpoint found, loading: {dict_save_path}")
        with open(dict_save_path, 'rb') as f:
            normalization_stats = pickle.load(f)                                                                                                    # Load the pre-computed normalization statistics from the checkpoint file to save time on recomputation in future runs
    # Otherwise build the normalization statistics from the background traffic and save a checkpoint for future runs
    else:
        normalization_stats = build_normalization_stats(background_traffic)                                                                         # Build normalization statistics from the background traffic
        with open(dict_save_path, 'wb') as f:
            pickle.dump(normalization_stats, f)                                                                                                     # Save the normalization statistics to a checkpoint file for future runs
        print(f"Normalization statistics checkpoint saved: {dict_save_path}")

    print("Building benign handshake profile pool for Traffic Morphing...")
    worker_handshake_pool = build_benign_handshake_pool(background_traffic, handshake_limit=8)
    print(f"  Created {len(worker_handshake_pool)} legitimate handshake profiles for C2-aware augmentation")

    print("Building benign packet donor pool for intelligent insertion...")
    worker_benign_pool = build_benign_pool(background_traffic, num_samples=100)
    print(f"  Created {len(worker_benign_pool)} benign donor flows for IBP obfuscation strategy")
    # ===================================================================

    # ===================================================================
    # Phase 2: Contrastive Pre-training
    # ===================================================================
    print(f"{'='*60}")
    print("Phase 2: Contrastive Pre-training")
    print(f"  Pre-training set: {len(pretrain_traffic)} flows")
    print(f"{'='*60}")

    print(f"Phase 2b: Running contrastive pre-training")
    # If a checkpoint exists for the pre-trained model, load it to save time
    if os.path.exists(pretrained_save_path):
        print(f"Pre-trained model checkpoint found, loading: {pretrained_save_path}")
        pretrained_model = ARTSModel()                                                                                                     # Initialize a new instance of the ARTSModel architecture to load the pre-trained weights into it
        pretrained_model.load_state_dict(torch.load(pretrained_save_path, map_location='cpu'))                                                      # Load the pre-trained model weights from the checkpoint file into the initialized ARTSModel instance, mapping the weights to CPU to ensure compatibility regardless of the device used for training
    # Otherwise run the contrastive pre-training from scratch and save a checkpoint for future runs
    else:
        print(f"Phase 2a: Running recycled pre-training over the remaining pre-training pools")
        pretrained_model = run_contrastive_pretraining_with_recycling(
            pretrain_benign_traffic,
            pretrain_malicious_traffic,
            normalization_stats,
            epochs=500,
            batch_size=256,
        )
        torch.save(pretrained_model.state_dict(), pretrained_save_path)                                                                             # Save the state dictionary of the pre-trained model to a checkpoint file for future runs
        print(f"Pre-trained encoder checkpoint saved: {pretrained_save_path}")

    # Cleanup GPU memory after pre-training phase before starting few-shot fine-tuning
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ===================================================================
    # Phase 3: Few-Shot Fine-tuning with New Attacks
    # ===================================================================
    print(f"{'='*60}")
    print("Phase 3: Few-Shot Fine-tuning (Asymmetric)")
    print(f"{'='*60}")
    print(f"Phase 3a: Pre-computing normalized flows for labeled data")

    labeled_flows_normalized = precompute_normalized_flows(labeled_flows, normalization_stats, label="labeled")                                   # Pre-compute normalized flows for the labeled data
    
    # 100-repetition few-shot evaluation
    # Paper Section VI-C: "each experiment is repeated 100 times and the average is taken"
    print(f"Phase 3b: {N_REPETITIONS}-repetition few-shot evaluation (N={N_SHOT})")
    print(f"  Labeled pool: {len(labeled_flows)} flows (benign={labels.count(0)}, malicious={labels.count(1)})")
    print(f"  Support set: N={N_SHOT} per malicious source ({n_malicious_support_total} malicious total) + "
          f"disaligned benign target ({n_benign_support_total}), Query set: rest\n")
    
    # Definition of lists and variables to track metrics across repetitions, best model state, and progress for potential resumption in case of interruptions during the few-shot fine-tuning phase
    all_f1, all_recall, all_auc = [], [], []
    best_f1 = -1.0
    best_model_state = None
    best_rep_idx = -1
    start_rep = 0

    # If a checkpoint exists for the few-shot progress, load it to resume from the last completed repetition and save time by avoiding re-running completed repetitions in case of interruptions
    if os.path.exists(fewshot_progress_path):
        with open(fewshot_progress_path, 'rb') as f:
            progress = pickle.load(f)
        all_f1 = progress.get('f1_scores', [])
        all_recall = progress.get('recall_scores', [])
        all_auc = progress.get('auc_scores', [])
        best_f1 = progress.get('best_f1', -1.0)
        best_model_state = progress.get('best_model_state')
        best_rep_idx = progress.get('best_rep_idx', -1)
        start_rep = len(all_f1)
        if start_rep > 0:
            print(f"Resuming few-shot repetitions from rep {start_rep + 1}/{N_REPETITIONS}")
    

    pretrained_weights = pretrained_model.state_dict()                                                                                              # Get the state dictionary of the pre-trained model to use as a starting point for each repetition of few-shot fine-tuning, ensuring that the encoder weights are consistent across repetitions while allowing the classifier head to be retrained for each support set

    for rep in range(start_rep, N_REPETITIONS):                                                                                                     # Cycle through all the repetitions
        # Each repetition uses a different random seed for reproducible N-shot selection
        np.random.seed(rep)
        random.seed(rep)
        torch.manual_seed(rep)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(rep)
        
        # Split labeled data by indices (efficient: just index into pre-computed Behaviour tensor)
        support_idx, query_idx = get_n_shot_indices(
            fewshot_sampling_labels,
            n=N_SHOT,
            benign_target=FEWSHOT_SUPPORT_BENIGN_TARGET,
        )
        
        # Definition of support and query sets for the current repetition based on the obtained indices, with support flows and labels prepared for fine-tuning and query flows and labels moved to GPU for evaluation
        support_flows_rep = [labeled_flows[i] for i in support_idx]
        support_labels_rep = [labels[i] for i in support_idx]
        query_flows_gpu = labeled_flows_normalized[query_idx].to(DEVICE)
        query_labels_gpu = torch.tensor([labels[i] for i in query_idx], dtype=torch.long, device=DEVICE)
        
        # Deep copy of pre-trained model: encoder MLP re-adapted with reduced lr, classifier retrained
        model_copy = ARTSModel().to(DEVICE)
        model_copy.load_state_dict(pretrained_weights)
        
        # Suppress verbose per-epoch output during repetitions
        with contextlib.redirect_stdout(io.StringIO()):
            finetuned = run_supervised_finetuning(
                model_copy, support_flows_rep, support_labels_rep, normalization_stats,
                epochs=500, batch_size=min(32, len(support_idx)),
                precomputed_flows=labeled_flows_normalized[support_idx]
            )
            f1, recall, auc,  = evaluate_behaviour_matrices(finetuned, query_flows_gpu, query_labels_gpu)
        
        # Track metrics for the current repetition and save progress after each repetition to allow resumption in case of interruptions
        all_f1.append(f1)
        all_recall.append(recall)
        all_auc.append(auc)
        
        # Track best model state based on F1 score with a model state deep copy to ensure that it is not affected by subsequent fine-tuning repetitions
        if f1 > best_f1:
            best_f1 = f1
            best_model_state = {k: v.detach().cpu().clone() for k, v in finetuned.state_dict().items()}
            best_rep_idx = rep

        # Save progress after each repetition to allow resumption
        progress_payload = {
            'f1_scores': all_f1,
            'recall_scores': all_recall,
            'auc_scores': all_auc,
            'best_f1': best_f1,
            'best_model_state': best_model_state,
            'best_rep_idx': best_rep_idx,
        }
        with open(fewshot_progress_path, 'wb') as f:
            pickle.dump(progress_payload, f)
        
        # Cleanup per-rep GPU memory
        del query_flows_gpu, query_labels_gpu, finetuned, model_copy
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Progress: print every 10 reps + first and last
        if (rep + 1) % 10 == 0 or rep == 0 or rep == N_REPETITIONS - 1:
            print(f"[Rep {rep+1:3d}/{N_REPETITIONS}] "
                  f"F1={f1:.4f}, Recall={recall:.4f}, AUC={auc:.4f} | "
                  f"Running avg: F1={np.mean(all_f1):.4f}±{np.std(all_f1):.4f}")
    
    # Summary statistics
    print(f"{'='*60}")
    print(f"Phase 3 Results over {N_REPETITIONS} repetitions (N={N_SHOT}-shot):")
    print(f"{'='*60}")
    print(f"F1:     {np.mean(all_f1):.4f} ± {np.std(all_f1):.4f}  (best: {max(all_f1):.4f} @ rep {np.argmax(all_f1)+1})")
    print(f"Recall: {np.mean(all_recall):.4f} ± {np.std(all_recall):.4f}  (best: {max(all_recall):.4f})")
    print(f"AUC:    {np.mean(all_auc):.4f} ± {np.std(all_auc):.4f}  (best: {max(all_auc):.4f})")
    
    # ===================================================================
    # Phase 4: Robustness & Zero-Day Testing on the never-seen test pool
    # ===================================================================
    # Tests on data never seen before to verify real generalization capability
    print(f"{'='*60}")
    print("Phase 4: Robustness & Zero-Day Testing on never-seen data")
    print(f"  Using best model from repetition {best_rep_idx + 1} (F1={best_f1:.4f})")
    print(f"{'='*60}\n")

    # Load the best model state from the few-shot fine-tuning phase to use for the robustness evaluation in Phase 4
    if best_model_state is None:
        raise RuntimeError("No best model state available after few-shot phase; cannot continue to Phase 4.")
    best_model = ARTSModel().to(DEVICE)
    best_model.load_state_dict(best_model_state)

    # --- Phase 4a: Standard evaluation on the dedicated never-seen test pool ------------
    print("Phase 4a: Robustness evaluation (obfuscation strategies)")
    np.random.seed(0)                                                                                                                               # Fixed seed for reproducibility of the robustness evaluation, ensuring that the same never-seen test pool is used across different obfuscation strategies for a fair comparison of their impact on model performance

    test_flows = test_benign_from_pool + test_malicious_pool                                                                                        # Definition of the complete never-seen test set composed of the reserved benign test pool and the never-seen malicious test pool, never used in pre-training, few-shot, or scoring during the repetitions
    test_labels = [0] * len(test_benign_from_pool) + [1] * len(test_malicious_pool)                                                                # Definition of the corresponding labels for the never-seen test set with 0 for benign and 1 for malicious
    print(f"  Never-seen test set: {len(test_flows)} flows "
          f"(benign={len(test_benign_from_pool)}, malicious={len(test_malicious_pool)})")

    # Calibration of decision threshold on the few-shot labeled pool
    # Uses Precision-Recall curve to find threshold satisfying target precision (0.95+) with maximum recall
    print("Calibrating decision threshold on Phase 3 labeled pool using PR-curve optimization")
    calib_sams_gpu = labeled_flows_normalized.to(DEVICE)                                                                                            # Move pre-computed normalized flows to GPU for efficient evaluation during threshold calibration
    calib_labels_gpu = torch.tensor(labels, dtype=torch.long, device=DEVICE)                                                                        # Move labels to GPU for efficient evaluation during threshold calibration
    best_model.eval()                                                                                                                               # Best model found setted to evaluation mode for threshold calibration
    calib_probs_list = []                                                                                                                           # List to accumulate predicted probabilities for the positive class during threshold calibration
    # Evaluate in batches to avoid OOM during threshold calibration on the entire few-shot labeled pool
    with torch.no_grad():
        for i in range(0, len(labels), 256):
            b = calib_sams_gpu[i:i + 256]                                                                                                           # Batch of normalized flows for current iteration during threshold calibration
            # Forward pass with Automatic Mixed Precision for potential performance improvement on GPUs during threshold calibration
            with torch.amp.autocast(device_type=DEVICE.type, enabled=USE_CUDA):
                logits = best_model.forward_classifier(b)
            p = torch.softmax(logits.float(), dim=1)[:, 1]                                                                                          # Predicted probabilities for the positive class (index 1) for the current batch during threshold calibration
            calib_probs_list.append(p.cpu())                                                                                                        # Accumulation of predicted probabilities for positive class during threshold calibration by appending them to the calib_probs_list and moving them to CPU
    calib_probs_np = torch.cat(calib_probs_list).numpy()                                                                                            # Concatenation of all positive class predicted probabilities during threshold calibration into a single numpy array for metric computation and threshold selection
    calib_labels_np = np.array(labels)                                                                                                              # Conversion of labels to a numpy array for metric computation and threshold selection during threshold calibration

    # Precision-first calibration is robust under heavy class imbalance
    target_precision = float(os.getenv("ARTS_CALIB_TARGET_PRECISION", "0.95"))                                                            # Target precision for threshold calibration set via environment variable with a default of 0.95 to prioritize high precision in intrusion detection contexts where false positives can be costly and to ensure that the calibrated threshold is selected to achieve at least this level of precision on the few-shot labeled pool
    min_threshold = float(os.getenv("ARTS_CALIB_MIN_THRESHOLD", "0.5"))                                                                    # Minimum threshold to consider during calibration set via environment variable with a default of 0.5 to ensure that the calibrated threshold is not set too low, which could lead to an excessive number of false positives, while still allowing for calibration to find an optimal threshold that meets the target precision requirement
    # find_best_threshold function evaluates different thresholds to find the one that achieves the target precision on the few-shot labeled pool, returning the calibrated threshold and calibration details such as achieved precision, recall, F1 score, and counts of false positives and false negatives to inform the selection of the decision threshold for subsequent evaluations in Phase 4
    calibrated_threshold, _calib_info = find_best_threshold(
        calib_labels_np,
        calib_probs_np,
        target_precision=target_precision,
        min_threshold=min_threshold,
    )
    # Deletion of calibration tensors and clearing of GPU memory after threshold calibration
    del calib_sams_gpu, calib_labels_gpu
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Logs of the obtained calibrated threshold and calibration details
    print(f"  PR-calibrated threshold: {calibrated_threshold:.4f}")
    print(
        "  Calibration details: "
        f"method={_calib_info['method']}, "
        f"target_precision={_calib_info['target_precision']:.4f}, "
        f"precision={_calib_info['precision']:.4f}, "
        f"recall={_calib_info['recall']:.4f}, "
        f"F1={_calib_info['f1']:.4f}, "
        f"FP={_calib_info['fp']}, FN={_calib_info['fn']}"
    )

    # Threshold calibration plots (mirrors run_phase4_plots_sensitivity.py Phase 4a)
    if ENABLE_PLOTS:
        plot_pr_curve(
            calib_labels_np, calib_probs_np,
            best_threshold=calibrated_threshold,
            best_precision=_calib_info['precision'],
            best_recall=_calib_info['recall']
        )
        plot_confusion_matrix(calib_labels_np, calib_probs_np, calibrated_threshold, "Calibration_Phase3")

    # Build benign pool for IBP obfuscation strategy
    benign_pool = build_benign_pool(background_traffic, num_samples=100)

    wild_test_summary = complete_test(                                                                                                 # Robustness evaluation with obfuscation strategies on the never-seen test set using best model from few-shot fine-tuning phase with calibrated threshold for positive-class prediction and a benign pool for the IBP obfuscation strategy. The standard (no-obfuscation) scenario provides the zero-day generalisation evaluation on data never seen before. Returns the per-strategy metrics for persistence into the results pickle
        best_model,
        test_flows,
        test_labels,
        normalization_stats,
        benign_pool=benign_pool,
        handshake_pool=worker_handshake_pool,
        threshold=calibrated_threshold,
        graph_dir=GRAPHS_DIR if ENABLE_PLOTS else None,
    )

    # Print of the per-strategy metrics persisted into the results pickle as phase4_wild_test
    print(f"{'='*60}")
    print("Phase 4 per-strategy results (saved into ARTS_results.pkl):")
    print(f"{'='*60}")
    for _name, _metrics in wild_test_summary.items():
        print(f"  {_name:20s}  F1={_metrics['f1']:.4f}  Recall={_metrics['recall']:.4f}  AUC={_metrics['auc']:.4f}")

    # ===================================================================
    # Save trained model, dictionary, and results
    # ===================================================================
    print(f"{'='*60}")
    print("Saving trained model and dictionary")
    print(f"{'='*60}\n")

    torch.save(best_model_state, model_save_path)                                                                                                   # Save the best fine-tuned model to the specified path
    print(f"Best fine-tuned model saved to: {model_save_path}")

    torch.save(pretrained_model.state_dict(), pretrained_save_path)                                                                                 # Save the pre-trained model to the specified path
    print(f"Pre-trained encoder saved to: {pretrained_save_path}")

    # Save the constructed normalization statistics to the specified path
    with open(dict_save_path, 'wb') as f:
        pickle.dump(normalization_stats, f)
    print(f"Normalization statistics saved to: {dict_save_path}")
    
    # Save per-repetition results for later analysis
    results = {
        'n_repetitions': N_REPETITIONS,
        'n_shot': N_SHOT,
        'f1_scores': all_f1,
        'recall_scores': all_recall,
        'auc_scores': all_auc,
        'f1_mean': np.mean(all_f1), 'f1_std': np.std(all_f1),
        'recall_mean': np.mean(all_recall), 'recall_std': np.std(all_recall),
        'auc_mean': np.mean(all_auc), 'auc_std': np.std(all_auc),
        'best_rep': best_rep_idx,
        'phase_config': {
            'background_flows': len(background_traffic),
            'pretrain_flows': len(pretrain_traffic),
            'known_attack_types': list(pretrain_attack_summary.keys()),
            'fewshot_attack_types': ['DoH', 'MetaSploit'],
        },
        'phase4_wild_test': {
            'n_blocks': 1,
            'benign_test_flows': len(test_benign_from_pool),
            'malicious_test_flows': len(test_malicious_pool),
            'threshold': float(calibrated_threshold),
            'per_strategy': wild_test_summary,
        },
    }
    with open(results_save_path, 'wb') as f:
        pickle.dump(results, f)
    print(f"Per-repetition results saved to: {results_save_path}")

    # Cleanup of few-shot progress checkpoint after successful completion of all repetitions and saving of results
    if os.path.exists(fewshot_progress_path):
        os.remove(fewshot_progress_path)
        print(f"Removed resume cache: {fewshot_progress_path}")

    print(f"{'='*60}")
    print("ARTS Training Pipeline Completed")
    print(f"{'='*60}")


