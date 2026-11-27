import os
import pickle
import random
from pathlib import Path

import numpy as np

from sklearn.utils import shuffle
from sklearn.tree import DecisionTreeClassifier as dtc
from sklearn.ensemble import RandomForestClassifier

from arts_obfuscations import (
    HANDSHAKE_LIMIT,
    build_benign_pool,
    build_benign_handshake_pool,
    run_complete_obfuscation_test,
    print_summary_table,
)

# ==============================================================================
# 1. CONFIGURAZIONE E PATH DEGLI SPLIT DI ARTS
# ==============================================================================
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = os.environ.get(
    "ARTS_SPLITS_DIR",
    str(REPO_ROOT / "ARTS" / "Data_zerolabel_mix0.5_ms7_scgmm2_mean"),
)
TRAIN_PKL = os.path.join(DATA_DIR, "Train.pkl")
VAL_PKL = os.path.join(DATA_DIR, "Val.pkl")
TEST_PKL = os.path.join(DATA_DIR, "Test.pkl")

N_PACKETS = 10
PAD_VALUE = -1.0
USE_CBEHAV_TRAIN_NOISE = True
TRAIN_MALICIOUS_KEY = "train_malicious_mixed"  # oppure "train_malicious_full"


# ==============================================================================
# 2. ESTRAZIONE FEATURE E AUGMENTATION DI C-BEHAV
# ==============================================================================
def flows_to_cbehav_features(flows, n_packets=N_PACKETS, pad_value=PAD_VALUE):
    """
    Converte una lista di flussi ARTS nella matrice 2D usata da C-BEHAV:
      [tls_b_0, ..., tls_b_{N-1}, tls_dir_0, ..., tls_dir_{N-1}]
    """
    n_flows = len(flows)
    features = np.full((n_flows, 2 * n_packets), pad_value, dtype=np.float64)

    for i, flow in enumerate(flows):
        limit = min(len(flow), n_packets)
        for j in range(limit):
            features[i, j] = float(flow[j]["length"])
            features[i, n_packets + j] = float(flow[j]["direction"])

    return features


def apply_cbehav_training_augmentation(x_train_half, y_train, n_packets=N_PACKETS):
    """
    Aggiunge rumore noncentral_chisquare(3, 10) - 10 alle prime `n_packets` colonne
    e concatena copia rumorosa + copia pulita.
    """
    error_mask = np.array(x_train_half != PAD_VALUE).astype(int) * np.concatenate(
        (np.ones((x_train_half.shape[0], n_packets)), np.zeros((x_train_half.shape[0], n_packets))),
        axis=1,
    )
    rng = np.random.default_rng(42)
    error_vals = rng.noncentral_chisquare(3, 10, error_mask.shape).astype(int) - 10
    error_to_add = error_mask * error_vals

    x_train_half_err = x_train_half + error_to_add
    x_combined, y_combined = shuffle(
        np.concatenate([x_train_half_err, x_train_half], axis=0),
        np.concatenate([y_train, y_train], axis=0),
        random_state=42,
    )
    return x_combined, y_combined


# ==============================================================================
# 3. MAIN EXECUTION
# ==============================================================================
if __name__ == "__main__":
    print(f"{'=' * 70}")
    print("C-BEHAV Evaluation on ARTS Dataset Splits & 7 Obfuscation Scenarios")
    print(f"  Data dir: {DATA_DIR}")
    print(f"{'=' * 70}")

    with open(TRAIN_PKL, "rb") as f:
        train_data = pickle.load(f)
    with open(TEST_PKL, "rb") as f:
        test_data = pickle.load(f)

    train_benign_flows = train_data["train_benign_pool"]
    train_malicious_flows = train_data[TRAIN_MALICIOUS_KEY]
    test_benign_flows = test_data["test_benign_from_pool"]
    test_malicious_flows = test_data["test_malicious_pool"]

    print(f"\n[+] Loaded Training Split: Benign={len(train_benign_flows)}, Malicious={len(train_malicious_flows)}")
    print(f"[+] Loaded Test Split:     Benign={len(test_benign_flows)}, Malicious={len(test_malicious_flows)}")

    train_flows = list(train_benign_flows) + list(train_malicious_flows)
    y_train = np.array([0] * len(train_benign_flows) + [1] * len(train_malicious_flows), dtype=np.int64)

    x_train_raw = flows_to_cbehav_features(train_flows, n_packets=N_PACKETS)
    x_train_raw, y_train = shuffle(x_train_raw, y_train, random_state=42)

    if USE_CBEHAV_TRAIN_NOISE:
        print("\n[*] Applying C-BEHAV training noise augmentation...")
        x_train_final, y_train_final = apply_cbehav_training_augmentation(x_train_raw, y_train, n_packets=N_PACKETS)
    else:
        x_train_final, y_train_final = x_train_raw, y_train

    print(f"    Final training matrix shape: {x_train_final.shape}")

    print("\n[*] Training C-BEHAV classifiers...")
    clf_dt = dtc(class_weight=None, criterion="entropy", max_depth=16, splitter="best", random_state=42)
    clf_dt.fit(x_train_final, y_train_final)

    clf_rf = RandomForestClassifier(
        random_state=42,
        class_weight="balanced",
        max_depth=20,
        max_features="sqrt",
        n_estimators=70,
        n_jobs=-1,
    )
    clf_rf.fit(x_train_final, y_train_final)

    models = {
        "DecisionTree": clf_dt,
        "RandomForest": clf_rf,
    }

    random.seed(42)
    np.random.seed(42)
    phase4_benign_pool = build_benign_pool(train_benign_flows, num_samples=100)
    phase4_handshake_pool = build_benign_handshake_pool(train_benign_flows, handshake_limit=HANDSHAKE_LIMIT)

    test_flows = list(test_benign_flows) + list(test_malicious_flows)
    test_labels = [0] * len(test_benign_flows) + [1] * len(test_malicious_flows)

    results = run_complete_obfuscation_test(
        models_dict=models,
        test_flows=test_flows,
        test_labels=test_labels,
        benign_pool=phase4_benign_pool,
        handshake_pool=phase4_handshake_pool,
        feature_extractor_fn=lambda flows: flows_to_cbehav_features(flows, n_packets=N_PACKETS),
    )

    print_summary_table(results)

    out_pkl = os.path.join(DATA_DIR, "CBEHAV_obfuscation_results.pkl")
    with open(out_pkl, "wb") as f:
        pickle.dump(results, f)
    print(f"\n[+] Results saved to: {out_pkl}")