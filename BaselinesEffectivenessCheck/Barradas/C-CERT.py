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
    TLS13_CCS_LEN,
    TLS13_MIN_HS_ENC_LEN,
    TLS13_OVERHEAD,
    find_tls13_handshake_end,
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

PAD_VALUE = -1.0
USE_CCERT_TRAIN_AUG = True
TRAIN_MALICIOUS_KEY = "train_malicious_mixed"  # oppure "train_malicious_full"

# Overhead fisso stimato dei messaggi handshake S2C non-certificato
# (EncryptedExtensions + CertificateVerify ECDSA + Server Finished + header Certificate)
NON_CERT_HS_OVERHEAD = 150.0

# Lista residui empirici (Curl experiments) dall'implementazione originale di C-CERT
DIFF_LIST = np.array([
    -23, -22, -39, 0, 0, 0, 0, 0, -211, 0, 0,
    -22, -40, -26, 0, -26, 0, 0, 0, -207, -211, 0,
    -26, 0, 0, 0, 0, 0, -41, 0, 0, 0, -21,
    -207, 0, -211, -207, 0, -23, 0, -22, -23, 0, 0,
    0, 0, 0, -26, 0, 0, 0, 0, -211, 0, 0,
    -21, 0, -23, -207, 0, 0, -23, 0, 0, 0, -26,
    -21, 0, 0, 0, -25, -22, 0, -26, -22, 0, -25,
    -22, -211, 0, 0, -22, -211, 0, 0, 0, 0, 0,
    0, -211, -207, -207, 0, -207, 0, 0, -26, 0, -25,
    0, -207, 0, 0, 0, 0, -22, 0, -22, 0, 0,
    0, 0, 0, 0, 0, -26, -23, 0, -26, -25, 0,
    0, -26, 0, -26, 0, -467, -21, 0, 0, -26, 0,
    0, -22, 0, 0, 0, 0, 0, 0, 0, 0, -26,
    0, 0, -26, -22, -23, 0, 0, 0, 0, 0, -207,
    -22, 0, -23, 0, -25, 0, 0, -217, -27, 0, 0,
    0, -26, 0, 0, 0, -211, 0, -22, 0, 0, 0,
    0, -26, 0, 0, 0, 0, -25, 0, 0, -26, -26,
    0, -211, -26, 0, -26, 0, -21, -21, -26, 0, 0,
    0, 0, -207, -207, 0, 0, 0, -211, -26, 0, -207,
    0, -26, -26, 0, 0, 0, -26, -25, -25, 0, 0,
    0, 0, 0, -22, 0, 0, -211, 0, 0, 0, -25,
    -26, 0, -26, 0, 0, 0, -25, 0, -26, 0, -27,
    -26, 0, -207, 0, -207, 0, 0, 0, 0, 0, -26,
    0, -207, -25, 0, 0, 0, 0, 0, 0, 0, -207,
    -26, -27, 0, -27, -26, 0, -23, 0, 0, -27, -207,
    0, -27, 0, 0, 0, 0, -211, -26, -23, 0, 0,
    0, -22, 0, -23, 0, -211, -26, 0, -211, 0, 0,
    -211, -211, -26, -26, 0, -25, -211, -26, -22, 0, 0,
    -207, -22, 0, 0, 0, -26, 0, -207, -27, 0, 0,
    0, 0, 0, -26, -22, -207, 0, 0, -23, -211, -26,
    0, -25, 0, -26, -211, 0, -211, -27, 0, 0, 0,
    0, -22, -26, -26, 0, 0, 0, 0, 0, 0, -207,
    -207, -26, 0, -211, -25, -25, 0, 0, -211, 0, 0,
    0, 0, -207, -27, -27, 0, -25, 0, 0, -207, 0,
    -26, 0, -211, 0, -27, 0, 0, -25, 0, 0, -26,
    -25, -26, 0, -26, 0, 0, 0, 0, 0, -25, 0,
    -26, 0, -207, -26, 0, 0, 0, 0, -26, 0, 0,
    0, -26, -211, 0, -25, 0, -211, -211, -207, 0, -211,
    -26, 0, -22, 0, 0, -27, -207, -21, -26, -25, 0,
    -26, 0, 0, -26, -26, -27, -211, 0, 0, -27, 0,
    0, 0, 0, 0, 0, 0, -27, -27, 0, -25, 0,
    0, 0, -26, -27, -26, 0, 0, 0, 0, 0, 0,
    -207, -23, -25, 0, 0, -211, -25, 0, -211, 0, 0,
    0, -26, 0, -22, 0, -26, 0, 0, -211, -26, -26,
    -26, 0, -25, 0, 0, -26,
], dtype=np.float64)


# ==============================================================================
# 2. ESTRAZIONE FEATURE E AUGMENTATION DI C-CERT
# ==============================================================================
def estimate_tls13_cert_size(flow, pad_value=PAD_VALUE):
    """
    Stima la lunghezza della catena di certificati TLS 1.3 (equivalente a `cert_size_guess_simple`):
    somma i payload netti (length - 17) dei record S2C cifrati nel flight di handshake
    dopo ServerHello e sottrae l'overhead stimato dei messaggi non-certificato.
    """
    if not flow or len(flow) < 3:
        return pad_value

    hs_end = find_tls13_handshake_end(flow, fallback_limit=HANDSHAKE_LIMIT)
    seen_server_hello = False
    s2c_enc_payloads = []

    for i in range(1, min(hs_end + 1, len(flow))):
        pkt = flow[i]
        if pkt["length"] == TLS13_CCS_LEN:
            continue
        if pkt["direction"] == -1:
            if not seen_server_hello:
                seen_server_hello = True
            elif pkt["length"] >= TLS13_MIN_HS_ENC_LEN:
                s2c_enc_payloads.append(max(0, pkt["length"] - TLS13_OVERHEAD))

    if not s2c_enc_payloads:
        return pad_value

    estimated_cert_len = float(sum(s2c_enc_payloads)) - NON_CERT_HS_OVERHEAD
    return max(0.0, estimated_cert_len)


def flows_to_ccert_features(flows, pad_value=PAD_VALUE):
    """
    Converte una lista di flussi ARTS nella matrice 2D (n_flows, 1) richiesta da C-CERT.
    """
    features = np.full((len(flows), 1), pad_value, dtype=np.float64)
    for i, flow in enumerate(flows):
        features[i, 0] = estimate_tls13_cert_size(flow, pad_value=pad_value)
    return features


def apply_ccert_training_augmentation(x_train, y_train):
    """
    Sottrae un campione casuale di DIFF_LIST ai flussi con certificato valido (!= PAD_VALUE)
    e concatena la versione perturbata con quella originale.
    """
    rng = np.random.default_rng(0)
    x_train_diff = np.copy(x_train)
    valid_mask = x_train_diff[:, 0] != PAD_VALUE
    sampled_diffs = rng.choice(DIFF_LIST, size=int(np.sum(valid_mask)))
    x_train_diff[valid_mask, 0] -= sampled_diffs

    x_combined, y_combined = shuffle(
        np.concatenate([x_train_diff, x_train], axis=0),
        np.concatenate([y_train, y_train], axis=0),
        random_state=42,
    )
    return x_combined, y_combined


# ==============================================================================
# 3. MAIN EXECUTION
# ==============================================================================
if __name__ == "__main__":
    print(f"{'=' * 70}")
    print("C-CERT Evaluation on ARTS Dataset Splits & 7 Obfuscation Scenarios")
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

    x_train_raw = flows_to_ccert_features(train_flows)
    x_train_raw, y_train = shuffle(x_train_raw, y_train, random_state=42)

    if USE_CCERT_TRAIN_AUG:
        print("\n[*] Applying C-CERT training augmentation (DIFF_LIST handshake residual)...")
        x_train_final, y_train_final = apply_ccert_training_augmentation(x_train_raw, y_train)
    else:
        x_train_final, y_train_final = x_train_raw, y_train

    print(f"    Final training matrix shape: {x_train_final.shape}")

    print("\n[*] Training C-CERT classifiers...")
    clf_dt = dtc(random_state=42, class_weight="balanced", criterion="gini", max_depth=1)
    clf_dt.fit(x_train_final, y_train_final)

    clf_rf = RandomForestClassifier(
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
        criterion="entropy",
        max_depth=5,
        n_estimators=40,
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
        feature_extractor_fn=flows_to_ccert_features,
    )

    print_summary_table(results)

    out_pkl = os.path.join(DATA_DIR, "CCERT_obfuscation_results.pkl")
    with open(out_pkl, "wb") as f:
        pickle.dump(results, f)
    print(f"\n[+] Results saved to: {out_pkl}")