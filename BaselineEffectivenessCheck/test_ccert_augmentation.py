import json
import os
import pickle
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

import matplotlib.pyplot as plt
import seaborn as sns

K = 10
HANDSHAKE_LIMIT = 8

# Output directory for C-CERT plots
OUTPUT_DIR = "Graphs/Graph_CCERT"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "ConfusionMatrices"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Distributions"), exist_ok=True)


# --- C-CERT-SPECIFIC FUNCTIONS ---

def extract_doh_features_ccert(flows_list):
    """
    Extract features from DoH flows by translating directions and simulating TLS types
    to make them compatible with C-CERT inference.
    """
    features_list = []
    
    for flow in flows_list:
        if not flow:
            continue
            
        feature_dict = {}
        lengths = []
        directions = []
        types = []
        
        client_pkt_count = 0
        server_pkt_count = 0
        
        for pkt in flow:
            lengths.append(pkt['length'])
            
            # 1. Direction Translation (C-CERT expects Client = 0, Server = 1)
            is_client = (pkt['direction'] == 1)
            normalized_dir = 0 if is_client else 1
            directions.append(normalized_dir)
            
            # 2. Simulate the TLS Content Type (22 for the first packet, 23 for subsequent ones)
            if is_client:
                client_pkt_count += 1
                mocked_type = 22 if client_pkt_count == 1 else 23
            else:
                server_pkt_count += 1
                mocked_type = 22 if server_pkt_count == 1 else 23
                
            types.append(mocked_type)
        
        # Populate the 20 features required for inference
        for i in range(20):
            feature_dict[f'tls_b_{i}'] = lengths[i] if i < len(lengths) else -1
            feature_dict[f'tls_dir_{i}'] = directions[i] if i < len(directions) else -1
            feature_dict[f'tls_tp_{i}'] = types[i] if i < len(types) else -1
        
        features_list.append(feature_dict)
    
    return pd.DataFrame(features_list)


def cert_size_inference_simple_diagram(curr_row_13, row_id=0):
    """
    C-CERT inference algorithm.
    """
    tls_tps = ['tls_tp_'+str(x) for x in range(20)]
    tls_bs = ['tls_b_'+str(x) for x in range(20)]
    tls_dir = ['tls_dir_'+str(x) for x in range(20)]

    tls_dir_values_13 = curr_row_13[tls_dir].values
    tls_b_values_13 = curr_row_13[tls_bs].values
    tls_tp_values_13 = curr_row_13[tls_tps].values
    
    first_cli_appdata = -1
    for i in range(len(tls_dir_values_13)):
        if (tls_dir_values_13[i] == 0) and (tls_tp_values_13[i] == 23):
            first_cli_appdata = i
            break
    if first_cli_appdata == -1:
        return -1
    
    intermediate_records = [a for a, b, c in zip(tls_b_values_13[:first_cli_appdata], 
                                              tls_dir_values_13[:first_cli_appdata],
                                              tls_tp_values_13[:first_cli_appdata]) if (b == 1) and (c == 23)]
    
    if len(intermediate_records) == 0:
        return -1
    
    if len(intermediate_records) == 1:
        guess = intermediate_records[0]-149
    else:
        if intermediate_records[0] > 300:
            guess = sum(intermediate_records)-149+17-len(intermediate_records)*17
        else:
            if 69 in intermediate_records:
                intermediate_records = intermediate_records[:intermediate_records.index(69)]
            elif 53 in intermediate_records:
                intermediate_records = intermediate_records[:intermediate_records.index(53)]
            
            if len(intermediate_records) <= 3:
                guess = max(intermediate_records)-8-17 
            else:
                guess = sum(intermediate_records[1:-1])-8-len(intermediate_records[1:-1])*17
    return guess


# --- SHARED FUNCTIONS AND AUGMENTATION ---

def build_benign_handshake_pool(benign_flows, handshake_limit=8):
    pool = []
    for flow in benign_flows:
        if len(flow) >= handshake_limit:
            pool.append([pkt["length"] for pkt in flow[:handshake_limit]])
    return pool


def simulate_cert_extension_padding(flow, k=20):
    """
    Simulate certificate enlargement (e.g. via TLS Extensions or Padding)
    by inflating server packets during the handshake phase.
    """
    augmented = []
    
    client_app_data_seen = False
    client_pkt_count = 0
    
    for i, pkt in enumerate(flow):
        if i >= k:
            break
            
        pkt_copy = pkt.copy()
        is_client = (pkt_copy['direction'] == 1) # 1 = Client, -1 = Server nei raw data
        
        # C-CERT considers certificate transmission finished when the client
        # sends its first Application Data packet (the second client packet)
        if is_client:
            client_pkt_count += 1
            if client_pkt_count > 1:
                client_app_data_seen = True
                
        # If the packet comes from the Server (-1) and the Client has not sent data yet,
        # we are exactly in the packets C-CERT will use to compute cert_size.
        if not is_client and not client_app_data_seen:
            # Add random padding (e.g. between 1000 and 3000 bytes) to simulate
            # large extensions such as Subject Alternative Names (SANs) or dummy extensions.
            padding_bytes = np.random.uniform(1000, 3000)
            pkt_copy["length"] += padding_bytes
            
        # Keep the dummy-packet logic in the data phase
        # (after the handshake) and jitter to preserve overall robustness
        if client_app_data_seen:
            if np.random.random() < 0.3:
                dummy_type = np.random.choice(["fake_ack", "fake_fragment"])
                if dummy_type == "fake_ack":
                    dummy = {
                        "length": np.random.uniform(40, 100),
                        "direction": pkt_copy["direction"] * -1,
                        "iat": np.random.uniform(0.0001, 0.005),
                    }
                else:
                    dummy = {
                        "length": np.random.uniform(100, 1000),
                        "direction": pkt_copy["direction"],
                        "iat": np.random.uniform(0.01, 0.05),
                    }
                augmented.append(dummy)

            jitter_factor = np.random.uniform(0.5, 1.5)
            pkt_copy["iat"] = pkt_copy["iat"] * jitter_factor
            
        augmented.append(pkt_copy)
        
    return augmented

def augment_malicious_flows(malicious_flows, handshake_pool, seed):
    # Note: handshake_pool is no longer needed for this specific technique,
    # but we keep the function signature unchanged to avoid breaking main()
    random.seed(seed)
    np.random.seed(seed)
    return [simulate_cert_extension_padding(flow, k=K) for flow in malicious_flows]


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_shared_splits(splits_path):
    if not splits_path.exists():
        raise FileNotFoundError(f"Shared split file not found: {splits_path}")
    return load_pickle(splits_path)


def load_model(path):
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    return load_pickle(path)


def build_ccert_dataset(flows, label):
    """
    Build the C-CERT dataset by computing the unique feature 'cert_size_guess_simple'
    and discarding flows where inference fails (-1).
    """
    frame = extract_doh_features_ccert(flows)
    frame["c2"] = label
    frame['cert_size_guess_simple'] = frame.apply(lambda row: cert_size_inference_simple_diagram(row, row.name), axis=1)
    
    # Filter out failed inference results
    valid_frame = frame[frame['cert_size_guess_simple'] != -1].copy()
    dropped = len(frame) - len(valid_frame)
    
    return valid_frame, dropped


def evaluate_predictions(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "benign_recall": tn / max(tn + fp, 1),
        "malicious_recall": tp / max(tp + fn, 1),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def evaluate_model(model, benign_flows, malicious_flows, model_name="Model", scenario_name=None):
    benign_frame, b_drop = build_ccert_dataset(benign_flows, 0)
    malicious_frame, m_drop = build_ccert_dataset(malicious_flows, 1)
    
    if scenario_name:
        print(f"    [{scenario_name}] Flows discarded due to C-CERT inference failure: {b_drop} benign, {m_drop} malicious")

    full_frame = pd.concat([benign_frame, malicious_frame], ignore_index=True)

    if full_frame.empty:
        raise ValueError("No valid flows after C-CERT inference. Cannot evaluate the model.")

    # C-CERT uses a single feature in 2D array format
    x = full_frame[['cert_size_guess_simple']].values.astype(np.float64)
    y = full_frame["c2"].values
    
    probs = model.predict_proba(x)[:, 1]
    y_pred = (probs >= 0.5).astype(int) 
    
    if scenario_name:
        plot_confusion_matrix_ccert(y, probs, 0.5, f"{model_name}_{scenario_name}")
        plot_scenario_distributions_ccert(probs, y, 0.5, f"{model_name}_{scenario_name}")

    return evaluate_predictions(y, y_pred)

def print_metrics(title, metrics):
    print(title)
    print(f"  accuracy: {metrics['accuracy']:.4f}")
    print(f"  f1: {metrics['f1']:.4f}")
    print(f"  recall: {metrics['recall']:.4f}")
    print(f"  benign_recall: {metrics['benign_recall']:.4f}")
    print(f"  malicious_recall: {metrics['malicious_recall']:.4f}")
    print(f"  confusion_matrix: tn={metrics['tn']}, fp={metrics['fp']}, fn={metrics['fn']}, tp={metrics['tp']}")


# --- PLOT ---

def plot_confusion_matrix_ccert(labels_np, probs_np, threshold, scenario_name):
    preds = (np.array(probs_np) >= threshold).astype(int)
    cm = confusion_matrix(labels_np, preds, labels=[0, 1])
    
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges',
                xticklabels=['Benign (Pred)', 'Malicious (Pred)'],
                yticklabels=['Benign (True)', 'Malicious (True)'],
                annot_kws={"size": 14})
    
    plt.title(f'Confusion Matrix - {scenario_name}\n(Threshold: {threshold:.2f})', fontsize=14, fontweight='bold')
    plt.ylabel('True Class', fontsize=12)
    plt.xlabel('Predicted Class', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "ConfusionMatrices", f"cm_{scenario_name}.png"), dpi=300)
    plt.close()

def plot_scenario_distributions_ccert(probs, labels, threshold, scenario_name):
    probs = np.array(probs)
    labels = np.array(labels)
    
    probs_benign = probs[labels == 0]
    probs_malicious = probs[labels == 1]
    
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"Probability Distribution - {scenario_name.upper()}", fontsize=16, fontweight='bold')
    
    axs[0].hist(probs, bins=20, range=(0, 1), color='darkorange', edgecolor='black', alpha=0.8)
    axs[0].axvline(threshold, color='red', linestyle='dashed', linewidth=2)
    axs[0].set_title("1. All Predictions", fontsize=13)
    
    axs[1].hist(probs_benign, bins=20, range=(0, 1), color='mediumseagreen', edgecolor='black', alpha=0.8)
    axs[1].axvline(threshold, color='red', linestyle='dashed', linewidth=2)
    axs[1].set_title("2. Ground Truth: BENIGN", fontsize=13)
    
    axs[2].hist(probs_malicious, bins=20, range=(0, 1), color='indianred', edgecolor='black', alpha=0.8)
    axs[2].axvline(threshold, color='red', linestyle='dashed', linewidth=2)
    axs[2].set_title("3. Ground Truth: MALICIOUS", fontsize=13)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Distributions", f"dist_{scenario_name}.png"), dpi=300)
    plt.close()


# --- MAIN ---

def main():
    # --- PARAMETER CONFIGURATION ---
    script_dir = Path(__file__).resolve().parent
    
    train_splits_path = script_dir / "Data" / "Train.pkl"
    test_splits_path = script_dir / "Data" / "Test.pkl"
    
    # Point to the C-CERT models
    dtc_model_path = script_dir / "TrainedModels" / "C-CERT" / "dtc_model.pkl"
    rf_model_path = script_dir / "TrainedModels" / "C-CERT" / "rf_model.pkl"

    base_seed = 42
    output_path = None 
    # --------------------------------

    train_splits = load_shared_splits(train_splits_path)
    test_splits = load_shared_splits(test_splits_path)

    dtc_model = load_model(dtc_model_path)
    rf_model = load_model(rf_model_path)

    background_traffic = train_splits.get("background_traffic", [])
    test_benign_flows = test_splits.get("test_benign_from_pool", [])
    remaining_do_h = test_splits.get("test_malicious_doh", []) 
    
    handshake_pool = build_benign_handshake_pool(background_traffic, handshake_limit=HANDSHAKE_LIMIT)

    if not test_benign_flows:
        raise RuntimeError("No benign flows found in Test.pkl.")
    if not remaining_do_h:
        raise RuntimeError("No malicious DoH flows found in Test.pkl.")

    print(f"Train and Test loading completed.")
    print(f"Handshake pool profiles for augmentation: {len(handshake_pool)}")
    print(f"Benign test flows: {len(test_benign_flows)}")
    print(f"Malicious DoH test flows: {len(remaining_do_h)}")
    print("")

    print("--- C-CERT Baseline Evaluation ---")
    baseline = {
        "DTC": evaluate_model(dtc_model, test_benign_flows, remaining_do_h, "DTC", "Baseline_Clean"),
        "RF": evaluate_model(rf_model, test_benign_flows, remaining_do_h, "RF", "Baseline_Clean"),
    }

    print("--- C-CERT Augmented Evaluation ---")
    augmented_runs = {"DTC": [], "RF": []}
    augmented_malicious = augment_malicious_flows(remaining_do_h, handshake_pool, seed=base_seed)
    
    augmented_runs["DTC"].append(evaluate_model(dtc_model, test_benign_flows, augmented_malicious, "DTC", f"Augmented"))
    augmented_runs["RF"].append(evaluate_model(rf_model, test_benign_flows, augmented_malicious, "RF", f"Augmented"))

    summary = {"baseline": baseline, "augmented": {"DTC": {}, "RF": {}}}

    print("\nBaseline Results")
    print_metrics("DTC", baseline["DTC"])
    print_metrics("RF", baseline["RF"])
    print("")

    for model_name in ("DTC", "RF"):
        metrics_list = augmented_runs[model_name]
        keys = metrics_list[0].keys()
        averaged = {}
        for key in keys:
            values = [m[key] for m in metrics_list]
            averaged[key] = float(np.mean(values)) if isinstance(values[0], float) else int(round(np.mean(values)))
        summary["augmented"][model_name] = averaged

        print(f"Augmented Results ({model_name})")
        print_metrics(model_name, averaged)
        print("")

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()