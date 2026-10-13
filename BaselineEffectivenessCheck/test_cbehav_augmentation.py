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

JOY_INDICES_TLS = [f"doh_b_{i}" for i in range(10)] + [f"doh_dir_{i}" for i in range(10)]


def extract_doh_features(flows_list):
    features_list = []
    for flow in flows_list:
        feature_dict = {}
        lengths = [pkt["length"] for pkt in flow]
        directions = [pkt["direction"] for pkt in flow]

        for i in range(10):
            feature_dict[f"doh_b_{i}"] = lengths[i] if i < len(lengths) else -1
        for i in range(10):
            feature_dict[f"doh_dir_{i}"] = directions[i] if i < len(directions) else -1

        features_list.append(feature_dict)

    return pd.DataFrame(features_list)


def build_benign_handshake_pool(benign_flows, handshake_limit=8):
    pool = []
    for flow in benign_flows:
        if len(flow) >= handshake_limit:
            pool.append([pkt["length"] for pkt in flow[:handshake_limit]])
    return pool


def c2_aware_augmentation_k20(flow, handshake_pool, k=20, handshake_limit=8):
    augmented = []
    target_profile = random.choice(handshake_pool) if handshake_pool else None

    for i, pkt in enumerate(flow):
        if i >= k:
            break

        pkt_copy = pkt.copy()

        if i < handshake_limit:
            if target_profile and i < len(target_profile):
                target_len = target_profile[i]
                if pkt_copy["length"] < target_len:
                    pkt_copy["length"] = target_len
            else:
                pkt_copy["length"] = min(1500, pkt_copy["length"] + np.random.uniform(0, 1000))

            augmented.append(pkt_copy)
        else:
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


def build_dataset(flows, label):
    frame = extract_doh_features(flows)
    frame["c2"] = label
    return frame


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
    benign_frame = build_dataset(benign_flows, 0)
    malicious_frame = build_dataset(malicious_flows, 1)
    full_frame = pd.concat([benign_frame, malicious_frame], ignore_index=True)

    x = full_frame.loc[:, JOY_INDICES_TLS].values.astype(np.float64)
    y = full_frame["c2"].values
    
    # Use predict_proba to obtain the model confidence score
    # [:, 1] selects the probability of class 1 (malicious)
    probs = model.predict_proba(x)[:, 1]
    
    # The final prediction uses the standard 0.5 threshold for decision trees
    y_pred = (probs >= 0.5).astype(int) 
    
    # If a scenario name was provided, generate the plots
    if scenario_name:
        plot_confusion_matrix_cbehav(y, probs, 0.5, f"{model_name}_{scenario_name}")
        plot_scenario_distributions_cbehav(probs, y, 0.5, f"{model_name}_{scenario_name}")

    return evaluate_predictions(y, y_pred)


def augment_malicious_flows(malicious_flows, handshake_pool, seed):
    random.seed(seed)
    np.random.seed(seed)
    return [c2_aware_augmentation_k20(flow, handshake_pool, k=K, handshake_limit=HANDSHAKE_LIMIT) for flow in malicious_flows]


def print_metrics(title, metrics):
    print(title)
    print(f"  accuracy: {metrics['accuracy']:.4f}")
    print(f"  f1: {metrics['f1']:.4f}")
    print(f"  recall: {metrics['recall']:.4f}")
    print(f"  benign_recall: {metrics['benign_recall']:.4f}")
    print(f"  malicious_recall: {metrics['malicious_recall']:.4f}")
    print(f"  confusion_matrix: tn={metrics['tn']}, fp={metrics['fp']}, fn={metrics['fn']}, tp={metrics['tp']}")

OUTPUT_DIR = "Graphs/Graph_CBEHAV"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "ConfusionMatrices"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Distributions"), exist_ok=True)

def plot_confusion_matrix_cbehav(labels_np, probs_np, threshold, scenario_name):
    preds = (np.array(probs_np) >= threshold).astype(int)
    cm = confusion_matrix(labels_np, preds, labels=[0, 1])
    
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Benign (Pred)', 'Malicious (Pred)'],
                yticklabels=['Benign (True)', 'Malicious (True)'],
                annot_kws={"size": 14})
    
    plt.title(f'Confusion Matrix - {scenario_name}\n(Threshold: {threshold:.2f})', fontsize=14, fontweight='bold')
    plt.ylabel('True Class', fontsize=12)
    plt.xlabel('Predicted Class', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "ConfusionMatrices", f"cm_{scenario_name}.png"), dpi=300)
    plt.close()

def plot_scenario_distributions_cbehav(probs, labels, threshold, scenario_name):
    probs = np.array(probs)
    labels = np.array(labels)
    
    probs_benign = probs[labels == 0]
    probs_malicious = probs[labels == 1]
    
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"Probability Distribution - {scenario_name.upper()}", fontsize=16, fontweight='bold')
    
    axs[0].hist(probs, bins=20, range=(0, 1), color='steelblue', edgecolor='black', alpha=0.8)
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


def main():
    # --- PARAMETER CONFIGURATION ---
    script_dir = Path(__file__).resolve().parent
    
    # Paths to the NEW files
    train_splits_path = script_dir / "Data" / "Train.pkl"
    test_splits_path = script_dir / "Data" / "Test.pkl"
    
    dtc_model_path = script_dir / "TrainedModels" / "C-BEHAV" / "dtc_model.pkl"
    rf_model_path = script_dir / "TrainedModels" / "C-BEHAV" / "rf_model.pkl"

    # Execution parameters
    base_seed = 42
    output_path = None 
    # --------------------------------

    # Load the two separate files
    train_splits = load_shared_splits(train_splits_path)
    test_splits = load_shared_splits(test_splits_path)

    dtc_model = load_model(dtc_model_path)
    rf_model = load_model(rf_model_path)

    # Extract the data (background from train, test from test)
    background_traffic = train_splits.get("background_traffic", [])
    
    test_benign_flows = test_splits.get("test_benign_from_pool", [])
    # Now we load only the DoH test flows, not the remaining 173k
    remaining_do_h = test_splits.get("test_malicious_doh", []) 
    
    handshake_pool = build_benign_handshake_pool(background_traffic, handshake_limit=HANDSHAKE_LIMIT)

    if not test_benign_flows:
        raise RuntimeError("No benign test flows found in Test splits.")
    if not remaining_do_h:
        raise RuntimeError("No malicious DoH test flows found in Test splits.")

    print(f"Loaded Train and Test splits successfully.")
    print(f"Loaded handshake pool profiles: {len(handshake_pool)}")
    print(f"Benign test flows: {len(test_benign_flows)}")
    print(f"Malicious DoH test flows: {len(remaining_do_h)}")
    print("")

    baseline = {
        "DTC": evaluate_model(dtc_model, test_benign_flows, remaining_do_h, "DTC", "Baseline_Clean"),
        "RF": evaluate_model(rf_model, test_benign_flows, remaining_do_h, "RF", "Baseline_Clean"),
    }

    augmented_runs = {"DTC": [], "RF": []}
    augmented_malicious = augment_malicious_flows(remaining_do_h, handshake_pool, seed=base_seed)
    augmented_runs["DTC"].append(evaluate_model(dtc_model, test_benign_flows, augmented_malicious, "DTC", f"Augmented"))
    augmented_runs["RF"].append(evaluate_model(rf_model, test_benign_flows, augmented_malicious, "RF", f"Augmented"))

    summary = {"baseline": baseline, "augmented": {"DTC": {}, "RF": {}}}

    print("Baseline evaluation")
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

        print(f"Augmented evaluation ({model_name})")
        print_metrics(model_name, averaged)
        print("")

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved results to: {output_path}")


if __name__ == "__main__":
    main()