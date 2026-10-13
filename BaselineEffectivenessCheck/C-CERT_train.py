# %%
import os
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

from sklearn.utils import shuffle
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score, make_scorer

# Decision tree with cross validation:
from sklearn.tree import DecisionTreeClassifier as dtc
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import StratifiedGroupKFold

pd.set_option('display.max_rows', 50)
pd.set_option('display.max_columns', 500)
pd.set_option('display.width', 1000)

# %% [markdown]
# ### NOISE LIST AND CERTIFICATE INFERENCE (From C-CERT paper)

# %%
# This is the recorded error to replicate tolerances and fingerprinting (e.g., cURL)
diff_list = np.array([ -23,  -22,  -39,    0,    0,    0,    0,    0, -211,    0,    0,
                -22,  -40,  -26,    0,  -26,    0,    0,    0, -207, -211,    0,
                -26,    0,    0,    0,    0,    0,  -41,    0,    0,    0,  -21,
               -207,    0, -211, -207,    0,  -23,    0,  -22,  -23,    0,    0,
                  0,    0,    0,  -26,    0,    0,    0,    0, -211,    0,    0,
                -21,    0,  -23, -207,    0,    0,  -23,    0,    0,    0,  -26,
                -21,    0,    0,    0,  -25,  -22,    0,  -26,  -22,    0,  -25,
                -22, -211,    0,    0,  -22, -211,    0,    0,    0,    0,    0,
                  0, -211, -207, -207,    0, -207,    0,    0,  -26,    0,  -25,
                  0, -207,    0,    0,    0,    0,  -22,    0,  -22,    0,    0,
                  0,    0,    0,    0,    0,  -26,  -23,    0,  -26,  -25,    0,
                  0,  -26,    0,  -26,    0, -467,  -21,    0,    0,  -26,    0,
                  0,  -22,    0,    0,    0,    0,    0,    0,    0,    0,  -26,
                  0,    0,  -26,  -22,  -23,    0,    0,    0,    0,    0, -207,
                -22,    0,  -23,    0,  -25,    0,    0, -217,  -27,    0,    0,
                  0,  -26,    0,    0,    0, -211,    0,  -22,    0,    0,    0,
                  0,  -26,    0,    0,    0,    0,  -25,    0,    0,  -26,  -26,
                  0, -211,  -26,    0,  -26,    0,  -21,  -21,  -26,    0,    0,
                  0,    0, -207, -207,    0,    0,    0, -211,  -26,    0, -207,
                  0,  -26,  -26,    0,    0,    0,  -26,  -25,  -25,    0,    0,
                  0,    0,    0,  -22,    0,    0, -211,    0,    0,    0,  -25,
                -26,    0,  -26,    0,    0,    0,  -25,    0,  -26,    0,  -27,
                -26,    0, -207,    0, -207,    0,    0,    0,    0,    0,  -26,
                  0, -207,  -25,    0,    0,    0,    0,    0,    0,    0, -207,
                -26,  -27,    0,  -27,  -26,    0,  -23,    0,    0,  -27, -207,
                  0,  -27,    0,    0,    0,    0, -211,  -26,  -23,    0,    0,
                  0,  -22,    0,  -23,    0, -211,  -26,    0, -211,    0,    0,
               -211, -211,  -26,  -26,    0,  -25, -211,  -26,  -22,    0,    0,
               -207,  -22,    0,    0,    0,  -26,    0, -207,  -27,    0,    0,
                  0,    0,    0,  -26,  -22, -207,    0,    0,  -23, -211,  -26,
                  0,  -25,    0,  -26, -211,    0, -211,  -27,    0,    0,    0,
                  0,  -22,  -26,  -26,    0,    0,    0,    0,    0,    0, -207,
               -207,  -26,    0, -211,  -25,  -25,    0,    0, -211,    0,    0,
                  0,    0, -207,  -27,  -27,    0,  -25,    0,    0, -207,    0,
                -26,    0, -211,    0,  -27,    0,    0,  -25,    0,    0,  -26,
                -25,  -26,    0,  -26,    0,    0,    0,    0,    0,  -25,    0,
                -26,    0, -207,  -26,    0,    0,    0,    0,  -26,    0,    0,
                  0,  -26, -211,    0,  -25,    0, -211, -211, -207,    0, -211,
                -26,    0,  -22,    0,    0,  -27, -207,  -21,  -26,  -25,    0,
                -26,    0,    0,  -26,  -26,  -27, -211,    0,    0,  -27,    0,
                  0,    0,    0,    0,    0,    0,  -27,  -27,    0,  -25,    0,
                  0,    0,  -26,  -27,  -26,    0,    0,    0,    0,    0,    0,
               -207,  -23,  -25,    0,    0, -211,  -25,    0, -211,    0,    0,
                  0,  -26,    0,  -22,    0,  -26,    0,    0, -211,  -26,  -26,
                -26,    0,  -25,    0,    0,  -26])


def cert_size_inference_simple_diagram(curr_row_13, row_id=0):
    """
    Inference Algorithm from C-CERT tls_paper_funcs.py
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

# %% [markdown]
# ### DATA PREPARATION

def extract_doh_features(flows_list):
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
            
            # 1. Direction Translation:
            # In your pkl: Client = 1, Server = -1
            # C-CERT expects: Client = 0, Server = 1
            is_client = (pkt['direction'] == 1)
            normalized_dir = 0 if is_client else 1
            directions.append(normalized_dir)
            
            # 2. Rigorous TLS Content Type Simulation:
            # C-CERT algorithm desperately looks for type '23' to compute the size.
            # Assign '22' to the first packet of each actor, and '23' to all subsequent ones.
            if is_client:
                client_pkt_count += 1
                mocked_type = 22 if client_pkt_count == 1 else 23
            else:
                server_pkt_count += 1
                mocked_type = 22 if server_pkt_count == 1 else 23
                
            types.append(mocked_type)
        
        # Populate the 20 required features (padded with -1 if the flow is shorter)
        for i in range(20):
            feature_dict[f'tls_b_{i}'] = lengths[i] if i < len(lengths) else -1
            feature_dict[f'tls_dir_{i}'] = directions[i] if i < len(directions) else -1
            feature_dict[f'tls_tp_{i}'] = types[i] if i < len(types) else -1
        
        features_list.append(feature_dict)
    
    return pd.DataFrame(features_list)


def load_pickle_split(filename):
    splits_path = os.path.join(os.path.dirname(__file__), filename)
    if not os.path.exists(splits_path):
        return None
    with open(splits_path, 'rb') as f:
        return pickle.load(f)


def build_flow_frame(flows_list, label, source_name, file_offset=0):
    frame = extract_doh_features(flows_list)
    frame['source'] = source_name
    frame['c2'] = label
    frame['file'] = np.arange(len(frame)) + file_offset
    return frame

# %%
print("Loading data...")
train_splits = load_pickle_split('Data/Train.pkl')
test_splits = load_pickle_split('Data/Test.pkl')

benign_flows = train_splits.get('training_benign_flows', [])

pretrain_malicious = train_splits.get('pretrain_malicious_traffic', [])
labeled_flows = train_splits.get('labeled_flows', [])
labels = train_splits.get('labels', [])
fewshot_malicious = [flow for flow, label in zip(labeled_flows, labels) if label == 1]

malicious_flows = pretrain_malicious + fewshot_malicious

test_benign_flows = test_splits.get('test_benign_from_pool', [])
test_malicious_flows = test_splits.get('test_malicious_doh', [])

print("Extracting features and applying Certificate Inference algorithm...")

# Use pd.concat instead of .append for compatibility with pandas >= 2.0
train_df = pd.concat([
    build_flow_frame(benign_flows, 0, 'Train-Benign'),
    build_flow_frame(malicious_flows, 1, 'Train-Malicious', 100000)
], ignore_index=True)

train_df = shuffle(train_df, random_state=42).reset_index(drop=True)

test_df = pd.concat([
    build_flow_frame(test_benign_flows, 0, 'Test-Benign', 200000),
    build_flow_frame(test_malicious_flows, 1, 'Test-Malicious', 300000)
], ignore_index=True)

# Apply C-CERT inference row by row to isolate 'cert_size_guess_simple'
train_df['cert_size_guess_simple'] = train_df.apply(lambda row: cert_size_inference_simple_diagram(row, row.name), axis=1)
test_df['cert_size_guess_simple'] = test_df.apply(lambda row: cert_size_inference_simple_diagram(row, row.name), axis=1)

# Filter out -1 offsets (failed inference / absent certificate)
valid_train_df = train_df[train_df['cert_size_guess_simple'] != -1].reset_index(drop=True)
valid_test_df = test_df[test_df['cert_size_guess_simple'] != -1].reset_index(drop=True)

print(f"Filtered Dataset (Valid flows for C-CERT):")
print(f"  Training Set: {len(valid_train_df)} flows ({len(train_df) - len(valid_train_df)} discarded due to inference error)")
print(f"  Test Set: {len(valid_test_df)} flows ({len(test_df) - len(valid_test_df)} discarded due to inference error)")

# %%
# Creazione Train Variables (C-CERT Format)
x_train = valid_train_df[['cert_size_guess_simple']].values.astype(np.float64)
y_train = valid_train_df['c2'].values
groups_train = valid_train_df['file'].values

# Split set di test (C-CERT Format)
benign_test = valid_test_df[valid_test_df['c2'] == 0]
malicious_test = valid_test_df[valid_test_df['c2'] == 1]
benign_test_x = benign_test[['cert_size_guess_simple']].values.astype(np.float64)
malicious_test_x = malicious_test[['cert_size_guess_simple']].values.astype(np.float64)

# %% [markdown]
# ## Iniezione Rumore C-CERT & Training

# %%
print("\nApplying Diff List Noise Injection to Train Set...")
np.random.seed(0)
x_train_diff = np.copy(x_train)
for i in range(len(x_train_diff)):
    x_train_diff[i][0] -= np.random.choice(diff_list)

x_train_final, y_train_final, groups_train_final = shuffle(
    np.concatenate([x_train_diff, x_train]),
    np.concatenate([y_train, y_train]),
    np.concatenate([groups_train, groups_train])
)

# %%
scoring = {"AUC": "roc_auc", "Accuracy": "accuracy", "Recall": "recall"}
sgkf = StratifiedGroupKFold(n_splits=10)

# %%
print("\n[DTC] C-CERT Decision Tree Training (on single feature)...")
dtc_classifier = dtc(random_state=42)
parameters_dtc = {'max_depth': list(range(1, 20)) + [30, 40, 50, 60], 
                  'criterion': ['gini', 'entropy'], 
                  'class_weight': [None, 'balanced']}

clf_recall = GridSearchCV(dtc_classifier, parameters_dtc, n_jobs=-1, scoring=scoring, refit='Recall', cv=sgkf)
clf_recall.fit(x_train_final, y_train_final, groups=groups_train_final)

best_dtc = dtc(random_state=42, **clf_recall.best_params_)
best_dtc.fit(x_train_final, y_train_final)

# Evaluation
tn_rate_dtc = sum(best_dtc.predict(benign_test_x) == 0) / len(benign_test_x) * 100 if len(benign_test_x) > 0 else 0
tp_rate_dtc = sum(best_dtc.predict(malicious_test_x) == 1) / len(malicious_test_x) * 100 if len(malicious_test_x) > 0 else 0
print(f"-> True Negative Rate (Benign correctly flagged): {tn_rate_dtc:.2f}%")
print(f"-> True Positive Rate (Malicious correctly flagged): {tp_rate_dtc:.2f}%")

# %%
print("\n[RFC] C-CERT Random Forest Training (on single feature)...")
rfc = RandomForestClassifier(random_state=42)
parameters_rf = {'n_estimators': [40, 50, 60, 70],
                 'max_depth': [5, 10, 15, 20, None],
                 'class_weight': [None, 'balanced'],
                 'criterion': ['gini', 'entropy']}

clf_rf = GridSearchCV(rfc, parameters_rf, n_jobs=-1, scoring=scoring, refit='Recall', cv=sgkf)
clf_rf.fit(x_train_final, y_train_final, groups=groups_train_final)

best_rf = RandomForestClassifier(random_state=42, n_jobs=-1, **clf_rf.best_params_)
best_rf.fit(x_train_final, y_train_final)

# Evaluation
tn_rate_rf = sum(best_rf.predict(benign_test_x) == 0) / len(benign_test_x) * 100 if len(benign_test_x) > 0 else 0
tp_rate_rf = sum(best_rf.predict(malicious_test_x) == 1) / len(malicious_test_x) * 100 if len(malicious_test_x) > 0 else 0
print(f"-> True Negative Rate (Benign correctly flagged): {tn_rate_rf:.2f}%")
print(f"-> True Positive Rate (Malicious correctly flagged): {tp_rate_rf:.2f}%")

# Save trained models
model_dir = os.path.join(os.path.dirname(__file__), "TrainedModels", "C-CERT")
os.makedirs(model_dir, exist_ok=True)
with open(os.path.join(model_dir, "dtc_model.pkl"), 'wb') as f:
    pickle.dump(best_dtc, f)
with open(os.path.join(model_dir, "rf_model.pkl"), 'wb') as f:
    pickle.dump(best_rf, f)