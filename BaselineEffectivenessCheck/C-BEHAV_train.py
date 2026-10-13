# %%
import os
import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_validate
from sklearn.metrics import recall_score, make_scorer

# Decision tree with cross validation:
from sklearn.tree import DecisionTreeClassifier as dtc # tree algorithm
from sklearn.model_selection import GridSearchCV

from sklearn.model_selection import StratifiedGroupKFold
from functools import reduce

# %%
pd.set_option('display.max_rows', 50)
pd.set_option('display.max_columns', 500)
pd.set_option('display.width', 1000)

# %%
# Feature names for DoH flows
doh_bs = ['doh_b_'+str(x) for x in range(20)]
doh_dir = ['doh_dir_'+str(x) for x in range(20)]
joy_indices_tls = doh_bs + doh_dir
joy_indices_tp = doh_bs + doh_dir

# %%
doh_bs_half = ['doh_b_'+str(x) for x in range(10)]
doh_dir_half = ['doh_dir_'+str(x) for x in range(10)]
joy_indices_tls_half = doh_bs_half + doh_dir_half

# %%
# Function to extract features from raw DoH flows
def extract_doh_features(flows_list):
    """
    Extract features from raw DoH flows.
    Returns a DataFrame with length and direction features.
    """
    features_list = []
    
    for flow in flows_list:
        feature_dict = {}
        
        # Estrai lunghezze e direzioni dai pacchetti
        lengths = [pkt['length'] for pkt in flow]
        directions = [pkt['direction'] for pkt in flow]
        
        # Feature: first 20 length values (padded with -1 if missing)
        for i in range(20):
            feature_dict[f'doh_b_{i}'] = lengths[i] if i < len(lengths) else -1
        
        # Feature: first 20 direction values (padded with -1 if missing)
        for i in range(20):
            feature_dict[f'doh_dir_{i}'] = directions[i] if i < len(directions) else -1
        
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
# Load DoH data from separate Train.pkl and Test.pkl pickle files
print("Loading DoH data...")
train_splits = load_pickle_split('Data/Train.pkl')
test_splits = load_pickle_split('Data/Test.pkl')

benign_flows = train_splits.get('training_benign_flows', [])

# Retrieve malicious flows for training
pretrain_malicious = train_splits.get('pretrain_malicious_traffic', [])
labeled_flows = train_splits.get('labeled_flows', [])
labels = train_splits.get('labels', [])
fewshot_malicious = [flow for flow, label in zip(labeled_flows, labels) if label == 1]

malicious_flows = pretrain_malicious + fewshot_malicious

# Retrieve the flows specifically used for testing (shared across both scenarios)
test_benign_flows = test_splits.get('test_benign_from_pool', [])
test_malicious_flows = test_splits.get('test_malicious_doh', [])

print(f"  Training benign flows: {len(benign_flows)}")
print(f"  Training malicious flows: {len(malicious_flows)}")
print(f"  Test benign flows: {len(test_benign_flows)}")
print(f"  Test malicious flows (DoH): {len(test_malicious_flows)}")


# %%
# Extract features from flows
print("Extracting features from DoH flows...")
if train_splits is not None and test_splits is not None:
    benign_df = build_flow_frame(benign_flows, 0, 'DoH')
    malicious_df = build_flow_frame(malicious_flows, 1, 'DoH', 100000)
    test_benign_df = build_flow_frame(test_benign_flows, 0, 'DoH', 200000)
    test_malicious_df = build_flow_frame(test_malicious_flows, 1, 'DoH', 300000)

    train_df = shuffle(pd.concat([benign_df, malicious_df], ignore_index=True), random_state=42).reset_index(drop=True)
    test_df = shuffle(pd.concat([test_benign_df, test_malicious_df], ignore_index=True), random_state=42).reset_index(drop=True)
    full_df_tlsdata = pd.concat([train_df, test_df], ignore_index=True)

    print(train_df['source'].value_counts())
    print(train_df['c2'].value_counts())
    print("Feature extraction completed")
else:
    benign_df = build_flow_frame(benign_flows, 0, 'DoH')
    malicious_df = build_flow_frame(malicious_flows, 1, 'DoH', 100000)
    print("Feature extraction completed")

    # Combine benign and malicious data
    full_df_tlsdata = shuffle(pd.concat([benign_df, malicious_df], ignore_index=True), random_state=42)

    # Usa StratifiedGroupKFold per split training/test
    x = full_df_tlsdata.loc[:,joy_indices_tls].values.astype(np.float64)
    y = full_df_tlsdata['c2'].values
    groups = full_df_tlsdata['file'].values

    sgkf = StratifiedGroupKFold(n_splits=5)
    # Take 1 fold/split, as our training/test split:
    train_index, test_index = next(sgkf.split(x, y, groups))

    # Prepara dataset di training e testing
    train_df = full_df_tlsdata.loc[train_index].reset_index(drop=True)
    test_df = full_df_tlsdata.loc[test_index].reset_index(drop=True)

    print(train_df['source'].value_counts())
    print(train_df['c2'].value_counts())

# %%
x_train = train_df.loc[:,joy_indices_tls].values.astype(np.float64)
y_train = train_df['c2'].values
groups_train = train_df['file'].values

x_test = test_df.loc[:,joy_indices_tls].values.astype(np.float64)
y_test = test_df['c2'].values

# %%
# Preparation for testing with reduced features
benign_test = test_df[test_df['c2'] == 0]
malicious_test = test_df[test_df['c2'] == 1]

benign_test_half = benign_test.loc[:, joy_indices_tls_half].values.astype(np.float64)
benign_test_y = benign_test['c2'].values

malicious_test_half = malicious_test.loc[:, joy_indices_tls_half].values.astype(np.float64)
malicious_test_y = malicious_test['c2'].values

# Dataset di test con tutti i dati DoH
doh_test_half = x_test.astype(np.float64)
x_train_half = train_df.loc[:,joy_indices_tls_half].values.astype(np.float64)

# %%
# Simple data preparation without error addition
x_train_half_err_noerr = x_train_half
y_train_err_noerr = y_train
groups_err_noerr = groups_train

# %% [markdown]
# ## Training

# %%
scoring = {"AUC": "roc_auc",
           "Accuracy": "accuracy",
           "Balanced Accracy": "balanced_accuracy",
           "Recall": "recall",
           "Neg Recall": make_scorer(recall_score, pos_label=0),
           "F1": "f1"}

sgkf = StratifiedGroupKFold(n_splits=10)

# %%
dtc_classifier = dtc(criterion = 'gini')
parameters = {'max_depth':list(range(1,20))+[30,40,50,60], 
              'criterion': ['gini', 'entropy'], 
              'splitter': ['best', 'random'],
              'class_weight': [None, 'balanced']}
clf = GridSearchCV(dtc_classifier, parameters, n_jobs=-1, scoring=scoring, refit='F1', cv=sgkf)

# %%
# Skip this if not performing grid search again!
clf2 = GridSearchCV(dtc_classifier, parameters, n_jobs=-1, scoring=scoring, refit='F1', cv=sgkf)
clf2.fit(x_train_half_err_noerr, y_train_err_noerr, groups=groups_err_noerr)
print(clf2.best_score_, clf2.best_params_)

# %%
# Skip this if not performing grid search again!
# Now that we have the "best parameters", print some metrics:
scores_dtc2 = cross_validate(clf2.best_estimator_, x_train_half_err_noerr, y_train_err_noerr, groups=groups_err_noerr, cv=sgkf, n_jobs=-1, scoring=scoring, return_estimator=True)
print(scores_dtc2)

# Print the average feature importance for all CV tree classifiers:
feature_importances2 = []
for idx,estimator in enumerate(scores_dtc2['estimator']):
    feature_importances2.append(pd.DataFrame(estimator.feature_importances_,
                                            index = joy_indices_tls_half,
                                            columns=['importance'+str(idx)]).sort_values('importance'+str(idx), ascending=False))

all_feature_importances2 = reduce(lambda left,right: pd.merge(left,right,how='outer',
                                                             left_index=True,
                                                             right_index=True), feature_importances2)
print(all_feature_importances2.mean(axis=1).sort_values(ascending=False).head(10))

# %%
# 0.9218531864086035 {'class_weight': None, 'criterion': 'entropy', 'max_depth': 16, 'splitter': 'best'}
clf2 = dtc(class_weight=None, criterion='entropy', max_depth=16, splitter='best')
clf2.fit(x_train_half_err_noerr, y_train_err_noerr)

# %%
print("=== Decision Tree Classifier Results ===")
print(" & ".join('{:.2f}'.format(x) for x in [ 
                   sum(clf2.predict(benign_test_half)[np.where(benign_test_y==0)] == 0) / sum(benign_test_y==0) *100 if sum(benign_test_y==0) > 0 else 0,
                   sum(clf2.predict(malicious_test_half)[np.where(malicious_test_y==1)] == 1) / sum(malicious_test_y==1) *100 if sum(malicious_test_y==1) > 0 else 0,
]))

# %%
# Motivating Example - Solo DoH
np.random.seed(42)

# Campioni di test DoH
if len(benign_test_half) > 10000:
    benign_sample = benign_test_half[np.random.choice(range(benign_test_half.shape[0]),10000,replace=False)]
else:
    benign_sample = benign_test_half

if len(malicious_test_half) > 10000:
    malicious_sample = malicious_test_half[np.random.choice(range(malicious_test_half.shape[0]),10000,replace=False)]
else:
    malicious_sample = malicious_test_half

me_benign = clf2.predict(benign_sample)
me_malicious = clf2.predict(malicious_sample)

print(" & ".join('{:.2f}'.format(x) for x in [
    ((sum(me_benign == 0)) / (len(me_benign)) * 100),
    ((sum(me_malicious == 1)) / (len(me_malicious)) * 100)
]))

# %% [markdown]
# ## What about RFs?

# %%
# Skip this if not performing grid search again!
rfc = RandomForestClassifier(random_state=42)
parameters_rf = {'n_estimators':[40, 50, 60, 70],
                 'max_depth': [5, 10, 15, 20, 25, None],
                 'max_features': [None, 'sqrt', 'log2'],
                 'class_weight': [None, 'balanced']
                }
clf_rf = GridSearchCV(rfc, parameters_rf, n_jobs=-1, scoring=scoring, refit='F1', cv=sgkf)

# %%
# Skip this if not performing grid search again!
clf_rf.fit(x_train_half_err_noerr, y_train_err_noerr, groups=groups_err_noerr)
print(clf_rf.best_score_, clf_rf.best_params_)

# %%
# Skip this if not performing grid search again!
scores_rf = cross_validate(clf_rf.best_estimator_, x_train_half, y_train, groups=groups_train, cv=sgkf, n_jobs=-1, scoring=scoring, return_estimator=True)
print(scores_rf)

# %%
# Skip this if not performing grid search again!
# Print the average feature importance for all CV tree classifiers:
feature_importances = []
for idx,estimator in enumerate(scores_rf['estimator']):
    fi = estimator.feature_importances_
    if len(fi) == len(joy_indices_tls):
        index = joy_indices_tls
    elif len(fi) == len(joy_indices_tls_half):
        index = joy_indices_tls_half
    else:
        index = [f'feat_{i}' for i in range(len(fi))]
    feature_importances.append(pd.DataFrame(fi,
                                            index = index,
                                            columns=['importance'+str(idx)]).sort_values('importance'+str(idx), ascending=False))

all_feature_importances = reduce(lambda left,right: pd.merge(left,right,how='outer',
                                                             left_index=True,
                                                             right_index=True), feature_importances)
print(all_feature_importances.mean(axis=1).sort_values(ascending=False).head(10))

# %%
# 0.9334827339968618 {'class_weight': 'balanced', 'max_depth': 20, 'max_features': 'sqrt', 'n_estimators': 70}
clf_rf = RandomForestClassifier(random_state=42, class_weight='balanced', max_depth=20, max_features='sqrt', n_estimators=70)
clf_rf.fit(x_train_half_err_noerr, y_train_err_noerr)

# %%
print("=== Random Forest Classifier Results ===")
print(" & ".join('{:.2f}'.format(x) for x in [ 
                   sum(clf_rf.predict(benign_test_half)[np.where(benign_test_y==0)] == 0) / sum(benign_test_y==0) *100 if sum(benign_test_y==0) > 0 else 0,
                   sum(clf_rf.predict(malicious_test_half)[np.where(malicious_test_y==1)] == 1) / sum(malicious_test_y==1) *100 if sum(malicious_test_y==1) > 0 else 0,
]))

# %%
# Motivating Example - RF:
np.random.seed(42)

me_benign_rf = clf_rf.predict(benign_sample)
me_malicious_rf = clf_rf.predict(malicious_sample)

print(" & ".join('{:.2f}'.format(x) for x in [
    ((sum(me_benign_rf == 0)) / (len(me_benign_rf)) * 100),
    ((sum(me_malicious_rf == 1)) / (len(me_malicious_rf)) * 100)
]))

# %% [markdown]
# ## Summary

# %%
print("=== TRAINING SUMMARY ===")
print(f"Total samples: {len(full_df_tlsdata)}")
print(f"Training samples: {len(train_df)} (Benign: {sum(train_df['c2']==0)}, Malicious: {sum(train_df['c2']==1)})")
print(f"Test samples: {len(test_df)} (Benign: {sum(test_df['c2']==0)}, Malicious: {sum(test_df['c2']==1)})")
print(f"\nDecision Tree best params: {{'class_weight': None, 'criterion': 'entropy', 'max_depth': 16, 'splitter': 'best'}}")
print(f"Random Forest best params: {{'class_weight': 'balanced', 'max_depth': 20, 'max_features': 'sqrt', 'n_estimators': 70}}")

# Save the trained models for future use in the folder "TrainedModels/C-BEHAV":
os.makedirs('TrainedModels/C-BEHAV', exist_ok=True)
with open('TrainedModels/C-BEHAV/dtc_model.pkl', 'wb') as f:
    pickle.dump(clf2, f)

with open('TrainedModels/C-BEHAV/rf_model.pkl', 'wb') as f:
    pickle.dump(clf_rf, f)