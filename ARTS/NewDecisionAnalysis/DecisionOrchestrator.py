#!/usr/bin/env python3
"""
DecisionOrchestrator.py

Post-hoc analysis of the two decision-critical components of the label-free
ARTS pipeline:

  1. the label-free quantile threshold theta = Q_{1-alpha}(validation scores);
  2. the 2-component diagonal GMM scorer, through its reg_covar parameter.

NO TRAINING IS PERFORMED. The driver reloads the frozen encoder and the fitted
scorer produced by ../NewTemperatureAnalysis/TemperatureARTS.py at tau=0.15,
seed 7, then:

  * caches validation embeddings/scores and training embeddings once;
  * sweeps alpha (TARGET_FPR) using the label-free benign-region quantile rule
    and reports theta, F1/precision/recall/AUC, the realized FPR and the
    amount of residual posterior saturation;
  * refits the GMM for a few reg_covar values, always using the original
    n_components=2, covariance_type="diag" and gmm2_mean benign heuristic;
  * writes CSV/JSON summaries and calls DecisionGraph.py.

Ground-truth labels are used ONLY for reporting the metrics and the realized
FPR. They are never used to calibrate theta or to select reg_covar.

Usage:
    cd ARTS/NewDecisionAnalysis
    python DecisionOrchestrator.py

Nothing is executed at import.
"""

import csv
import json
import os
import pickle
import sys
from collections import OrderedDict

import numpy as np

# ---------------------------------------------------------------------------
# Paths and reference artifacts
# ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
ARTS_ROOT = os.path.abspath(os.path.join(HERE, ".."))            # .../ARTS/ARTS
TEMP_BASE = ARTS_ROOT
BASE_RUN_TAG = "zerolabel_mix0.5_ms7_scgmm2_mean"
REFERENCE_RUN_TAG = BASE_RUN_TAG
MODEL_DIR = os.path.join(TEMP_BASE, f"TrainedModel_{REFERENCE_RUN_TAG}")
DICT_PATH = os.path.join(MODEL_DIR, "ARTS_dictionary.pkl")
SCORER_PATH = os.path.join(MODEL_DIR, "ARTS_scorer.pkl")

POSSIBLE_MODEL_NAMES = ["ARTS_model.pth", "ARTS_pretrained.pth"]
CACHE_DIR = os.path.join(HERE, "Cache")
RESULTS_DIR = os.path.join(HERE, "Results")
GRAPH_SCRIPT = os.path.join(HERE, "DecisionGraph.py")

# ---------------------------------------------------------------------------
# Configuration -- edit here, no CLI arguments
# ---------------------------------------------------------------------------
DEFAULT_SEED = 7
DEFAULT_TEMPERATURE = 0.15

TARGET_FPR_VALUES = [0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20]
DEFAULT_TARGET_FPR = 0.01

REG_COVAR_VALUES = [1e-5, 1e-4, 1e-3, 1e-2]
DEFAULT_REG_COVAR = 1e-4

# Optional deterministic subsample for the GMM refit. None = full training pool.
TRAIN_EMBED_SUBSAMPLE = None

# Keep the never-seen test pool untouched by default.
EVALUATE_TEST = False
CACHE_EMBEDDINGS = True
GENERATE_PLOT = True

# sklearn GMM settings, kept identical to ARTS.py except for reg_covar.
GMM_RANDOM_STATE = 42
GMM_N_INIT = 5
GMM_MAX_ITER = 300
GMM_COVARIANCE_TYPE = "diag"
GMM_N_COMPONENTS = 2


# ---------------------------------------------------------------------------
# Environment setup BEFORE importing ARTS.py
# ---------------------------------------------------------------------------
# ARTS.py resolves the raw datasets as ../Dataset/Data/... relative to the
# current working directory, so we must chdir to ARTS_ROOT before import.
os.environ["ARTS_MIX_SEED"] = str(DEFAULT_SEED)
os.chdir(ARTS_ROOT)
if ARTS_ROOT not in sys.path:
    sys.path.insert(0, ARTS_ROOT)

import torch                                                    # noqa: E402
from sklearn.metrics import (                                    # noqa: E402
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.mixture import GaussianMixture                      # noqa: E402

import ARTS as arts                                              # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
def ensure_dirs():
    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)


def cache_path(name):
    return os.path.join(CACHE_DIR, name)


def result_path(name):
    return os.path.join(RESULTS_DIR, name)


def write_csv(path, fieldnames, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def fmt(value, digits=6):
    if value is None:
        return "nan"
    try:
        if np.isnan(value):
            return "nan"
    except TypeError:
        pass
    return f"{value:.{digits}f}"


def saturation_stats(scores):
    """Fractions of scores numerically at 0 and at 1, plus uniqueness."""
    scores = np.asarray(scores, dtype=np.float64)
    return {
        "frac_score_eq_1": float(np.mean(np.isclose(scores, 1.0, atol=1e-6))),
        "frac_score_eq_0": float(np.mean(np.isclose(scores, 0.0, atol=1e-6))),
        "n_unique_scores": int(np.unique(scores).size),
    }


def calibrate_benign_region(scores, alpha):
    """Label-free `benign_region_quantile` rule shared by both sweeps (mirrors ARTS.py)."""
    scores = np.asarray(scores, dtype=np.float64)
    benign_region_scores = scores[scores < 0.5]  # Delta < 0: assigned to benign GMM component
    if benign_region_scores.size >= 100:
        theta = float(np.quantile(benign_region_scores, 1.0 - alpha))
    else:
        theta = 0.5  # Fallback to native GMM decision boundary (Delta = 0)
    return theta, int(benign_region_scores.size)


# ---------------------------------------------------------------------------
# Model / scorer loading (mirrors Sensitivity/run_phase4_plots_sensitivity.py)
# ---------------------------------------------------------------------------
def find_model_path():
    for name in POSSIBLE_MODEL_NAMES:
        candidate = os.path.join(MODEL_DIR, name)
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        f"No model checkpoint in {MODEL_DIR}. Tried: {POSSIBLE_MODEL_NAMES}"
    )


def load_model():
    model_path = find_model_path()
    model = arts.ARTSModel().to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    print(f"[DECISION] Loaded encoder from {model_path}")
    return model, model_path


def load_scorer_state():
    if not os.path.isfile(SCORER_PATH):
        raise FileNotFoundError(f"Fitted scorer not found at {SCORER_PATH}")
    with open(SCORER_PATH, "rb") as handle:
        state = pickle.load(handle)
    print(f"[DECISION] Loaded scorer state from {SCORER_PATH}")
    return state


def rebuild_scorer(model, state, gmm=None, benign_component=None, train_embeddings=None):
    """
    Rebuild a BenignRegionScorer from saved state, optionally with a refitted GMM.

    For a refitted GMM the label-free log-odds temperature is recomputed from the
    same training embeddings, exactly as `BenignRegionScorer.fit` does in ARTS.py.
    """
    missing = [key for key in ("logit_center", "logit_scale") if key not in state]
    if missing:
        raise RuntimeError(
            f"Scorer state {SCORER_PATH} is missing {missing}: it predates the "
            "anti-saturation log-odds scaling. Rerun TemperatureARTS.py to "
            "regenerate the reference artifacts."
        )
    scorer = arts.BenignRegionScorer(
        state.get("scoring_method", arts.SCORING_METHOD),
        model=model,
        device=DEVICE,
    )
    scorer.global_mean = state["global_mean"]
    if benign_component is None:
        benign_component = int(state["benign_component"])
    scorer.benign_component = benign_component
    scorer.malicious_component = 1 - benign_component
    scorer.gmm = state["gmm"] if gmm is None else gmm
    if gmm is None:
        scorer.logit_center = float(state["logit_center"])
        scorer.logit_scale = float(state["logit_scale"])
    else:
        if train_embeddings is None:
            raise ValueError("train_embeddings are required when refitting the GMM")
        H = arts._normalize_embedding_rows(train_embeddings)
        scorer.global_mean = H.mean(axis=0)
        delta = scorer._log_odds(H)
        scorer.logit_center = 0.0
        scorer.logit_scale = float(max(np.quantile(np.abs(delta), 0.999) / 6.0, 1e-6))
    scorer.fitted = True
    return scorer


def check_reference_run():
    # ARTS.py emits the base tag; the temperature suffix is added only by
    # TemperatureARTS.py to name the reference artifacts on disk.
    if arts.RUN_TAG != BASE_RUN_TAG:
        raise RuntimeError(
            f"RUN_TAG mismatch: ARTS.py rebuilt '{arts.RUN_TAG}' but the "
            f"reference artifacts are built from base tag '{BASE_RUN_TAG}' "
            f"(temperature-suffixed tag '{REFERENCE_RUN_TAG}'). "
            "Check ARTS_MIX_SEED, MALICIOUS_MIX_FRACTION and SCORING_METHOD."
        )
    print(f"[DECISION] Base RUN_TAG verified: {arts.RUN_TAG}")


# ---------------------------------------------------------------------------
# Pools, embeddings and scores (cached)
# ---------------------------------------------------------------------------
def get_pools():
    val_flows = arts.val_benign_from_pool + arts.val_malicious_pool
    val_labels = [0] * len(arts.val_benign_from_pool) + [1] * len(arts.val_malicious_pool)
    train_flows = arts.training_pool
    print(
        f"[DECISION] Pools: train={len(train_flows)}, "
        f"val={len(val_flows)} (benign={len(arts.val_benign_from_pool)}, "
        f"malicious={len(arts.val_malicious_pool)})"
    )
    return val_flows, np.asarray(val_labels, dtype=np.int64), train_flows


def load_or_compute(path, compute_fn, label):
    if CACHE_EMBEDDINGS and os.path.isfile(path):
        array = np.load(path)
        print(f"[DECISION] Cached {label}: {array.shape} <- {path}")
        return array
    array = compute_fn()
    if CACHE_EMBEDDINGS:
        np.save(path, array)
        print(f"[DECISION] Saved {label}: {array.shape} -> {path}")
    return array


def get_embeddings_and_scores(scorer, stats, val_flows, train_flows):
    val_emb = load_or_compute(
        cache_path("val_embeddings.npy"),
        lambda: scorer.embed_flows(val_flows, stats, label="decision-val"),
        "validation embeddings",
    )
    val_scores = load_or_compute(
        cache_path("val_scores.npy"),
        lambda: np.asarray(scorer.score_embeddings(val_emb), dtype=np.float32),
        "validation scores",
    )
    # ARTS.py fits the GMM on float64 embeddings. Keep float64 here too: a
    # float32 truncation before GaussianMixture.fit changes the EM trajectory
    # in 512 dimensions and may break parity with the saved scorer.
    train_emb = load_or_compute(
        cache_path("train_embeddings.npy"),
        lambda: np.asarray(
            scorer.embed_flows(train_flows, stats, label="decision-train"),
            dtype=np.float64,
        ),
        "training embeddings",
    )
    return val_emb, np.asarray(val_scores, dtype=np.float64), np.asarray(train_emb, dtype=np.float64)


def classification_metrics(labels, scores, threshold, auc):
    preds = (scores >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    denom_fpr = tn + fp
    return {
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "auc": float(auc),
        "realized_fpr": float(fp / denom_fpr) if denom_fpr > 0 else float("nan"),
        "n_flagged": int(preds.sum()),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


# ---------------------------------------------------------------------------
# Analysis 1: threshold / TARGET_FPR sweep
# ---------------------------------------------------------------------------
def sweep_threshold(val_scores, val_labels, auc):
    rows = []
    sat = saturation_stats(val_scores)
    for alpha in TARGET_FPR_VALUES:
        theta, n_benign_region = calibrate_benign_region(val_scores, alpha)
        metrics = classification_metrics(val_labels, val_scores, theta, auc)
        rows.append(OrderedDict([
            ("target_fpr", alpha),
            ("theta", theta),
            ("n_benign_region", n_benign_region),
            ("f1", metrics["f1"]),
            ("precision", metrics["precision"]),
            ("recall", metrics["recall"]),
            ("auc", metrics["auc"]),
            ("realized_fpr", metrics["realized_fpr"]),
            ("n_flagged", metrics["n_flagged"]),
            ("frac_score_eq_1", sat["frac_score_eq_1"]),
            ("frac_score_eq_0", sat["frac_score_eq_0"]),
            ("n_unique_scores", sat["n_unique_scores"]),
            ("tp", metrics["tp"]), ("fp", metrics["fp"]),
            ("fn", metrics["fn"]), ("tn", metrics["tn"]),
        ]))
        print(
            f"[THRESHOLD] alpha={alpha:<7} theta={theta:.6f} "
            f"F1={metrics['f1']:.4f} realized_FPR={metrics['realized_fpr']:.4f} "
            f"flagged={metrics['n_flagged']}"
        )
    return rows


# ---------------------------------------------------------------------------
# Analysis 2: GMM reg_covar sweep
# ---------------------------------------------------------------------------
def benign_component_from_embedding(gmm, global_mean):
    """Same gmm2_mean heuristic as ARTS.BenignRegionScorer.fit."""
    means = np.asarray(gmm.means_, dtype=np.float64)
    norms = np.linalg.norm(means, axis=1, keepdims=True)
    means_unit = means / np.maximum(norms, 1e-12)
    global_unit = np.asarray(global_mean, dtype=np.float64)
    global_unit = global_unit / max(np.linalg.norm(global_unit), 1e-12)
    return int(np.argmax(means_unit @ global_unit))


def fit_gmm(train_embeddings, reg_covar):
    gmm = GaussianMixture(
        n_components=GMM_N_COMPONENTS,
        covariance_type=GMM_COVARIANCE_TYPE,
        reg_covar=reg_covar,
        random_state=GMM_RANDOM_STATE,
        n_init=GMM_N_INIT,
        max_iter=GMM_MAX_ITER,
    )
    gmm.fit(train_embeddings)
    return gmm


def sweep_gmm(model, state, val_emb, val_labels, train_emb):
    if TRAIN_EMBED_SUBSAMPLE is not None and train_emb.shape[0] > TRAIN_EMBED_SUBSAMPLE:
        rng = np.random.default_rng(GMM_RANDOM_STATE)
        idx = rng.choice(train_emb.shape[0], size=TRAIN_EMBED_SUBSAMPLE, replace=False)
        fit_emb = np.asarray(train_emb[idx], dtype=np.float64)
        print(f"[GMM] Using deterministic subsample of {fit_emb.shape[0]} training embeddings")
    else:
        fit_emb = np.asarray(train_emb, dtype=np.float64)

    # rebuild_scorer() recomputes scorer.global_mean from `fit_emb`; use the same
    # mean for the gmm2_mean benign heuristic (differs only with a subsample).
    fit_mean = fit_emb.mean(axis=0)

    default_benign = int(state["benign_component"])
    rows = []
    for reg_covar in REG_COVAR_VALUES:
        gmm = fit_gmm(fit_emb, reg_covar)
        benign = benign_component_from_embedding(gmm, fit_mean)
        scorer = rebuild_scorer(
            model, state, gmm=gmm, benign_component=benign, train_embeddings=fit_emb
        )
        # ARTS.py casts val_scores to float32 before calibration/reporting; do
        # the same here so theta and AUC are computed on identical precision.
        scores = np.asarray(scorer.score_embeddings(val_emb), dtype=np.float32)
        theta, _ = calibrate_benign_region(scores, DEFAULT_TARGET_FPR)
        # reg_covar changes the ranking, so AUC must be recomputed per refit.
        reg_auc = float(roc_auc_score(val_labels, scores))
        metrics = classification_metrics(val_labels, scores, theta, reg_auc)
        sat = saturation_stats(scores)
        rows.append(OrderedDict([
            ("reg_covar", reg_covar),
            ("benign_component", benign),
            ("benign_matches_default", int(benign == default_benign)),
            ("logit_scale", scorer.logit_scale),
            ("theta", theta),
            ("f1", metrics["f1"]),
            ("precision", metrics["precision"]),
            ("recall", metrics["recall"]),
            ("auc", metrics["auc"]),
            ("realized_fpr", metrics["realized_fpr"]),
            ("n_flagged", metrics["n_flagged"]),
            ("frac_score_eq_1", sat["frac_score_eq_1"]),
            ("frac_score_eq_0", sat["frac_score_eq_0"]),
            ("n_unique_scores", sat["n_unique_scores"]),
        ]))
        print(
            f"[GMM] reg_covar={reg_covar:<8g} benign={benign} "
            f"scale={scorer.logit_scale:.2f} theta={theta:.6f} "
            f"F1={metrics['f1']:.4f} frac_sat_1={sat['frac_score_eq_1']:.4f}"
        )
    return rows


# ---------------------------------------------------------------------------
# Optional test evaluation (kept off by default)
# ---------------------------------------------------------------------------
def evaluate_test(scorer, stats, val_labels_vals, path):
    """Report the final label-free threshold on the never-seen test pool."""
    test_flows = arts.test_benign_from_pool + arts.test_malicious_pool
    test_labels = np.asarray(
        [0] * len(arts.test_benign_from_pool) + [1] * len(arts.test_malicious_pool),
        dtype=np.int64,
    )
    scores = np.asarray(scorer.score_flows(test_flows, stats, label="decision-test"), dtype=np.float64)
    reference_theta = val_labels_vals
    metrics = classification_metrics(test_labels, scores, reference_theta, float("nan"))
    write_csv(path, ["theta", "f1", "precision", "recall", "realized_fpr", "n_flagged"],
              [OrderedDict([
                  ("theta", reference_theta),
                  ("f1", metrics["f1"]),
                  ("precision", metrics["precision"]),
                  ("recall", metrics["recall"]),
                  ("realized_fpr", metrics["realized_fpr"]),
                  ("n_flagged", metrics["n_flagged"]),
              ])])
    print(f"[DECISION] Test evaluation written to {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ensure_dirs()
    check_reference_run()

    with open(DICT_PATH, "rb") as handle:
        normalization_stats = pickle.load(handle)
    print("[DECISION] Normalization statistics loaded")

    model, model_path = load_model()
    state = load_scorer_state()
    scorer = rebuild_scorer(model, state)
    val_flows, val_labels, train_flows = get_pools()

    np.save(cache_path("val_labels.npy"), val_labels)

    val_emb, val_scores, train_emb = get_embeddings_and_scores(
        scorer, normalization_stats, val_flows, train_flows
    )

    auc = float(roc_auc_score(val_labels, val_scores))
    print(f"[DECISION] Validation AUC={auc:.6f} "
          "(constant across thresholds, recomputed for each reg_covar)")

    threshold_rows = sweep_threshold(val_scores, val_labels, auc)
    gmm_rows = sweep_gmm(model, state, val_emb, val_labels, train_emb)

    threshold_csv = result_path("threshold_sweep.csv")
    gmm_csv = result_path("gmm_regcovar_sweep.csv")
    write_csv(threshold_csv, list(threshold_rows[0].keys()), threshold_rows)
    write_csv(gmm_csv, list(gmm_rows[0].keys()), gmm_rows)
    print(f"[DECISION] Saved {threshold_csv}")
    print(f"[DECISION] Saved {gmm_csv}")

    reference_row = next(row for row in threshold_rows
                         if np.isclose(row["target_fpr"], DEFAULT_TARGET_FPR))
    metadata = {
        "base_run_tag": BASE_RUN_TAG,
        "reference_run_tag": REFERENCE_RUN_TAG,
        "reference_temperature": DEFAULT_TEMPERATURE,
        "reference_seed": DEFAULT_SEED,
        "model_path": model_path,
        "scorer_path": SCORER_PATH,
        "n_train": int(len(train_flows)),
        "n_val": int(len(val_labels)),
        "n_val_benign": int(np.sum(val_labels == 0)),
        "n_val_malicious": int(np.sum(val_labels == 1)),
        "default_target_fpr": DEFAULT_TARGET_FPR,
        "calibration_mode": arts.CALIBRATION_MODE,
        "reference_logit_scale": float(state["logit_scale"]),
        "target_fpr_values": TARGET_FPR_VALUES,
        "default_reg_covar": DEFAULT_REG_COVAR,
        "reg_covar_values": REG_COVAR_VALUES,
        "train_embed_subsample": TRAIN_EMBED_SUBSAMPLE,
        "gmm_settings": {
            "n_components": GMM_N_COMPONENTS,
            "covariance_type": GMM_COVARIANCE_TYPE,
            "random_state": GMM_RANDOM_STATE,
            "n_init": GMM_N_INIT,
            "max_iter": GMM_MAX_ITER,
        },
        "default_benign_component": int(state["benign_component"]),
        "reference_theta": reference_row["theta"],
        "reference_f1": reference_row["f1"],
        "reference_realized_fpr": reference_row["realized_fpr"],
        "validation_auc": auc,
        "versions": {
            "numpy": np.__version__,
            "torch": torch.__version__,
            "sklearn": __import__("sklearn").__version__,
        },
    }
    metadata_path = result_path("analysis_metadata.json")
    with open(metadata_path, "w") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
    print(f"[DECISION] Saved {metadata_path}")

    # Sanity checks: default GMM must be parity with the saved scorer.
    default_gmm_row = next(row for row in gmm_rows
                           if np.isclose(row["reg_covar"], DEFAULT_REG_COVAR))
    if not default_gmm_row["benign_matches_default"]:
        print("[WARNING] Default reg_covar changed the benign component: "
              "check the GMM refit against ARTS.py")
    if not np.isclose(default_gmm_row["theta"], reference_row["theta"], atol=1e-6):
        print("[WARNING] Default reg_covar does not reproduce the reference theta")

    if EVALUATE_TEST:
        evaluate_test(scorer, normalization_stats, reference_row["theta"],
                      result_path("test_evaluation.csv"))

    if GENERATE_PLOT and os.path.isfile(GRAPH_SCRIPT):
        print("[DECISION] Generating plots ...")
        import subprocess
        subprocess.run([sys.executable, GRAPH_SCRIPT], check=True)

    print("\n[DECISION] Done. No model was retrained.")


if __name__ == "__main__":
    main()
