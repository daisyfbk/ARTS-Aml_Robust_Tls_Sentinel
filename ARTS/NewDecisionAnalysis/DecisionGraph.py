#!/usr/bin/env python3
"""
DecisionGraph.py

Plots the outputs of DecisionOrchestrator.py:

  * score_distribution.pdf   -- validation posteriors with the label-free theta;
  * threshold_sweep.pdf      -- F1/precision/recall and realized FPR vs TARGET_FPR;
  * gmm_regcovar_sweep.pdf   -- F1, realized FPR and saturation vs reg_covar;
  * decision_analysis.txt    -- compact text summary.

The script is read-only: it consumes Results/*.csv, Results/analysis_metadata.json
and Cache/val_scores.npy / Cache/val_labels.npy. Nothing is executed on import.
"""

import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "Results")
CACHE_DIR = os.path.join(HERE, "Cache")

THRESHOLD_CSV = os.path.join(RESULTS_DIR, "threshold_sweep.csv")
GMM_CSV = os.path.join(RESULTS_DIR, "gmm_regcovar_sweep.csv")
METADATA_JSON = os.path.join(RESULTS_DIR, "analysis_metadata.json")

OUT_DIST = os.path.join(RESULTS_DIR, "score_distribution.pdf")
OUT_THRESHOLD = os.path.join(RESULTS_DIR, "threshold_sweep.pdf")
OUT_GMM = os.path.join(RESULTS_DIR, "gmm_regcovar_sweep.pdf")
OUT_TXT = os.path.join(RESULTS_DIR, "decision_analysis.txt")


def load_csv(path):
    if not os.path.isfile(path):
        return []
    with open(path, newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def load_metadata():
    if not os.path.isfile(METADATA_JSON):
        return {}
    with open(METADATA_JSON) as handle:
        return json.load(handle)


def column(rows, name, cast=float):
    return np.asarray([cast(row[name]) for row in rows], dtype=float)


def fmt(value, digits=4):
    if value is None:
        return "nan"
    try:
        if np.isnan(float(value)):
            return "nan"
    except (TypeError, ValueError):
        pass
    return f"{float(value):.{digits}f}"


# ---------------------------------------------------------------------------
# Plot 1: score distribution
# ---------------------------------------------------------------------------
def plot_score_distribution(threshold_rows, metadata):
    scores_path = os.path.join(CACHE_DIR, "val_scores.npy")
    labels_path = os.path.join(CACHE_DIR, "val_labels.npy")
    if not (os.path.isfile(scores_path) and os.path.isfile(labels_path)):
        print("[GRAPH] Score cache missing: skipping score_distribution.pdf")
        return

    scores = np.asarray(np.load(scores_path), dtype=np.float64)
    labels = np.asarray(np.load(labels_path), dtype=np.int64)
    default_alpha = float(metadata.get("default_target_fpr", 0.01))

    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.linspace(0.0, 1.0, 61)
    ax.hist(scores[labels == 0], bins=bins, alpha=0.6, color="#1f77b4",
            label=f"Validation benign (n={int(np.sum(labels == 0))})")
    ax.hist(scores[labels == 1], bins=bins, alpha=0.6, color="#ff7f0e",
            label=f"Validation malicious (n={int(np.sum(labels == 1))})")

    for row in threshold_rows:
        alpha = float(row["target_fpr"])
        if np.isclose(alpha, default_alpha) or alpha in (0.001, 0.20):
            ax.axvline(float(row["theta"]), linestyle="--", linewidth=1.3,
                       label=f"$\\theta$ at $\\alpha={alpha:g}$ = {float(row['theta']):.4f}")

    ax.set_xlabel("GMM maliciousness posterior $s$")
    ax.set_ylabel("Count")
    ax.set_title("Label-free score calibration (validation pool)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIST, dpi=200)
    plt.close(fig)
    print(f"[GRAPH] Saved {OUT_DIST}")


# ---------------------------------------------------------------------------
# Plot 2: threshold sweep
# ---------------------------------------------------------------------------
def plot_threshold_sweep(threshold_rows, metadata):
    if not threshold_rows:
        return
    alpha = column(threshold_rows, "target_fpr")
    f1 = column(threshold_rows, "f1")
    precision = column(threshold_rows, "precision")
    recall = column(threshold_rows, "recall")
    realized_fpr = column(threshold_rows, "realized_fpr")
    default_alpha = float(metadata.get("default_target_fpr", 0.01))
    auc = metadata.get("validation_auc", None)

    fig, ax1 = plt.subplots(figsize=(9, 5.2))
    ax1.plot(alpha, f1, "o-", color="#1f77b4", label="F1")
    ax1.plot(alpha, precision, "s--", color="#2ca02c", label="Precision")
    ax1.plot(alpha, recall, "^--", color="#9467bd", label="Recall")
    ax1.axvline(default_alpha, color="gray", linestyle=":", linewidth=1.4,
                label=f"default $\\alpha={default_alpha:g}$")
    ax1.set_xscale("log")
    ax1.set_xlabel("Nominal target FPR $\\alpha$ (log scale)")
    ax1.set_ylabel("Validation score")
    ax1.set_ylim(-0.05, 1.05)
    ax1.grid(True, which="both", linestyle=":", alpha=0.5)

    ax2 = ax1.twinx()
    ax2.plot(alpha, realized_fpr, "D-", color="#d62728", label="Realized FPR")
    ax2.set_ylabel("Realized FPR", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax2.set_ylim(-0.05, max(0.1, float(np.nanmax(realized_fpr)) * 1.2))

    title = "Decision threshold sensitivity (no retraining)"
    if auc is not None:
        title += f"  |  AUC={auc:.4f} (constant)"
    ax1.set_title(title)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_THRESHOLD, dpi=200)
    plt.close(fig)
    print(f"[GRAPH] Saved {OUT_THRESHOLD}")


# ---------------------------------------------------------------------------
# Plot 3: GMM reg_covar sweep
# ---------------------------------------------------------------------------
def plot_gmm_sweep(gmm_rows, metadata):
    if not gmm_rows:
        return
    reg = column(gmm_rows, "reg_covar")
    f1 = column(gmm_rows, "f1")
    realized = column(gmm_rows, "realized_fpr")
    sat1 = column(gmm_rows, "frac_score_eq_1")
    default_reg = float(metadata.get("default_reg_covar", 1e-4))

    fig, ax1 = plt.subplots(figsize=(9, 5.2))
    ax1.plot(reg, f1, "o-", color="#1f77b4", label="F1")
    ax1.axvline(default_reg, color="gray", linestyle=":", linewidth=1.4,
                label=f"default reg_covar={default_reg:g}")
    ax1.set_xscale("log")
    ax1.set_xlabel("GMM reg_covar (log scale)")
    ax1.set_ylabel("F1")
    ax1.set_ylim(-0.05, 1.05)
    ax1.grid(True, which="both", linestyle=":", alpha=0.5)

    ax2 = ax1.twinx()
    ax2.plot(reg, realized, "D--", color="#d62728", label="Realized FPR")
    ax2.plot(reg, sat1, "s--", color="#f0a202", label="Fraction $s=1$")
    ax2.set_ylabel("Rate")
    ax2.set_ylim(-0.05, 1.05)

    ax1.set_title("GMM posterior calibration sensitivity (no retraining)")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_GMM, dpi=200)
    plt.close(fig)
    print(f"[GRAPH] Saved {OUT_GMM}")


# ---------------------------------------------------------------------------
# Text summary
# ---------------------------------------------------------------------------
def write_text(threshold_rows, gmm_rows, metadata):
    lines = [
        "LABEL-FREE DECISION ANALYSIS",
        "=" * 78,
        f"Reference: {metadata.get('reference_run_tag', 'unknown')}",
        f"Validation AUC: {fmt(metadata.get('validation_auc'), 6)}",
        "",
        "1) THRESHOLD / TARGET_FPR SWEEP",
        f"{'alpha':<9}{'theta':<12}{'F1':<10}{'prec':<10}{'rec':<10}"
        f"{'real FPR':<11}{'flagged':<10}{'frac s=1':<11}",
    ]
    for row in threshold_rows:
        lines.append(
            f"{float(row['target_fpr']):<9.4g}{fmt(row['theta']):<12}"
            f"{fmt(row['f1']):<10}{fmt(row['precision']):<10}"
            f"{fmt(row['recall']):<10}{fmt(row['realized_fpr']):<11}"
            f"{int(row['n_flagged']):<10}{fmt(row['frac_score_eq_1']):<11}"
        )

    lines += [
        "",
        "2) GMM reg_covar SWEEP",
        f"{'reg_covar':<12}{'benign':<9}{'match':<8}{'theta':<12}"
        f"{'F1':<10}{'AUC':<10}{'real FPR':<11}{'frac s=1':<11}",
    ]
    for row in gmm_rows:
        lines.append(
            f"{float(row['reg_covar']):<12.1g}{int(row['benign_component']):<9}"
            f"{int(row['benign_matches_default']):<8}{fmt(row['theta']):<12}"
            f"{fmt(row['f1']):<10}{fmt(row.get('auc')):<10}"
            f"{fmt(row['realized_fpr']):<11}"
            f"{fmt(row['frac_score_eq_1']):<11}"
        )

    lines += [
        "",
        "Labels were used only to report F1/precision/recall/realized FPR.",
        "theta was calibrated without labels; reg_covar was not selected on labels.",
        "The never-seen test pool is untouched unless EVALUATE_TEST=True.",
    ]
    with open(OUT_TXT, "w") as handle:
        handle.write("\n".join(lines) + "\n")
    print(f"[GRAPH] Saved {OUT_TXT}")


def main():
    threshold_rows = load_csv(THRESHOLD_CSV)
    gmm_rows = load_csv(GMM_CSV)
    metadata = load_metadata()

    if not threshold_rows and not gmm_rows:
        print("[GRAPH][ERROR] No result CSVs found. Run DecisionOrchestrator.py first.")
        return

    plot_score_distribution(threshold_rows, metadata)
    plot_threshold_sweep(threshold_rows, metadata)
    plot_gmm_sweep(gmm_rows, metadata)
    write_text(threshold_rows, gmm_rows, metadata)


if __name__ == "__main__":
    main()
