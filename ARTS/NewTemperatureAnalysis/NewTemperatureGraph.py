#!/usr/bin/env python3
"""
NewTemperatureGraph.py

Plot the output of NewTemperatureOrchestrator.py as a robustness check.

Design choices (different from the old TemperatureGraph.py):
  * x-axis is LOG scaled: the interesting region spans three orders of magnitude;
  * a shaded band marks the usable operating region [0.02, 0.15];
  * replicated temperatures (0.02 and 0.15) are drawn with error bars (mean +/- sample std);
  * a vertical dashed line marks tau = 0.15, used only as a representative default
    (NO argmax, NO ranking, NO Friedman/Wilcoxon significance phase);
  * collapse at tau = 0.01, F1 degradation at tau = 3, and strong degradation
    at tau = 10, are annotated explicitly;
  * mean obfuscation F1 and Full_Combined F1 are overlaid from the same validation
    per-strategy results, to expose the alignment/uniformity trade-off.

The script reads temperature_robustness_summary.csv if present, otherwise the
individual Results/results_eval_temp_<tau>_s<seed>.pkl files written by the
orchestrator. Nothing is executed on import.
"""

import csv
import os
import pickle
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "Results")
CSV_PATH = os.path.join(HERE, "temperature_robustness_summary.csv")
OUTPUT_PNG = os.path.join(HERE, "temperature_robustness.png")
OUTPUT_PDF = os.path.join(HERE, "temperature_robustness.pdf")
OUTPUT_TXT = os.path.join(HERE, "temperature_robustness.txt")

DEFAULT_TEMP = 0.15
OPERATING_LOW = 0.02
OPERATING_HIGH = 0.15
RESULT_RE = re.compile(r"^results_eval_temp_([0-9.eE+-]+)_s(\d+)\.pkl$")


def _csv_float(entry, key):
    """Optional CSV column -> float (NaN when absent or blank)."""
    raw = (entry.get(key) or "").strip()
    return float(raw) if raw else float("nan")


def load_rows():
    """Load one row per temperature: Clean F1/AUC plus obfuscation and Full_Combined F1."""
    rows = []
    if os.path.isfile(CSV_PATH):
        with open(CSV_PATH, newline="") as handle:
            for entry in csv.DictReader(handle):
                rows.append({
                    "temp": float(entry["temperature"]),
                    "n": int(entry["n_runs"]),
                    "f1_mean": float(entry["f1_mean"]),
                    "f1_std": float(entry["f1_std"]),
                    "auc_mean": float(entry["auc_mean"]),
                    "auc_std": float(entry["auc_std"]),
                    "obf_mean": _csv_float(entry, "obf_mean"),
                    "comb_mean": _csv_float(entry, "comb_mean"),
                })
        return sorted(rows, key=lambda row: row["temp"])

    # Fallback: recompute from individual result files (no CSV yet).
    by_temp = {}
    if os.path.isdir(RESULTS_DIR):
        for name in sorted(os.listdir(RESULTS_DIR)):
            match = RESULT_RE.match(name)
            if not match:
                continue
            temp = float(match.group(1))
            with open(os.path.join(RESULTS_DIR, name), "rb") as handle:
                res = pickle.load(handle)
            per_strat = res.get("phase4_val_test", {}).get("per_strategy", {})
            obf_f1s = [m["f1"] for k, m in per_strat.items() if k != "Clean"]
            by_temp.setdefault(temp, []).append((
                float(res.get("f1_mean", np.nan)),
                float(res.get("auc_mean", np.nan)),
                float(np.mean(obf_f1s)) if obf_f1s else float("nan"),
                float(per_strat.get("Full_Combined", {}).get("f1", np.nan)),
            ))
    for temp, values in sorted(by_temp.items()):
        f1 = np.asarray([item[0] for item in values], dtype=float)
        auc = np.asarray([item[1] for item in values], dtype=float)
        obf = np.asarray([item[2] for item in values], dtype=float)
        comb = np.asarray([item[3] for item in values], dtype=float)
        n = len(values)
        rows.append({
            "temp": temp,
            "n": n,
            "f1_mean": float(np.mean(f1)),
            "f1_std": float(np.std(f1, ddof=1)) if n > 1 else np.nan,
            "auc_mean": float(np.mean(auc)),
            "auc_std": float(np.std(auc, ddof=1)) if n > 1 else np.nan,
            "obf_mean": float(np.mean(obf)),
            "comb_mean": float(np.mean(comb)),
        })
    return rows


def make_plot(rows):
    temps = np.asarray([row["temp"] for row in rows], dtype=float)
    f1 = np.asarray([row["f1_mean"] for row in rows], dtype=float)
    auc = np.asarray([row["auc_mean"] for row in rows], dtype=float)
    f1_std = np.asarray([row["f1_std"] if not np.isnan(row["f1_std"]) else 0.0
                         for row in rows], dtype=float)
    auc_std = np.asarray([row["auc_std"] if not np.isnan(row["auc_std"]) else 0.0
                          for row in rows], dtype=float)
    replicated = np.asarray([row["n"] > 1 for row in rows], dtype=bool)
    n_rep = int(max((row["n"] for row in rows if row["n"] > 1), default=1))

    fig, ax = plt.subplots(figsize=(10, 5.6))

    # Low-temperature region where F1 and AUC are both high when calibration is stable.
    ax.axvspan(OPERATING_LOW, OPERATING_HIGH, color="#f0a202", alpha=0.13,
               label="usable region  [0.02, 0.15]")

    # Points with error bars only where replicates are available.
    ordinary = ~replicated
    if ordinary.any():
        ax.scatter(temps[ordinary], f1[ordinary], s=42, color="#1f77b4",
                   zorder=3, label="F1 (single run)")
        ax.scatter(temps[ordinary], auc[ordinary], s=36, marker="s",
                   facecolors="none", edgecolors="#2ca02c", zorder=3,
                   label="AUC (single run)")
    if replicated.any():
        ax.errorbar(temps[replicated], f1[replicated], yerr=f1_std[replicated],
                    fmt="o", color="#1f77b4", capsize=4, markersize=6,
                    zorder=4, label=f"F1 (mean $\\pm$ std, {n_rep} seeds)")
        ax.errorbar(temps[replicated], auc[replicated], yerr=auc_std[replicated],
                    fmt="s", color="#2ca02c", capsize=4, markersize=5,
                    zorder=4, label=f"AUC (mean $\\pm$ std, {n_rep} seeds)")

    ax.plot(temps, f1, color="#1f77b4", linewidth=1.1, alpha=0.55, zorder=2)
    ax.plot(temps, auc, color="#2ca02c", linewidth=1.1, alpha=0.55, zorder=2)

    # Obfuscation invariance: mean over the 6 evasion scenarios and the chained attack.
    obf = np.asarray([row.get("obf_mean", np.nan) for row in rows], dtype=float)
    comb = np.asarray([row.get("comb_mean", np.nan) for row in rows], dtype=float)
    if np.isfinite(obf).any():
        valid = np.isfinite(obf)
        ax.plot(temps[valid], obf[valid], "--o", color="#9467bd", linewidth=1.0,
                markersize=4, alpha=0.8, zorder=3, label="Mean obf. F1 (validation)")
    if np.isfinite(comb).any():
        valid = np.isfinite(comb)
        ax.plot(temps[valid], comb[valid], "--D", color="#ff7f0e", linewidth=1.0,
                markersize=4, alpha=0.8, zorder=3, label="Full_Combined F1 (validation)")

    ax.axvline(DEFAULT_TEMP, color="#d62728", linestyle="--", linewidth=1.4,
               label="$\\tau=0.15$ (representative default)")

    ax.set_xscale("log")
    ax.set_xlabel("NT-Xent temperature $\\tau$ (log scale)")
    ax.set_ylabel("Validation score")
    ax.set_title("Label-free ARTS: temperature robustness check")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(loc="lower left", fontsize=8, framealpha=0.9)

    # Label the extreme and degraded operating points directly on the plot.
    ax.annotate("collapse\n($\\tau\\leq0.01$)",
                xy=(0.01, float(f1[0]) if temps[0] <= 0.011 else 0.5),
                xytext=(0.012, 0.28), fontsize=8, color="#d62728",
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.9))
    if 3.0 in temps:
        index = int(np.where(np.isclose(temps, 3.0))[0][0])
        ax.annotate("F1 degradation\n($\\tau=3$, AUC still high)",
                    xy=(temps[index], f1[index]), xytext=(1.2, 0.30),
                    fontsize=8, color="#d62728",
                    arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.9))
    if 10.0 in temps:
        index = int(np.where(np.isclose(temps, 10.0))[0][0])
        ax.annotate("strong\ndegradation\n($\\tau=10$)",
                    xy=(temps[index], f1[index]), xytext=(5.0, 0.30),
                    fontsize=8, color="#d62728",
                    arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.9))

    fig.tight_layout()
    fig.savefig(OUTPUT_PNG, dpi=200)
    fig.savefig(OUTPUT_PDF)
    plt.close(fig)


def write_text(rows):
    lines = [
        "TEMPERATURE ROBUSTNESS CHECK - label-free ARTS",
        "=" * 64,
        "Not an optimum search: no argmax, no significance test.",
        f"Usable operating region: [{OPERATING_LOW}, {OPERATING_HIGH}]; "
        f"representative default tau={DEFAULT_TEMP}.",
        "",
        f"{'tau':<9}{'runs':<6}{'F1 mean':<11}{'F1 std':<10}"
        f"{'AUC mean':<11}{'AUC std':<10}{'Obf F1':<10}{'Comb F1':<10}",
    ]
    for row in rows:
        def fmt_std(value):
            return "   -   " if np.isnan(value) else f"{value:.4f}"

        def fmt_metric(value):
            return "   -   " if np.isnan(value) else f"{value:.4f}"

        lines.append(
            f"{row['temp']:<9}{row['n']:<6}{row['f1_mean']:<11.4f}"
            f"{fmt_std(row['f1_std']):<10}{row['auc_mean']:<11.4f}"
            f"{fmt_std(row['auc_std']):<10}{fmt_metric(row['obf_mean']):<10}"
            f"{fmt_metric(row['comb_mean']):<10}"
        )
    rep_taus = sorted(row["temp"] for row in rows if row["n"] > 1)
    lines += [
        "",
        "F1/AUC = Clean scenario on validation with the label-free benign_region_quantile threshold;",
        "Obf F1 = mean over the 6 obfuscation scenarios; Comb F1 = Full_Combined (chained attack).",
        "The never-seen test pool is untouched.",
        "std is '-' for single-run temperatures; error bars are shown only for",
        f"the replicated temperatures: {rep_taus}.",
    ]
    with open(OUTPUT_TXT, "w") as handle:
        handle.write("\n".join(lines) + "\n")


def main():
    rows = load_rows()
    if not rows:
        print("[GRAPH][ERROR] No temperature results found. "
              "Run NewTemperatureOrchestrator.py first.")
        return
    make_plot(rows)
    write_text(rows)
    print(f"[GRAPH] Saved {OUTPUT_PNG}")
    print(f"[GRAPH] Saved {OUTPUT_PDF}")
    print(f"[GRAPH] Saved {OUTPUT_TXT}")


if __name__ == "__main__":
    main()
