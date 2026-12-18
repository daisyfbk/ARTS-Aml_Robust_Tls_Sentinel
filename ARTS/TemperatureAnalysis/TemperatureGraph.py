#!/usr/bin/env python3
"""
TemperatureGraph.py

Plot label-free temperature selection results produced by TemperatureOrchestrator.py.

The selection metric is the contrastive ratio (higher is better), computed on
unlabeled validation flows. No labels/F1/AUC are used.

Reads temperature_robustness_summary.csv if present, otherwise the individual
Results/results_eval_temp_<tau>_s<seed>.pkl files. Nothing is executed on import.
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

RESULT_RE = re.compile(r"^results_eval_temp_([0-9.eE+-]+)_s(\d+)\.pkl$")


def _csv_float(entry, key):
    raw = (entry.get(key) or "").strip()
    return float(raw) if raw else float("nan")


def load_rows():
    """Load one row per temperature with label-free ratio statistics."""
    rows = []
    if os.path.isfile(CSV_PATH):
        with open(CSV_PATH, newline="") as handle:
            for entry in csv.DictReader(handle):
                ratio = _csv_float(entry, "ratio_mean")
                if np.isnan(ratio):
                    ratio = _csv_float(entry, "ratio")
                rows.append({
                    "temp": float(entry["temperature"]),
                    "n": int(entry.get("n_runs", 1)),
                    "ratio_mean": ratio,
                    "ratio_std": _csv_float(entry, "ratio_std"),
                })
        return sorted(rows, key=lambda row: row["temp"])

    # Fallback: recompute from individual result files.
    by_temp = {}
    if os.path.isdir(RESULTS_DIR):
        for name in sorted(os.listdir(RESULTS_DIR)):
            match = RESULT_RE.match(name)
            if not match:
                continue
            temp = float(match.group(1))
            with open(os.path.join(RESULTS_DIR, name), "rb") as handle:
                res = pickle.load(handle)
            ratio = res.get("label_free_ratio", res.get("ratio", np.nan))
            by_temp.setdefault(temp, []).append(float(ratio))

    for temp, values in sorted(by_temp.items()):
        arr = np.asarray(values, dtype=float)
        n = len(arr)
        rows.append({
            "temp": temp,
            "n": n,
            "ratio_mean": float(np.mean(arr)),
            "ratio_std": float(np.std(arr, ddof=1)) if n > 1 else np.nan,
        })
    return rows


def make_plot(rows):
    temps = np.asarray([row["temp"] for row in rows], dtype=float)
    ratio = np.asarray([row["ratio_mean"] for row in rows], dtype=float)
    ratio_std = np.asarray([
        row["ratio_std"] if not np.isnan(row["ratio_std"]) else 0.0 for row in rows
    ], dtype=float)
    replicated = np.asarray([row["n"] > 1 for row in rows], dtype=bool)

    valid = np.isfinite(ratio)
    best_idx = int(np.nanargmax(ratio)) if np.any(valid) else None
    best_temp = float(temps[best_idx]) if best_idx is not None else None
    best_ratio = float(ratio[best_idx]) if best_idx is not None else None

    fig, ax = plt.subplots(figsize=(9.5, 5.2))

    if np.any(~replicated):
        ax.scatter(temps[~replicated], ratio[~replicated], s=46, color="#1f77b4",
                   zorder=3, label="Ratio (single run)")
    if np.any(replicated):
        n_rep = int(max((row["n"] for row in rows if row["n"] > 1), default=1))
        ax.errorbar(temps[replicated], ratio[replicated], yerr=ratio_std[replicated],
                    fmt="o", markersize=6, capsize=4, color="#1f77b4", ecolor="#1f77b4",
                    zorder=4, label=f"Ratio (mean ± std, {n_rep} seeds)")
    ax.plot(temps, ratio, color="#1f77b4", linewidth=1.2, alpha=0.6, zorder=2)

    if best_temp is not None:
        ax.axvline(best_temp, color="#d62728", linestyle="--", linewidth=1.1,
                   label=f"Selected tau={best_temp:g}")
        ax.scatter([best_temp], [best_ratio], s=70, color="#d62728", zorder=5)

    ax.set_xscale("log")
    ax.set_xlabel("NT-Xent temperature $\\tau$ (log scale)")
    ax.set_ylabel("Label-free ratio (higher is better)")
    ax.set_title("ARTS: label-free temperature selection (no labels)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", fontsize=9)

    fig.tight_layout()
    fig.savefig(OUTPUT_PNG, dpi=220)
    fig.savefig(OUTPUT_PDF)
    plt.close(fig)


def write_txt(rows):
    valid = [row for row in rows if np.isfinite(row["ratio_mean"])]
    best = max(valid, key=lambda row: row["ratio_mean"]) if valid else None

    lines = [
        "LABEL-FREE TEMPERATURE SELECTION - contrastive ratio",
        "=" * 66,
        "No labels used. Ratio computed from contrastive embeddings on validation flows.",
        "Higher is better.",
        "",
        f"{'tau':<10}{'runs':<6}{'ratio mean':<15}{'ratio std':<12}selected",
    ]
    for row in rows:
        mark = "<-- best" if best and row["temp"] == best["temp"] else ""
        std = "   -   " if np.isnan(row["ratio_std"]) else f"{row['ratio_std']:.6f}"
        lines.append(
            f"{row['temp']:<10}{row['n']:<6}{row['ratio_mean']:<15.6f}{std:<12}{mark}"
        )
    if best is not None:
        lines.extend([
            "",
            f"Selected tau (label-free): {best['temp']}",
            f"Selected ratio: {best['ratio_mean']:.6f}",
        ])

    with open(OUTPUT_TXT, "w") as handle:
        handle.write("\n".join(lines) + "\n")


def main():
    rows = load_rows()
    if not rows:
        raise SystemExit("No temperature-ratio rows found. Run TemperatureOrchestrator.py first.")
    make_plot(rows)
    write_txt(rows)
    print(f"[GRAPH] PNG: {OUTPUT_PNG}")
    print(f"[GRAPH] PDF: {OUTPUT_PDF}")
    print(f"[GRAPH] TXT: {OUTPUT_TXT}")


if __name__ == "__main__":
    main()
