#!/usr/bin/env python3
"""
TemperatureOrchestrator.py

Label-free temperature selection for ARTS (single seed 7 grid).

This orchestrator trains one encoder per (tau, seed) using TemperatureARTS.py
(Phase 1 normalization + Phase 2 contrastive pretraining only) and reads the
label-free ratio written by TemperatureARTS.py. No labels/F1/AUC are used for
selection.

Usage:
    python TemperatureOrchestrator.py

Edit the constants below, then run. Nothing is executed at import.
"""

import csv
import glob
import math
import os
import pickle
import re
import shutil
import subprocess
import sys

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = HERE  # Self-contained: trainer, artifacts, results all live here.
TRAINER = os.path.join(HERE, "TemperatureARTS.py")
RESULTS_DIR = os.path.join(HERE, "Results")
GRAPH_SCRIPT = os.path.join(HERE, "TemperatureGraph.py")

# ---------------------------------------------------------------------------
# Configuration -- edit here, no CLI arguments
# ---------------------------------------------------------------------------
# Minimal 5-point grid: collapse (0.01), usable region (0.02, 0.15), F1 degradation (3), collapse (10).
TEMPERATURE_GRID = [0.01, 0.02, 0.15, 3.00, 10.00]

# Single seed used for every grid point: no cross-seed mean/std is computed.
DEFAULT_SEED = 7

# Already-present result files are skipped (safe re-launch after interruption).
FORCE_RERUN = False
SKIP_TRAINING = False
GENERATE_PLOT = True

# Python renders floats such as 1e-05 in scientific notation: accept e/E/+/- too.
RESULT_RE = re.compile(r"^results_eval_temp_([0-9.eE+-]+)_s(\d+)\.pkl$")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def tau_tag(temp):
    """Tag used by TemperatureARTS.py in its artifact folder names."""
    return str(float(temp)).replace(".", "p")


def result_path(temp, seed):
    """Normalize to float: argparse in the trainer always writes str(float(tau))."""
    return os.path.join(RESULTS_DIR, f"results_eval_temp_{float(temp)}_s{seed}.pkl")


def clear_artifacts(temp, seed):
    """Delete the artifacts of one (tau, seed) so FORCE_RERUN really retrains."""
    tag = tau_tag(temp)
    patterns = (
        f"TrainedModel_zerolabel_*_ms{seed}_*_t{tag}*",
        f"Data_zerolabel_*_ms{seed}_*_t{tag}*",
        f"TrainingGraphs_zerolabel_*_ms{seed}_*_t{tag}*",
    )
    for pattern in patterns:
        for path in glob.glob(os.path.join(BASE_DIR, pattern)):
            shutil.rmtree(path, ignore_errors=True)


def run_temperature(temp, seed):
    """Train one (tau, seed) by calling the existing zero-label trainer."""
    # argparse in the trainer parses --temperature as float, so every file name
    # is built from str(float(tau)); normalize here to avoid int/float mismatches.
    temp = float(temp)
    dest = result_path(temp, seed)
    if os.path.exists(dest) and not FORCE_RERUN:
        print(f"[ORCHESTRATOR] tau={temp}, seed={seed}: already present, skipping")
        return True

    if FORCE_RERUN:
        if os.path.exists(dest):
            os.remove(dest)
        clear_artifacts(temp, seed)

    if not os.path.isfile(TRAINER):
        print(f"[ORCHESTRATOR][ERROR] Trainer not found: {TRAINER}")
        return False

    env = os.environ.copy()
    env["ARTS_MIX_SEED"] = str(seed)
    cmd = [sys.executable, TRAINER, "--temperature", str(temp)]
    print(f"\n[ORCHESTRATOR] Launching tau={temp}, seed={seed}")
    print(f"  cmd: {' '.join(cmd)}  (cwd={BASE_DIR})")
    try:
        subprocess.run(cmd, cwd=BASE_DIR, env=env, check=True)
    except subprocess.CalledProcessError as exc:
        print(f"[ORCHESTRATOR][ERROR] Training failed for tau={temp}, seed={seed}: {exc}")
        return False

    # TemperatureARTS.py writes the compat .pkl in the current working dir.
    produced = os.path.join(BASE_DIR, f"results_eval_temp_{float(temp)}.pkl")
    if not os.path.exists(produced):
        print(f"[ORCHESTRATOR][ERROR] Expected output not found: {produced}")
        return False

    os.makedirs(RESULTS_DIR, exist_ok=True)
    shutil.move(produced, dest)
    print(f"[ORCHESTRATOR] Saved {dest}")
    return True


def build_tasks():
    """One training per grid point, all with DEFAULT_SEED."""
    return [(temp, DEFAULT_SEED) for temp in TEMPERATURE_GRID]


def load_results():
    """Read the DEFAULT_SEED results present in RESULTS_DIR.

    Older replicate files (_s13, _s29) may still be on disk: they are ignored so
    that the summary reflects the single-seed grid only.
    """
    rows = []
    if not os.path.isdir(RESULTS_DIR):
        return rows
    for name in sorted(os.listdir(RESULTS_DIR)):
        match = RESULT_RE.match(name)
        if not match:
            continue
        temp, seed = float(match.group(1)), int(match.group(2))
        if seed != DEFAULT_SEED:
            continue
        with open(os.path.join(RESULTS_DIR, name), "rb") as handle:
            res = pickle.load(handle)
        if not isinstance(res, dict):
            continue
        ratio = res.get("label_free_ratio", res.get("ratio"))
        rows.append({
            "temp": temp,
            "seed": seed,
            "ratio": float(ratio) if ratio is not None else float("nan"),
        })
    return rows


def summarize(rows):
    """One row per temperature (single seed): no cross-seed aggregation."""
    return sorted(rows, key=lambda row: row["temp"])


def write_csv(rows, path):
    """Write the same schema as TemperatureRatio.py: temperature,seed,ratio."""
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["temperature", "seed", "ratio"])
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "temperature": row["temp"],
                "seed": row["seed"],
                "ratio": row["ratio"],
            })


def print_summary(rows):
    valid = [row for row in rows if math.isfinite(row["ratio"])]
    best = max(valid, key=lambda row: row["ratio"]) if valid else None

    print("\n" + "=" * 78)
    print("LABEL-FREE TEMPERATURE SELECTION (ratio, higher is better)")
    print("No labels used. Ratio is computed from contrastive embeddings on validation flows.")
    print("=" * 78)
    print(f"  {'tau':<10}{'seed':<8}{'ratio':<14}{'selected':<10}")
    for row in rows:
        mark = "<-- best" if best and row["temp"] == best["temp"] else ""
        print(
            f"  {row['temp']:<10}{row['seed']:<8}"
            f"{row['ratio']:<14.6f}{mark:<10}"
        )

    if best is not None:
        print(
            f"\nSelected tau (label-free): {best['temp']} "
            f"(ratio={best['ratio']:.6f}, seed {best['seed']})"
        )
    return best


def main():
    tasks = build_tasks()
    print("=" * 78)
    print("TEMPERATURE ORCHESTRATOR - label-free ratio selection")
    print(f"Grid: {TEMPERATURE_GRID} (single seed {DEFAULT_SEED})")
    print(f"Tasks: {len(tasks)} (training skipped={SKIP_TRAINING}, force_rerun={FORCE_RERUN})")
    print("=" * 78)

    if not SKIP_TRAINING:
        for temp, seed in tasks:
            ok = run_temperature(temp, seed)
            if not ok:
                print(f"[ORCHESTRATOR][WARN] tau={temp}, seed={seed} failed; continuing")

    rows = load_results()
    valid_rows = [row for row in rows if math.isfinite(row["ratio"])]
    if len(valid_rows) != len(rows):
        print(
            f"[ORCHESTRATOR][WARN] Ignored {len(rows) - len(valid_rows)} result(s) "
            "without a valid label_free_ratio; re-run with FORCE_RERUN = True to refresh them."
        )
    rows = valid_rows
    if not rows:
        print("[ORCHESTRATOR][ERROR] No valid label_free_ratio found. Nothing to summarize.")
        return

    summary = summarize(rows)
    print_summary(summary)

    csv_path = os.path.join(HERE, "temperature_robustness_summary.csv")
    write_csv(summary, csv_path)
    print(f"[ORCHESTRATOR] Summary CSV: {csv_path}")

    if GENERATE_PLOT:
        if os.path.isfile(GRAPH_SCRIPT):
            print(f"[ORCHESTRATOR] Generating plot via {GRAPH_SCRIPT}")
            subprocess.run([sys.executable, GRAPH_SCRIPT], cwd=HERE, check=False)
        else:
            print(f"[ORCHESTRATOR][WARN] Graph script not found: {GRAPH_SCRIPT}")


if __name__ == "__main__":
    main()
