#!/usr/bin/env python3
"""
NewTemperatureOrchestrator.py

Simplified temperature robustness check for the fully label-free ARTS pipeline.

What changed with respect to the old ../TemperatureAnalysis/TemperatureOrchestrator.py

  * ONE minimal 5-point grid instead of screening (19) + refinement (23).
    The points cover collapse (0.01), the usable low-temperature region
    (0.02, 0.15), F1 degradation (3) and collapse (10).
  * A small REPLICATE block (tau=0.02 and tau=0.15, seeds 13 and 29 in addition
    to the grid seed 7) replaces the refinement phase. It measures the run-to-run
    variability, which is what actually limits any claim about an "optimal"
    tau: the trainer reseeds the augmentation workers with PID+urandom entropy,
    so even identical seeds do not give bit-identical runs.
  * NO argmax ranking and NO significance test. The old result files store
    f1_std = 0 only because they contain a single run per tau; that zero is an
    artifact, not evidence of determinism.
  * Besides Clean F1/AUC, each result carries the mean obfuscation F1 and the
    Full_Combined F1 from `phase4_val_test.per_strategy`, so the summary shows
    the alignment/uniformity trade-off instead of the Clean scenario only.

The zero-label trainer is vendored in this folder as `TemperatureARTS.py` so the
whole analysis is self-contained (it is a copy of the label-free trainer with
`TEMPERATURE` bound at definition time via `--temperature`). Keep it aligned
with `../ARTS.py` when the training pipeline changes.

Usage:
    python NewTemperatureOrchestrator.py

Edit the constants below, then run on the server. Nothing is executed at import.
"""

import glob
import os
import pickle
import re
import shutil
import subprocess
import sys
from collections import defaultdict

import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = HERE  # Self-contained: trainer, artifacts, results all live here.
TRAINER = os.path.join(HERE, "TemperatureARTS.py")
RESULTS_DIR = os.path.join(HERE, "Results")
GRAPH_SCRIPT = os.path.join(HERE, "NewTemperatureGraph.py")

# ---------------------------------------------------------------------------
# Configuration -- edit here, no CLI arguments
# ---------------------------------------------------------------------------
# Minimal 5-point grid: collapse (0.01), usable region (0.02, 0.15), F1 degradation (3), collapse (10).
TEMPERATURE_GRID = [0.01, 0.02, 0.15, 3.00, 10.00]

# Both ends of the usable region are replicated. Seed 7 is already in the grid,
# so the extra runs are (tau, 13) and (tau, 29) for each of the two temperatures
# -> 5 grid + 4 replicates = 9 trainings in total.
REPLICATE_TEMPS = [0.02, 0.15]
REPLICATE_SEEDS = [13, 29]

# Seed used for the plain grid points.
DEFAULT_SEED = 7

# Reference value kept for consistency with the rest of the experiments.
# Not chosen by argmax: the replicated runs at 0.15 have large spread.
DEFAULT_TEMP = 0.15
OPERATING_LOW = 0.02
OPERATING_HIGH = 0.15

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
    """Grid points at DEFAULT_SEED, plus the replicate block (deduplicated)."""
    tasks = [(temp, DEFAULT_SEED) for temp in TEMPERATURE_GRID]
    for temp in REPLICATE_TEMPS:
        for seed in REPLICATE_SEEDS:
            if (temp, seed) not in tasks:
                tasks.append((temp, seed))
    return tasks


def load_results():
    """Read all (tau, seed) results present in RESULTS_DIR."""
    rows = []
    if not os.path.isdir(RESULTS_DIR):
        return rows
    for name in sorted(os.listdir(RESULTS_DIR)):
        match = RESULT_RE.match(name)
        if not match:
            continue
        temp, seed = float(match.group(1)), int(match.group(2))
        with open(os.path.join(RESULTS_DIR, name), "rb") as handle:
            res = pickle.load(handle)
        if not isinstance(res, dict) or res.get("architecture", "fewshot") != "zerolabel":
            continue
        per_strat = res.get("phase4_val_test", {}).get("per_strategy", {})
        obf_f1s = [m["f1"] for k, m in per_strat.items() if k != "Clean"]
        rows.append({
            "temp": temp,
            "seed": seed,
            "f1": float(res.get("f1_mean", np.nan)),
            "auc": float(res.get("auc_mean", np.nan)),
            "obf_f1": float(np.mean(obf_f1s)) if obf_f1s else float("nan"),
            "comb_f1": float(per_strat.get("Full_Combined", {}).get("f1", np.nan)),
        })
    return rows


def summarize(rows):
    """Group by temperature and compute mean +/- sample std across seeds."""
    by_temp = defaultdict(list)
    for row in rows:
        by_temp[row["temp"]].append(row)

    summary = []
    for temp, items in sorted(by_temp.items()):
        n = len(items)

        def moments(key):
            values = np.asarray([item[key] for item in items], dtype=float)
            return (float(np.mean(values)),
                    float(np.std(values, ddof=1)) if n > 1 else float("nan"))

        f1_mean, f1_std = moments("f1")
        auc_mean, auc_std = moments("auc")
        obf_mean, obf_std = moments("obf_f1")
        comb_mean, comb_std = moments("comb_f1")
        summary.append({
            "temp": temp,
            "n_runs": n,
            "seeds": sorted(item["seed"] for item in items),
            "f1_mean": f1_mean,
            "f1_std": f1_std,
            "auc_mean": auc_mean,
            "auc_std": auc_std,
            "obf_mean": obf_mean,
            "obf_std": obf_std,
            "comb_mean": comb_mean,
            "comb_std": comb_std,
        })
    return summary


def write_csv(summary, path):
    with open(path, "w", newline="") as handle:
        handle.write(
            "temperature,n_runs,seeds,f1_mean,f1_std,auc_mean,auc_std,"
            "obf_mean,obf_std,comb_mean,comb_std\n"
        )
        for row in summary:
            seeds = ";".join(str(seed) for seed in row["seeds"])
            handle.write(
                f"{row['temp']:.4g},{row['n_runs']},{seeds},"
                f"{row['f1_mean']:.6f},{row['f1_std']:.6f},"
                f"{row['auc_mean']:.6f},{row['auc_std']:.6f},"
                f"{row['obf_mean']:.6f},{row['obf_std']:.6f},"
                f"{row['comb_mean']:.6f},{row['comb_std']:.6f}\n"
            )


def fmt(value):
    return "   -   " if np.isnan(value) else f"{value:.4f}"


def print_summary(summary):
    print("\n" + "=" * 104)
    print("TEMPERATURE ROBUSTNESS CHECK (not an optimum search)")
    print("F1/AUC = Clean scenario on validation; obf = mean of the 6 obfuscation scenarios; comb = Full_Combined.")
    print("Threshold: label-free benign_region_quantile. std is ' - ' for single-run temperatures (see n_runs).")
    print("=" * 104)
    print(
        f"  {'tau':<8}{'n':<4}{'F1 mean':<11}{'F1 std':<9}{'AUC mean':<11}{'AUC std':<9}"
        f"{'Obf F1':<11}{'Obf std':<9}{'Comb F1':<11}{'Comb std':<9}"
    )
    for row in summary:
        print(
            f"  {row['temp']:<8}{row['n_runs']:<4}"
            f"{row['f1_mean']:<11.4f}{fmt(row['f1_std']):<9}"
            f"{row['auc_mean']:<11.4f}{fmt(row['auc_std']):<9}"
            f"{row['obf_mean']:<11.4f}{fmt(row['obf_std']):<9}"
            f"{row['comb_mean']:<11.4f}{fmt(row['comb_std']):<9}"
        )
    print("-" * 104)
    print(f"  Usable operating region: [{OPERATING_LOW}, {OPERATING_HIGH}]  |  "
          f"reported default tau={DEFAULT_TEMP} (representative, not argmax)")
    print("  The never-seen test pool is untouched. No Friedman/Wilcoxon test: "
          "there are no paired repetitions to compare.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    tasks = build_tasks()
    if not SKIP_TRAINING:
        print(f"[ORCHESTRATOR] {len(tasks)} runs planned "
              f"({len(TEMPERATURE_GRID)} grid + "
              f"{len(tasks) - len(TEMPERATURE_GRID)} extra replicates)")
        for index, (temp, seed) in enumerate(tasks, start=1):
            print(f"\n[{index}/{len(tasks)}] tau={temp}, seed={seed}")
            run_temperature(temp, seed)
    else:
        print("[ORCHESTRATOR] SKIP_TRAINING=True: using existing results only")

    rows = load_results()
    if not rows:
        print("[ORCHESTRATOR][ERROR] No usable zero-label results found. Nothing to summarize.")
        return

    summary = summarize(rows)
    csv_path = os.path.join(HERE, "temperature_robustness_summary.csv")
    write_csv(summary, csv_path)
    print_summary(summary)
    print(f"\n[ORCHESTRATOR] CSV saved to {csv_path}")

    if GENERATE_PLOT and os.path.isfile(GRAPH_SCRIPT):
        print("[ORCHESTRATOR] Generating the summary plot ...")
        subprocess.run([sys.executable, GRAPH_SCRIPT], check=True)


if __name__ == "__main__":
    main()
