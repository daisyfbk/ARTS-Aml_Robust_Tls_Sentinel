"""
TemperatureOrchestratorV2.py

Three-phase InfoNCE temperature (tau) tuning pipeline for ARTS:

  Phase 1 - SCREENING   : run a log-spaced grid of 19 temperature values (coarse pass, cheap, covers every order of magnitude)
  Phase 2 - REFINEMENT  : densify the mid-to-high tau region (0.40 - 1.50, step 0.05) where InfoNCE temperature tuning typically yields its best, most stable performance
  Phase 3 - SIGNIFICANCE: Friedman omnibus test + Holm-Bonferroni-corrected pairwise Wilcoxon signed-rank tests vs. the best candidate, using the per-repetition F1 scores

Notes
-----
- Repetitions are seeded by index (np.random.seed(rep) / random.seed(rep) / torch.manual_seed(rep), rep = 0..N_REPETITIONS-1) IDENTICALLY across every temperature run in TemperatureARTS.py. That means repetition i under one tau uses the exact same few-shot sample as repetition i under any other tau -> the 100 per-repetition F1 scores are PAIRED across temperatures, which is exactly what Wilcoxon signed-rank / Friedman need to be valid.

- Already-present result files are skipped (not re-run), so overlapping values between the screening and refinement grids (0.50 and 0.70) cost nothing extra, and the whole pipeline is safe to re-launch after a partial/interrupted run.
"""

import glob
import os
import pickle
import shutil
import subprocess
import sys

import numpy as np
from scipy import stats

# ---------------------------------------------------------------------------
# Configuration -- edit these constants directly, no CLI arguments
# ---------------------------------------------------------------------------

SCRIPT_NAME = "TemperatureARTS.py"
RESULTS_DIR = "Results_eval_temp"

# Phase 1: log-spaced screening grid (one order of magnitude granularity, denser where InfoNCE temperature is known to be sensitive: low tau)
SCREENING_GRID = [0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.125, 0.15, 0.20, 0.30, 0.50, 0.70, 1.00, 1.50, 2.00, 3.00, 5.00, 7.00, 10.0]

# Phase 2: refinement window around the region where InfoNCE contrastive losses tend to plateau at their best, most stable performance
REFINEMENT_LOW = 0.4
REFINEMENT_HIGH = 1.5
REFINEMENT_STEP = 0.05

# Phase 3: how many top candidates (by mean F1) enter the statistical test, and the significance threshold for the Holm-Bonferroni-corrected tests
TOP_K_FOR_STATS = 5
ALPHA = 0.05

# Set to True to re-run a temperature even if its result file already exists
FORCE_RERUN = False

# Set to True to skip phases 1-2 entirely and only summarize/test whatever result files are already present in RESULTS_DIR
SKIP_TRAINING = False


# ---------------------------------------------------------------------------
# Phase 1 & 2: running the grid
# ---------------------------------------------------------------------------

def result_path(temp):
    return os.path.join(RESULTS_DIR, f"results_eval_temp_{temp}.pkl")


def run_temperature(temp):
    """Launch TemperatureARTS.py for a single temperature value, unless a result is already on disk (see FORCE_RERUN). Moves the produced .pkl into RESULTS_DIR"""
    dest = result_path(temp)
    if os.path.exists(dest) and not FORCE_RERUN:
        print(f"[ORCHESTRATOR] tau={temp}: result already present at {dest}, skipping")
        return True

    print(f"\n[ORCHESTRATOR] Launching the model with TEMPERATURE = {temp}")
    cmd = [sys.executable, SCRIPT_NAME, "--temperature", str(temp)]
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"[ORCHESTRATOR][ERROR] Training failed for temperature {temp}: {e}")
        return False

    produced = f"results_eval_temp_{temp}.pkl"
    if not os.path.exists(produced):
        print(f"[ORCHESTRATOR][WARNING] Expected output '{produced}' not found after run")
        return False

    os.makedirs(RESULTS_DIR, exist_ok=True)
    shutil.move(produced, dest)
    print(f"[ORCHESTRATOR] Completed tau={temp}. Results moved to {dest}")
    return True


def run_grid(grid):
    completed = []
    for temp in grid:
        if run_temperature(temp):
            completed.append(temp)
        else:
            print(f"[ORCHESTRATOR] Continuing despite failure at tau={temp}")
    return completed


def build_refinement_grid():
    n_steps = int(round((REFINEMENT_HIGH - REFINEMENT_LOW) / REFINEMENT_STEP))
    return [round(REFINEMENT_LOW + i * REFINEMENT_STEP, 3) for i in range(n_steps + 1)]


# ---------------------------------------------------------------------------
# Loading & summarizing results
# ---------------------------------------------------------------------------

def load_results(temp):
    path = result_path(temp)
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def discover_all_results():
    """Pick up every result file present in RESULTS_DIR, not just the ones run in this session"""
    temps = []
    for path in glob.glob(os.path.join(RESULTS_DIR, "results_eval_temp_*.pkl")):
        name = os.path.basename(path)[len("results_eval_temp_"):-len(".pkl")]
        try:
            temps.append(float(name))
        except ValueError:
            continue
    return sorted(set(temps))


def summarize(temps):
    rows = []
    for t in temps:
        res = load_results(t)
        if res is None or "f1_scores" not in res:
            continue
        f1_scores = np.asarray(res["f1_scores"], dtype=float)
        rows.append({
            "temp": t,
            "f1_mean": float(f1_scores.mean()),
            "f1_std": float(f1_scores.std()),
            "auc_mean": float(res.get("auc_mean", np.nan)),
            "f1_scores": f1_scores,
        })
    rows.sort(key=lambda r: r["f1_mean"], reverse=True)
    return rows


def print_summary_table(rows, title):
    print(f"\n{title}")
    print(f"  {'tau':<8}{'F1 mean':<12}{'F1 std':<12}{'AUC mean':<10}")
    for r in rows:
        print(f"  {r['temp']:<8}{r['f1_mean']:<12.4f}{r['f1_std']:<12.4f}{r['auc_mean']:<10.4f}")


# ---------------------------------------------------------------------------
# Phase 3: statistical significance
# ---------------------------------------------------------------------------

def holm_bonferroni(pvals, alpha):
    """Minimal Holm-Bonferroni step-down correction (no extra dependency)"""
    m = len(pvals)
    order = np.argsort(pvals)
    corrected = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min((m - rank) * pvals[idx], 1.0)
        running_max = max(running_max, adj)
        corrected[idx] = running_max
    reject = corrected < alpha
    return reject, corrected


def statistical_comparison(rows):
    top_k, alpha = TOP_K_FOR_STATS, ALPHA
    top = rows[:top_k]
    if len(top) < 2:
        print("\n[ORCHESTRATOR] Not enough candidates for a statistical comparison")
        return

    print("\n" + "=" * 72)
    print(f"PHASE 3 - STATISTICAL SIGNIFICANCE (top {len(top)} candidates by mean F1)")
    print("=" * 72)
    print_summary_table(top, "Candidates entering the test:")

    # All runs share N_REPETITIONS=100 with rep-indexed seeding, so scores
    # across temperatures are paired sample-by-sample. Truncate defensively
    # to the shortest length in case any run used a different repetition count.
    n_reps = min(len(r["f1_scores"]) for r in top)
    matched = [r["f1_scores"][:n_reps] for r in top]

    friedman_stat, friedman_p = stats.friedmanchisquare(*matched)
    print(f"\nFriedman test (paired, non-parametric, {n_reps} repetitions): "f"statistic={friedman_stat:.3f}, p={friedman_p:.4g}")

    if friedman_p >= alpha:
        print(f"  -> No significant difference among the top {len(top)} candidates "f"(p >= {alpha})")
        print("     Any of these temperatures is statistically defensible; choose on other grounds (lowest std, closest to a literature default, etc.)")
        return

    print(f"  -> Significant difference detected (p < {alpha}). Running pairwise "f"post-hoc tests against the best candidate")

    best = top[0]
    pvals, others = [], []
    for r in top[1:]:
        _, p = stats.wilcoxon(best["f1_scores"][:n_reps], r["f1_scores"][:n_reps])
        pvals.append(p)
        others.append(r["temp"])

    reject, corrected = holm_bonferroni(pvals, alpha)
    print(f"\nPairwise Wilcoxon signed-rank vs. best (tau={best['temp']}), "
          f"Holm-Bonferroni corrected:")
    for temp_other, p_raw, p_corr, rej in zip(others, pvals, corrected, reject):
        verdict = "significantly worse" if rej else "not distinguishable from best"
        print(f"  tau={temp_other:<8} p_raw={p_raw:.4g}  p_corrected={p_corr:.4g}  -> {verdict}")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    if not SKIP_TRAINING:
        print("=" * 72)
        print("PHASE 1 - SCREENING (log-spaced grid, 13 points)")
        print("=" * 72)
        run_grid(SCREENING_GRID)

        print("\n" + "=" * 72)
        print(f"PHASE 2 - REFINEMENT ({REFINEMENT_LOW}-{REFINEMENT_HIGH}, "f"step {REFINEMENT_STEP})")
        print("=" * 72)
        run_grid(build_refinement_grid())
    else:
        print("[ORCHESTRATOR] SKIP_TRAINING=True: using existing results only")

    all_temps = discover_all_results()
    all_rows = summarize(all_temps)

    if not all_rows:
        print("[ORCHESTRATOR][ERROR] No usable results found. Nothing to summarize")
        return

    print_summary_table(all_rows, "\nCombined results across all available temperatures (sorted by mean F1):")

    statistical_comparison(all_rows)

    best = all_rows[0]
    print("\n" + "=" * 72)
    print("PIPELINE COMPLETE")
    print("=" * 72)
    print(f"Best mean F1: tau={best['temp']} "f"(F1={best['f1_mean']:.4f}±{best['f1_std']:.4f}, AUC={best['auc_mean']:.4f})")
    print(f"Results are in '{RESULTS_DIR}/', ready for TemperatureGraph.py unmodified")

if __name__ == "__main__":
    main()