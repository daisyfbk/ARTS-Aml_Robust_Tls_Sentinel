"""
TemperatureGraph.py

Plots F1 / AUC vs. InfoNCE temperature (tau) from whatever result files are
present in Results_eval_temp/. The set of tested temperatures is discovered
from disk rather than hardcoded, so this script works unchanged no matter
which grid produced the results (any mix of coarse/fine, log-spaced/linear
values).

X-axis note
-----------
A temperature sweep can mix widely different sampling densities (e.g. a
coarse pass across several orders of magnitude plus a finer pass zoomed
into one region). Plotting such a grid against its true numeric value would
misrepresent it either way: a linear axis crushes the coarse, low-value
points together, while a log axis crushes a densely-sampled region back
together too. This script instead plots each tested temperature at an
evenly spaced position (by rank), with the actual tau value shown in the
tick label -- this stays correct and readable regardless of how uneven the
underlying grid is.
"""

import glob
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = "Results_eval_temp"


def discover_temperatures(results_dir):
    """Find every results_eval_temp_{tau}.pkl file in results_dir and
    return the tau values it contains, sorted ascending."""
    temps = []
    for path in glob.glob(os.path.join(results_dir, "results_eval_temp_*.pkl")):
        name = os.path.basename(path)
        stem = name[len("results_eval_temp_"):-len(".pkl")]
        try:
            temps.append(float(stem))
        except ValueError:
            print(f"Warning: could not parse a temperature from '{name}', skipping.")
    return sorted(set(temps))


def load_one(temp, results_dir):
    file_path = os.path.join(results_dir, f"results_eval_temp_{temp}.pkl")
    with open(file_path, "rb") as f:
        return pickle.load(f)


def extract_f1_min_max(res):
    """Prefer explicit f1_min/f1_max; otherwise derive them from a list of
    per-repetition values; otherwise fall back to mean +/- std."""
    if "f1_min" in res and "f1_max" in res:
        return res["f1_min"], res["f1_max"]

    for key in ("f1_values", "f1_list", "f1s", "f1_scores"):
        vals = res.get(key)
        if isinstance(vals, (list, tuple, np.ndarray)) and len(vals) > 0:
            return float(np.min(vals)), float(np.max(vals))

    f1_mean, f1_std = res.get("f1_mean"), res.get("f1_std")
    if f1_mean is not None and f1_std is not None:
        return float(max(0.0, f1_mean - f1_std)), float(min(1.0, f1_mean + f1_std))

    return 0.0, 0.0


temperatures = discover_temperatures(RESULTS_DIR)

if not temperatures:
    raise SystemExit(
        f"No result files found in '{RESULTS_DIR}/'. Run the tuning "
        f"pipeline first, then re-run this script."
    )

f1_means, f1_stds, f1_mins, f1_maxs, auc_means = [], [], [], [], []
summary_rows = []

for temp in temperatures:
    res = load_one(temp, RESULTS_DIR)

    f1_mean = res.get("f1_mean", 0)
    f1_std = res.get("f1_std", 0)
    f1_min, f1_max = extract_f1_min_max(res)
    auc_mean = res.get("auc_mean", 0)

    f1_means.append(f1_mean)
    f1_stds.append(f1_std)
    f1_mins.append(f1_min)
    f1_maxs.append(f1_max)
    auc_means.append(auc_mean)
    summary_rows.append((temp, f1_mean, f1_min, f1_max, auc_mean))

# Evenly spaced positions on the x-axis; actual tau values go in the tick
# labels (see the X-axis note above for why -- handles non-uniform grids
# correctly, unlike plotting directly against the numeric tau value).
positions = np.arange(len(temperatures))

plt.figure(figsize=(max(8, 0.35 * len(temperatures)), 5))

plt.errorbar(positions, f1_means, yerr=f1_stds, fmt='-o', color='blue',
             linewidth=2, elinewidth=1.5, capsize=4, label='Mean F1-Score (± Std. Dev.)')

plt.plot(positions, auc_means, '-s', color='green', linewidth=2, label='Mean AUC')

plt.title(r'Sensitivity Analysis of Temperature ($\tau$) on Detection Performance',
          fontsize=12, fontweight='bold')
plt.xlabel(r'Temperature Value ($\tau$)', fontsize=10)
plt.ylabel('Metric Score', fontsize=10)
plt.xticks(positions, [str(t) for t in temperatures], rotation=45, ha='right')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(loc='lower right')
plt.tight_layout()

plt.savefig("temperature_sensitivity_analysis.png", dpi=300)
plt.show()

txt_path = "temperature_sensitivity_analysis.txt"
with open(txt_path, "w", encoding="utf-8") as f:
    f.write("temperature\tF1\tAUC\n")
    for temp, f1_value, f1_min, f1_max, auc_value in summary_rows:
        f.write(f"{temp}\t{f1_value:.6f} ({f1_min:.6f}-{f1_max:.6f})\t{auc_value:.6f}\n")

print("Performance plot generated and saved successfully")
print(f"Summary text file saved successfully at {txt_path}")
