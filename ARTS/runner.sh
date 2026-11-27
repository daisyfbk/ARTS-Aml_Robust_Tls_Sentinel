#!/bin/bash
set -e

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

run_script() {
    local dir="$1"
    local script="$2"
    echo "[$(date +%T)] Avvio: $dir/$script"
    (cd "$BASE_DIR/$dir" && python "$script" > "${script%.py}.log" 2>&1)
    echo "[$(date +%T)] Fine: $dir/$script"
}

run_script "." "ARTS.py"
run_script "NewTemperatureAnalysis" "NewTemperatureOrchestrator.py"
run_script "NewDecisionAnalysis" "DecisionOrchestrator.py"
run_script "AblationStudy" "ARTS_ablation_study.py"
run_script "Sensitivity" "run_phase4_plots_sensitivity.py"
