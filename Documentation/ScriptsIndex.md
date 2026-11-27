# Scripts index

This page lists every executable script in the repository and where it is documented. Paths are relative to the repository root (`EnvironmentTLS/ARTS/`). All first-party documentation lives in `Documentation/`. The only other Markdown files are the root `README.md` and the untouched upstream `BaselinesEffectivenessCheck/Lucid/README.md`.

## Active pipeline

| Script | Role | Status | Documentation |
|---|---|---|---|
| `ARTS/ARTS.py` | Complete label-free training/evaluation pipeline | **Active entry point** | [Intro](Intro.md) and the six pipeline pages |
| `ARTS/ARTS.ipynb` | Notebook copy of the same pipeline | Up to date, never executed (all cells have `execution_count: null`) | [Entry points](EntryPoints.md) |

## Analysis drivers

| Script | Role | Status | Documentation |
|---|---|---|---|
| `ARTS/AblationStudy/ARTS_ablation_study.py` | One-at-a-time ablation of 8 components | Up to date | [Ablation study](AblationStudy.md) |
| `ARTS/Sensitivity/run_phase4_plots_sensitivity.py` | Phase 4 calibration, robustness and sensitivity sweeps | Up to date | [Sensitivity analysis](SensitivityAnalysis.md) |
| `ARTS/NewTemperatureAnalysis/TemperatureARTS.py` | Vendored copy of `ARTS.py` with `--temperature`, one artifact set per `(tau, seed)` | Up to date | [Temperature analysis](TemperatureAnalysis.md) |
| `ARTS/NewTemperatureAnalysis/NewTemperatureOrchestrator.py` | Runs the 5-point grid + 2 replicates as a robustness check | Up to date | [Temperature analysis](TemperatureAnalysis.md) |
| `ARTS/NewTemperatureAnalysis/NewTemperatureGraph.py` | Log-x robustness plot (PNG + PDF) and text summary | Up to date | [Temperature analysis](TemperatureAnalysis.md) |
| `ARTS/NewDecisionAnalysis/DecisionOrchestrator.py` | Post-hoc sweeps of the quantile threshold and GMM `reg_covar`, no retraining | Up to date | [Decision analysis](DecisionAnalysis.md) |
| `ARTS/NewDecisionAnalysis/DecisionGraph.py` | Plots the threshold and GMM sweeps from the saved CSV files | Up to date | [Decision analysis](DecisionAnalysis.md) |

## Dataset scripts

| Script | Role | Documentation |
|---|---|---|
| `Dataset/ArtsScriptDatasets/doh_script.py` | DoH PCAP $\rightarrow$ `DoHBenign-NonDoH_flows.pkl` | [Dataset scripts](DatasetScripts.md) |
| `Dataset/ArtsScriptDatasets/ms_fromPCAP_script.py` | MetaSploit PCAP $\rightarrow$ `ms_flows.pkl` | [Dataset scripts](DatasetScripts.md) |
| `Dataset/ArtsScriptDatasets/real_script.py` | Real PCAP $\rightarrow$ `realDataset_tls13_flows.pkl` | [Dataset scripts](DatasetScripts.md) |
| `Dataset/ArtsScriptDatasets/tranco_script.py` | Tranco PCAP $\rightarrow$ `TLS13_tranco_flows.pkl` | [Dataset scripts](DatasetScripts.md) |
| `Dataset/ArtsScriptDatasets/cipherspectrum_script.py` | CipherSpectrum PCAP $\rightarrow$ three PKL files | [Dataset scripts](DatasetScripts.md) |
| `Dataset/Analysis/analyzer.py` | Distribution report over all `.pkl` files in `Dataset/Data/` | [Dataset scripts](DatasetScripts.md) |

## Baselines

| Script | Role | Status | Documentation |
|---|---|---|---|
| `BaselinesEffectivenessCheck/Barradas/C-BEHAV.py` | Decision Tree / Random Forest on the zero-label splits, 7 scenarios | Up to date | [Baselines](Baselines.md) |
| `BaselinesEffectivenessCheck/Lucid/lucid_cnn.py` | LUCID CNN adapted to ARTS splits and robustness scenarios | Up to date | [Baselines](Baselines.md) |
| `BaselinesEffectivenessCheck/Lucid/arts_obfuscations.py` | Local copy of the ARTS obfuscations used by LUCID | Up to date | [Baselines](Baselines.md) |
| `BaselinesEffectivenessCheck/Lucid/util_functions.py` | LUCID preprocessing helpers | Up to date | [Baselines](Baselines.md) |
