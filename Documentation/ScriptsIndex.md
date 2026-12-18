# Scripts index

This page lists the executable scripts in the repository and where they are documented. Paths are relative to the repository root. First-party documentation lives in `Documentation/`, with two analysis-specific READMEs inside their folders (`ARTS/TemperatureAnalysis/README.md`, `ARTS/DecisionAnalysis/README.md`). `BaselinesEffectivenessCheck/Lucid/README.md` is the upstream LUCID README.

## Active pipeline

| Script | Role | Documentation |
|---|---|---|
| `ARTS/ARTS.py` | Complete label-free training/evaluation pipeline | [Intro](Intro.md) and the six pipeline pages |
| `ARTS/runner.sh` | Runs the pipeline and all four analyses sequentially, writing one `.log` per script | [Entry points](EntryPoints.md) |

## Analysis drivers

| Script | Role | Documentation |
|---|---|---|
| `ARTS/AblationStudy/ARTS_ablation_study.py` | One-at-a-time ablation of 10 variants | [Ablation study](AblationStudy.md) |
| `ARTS/Sensitivity/run_phase4_plots_sensitivity.py` | Phase 4 calibration, robustness and sensitivity sweeps | [Sensitivity analysis](SensitivityAnalysis.md) |
| `ARTS/TemperatureAnalysis/TemperatureARTS.py` | Vendored copy of `ARTS.py` with `--temperature`, one artifact set per `(tau, seed)` | [Temperature analysis](TemperatureAnalysis.md) |
| `ARTS/TemperatureAnalysis/TemperatureOrchestrator.py` | Runs the 5-point grid at seed 7 (5 trainings), writes the ratio summary and launches the plot | [Temperature analysis](TemperatureAnalysis.md) |
| `ARTS/TemperatureAnalysis/TemperatureRatio.py` | Recomputes the ratio on saved encoders (seed 7), no retraining | [Temperature analysis](TemperatureAnalysis.md) |
| `ARTS/TemperatureAnalysis/TemperatureGraph.py` | Log-x robustness plot (PNG + PDF) and text summary | [Temperature analysis](TemperatureAnalysis.md) |
| `ARTS/DecisionAnalysis/DecisionOrchestrator.py` | Post-hoc sweeps of the quantile threshold and GMM `reg_covar`, no retraining | [Decision analysis](DecisionAnalysis.md) |
| `ARTS/DecisionAnalysis/DecisionGraph.py` | Plots the threshold and GMM sweeps from the saved CSV files | [Decision analysis](DecisionAnalysis.md) |

## Dataset scripts

| Script | Role | Documentation |
|---|---|---|
| `Dataset/ArtsScriptDatasets/doh_script.py` | DoH PCAP $\rightarrow$ `DoHBenign-NonDoH_flows.pkl` | [Dataset scripts](DatasetScripts.md) |
| `Dataset/ArtsScriptDatasets/ms_fromPCAP_script.py` | MetaSploit PCAP $\rightarrow$ `ms_flows.pkl` | [Dataset scripts](DatasetScripts.md) |
| `Dataset/ArtsScriptDatasets/real_script.py` | Real PCAP $\rightarrow$ `realDataset_tls13_flows.pkl` (output not committed) | [Dataset scripts](DatasetScripts.md) |
| `Dataset/ArtsScriptDatasets/tranco_script.py` | Tranco PCAP $\rightarrow$ `TLS13_tranco_flows.pkl` | [Dataset scripts](DatasetScripts.md) |
| `Dataset/ArtsScriptDatasets/cipherspectrum_script.py` | CipherSpectrum PCAP $\rightarrow$ three PKL files | [Dataset scripts](DatasetScripts.md) |
| `Dataset/Analysis/analyzer.py` | Distribution report over all `.pkl` files in `Dataset/Data/` | [Dataset scripts](DatasetScripts.md) |

## Baselines

| Script | Role | Documentation |
|---|---|---|
| `BaselinesEffectivenessCheck/Barradas/C-BEHAV.py` | Decision Tree / Random Forest on the ARTS splits, 7 scenarios | [Baselines](Baselines.md) |
| `BaselinesEffectivenessCheck/Barradas/C-CERT.py` | Certificate-size surrogate with training residual augmentation, 7 scenarios | [Baselines](Baselines.md) |
| `BaselinesEffectivenessCheck/Barradas/arts_obfuscations.py` | Shared module with the ARTS Phase 4 obfuscations and the scenario driver used by both Barradas baselines | [Baselines](Baselines.md) |
| `BaselinesEffectivenessCheck/Barradas/04-C-BEHAV.ipynb` | Historical notebook of the reference C-BEHAV implementation (not part of the ARTS pipeline) | [Baselines](Baselines.md) |
| `BaselinesEffectivenessCheck/Lucid/lucid_cnn.py` | LUCID CNN adapted to ARTS splits, augmented training and robustness scenarios | [Baselines](Baselines.md) |
| `BaselinesEffectivenessCheck/Lucid/lucid_cnn_original.py` | Untouched upstream LUCID CNN | [Baselines](Baselines.md) |
| `BaselinesEffectivenessCheck/Lucid/arts_obfuscations.py` | Literal copy of the ARTS Phase 4 obfuscations used by LUCID | [Baselines](Baselines.md) |
| `BaselinesEffectivenessCheck/Lucid/util_functions.py` | LUCID preprocessing helpers | [Baselines](Baselines.md) |
