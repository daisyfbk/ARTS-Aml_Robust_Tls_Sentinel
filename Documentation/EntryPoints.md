# Entry points

## `ARTS/ARTS.py` - the pipeline

Run it from the `ARTS/` directory because dataset paths such as `../Dataset/...` are resolved relative to the working directory:

```bash
cd ARTS
python ARTS.py
```

It executes the whole label-free pipeline: setup, normalization, contrastive pre-training, GMM scoring, quantile calibration, seven robustness scenarios and saving. See [Intro](Intro.md) for the phase map.

Configuration is via environment variables (`ARTS_MALICIOUS_MIX_FRACTION`, `ARTS_MIX_SEED`, `ARTS_PRETRAIN_EPOCHS`, `ARTS_TARGET_FPR`, `ARTS_AUG_PROB_MIN/MAX`, `ARTS_DONOR_REFINEMENT_FROM_CLUSTER`, `ARTS_PRETRAIN_CHECKPOINT`) - See [Setup](Setup.md).

## `ARTS/runner.sh` - sequential driver

Runs `ARTS.py` and then the four analysis drivers (temperature, decision, ablation and sensitivity) in order, writing a `.log` file next to each script. Launch it from `ARTS/`:

```bash
cd ARTS
bash runner.sh
```

Use the individual commands below when only one analysis is needed.

## Analysis drivers

```bash
cd ARTS/NewTemperatureAnalysis && python NewTemperatureOrchestrator.py
cd ../NewDecisionAnalysis && python DecisionOrchestrator.py
cd ../AblationStudy && python ARTS_ablation_study.py
cd ../Sensitivity && python run_phase4_plots_sensitivity.py
```

See [temperature](TemperatureAnalysis.md), [decision](DecisionAnalysis.md), [ablation](AblationStudy.md) and [sensitivity](SensitivityAnalysis.md) for configuration and outputs.

## Configuration sweeps

Invoke `python ARTS.py` with the desired environment variables. For a sweep over the mix fraction, set `ARTS_MALICIOUS_MIX_FRACTION` per run. Every run writes to its own `RUN_TAG`-suffixed directories, so configurations do not overwrite each other.
