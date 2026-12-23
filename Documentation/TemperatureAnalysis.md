# Temperature analysis

The orchestrator selects the temperature with the highest mean contrastive ratio on unlabelled validation flows. It trains one encoder per candidate (0.01, 0.02, 0.15, 3 and 10). In the paper, **τ = 0.15** achieved the highest ratio (0.7205), followed by τ = 0.02 (0.7107). Selection uses neither F1 nor ROC-AUC.

| File | Description |
|---|---|
| `TemperatureARTS.py` | Vendored copy of `ARTS.py` with `--temperature`; writes one tagged artifact set and `results_eval_temp_<tau>.pkl` per run |
| `TemperatureOrchestrator.py` | Runs the five grid points at seed 7, collects `label_free_ratio`, writes the summary CSV and launches the plot script |
| `TemperatureRatio.py` | Recomputes the same ratio on already saved encoders (seed 7), for cross-checking without retraining |
| `TemperatureGraph.py` | Produces the log-x plot (PNG + PDF) and a text summary |

Run the driver from its own folder:

```bash
cd ARTS/TemperatureAnalysis
python TemperatureOrchestrator.py
```

## Selection metric

```
ratio = s(x,x') / (mean_y s(x,y) + mean_y s(x',y)),   s = (1+cos)/2
```

`x` and `x'` are L2-normalized encoder embeddings of a flow and its augmented view. Each mean includes both views of the other 255 flows in the batch (510 negatives). The evaluator shuffles the validation flows with seed 12345 and averages the per-flow ratios over complete batches. With 12,000 validation flows, 46 batches of 256 contribute 11,776 ratios. The remaining 224 flows are excluded only from this calculation.

## Driver behaviour

The orchestrator is self-contained: paths are resolved relative to its own
location. It calls the trainer via `subprocess` with `ARTS_MIX_SEED=7`, then moves
the produced `.pkl` into `Results/results_eval_temp_<tau>_s7.pkl`. Only the
`DEFAULT_SEED = 7` files are read, so older replicate files (`_s13`, `_s29`) still
on disk are ignored, as are records without a valid `label_free_ratio`. The plan is **5 trainings**, one per grid point:
`TEMPERATURE_GRID = [0.01, 0.02, 0.15, 3.00, 10.00]`. No cross-seed mean or
standard deviation is computed.

`FORCE_RERUN = False`, `SKIP_TRAINING = False`, `GENERATE_PLOT = True`.
Existing result files are skipped, so re-launching after an interruption is safe.
`FORCE_RERUN = True` removes the matching `.pkl` and `TrainedModel_*`, `Data_*` and
`TrainingGraphs_*` folders before retraining; `SKIP_TRAINING = True` only rebuilds
the summary and the plot. Because augmentation workers reseed from PID and
`urandom`, identical seeds are not bit-identical runs.

## Outputs

- `Results/results_eval_temp_<tau>_s7.pkl`: compatibility record with `label_free_ratio`;
- `temperature_robustness_summary.csv`: columns `temperature,seed,ratio`;
- `temperature_robustness.{png,pdf,txt}`: log-x plot and compact summary.

The graph script reads the CSV if present, otherwise the individual `.pkl` files.
With a single seed it draws five single-run points and no error bars.

## Cross-check

```bash
cd ARTS/TemperatureAnalysis && python TemperatureRatio.py
```

It writes `temperature_ratio.csv` with the same schema from the saved
`ARTS_pretrained.pth` checkpoints. The two CSVs should agree for all five
temperatures when computed on the same encoders; differences mean the encoders
were retrained in between.
