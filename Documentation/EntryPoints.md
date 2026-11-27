# Entry points

## `ARTS/ARTS.py` - the pipeline

Run it from the `ARTS/` directory because paths such as `../Dataset/...` are resolved relative to the script's own location:

```bash
cd ARTS
python ARTS.py
```

It executes the whole label-free pipeline: setup, normalization, contrastive pre-training, GMM scoring, quantile calibration, seven robustness scenarios and saving. See [Intro](Intro.md) for the phase map.

Configuration is via environment variables (`ARTS_MALICIOUS_MIX_FRACTION`, `ARTS_MIX_SEED`, `ARTS_PRETRAIN_EPOCHS`, `ARTS_TARGET_FPR`, `ARTS_AUG_PROB_MIN/MAX`, `ARTS_DONOR_REFINEMENT_FROM_CLUSTER`, `ARTS_PRETRAIN_CHECKPOINT`) - See [Setup](Setup.md).

## `ARTS/ARTS.ipynb` - notebook copy

A cell-based copy of the same pipeline. It was updated together with `ARTS.py` and remains aligned (same 40 functions/classes, same constants, scorer and `benign_region_quantile` calibration), but all 20 code cells have `execution_count: null` and empty outputs: **no run is recorded**. Use it for inspection or interactive experimentation - use `ARTS.py` for reproducible runs.

## Configuration sweeps

Invoke `python ARTS.py` with the desired environment variables. For a sweep over the mix fraction, set `ARTS_MALICIOUS_MIX_FRACTION` per run. Every run writes to its own `RUN_TAG`-suffixed directories, so configurations do not overwrite each other.
