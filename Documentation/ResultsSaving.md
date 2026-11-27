# Results and artifacts

Everything produced by a run is tagged with `RUN_TAG = zerolabel_mix0.5_ms7_scgmm2_mean` under the default configuration.

## Output files

| Path | Content |
|---|---|
| `ARTS/TrainedModel_<RUN_TAG>/ARTS_dictionary.pkl` | normalization statistics (`mean_len`, `std_len`, `mean_iat`, `std_iat`), written by Phase 1 of `__main__` |
| `ARTS/TrainedModel_<RUN_TAG>/ARTS_pretrained.pth` | encoder weights from Phase 2 |
| `ARTS/TrainedModel_<RUN_TAG>/ARTS_scorer.pkl` | fitted `BenignRegionScorer.state_dict()`, written by Phase 3 |
| `ARTS/TrainedModel_<RUN_TAG>/ARTS_model.pth` | final detector encoder, written in the saving block of `__main__` |
| `ARTS/TrainedModel_<RUN_TAG>/checkpoints/pretraining_latest.pt` | resumable Phase 2 state, rewritten every `CHECKPOINT_EVERY_EPOCHS` epochs by `run_contrastive_pretraining_with_recycling` |
| `ARTS/Data_<RUN_TAG>/Train.pkl`, `Val.pkl`, `Test.pkl` | exported splits, written by the split-export block of `__main__` |
| `ARTS/TrainingGraphs_<RUN_TAG>/ConfusionMatrices/`, `Distributions/` | Phase 4 plots |

## Exported splits

- `Train.pkl`: `run_tag`, `malicious_mix_fraction`, `mix_seed`, `training_pool`, `train_benign_pool`, `train_malicious_full`, `train_malicious_mixed`, `train_malicious_unused`, per-source dictionaries (`train_malicious_full_by_source`, `mixed_per_source`, `unused_per_source`) and `normalization_stats`.
- `Val.pkl`: `val_benign_from_pool`, `val_malicious_pool`, `val_malicious_ms`.
- `Test.pkl`: `test_benign_from_pool`, `test_malicious_pool`, `test_malicious_ms`.

MetaSploit is the only malicious source in this version, so `val_malicious_ms`/`test_malicious_ms` coincide with the respective pools.

## `ARTS_results.pkl` structure

```python
{
    "run_tag": ...,
    "config": {
        "active_malicious_sources": ["MetaSploit"],
        "malicious_mix_fraction": ..., "mix_seed": ...,
        "epoch_total_flows": ..., "pretrain_batch_size": ...,
        "pretrain_max_epochs": ..., "scoring_method": ...,
        "calibration_mode": ..., "target_fpr": ...,
        "donor_refinement_from_cluster": ...,
    },
    "split_composition": {
        "training_pool_flows": ..., "train_benign_flows": ...,
        "train_malicious_full_flows": ..., "train_malicious_mixed_flows": ...,
        "train_malicious_unused_flows": ..., "realized_malicious_share": ...,
        "available_malicious_by_source": {...}, "mixed_per_source": {...},
        "unused_per_source": {...},
        "val_benign_flows": ..., "val_malicious_flows": ...,
        "test_benign_flows": ..., "test_malicious_flows": ...,
    },
    "phase3_scoring": {
        "selected_method": ..., "validation_auc_selected": ...,
    },
    "phase4_calibration": {
        "mode": ..., "target_fpr": ..., "selected_threshold": ...,
    },
    "phase4_wild_test": {
        "threshold": ...,
        "per_strategy": {"Clean": {...}, "IDP_Dummy": {...}, ...},
    },
}
```

The run ends with the message `ARTS Label-Free Training Pipeline Completed`.
