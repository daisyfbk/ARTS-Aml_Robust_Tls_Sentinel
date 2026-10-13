# Robustness Test
This stage is executed after the few-shot fine-tuning and its scope is to evaluate the robustness of the model against obfuscation techniques and its zero-day generalization on a never-seen test pool. The dedicated wild test is no longer run: it is the standard no-obfuscation test that now provides the zero-day evaluation.

- It is loaded the best model from the few-shot fine-tuning phase with `best_model = ARTSModel().to(DEVICE); best_model.load_state_dict(best_model_state)`


## Robustness evaluation (Lines 2143–2220)

### Never-seen test pool construction (Lines 2145–2150)
``` python
np.random.seed(0)   # fixed seed: same test set for all obfuscations (fair comparison)
test_flows  = test_benign_from_pool + test_malicious_pool
test_labels = [0] * len(test_benign_from_pool) + [1] * len(test_malicious_pool)
```
- `test_benign_from_pool`: 10k benign flows reserved in the setup phase (Lines 222–228), disjoint from pre-training and few-shot, and never used even in IBP.
- `test_malicious_pool`: 2k DoH + MetaSploit flows reserved BEFORE few-shot with fixed seed 0 (deterministic allocation, Lines 258–284), removed from both the few-shot and the pre-training pools.

Both benign and malicious test flows have NEVER been seen by the model in any phase (pre-training, few-shot support, or query scoring during the repetitions). The fixed seed ensures that all 6 tests (clean + 5 obfuscations) operate on the exact same test set: thus, the differences in metrics are attributable only to the obfuscation.

### Threshold calibration (Lines 2152–2206)
**Context**: The default threshold of 0.5 used in the few-shot fine-tuning phase is not optimal in a highly imbalanced regime
Here, a threshold is calibrated with a target precision constraint $≥ 0.95$ on the complete labeled pool (not just on the support)

Steps:
1. `calib_sams_gpu = labeled_flows_normalized.to(DEVICE)` $\rightarrow$ the entire few-shot pool in VRAM; `calib_labels_gpu` likewise.
2. `best_model.eval()`, loop on batches of $256$ with `no_grad` + `autocast` $\rightarrow$ `forward_classifier` $\rightarrow$ `softmax` $\rightarrow$ `probs[:,1]` accumulated on CPU
3. `target_precision` and `min_threshold` read from env (`ARTS_CALIB_TARGET_PRECISION` default $0.95$, `ARTS_CALIB_MIN_THRESHOLD` default $0.5$) $\rightarrow$ parameterizable without touching the code
4. `find_best_threshold(...)`

## Find the best threshold (Lines 1461–1518)
It is a 3-level strategy:
1. `precision_recall_curve(labels, probs)` $\rightarrow$ curve of precision and recall varying the threshold
2. Discard the first point (index alignment with thresholds)
3. `valid = (precision ≥ 0.95) & (threshold ≥ 0.5)`:
    - If there are valid thresholds → choose the one with max recall among those that satisfy the constraint (method "max-recall-at-target-precision"). Priority to precision (few FP), but within the constraint maximize recall
    - If no threshold satisfies the constraint $\rightarrow$ fallback to the point with max F1 of the PR curve (method "fallback-max-f1-pr")
4. With the chosen threshold, calculate confusion matrix, precision, recall, f1 and compile the info dict (method, threshold, metrics, TP/FP/FN/TN, n_points)

Return `(best_t, info)`

After calibration: delete tensors + `empty_cache()`; log method/threshold/precision/recall/F1/FP/FN; if `ENABLE_PLOTS` $\rightarrow$ `plot_pr_curve(...)` (curve with the selected point highlighted) and `plot_confusion_matrix(..., "Calibration_Phase3")`

## Complete test with obfuscations (Lines 1755-1842)
``` python
benign_pool = build_benign_pool(background_traffic, num_samples=100)
complete_test(best_model, test_flows, test_labels, normalization_stats,
              benign_pool, worker_handshake_pool, threshold=calibrated_threshold, graph_dir=...)
```

Helper `_obfuscate_and_eval(strategy, obfuscate_fn)`:
1. For each flow: if label == 1 apply `obfuscate_fn(flow)`, otherwise leave it intact → only malicious flows are obfuscated (benign flows retain the original features, as a real attacker would do).
2. `precompute_normalized_flows` (CPU multiproc) → tensor → GPU.
3. `evaluate_behaviour_matrices` with the calibrated threshold, `return_probs=True` if plots are active.
4. Plot: `plot_scenario_distributions` (global/benign/malicious histograms with threshold line) + `plot_confusion_matrix`.
5. Cleanup: `del` + `empty_cache()` before the next strategy
(6 datasets in VRAM in a row → risk of OOM).
The 6 tests:

|   | Strategy | Function | Parameters |
|---|----------|----------|------------|
| 1 | Clean | none | — |
| 2 | IDP (Dummy Packets) | `obfuscate_flow_idp` | q = 0.3, `fake_ack` / `fake_fragment` |
| 3 | APR (Altered Packet Rate) | `obfuscate_flow_apr` | IAT × factor ∈ [0.5, 1.5] |
| 4 | INP (Noise Injection) | `obfuscate_flow_inp` | p = 0.5, length ±50 B, IAT ±0.01 s |
| 5 | IBP (Benign Packets) | `obfuscate_flow_ibp` | p_b = 0.3, skip if `benign_pool` empty |
| 6 | Handshake Morphing | `obfuscate_flow_handshake_padding` | First 8 packets padded to benign profile, skip if pool empty |

The obfuscations operate on the raw flow (dict of packets) BEFORE normalization, replicating §VI-E of the paper. 
IDP/APR/INP/IBP/Handshake have been seen in detail in Phase 1-2: here they are reused for inference, with the same thresholds.

# Phase 4b - Zero-day evaluation via the clean test
The dedicated wild test is no longer run. Zero-day generalization is now provided by the **Clean (no-obfuscation)** scenario of `complete_test` (Lines 1797–1807), evaluated on the never-seen test pool of Phase 4a:

- `test_benign_from_pool`: 10k benign flows reserved in the setup (Lines 222–228), disjoint from training, pre-training and few-shot, and never used even in IBP.
- `test_malicious_pool`: 2k DoH + MetaSploit flows reserved BEFORE few-shot with fixed seed 0, removed from both the few-shot and pre-training pools.

Since both benign and malicious test flows are never seen by the model in any phase, the Clean scenario measures the true generalization to never-seen traffic. It is computed inside `complete_test` and reported as `Clean` in `ARTS_results.pkl` under `phase4_wild_test`, together with the 5 obfuscation strategies.

`evaluate_flows_batched` (Lines 1584–1641) is still defined as the anti-OOM utility for huge sets (chunks of 5000 flows), but it is no longer called by the pipeline.