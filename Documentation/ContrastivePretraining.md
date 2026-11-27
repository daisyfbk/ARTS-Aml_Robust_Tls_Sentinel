# Contrastive pre-training

This phase trains the encoder with an NT-Xent objective on pairs of views of the **same** flow. No label is passed to the loss. The relevant code is:

- model: `ARTSModel`;
- architecture helpers: `PositionalEncoding`, `DynamicBehaviourGenerator`;
- raw-flow augmentation: `find_tls13_handshake_end` through `c2_aware_augmentation_k20`;
- multiprocessing augmentation: `augmented_normalized_worker`, `precompute_augmented_normalized_flows`;
- training loop: `run_contrastive_pretraining_with_recycling`, with `contrastive_loss` and `EarlyStopping`;
- main call: Phase 2 of `__main__`.

If `TrainedModel_<RUN_TAG>/ARTS_pretrained.pth` already exists, the whole phase is skipped and the weights are loaded.

## 1. Sampling: one label-free pool, one sampler

```python
training_pool = train_benign_pool + train_malicious_mixed
sampler = CyclicFlowSampler(training_pool, seed=42)
flows_per_epoch = (12500 // 256) * 256 = 12288
```

`CyclicFlowSampler` draws distinct flows until the pool is exhausted, then reshuffles. If the pool is smaller than 12288, the epoch reuses flows and prints a `NOTE`. The malicious share of each epoch mirrors the configured mix fraction (reported for diagnostics using ground-truth object IDs, never used for training).

## 2. Architecture

`ARTSModel` provides three modules:

```
(N, 20, 3) - DynamicBehaviourGenerator -> (N, 20, 100)
           - global max pooling -> (N, 100)
           - encoder_mlp -> (N, 512)   h
           - projection_head -> (N, 128)   z   (contrastive only)
```

- `DynamicBehaviourGenerator`: linear projection `3 $\rightarrow$ 32 $\rightarrow$ 100` (GELU + LayerNorm), sinusoidal `PositionalEncoding`, 4 Transformer layers with 10 heads and dropout 0.1.
- Global max pooling over the 20 packet positions in `forward_encoder` makes the representation position-invariant, hence robust to inserted packets.
- `encoder_mlp`: `Linear(100$\rightarrow$512)`, LayerNorm, ReLU, Dropout(0.2).
- `projection_head`: `Linear(512$\rightarrow$256)`, ReLU, `Linear(256$\rightarrow$128)`. It is discarded after pre-training.

## 3. Augmentation pipeline

Augmentation happens on **raw packets before normalization**, so the model sees realistic protocol-compliant transformations.

### Protocol helpers

`find_tls13_handshake_end`, `has_completed_tls13_handshake`, `is_immutable_record`, `_sample_realistic_ch_length`, `_coalesce_handshake_records`, `split_tls13_record_multi` and `merge_consecutive_tls13_records` implement TLS 1.3 record detection, handshake record coalescing/splitting/merging and realistic ClientHello sizes. `BENIGN_SIZE_BUCKETS` is used for length padding and Inner Plaintext morphing.

### Strategies

| Strategy | Function | Current parameters |
|---|---|---|
| Intelligent Dummy Packets | `obfuscate_flow_idp` | `q = 0.45`; TLS 1.3 NewSessionTicket-like records and bursts with `close_notify` |
| Altered Packet Rate | `obfuscate_flow_apr` | log-factor in `[0.05, 12.0]` - compression, dilation and multi-scale regimes |
| Noise / length morphing | `obfuscate_flow_inp` | `p = 0.75`; zero-padding of Inner Plaintext to size buckets |
| Benign packet insertion | `obfuscate_flow_ibp` | `p_b = 0.45`, bursts of 1–3 packets from the donor pool |
| Handshake morphing | `obfuscate_flow_handshake_padding` | RFC 7685 ClientHello padding, S2C split/coalesce, CCS toggle, chaff |
| Full combined | `obfuscate_flow_combined` | applies HPO, IDP, APR, INP, IBP in sequence |
| C2-aware base view | `c2_aware_augmentation_k20` | protocol-compliant handshake/data-zone transformation scaled by the batch activation probability |

### Worker and per-batch activation

`augmented_normalized_worker(task)` receives `(flow, act_prob)`. A fresh probability is drawn per batch:

```python
aug_rng = np.random.default_rng(MIX_SEED + epoch * 1000)
batch_act_probs = aug_rng.uniform(AUG_PROB_MIN, AUG_PROB_MAX, size=n_batches_target)
```

with `AUG_PROB_MIN=0.75`, `AUG_PROB_MAX=1.0`. The worker clips it to `[0.05, 1.0]` and scales the effective strengths:

```python
eff_inp_p  = INP_P * act_prob
eff_idp_q  = IDP_Q * act_prob
eff_ibp_pb = IBP_PB * act_prob
eff_apr_min = 1.0 - act_prob * (1.0 - APR_FACTOR_MIN)
eff_apr_max = 1.0 + act_prob * (APR_FACTOR_MAX - 1.0)
```

It then takes one of two branches: scaled C2-aware augmentation with optional INP/IBP shaping, or an independent composition of handshake morphing, INP, APR, IDP and IBP (with a light INP fallback if no module fired). Keeping the probability strictly above zero avoids an augmented view identical to the original (zero NT-Xent gradient).

`precompute_augmented_normalized_flows` creates a new `multiprocessing.Pool` per epoch with `chunksize=max(1, n//(n_jobs*4))` and `maxtasksperchild=200`. The output is a `(N, 20, 3)` float32 tensor.

## 4. Per-epoch recomputation

At the start of each epoch `run_contrastive_pretraining_with_recycling` builds the original and augmented tensors synchronously:

```python
flows_orig = precompute_normalized_flows(epoch_flows, normalization_stats, ...)
flows_aug  = precompute_augmented_normalized_flows(
    epoch_flows, normalization_stats, flow_act_probs=epoch_act_probs, ...
)
```

`TensorDataset(flows_orig, flows_aug)` is wrapped in a `DataLoader` with `batch_size=256`, `shuffle=False` (to preserve batch-to-activation alignment), `num_workers=0`, `pin_memory=USE_CUDA`, `drop_last=True`. CPU work is paid between epochs.

## 5. Loss and optimization

`contrastive_loss` is the standard symmetric NT-Xent/InfoNCE loss: concatenate `z_i` and `z_j` into `(2N, 128)`, L2-normalize, compute `exp(sim / TEMPERATURE)` with **τ = 0.15**, mask the diagonal, use `diag(z[:N] @ z[N:].T)` and its symmetric counterpart as positive numerators, and average `-log(numerator/denominator)` over `2N` samples.

Optimizer and schedule: Adam on **all** parameters, `lr=1e-3`, `GradScaler('cuda', enabled=USE_CUDA)`, `EarlyStopping(patience=10)` on the epoch loss with `best_state` kept on CPU.

Each batch:

```python
optimizer.zero_grad(set_to_none=True)
with torch.amp.autocast(device_type=DEVICE.type, enabled=USE_CUDA):
    z_i = model.forward_contrastive(batch_orig)
    z_j = model.forward_contrastive(batch_aug)
    loss = contrastive_loss(z_i, z_j)
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

Resume: if `ARTS_PRETRAIN_CHECKPOINT` points to an existing file (in `__main__` it is always the tagged checkpoint), model, optimizer, scaler, `best_loss`, early-stop counter and `best_state` are restored. The checkpoint is rewritten every `CHECKPOINT_EVERY_EPOCHS` epochs (default 1).

At early stopping or after the last epoch, `restore_best()` reloads the best weights, VRAM is freed, and the model is returned. Phase 2 of `__main__` saves it as `ARTS_pretrained.pth` and frees CUDA memory before Phase 3.
