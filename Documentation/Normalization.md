# Normalization

Normalization converts raw flows into fixed-size `(20, 3)` tensors. It is implemented by `build_normalization_stats`, `normalize_flow_features` and `precompute_normalized_flows` in `ARTS.py`, and is driven by Phase 1 of `__main__`.

## 1. Input format

A flow is a list of packets, where each packet is a dictionary with `length` (bytes), `iat` (seconds since previous packet) and `direction` (`0/1` or `±1`). The direction value is passed through unchanged.

## 2. Statistics are computed on the label-free training pool

`build_normalization_stats(background_flows)` iterates over every packet of `background_traffic`. At module level `background_traffic` is set to `training_pool`: **benign flows plus the mixed MetaSploit fraction**.

For each packet:

```python
log_l = np.log1p(pkt["length"])
log_t = np.log1p(pkt["iat"])
```

The function returns `mean_len`, `std_len`, `mean_iat`, `std_iat`. To avoid divisions by zero, empty lists produce `std = 1`.

The `log1p` transform compresses heavy-tailed length/IAT distributions before the z-score, preventing outliers from dominating the representation. Computing the statistics on the whole training stream is deliberate: in the target deployment no flow is known to be benign, so benign-only statistics would be a label leak.

In Phase 1 of `__main__`, the dictionary is loaded from `TrainedModel_<RUN_TAG>/ARTS_dictionary.pkl` if present, otherwise computed and saved.

## 3. Per-flow normalization

`normalize_flow_features(flow, stats, K=K)` computes, for packet positions `0..K-1`:

```python
l_norm = (np.log1p(pkt["length"]) - mean_len) / (std_len + 1e-9)
t_norm = (np.log1p(pkt["iat"]) - mean_iat) / (std_iat + 1e-9)
d_norm = pkt["direction"]
```

Missing packets are padded with `[0.0, 0.0, 0.0]`. The result is a numpy array of shape `(20, 3)` consumed directly by `DynamicBehaviourGenerator`.

## 4. Parallel precomputation

`precompute_normalized_flows(flows, normalization_stats, label="")` uses a `multiprocessing.Pool`:

- `init_worker` stores the statistics in `worker_shared_stats` once per worker (and reseeds `numpy`/`random` per PID);
- `normalize_worker` normalizes one flow;
- `processes = MAX_CPU_WORKERS` (`os.cpu_count()`);
- `chunksize = max(1, n // (n_jobs * 4))`;
- `maxtasksperchild = 200`;
- results are stacked into a `float32` tensor of shape `(N, 20, 3)` and the shape/size is logged.

The same worker machinery is used for augmented views (`precompute_augmented_normalized_flows`), with `initargs` carrying the statistics **and** the two donor pools and tasks of the form `(flow, act_prob)`.

Contrastive pre-training recomputes both original and augmented tensors synchronously at the start of every epoch (inside `run_contrastive_pretraining_with_recycling`). Scoring and evaluation embed flows in chunks of 16384 via `BenignRegionScorer.embed_flows`.

## 5. Donor pools for augmentation

Two auxiliary pools are built from raw flows:

| Pool | Function | Contents |
|---|---|---|
| Handshake profiles | `build_benign_handshake_pool` | lengths of the first 8 packets of flows with ≥ 8 packets, used for traffic morphing / handshake padding |
| Benign packet donors | `build_benign_pool` | up to 100 flows, each contributing a fragment of up to 10 consecutive packets, used by IBP |

Their origin depends on the phase:

- **Phase 2**: both pools are built in Phase 1 of `__main__` from `training_pool`, i.e. the whole label-free stream. They are exposed to workers as `worker_handshake_pool` and `worker_benign_pool`. Donors only shape the positive view of the same flow and are never used as a class signal.
- **Phase 4**: by default the pools come from `train_benign_pool`, the cleanest benign reference available for simulating an attacker. If `ARTS_DONOR_REFINEMENT_FROM_CLUSTER=1`, donors are taken from training flows scoring below the calibrated threshold, falling back to `train_benign_pool` if fewer than 32 flows are selected.

