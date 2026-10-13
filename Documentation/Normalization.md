# Normalization phase

The normalization phase works on the data obtained previously in the [Setup](Setup.md) phase. \
Specifically, here are computed the normalization statistics (mean and standard deviation) and is applied the normalization to each flow. It is also included the construction of two auxiliary pools used by the augmentation phase.
For a reference, the functions are defined at lines 766–900 and are executed in the main at lines 1955–1977.

## Input data structure
Each flow is a list of packets, and each packet is a dict with 3 keys:
- `length` $\rightarrow$ Dimension of the packet in bytes
- `iat` $\rightarrow$ Inter-arrival time (seconds from the previous packet)
- `direction` $\rightarrow$ Categorical value (0/1 or ±1) not normalized that indicates the direction of the packet (incoming or outgoing)

A flow can be represented as follows:
`flow = [ {'length': ..., 'iat': ..., 'direction': ...}, ... ]`

## Computation of the normalization statistics (Lines 814–830)
This computation is performed by the function `build_normalization_stats(background_flows)`, that recieves in input the `background_flows` pool obtained in the [Setup](Setup.md) phase (Contains all the benign flows used for training).
For each packet of each flow, the function computes the following:

``` python
log_l = np.log1p(pkt['length'])   # ln(1 + length)
log_t = np.log1p(pkt['iat'])      # ln(1 + iat)
```

All the `log_l` and `log_t` values are then stored in two lists, and the mean and standard deviation are computed for each list. The result is a dictionary with the 4 keys `mean_len`, `std_len`, `mean_iat`, `std_iat` (With `std=1` if empty to avoid division by zero)

**Why `log1p`:** Length and IAT distributions have values that vary from fractions of milliseconds to seconds, and from a few bytes to 1500+. The logarithmic transformation compresses these distributions towards a more Gaussian-like distribution, which improves the subsequent z-score normalization and prevents the model from being dominated by outliers. The `log1p` function (log of 1+x) avoids issues with log(0).
**Key point:** The statistics are computed only on benign traffic, as the "normalization protocol" defined in this phase will be reused identically for benign, malicious, augmentations, and test data. No test data "enters" the statistics (anti-leak).

## Normalization of flow features (Lines 832–848)
This normalization is performed by the function `normalize_flow_features(flow, stats, K=20)` and it is applied to single flows iterating over the available packets and respecting the limit of `K=20`.
For each position `i` from `0` to `K-1`, if the flow has the packet `i`, the function computes the following:

``` python
log_l = np.log1p(pkt['length'])
log_t = np.log1p(pkt['iat'])
l_norm = (log_l - mean_len) / (std_len + 1e-9)
t_norm = (log_t - mean_iat) / (std_iat + 1e-9)
d_norm = pkt['direction']
```

This computes the z-score of the log-transformed length and IAT (not the raw values), using the previously computed mean and standard deviation.
The `1e-9` is an epsilon to prevent division by zero in case the standard deviation is very small.
If the flow has fewer than 20 packets, the remaining positions are filled with `[0.0, 0.0, 0.0]` (padding). This is why the architecture is built on a fixed matrix of shape `[20, 3]`: the Transformer requires sequences of constant length.
**Result:** A numpy array of shape `(20, 3)` — the "raw features" that will be input to the `DynamicBehaviourGenerator`.

## Normalized flows pre-computation (Lines 865–900)
The normalization of every flow is parallelized across all CPU cores by `precompute_normalized_flows(flows, normalization_stats, label="")`, where `N = len(flows)` is the number of flows being normalized. The pipeline works as follows:
1. `init_worker` (Lines 766–774): The `multiprocessing.Pool` is created with `initializer=init_worker`, so the function runs exactly once per worker process. It stores the normalization statistics in the global `worker_shared_stats`. Since Linux uses fork, the parent's globals (including the handshake and benign donor pools) are inherited directly, avoiding pickling for every task; only the statistics need to be passed explicitly through initargs.
2. `normalize_worker` (Lines 851–863): Reads the inherited global statistics and applies `normalize_flow_features` to a single flow: `log1p` transform $\rightarrow$ z-score $\rightarrow$ zero-padding to `K=20` packets, yielding an array of shape `(20, 3)`.
3. `multiprocessing.Pool` with:
    - `processes=MAX_CPU_WORKERS`: One process per available core
    - `chunksize = max(1, n // (n_jobs * 4))`: Coarse-grained chunks reduce inter-process communication overhead
    - `maxtasksperchild=200`: Workers are recycled after 200 tasks, preventing memory accumulation in long-lived processes
4. `pool.map(normalize_worker, flows, chunksize=chunksize)`: Returns a list of `(20, 3)` numpy arrays, which are stacked via `np.array(...)` and converted with `torch.from_numpy(...).float()` into a single float32 tensor of shape `(N, 20, 3)`.
The function always logs the resulting tensor's shape and size in MB, then returns it to the caller, which moves it to VRAM (`to(DEVICE)`) and reuses it for training and inference.
**During pre-training the tensor is recomputed synchronously at the start of every epoch** (see [ContrastivePretraining](ContrastivePretraining.md)); during few-shot it is computed once in the main (Line 2019) and reused across all 100 repetitions.

## Main execution (Lines 1955–1977)
Here the normalization phase is concretely executed:
1. Checkpoint of the statistics (Lines 1960–1969): If `TrainedModel/ARTS_dictionary.pkl` exists, it loads the precomputed stats (saving time in subsequent runs); otherwise, it computes them and saves them. `build_normalization_stats` runs on `background_traffic`.
2. `build_benign_handshake_pool` (Lines 1896–1907): For each benign flow with ≥8 packets, it extracts the lengths of the first 8 packets $\rightarrow$ a "legitimate handshake profile". 
    The resulting catalog (thousands of profiles) will be used for Traffic Morphing (C2-aware augmentation and Handshake Padding): the attacker "fills" its packets to reach these lengths.
3. `build_benign_pool` (Lines 1880–1894): Samples 100 benign flows at random and from each extracts a fragment of up to 10 consecutive packets (random starting index). This is the "donor pool" for the IBP strategy (insertion of benign packets into malicious flows).
Both pools are saved in the global variables `worker_handshake_pool` / `worker_benign_pool`: they are inherited by the `init_worker` processes during the precomputation of augmented views (Phase 2), so each worker uses them without rereading.

