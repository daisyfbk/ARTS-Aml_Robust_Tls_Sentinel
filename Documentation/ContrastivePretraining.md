# Contrastive pre-training

This phase is the core of the ARTS pipeline and is composed by four components that work together:
1. Data preparation (Phase 2a in the main)
2. Augmentation pipeline
3. Training function with per-epoch flow-block recycling
4. NT-Xent loss

The reference lines are 1010–1117 (augmentation), 1189–1302 (training) and 1996–2005 (main)

## Data preparation (Main, Lines 1996–2005)
In the `main`, before calling the training:

``` python
pretrained_model = run_contrastive_pretraining_with_recycling(
    pretrain_benign_traffic,
    pretrain_malicious_traffic,
    normalization_stats,
    epochs=500,
    batch_size=256,
)
torch.save(pretrained_model.state_dict(), pretrained_save_path)
```

Important to note that:
- The pre-training POOL is composed of ALL the flows that remain after reserving the few-shot fine-tuning and the never-seen test sets: the benign pool contains every training benign flow not selected for the few-shot pool, while the malicious pool contains all the DoH/MetaSploit flows left after removing the test reservation and the few-shot sampling (lines 324–346).
- If `TrainedModel/ARTS_pretrained.pth` already exists, the entire phase is skipped and the model is loaded (lines 1990–1993).

### Per-epoch flow-block sampling (Lines 777–808, 1229–1242)
Each epoch the flows are processed in blocks of **10000 benign + 2500 malicious** (4:1 ratio, `PRETRAIN_EPOCH_BENIGN_TARGET = 4 × PRETRAIN_EPOCH_MALICIOUS_TARGET`), sampled with two `CyclicFlowSampler` instances, one per class:

1. The sampler draws distinct flows from the pool: different flows per epoch, no repetition until the pool is exhausted.
2. When the pool runs out, it is reshuffled (`_reshuffle`) and the flows are reused.
3. If the pool is smaller than the requested block, a `NOTE` is printed and the available flows are cycled again to fill the block (lines 1234–1238).

Because each epoch works on a different subset, the "clean" (original) normalized view is NOT precomputed once: both `flows_orig` and `flows_aug` are recomputed at every epoch from the sampled block.

## Augmentation pipeline (Lines 1010–1117)
**For each flow** it is created a stochastic positive view (An augmented view). The principle here is to augment at the raw flow level BEFORE normalization, so that the model learns representations robust to real obfuscations.

### C2-aware augmentation (Lines 1010–1068)
This is the base augmentation, inspired by the C2 attacker. It processes the first K=20 packets, dividing them into two zones:

- **Handshake zone** (first 8 packets) where is applied **Traffic Morphing**:
    - It is randomly selected a target profile from the benign handshake pool (constructed in Phase 1): a sequence of 8 lengths.
    - For each packet $i < 8$ of the flow that has to be augmented, if its $length < target_len$, it is padded to reach the target length. The attacker can only add padding (never reduce), so if its packet is already larger it is left unchanged.
    - If the pool is empty (fallback): $length += random(0, 1000)$
- **Data zone** (packets 8–19) where is applied **Intelligent Dummy Insertion**:
    - With probability `IDP_Q=0.3` it inserts a dummy packet before the current packet:
        - `fake_ack`: length $40–100$, opposite direction, IAT almost instantaneous ($0.0001–0.005$s) $\rightarrow$ Simulation of a TCP ACK
        - `fake_fragment`: length $100–1000$, same direction, IAT $0.01–0.05$ s $\rightarrow$ Simulation of a data fragment
    - The original packet receives a jitter IAT with a random factor $[0.5, 1.5]$ (APR)

### Additional stochastic perturbations - `augmented_normalized_worker` (Lines 1076–1088)

After the C2-aware augmentation, each flow is further perturbed with independent probabilities:
- **APR at $30$%**: each IAT is multiplied by a factor $[0.5, 1.5]$
- **INP at $30$%**: each packet with length $\pm \text{uniform}(-50, 50)$ bytes and iat $\pm \text{uniform}(-0.01, 0.01)$ s
- **IBP at $20$%** (if the benign pool is available): inserts packets sampled from benign donor flows

Finally, `normalize_flow_features` transforms the augmented flow into $(20,3)$ using the same stats from Phase 1.

**Why stochastic and per-epoch:** The augmented views are NOT precomputed once, but recalculated at each epoch with new random seeds.
This gives the contrastive learning an inexhaustible source of different positive pairs

## Normalization of augmented flows (Lines 1100–1117)
Also the augmented flows needs to be normalized, and this is done with the function `precompute_augmented_normalized_flows`.
It is a wrapper of the same multiprocessing pipeline used for the original normalization: `Pool` with `init_worker` (that now passes also the handshake and benign pools to the workers), `chunksize`, `maxtasksperchild=200`, and `pool.map(augmented_normalized_worker, flows)`.
The output is a tensor `(N,20,3)` float32.

**Note**: A new `Pool` is created at each call, so one per epoch.
The cost is paid synchronously between epochs, as described in the synchronous per-epoch recomputation section.

# Contrastive training (Lines 1189–1302)

## Initialization
- `flows_orig` and `flows_aug` = The tensors recomputed at every epoch from the sampled flow block (original and augmented views of the same 12500 flows), as described in the per-epoch flow-block sampling section
- `cudnn.benchmark=True` to enable the GPU autotuner
- `ARTSModel().to(DEVICE)`: the complete architecture, but in this phase only the `forward_contrastive` path is used:

    ``` python
    (N,20,3) -> DynamicBehaviourGenerator -> (N,20,100)  [Transformer 4 layer]
            -> global max-pooling su 20 -> (N,100)
            -> encoder_mlp -> (N,512)
            -> projection_head -> (N,128)      <- z_i / z_j
    ```

    ---
    0. (N, 20, 3) represents a batch of N flows, each with 20 packets and 3 features (length, iat, direction)

    1. **Dynamic behaviour generator**: This module (497–563) transforms each packet from 3 numbers to 100 considering the context. it is composed by 3 sub-modules in series:
        (N,20,3) ──> `linear_projection` ──> `pos_encoder` ──> `transformer_encoder` ──> (N,20,100)
        - `linear_projection` (Lines 518–523): It is a small MLP `3->32->100` (Linear, GELU, LayerNorm, Linear). Transforms each isolated packet in a vector of 100 dimensions. **It not has the context**
        - `pos_encoder` (Lines 471–494): Adds a sinusoidal positional encoding. Without it, the transformer would not know the order of the packets
        - `transformer_encoder` (Lines 530-540): 4 layer of self-attention with 10 heads. Each layer allows that each packet can "see" the other 19 and updates its vector accordingly
            - Result: The vector of each packet has contextual relations

        The final dimension is `(N, 20, 100)`: The representation of the batch ($N$ flows) with all the behaviour matrices ($20\times 100$)

    2. **Global max pooling** (Line 658): It reduces teh dimension from `(N, 20, 100)` to `(N, 100)` by taking the maximum value across the 20 packets column by column
        - For each of the 100 features, it keeps the highest value emerged in any packet of the flow
        - It is *positional invariant*: Not cares which packet had the maximum, only that it was present in the flow (Resistant to dummy insertion and padding)

    3. **Encoder MLP** (Lines 628-634): It turns the dimension from `(N, 100)` to `(N, 512)`
        - `Linear 100->512`, `LayerNorm`, `ReLU`, `Dropout(0.2)`
        - It uses a single layer MLP that produces a deep representation of 512 dimensions. This vector `h` describes the the entire flow.

    4. **Projection head** (Lines 640-644): It turns the dimension from `(N, 512)` to `(N, 128)`
        - `Linear 512->256`, `ReLU`, `Linear 256->128`
        - It produces `z`: the projection at 128 dimensions used **only** to calibrate the loss. 
    ---

    The projection head exists only for contrastive learning and will be discarded in Phase 3
- Adam optimizer with lr=1e-3 on all parameters
- `GradScaler('cuda')` for mixed precision (AMP)
- `EarlyStopping(patience=10)` on the contrastive loss, with `best_state` that copies the weights to CPU
- Checkpoint: if the env `ARTS_PRETRAIN_CHECKPOINT` (default `TrainedModel/checkpoints/pretraining_latest.pt`) exists, it resumes from `start_epoch` loading model, optimizer, scaler, best_loss, early_counter, best_state. This is the resume mechanism for pre-training.

## Synchronous per-epoch recomputation (Lines 1240–1242)
There is no double-buffer prefetch anymore: because each epoch trains on a different block of flows, the views cannot be computed once and reused. At the start of every epoch the sampled block is processed synchronously:

``` python
flows_orig = precompute_normalized_flows(epoch_flows, normalization_stats, label=f"epoch {epoch} original")
flows_aug = precompute_augmented_normalized_flows(epoch_flows, normalization_stats, label=f"epoch {epoch}")
```

Only after both tensors are ready the `DataLoader` is built and the epoch trains on the GPU: the CPU cost of augmenting and normalizing ~12500 flows is paid between epochs, not hidden behind a background thread.

## Training step per batch
1. `batch_orig, batch_aug` are moved to the device (GPU or CPU) with `non_blocking=True` (async from `pin_memory`)
2. `optimizer.zero_grad(set_to_none=True)` to avoid unnecessary memory allocation
3. Forward pass in autocast (fp16):
``` python
z_i = model.forward_contrastive(batch_orig)   # (256,128)
z_j = model.forward_contrastive(batch_aug)    # (256,128)
loss = contrastive_loss(z_i, z_j)
```
4. Backward pass with AMP:
``` python
scaler.scale(loss).backward()   # scaled gradient
scaler.step(optimizer)          # weight update
scaler.update()                 # scaler update
```
This scales the gradient, updates the weights, and updates the scaler for the next iteration

---
# How the training step works in practice

## Step 1: Move the batch to the device
``` python
batch_orig = batch_orig.to(DEVICE, non_blocking=True)
batch_aug  = batch_aug.to(DEVICE, non_blocking=True)
```

The tensors live in CPU (RAM) and before processing them on the GPU, they must be copied to VRAM.
- The DataLoader was created with `pin_memory=True` (line 1250): this allocates the batches in "pinned" memory (fixed, non-pageable), which is the only memory that the GPU can read via DMA (direct memory access without going through the processor).
- `non_blocking=True` tells the GPU: "don't wait for me: launch the copy in the background and go ahead". The CPU continues immediately; the only point where synchronization is inevitable is the actual computation on the tensor. With small tensors and frequent copies, real gains are achieved.

**Note**: On CPU (DEVICE="cpu"), `non_blocking` and `pin_memory` do nothing special, they are optimizations designed for CUDA.

## Step 2: Zero the gradients
``` python
optimizer.zero_grad(set_to_none=True)
```

PyTorch accumulates the gradients on each parameter: after the backward, `param.grad` is added to the previous one. If they are not zeroed, in the next batch are summed the gradients of all previous batches and the weight update would explode.

**Why `set_to_none=True`**: 
- `zero_()` sets the gradients to a tensor of zeros (reallocated each time)
- `set_to_none=True` sets `param.grad = None` directly. It is faster and saves memory: when PyTorch in the next backward has to write the new gradients, it allocates a "clean" tensor from zero instead of first zeroing the old one. Small detail, but on a model with ~1M+ parameters and 500 epochs it matters.

## Step 3: Forward pass in autocast
``` python
with torch.amp.autocast(device_type=DEVICE.type, enabled=USE_CUDA):
    z_i = model.forward_contrastive(batch_orig)   # (256,128)
    z_j = model.forward_contrastive(batch_aug)    # (256,128)
    loss = contrastive_loss(z_i, z_j)
```

- The **two forward**: `batch_orig` and `batch_aug` are the same 256 aligned pairs
    - The model is only one (shared weights): it processes first the original, then the augmented
    - The outputs are `z_i` and `z_j`, both `(256, 128)` and they are related by the loss
- `autocast`: it is the mixed precision
    - Inside this context, PyTorch uses automatically fp16 (half precision) for "heavy" operations and fp32 for those delicate numerically
    - The result is that the forward runs on the Tensor Cores of the GPU and the VRAM occupied is halved. The only cost is that fp16 has less precision
- **Computational graph**: During the forward, PyTorch builds a graph of all the operations performed on the tensors. This graph is used in the backward to compute gradients. The loss depends on both `z_i` and `z_j`, so the gradients will flow back through both paths, updating the shared weights of the model.

## Step 4: Backward pass with AMP
``` python
scaler.scale(loss).backward()   # 1. scaled loss, gradient calculation
scaler.step(optimizer)          # 2. unscaled gradient, weight update
scaler.update()                 # 3. scale factor adjustment
```

It solves the problem of gradients underflow: `fp16` has only ~3 decimal digits and a maximum range of 65504, but the gradients are often tiny. In `fp16`, any number below 6e-5 becomes 0. If the gradient "vanishes", that weight will never move again and the model stops learning.

The solution is to multiply the loss before the backward, so that the gradients are amplified and do not underflow. After the backward, they are scaled back to their original values before updating the weights.
1. `scaler.scale(loss).backward()`
    - The loss (fp32) is multiplied by a large factor.
    - The backward computes `dLoss_scaled / dW = scale · dLoss/dW` safing the gradients from underflow
    - The autograd graph is traversed backward and each parameter accumulates `param.grad`
2. `scaler.step(optimizer)`
    - Unscaling: divides each `param.grad` by `scale`, restoring the true values
    - Overflow check: if any gradient is inf or nan, the step is discarded (weights are not updated) and the scaler reduces the scale factor for future iterations
    - If all is fine, it calls `optimizer.step()`, which performs the actual Adam update using the unscaled gradients
3. `scaler.update()`
    - Adjusts the scale factor based on the previous step:
        - If there were overflows → reduce the factor (e.g., halve it) to stay in a safe range
        - If no overflows for a while → increase the factor to protect against underflow
    - This feedback mechanism keeps the scale oscillating around the largest value that does not cause overflow.
---

## End of epoch
1. `avg_loss` is passed to `early_stopping.step()`: if the loss is lower than `best_loss - 1e-4`, it updates `best_state` and resets the counter, otherwise it increments the counter
The training stops when the counter reaches `patience=10` (10 epochs without improvement)
2. Checkpoint is saved at every epoch (or at early stop) with all the states
3. If early stop is triggered, the loop breaks, the GPU memory is freed with `torch.cuda.empty_cache()` and the best weights are restored with `early_stopping.restore_best()` (lines 1293–1300).

# NT-Xent loss / InfoNCE (Lines 719–752)

This is the objective function that drives the entire pre-training. It takes as input the two tensors `z_i` (original) and `z_j` (augmented), both of shape `(N, 128)` where N is the batch size. The steps are:
1. Concatenation of the two views: `z = torch.cat([z_i, z_j], dim=0)`
    This obtains a shape os `(2N, 128)`: The first N are the original, the second N are the augmented
2. L2 normalize each row, so the similarity becomes cosine similarity
3. It is computed the similarity matrix `sim_matrix = z @ z.T` of shape `(2N, 2N)`, then it is exponentiated with temperature $\tau=0.55$: `exp(sim / τ)`
4. The diagonal entries are masked to zero since a sample is not its own negative
5. For each sample i, the computed denominator is the sum of all the exponential similarities with the other 2N-1 samples: `denom[i]`
6. The numerator is the similarity of the positive pairs:
    - `pos_sim_1 = torch.diag(z[:N] @ z[N:].T)` $\rightarrow$ similarity original-augmented for the same flow
    - `pos_sim_2 = torch.diag(z[N:] @ z[:N].T)` $\rightarrow$ symmetric (augmented-original)
    - `numerators = torch.cat([pos_sim_1, pos_sim_2], dim=0)` $\rightarrow$ shape `(2N,)`
7. The loss is computed as `-loss = -torch.log(numerators / denom).mean()`, averaged over the 2N samples. 

In practice, for each flow, it pushes its augmented view close to the original and away from all the other 2N-2 flows in the batch.
The emergent effect is that flows with similar behavior (same pattern of length/IAT/direction) end up close in the 128-dimensional space, even if they have no labels.

# Output and cleanup
At the end of the pre-training, `restore_best()` restores the weights of the best epoch (not the last one), the function returns the model, and in the main (lines 2004–2005) it is saved as `ARTS_pretrained.pth`
Then `torch.cuda.empty_cache()` is called to free VRAM before the fine-tuning phase (lines 2007–2009)

---
# How the loss works in practice

## Setup
Each flow has 2 rows in the space of 128 dimensions: the original `z_i` and the augmented `z_j`
- Concatenating them in `z` results that it has `2N` rows.
```
z = [ orig_0, orig_1, ..., orig_{N-1}, aug_0, aug_1, ..., aug_{N-1} ]
        └───── N original ─────┘         └───── N augmented ─────┘
```

Then each row is normalized (L2 norm = 1) so the scalar product between 2 rows is the cosine between 0 and 1

## Similarity matrix ($2N \times 2N$)
`sim_matrix = z @ z.T`: `sim[i,j]` represents how mutch $i$ is similar to $j$. For the sample $i$, the most interesting column $j$ is the one that represents its augmented view. (If `i` is the original, the partner is `i+N`) 

```
        orig_0  orig_1  aug_0  aug_1
orig_0    1.0    0.2    0.85   0.1     <- "orig_0"
orig_1    0.2    1.0    0.3    0.75
aug_0     0.85   0.3    1.0    0.2
aug_1     0.1    0.75   0.2    1.0
```

For `orig_0`: The positive is `aug_0` and the negatives are `orig_1` and `aug_1`
The diagonal is masked to zero since a sample is not its own negative

## Softmax formula
For the sample $i$, the loss (with $\tau=0.55$) is:
$$
L_i = -\log\left(
\frac{\exp(\operatorname{sim}(i,\text{positive}))}
{\sum_{j \neq i} \exp(\operatorname{sim}(i,j))}
\right)
$$
And represents the softmax probability of the positive between all the $2N-1$ samples. The loss is $-\log$ of that probability.
- If $L_i$ is small, the positive occupies a large fraction of all the similarity of $i$

Equivalently:
$$
L_i = -\operatorname{sim}(i,\mathrm{pos}) +
\log\left(
\sum_j \exp\left(\operatorname{sim}(i,j)\right)
\right)
$$
- $-sim[i,pos]$ grows (and the loss decreases) the more similar is the positive
- $\log\left(\sum_j \exp\left(\operatorname{sim}(i,j)\right)\right)$ grows if any negative becomes similar: the loss increases

The descent of the gradient does exactly:
- Pulls up `sim[orig, aug]` (negative gradient $\rightarrow$ updates weights to make them more similar)
- Pushes down every `sim[i, k≠pos]` (positive gradient $\rightarrow$ updates weights to make them less similar)
    - The push is not uniform: the more "dangerous" negatives (those already similar) receive a stronger gradient. This is the real purpose: the model learns to clean the representations from false neighbors, not just to bring the positive closer.

## Role of the temperature
`sim_matrix = exp(sim / τ)` $\rightarrow$ The temperature scales the "sharpness" of the softmax:
- $\tau$ small: the distribution is concentrated on the maximum $\rightarrow$ only the very similar negatives are pushed, the others are ignored (softmax almost one-hot)
- $\tau$ large: distribution flat $\rightarrow$ All negatives contribute to the gradient uniformly
- $\tau = 0.55$ is the value chosen via the three-phase analysis in the repo (grid search + Friedman/Wilcoxon statistical tests)

## The mechanism is simmetric
Each row is simultaneously a query (has its loss) and a negative for the others. 
For this reason, the average loss is computed over `2N` samples with `numerators = cat([pos_sim_1, pos_sim_2])`: it considers both `orig_i` as anchor (positive = `aug_i`) and `aug_i` as anchor (positive = `orig_i`). 
The effect is that all pairs `orig-aug` are pulled together and all cross-flow pairs are pushed apart, symmetrically.

---