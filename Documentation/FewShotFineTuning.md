# Few shot fine-tuning

In this phase are used the pre-trained weights to solve the supervised task with few examples.
It is composed by the following phases:
1. Precomputation of the labellized flows
2. Loop setup
3. Repetitions
4. Run supervised fine-tuning
5. Evaluation
6. Final statistics

## Precomputation of the labellized flows (Line 2011)
``` python
labeled_flows_normalized = precompute_normalized_flows(labeled_flows, normalization_stats, label="labeled")
```

The labelized pool ($2000$ benign + ~$2000$ malicious, built in the setup) is normalized once into a tensor of shape `(N, 20, 3)`.
From this point on, the $100$ repetitions will never recalculate anything: they will only index this tensor.
- This is why `support_idx` and `query_idx` are used directly as slices.

## Loop setup (Lines 2020-2042)
Are setted the accumulator lists for the metrics and the best model tracker:
- all_f1, all_recall, all_auc: lists to store the metrics for each repetition
- best_f1=-1, best_model_state, best_rep_idx: variables to track the best model across repetitions.

It is implemented a resume functionality: if `TrainedModel/fewshot_progress.pkl` exists, it loads the already computed f1/recall/auc, the best model and sets `start_rep = len(all_f1)` → the already completed repetitions are skipped.

The pre-trained weights are saved once in `pretrained_weights` as snapshot. Each repetition will start from the same weights, so that the only difference between repetitions is the support set

## Repetitions (Lines 2044-2110)

### Seed (Lines 2046-2050)
``` python
np.random.seed(rep)
random.seed(rep)
torch.manual_seed(rep)
torch.cuda.manual_seed(rep)
```
This ensures that the N-shot split and the training are reproducible for each repetition.

### Split N-shot: `get_n_shot_indices` (Lines 1133-1160)
Call on `fewshot_sampling_labels` (which distinguishes 0=benign, 1=DoH, 2=MetaSploit), with `n=N_SHOT=25`, `benign_target=200`.
Internal steps:
1. Group the indices by label (`defaultdict(list)`)
2. Shuffle the indices for each class
3. Benign (label $0$) - disaligned/asymmetric few-shot:
    - `support` = first `min(available, 200)`
    - `query` = the rest (all other benign)
    - The point is to simulate a realistic scenario where the number of "labeled" benign in the support is small and fixed, while the malicious have N=25 per source.
4. Malicious (label $1$ and $2$) - $N$-shot per class:
    - if `len(indices) >= n`: support = first 25, query = the rest (generalization on unseen examples of the same class)
    - if `len(indices) < n`: all go to support (to not waste the only available data)
Output: `support_idx` and `query_idx`

**Subtle note**: the split uses `fewshot_sampling_labels` (3 classes), but the training uses binary `labels` (Lines 2061-2063)
That is, the classifier does not "know" how to distinguish DoH from MetaSploit: the sources are only used to ensure 25 examples per attack in the support

### Set construction (Lines 2060-2063)
``` python
support_flows_rep = [labeled_flows[i] for i in support_idx]        # raw (not used if there is a precomputed version)
support_labels_rep = [labels[i] for i in support_idx]              # binary
query_flows_gpu  = labeled_flows_normalized[query_idx].to(DEVICE)  # already normalized → VRAM
```

### Copy of the model (Lines 2066-2067)
``` python
model_copy = ARTSModel().to(DEVICE)
model_copy.load_state_dict(pretrained_weights)
```
Each repetition starts from a deep copy of the pre-trained weights. The classifier is new (random initialization) and will be trained from scratch; the encoder will only be "fine-tuned" at a reduced learning rate.

### Silent fine-tuning (Lines 2069-2075)
The verbose output per epoch of `run_supervised_finetuning` is suppressed with `contextlib.redirect_stdout(io.StringIO())` (otherwise 100 repetitions × 500 epochs = wall of text). 
Call:
``` python
run_supervised_finetuning(model_copy, support_flows_rep, support_labels_rep, normalization_stats,
                          epochs=500, batch_size=min(32, len(support_idx)),
                          precomputed_flows=labeled_flows_normalized[support_idx])
```
Note: `precomputed_flows` is the support tensor already normalized, indexed $\rightarrow$ zero CPU work inside the function

## Run supervised fine-tuning (Lines 1323–1431)
### Freeze strategy (Lines 1330–1341)
| Component | State |
|-----------|-------|
| behaviour_generator (Transformer) | requires_grad=False |
| encoder_mlp | requires_grad=True |
| classifier_head | requires_grad=True |

This is the "differential learning rate" that prevents catastrophic forgetting and feature collapse on few samples

## Optimizer (Lines 1345–1348)
``` python
optim.Adam([
    {'params': model.encoder_mlp.parameters(),  'lr': learning_rate * 0.1},   # 5e-6
    {'params': model.classifier_head.parameters(), 'lr': learning_rate},       # 5e-5
], weight_decay=1e-3)
```
Two parameter groups with different learning rates + L2 regularization (useful with few data).

## Per-class weights for Focal Loss (Lines 1351–1355)
1. `label_t` = tensor of the support labels
2. `counts` = bincount(minlength=2).clamp(min=1) → counts per class, never zero
3. `class_alpha` = len(labels) / (counts * 2) → inversely proportional to frequency
4. `class_alpha` = class_alpha / class_alpha.mean() → normalized to mean 1.0

## Focal Loss (Lines 672–702)
$$FL(p_t) = -\alpha_t \cdot (1 - p_t)^\gamma \cdot \log(p_t)$$ with $\gamma = 2.0$
- $p_t$ = probability of the true class (from softmax via log_softmax)
- The term $(1-p_t)^\gamma$ down-weights easy examples (benign, well-classified) and focuses the gradient on hard negatives — essential in few-shot where the support has 200 benign but only 50 malicious.
- $\alpha_t$ further balances the class imbalance.

## Data preparation on GPU (Lines 1358–1367)
``` python
flows_tensor = support precomputed → flows_gpu = flows_tensor.to(DEVICE); labels_gpu idem; then del flows_tensor (CPU freed)
```
- GPU-first: no DataLoader, no CPU in the loop. The support set is small enough to fit entirely in VRAM, so the whole training loop works on GPU tensors without round-trips to CPU.

## Loop of training (Lines 1378–1420)
- `n_batches = max(1, n_samples // batch_size)` (batch 32).
- For each epoch (max 500):
    1. `perm = torch.randperm(n_samples, device=DEVICE)` - shuffle entirely on GPU, no CPU round-trip.
    2. For each batch: indices `perm[b·32 : (b+1)·32]` $\rightarrow$ `inputs`, `targets` from VRAM tensors
    3. Forward in autocast: `outputs = model.forward_classifier(inputs)` → `loss = criterion(outputs, targets)`
    4. AMP: `scaler.scale(loss).backward()` $\rightarrow$ `scaler.step(optimizer)` → `scaler.update()`
    5. Track loss and accuracy of the batch
    - `avg_loss` $\rightarrow$ `early_stopping.step()` (patience=10, min_delta=1e-4) with restore of best weights
    - Cleanup: `del flows_gpu, labels_gpu`, `empty_cache()`, `restore_best(model)`, `return`

## Evaluation - `evaluate_behaviour_matrices` (Lines 1530–1576)
After fine-tuning, the query (everything not in support) is evaluated:
- `model.eval()`, `torch.no_grad()`, batch 256, autocast
- For each batch: `forward_classifier` → `softmax` $\rightarrow$ take `probs[:, 1]` (probability of malicious class) → binary predictions with threshold 0.5 (default of `evaluate_behaviour_matrices`)
- Accumulate on GPU, single transfer to CPU → sklearn:
- `f1_score`, `recall_score`, `roc_auc_score` (with try/except for undefined AUC)
- Confusion matrix printed (TP/TN/FP/FN)
- Returns `(f1, recall, auc)`

## Tracking and persistence (Lines 2078–2110)
- Metrics: append f1/recall/auc to the lists
- Best model: if f1 > best_f1 → copy the state to CPU (`detach().cpu().clone()`), so it is not touched by subsequent repetitions
- Resume cache: `fewshot_progress.pkl` rewritten after each repetition with metrics, best state and index → in case of crash it resumes exactly where it left off
- Cleanup per-rep: del query/finetuned/model_copy + `empty_cache()` (VRAM freed 100 times; essential)
- Log: print at each rep 1, 10, 20, …, 100 and at the last: `F1=..., Recall=..., AUC=... | Running avg: F1=μ±σ`