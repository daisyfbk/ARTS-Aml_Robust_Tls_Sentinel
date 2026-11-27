# Label-free benign-region discovery and scoring (Phase 3)

The encoder trained in Phase 2 is frozen and a two-component Gaussian Mixture Model is fitted once on its embeddings. The maliciousness score is a label-free temperature-scaled transform of the GMM log-odds between the malicious and benign components. No traffic label is used in this step.

Relevant code: `BenignRegionScorer` and its helper `_normalize_embedding_rows`, the factory `fit_scorer_on_training_pool`, and Phase 3 of `__main__`.

## Phase 3 at a glance

1. **Embedding extraction** (Phases 3a-3c). The frozen encoder computes 512-dimensional embeddings for every flow in the training pool (benign traffic plus an unlabelled fraction of malicious traffic), the validation pool and the test pool.
2. **Unsupervised clustering** (Phase 3d). A two-component Gaussian Mixture Model is fitted on the training-pool embeddings, splitting the latent space into a benign and a malicious region.
3. **Component identification.** With the `gmm2_mean` heuristic, the global mean of all training embeddings is computed first: since benign traffic is the majority of the pool, this centroid points toward the benign region. The GMM centroid with the highest cosine similarity to it is selected as benign; the other is malicious.
4. **Score computation.** For every flow, the maliciousness score is a temperature-scaled transform of the GMM log-odds between the malicious and benign components. The scorer is persisted as `TrainedModel_<RUN_TAG>/ARTS_scorer.pkl`.

The validation AUC printed at the end of Phase 3 is a diagnostic computed from reserved labels; it does not influence fitting or the threshold chosen in [Phase 4](RobustnessWildTest.md).

## 1. Why a Gaussian mixture

The only assumption is that benign traffic is the majority of the unlabeled training stream. The encoder learns a representation; the decision region is discovered by fitting a 2-component Gaussian Mixture Model and choosing the component closest to the global mean as benign.

## 2. Embedding

`embed_normalized_batch` runs the frozen encoder in `eval()` mode under `no_grad` and autocast:

```python
h = model.forward_encoder(normalized_batch)
h = F.normalize(h.float(), dim=1)
```

`embed_flows` processes raw flows in chunks of 16384: normalization uses `precompute_normalized_flows`, the resulting `(chunk, 20, 3)` tensor goes to the device, embeddings are appended as float64 numpy arrays and the chunk is deleted to bound VRAM.

Phase 3 of `__main__` follows three sub-steps:

- **3a** `training_embeddings = embedding_scorer.embed_flows(training_pool, ...)` $\rightarrow$ shape `(N_train, 512)`;
- **3b** `val_embeddings = embedding_scorer.embed_flows(val_flows, ...)`;
- **3c** `scorer = fit_scorer_on_training_pool(pretrained_model, training_embeddings, SCORING_METHOD)`.

Validation embeddings are scored only for reporting: `roc_auc_score(val_labels, val_scores)` is printed and stored in the results. No label enters `fit()`.

## 3. Fitting the scorer

`BenignRegionScorer.fit(embeddings)`:

```python
H = _normalize_embedding_rows(embeddings)
self.global_mean = H.mean(axis=0)
gmm = GaussianMixture(
    n_components=2,
    covariance_type="diag",
    reg_covar=1e-4,
    random_state=42,
    n_init=5,
    max_iter=300,
)
gmm.fit(H)
means = _normalize_embedding_rows(gmm.means_)
global_unit = self.global_mean / max(np.linalg.norm(self.global_mean), 1e-12)
benign = int(np.argmax(means @ global_unit))
self.benign_component = benign
self.malicious_component = 1 - benign
```

The scaling parameters are then estimated from the training embeddings without labels:

```python
delta_train = self._log_odds(H)
self.logit_center = 0.0
self.logit_scale = float(max(np.quantile(np.abs(delta_train), 0.999) / 6.0, 1e-6))
```

`_log_odds` is the difference of the GMM weighted log-probabilities of the two components; dividing by `logit_scale` keeps the resulting sigmoid out of its saturating `[0, 1]` tails.

Diagonal covariance is used for numerical stability in 512 dimensions. The benign component is the one whose mean has the highest cosine similarity to the global mean (`gmm2_mean` heuristic). The component indices are printed by `fit_scorer_on_training_pool`.

`SCORING_METHOD` is a configuration label (`gmm2_mean` by default). The current implementation of `fit()` always fits the 2-component diagonal GMM and applies this heuristic; the other methods listed in the source comments (`gmm2_majority`, `gmm2_entropy`, `kmeans2_*`, `lof`, `iforest`) are not wired into `fit_scorer_on_training_pool` in this version.

## 4. Scoring

```python
def score_embeddings(self, embeddings):
    H = _normalize_embedding_rows(embeddings)
    z = (self._log_odds(H) - self.logit_center) / self.logit_scale
    return expit(z)
```

Higher values mean more malicious. `score_batch(normalized_batch)` embeds a normalized tensor and returns a float32 score tensor on the same device; `complete_test` requires it as its `score_fn` argument. `score_flows` applies the same operation chunk-wise to raw flows.

## 5. Persistence and cleanup

`BenignRegionScorer.state_dict()` is a lightweight dictionary (method, component indices, global mean, fitted `GaussianMixture`, `logit_center`, `logit_scale` and `target_fpr`) saved to `TrainedModel_<RUN_TAG>/ARTS_scorer.pkl` in Phase 3 of `__main__`. `embedding_scorer` is then deleted and CUDA cache cleared.

The results pickle records the Phase 3 validation AUC under `phase3_scoring.validation_auc_selected`.
