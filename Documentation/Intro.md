┌────────────────────────────────────────────────────────────────────┐
│  SETUP · Configurazione, dati e splits (righe 1–380)               │
├────────────────────────────────────────────────────────────────────┤
│  · Iperparametri: K=20, N_SHOT=25, ratio 4:1, N_REPETITIONS=100,   │
│    τ=0.55, focal γ=2.0, target 10k test benigni                    │
│  · Logging: timestamp, flush, faulthandler, exception hook         │
│  · Caricamento: benigni (CipherSpectrum×3, DoH, Real, Tranco)      │
│    + maliziosi (DoHBrw, MetaSploit) da .pkl                        │
│  · Split con seed 42 → 4 pool disgiunti (anti data-leak)           │
└────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌────────────────────────────────────────────────────────────────────┐
│  FASE 1 · Normalizzazione  (righe 1955–1977)                      │
│  Stats da tutto il background benigno → ARTS_dictionary.pkl       │
│  · log1p(length) e log1p(iat) su ogni pacchetto                   │
│  · mean/std → z-score dei log, padding a K=20, feature [l,iat,dir]│
│  · Parallelizzazione multiprocessing (precompute_normalized_flows)│
│  · Pools ausiliari: handshake_profiles (morphing) + benign_pool   │
│    (donatori per IBP/C2-aware)                                    │
└────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌────────────────────────────────────────────────────────────────────┐
│  FASE 2 · Contrastive pre-training  (righe 1988–2005)             │
│  Dataset: ~10k benigni + ~2.5k maliziosi (4:1)                    │
│  run_contrastive_pretraining_with_recycling(...)                  │
│  ┌────────────────────────────────────────────────────────────┐   │
│  │ Per EPOCH (max 500, early stop patience=10):               │   │
│  │ 1. Augmenta ogni flusso (CPU, multiprocessing):            │   │
│  │    c2_aware (morphing+dummy) + APR 30% + INP 30% + IBP 20% │   │
│  │    → normalize_flow_features → tensor (N,20,3)             │   │
│  │ 2. Per epoca: campiona 10k benigni + 2.5k maliziosi        │   │
│  │ (CyclicFlowSampler); ricomp. sincrona di orig+aug          │   │
│  │ 3. DataLoader num_workers=0 su tensori precaricati          │   │
│  │ 4. forward_contrastive: Behaviour → encoder → projection    │   │
│  │ 5. NT-Xent loss (InfoNCE) su z_i e z_j                      │   │
│  │ 6. Adam 1e-3 + AMP GradScaler → backward/step              │   │
│  │ 7. EarlyStopping salva best_state; checkpoint ogni epoca    │   │
│  └────────────────────────────────────────────────────────────┘   │
│  Output: encoder pre-addestrato → ARTS_pretrained.pth            │
└────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌────────────────────────────────────────────────────────────────────┐
│  FASE 3 · Few-shot fine-tuning × 100 ripetizioni (righe 2011–2126)│
│  Pool labelizzato: 2000 benigni + DoH/MetaSploit residui          │
│  per rep in range(100):  seed=rep                                 │
│  ┌────────────────────────────────────────────────────────────┐   │
│  │ 1. get_n_shot_indices: support = 25×per-attacco + 200      │   │
│  │    benigni disallineati; query = tutto il resto            │   │
│  │ 2. Copia del pre-trained (stessi pesi per ogni rep)        │   │
│  │ 3. run_supervised_finetuning:                              │   │
│  │    · behaviour_generator FREEZED                           │   │
│  │    · encoder_mlp UNFREEZED a 0.1×lr (5e-6)                 │   │
│  │    · classifier_head UNFREEZED a 1×lr (5e-5), weight_decay │   │
│  │    · Focal Loss (α inverse-frequency, γ=2)                 │   │
│  │    · GPU-first: support set intero in VRAM, batch=32, AMP  │   │
│  │    · early stopping su loss (patience=10)                  │   │
│  │ 4. Evaluate su query (F1/Recall/AUC)                       │   │
│  │ 5. Salva progresso in fewshot_progress.pkl (resumable)     │   │
│  └────────────────────────────────────────────────────────────┘   │
│  Output: best modello per F1 + medie±std su 100 rep              │
└────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌────────────────────────────────────────────────────────────────────┐
│  FASE 4 · Robustezza & zero-day  (righe 2128–2220)                │
│  ├─ 4a) Calibrazione soglia su pool few-shot (righe 2152–2206)    │
│  │    · PR-curve: soglia con precision≥0.95 e max recall          │
│  │      (fallback max-F1); plot PR + confusion matrix             │
│  │    · complete_test sul never-seen test set: clean + 5 obfusc.  │
│  │      IDP(q=.3) APR(±50%) INP(p=.5) IBP(pb=.3) Handshake morph  │
│  │      (obfuscati SOLO i maliziosi, a livello RAW pre-norm.)     │
│  └─ 4b) Zero-day = Clean di complete_test (righe 1797–1807)       │
│       · benigni mai visti (pool 10k) + maliziosi mai visti (2k)   │
│       · metriche = scenario Clean in ARTS_results.pkl             │
└────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌────────────────────────────────────────────────────────────────────┐
│  SALVATAGGIO (righe 2236–2283)                                     │
│  ARTS_finetuned_best.pth · ARTS_pretrained.pth                    │
│  ARTS_dictionary.pkl (stats) · ARTS_results.pkl (metriche)        │
│  rimozione fewshot_progress.pkl                                   │
└────────────────────────────────────────────────────────────────────┘

---


# Documentation of the ARTS pipeline
This document reports all the details of the ARTS pipeline, including the configuration, data loading, normalization, contrastive pre-training, few-shot fine-tuning, robustness testing, and saving of results. Each phase is described with its corresponding code lines for reference.

1. [Setup](Setup.md)
2. [Normalization](Normalization.md)
3. [Contrastive Pre-training](ContrastivePretraining.md)
4. [Few-shot Fine-tuning](FewShotFinetuning.md)
5. [Robustness & Wild Test](RobustnessWildTest.md)
6. [Saving Results](ResultsSaving.md)