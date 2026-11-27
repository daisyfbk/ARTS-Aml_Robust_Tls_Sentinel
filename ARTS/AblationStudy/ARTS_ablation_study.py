#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ARTS - Modular Ablation Study & Plotting Pipeline (100% aligned with ../ARTS.py)
================================================================================
Posizione del file:
  ARTS/
  ├── ARTS.py
  └── AblationStudy/
      └── ARTS_ablation_study.py

Pipeline allineata al corrente ARTS.py (label-free / self-supervised):
  - Fase 1: Statistiche di normalizzazione Z-score (`ARTS_dictionary.pkl`)
  - Fase 2: Pre-training contrastivo self-supervised su `arts.training_pool`
  - Fase 3: Fit del `BenignRegionScorer` (GMM a 2 componenti sul manifold latente)
  - Fase 4a: Calibrazione label-free della soglia decisionale tramite quantile
             `(1 - TARGET_FPR)` sulla regione benevola (score < 0.5) del Dedicated
             Validation Set (`benign_region_quantile`, come in ARTS.py)
  - Fase 4b: Valutazione sul Never-Seen Test Set tramite `arts.complete_test`
             sui 7 scenari (Clean, IDP_Dummy, APR_Delay, INP_Noise, IBP_Benign,
             Handshake_Morphing, Full_Combined).

Esecuzione in background:
  nohup python ARTS_ablation_study.py > AblationStudy.log 2>&1 &
"""

import contextlib
import copy
import csv
import inspect
import multiprocessing as mp
import os
import pickle
import random
import sys

try:
    mp.set_start_method("fork", force=True)
except (RuntimeError, ValueError):
    pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.mixture import GaussianMixture

# ==============================================================================
#  1. IMPORTAZIONE DIRETTA ED EREDITARIETA' DA ../ARTS.py
# ==============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "Outputs")

if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

_ORIGINAL_CWD = os.getcwd()
os.chdir(PARENT_DIR)
import ARTS as arts  # Esegue automaticamente il data loading e lo split di ARTS.py

BASE_MODEL_DIR = os.path.join(PARENT_DIR, f"TrainedModel_{arts.RUN_TAG}")
DEVICE = getattr(arts, "DEVICE", torch.device("cuda" if torch.cuda.is_available() else "cpu"))

# ==============================================================================
#  2. REGISTRO DELLE VARIANTI DI ABLATION STUDY (ARCHITETTURA LABEL-FREE)
# ==============================================================================
ABLATION_VARIANTS = {
    "full": {
        "label": "ARTS Full",
        "description": "Modello ARTS completo (Baseline label-free inalterata)",
        "pretrain_tag": "standard",
        "skip_pretrain": False,
        "use_transformer": True,
        "use_nonlinear_mlp": True,
        "use_c2_aug": True,
        "use_handshake_morph": True,
        "use_data_zone_aug": True,
        "use_gmm_scorer": True,
        "use_quantile_calib": True,
        "scorer_mode": "gmm",
        "average_random_init": False,
    },
    "no_contrastive": {
        "label": "w/o Contrastive\n(Random Enc.)",
        "description": "Senza Pre-training Contrastivo (salta Fase 2, BenignRegionScorer su encoder random)",
        "pretrain_tag": None,
        "skip_pretrain": True,
        "use_transformer": True,
        "use_nonlinear_mlp": True,
        "use_c2_aug": True,
        "use_handshake_morph": True,
        "use_data_zone_aug": True,
        "use_gmm_scorer": True,
        "use_quantile_calib": True,
        "scorer_mode": "gmm",
        "average_random_init": True,
    },
    "no_transformer": {
        "label": "w/o Transformer\n(Linear Proj.)",
        "description": "Senza Transformer Encoder in DynamicBehaviourGenerator (solo proiezione lineare)",
        "pretrain_tag": "no_transformer",
        "skip_pretrain": False,
        "use_transformer": False,
        "use_nonlinear_mlp": True,
        "use_c2_aug": True,
        "use_handshake_morph": True,
        "use_data_zone_aug": True,
        "use_gmm_scorer": True,
        "use_quantile_calib": True,
        "scorer_mode": "gmm",
        "average_random_init": False,
    },
    "no_encoder_mlp": {
        "label": "w/o Non-Linear\nMLP Head",
        "description": "Senza testa non lineare encoder_mlp (sostituita con singola proiezione lineare)",
        "pretrain_tag": "no_encoder_mlp",
        "skip_pretrain": False,
        "use_transformer": True,
        "use_nonlinear_mlp": False,
        "use_c2_aug": True,
        "use_handshake_morph": True,
        "use_data_zone_aug": True,
        "use_gmm_scorer": True,
        "use_quantile_calib": True,
        "scorer_mode": "gmm",
        "average_random_init": False,
    },
    "no_c2_aug_and_hpo": {
        "label": "w/o C2 Aug.\nand HPO",
        "description": "Senza primitive TLS 1.3 C2-Aware e senza HPO in Fase 2 (solo rumore gaussiano generico)",
        "pretrain_tag": "no_c2_aug_and_hpo",
        "skip_pretrain": False,
        "use_transformer": True,
        "use_nonlinear_mlp": True,
        "use_c2_aug": False,
        "use_handshake_morph": False,
        "use_data_zone_aug": False,
        "use_gmm_scorer": True,
        "use_quantile_calib": True,
        "scorer_mode": "gmm",
        "average_random_init": False,
    },
    "no_data_zone_aug": {
        "label": "w/o Data-Zone\nAugmentation",
        "description": "Senza perturbazioni data-zone (IDP/APR/INP/IBP) in Fase 2, con HPO attivo",
        "pretrain_tag": "no_data_zone_aug",
        "skip_pretrain": False,
        "use_transformer": True,
        "use_nonlinear_mlp": True,
        "use_c2_aug": True,
        "use_handshake_morph": True,
        "use_data_zone_aug": False,
        "use_gmm_scorer": True,
        "use_quantile_calib": True,
        "scorer_mode": "gmm",
        "average_random_init": False,
    },
    "no_handshake_morph": {
        "label": "w/o Handshake\nMorphing (HPO)",
        "description": "Senza Handshake Morphing (HPO) in Fase 2 (solo perturbazioni Data Zone)",
        "pretrain_tag": "no_handshake_morph",
        "skip_pretrain": False,
        "use_transformer": True,
        "use_nonlinear_mlp": True,
        "use_c2_aug": True,
        "use_handshake_morph": False,
        "use_data_zone_aug": True,
        "use_gmm_scorer": True,
        "use_quantile_calib": True,
        "scorer_mode": "gmm",
        "average_random_init": False,
    },
    "no_gmm_scorer": {
        "label": "w/o GMM Region\n(Global Centroid)",
        "description": "Senza clustering GMM a 2 componenti (score unimodale dal centroide globale, calibrazione coerente)",
        "pretrain_tag": "standard",
        "skip_pretrain": False,
        "use_transformer": True,
        "use_nonlinear_mlp": True,
        "use_c2_aug": True,
        "use_handshake_morph": True,
        "use_data_zone_aug": True,
        "use_gmm_scorer": False,
        "use_quantile_calib": True,
        "scorer_mode": "centroid",
        "average_random_init": False,
    },
    "no_gmm_scorer_mahalanobis": {
        "label": "w/o GMM Region\n(1-comp. Gaussian)",
        "description": "Senza GMM a 2 componenti (scoring unimodale con Gaussiana diagonale a 1 componente)",
        "pretrain_tag": "standard",
        "skip_pretrain": False,
        "use_transformer": True,
        "use_nonlinear_mlp": True,
        "use_c2_aug": True,
        "use_handshake_morph": True,
        "use_data_zone_aug": True,
        "use_gmm_scorer": False,
        "use_quantile_calib": True,
        "scorer_mode": "single_gaussian",
        "average_random_init": False,
    },
    "no_quantile_calib": {
        "label": "w/o Quantile\nCalibration",
        "description": "Senza calibrazione quantile TARGET_FPR (soglia fissa a 0.50 sulla posteriore GMM)",
        "pretrain_tag": "standard",
        "skip_pretrain": False,
        "use_transformer": True,
        "use_nonlinear_mlp": True,
        "use_c2_aug": True,
        "use_handshake_morph": True,
        "use_data_zone_aug": True,
        "use_gmm_scorer": True,
        "use_quantile_calib": False,
        "scorer_mode": "gmm",
        "average_random_init": False,
    },
}

SELECTED_VARIANTS = list(ABLATION_VARIANTS.keys())
RANDOM_INIT_SEEDS = list(range(42, 52))
# 42 = seed di inizializzazione del modello principale (encoder riusato);
# 7 = MIX_SEED del RUN_TAG; 43 = terzo seed indipendente.
PRETRAIN_SEEDS = [42, 7, 43]

# Schema version 7: hook di architettura separati da quelli di augmentation,
# HANDSHAKE_LIMIT preservato, calibrazione unimodale full-quantile e FPR catturato.
ABLATION_SCHEMA_VERSION = 7

EXPECTED_PHASE4_STRATEGIES = (
    "Clean",
    "IDP_Dummy",
    "APR_Delay",
    "INP_Noise",
    "IBP_Benign",
    "Handshake_Morphing",
    "Full_Combined",
)


# ==============================================================================
#  3. HOOKS, SCORER ALTERNATIVI E GESTIONE RIPRISTINO SICURO
# ==============================================================================
def _behaviour_generator_forward_no_transformer(self, raw_packets):
    """
    Sostituto di `DynamicBehaviourGenerator.forward` per `no_transformer`.
    Bypassa PositionalEncoding e TransformerEncoder, ritornando solo la proiezione lineare.
    """
    if hasattr(self, "linear_projection"):
        return self.linear_projection(raw_packets)
    for module in self.children():
        if isinstance(module, nn.Linear):
            return module(raw_packets)
    raise AttributeError("DynamicBehaviourGenerator non espone un layer lineare iniziale.")


def _replace_encoder_mlp_with_linear(model):
    """Sostituisce `model.encoder_mlp` con una singola proiezione lineare a pari dimensioni."""
    if not hasattr(model, "encoder_mlp"):
        return model
    linear_layers = [m for m in model.encoder_mlp.modules() if isinstance(m, nn.Linear)]
    if not linear_layers:
        return model
    in_dim = linear_layers[0].in_features
    out_dim = linear_layers[-1].out_features
    device = next(model.parameters()).device
    model.encoder_mlp = nn.Linear(in_dim, out_dim).to(device)
    return model


def _unpack_augmentation_task(task):
    """
    Estrae `(flow, act_prob)` da un task di `pool.map`. Distinguere esplicitamente
    il caso `(flow, act_prob)` da un flusso grezzo di soli 2 pacchetti evita di
    scambiare i due pacchetti per la coppia flow/probabilita'.
    """
    if isinstance(task, tuple) and len(task) == 2:
        return task[0], float(task[1])
    if (
        isinstance(task, list)
        and len(task) == 2
        and isinstance(task[0], list)
        and isinstance(task[1], (int, float, np.floating))
    ):
        return task[0], float(task[1])
    act_prob = float(
        np.random.uniform(arts.AUG_PROB_MIN, arts.AUG_PROB_MAX)
        if hasattr(arts, "AUG_PROB_MIN")
        else 1.0
    )
    return task, act_prob


def _gaussian_jitter_worker(task):
    """
    Worker agnostico al dominio per `no_c2_aug_and_hpo`:
    estrae `flow` dalla tupla `(flow, act_prob)` passata da `pool.map`,
    normalizza il flusso e applica rumore gaussiano i.i.d. sui pacchetti reali.
    """
    flow, _ = _unpack_augmentation_task(task)

    stats = getattr(arts, "worker_shared_stats", None) or getattr(arts, "worker_stats", None)
    norm_flow = arts.normalize_flow_features(flow[:arts.K], stats, K=arts.K)
    arr = np.asarray(norm_flow, dtype=np.float32).copy()
    valid_len = min(len(flow), arts.K)
    if valid_len > 0:
        arr[:valid_len] += np.random.normal(0.0, 0.05, size=arr[:valid_len].shape).astype(np.float32)
    return arr


def _noop_handshake_morphing(flow, handshake_pool=None, handshake_limit=arts.HANDSHAKE_LIMIT, **kwargs):
    """No-op per disattivare HPO in `no_handshake_morph` e `no_c2_aug_and_hpo`."""
    return [pkt.copy() for pkt in flow]


def _noop_c2_aug(flow, k=arts.K, **kw):
    return [pkt.copy() for pkt in flow[:k]]


def _hpo_only_c2_aug(flow, k=arts.K, **kw):
    if not flow:
        return []
    scale = float(np.clip(kw.get("scale", 1.0), 0.05, 1.0))
    if np.random.random() < scale:
        morphed = arts.obfuscate_flow_handshake_padding(
            flow,
            arts.worker_handshake_pool,
            handshake_limit=kw.get("handshake_limit", arts.HANDSHAKE_LIMIT),
            ch_pad_prob=0.50 * scale,
            cf_pad_prob=0.60 * scale,
            s2c_morph_prob=0.65 * scale,
            coalesce_prob=0.35 * scale,
            ccs_toggle_prob=0.25 * scale,
            post_hs_chaff_prob=0.30 * scale,
        )
    else:
        morphed = [pkt.copy() for pkt in flow]
    return morphed[:k]

def _hpo_only_worker(task):
    flow, act_prob = _unpack_augmentation_task(task)
    act_prob = float(np.clip(act_prob, 0.05, 1.0))
    aug = _hpo_only_c2_aug(flow, k=arts.K, scale=act_prob)
    stats = getattr(arts, "worker_shared_stats", None) or getattr(arts, "worker_stats", None)
    return arts.normalize_flow_features(aug, stats, K=arts.K)


class GlobalCentroidScorer:
    """
    Scorer unimodale di ablazione (`no_gmm_scorer`):
    calcola la distanza coseno dal centroide globale del `training_pool`
    (score alto = lontano dal centroide dominante = malevolo), senza alcun GMM.

    Il segno e' deterministico: per definizione di `gmm2_mean` in ARTS.py il
    componente benevolo e' quello con massima similarita' al `global_mean`,
    quindi `sims[benign] >= sims[malicious]` e' sempre vero e lo score deve
    crescere al diminuire della cosine similarity (`sign = -1.0`).
    Lo scorer e' quindi indipendente dal GMM di base, non solo label-free.
    La calibrazione usa il quantile `(1 - TARGET_FPR)` sull'intera distribuzione.
    """

    calibration_mode = "full_quantile"

    def __init__(self, base_scorer, device=DEVICE):
        self.base_scorer = base_scorer
        self.model = base_scorer.model
        self.device = device
        self.method = "global_centroid_cosine"
        mean_vec = np.asarray(base_scorer.global_mean, dtype=np.float64).reshape(-1)
        norm = np.linalg.norm(mean_vec)
        self.centroid = mean_vec / max(norm, 1e-12)
        self.sign = -1.0  # Lontano dal centroide dominante = malevolo
        self.fitted = True

    def score_embeddings(self, embeddings):
        emb = np.asarray(embeddings, dtype=np.float64)
        norms = np.linalg.norm(emb, axis=-1, keepdims=True)
        emb = emb / np.maximum(norms, 1e-12)
        cos_sim = np.clip(emb @ self.centroid, -1.0, 1.0)
        return (0.5 * (1.0 + self.sign * cos_sim)).astype(np.float32)

    def embed_flows(self, flows, normalization_stats, label="centroid-embed"):
        return self.base_scorer.embed_flows(
            flows, normalization_stats, label=label
        )

    @torch.no_grad()
    def score_batch(self, batch_tensor):
        # Usa esattamente lo stesso embedding di `embed_flows`/fit: mass pooling
        # in `forward_encoder`, non un pooling medio ad hoc.
        batch_tensor = batch_tensor.to(self.device)
        emb = self.base_scorer.embed_normalized_batch(batch_tensor)
        scores_np = self.score_embeddings(emb)
        return torch.as_tensor(scores_np, device=batch_tensor.device, dtype=torch.float32)

    def score_flows(self, flows, normalization_stats, label="centroid-score"):
        embeddings = self.base_scorer.embed_flows(
            flows, normalization_stats, label=label
        )
        return self.score_embeddings(embeddings)


class SingleGaussianScorer:
    """
    Controllo unimodale equo (`no_gmm_scorer_mahalanobis`): una sola Gaussiana
    diagonale fittata su tutti gli embedding del training_pool, con scoring
    -log-likelihood trasformato in [0, 1] dalla stessa temperature scaling usata
    in `ARTS.BenignRegionScorer`. Alto = piu' anomalo = malevolo.
    """

    calibration_mode = "full_quantile"

    def __init__(self, base_scorer, train_embeddings, device=DEVICE):
        self.base_scorer = base_scorer
        self.model = base_scorer.model
        self.device = device
        self.method = "single_gaussian_diag"
        H = arts._normalize_embedding_rows(train_embeddings)
        self.gmm = GaussianMixture(
            n_components=1,
            covariance_type="diag",
            reg_covar=1e-4,
            random_state=42,
            n_init=1,
            max_iter=300,
        ).fit(H)
        neg_ll = -self.gmm.score_samples(H).astype(np.float64)
        self.logit_center = 0.0
        self.logit_scale = float(max(np.quantile(np.abs(neg_ll), 0.999) / 6.0, 1e-6))
        self.fitted = True

    def score_embeddings(self, embeddings):
        H = arts._normalize_embedding_rows(embeddings)
        z = (-self.gmm.score_samples(H).astype(np.float64) - self.logit_center) / self.logit_scale
        return (1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))).astype(np.float32)

    def embed_flows(self, flows, normalization_stats, label="single-gaussian-embed"):
        return self.base_scorer.embed_flows(
            flows, normalization_stats, label=label
        )

    @torch.no_grad()
    def score_batch(self, batch_tensor):
        batch_tensor = batch_tensor.to(self.device)
        emb = self.base_scorer.embed_normalized_batch(batch_tensor)
        scores_np = self.score_embeddings(emb)
        return torch.as_tensor(scores_np, device=batch_tensor.device, dtype=torch.float32)

    def score_flows(self, flows, normalization_stats, label="single-gaussian-score"):
        embeddings = self.base_scorer.embed_flows(
            flows, normalization_stats, label=label
        )
        return self.score_embeddings(embeddings)


@contextlib.contextmanager
def apply_architecture_hooks(cfg):
    """
    Modifica solo l'architettura del modello (Transformer / encoder MLP).

    Deve restare attiva per l'intero ciclo dei seed E durante la Fase 4, così
    la valutazione usa la stessa architettura con cui l'encoder e' stato
    addestrato. Non tocca le primitive di augmentation.
    """
    orig_bg_forward = arts.DynamicBehaviourGenerator.forward
    orig_model_init = arts.ARTSModel.__init__

    try:
        if not cfg["use_transformer"]:
            arts.DynamicBehaviourGenerator.forward = _behaviour_generator_forward_no_transformer

        if not cfg["use_nonlinear_mlp"]:
            def _linear_mlp_model_init(self, *args, **kwargs):
                orig_model_init(self, *args, **kwargs)
                _replace_encoder_mlp_with_linear(self)

            arts.ARTSModel.__init__ = _linear_mlp_model_init

        yield
    finally:
        arts.DynamicBehaviourGenerator.forward = orig_bg_forward
        arts.ARTSModel.__init__ = orig_model_init


@contextlib.contextmanager
def apply_pretraining_aug_hooks(cfg):
    """
    Modifica le primitive di augmentation SOLO durante la Fase 2 del singolo
    seed, ripristinandole automaticamente all'uscita per non alterare
    l'attaccante in Fase 4. Viene riaperta a ogni iterazione del ciclo seed:
    in questo modo `seed=7` e `seed=43` addestrano davvero la variante ablata.

    `arts.complete_test` e `arts.obfuscate_flow_combined` risolvono
    `obfuscate_flow_handshake_padding` come globale del modulo a runtime:
    lasciarlo monkeypatchato durante la valutazione disattiverebbe l'HPO
    dell'attaccante in `Handshake_Morphing` e `Full_Combined`.
    """
    orig_c2_aug = arts.c2_aware_augmentation_k20
    orig_hs_pad = arts.obfuscate_flow_handshake_padding
    has_aug_worker = hasattr(arts, "augmented_normalized_worker")
    orig_aug_worker = getattr(arts, "augmented_normalized_worker", None)

    try:
        if not cfg["use_c2_aug"]:
            arts.c2_aware_augmentation_k20 = _noop_c2_aug
            arts.obfuscate_flow_handshake_padding = _noop_handshake_morphing
            if has_aug_worker:
                arts.augmented_normalized_worker = _gaussian_jitter_worker

        elif not cfg["use_handshake_morph"]:
            # Il solo no-op di HPO e' sufficiente: HANDSHAKE_LIMIT resta 8,
            # altrimenti `find_tls13_handshake_end` ritornerebbe -1 sui flussi
            # con Client Finished non rilevato, disattivando anche la data-zone.
            arts.obfuscate_flow_handshake_padding = _noop_handshake_morphing

        elif not cfg.get("use_data_zone_aug", True):
            arts.c2_aware_augmentation_k20 = _hpo_only_c2_aug
            if has_aug_worker:
                arts.augmented_normalized_worker = _hpo_only_worker

            arts.c2_aware_augmentation_k20 = _hpo_only_c2_aug
            if has_aug_worker:
                arts.augmented_normalized_worker = _hpo_only_worker

        yield
    finally:
        arts.c2_aware_augmentation_k20 = orig_c2_aug
        arts.obfuscate_flow_handshake_padding = orig_hs_pad
        if has_aug_worker:
            arts.augmented_normalized_worker = orig_aug_worker


# ==============================================================================
#  4. HELPER PER PRE-TRAINING, SCORING E CALIBRAZIONE LABEL-FREE
# ==============================================================================
def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _mean_std(values):
    arr = np.asarray(values, dtype=float)
    return float(np.mean(arr)), float(np.std(arr))


def instantiate_variant_model(cfg):
    model = arts.ARTSModel().to(DEVICE)
    if not cfg["use_nonlinear_mlp"]:
        _replace_encoder_mlp_with_linear(model)
    return model


def run_arts_phase2_pretraining(cfg, normalization_stats, ckpt_path):
    """
    Invoca la routine di pre-training contrastivo di `ARTS.py` adattandosi
    automaticamente alla firma esportata da `arts`.
    """
    os.environ["ARTS_PRETRAIN_CHECKPOINT"] = ckpt_path

    candidate_names = (
        "run_contrastive_pretraining_with_recycling",
        "run_contrastive_pretraining",
        "train_contrastive_encoder",
    )
    train_fn = None
    for fn_name in candidate_names:
        if hasattr(arts, fn_name):
            train_fn = getattr(arts, fn_name)
            break
    if train_fn is None:
        raise AttributeError(
            f"Nessuna funzione di pre-training contrastivo trovata in ARTS.py tra {candidate_names}"
        )

    sig = inspect.signature(train_fn)
    params = list(sig.parameters.keys())
    default_epochs = int(getattr(arts, "PRETRAIN_MAX_EPOCHS", 150))
    default_bs = int(getattr(arts, "PRETRAIN_BATCH_SIZE", 256))

    kwargs = {}
    if "epochs" in sig.parameters:
        kwargs["epochs"] = default_epochs
    if "batch_size" in sig.parameters:
        kwargs["batch_size"] = default_bs
    if "checkpoint_path" in sig.parameters:
        kwargs["checkpoint_path"] = ckpt_path
    if "model" in sig.parameters:
        kwargs["model"] = instantiate_variant_model(cfg)

    # Disambigua firma label-free (training_pool, normalization_stats) vs legacy (benign, mal, stats)
    # Disambigua le firme possibili di ARTS.py:
    # (model, training_pool, normalization_stats, ...) vs (training_pool, normalization_stats, ...)
    if params and "model" in params[0].lower():
        pretrained_model = train_fn(
            instantiate_variant_model(cfg),
            arts.training_pool,
            normalization_stats,
            **kwargs,
        )
    elif len(params) >= 3 and "malicious" in params[1].lower():
        pretrained_model = train_fn(
            arts.training_pool, [], normalization_stats, **kwargs
        )
    else:
        pretrained_model = train_fn(
            arts.training_pool, normalization_stats, **kwargs
        )

    return pretrained_model.to(DEVICE)


def load_persisted_scorer(model):
    """Carica il BenignRegionScorer già calibrato in `TrainedModel_<RUN_TAG>/ARTS_scorer.pkl`."""
    scorer_path = os.path.join(BASE_MODEL_DIR, "ARTS_scorer.pkl")
    if not os.path.exists(scorer_path):
        return None
    with open(scorer_path, "rb") as f:
        state = pickle.load(f)

    scorer = arts.BenignRegionScorer(
        state.get("scoring_method", arts.SCORING_METHOD),
        model=model,
        device=DEVICE,
    )
    missing = [key for key in ("logit_center", "logit_scale") if key not in state]
    if missing:
        raise RuntimeError(
            f"Scorer state {scorer_path} is missing {missing}: it predates the "
            "anti-saturation log-odds scaling in ARTS.py. Rerun ARTS.py to regenerate it."
        )
    scorer.global_mean = state["global_mean"]
    scorer.benign_component = int(state["benign_component"])
    scorer.malicious_component = int(state["malicious_component"])
    scorer.gmm = state["gmm"]
    scorer.logit_center = float(state["logit_center"])
    scorer.logit_scale = float(state["logit_scale"])
    scorer.fitted = True
    return scorer


def fit_variant_scorer(model, cfg, normalization_stats, reuse_base_scorer=False):
    """
    Costruisce lo scorer di Fase 3 per la variante corrente:
      - `scorer_mode="gmm"`: `arts.BenignRegionScorer` (2 componenti)
      - `scorer_mode="centroid"`: similarita' dal centroide globale
      - `scorer_mode="single_gaussian"`: Gaussiana diagonale a 1 componente
    """
    model.eval()
    base_scorer = load_persisted_scorer(model) if reuse_base_scorer else None
    train_embeddings = None

    if base_scorer is None:
        base_scorer = arts.BenignRegionScorer(
            arts.SCORING_METHOD, model=model, device=DEVICE
        )
        train_embeddings = base_scorer.embed_flows(
            arts.training_pool, normalization_stats, label="ablation-scorer-fit"
        )
        base_scorer.fit(train_embeddings)

    scorer_mode = cfg.get("scorer_mode", "gmm")
    if scorer_mode == "gmm":
        return base_scorer

    if train_embeddings is None:
        train_embeddings = base_scorer.embed_flows(
            arts.training_pool, normalization_stats, label="ablation-scorer-fit"
        )

    if scorer_mode == "centroid":
        return GlobalCentroidScorer(base_scorer, device=DEVICE)
    if scorer_mode == "single_gaussian":
        return SingleGaussianScorer(base_scorer, train_embeddings, device=DEVICE)

    raise ValueError(f"Modalita' scorer non supportata: {scorer_mode}")


def calibrate_label_free_threshold(scorer, val_flows, normalization_stats, cfg):
    """
    Calibra la soglia decisionale in Fase 4a:
      - scorer GMM: quantile label-free `(1 - TARGET_FPR)` sulla regione benevola
        (`score < 0.5`), come in ARTS.py;
      - scorer unimodale (`full_quantile`): quantile `(1 - TARGET_FPR)` su
        TUTTA la distribuzione dei punteggi, senza troncare alla mediana.
        Sotto l'assunzione label-free di maggioranza benigna, il 99° percentile
        della mistura e' >= quello della componente benigna: FPR controllato
        al ribasso, al costo di un possibile calo di richiamo. Troncare alla
        mediana darebbe invece il ~49.5° percentile globale (FPR ~0.4);
      - `use_quantile_calib=False`: soglia fissa non calibrata `0.50`.
    """
    val_scores = np.asarray(
        scorer.score_flows(val_flows, normalization_stats, label="ablation-val-calib"),
        dtype=np.float64,
    )
    if not cfg["use_quantile_calib"]:
        threshold = 0.50
        print("  [Ablation] Quantile calibration disattivata -> threshold = 0.500000")
        return threshold

    if getattr(scorer, "calibration_mode", None) == "full_quantile":
        threshold = float(np.quantile(val_scores, 1.0 - arts.TARGET_FPR))
        print(
            f"  [Calibration] Quantile unimodale (1 - {arts.TARGET_FPR}) su "
            f"{len(val_scores)} flussi -> threshold = {threshold:.6f}"
        )
        return threshold

    if getattr(scorer, "gmm", None) is not None:
        benign_region_scores = val_scores[val_scores < 0.5]
        if benign_region_scores.size >= 100:
            threshold = float(np.quantile(benign_region_scores, 1.0 - arts.TARGET_FPR))
        else:
            threshold = 0.50  # Fallback al confine naturale del GMM (Delta = 0)
        print(
            f"  [Calibration] {arts.CALIBRATION_MODE} (1 - {arts.TARGET_FPR}) su "
            f"{benign_region_scores.size}/{len(val_scores)} flussi benevoli -> "
            f"threshold = {threshold:.6f}"
        )
    else:
        threshold = float(np.quantile(val_scores, 1.0 - arts.TARGET_FPR))
        print(
            f"  [Calibration] Quantile (1 - {arts.TARGET_FPR}) su {len(val_scores)} flussi -> "
            f"threshold = {threshold:.6f}"
        )
    return threshold


def build_phase4_donor_pools(scorer, normalization_stats, threshold):
    """Costruisce i donor pool di Fase 4 esattamente come in ARTS.py (solo traffico benevolo)."""
    if getattr(arts, "DONOR_REFINEMENT_FROM_CLUSTER", False) and hasattr(scorer, "embed_flows"):
        train_embs = scorer.embed_flows(
            arts.training_pool, normalization_stats, label="ablation-donor-refinement"
        )
        train_scores = scorer.score_embeddings(train_embs)
        benign_donors = [
            flow for flow, sc in zip(arts.training_pool, train_scores) if sc < threshold
        ]
        if len(benign_donors) < 32:
            benign_donors = list(arts.train_benign_pool)
    else:
        benign_donors = list(arts.train_benign_pool)

    handshake_pool = arts.build_benign_handshake_pool(
        benign_donors, handshake_limit=arts.HANDSHAKE_LIMIT
    )
    benign_pool = arts.build_benign_pool(benign_donors, num_samples=100)
    return benign_pool, handshake_pool


def evaluate_model_phase4(
    variant_name,
    cfg,
    model,
    normalization_stats,
    val_flows,
    test_flows,
    test_labels,
    test_sources,
    reuse_base_scorer=False,
    seed_tag="",
):
    """Esegue Fase 3 (Scorer), Fase 4a (Calibrazione) e Fase 4b (`arts.complete_test`)."""
    print(f"  Fase 3 & 4: Valutazione '{variant_name}'{seed_tag}...")
    scorer = fit_variant_scorer(
        model, cfg, normalization_stats, reuse_base_scorer=reuse_base_scorer
    )
    threshold = calibrate_label_free_threshold(
        scorer, val_flows, normalization_stats, cfg
    )

    np.random.seed(42)
    random.seed(42)
    benign_pool, handshake_pool = build_phase4_donor_pools(
        scorer, normalization_stats, threshold
    )

    # Cattura degli score per calcolare l'FPR empirico senza toccare ARTS.py.
    # `complete_test` valuta gli scenari in ordine e passa sempre i benigni
    # prima dei malevoli, quindi ogni blocco di `len(test_flows)` score ha i
    # primi `n_benign` elementi relativi a traffico benigno.
    captured_scores = []

    def _capturing_score_fn(batch):
        scores = scorer.score_batch(batch)
        captured_scores.append(scores.detach().cpu().numpy().reshape(-1))
        return scores

    np.random.seed(0)
    random.seed(0)
    complete_kwargs = dict(
        benign_pool=benign_pool,
        handshake_pool=handshake_pool,
        threshold=threshold,
        graph_dir=None,
        score_fn=_capturing_score_fn,
    )
    if "sources" in inspect.signature(arts.complete_test).parameters and test_sources is not None:
        complete_kwargs["sources"] = test_sources

    strategy_summary = arts.complete_test(
        model,
        test_flows,
        test_labels,
        normalization_stats,
        **complete_kwargs,
    )

    all_scores = np.concatenate(captured_scores) if captured_scores else np.array([])
    n_flows = len(test_flows)
    n_benign = len(arts.test_benign_from_pool)
    expected_scores = len(strategy_summary) * n_flows
    if n_benign > 0 and n_flows > 0 and all_scores.size == expected_scores:
        for idx, strat_metrics in enumerate(strategy_summary.values()):
            block = all_scores[idx * n_flows:(idx + 1) * n_flows]
            strat_metrics["fpr"] = float(np.mean(block[:n_benign] >= threshold))
    else:
        print(
            f"  [WARNING] Cattura score non allineata "
            f"({all_scores.size} score, attesi {expected_scores}): FPR non calcolato."
        )

    # Gli scenari che applicano HPO non devono avere metriche identiche a Clean:
    # se succede, quasi certamente un hook di augmentation ha disattivato
    # l'obfuscazione dell'attaccante durante la valutazione.
    clean_metrics = strategy_summary.get("Clean", {})
    for scenario in ("Handshake_Morphing", "Full_Combined"):
        scenario_metrics = strategy_summary.get(scenario, {})
        if clean_metrics and scenario_metrics and all(
            np.isclose(scenario_metrics.get(key, -1.0), clean_metrics.get(key, -2.0))
            for key in ("f1", "recall", "auc")
        ):
            print(
                f"  [WARNING] '{variant_name}': '{scenario}' ha metriche identiche a 'Clean'. "
                "Verificare che l'obfuscazione non sia stata disattivata da un hook."
            )

    for strat_metrics in strategy_summary.values():
        strat_metrics["fnr"] = float(1.0 - strat_metrics.get("recall", 0.0))

    return float(threshold), strategy_summary


# ==============================================================================
#  5. GENERAZIONE ISTOGRAMMI COMPARATIVI, HEATMAP E TABELLA CSV
# ==============================================================================
def generate_ablation_plots(all_variant_results, output_dir):
    """
    Genera i grafici comparativi dell'Ablation Study (300 DPI PDF):
      1. ablation_histogram_phase4_clean.pdf         : Test Set Clean (F1, FNR, FPR)
      2. ablation_histogram_phase4_obfuscated.pdf    : Media 6 strategie C2 (F1, FNR, FPR)
      3. ablation_histogram_phase4_full_combined.pdf : Full_Combined (F1, FNR, FPR)
      4. ablation_heatmap_all_scenarios.pdf          : Heatmap F1-Score (10 varianti x 7 scenari)
    """
    os.makedirs(output_dir, exist_ok=True)
    if not all_variant_results:
        print("Nessun risultato disponibile per generare i grafici.")
        return

    variant_keys = list(all_variant_results.keys())
    labels = [ABLATION_VARIANTS.get(k, {}).get("label", k) for k in variant_keys]
    x = np.arange(len(variant_keys))
    width = 0.27

    sns.set_theme(style="whitegrid")
    color_f1 = "#1f77b4"
    color_fnr = "#d62728"
    color_fpr = "#ff7f0e"

    def _annotate_bars(ax, rects, color_hex):
        for rect in rects:
            h = rect.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color=color_hex,
            )

    def _plot_f1_fnr_bar(f1_vals, fnr_vals, fpr_vals, f1_stds, fnr_stds, fpr_stds, title, filename):
        fig, ax = plt.subplots(figsize=(max(11.5, len(variant_keys) * 1.8), 6))
        r1 = ax.bar(
            x - width, f1_vals, width, yerr=f1_stds, capsize=4,
            label="F1-Score (↑ migliore)", color=color_f1, edgecolor="black", alpha=0.9
        )
        r2 = ax.bar(
            x, fnr_vals, width, yerr=fnr_stds, capsize=4,
            label="FNR - False Negative Rate (↓ migliore)", color=color_fnr, edgecolor="black", alpha=0.9
        )
        r3 = ax.bar(
            x + width, fpr_vals, width, yerr=fpr_stds, capsize=4,
            label="FPR - False Positive Rate (↓ migliore)", color=color_fpr, edgecolor="black", alpha=0.9
        )
        ax.set_ylabel("Score / Rate [0.0 - 1.0]", fontsize=12, fontweight="bold")
        ax.set_title(title, fontsize=13.5, fontweight="bold", pad=15)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10.5, fontweight="bold")
        ax.set_ylim(0.0, 1.16)
        ax.legend(loc="upper right", fontsize=10, frameon=True)
        _annotate_bars(ax, r1, "#0b3c68")
        _annotate_bars(ax, r2, "#801112")
        _annotate_bars(ax, r3, "#8a4400")
        plt.tight_layout()
        out_path = os.path.join(output_dir, filename)
        plt.savefig(out_path, dpi=300, format="pdf")
        plt.close()
        print(f"[+] Salvato grafico: {out_path}")

    # --- 1. Clean Traffic ---
    clean_f1, clean_fnr, clean_fpr, clean_f1_std, clean_fnr_std, clean_fpr_std = [], [], [], [], [], []
    for k in variant_keys:
        d = all_variant_results[k]["phase4_wild_test"]["per_strategy"].get("Clean", {})
        clean_f1.append(d.get("f1", 0.0))
        clean_fnr.append(d.get("fnr", 1.0 - d.get("recall", 0.0)))
        clean_fpr.append(d.get("fpr", 0.0))
        clean_f1_std.append(d.get("f1_std", 0.0))
        clean_fnr_std.append(d.get("fnr_std", 0.0))
        clean_fpr_std.append(d.get("fpr_std", 0.0))

    _plot_f1_fnr_bar(
        clean_f1, clean_fnr, clean_fpr, clean_f1_std, clean_fnr_std, clean_fpr_std,
        "ARTS Ablation Study - Never-Seen Test Set (Clean TLS 1.3 Traffic)",
        "ablation_histogram_phase4_clean.pdf",
    )

    # --- 2. Media sulle 6 strategie di Offuscamento C2 ---
    obf_f1, obf_fnr, obf_fpr, obf_f1_std, obf_fnr_std, obf_fpr_std = [], [], [], [], [], []
    for k in variant_keys:
        per_strat = all_variant_results[k]["phase4_wild_test"]["per_strategy"]
        obf_keys = [s for s in per_strat.keys() if s != "Clean"]
        obf_f1.append(float(np.mean([per_strat[s]["f1"] for s in obf_keys])))
        obf_fnr.append(float(np.mean([per_strat[s].get("fnr", 1.0 - per_strat[s]["recall"]) for s in obf_keys])))
        obf_fpr.append(float(np.mean([per_strat[s].get("fpr", 0.0) for s in obf_keys])))
        obf_f1_std.append(float(np.mean([per_strat[s].get("f1_std", 0.0) for s in obf_keys])))
        obf_fnr_std.append(float(np.mean([per_strat[s].get("fnr_std", 0.0) for s in obf_keys])))
        obf_fpr_std.append(float(np.mean([per_strat[s].get("fpr_std", 0.0) for s in obf_keys])))

    _plot_f1_fnr_bar(
        obf_f1, obf_fnr, obf_fpr, obf_f1_std, obf_fnr_std, obf_fpr_std,
        "ARTS Ablation Study - Robustness Across All 6 TLS 1.3 C2 Obfuscations\n"
        "(Mean over IDP, APR, INP, IBP, Handshake Morphing, Full Combined)",
        "ablation_histogram_phase4_obfuscated.pdf",
    )

    # --- 3. Scenario Full_Combined ---
    comb_f1, comb_fnr, comb_fpr, comb_f1_std, comb_fnr_std, comb_fpr_std = [], [], [], [], [], []
    for k in variant_keys:
        d = all_variant_results[k]["phase4_wild_test"]["per_strategy"].get("Full_Combined", {})
        comb_f1.append(d.get("f1", 0.0))
        comb_fnr.append(d.get("fnr", 1.0 - d.get("recall", 0.0)))
        comb_fpr.append(d.get("fpr", 0.0))
        comb_f1_std.append(d.get("f1_std", 0.0))
        comb_fnr_std.append(d.get("fnr_std", 0.0))
        comb_fpr_std.append(d.get("fpr_std", 0.0))

    _plot_f1_fnr_bar(
        comb_f1, comb_fnr, comb_fpr, comb_f1_std, comb_fnr_std, comb_fpr_std,
        "ARTS Ablation Study - Full Combined Obfuscation (All 5 Strategies Active)",
        "ablation_histogram_phase4_full_combined.pdf",
    )

    # --- 4. Heatmap F1-Score su tutti e 7 gli scenari ---
    scenarios = list(EXPECTED_PHASE4_STRATEGIES)
    matrix = np.array([
        [
            all_variant_results[k]["phase4_wild_test"]["per_strategy"]
            .get(s, {})
            .get("f1", 0.0)
            for s in scenarios
        ]
        for k in variant_keys
    ])

    fig, ax = plt.subplots(figsize=(11, max(5.5, len(variant_keys) * 0.75)))
    im = ax.imshow(matrix, aspect="auto", cmap="RdYlGn", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(scenarios)))
    ax.set_xticklabels(scenarios, rotation=25, ha="right", fontsize=10.5, fontweight="bold")
    ax.set_yticks(np.arange(len(variant_keys)))
    ax.set_yticklabels(
        [ABLATION_VARIANTS[k]["label"].replace("\n", " ") for k in variant_keys],
        fontsize=10.5, fontweight="bold"
    )
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(
                j, i, f"{matrix[i, j]:.3f}",
                ha="center", va="center", fontsize=9.5, fontweight="bold", color="black"
            )
    plt.colorbar(im, ax=ax, label="F1-Score")
    ax.set_title(
        "ARTS Ablation Study - F1-Score Across All Evaluation Scenarios",
        fontsize=13.5, fontweight="bold", pad=12
    )
    plt.tight_layout()
    hm_path = os.path.join(output_dir, "ablation_heatmap_all_scenarios.pdf")
    plt.savefig(hm_path, dpi=300, format="pdf")
    plt.close()
    print(f"[+] Salvata heatmap completa: {hm_path}")


def export_summary_csv(all_variant_results, csv_path):
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "variant", "description", "n_random_inits", "threshold", "threshold_std",
            "strategy", "f1", "f1_std", "recall", "recall_std", "fnr", "fnr_std",
            "fpr", "fpr_std", "auc", "auc_std", "auc_oriented", "auc_oriented_std"
        ])
        for v_name, payload in all_variant_results.items():
            p4 = payload["phase4_wild_test"]
            for strat_name, m in p4["per_strategy"].items():
                writer.writerow([
                    v_name,
                    ABLATION_VARIANTS[v_name]["description"],
                    payload.get("n_random_inits", 1),
                    f"{p4['threshold']:.6f}",
                    f"{p4.get('threshold_std', 0.0):.6f}",
                    strat_name,
                    f"{m['f1']:.6f}",
                    f"{m.get('f1_std', 0.0):.6f}",
                    f"{m['recall']:.6f}",
                    f"{m.get('recall_std', 0.0):.6f}",
                    f"{m.get('fnr', 1.0 - m['recall']):.6f}",
                    f"{m.get('fnr_std', 0.0):.6f}",
                    f"{m.get('fpr', 0.0):.6f}",
                    f"{m.get('fpr_std', 0.0):.6f}",
                    f"{m['auc']:.6f}",
                    f"{m.get('auc_std', 0.0):.6f}",
                    f"{m.get('auc_oriented', m['auc']):.6f}",
                    f"{m.get('auc_oriented_std', 0.0):.6f}",
                ])
    print(f"[+] Salvata tabella CSV: {csv_path}")


# ==============================================================================
#  6. ESECUZIONE DELLA PIPELINE DI ABLATION STUDY
# ==============================================================================
def aggregate_random_init_results(variant_name, cfg, per_init):
    strategy_names = list(per_init[0]["phase4"].keys())
    per_strategy = {}
    for strategy_name in strategy_names:
        rows = [r["phase4"][strategy_name] for r in per_init]
        f1_mean, f1_std = _mean_std([row["f1"] for row in rows])
        recall_mean, recall_std = _mean_std([row["recall"] for row in rows])
        fnr_mean, fnr_std = _mean_std([row.get("fnr", 1.0 - row["recall"]) for row in rows])
        fpr_mean, fpr_std = _mean_std([row.get("fpr", 0.0) for row in rows])
        auc_mean, auc_std = _mean_std([row["auc"] for row in rows])
        auc_oriented_mean, auc_oriented_std = _mean_std(
            [max(row["auc"], 1.0 - row["auc"]) for row in rows]
        )
        per_strategy[strategy_name] = {
            "f1": f1_mean,
            "f1_std": f1_std,
            "recall": recall_mean,
            "recall_std": recall_std,
            "fnr": fnr_mean,
            "fnr_std": fnr_std,
            "fpr": fpr_mean,
            "fpr_std": fpr_std,
            "auc": auc_mean,
            "auc_std": auc_std,
            "auc_oriented": auc_oriented_mean,
            "auc_oriented_std": auc_oriented_std,
        }

    threshold_mean, threshold_std = _mean_std([r["threshold"] for r in per_init])
    return {
        "schema_version": ABLATION_SCHEMA_VERSION,
        "variant_name": variant_name,
        "variant_config": cfg,
        "run_tag": arts.RUN_TAG,
        "n_random_inits": len(per_init),
        "random_init_seeds": [r["seed"] for r in per_init],
        "average_random_init": True,
        "eval_hooks_restored": True,
        "per_init": per_init,
        "phase4_wild_test": {
            "threshold": threshold_mean,
            "threshold_std": threshold_std,
            "per_strategy": per_strategy,
        },
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "graphs"), exist_ok=True)

    print("=" * 80)
    print(f"ARTS ABLATION STUDY - RUN_TAG: {arts.RUN_TAG}")
    print("=" * 80)

    # --------------------------------------------------------------------------
    # Fase 1: Caricamento/Calcolo Statistiche di Normalizzazione e Pool
    # --------------------------------------------------------------------------
    base_dict_path = os.path.join(BASE_MODEL_DIR, "ARTS_dictionary.pkl")
    local_dict_path = os.path.join(OUTPUT_DIR, "ARTS_dictionary.pkl")

    if os.path.exists(base_dict_path):
        print(f"[Cache] Caricamento statistiche di normalizzazione da: {base_dict_path}")
        with open(base_dict_path, "rb") as f:
            normalization_stats = pickle.load(f)
    elif os.path.exists(local_dict_path):
        print(f"[Cache] Caricamento statistiche di normalizzazione da: {local_dict_path}")
        with open(local_dict_path, "rb") as f:
            normalization_stats = pickle.load(f)
    else:
        print("[Fase 1] Calcolo statistiche di normalizzazione su arts.training_pool...")
        normalization_stats = arts.build_normalization_stats(arts.training_pool)
        with open(local_dict_path, "wb") as f:
            pickle.dump(normalization_stats, f)

    # Popola le variabili globali usate dai worker di multiprocessing in Fase 2
    arts.worker_shared_stats = normalization_stats
    arts.worker_handshake_pool = arts.build_benign_handshake_pool(
        arts.training_pool, handshake_limit=arts.HANDSHAKE_LIMIT
    )
    arts.worker_benign_pool = arts.build_benign_pool(arts.training_pool, num_samples=100)

    # Dedicated Validation Set (calibrazione quantile label-free)
    val_flows = arts.val_benign_from_pool + arts.val_malicious_pool
    print(
        f"[*] Dedicated Validation Set: {len(val_flows)} flussi "
        f"(benign={len(arts.val_benign_from_pool)}, malicious={len(arts.val_malicious_pool)})"
    )

    # Never-Seen Test Set (valutazione finale)
    test_flows = arts.test_benign_from_pool + arts.test_malicious_pool
    test_labels = [0] * len(arts.test_benign_from_pool) + [1] * len(arts.test_malicious_pool)
    test_sources = None
    if hasattr(arts, "test_benign_sources") and hasattr(arts, "test_malicious_source_names"):
        test_sources = arts.test_benign_sources + arts.test_malicious_source_names

    print(
        f"[*] Never-Seen Test Set: {len(test_flows)} flussi "
        f"(benign={len(arts.test_benign_from_pool)}, malicious={len(arts.test_malicious_pool)})"
    )

    all_variant_results = {}

    # --------------------------------------------------------------------------
    # Ciclo sulle 10 Varianti di Ablation Study
    # --------------------------------------------------------------------------
    for variant_name in SELECTED_VARIANTS:
        cfg = ABLATION_VARIANTS[variant_name]
        print("\n" + "=" * 80)
        print(f"  VARIANTE: {variant_name} - {cfg['description']}")
        print("=" * 80)

        variant_results_path = os.path.join(
            OUTPUT_DIR, f"ARTS_results_{arts.RUN_TAG}_{variant_name}.pkl"
        )

        if os.path.exists(variant_results_path):
            with open(variant_results_path, "rb") as f:
                cached_results = pickle.load(f)

            # Nessuna migrazione dallo schema 6: l'FPR e' una metrica nuova e
            # tutte le varianti vanno ricalcolate con la stessa definizione.
            # I pesi di pre-training validi vengono pero' riusati.
            cached_per_strategy = cached_results.get("phase4_wild_test", {}).get("per_strategy", {})
            cached_strategies = set(cached_per_strategy.keys())
            cache_valid = (
                cached_results.get("schema_version") == ABLATION_SCHEMA_VERSION
                and cached_results.get("run_tag") == arts.RUN_TAG
                and set(EXPECTED_PHASE4_STRATEGIES).issubset(cached_strategies)
                and all("fpr" in m for m in cached_per_strategy.values())
            )
            expected_seeds = (
                RANDOM_INIT_SEEDS if cfg.get("average_random_init") else PRETRAIN_SEEDS
            )
            cache_valid = cache_valid and (
                cached_results.get("random_init_seeds") == expected_seeds
            )

            # Le varianti che disattivano HPO/C2-aware in Fase 2 richiedono il
            # ripristino degli hook prima della Fase 4: i vecchi risultati non
            # possono essere riutilizzati (l'attaccante era disattivato in test).
            eval_hooks_needed = (
                not cfg.get("use_c2_aug", True)
                or not cfg.get("use_handshake_morph", True)
                or not cfg.get("use_data_zone_aug", True)
            )
            if eval_hooks_needed:
                cache_valid = cache_valid and bool(
                    cached_results.get("eval_hooks_restored", False)
                )

            if cache_valid:
                print(f"  [Cache] Risultati validi trovati: {variant_results_path}")
                all_variant_results[variant_name] = cached_results
                continue

            print(f"  [Cache] Cache obsoleta per '{variant_name}': ricalcolo.")

        # Gli hook architetturali restano attivi per tutti i seed e per la Fase 4;
        # quelli di augmentation vengono applicati solo attorno alla Fase 2.
        with apply_architecture_hooks(cfg):
            # Caso A: Variante senza pre-training contrastivo -> media su 10 seed random
            if cfg.get("average_random_init"):
                init_progress_path = os.path.join(
                    OUTPUT_DIR,
                    "checkpoints",
                    f"random_init_{arts.RUN_TAG}_{variant_name}_s{ABLATION_SCHEMA_VERSION}.pkl",
                )
                completed = {}
                if os.path.exists(init_progress_path):
                    with open(init_progress_path, "rb") as f:
                        loaded = pickle.load(f)
                    if isinstance(loaded, list):
                        completed = {r["seed"]: r for r in loaded}

                per_init = []
                for idx_s, init_seed in enumerate(RANDOM_INIT_SEEDS, start=1):
                    if init_seed in completed:
                        print(
                            f"  [Cache] Random init {idx_s}/{len(RANDOM_INIT_SEEDS)} "
                            f"(seed={init_seed}) già completata."
                        )
                        per_init.append(completed[init_seed])
                        continue

                    print(
                        f"\n  --- Random Init {idx_s}/{len(RANDOM_INIT_SEEDS)} (seed={init_seed}) ---"
                    )
                    set_global_seed(init_seed)
                    rand_model = instantiate_variant_model(cfg)
                    threshold, p4_summary = evaluate_model_phase4(
                        variant_name,
                        cfg,
                        rand_model,
                        normalization_stats,
                        val_flows,
                        test_flows,
                        test_labels,
                        test_sources,
                        reuse_base_scorer=False,
                        seed_tag=f" | seed={init_seed}",
                    )
                    init_row = {
                        "seed": init_seed,
                        "threshold": threshold,
                        "phase4": p4_summary,
                    }
                    per_init.append(init_row)
                    completed[init_seed] = init_row
                    with open(init_progress_path, "wb") as f:
                        pickle.dump(list(completed.values()), f)

                    del rand_model
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                variant_payload = aggregate_random_init_results(variant_name, cfg, per_init)
                if os.path.exists(init_progress_path):
                    os.remove(init_progress_path)

            # Caso B: Varianti con encoder pre-addestrato (standard o ablato in Fase 2)
            else:
                pretrain_tag = cfg["pretrain_tag"]
                per_init = []

                for seed_idx, init_seed in enumerate(PRETRAIN_SEEDS, start=1):
                    print(
                        f"\n  --- Pretrain seed {seed_idx}/{len(PRETRAIN_SEEDS)} "
                        f"(seed={init_seed}) ---"
                    )
                    set_global_seed(init_seed)

                    seed_pretrain_path = os.path.join(
                        OUTPUT_DIR,
                        f"ARTS_pretrained_{arts.RUN_TAG}_{pretrain_tag}_s{init_seed}.pth",
                    )

                    pretrained_model = instantiate_variant_model(cfg)
                    loaded_from_cache = False

                    # Il seed 42 della variante `full` riusa direttamente l'encoder
                    # del modello principale (gia' addestrato a 150 epoch).
                    if pretrain_tag == "standard" and init_seed == PRETRAIN_SEEDS[0]:
                        for cand_path in (
                            os.path.join(BASE_MODEL_DIR, "ARTS_pretrained.pth"),
                            os.path.join(BASE_MODEL_DIR, "ARTS_model.pth"),
                        ):
                            if os.path.exists(cand_path):
                                print(f"  [Cache] Riuso encoder base da: {cand_path}")
                                pretrained_model.load_state_dict(
                                    torch.load(cand_path, map_location=DEVICE)
                                )
                                loaded_from_cache = True
                                break

                    if not loaded_from_cache and os.path.exists(seed_pretrain_path):
                        print(f"  [Cache] Riuso encoder ablazione da: {seed_pretrain_path}")
                        pretrained_model.load_state_dict(
                            torch.load(seed_pretrain_path, map_location=DEVICE)
                        )
                        loaded_from_cache = True

                    if not loaded_from_cache:
                        print(
                            f"  [Fase 2] Avvio pre-training contrastivo "
                            f"({pretrain_tag}, seed={init_seed})..."
                        )
                        ckpt_path = os.path.join(
                            OUTPUT_DIR,
                            "checkpoints",
                            f"pretrain_{arts.RUN_TAG}_{pretrain_tag}_s{init_seed}_latest.pt",
                        )
                        # Hook riapplicati a OGNI seed: senza questo, seed=7 e
                        # seed=43 addestrerebbero ARTS Full invece della variante.
                        with apply_pretraining_aug_hooks(cfg):
                            pretrained_model = run_arts_phase2_pretraining(
                                cfg, normalization_stats, ckpt_path
                            )
                        torch.save(pretrained_model.state_dict(), seed_pretrain_path)

                    set_global_seed(init_seed)
                    threshold, p4_summary = evaluate_model_phase4(
                        variant_name,
                        cfg,
                        pretrained_model,
                        normalization_stats,
                        val_flows,
                        test_flows,
                        test_labels,
                        test_sources,
                        reuse_base_scorer=(
                            variant_name == "full" and init_seed == PRETRAIN_SEEDS[0]
                        ),
                    )
                    per_init.append(
                        {"seed": init_seed, "threshold": threshold, "phase4": p4_summary}
                    )

                    del pretrained_model
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                variant_payload = aggregate_random_init_results(variant_name, cfg, per_init)

        with open(variant_results_path, "wb") as f:
            pickle.dump(variant_payload, f)
        all_variant_results[variant_name] = variant_payload

    # --------------------------------------------------------------------------
    # Tabella Riassuntiva Finale, CSV e Istogrammi
    # --------------------------------------------------------------------------
    print("\n" + "=" * 112)
    print("  RIEPILOGO FINALE ABLATION STUDY (Never-Seen Test Set - F1, FNR, FPR)")
    print("=" * 112)
    header = (
        f"{'Variante':22s} | {'Clean F1':10s} | {'Clean FNR':10s} | {'Clean FPR':10s} | "
        f"{'Mean Obf F1':11s} | {'Mean Obf FNR':12s} | {'Mean Obf FPR':12s} | "
        f"{'Combined F1':11s} | {'Combined FNR':12s}"
    )
    print(header)
    print("-" * len(header))

    for v_name, res in all_variant_results.items():
        per_s = res["phase4_wild_test"]["per_strategy"]
        clean_d = per_s.get("Clean", {})
        comb_d = per_s.get("Full_Combined", {})
        obf_keys = [s for s in per_s.keys() if s != "Clean"]

        c_f1 = clean_d.get("f1", 0.0)
        c_fnr = clean_d.get("fnr", 1.0 - clean_d.get("recall", 0.0))
        c_fpr = clean_d.get("fpr", 0.0)
        o_f1 = float(np.mean([per_s[s]["f1"] for s in obf_keys])) if obf_keys else 0.0
        o_fnr = float(np.mean([per_s[s].get("fnr", 1.0 - per_s[s]["recall"]) for s in obf_keys])) if obf_keys else 1.0
        o_fpr = float(np.mean([per_s[s].get("fpr", 0.0) for s in obf_keys])) if obf_keys else 0.0
        fc_f1 = comb_d.get("f1", 0.0)
        fc_fnr = comb_d.get("fnr", 1.0 - comb_d.get("recall", 0.0))

        print(
            f"{v_name:22s} | {c_f1:10.4f} | {c_fnr:10.4f} | {c_fpr:10.4f} | "
            f"{o_f1:11.4f} | {o_fnr:12.4f} | {o_fpr:12.4f} | "
            f"{fc_f1:11.4f} | {fc_fnr:12.4f}"
        )
    print("=" * 112)

    export_summary_csv(
        all_variant_results,
        os.path.join(OUTPUT_DIR, f"ablation_summary_{arts.RUN_TAG}.csv"),
    )
    generate_ablation_plots(all_variant_results, os.path.join(OUTPUT_DIR, "graphs"))


if __name__ == "__main__":
    main()