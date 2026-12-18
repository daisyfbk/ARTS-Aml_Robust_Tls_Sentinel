#!/usr/bin/env python3
"""
TemperatureRatio.py

Label-free temperature index for ARTS, seed 7 only, on the encoders already saved
by TemperatureOrchestrator.py. Nothing is retrained.

  ratio = s(x,x') / (mean_y s(x,y) + mean_y s(x',y)),  s = (1+cos)/2   (higher is better)

x' is the augmented view of x and y are all the other views of the batch (original and augmented). The data are
the validation flows, shuffled, without their labels.

Usage (same folder as TemperatureARTS.py):
    python TemperatureRatio.py
"""

import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT_CSV = os.path.join(HERE, "temperature_ratio.csv")

BATCH = 256          # same size as the pre-training batch
EVAL_SEED = 12345    # fixes the shuffle and hence the batches
SEED = 7             # training seed to evaluate


def import_trainer():
    """Import TemperatureARTS: loads datasets and splits, does not train."""
    argv, sys.argv = sys.argv, [sys.argv[0]]
    sys.path.insert(0, HERE)
    import TemperatureARTS as arts
    sys.argv = argv
    return arts


def run_tag(arts, temp, seed):
    return (f"zerolabel_mix{arts.MALICIOUS_MIX_FRACTION}_ms{seed}"
            f"_sc{arts.SCORING_METHOD}_t{str(float(temp)).replace('.', 'p')}")


def build_views(arts, flows, stats, training_pool):
    """One (original, augmented) pair per flow, reproducible across runs.

    The augmented views are built in this process: the trainer's multiprocessing
    workers reseed themselves from PID + urandom, so no seed set here reaches them.
    """
    arts.random.seed(EVAL_SEED)
    np.random.seed(EVAL_SEED)
    handshake_pool = arts.build_benign_handshake_pool(training_pool, handshake_limit=8)
    benign_pool = arts.build_benign_pool(training_pool, num_samples=100)
    orig = arts.precompute_normalized_flows(flows, stats, label="labelfree-original")

    arts.init_worker(stats, handshake_pool, benign_pool)  # reseeds: seed again after it
    arts.random.seed(EVAL_SEED)
    np.random.seed(EVAL_SEED)
    aug = np.array([arts.augmented_normalized_worker(flow) for flow in flows])
    return orig, arts.torch.from_numpy(aug).float()


def embed(arts, model, tensor):
    """L2-normalized encoder embeddings (N, 512)."""
    torch = arts.torch
    out = []
    with torch.no_grad():
        for start in range(0, len(tensor), 4096):
            h = model.forward_encoder(tensor[start:start + 4096].to(arts.DEVICE))
            out.append(torch.nn.functional.normalize(h.float(), dim=1).cpu())
    return torch.cat(out).double()


def compute_ratio(torch, h, h_aug):
    """The index, computed batch by batch and averaged."""
    values = []
    for start in range(0, len(h) - BATCH + 1, BATCH):
        a, b = h[start:start + BATCH], h_aug[start:start + BATCH]
        eye = torch.eye(BATCH, dtype=torch.bool)
        s_pos = (1 + (a * b).sum(1)) / 2
        neg = lambda u, v: ((1 + u @ v.T) / 2).masked_fill(eye, 0).sum(1)
        s_a = (neg(a, a) + neg(a, b)) / (2 * (BATCH - 1))
        s_b = (neg(b, a) + neg(b, b)) / (2 * (BATCH - 1))
        values.append((s_pos / (s_a + s_b)).mean().item())
    if not values:
        raise ValueError(f"Need at least {BATCH} flows")
    return float(np.mean(values))


def main():
    arts = import_trainer()
    torch = arts.torch
    import pickle
    import TemperatureOrchestrator as orch

    # Validation flows, labels discarded, order shuffled (they are stored by class).
    flows = arts.val_benign_from_pool + arts.val_malicious_pool
    order = np.random.default_rng(EVAL_SEED).permutation(len(flows))
    flows = [flows[i] for i in order]

    rows, views = [], None
    for temp in orch.TEMPERATURE_GRID:
        model_dir = os.path.join(HERE, f"TrainedModel_{run_tag(arts, temp, SEED)}")
        weights = os.path.join(model_dir, "ARTS_pretrained.pth")
        if not os.path.isfile(weights):
            print(f"[RATIO] missing, skipped: {weights}")
            continue
        if views is None:
            with open(os.path.join(model_dir, "ARTS_dictionary.pkl"), "rb") as handle:
                stats = pickle.load(handle)
            # Same contaminated pool the trainer used with this ARTS_MIX_SEED.
            mixed = arts.random.Random(SEED).sample(
                arts.train_malicious_full, len(arts.train_malicious_mixed))
            pool = arts.train_benign_pool + mixed
            views = build_views(arts, flows, stats, pool)

        model = arts.ARTSModel().to(arts.DEVICE)
        model.load_state_dict(torch.load(weights, map_location=arts.DEVICE))
        model.eval()
        orig, aug = views
        value = compute_ratio(torch, embed(arts, model, orig), embed(arts, model, aug))
        rows.append({"temperature": temp, "seed": SEED, "ratio": value})
        print(f"[RATIO] tau={temp} ratio={value:.4f}")

    if not rows:
        print("[RATIO][ERROR] No saved encoder found. Run TemperatureOrchestrator.py first.")
        return

    with open(OUTPUT_CSV, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["temperature", "seed", "ratio"])
        writer.writeheader()
        writer.writerows(rows)

    best = max(rows, key=lambda r: r["ratio"])
    print(f"\n[RATIO] Best tau={best['temperature']} (ratio={best['ratio']:.4f}, seed {SEED})")
    print(f"[RATIO] CSV saved to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()