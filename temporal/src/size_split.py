"""Separate estimators for small and large catalogs (additional result, not in the paper).

Two pbs estimators, each the main-text flow, split at the median event count of the 49,000
training catalogs. The training bins overlap by a factor 1.25 on each side: the small-catalog
estimator trains on n <= 1.25 median, the large-catalog one on n >= median / 1.25. Each test
catalog goes to the estimator of its own side of the median. Selection on n, which is part of the
summary, leaves the posterior within a bin unchanged. Compare with npe_pbs_n49000.

    python size_split.py --seed 20260907
        results/fits/npe_pbs_split_n49000_s{seed}.npz
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from catalogs import TEST, TRAIN, atomic_json, atomic_npz, load_split
from fit_temporal import fit_path, inputs
import npe

N_TRAIN, OVERLAP = 49_000, 1.25


def fit(seed):
    out = fit_path("pbs_split", N_TRAIN, seed)
    if out.exists():
        print(out.name, "exists"); return
    tr, te = load_split(TRAIN, "bank"), load_split(TEST, "bank")
    theta, n_tr, n_te = tr["theta"][:N_TRAIN], tr["n_events"][:N_TRAIN], te["n_events"]
    x_tr, x_te = inputs("pbs", TRAIN, N_TRAIN), inputs("pbs", TEST)
    med = float(np.median(n_tr))
    bins = [(n_tr <= med * OVERLAP, n_te <= med), (n_tr >= med / OVERLAP, n_te > med)]
    draws = np.empty((len(n_te), npe.N_DRAWS, theta.shape[1]), np.float32)
    t0, epochs = time.perf_counter(), []
    for k, (m_tr, m_te) in enumerate(bins):
        post, inference = npe.train(theta[m_tr], x_tr[m_tr], seed + k, npe.MAX_EPOCHS["frozen"],
                                    log_name=f"pbs_split{k}")
        epochs.append(len(inference.summary["validation_loss"]))
        for i in np.flatnonzero(m_te):
            draws[i] = npe.sample(post, x_te[i])
    seconds = time.perf_counter() - t0
    sc = npe.score(draws, te["theta"], npe.prior_draws(seed))
    atomic_npz(out, draws=draws, theta_test=te["theta"], prior_draws=npe.prior_draws(seed), **sc)
    res = {"arm": "pbs_split", "n_train": N_TRAIN, "seed": seed, "median_n": med, "overlap": OVERLAP,
           "bin_train_sizes": [int(m.sum()) for m, _ in bins], "train_seconds": seconds,
           "epochs": epochs, "mean_crps_skill": float(sc["mean_crps_skill"].mean())}
    atomic_json(out.with_suffix(".json"), res)
    print(f"pbs_split s{seed}: skill {res['mean_crps_skill']:.3f} ({seconds:.0f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    fit(ap.parse_args().seed)
