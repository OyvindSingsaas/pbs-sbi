"""Fit and score the frozen-summary arms of the temporal ETAS study.

    python fit_temporal.py --arm pbs --n-train 100000 --seed 20260907

Arms: sb39; pbs (bump magnitude channels, d_h = 128); pbs_D{d}, d in 16, ..., 512: the first d
features of one 512-feature map (the d_h sweep). Additional results: pbs_exp (exponential
magnitude channels); pbs_m7, pbs_m7_D{d} (magnitude centers extended to 4.5 above m0, 20,000
training catalogs). Training rows are the first n kept catalogs of train + train2; the test set is
the 1,016 kept catalogs of test + test2. Writes results/fits/npe_{arm}_n{n}_s{seed}.npz: posterior
draws for every test catalog, the prior draws of the skill denominator, and the scores of npe.score.
"""
from __future__ import annotations

import argparse
import re
import time

import numpy as np

from catalogs import FITS, TEST, TRAIN, atomic_json, atomic_npz, load_split
import npe

DIMS = (16, 32, 64, 128, 256, 512)


def inputs(arm, group, n=None):
    """Estimator inputs of an arm for the first n kept catalogs of TRAIN or TEST."""
    if arm == "sb39":
        from summaries import sb39_inputs
        x = sb39_inputs(load_split(group, "bank")["sb39"])
    elif arm in ("pbs", "pbs_exp", "pbs_m7"):
        x = load_split(group, {"pbs": "pbs_bump_d128", "pbs_exp": "pbs_exp_d128",
                               "pbs_m7": "pbs_bump7_d128"}[arm])["pbs"]
    else:
        m7, d = re.fullmatch(r"pbs(_m7)?_D(\d+)", arm).groups()
        x = load_split(group, "pbs_bump7_d512" if m7 else "pbs_bump_d512")["pbs"][:, :1 + int(d)]
    return x[:n]


def fit_path(arm, n, seed):
    return FITS / f"npe_{arm}_n{n}_s{seed}.npz"


def fit(arm, n, seed):
    out = fit_path(arm, n, seed)
    if out.exists():
        print(out.name, "exists"); return
    theta = load_split(TRAIN, "bank")["theta"][:n]
    if len(theta) < n:
        raise ValueError(f"only {len(theta):,} training catalogs")
    x_tr, x_te = inputs(arm, TRAIN, n), inputs(arm, TEST)
    if len(x_tr) < n:
        raise ValueError(f"{arm}: features for only {len(x_tr):,} training catalogs")
    truth = load_split(TEST, "bank")["theta"]
    prior = npe.prior_draws(seed)
    t0 = time.perf_counter()
    post, inference = npe.train(theta, x_tr, seed, npe.MAX_EPOCHS["frozen"], log_name=arm)
    seconds = time.perf_counter() - t0
    draws = np.stack([npe.sample(post, x) for x in x_te]).astype(np.float32)
    sc = npe.score(draws, truth, prior)
    atomic_npz(out, draws=draws, theta_test=truth, prior_draws=prior, **sc)
    res = {"arm": arm, "n_train": n, "seed": seed, "train_seconds": seconds,
           "epochs": len(inference.summary["validation_loss"]), "n_test": len(truth),
           "mean_crps_skill": float(sc["mean_crps_skill"].mean())}
    atomic_json(out.with_suffix(".json"), res)
    print(f"{arm} n{n} s{seed}: skill {res['mean_crps_skill']:.3f} ({seconds:.0f}s, {res['epochs']} epochs)",
          flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    arms = ("sb39", "pbs", "pbs_exp", "pbs_m7", *(f"pbs{m}_D{d}" for m in ("", "_m7") for d in DIMS))
    ap.add_argument("--arm", required=True, choices=arms)
    ap.add_argument("--n-train", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    fit(a.arm, a.n_train, a.seed)
