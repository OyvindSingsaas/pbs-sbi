"""Estimator settings, flow targets, scoring and atomic file writes.

The flow is a neural spline flow (5 transforms, 64 hidden units) trained on logit-transformed
unit-cube coordinates of the prior, so posterior draws respect the prior support. Scores: CRPS
skill 1 - CRPS / CRPS_prior per test catalog and parameter, where CRPS_prior is the CRPS of a
fixed sample of prior draws; coverage and width of the central 90% interval.
"""
from __future__ import annotations

import json
import os
import tempfile

import numpy as np

SETTINGS = {"hidden": 64, "transforms": 5, "max_epochs": 400, "stop_after": 20, "batch": 256,
            "lr": 5e-4, "validation_fraction": 0.1,
            "target": "logit(u), u the unit-cube coordinates clipped to [1e-6, 1-1e-6]"}
EPS = 1e-6


def logit(u):
    u = np.clip(u, EPS, 1 - EPS)
    return np.log(u) - np.log1p(-u)


def logit_prior(dim):
    """Prior of the flow targets: logit of independent uniforms."""
    import torch
    from torch.distributions import Independent, SigmoidTransform, TransformedDistribution, Uniform
    return Independent(TransformedDistribution(Uniform(torch.zeros(dim), torch.ones(dim)),
                                               [SigmoidTransform().inv]), 1)


def crps(draws: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """(N, P) CRPS from draws (N, S, P): E|X-y| - 0.5 E|X-X'|, on sorted draws."""
    x = np.sort(np.asarray(draws, float), axis=1)
    n, s, p = x.shape
    e_xy = np.abs(x - truth[:, None, :]).mean(axis=1)
    w = (2 * np.arange(1, s + 1) - s - 1).reshape(1, s, 1)
    e_xx = 2.0 * (x * w).sum(axis=1) / (s * s)
    return e_xy - 0.5 * e_xx


def crps_shared_reference(truth, ref) -> np.ndarray:
    """(N, P) CRPS of every test row against one shared reference sample ref (S, P), exactly.

    E|X - X'| does not depend on y and is computed once; E|X - y| has a closed form on the
    sorted sample via its cumulative sums.
    """
    x = np.sort(np.asarray(ref, float), axis=0)
    s, p = x.shape
    csum = np.concatenate([np.zeros((1, p)), np.cumsum(x, axis=0)], axis=0)
    total = csum[-1]
    w = (2 * np.arange(1, s + 1) - s - 1).reshape(s, 1)
    e_xx = 2.0 * (x * w).sum(axis=0) / (s * s)
    y = np.asarray(truth, float)
    out = np.empty_like(y)
    for j in range(p):
        k = np.searchsorted(x[:, j], y[:, j], side="left")
        ck = csum[k, j]
        out[:, j] = (k * y[:, j] - ck + (total[j] - ck) - (s - k) * y[:, j]) / s
    return out - 0.5 * e_xx


def score(draws, truth, prior_draws, log_cols=()) -> dict:
    """Per-catalog and per-parameter scores. Columns in log_cols (log-uniform priors) are scored
    on the log scale, where their prior is uniform; coverage does not depend on the scale."""
    if len(log_cols):
        cols = list(log_cols)
        draws, truth, prior_draws = (np.array(a, dtype=float) for a in (draws, truth, prior_draws))
        for a in (draws, truth, prior_draws):
            a[..., cols] = np.log(a[..., cols])
    c = crps(draws, truth)
    pc = crps_shared_reference(truth, prior_draws)
    norm = pc.mean(0)
    med = np.median(draws, axis=1)
    lo, hi = np.quantile(draws, [0.05, 0.95], axis=1)
    return {"crps": c, "prior_crps": pc, "crps_normalizer": norm,
            "crps_skill": 1.0 - c / norm,
            "r2_median": 1.0 - ((med - truth) ** 2).mean(0) / prior_draws.var(0),
            "covered90": ((truth >= lo) & (truth <= hi)).astype(float),
            "width90": hi - lo,
            "mean_crps_skill": 1.0 - c.mean(0) / norm,
            "coverage90": ((truth >= lo) & (truth <= hi)).mean(0),
            "mean_width90": (hi - lo).mean(0)}


def _atomic(path, write, mode):
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, mode) as f:
            write(f)
            f.flush(); os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def atomic_npz(path, **arrays):
    _atomic(path, lambda f: np.savez_compressed(f, **arrays), "wb")


def atomic_json(path, value):
    _atomic(path, lambda f: (json.dump(value, f, indent=2), f.write("\n")), "w")
