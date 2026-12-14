"""The sb39 baseline: the 39 summary statistics of Stockman, Lawson and Werner (2024).

Five global statistics (log n, the 0.2, 0.5 and 0.9 quantiles of the inter-event times and their
mean-to-median ratio), Ripley's K at 18 lags, and a magnitude-dependent K at four windows after
events above four magnitude thresholds. The 18 lags are not reported in the article; we use nine
log-spaced on [0.01, 1] days and nine evenly spaced on [2, 30] days, fixed before fitting so that
they span the triggering kernel under the prior.
"""
from __future__ import annotations

import numpy as np

K_LAGS = np.r_[np.geomspace(0.01, 1.0, 9), np.linspace(2.0, 30.0, 9)]
MAG_THRESHOLDS = np.asarray((4.5, 5.0, 5.5, 6.0))
MAG_K_WINDOWS = np.asarray((0.2, 0.5, 1.0, 3.0))


def _forward_counts(t: np.ndarray, w: np.ndarray, source: np.ndarray | None = None) -> np.ndarray:
    """Number of later events within each window ``w`` of the source events, in O(n |w|)."""
    src = np.arange(len(t)) if source is None else np.asarray(source, dtype=int)
    out = np.empty(len(w), dtype=float)
    for k, wk in enumerate(w):
        hi = np.searchsorted(t, t[src] + wk, side="right")
        out[k] = np.maximum(hi - src - 1, 0).sum()
    return out


def sb39(t: np.ndarray, m: np.ndarray, T: float) -> np.ndarray:
    """The 39 raw statistics of a time-sorted catalog.

    The magnitude-dependent block counts events FOLLOWING a source event above the threshold and
    uses the article's scaling ``T / nu**2``, with ``nu`` the number of source events.
    """
    t, m = np.asarray(t, float), np.asarray(m, float)
    if len(t) < 2:
        return np.zeros(39, dtype=float)
    gaps = np.diff(t)
    basic = np.array([np.log(len(t)), *np.quantile(gaps, (0.2, 0.5, 0.9)),
                      gaps.mean() / max(np.median(gaps), 1e-12)])
    K = T / len(t) ** 2 * _forward_counts(t, K_LAGS)
    mk = np.zeros((len(MAG_THRESHOLDS), len(MAG_K_WINDOWS)), dtype=float)
    for a, threshold in enumerate(MAG_THRESHOLDS):
        selected = np.flatnonzero(m >= threshold)
        if len(selected):
            mk[a] = T / len(selected) ** 2 * _forward_counts(t, MAG_K_WINDOWS, selected)
    return np.concatenate([basic, K, mk.ravel()])


def sb39_inputs(x: np.ndarray) -> np.ndarray:
    """Estimator input: ``log(1 + x)`` on every statistic except ``log n``."""
    out = np.array(x, dtype=np.float32, copy=True)
    if out.shape[-1] != 39 or not np.isfinite(out).all() or np.any(out[..., 1:] < 0):
        raise ValueError("expected 39 finite statistics, nonnegative in channels 1:39")
    out[..., 1:] = np.log1p(out[..., 1:])
    return out
