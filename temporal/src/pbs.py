"""Pair-basis summaries (pbs) for temporal ETAS.

Each event i carries a node vector built from its pairs with nearby events (lag at most L):

    H^-_i[a, b] = sum_{j < i}  T_a(t_i - t_j) M_b(m_j - m0)     incoming: candidate parents
    H^+_i[a]    = sum_{k > i}  T_a(t_k - t_i)                   outgoing: candidate offspring
    g_i         = [ H^-_i, H^+_i, M(m_i - m0) ]

The outgoing table has no mark channel: its mark would be the event's own, already carried once
in the last block. Lag channels T_a are Gaussian bumps at 12 log-spaced centers on [0.02, 100]
days, widths from the center spacing, cutoff L = 300 days; the last channel saturates at 1 beyond
its center. Two magnitude bases:

    bump  Gaussian bumps at 0, 0.75, 1.5, 2.25 above m0, width 0.75, top channel saturating
          (the main text);
    exp   exponentials exp(a (m - m0)), a = 0, 0.5, 1, 1.5, 2 (additional result);
    bump7 as bump, with centers extended to 4.5 above m0 (additional result).

The tables H^-, H^+ are divided by the catalog's mean rate n / T and every entry is sign-log
transformed, then standardized with pilot means and scales. The summary is

    s(X) = [ log(1 + n), mean_i sqrt(2 / D) cos(U_i W + b) ],

a frozen random Fourier map of the standardized node vectors U_i, D features. W has columns
N(0, 1 / sigma^2) with bandwidths sigma = ell x (0.5, 1, 2) cycled over the features, ell the
median distance between pilot node vectors.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from model import SBETASConfig, sample_prior, simulate

LAG_CENTERS = np.geomspace(0.02, 100.0, 12)
LAG_WIDTHS = np.gradient(LAG_CENTERS)
LAG_LIMIT = 300.0
BASES = {"bump": (0.0, 0.75, 1.5, 2.25), "exp": (0.0, 0.5, 1.0, 1.5, 2.0),
         "bump7": (0.0, 0.75, 1.5, 2.25, 3.0, 3.75, 4.5)}
# Pilot: 128 prior catalogs, 256 events sampled from each. RFF_SEED draws W and b.
PILOT_SEED, PILOT_CATALOGS, PILOT_NODES, RFF_SEED = 202609081, 128, 256, 20261103


def n_marks(basis):
    return len(BASES[basis])


def n_table(basis):
    """Entries of H^- and H^+ (scaled by n / T); the own-mark block follows."""
    return len(LAG_CENTERS) * (n_marks(basis) + 1)


def node_dim(basis):
    return n_table(basis) + n_marks(basis)


@njit(cache=True, nogil=True)
def _nodes(t, marks, starts, stops, centers, widths, rows):
    n_c, n_m = len(centers), marks.shape[1]
    out = np.zeros((len(rows), n_c * n_m + n_c + n_m))
    for q in range(len(rows)):
        i = rows[q]
        for j in range(starts[i], i):
            lag = t[i] - t[j]
            for a in range(n_c):
                x = lag - centers[a]
                if a == n_c - 1 and x > 0:          # last lag channel saturates
                    x = 0.0
                weight = np.exp(-(x / widths[a]) ** 2)
                for b in range(n_m):
                    out[q, a * n_m + b] += weight * marks[j, b]
        for k in range(i + 1, stops[i]):
            lag = t[k] - t[i]
            for a in range(n_c):
                x = lag - centers[a]
                if a == n_c - 1 and x > 0:
                    x = 0.0
                out[q, n_c * n_m + a] += np.exp(-(x / widths[a]) ** 2)
        for b in range(n_m):
            out[q, n_c * n_m + n_c + b] = marks[i, b]
    return out


def mark_channels(m, m0, basis):
    a = np.asarray(BASES[basis])
    if basis == "exp":
        return np.exp((m[:, None] - m0) * a)
    d = m[:, None] - m0 - a
    d[:, -1] = np.minimum(d[:, -1], 0.0)            # top channel saturates
    return np.exp(-(d / (a[1] - a[0])) ** 2)


def node_table(t, m, m0, basis, rows=None):
    """(len(rows), node_dim) raw node vectors g_i, for all events by default."""
    t, m = np.asarray(t, float), np.asarray(m, float)
    if t.ndim != 1 or t.shape != m.shape or np.any(np.diff(t) < 0):
        raise ValueError("times and marks must be equal-length, time-sorted vectors")
    rows = np.arange(len(t)) if rows is None else np.asarray(rows, np.int64)
    starts = np.searchsorted(t, t - LAG_LIMIT, side="left")
    stops = np.searchsorted(t, t + LAG_LIMIT, side="right")
    return _nodes(t, mark_channels(m, m0, basis), starts, stops, LAG_CENTERS, LAG_WIDTHS, rows)


def signlog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def transform(g, n, T, basis):
    g = g.copy()
    g[:, :n_table(basis)] /= max(n, 1) / T
    return signlog(g)


def pilot(basis, dim, cfg=SBETASConfig()):
    """Standardization (mean, scale) and the random Fourier map (W, b) for one basis and width."""
    rng, pick = np.random.default_rng(PILOT_SEED), np.random.default_rng(PILOT_SEED + 1)
    Z = []
    for _ in range(PILOT_CATALOGS):
        th = sample_prior(1, rng, cfg)[0]
        cat = simulate(th, cfg, rng)
        rows = np.sort(pick.choice(len(cat), min(len(cat), PILOT_NODES), replace=False))
        Z.append(transform(node_table(cat.t, cat.m, cfg.m0, basis, rows), len(cat), cfg.T, basis))
    Z = np.concatenate(Z)
    mean, scale = Z.mean(0), np.maximum(Z.std(0), 1e-3)
    U = (Z - mean) / scale
    a, b = np.random.default_rng(PILOT_SEED + 3).integers(len(U), size=(2, 4096))
    d = np.linalg.norm(U[a] - U[b], axis=1)
    bw = float(np.median(d[d > 0])) * np.array([0.5, 1.0, 2.0])
    frng = np.random.default_rng(RFF_SEED)
    W = frng.normal(size=(node_dim(basis), dim)) / bw[np.arange(dim) % 3]
    b0 = frng.uniform(0, 2 * np.pi, dim)
    return {"mean": mean, "scale": scale, "W": W, "b": b0, "bandwidths": bw}


def standardized_nodes(t, m, P, basis, cfg=SBETASConfig()):
    return (transform(node_table(t, m, cfg.m0, basis), len(t), cfg.T, basis) - P["mean"]) / P["scale"]


def pbs(t, m, P, basis, cfg=SBETASConfig()):
    """[log(1 + n), mean_i sqrt(2 / D) cos(U_i W + b)]."""
    dim = P["W"].shape[1]
    if len(t) == 0:
        return np.zeros(1 + dim)
    U = standardized_nodes(t, m, P, basis, cfg)
    return np.r_[np.log1p(len(t)), (np.sqrt(2.0 / dim) * np.cos(U @ P["W"] + P["b"])).mean(0)]
