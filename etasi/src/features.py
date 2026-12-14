"""Event map and catalog-level vectors.

pbs:     mean_i psi(g_i), with psi a frozen multi-bandwidth random Fourier feature map of the
         sign-logged, pilot-standardized node tables g_i (pair_engine.node_table).
shared:  eight catalog-level numbers given to the cells arm (log(1 + n), magnitude moments,
         the Aki-Utsu b-value estimate, background-density moments). The pbs arm uses only
         log(1 + n), its first entry.
"""
from __future__ import annotations

import numpy as np

SHARED_NAMES = ("log_n", "mean_dm", "sd_dm", "max_dm", "beta_mle", "frac_dm_ge_1",
                "mean_log_u", "sd_log_u")


def signlog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def draw_rff(U: np.ndarray, dimension: int, seed: int, multipliers=(0.5, 1.0, 2.0)) -> dict:
    """Random Fourier features of standardized node vectors, multi-bandwidth.

    h_i = sqrt(2 / D) cos(U_i W + b), columns of W ~ N(0, sigma_j^-2 I), b ~ U(0, 2 pi). The
    bandwidths sigma_j = ell x multipliers are cycled over features; ell is the median distance
    between pilot rows U. U must come from the prior pilot only.
    """
    rng = np.random.default_rng(seed)
    a, b_ = rng.integers(len(U), size=(2, 4096))
    dist = np.linalg.norm(U[a] - U[b_], axis=1)
    ell = float(np.median(dist[dist > 0]))
    bandwidths = ell * np.asarray(multipliers, float)
    index = np.arange(dimension) % len(bandwidths)
    W = rng.normal(size=(U.shape[1], dimension)) / bandwidths[index]
    return {"rff_W": W, "rff_b": rng.uniform(0.0, 2.0 * np.pi, dimension), "rff_ell": ell,
            "rff_bandwidths": bandwidths, "rff_bandwidth_index": index}


def rff(U: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sqrt(2.0 / W.shape[1]) * np.cos(U @ W + b)


def shared_vector(t, x, m, m0: float, log_u=None) -> np.ndarray:
    """The eight catalog-level numbers of SHARED_NAMES. beta_mle is the Aki-Utsu estimate
    1 / mean(m - m0), a statistic of the magnitudes, not the true beta."""
    m = np.asarray(m, float)
    n = len(m)
    if n == 0:
        return np.zeros(len(SHARED_NAMES))
    dm = m - m0
    mean_dm = float(dm.mean())
    lu = np.zeros(n) if log_u is None else np.asarray(log_u, float)
    return np.array([np.log1p(n), mean_dm, float(dm.std()), float(dm.max()),
                     1.0 / mean_dm if mean_dm > 1e-9 else 0.0, float((dm >= 1.0).mean()),
                     float(lu.mean()), float(lu.std())])
