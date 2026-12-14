"""Posterior predictive check on the Southern California catalog.

For each arm (pbs at d_h = 256 and cells, 100,000 training catalogs, three seeds pooled), 300
posterior draws for the observed catalog are chosen with rng(7); catalog k is simulated with
seed 9000 + k, without the size window. Statistics of each simulated catalog and of the
observed one:

    n             catalog size
    pairs60       pairs (i, j), j within 60 s and 0.45 deg after i and m_i - m_j >= 1
    pairs3600     as pairs60, within 1 h
    b_aki         Aki-Utsu b-value estimate on all events
    d1day_med_km  median distance of pairs within 1 day and 50 km (any magnitudes)
    d1day_lt2km   fraction of those pairs within 2 km
    prod_slope    Poisson regression slope of 1-day aftershock counts on mainshock magnitude, m >= 4
    early_low     share of m < 3.5 aftershocks in the first hour over days 1-10, after m >= 5
    omori_ratio   aftershocks in days 1-10 over days 10-100, after m >= 5
    dispersion    variance / mean of whole-month counts
    b_ge4         Aki-Utsu b-value estimate on 4 <= m < 6.5
    n_ge5         events with 5 <= m < 6.5
Aftershocks are smaller events within 0.45 deg. Writes results/california/ppc_{arm}.npz.

    python ppc_california.py --n 300 --workers 6
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numba as nb
import numpy as np

import california as C

NAMES = ("n", "pairs60", "pairs3600", "b_aki", "d1day_med_km", "d1day_lt2km",
         "prod_slope", "early_low", "omori_ratio", "dispersion", "b_ge4", "n_ge5")
ARMS = ("cells", "pbs")
SEEDS = (1, 2, 3)
KM = 6371.0 * np.pi / 180.0                  # km per degree of arc


@nb.njit(cache=True)
def pairs(t, x, m, horizon):
    c = 0
    for i in range(len(t)):
        j = i + 1
        while j < len(t) and t[j] - t[i] <= horizon:
            if m[i] - m[j] >= 1.0:
                dx, dy = x[j, 0] - x[i, 0], x[j, 1] - x[i, 1]
                if dx * dx + dy * dy < 0.45 * 0.45:
                    c += 1
            j += 1
    return c


@nb.njit(cache=True)
def pair_distances(t, x, horizon, rmax_km, cap):
    """Geographic distances (km) of pairs within horizon days and rmax_km; at most cap."""
    out = np.empty(cap)
    k = 0
    rad = np.pi / 180.0
    for i in range(len(t)):
        j = i + 1
        while j < len(t) and t[j] - t[i] <= horizon:
            dx = (x[j, 0] - x[i, 0]) * np.cos(0.5 * (x[j, 1] + x[i, 1]) * rad)
            dy = x[j, 1] - x[i, 1]
            d = KM * np.sqrt(dx * dx + dy * dy)
            if d < rmax_km:
                if k < cap:
                    out[k] = d
                k += 1
            j += 1
    return out[:min(k, cap)]


@nb.njit(cache=True)
def aftershocks(t, x, m, mmin, horizon):
    """(mainshock index, lag in days, magnitude) of smaller events within 0.45 deg and horizon
    days after each event with m >= mmin."""
    I, L, M = [], [], []
    for i in range(len(t)):
        if m[i] < mmin:
            continue
        j = i + 1
        while j < len(t) and t[j] - t[i] <= horizon:
            if m[j] < m[i]:
                dx, dy = x[j, 0] - x[i, 0], x[j, 1] - x[i, 1]
                if dx * dx + dy * dy < 0.45 * 0.45:
                    I.append(i); L.append(t[j] - t[i]); M.append(m[j])
            j += 1
    return np.array(I, dtype=np.int64), np.array(L), np.array(M)


def poisson_slope(xm, y):
    """MLE slope of log E[y] = a + s x (Newton)."""
    X = np.column_stack([np.ones_like(xm), xm - xm.mean()])
    w = np.array([np.log(max(y.mean(), 1e-9)), 0.0])
    for _ in range(50):
        mu = np.exp(X @ w)
        step = np.linalg.solve(X.T @ (X * mu[:, None]), X.T @ (y - mu))
        w = w + step
        if np.abs(step).max() < 1e-10:
            break
    return w[1]


def stats(cat):
    t, x, m = cat.t, np.ascontiguousarray(cat.x), cat.m
    d = pair_distances(t, x, 1.0, 50.0, 5_000_000)
    i, _, _ = aftershocks(t, x, m, 4.0, 1.0)
    main = np.flatnonzero(m >= 4.0)
    slope = poisson_slope(m[main], np.bincount(i, minlength=len(t))[main].astype(float))
    _, lag, ma = aftershocks(t, x, m, 5.0, 100.0)
    early, late = ma[lag <= 1 / 24], ma[(lag > 1) & (lag <= 10)]
    low = (np.mean(early < 3.5) / np.mean(late < 3.5)) if len(early) and len(late) else np.nan
    n110, n10100 = np.sum((lag > 1) & (lag <= 10)), np.sum((lag > 10) & (lag <= 100))
    counts = np.histogram(t, 30.4375 * np.arange(int(C.T_TARGET // 30.4375) + 1))[0]
    tail = m[(m >= 4.0) & (m < C.COND_MC)]
    return [len(t), pairs(t, x, m, 60 / C.SEC), pairs(t, x, m, 3600 / C.SEC),
            1.0 / (C.LN10 * max(np.mean(m - C.M0), 1e-9)),
            float(np.median(d)) if len(d) else np.nan, float((d < 2.0).mean()) if len(d) else np.nan,
            slope, low, n110 / max(n10100, 1), counts.var() / counts.mean(),
            1.0 / (C.LN10 * np.mean(tail - 4.0)), float(np.sum(tail >= 5.0))]


def _row(args):
    th, seed = args
    cat = C.simulate(th, np.random.default_rng(seed))
    if cat.status == "runaway" or len(cat.t) < 50:
        return None, cat.status
    return stats(cat), cat.status


def main(n, workers):
    o = stats(C.observed())
    print("observed:", dict(zip(NAMES, np.round(o, 3))))
    for arm in ARMS:
        D = np.concatenate([np.load(C.fit_path(arm, s))["draws_observed"] for s in SEEDS])
        idx = np.random.default_rng(7).choice(len(D), n, replace=False)
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            res = list(pool.map(_row, [(D[i].astype(float), 9000 + k) for k, i in enumerate(idx)],
                                chunksize=4))
        S = np.array([r for r, _ in res if r is not None])
        status = [s for _, s in res]
        print(f"\n{arm}: {len(S)}/{n} simulated (runaway {status.count('runaway')})")
        for j, nm in enumerate(NAMES):
            lo, me, hi = np.quantile(S[:, j], [.025, .5, .975])
            print(f"  {nm:13s} predictive {me:10.3f} [{lo:.3f}, {hi:.3f}]  observed {o[j]:.3f}"
                  f"  F = {(S[:, j] < o[j]).mean():.2f}")
        np.savez(C.RES / f"ppc_{arm}.npz", S=S, observed=np.array(o), names=np.array(NAMES),
                 draws=D[idx])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    main(a.n, a.workers)
