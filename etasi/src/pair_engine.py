"""Neighborhood tables for spatio-temporal marked catalogs: one bounded-memory pair pass.

Each event carries an incoming table over the events that may have triggered it, an outgoing
table over those it may have triggered, its own mark channels, and the log background density
at its location:

    H^-_i[a,b,c] = sum_{j<i, tau<=L_t, r<=L_r}  R_a(r_ij) T_b(tau_ij) M_c(m_j - m0)   (nr*nt*nm)
    H^+_i[a,b]   = sum_{k>i, tau<=L_t, r<=L_r}  R_a(r_ik) T_b(tau_ik)                 (nr*nt)
    g_i          = [ H^-_i , H^+_i , M(m_i - m0) , log u(x_i) ]

R, T and M are Gaussian bumps with widths equal to the spacing of adjacent centres. The last
distance and lag channels are flat beyond their centres (up to the limits), and the top
magnitude channel saturates, so distant pairs and large events are counted rather than lost.
The outgoing table has no mark channel: its mark would be the centre's own, already in g_i.

Cost is O(local pairs). When a catalog has more than max_pairs local pairs, a uniform random
subset of centres is evaluated (mean pooling stays unbiased); the subset is drawn from a hash of
the catalog's event times, so a rebuild picks the same centres.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from numba import njit

DEFAULT_MAX_PAIRS = 2_000_000_000
# The kernel skips a radial or temporal factor below this (tests allow (n - 1) * KERNEL_CUT).
KERNEL_CUT = 1e-12


@dataclass(frozen=True)
class BasisConfig:
    """Basis centres: distances in degrees, lags in days, magnitudes above m0 (Table tab:banks)."""

    r_centres: tuple = (0.0005, 0.0015, 0.004, 0.011, 0.030, 0.081, 0.220, 0.450)
    t_centres: tuple = (0.0004, 0.0012, 0.003, 0.013, 0.055, 0.230, 0.970, 4.100, 17.0, 70.0)
    m_centres: tuple = (0.0, 0.5, 1.0, 1.6, 2.4)
    mark_tail: bool = True     # top magnitude channel saturates
    r_tail: bool = True        # last distance channel flat beyond its centre (to r_limit)
    t_tail: bool = True        # last lag channel flat beyond its centre (to t_limit)
    r_limit: float = 0.60      # degrees
    t_limit: float = 200.0     # days

    def widths(self):
        r, t, m = (np.asarray(v, float) for v in (self.r_centres, self.t_centres, self.m_centres))
        return (np.gradient(r) if len(r) > 1 else np.ones(1),
                np.gradient(t) if len(t) > 1 else np.ones(1),
                np.gradient(m) if len(m) > 1 else np.ones(1))

    @property
    def dims(self):
        nr, nt, nm = len(self.r_centres), len(self.t_centres), len(self.m_centres)
        return nr * nt * nm, nr * nt, nm


def mark_response(dm, cfg: BasisConfig) -> np.ndarray:
    """Magnitude channels at dm = m - m0; the top channel saturates (1 at or above its centre)."""
    mc = np.asarray(cfg.m_centres, float)
    _, _, mw = cfg.widths()
    d = np.asarray(dm, float)[..., None] - mc
    if cfg.mark_tail and len(mc) > 1:
        d = np.concatenate([d[..., :-1], np.minimum(d[..., -1:], 0.0)], axis=-1)
    return np.exp(-(d / mw) ** 2)


def node_dim(cfg: BasisConfig) -> int:
    inc, out, mark = cfg.dims
    return inc + out + mark + 1


@njit(cache=True, nogil=True)
def _bump(z, w, last, tail):
    """Gaussian bump exp(-(z/w)^2); the last channel of a tailed basis is flat beyond its centre."""
    if tail and last and z > 0.0:
        return 1.0
    return np.exp(-(z / w) ** 2)


@njit(cache=True, nogil=True)
def _nodes(t, x, y, marks, starts, stops, rc, rw, tc, tw, rows, r_limit, r_tail, t_tail):
    """Incoming, outgoing and centre-mark blocks for the requested centre rows."""
    nr, nt, nm = len(rc), len(tc), marks.shape[1]
    inc, out = nr * nt * nm, nr * nt
    res = np.zeros((len(rows), inc + out + nm))
    for qi in range(len(rows)):
        i = rows[qi]
        for j in range(starts[i], i):                      # incoming: j strictly earlier
            dt = t[i] - t[j]
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            r = np.sqrt(dx * dx + dy * dy)
            if r > r_limit:
                continue
            for a in range(nr):
                wr = _bump(r - rc[a], rw[a], a == nr - 1, r_tail)
                if wr < KERNEL_CUT:
                    continue
                for b in range(nt):
                    wt = wr * _bump(dt - tc[b], tw[b], b == nt - 1, t_tail)
                    if wt < KERNEL_CUT:
                        continue
                    base = (a * nt + b) * nm
                    for cm in range(nm):
                        res[qi, base + cm] += wt * marks[j, cm]
        for k in range(i + 1, stops[i]):                   # outgoing: k strictly later
            dt = t[k] - t[i]
            dx = x[k] - x[i]
            dy = y[k] - y[i]
            r = np.sqrt(dx * dx + dy * dy)
            if r > r_limit:
                continue
            for a in range(nr):
                wr = _bump(r - rc[a], rw[a], a == nr - 1, r_tail)
                if wr < KERNEL_CUT:
                    continue
                for b in range(nt):
                    res[qi, inc + a * nt + b] += wr * _bump(dt - tc[b], tw[b], b == nt - 1, t_tail)
        for cm in range(nm):
            res[qi, inc + out + cm] = marks[i, cm]
    return res


def _prepare(t, x, m, m0, cfg):
    t = np.asarray(t, np.float64)
    x = np.asarray(x, np.float64)
    m = np.asarray(m, np.float64)
    if t.ndim != 1 or len(t) != len(m) or x.shape != (len(t), 2):
        raise ValueError("t, x and m must describe the same events")
    if np.any(np.diff(t) < 0):
        raise ValueError("events must be time-sorted")
    marks = mark_response(m - m0, cfg)
    starts = np.searchsorted(t, t - cfg.t_limit, side="left")
    stops = np.searchsorted(t, t + cfg.t_limit, side="right")
    return t, x[:, 0].copy(), x[:, 1].copy(), marks, starts, stops


def plan_rows(t, cfg: BasisConfig, max_pairs, subsample: bool):
    """Which centres to evaluate, and the pair cost."""
    n = len(t)
    idx = np.arange(n)
    starts = np.searchsorted(t, t - cfg.t_limit, side="left")
    stops = np.searchsorted(t, t + cfg.t_limit, side="right")
    per = (idx - starts) + (stops - idx - 1)
    total = int(per.sum())
    if max_pairs is None or total <= max_pairs:
        return idx, total, total, n
    if not subsample:
        raise RuntimeError(f"catalog n={n:,} needs {total:,} local pairs, above "
                           f"max_pairs={max_pairs:,}")
    k = max(1, min(n, int(n * max_pairs / total)))
    seed = int.from_bytes(hashlib.sha256(np.ascontiguousarray(t).tobytes()).digest()[:8], "big")
    rows = np.sort(np.random.default_rng(seed).choice(n, k, replace=False))
    return rows, int(per[rows].sum()), total, n


def node_table(t, x, m, m0, cfg: BasisConfig = None, log_u=None, *,
               max_pairs=DEFAULT_MAX_PAIRS, subsample: bool = False, indices=None):
    """(k, node_dim) node vectors, the centres they were computed at, and a cost audit.

    log_u is the log background density at each event (zero channel when omitted).
    """
    cfg = cfg or BasisConfig()
    tt, xx, yy, marks, starts, stops = _prepare(t, x, m, m0, cfg)
    if indices is None:
        rows, pairs, total, n = plan_rows(tt, cfg, max_pairs, subsample)
    else:
        rows = np.asarray(indices, np.int64)
        pairs = total = int(np.sum(rows - starts[rows]) + np.sum(stops[rows] - rows - 1))
        n = len(tt)
    rc, tc = np.asarray(cfg.r_centres, float), np.asarray(cfg.t_centres, float)
    rw, tw, _ = cfg.widths()
    g = _nodes(tt, xx, yy, marks, starts, stops, rc, rw, tc, tw, rows, cfg.r_limit,
               cfg.r_tail, cfg.t_tail)
    u = np.zeros((len(rows), 1)) if log_u is None else np.asarray(log_u, float)[rows][:, None]
    audit = {"n_events": n, "n_centres": len(rows), "pairs": pairs, "pairs_full": total,
             "subsampled": bool(len(rows) < n)}
    return np.hstack([g, u]), rows, audit


def reference_node_table(t, x, m, m0, cfg: BasisConfig = None, log_u=None):
    """Slow, direct implementation used only to check node_table in tests."""
    cfg = cfg or BasisConfig()
    t, x, m = np.asarray(t, float), np.asarray(x, float), np.asarray(m, float)
    rc, tc, mc = (np.asarray(v, float) for v in (cfg.r_centres, cfg.t_centres, cfg.m_centres))
    rw, tw, _ = cfg.widths()
    n, nr, nt, nm = len(t), len(rc), len(tc), len(mc)

    def bumps(z, c, w, tail):
        v = np.exp(-((z - c) / w) ** 2)
        if tail and z > c[-1]:
            v[-1] = 1.0
        return v

    out = np.zeros((n, nr * nt * nm + nr * nt + nm + 1))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            dt = t[i] - t[j]
            r = float(np.hypot(x[i, 0] - x[j, 0], x[i, 1] - x[j, 1]))
            if r > cfg.r_limit or abs(dt) > cfg.t_limit:
                continue
            R = bumps(r, rc, rw, cfg.r_tail)
            T = bumps(abs(dt), tc, tw, cfg.t_tail)
            if dt > 0:                                    # j is a possible parent of i
                M = mark_response(m[j] - m0, cfg)
                out[i, :nr * nt * nm] += np.einsum("a,b,c->abc", R, T, M).ravel()
            elif dt < 0:                                  # j is a possible child of i
                out[i, nr * nt * nm:nr * nt * nm + nr * nt] += np.outer(R, T).ravel()
    out[:, nr * nt * nm + nr * nt:-1] = mark_response(m - m0, cfg)
    if log_u is not None:
        out[:, -1] = np.asarray(log_u, float)
    return out
