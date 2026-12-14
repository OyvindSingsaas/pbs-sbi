"""The cells baseline: declustering plus normalized aftershock counts in fixed cells.

Reimplements the summary statistics of Bountzis, Petrillo and Lippiello (2026), Sections 3.1.2
and 3.2, from the paper:

1. Decluster the events with m >= m_cut by the susceptibility-index procedure (susclust.py, a
   port of the authors' SusClust code), using the nearest-neighbor similarity of Baiesi and
   Paczuski with d_f = 1.6 and b = 1.0, and their magnitude-dependent history filter.
2. A cluster's mainshock is its largest event.
3. For each mainshock class m_M, count aftershocks in space-time-magnitude cells over the full
   catalog and divide by the number of mainshocks in that class:

       S_i = n_a(T_i, R_i, m_L,i | D) / n_M(m_M,i | D)

Distances are in degrees; their R grid in km is converted once by KM_PER_DEG.

For simulated catalogs the declustering threshold is fixed at the median over a prior pilot
(fixed_threshold_mainshocks), so the statistic is defined for every catalog.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

KM_PER_DEG = 111.19
SEC_PER_DAY = 86400.0


@dataclass(frozen=True)
class CellConfig:
    """Their cell grid. T in days, R in km, magnitudes absolute."""

    T: tuple = (0.25, 0.5, 0.75, 1.0, 3.0, 10.0)
    R_km: tuple = (3.0, 10.0, 20.0, 40.0)
    m_M: tuple = (4.0, 5.0, 6.0)                  # mainshock classes; last is open above
    m_L_step: float = 0.5
    m_L_max: float = 3.5
    d_f: float = 1.6
    b: float = 1.0
    c0: float = 50.0                              # history filter, seconds
    c1: float = 1.4
    m_cut: float = 3.5                            # mainshocks identified on m >= m_cut only

    def m_L(self, m0: float) -> np.ndarray:
        return np.arange(m0, self.m_L_max + 1e-9, self.m_L_step)

    def R_deg(self, m_M: float) -> np.ndarray:
        """Fixed radii plus the rupture scale L(m_M) = 0.01 * 10^(0.5 m_M) km."""
        return np.r_[np.asarray(self.R_km), 0.01 * 10.0 ** (0.5 * m_M)] / KM_PER_DEG

    def n_cells(self, m0: float) -> int:
        return len(self.T) * (len(self.R_km) + 1) * len(self.m_L(m0)) * len(self.m_M)


def _cluster_mainshocks(keep, parent, triggered, m):
    """Largest event of each cluster, following parent links among the triggered events."""
    roots = np.arange(len(keep))
    for i in range(len(keep)):
        if parent[i] >= 0 and triggered[i]:
            roots[i] = roots[parent[i]]
    best = {}
    for i, root in enumerate(roots):
        if root not in best or m[keep[i]] > m[keep[best[root]]]:
            best[root] = i
    return keep[np.array(sorted(best.values()), dtype=np.int64)]


def mainshocks(t, x, m, cfg: CellConfig = None, sus=None):
    """Mainshocks from declustering the m >= m_cut subset with the catalog's own threshold
    (the shifted-minimum criterion). Raises if the criterion cannot be applied."""
    from susclust import SusClustConfig, decluster
    cfg = cfg or CellConfig()
    sus = sus or SusClustConfig()
    t = np.asarray(t, float); x = np.asarray(x, float); m = np.asarray(m, float)
    keep = np.flatnonzero(m >= cfg.m_cut)
    if len(keep) <= 1:
        return keep, {"n_eligible": int(len(keep))}
    trig, parent, meta = decluster(t[keep] * SEC_PER_DAY, x[keep, 1], x[keep, 0], m[keep],
                                   sus, planar=True)
    return _cluster_mainshocks(keep, parent, parent >= 0, m), {"n_eligible": int(len(keep)), **meta}


def fixed_threshold_mainshocks(t, x, m, log_threshold, cfg: CellConfig, sus):
    """Mainshocks with a fixed log similarity threshold (calibrated on the prior pilot) instead
    of a per-catalog threshold."""
    from susclust import susceptibility_curve
    keep = np.flatnonzero(m >= cfg.m_cut)
    if len(keep) < 2:
        return keep
    result = susceptibility_curve(t[keep] * SEC_PER_DAY, x[keep, 1], x[keep, 0], m[keep], sus, True)
    bins, parents = result[3], result[-1]
    return _cluster_mainshocks(keep, parents, bins * sus.bin0 >= log_threshold, m)


def cell_statistic(t, x, m, m0: float, cfg: CellConfig = None, sus=None, mains=None):
    """(S, availability, audit): normalized aftershock counts over the cell grid.

    availability marks cells whose mainshock class is non-empty. mains overrides the mainshock
    selection with explicit indices (used with fixed_threshold_mainshocks).
    """
    cfg = cfg or CellConfig()
    t = np.asarray(t, float); x = np.asarray(x, float); m = np.asarray(m, float)
    m_L = cfg.m_L(m0)
    n_c = cfg.n_cells(m0)
    S = np.zeros(n_c)
    avail = np.zeros(n_c, dtype=bool)
    if mains is None:
        mains, dec = mainshocks(t, x, m, cfg, sus)
    else:
        mains = np.asarray(mains, dtype=np.int64)
        dec = {"n_eligible": int((m >= cfg.m_cut).sum())}
    audit = {"declustering": dec, "n_mainshocks": {str(v): 0 for v in cfg.m_M},
             "n_mainshocks_total": int(len(mains))}
    if len(mains) == 0:
        return S, avail, audit
    idx = 0
    for a, mM in enumerate(cfg.m_M):
        hi = np.inf if a == len(cfg.m_M) - 1 else mM + 1.0
        sel = mains[(m[mains] >= mM) & (m[mains] < hi)]
        nM = len(sel)
        audit["n_mainshocks"][str(mM)] = int(nM)
        for T in cfg.T:
            for R in cfg.R_deg(mM):
                for mL in m_L:
                    if nM == 0:
                        idx += 1
                        continue
                    avail[idx] = True
                    tot = 0
                    for s in sel:
                        w = (t > t[s]) & (t - t[s] < T) & (m >= mL) & (m < mL + cfg.m_L_step)
                        if w.any():
                            d = np.hypot(x[w, 0] - x[s, 0], x[w, 1] - x[s, 1])
                            tot += int((d < R).sum())
                    S[idx] = tot / nM
                    idx += 1
    return S, avail, audit
