# This file is a Python port of SusClust (https://github.com/PolyzoisB/SusClust), commit
# 7cd879e5b549654717975b35c2941522da33c7e7, distributed under the following license:
#
# MIT License
#
# Copyright (c) 2024 Polyzois Bountzis
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Port of the susceptibility-index declustering of Bountzis et al. (SusClust).

Ported from the Fortran of PolyzoisB/SusClust at commit 7cd879e5b549654717975b35c2941522da33c7e7
(MIT License; the license text is at the top of this file). The procedure:

* Similarity s_ij = 1 / (dt * dr^df * 10^(-b m_j)) in years and km, df = 1.6, b = 1.0 fixed.
  The strongest link of an event is its largest similarity; an event is triggered when that
  similarity is at or above the threshold.
* Distances are great-circle with Earth radius 6370 km for real coordinates; planar degrees
  (synthetic and simulated catalogs) are converted with KM_PER_DEG = 6370 * pi / 180.
* Coincident pairs are regularized as in their code (a 1e-3 degree nudge of the stored
  location; 10 km / 1 s added to a zero dr / dt).
* The threshold is their shifted-minimum criterion on the susceptibility curve: widen the
  smoothing window until the curve has two maxima and one minimum, then move 30% of the way
  (in log SI) from the minimum toward the left peak.

Fortran int() truncation toward zero is reproduced. Two departures, both forced: similarities
above the grid top are clamped to the top bin (their code writes past the array there), and
the smoothing reads a persistent work array at the window ends, as their uninitialized local
array does in practice.

On the authors' own 12,767-event Southern California catalog (validate_against_authors) the
port agrees with their background/triggered labels for 99.2% of events.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from numba import njit

SOURCE = {"repo": "https://github.com/PolyzoisB/SusClust",
          "commit": "7cd879e5b549654717975b35c2941522da33c7e7",
          "zenodo": "https://zenodo.org/records/15394843",
          "ported_from": "Susceptibility Index/Susceptibility Index tool/main_program.f90"}

EARTH_R_KM = 6370.0
KM_PER_DEG = EARTH_R_KM * np.pi / 180.0     # 111.184; implied by their own radius
SEC_PER_YEAR = 365.25 * 24.0 * 3600.0


@dataclass(frozen=True)
class SusClustConfig:
    """Their global_parameters.f90, verbatim."""

    df: float = 1.6
    bval: float = 1.0
    history_filter: bool = False   # their ETASI-paper speed-up; exact O(N^2) by default
    c0: float = 50.0               # seconds
    c1: float = 1.4
    pthmin: float = 1e-18
    pthmax: float = 1e15
    bin0: float = 0.05
    smooth_step: int = 10
    smooth_limit: float = 0.10
    edge_frac: float = 0.02      # ignore extrema in the first/last 2% of cluster counts
    shift_frac: float = 0.30     # move 30% from the minimum toward the left peak
    dt0_seconds: float = 1.0     # added when dt == 0
    dr0_km: float = 10.0         # added when dr == 0
    coincident_nudge_deg: float = 1e-3


@njit(cache=True, nogil=True)
def _strongest_links(t_sec, lat, lon, mag, df, bval, bin0, ipmin, ipmax, planar,
                     use_filter, c0, c1):
    """Per-event strongest-link bin index, plus nlink and kr over the threshold grid.

    Mirrors the Fortran double loop exactly, including its truncation-toward-zero binning and
    its treatment of the first event (which is never assigned a link).
    """
    n = len(t_sec)
    nb = ipmax - ipmin + 1
    nlink = np.zeros(nb, dtype=np.int64)
    kr = np.zeros(nb, dtype=np.int64)
    nd = np.zeros(nb, dtype=np.int64)
    id_pr = np.full(n, ipmin - 1, dtype=np.int64)
    parent = np.full(n, -1, dtype=np.int64)
    pr = np.pi / 180.0
    for i in range(1, n):
        ipmaxt = ipmin
        for j in range(i - 1, -1, -1):
            if use_filter and t_sec[j] + c0 * 10.0 ** (c1 * mag[j]) < t_sec[i]:
                continue          # their ETASI-paper history filter; off by default
            # Their metric() nudges x3/y3 when the two locations coincide. x3/y3 are dummy
            # arguments bound to xxe(j)/yye(j), so the write PERSISTS in the catalogue.
            if lat[i] == lat[j] and lon[i] == lon[j]:
                lat[j] = lat[j] + 1e-3
                lon[j] = lon[j] + 1e-3
            if planar:
                dx = (lon[i] - lon[j]) * KM_PER_DEG
                dy = (lat[i] - lat[j]) * KM_PER_DEG
                dr = np.sqrt(dx * dx + dy * dy)
            else:
                p1, p2 = lat[i] * pr, lat[j] * pr
                c = (np.sin(p1) * np.sin(p2)
                     + np.cos(p1) * np.cos(p2) * np.cos((lon[i] - lon[j]) * pr))
                if c > 1.0:
                    c = 1.0
                elif c < -1.0:
                    c = -1.0
                dr = np.arccos(c) * EARTH_R_KM
            dt = t_sec[i] - t_sec[j]
            flag1 = 1.0 if (dr == 0.0 or dt == 0.0) else 0.0
            dt = (dt + 1.0 * flag1) / SEC_PER_YEAR
            dr = dr + 10.0 * flag1
            s = 1.0 / (dt * dr ** df * 10.0 ** (-bval * mag[j]))
            v = np.log(s) / bin0
            ipf = int(v)                       # Fortran int(): truncate toward zero
            if ipf < ipmin:
                ipf = ipmin
            if ipf > ipmax:
                # Similarity above the grid's top (pthmax = 1e15). Their Fortran has no upper
                # clamp and writes past the end of the array (undefined behavior); clamping
                # puts such links in the top bin, the only defined reading.
                ipf = ipmax
            if ipf > ipmaxt:
                ipmaxt = ipf
                parent[i] = j
            for ip in range(ipmin, min(ipf, ipmax) + 1):
                nlink[ip - ipmin] += 1
        id_pr[i] = ipmaxt
        nd[ipmaxt - ipmin] += 1
        for ip in range(ipmaxt + 1, ipmax + 1):
            kr[ip - ipmin] += 1
    return id_pr, nlink, kr, nd, parent


def susceptibility_curve(t_sec, lat, lon, mag, cfg: SusClustConfig, planar: bool):
    """(cluster counts, SI values, threshold-bin indices, per-event strongest-link bins)."""
    ipmin = int(np.log(cfg.pthmin) / cfg.bin0)     # trunc toward zero, as Fortran int()
    ipmax = int(np.log(cfg.pthmax) / cfg.bin0)
    id_pr, nlink, kr, nd, parent = _strongest_links(
        np.asarray(t_sec, float), np.array(lat, float), np.array(lon, float),
        np.asarray(mag, float), cfg.df, cfg.bval, cfg.bin0, ipmin, ipmax, planar,
        cfg.history_filter, cfg.c0, cfg.c1)
    n_event = len(t_sec)
    ks, sis, ips, thresh_by_k = [], [], [], {}
    for ip in range(ipmax, ipmin + cfg.smooth_step - 1, -1):
        a, b = ip - ipmin, ip - cfg.smooth_step - ipmin
        if kr[a] == 1:
            break
        if nlink[b] > nlink[a]:
            zmexp = (kr[a] - kr[b]) / (nlink[b] - nlink[a])
            ks.append(int(kr[a]))
            sis.append(zmexp * nlink[a] / n_event)
            ips.append(ip)
            # thresh(kr(ip)) in the Fortran: an array indexed by CLUSTER COUNT, not by curve
            # position. ip descends, so the surviving entry for a repeated cluster count is the
            # SMALLEST ip -- and it is this value, not the one at the chosen curve index, that
            # sets the classification threshold. Getting this wrong left the reported threshold
            # 79% high while the cluster count looked nearly right.
            thresh_by_k[int(kr[a])] = ip
    return (np.array(ks), np.array(sis, float), np.array(ips), id_pr, ipmin, ipmax,
            thresh_by_k, parent)


def shifted_minimum(ks, sis, cfg: SusClustConfig):
    """Their min_ssm_shft: widen the smoothing window to two maxima and one minimum, then shift.

    Returns (index of the shifted minimum, index of the plain minimum, smoothing width, note).
    """
    n = len(sis)
    tot_max = ks[0] if n else 0
    lo_k, hi_k = int(tot_max * cfg.edge_frac), int(tot_max * (1 - cfg.edge_frac))
    imin = imax_left = None
    sw_used, converged = None, False
    sw_cap = max(2, int(n * cfg.smooth_limit))
    # Fortran's smoothed_data is a persistent local array: each smoothing width overwrites only
    # the interior, so the extremum test at i = h and i = n-h-1 compares against values left by
    # the PREVIOUS width. Emulated rather than guarded, because guarding changes which extrema
    # are found and so changes the selected threshold. Recorded as an inherited quirk.
    sm = np.zeros(n)
    for sw in range(2, sw_cap + 1):
        h = sw // 2
        for i in range(h, n - h):
            sm[i] = sis[max(0, i - h):min(n, i + h + 1)].sum() / sw
        maxima, minima = [], []
        for i in range(h, n - h):
            if i - 1 < 0 or i + 1 >= n:
                continue
            if not (lo_k < ks[i] < hi_k):
                continue
            if sm[i] > sm[i - 1] and sm[i] > sm[i + 1]:
                maxima.append(i)
            elif sm[i] < sm[i - 1] and sm[i] < sm[i + 1]:
                minima.append(i)
        sw_used = sw
        if len(minima) == 1 and len(maxima) == 2:
            imin, imax_left = minima[0], maxima[1]
            converged = True
            break
        if sw == sw_cap:
            if not minima:
                raise RuntimeError("susceptibility curve has no interior minimum; the shifted-"
                                   "minimum criterion does not apply to this catalogue")
            imin = min(minima, key=lambda i: sm[i])
            cand = list(range(imin + 1, n - sw // 2))
            if not cand:
                raise RuntimeError("no left peak above the susceptibility minimum")
            imax_left = max(cand, key=lambda i: sm[i])
    h = sw_used // 2
    zmin, zmax1 = sm[imin], sm[imax_left]
    if not (zmin > 0 and zmax1 > 0):
        raise RuntimeError("non-positive smoothed susceptibility; cannot take the log shift")
    zbest = np.exp(np.log(zmin) + (np.log(zmax1) - np.log(zmin)) * cfg.shift_frac)
    ibest = next((i for i in range(imin, n - h) if sm[i] >= zbest), None)
    if ibest is None:
        raise RuntimeError("no threshold reaches the shifted susceptibility level")
    return ibest, imin, sw_used, ("two-maxima criterion met" if converged
                                  else "smoothing limit reached; global minimum used")


def decluster(t_sec, lat, lon, mag, cfg: SusClustConfig = None, planar: bool = True):
    """Classify events as background (0) or triggered (1) by the authors' procedure.

    Raises rather than falling back if the criterion cannot be applied. A silent fallback
    threshold would produce a cell statistic that looks like theirs and is not.
    """
    cfg = cfg or SusClustConfig()
    ks, sis, ips, id_pr, ipmin, ipmax, thr_by_k, parent = susceptibility_curve(
        t_sec, lat, lon, mag, cfg, planar)
    if len(ks) < 5:
        raise RuntimeError(f"susceptibility curve has only {len(ks)} points; catalogue too "
                           f"small for the shifted-minimum criterion")
    ibest, imin, sw, note = shifted_minimum(ks, sis, cfg)
    ip_thr = thr_by_k[int(ks[ibest])]        # thresh(kmin_shft), not the curve index
    triggered = (id_pr >= ip_thr)
    triggered[0] = False                                    # their event 1 is always background
    parent = np.where(triggered, parent, -1)                # a background event has no parent
    meta = {"source": SOURCE, "config": asdict(cfg), "planar_degrees": planar,
            "k_best": int(ks[ibest]), "si_best": float(sis[ibest]),
            "similarity_threshold_years_km": float(np.exp(ip_thr * cfg.bin0)),
            "threshold_bin_index": int(ip_thr),
            "k_min": int(ks[imin]), "si_min": float(sis[imin]),
            "smoothing_width": int(sw), "curve_points": int(len(ks)), "note": note,
            "n_triggered": int(triggered.sum()), "n_background": int((~triggered).sum())}
    return triggered, parent, meta


def validate_against_authors(catalog: Path, cfg: SusClustConfig = None) -> dict:
    """Run the port on the authors' input_catalog.txt (from PolyzoisB/SusClust) and compare with
    their published results: K_best = 3649, SI = 0.11562516169876469 and similarity threshold
    20327.569806856569 in 1/(years km^df). If their output_catalog.txt sits next to the input,
    the background/triggered labels are compared as well."""
    cfg = cfg or SusClustConfig()
    catalog = Path(catalog)
    raw = np.loadtxt(catalog)
    t, la, lo, mg = raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3]
    keep = (mg >= 3.0) & (t > 0)                    # their mcut and non-positive-time filter
    t, la, lo, mg = t[keep], la[keep], lo[keep], mg[keep]
    order = np.argsort(t, kind="stable")
    t, la, lo, mg = t[order], la[order], lo[order], mg[order]
    trig, _, meta = decluster(t, la, lo, mg, cfg, planar=False)
    published = {"k_best": 3649, "si_best": 0.11562516169876469,
                 "similarity_threshold_years_km": 20327.569806856569,
                 "k_min": 6019, "si_min": 0.10061836248081799}
    meta["published"] = published
    meta["agreement"] = {
        k: {"ours": meta[k], "theirs": published[k],
            "rel_err": abs(meta[k] - published[k]) / abs(published[k])}
        for k in published}
    meta["n_events_used"] = int(len(t))

    # The decisive check. Everything downstream consumes the background/triggered LABELS, not the
    # threshold value, so label agreement is the quantity that matters.
    out = catalog.parent / "output_catalog.txt"
    if out.exists():
        theirs = np.loadtxt(out)[:, 4].astype(int).astype(bool)
        if len(theirs) == len(trig):
            meta["classification"] = {
                "agreement": float((theirs == trig).mean()),
                "n_disagree": int((theirs != trig).sum()),
                "n_triggered_ours": int(trig.sum()), "n_triggered_theirs": int(theirs.sum()),
                "n_background_ours": int((~trig).sum()),
                "n_background_theirs": int((~theirs).sum())}
    return meta


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("catalog", help="input_catalog.txt of PolyzoisB/SusClust")
    a = ap.parse_args()
    m = validate_against_authors(a.catalog)
    for k, v in m["agreement"].items():
        print(f"  {k:>34s}  ours {v['ours']!r:>22}  theirs {v['theirs']!r:>22}  "
              f"rel err {v['rel_err']:.3e}")
    if "classification" in m:
        print("  label agreement", m["classification"]["agreement"])
