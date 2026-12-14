"""Training and test banks for the ETASI / Southern California study, and the observed features.

Per catalog (simulated or observed):
    pbs     node tables (pair_engine, basis of Table tab:banks), incoming and outgoing blocks
            divided by the intensity n / (|W| T); sign-log, standardized by a prior pilot (sd
            floor 1e-3); 512 multi-bandwidth random Fourier features calibrated on the same
            pilot, mean-pooled over events. Fits use the first d_h of them.
    cells   the cells statistic (cells.py) with one fixed declustering threshold, the median
            over the pilot; b = 1.06 in the declustering metric. Plus a success flag and the
            log mainshock counts per class.
    shared  features.shared_vector: eight catalog-level numbers.
Nothing is calibrated on the observed catalog except the background density (california.py).

Catalogs are not stored; a row is regenerated exactly from its seed, so banks can be built in parts and merged.

    python build_california.py pilot
    python build_california.py bank --tag cal_test --n 1000 --seed 20261104
    python build_california.py bank --tag cal_train --n 100000 --seed 20261103
    python build_california.py observed
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

import california as C
from cells import CellConfig, cell_statistic, fixed_threshold_mainshocks
from features import draw_rff, rff, shared_vector, signlog
from npe import atomic_json, atomic_npz
from pair_engine import BasisConfig, DEFAULT_MAX_PAIRS, node_table
from susclust import SusClustConfig

RES = C.RES
BASIS = BasisConfig()
NR, NT, NM = len(BASIS.r_centres), len(BASIS.t_centres), len(BASIS.m_centres)
N_TABLE = NR * NT * NM + NR * NT            # H- and H+: the intensity-normalized columns
VOLUME = (C.LON[1] - C.LON[0]) * (C.LAT[1] - C.LAT[0]) * C.T_TARGET
CELLS = CellConfig(b=1.06)
SUS = SusClustConfig(history_filter=True)
PILOT_SEED, PILOT_N, PILOT_CENTRES = 20261102, 300, 64
N_FEATURES, RFF_SEED = 512, 20261106
CHUNK = 500
STATUS = ("ok", "small", "large", "runaway")


def normalize(g, n):
    g = g.copy()
    g[:, :N_TABLE] /= max(n, 1) / VOLUME
    return g


def accepted(seed, row):
    """Prior draws until the catalog is inside the size window; returns (catalog, counts)."""
    rng = np.random.default_rng([seed, row])
    counts = Counter()
    while True:
        th = C.sample_prior(1, rng)[0]
        cat = C.simulate(th, rng)
        counts[cat.status] += 1
        if cat.status == "ok":
            return cat, counts


def pilot(workers):
    """Pilot of PILOT_N prior catalogs: standardization and RFF map of the node tables, and the
    fixed declustering threshold of the cells arm."""
    RES.mkdir(parents=True, exist_ok=True)
    out = RES / "pilot.npz"
    if out.exists():
        raise FileExistsError(out)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(_pilot_row, range(PILOT_N)))
    Z = signlog(np.concatenate([r[0] for r in rows]))
    mean, scale = Z.mean(0), np.maximum(Z.std(0), 1e-3)
    maps = draw_rff((Z - mean) / scale, N_FEATURES, RFF_SEED)
    eta = np.array([r[1] for r in rows])
    ok = np.isfinite(eta)
    thr = float(np.median(eta[ok]))
    counts = np.array([r[2] for r in rows]).sum(0)
    atomic_npz(out, mean=mean, scale=scale, log_eta=eta, **maps)
    atomic_json(out.with_suffix(".json"), {
        "seed": PILOT_SEED, "n": PILOT_N, "centres_per_catalogue": PILOT_CENTRES,
        "fixed_log_threshold": thr, "threshold_failures": int((~ok).sum()),
        "prior_draws_by_status": dict(zip(STATUS, map(int, counts))),
        "rff": {"seed": RFF_SEED, "dimension": N_FEATURES, "ell": maps["rff_ell"],
                "bandwidths": maps["rff_bandwidths"].tolist()}})
    print(f"pilot: {PILOT_N} catalogs, acceptance {counts[0] / counts.sum():.3f}, "
          f"fixed log threshold {thr:.3f} ({(~ok).sum()} failures), ell {maps['rff_ell']:.3f}")


def _pilot_row(row):
    cat, counts = accepted(PILOT_SEED, row)
    pick = np.random.default_rng([PILOT_SEED, row, 1])
    sel = np.sort(pick.choice(len(cat.t), min(len(cat.t), PILOT_CENTRES), replace=False))
    lu = C.log_background_density(cat.x)
    g, _, _ = node_table(cat.t, cat.x, cat.m, C.M0, BASIS, log_u=lu,
                         max_pairs=DEFAULT_MAX_PAIRS, subsample=True, indices=sel)
    try:
        _, _, audit = cell_statistic(cat.t, cat.x, cat.m, C.M0, CELLS, SUS)
        eta = audit["declustering"].get("similarity_threshold_years_km", np.nan)
        eta = float(np.log(eta)) if np.isfinite(eta) and eta > 0 else np.nan
    except RuntimeError:
        eta = np.nan
    return normalize(g, len(cat.t)), eta, [counts[s] for s in STATUS]


_ST = None


def _init(*args):
    global _ST
    _ST = args


def _state():
    with np.load(RES / "pilot.npz") as z:
        W, b, mean, scale = z["rff_W"], z["rff_b"], z["mean"], z["scale"]
    thr = json.loads((RES / "pilot.json").read_text())["fixed_log_threshold"]
    return W, b, mean, scale, thr


def features(cat):
    """(pbs, cells, shared) of one catalog."""
    W, b, mean, scale, thr = _ST
    lu = C.log_background_density(cat.x)
    g, _, _ = node_table(cat.t, cat.x, cat.m, C.M0, BASIS, log_u=lu,
                         max_pairs=DEFAULT_MAX_PAIRS, subsample=True)
    pb = rff((signlog(normalize(g, len(cat.t))) - mean) / scale, W, b).mean(0)
    try:
        mains = fixed_threshold_mainshocks(cat.t, cat.x, cat.m, thr, CELLS, SUS)
        S, _, audit = cell_statistic(cat.t, cat.x, cat.m, C.M0, CELLS, mains=mains)
        ok = True
    except RuntimeError:
        S, audit, ok = np.zeros(CELLS.n_cells(C.M0)), {"n_mainshocks": {}}, False
    per = np.asarray([audit["n_mainshocks"].get(str(v), 0) for v in CELLS.m_M])
    cells = np.r_[S, float(ok), np.log1p(per)]
    return pb.astype(np.float32), cells.astype(np.float32), \
        shared_vector(cat.t, cat.x, cat.m, C.M0, log_u=lu).astype(np.float32)


def _bank_row(args):
    seed, row = args
    cat, counts = accepted(seed, row)
    pb, cells, shared = features(cat)
    return row, cat.theta, pb, cells, shared, len(cat.t), [counts[s] for s in STATUS]


def bank(tag, n, seed, workers, start=0):
    """Rows start..n-1 of the bank with this seed, in chunks (an interrupted build resumes).
    start > 0 builds an extension; rows are seeded by (seed, row), so merging it with the bank of
    rows 0..start-1 gives exactly the bank of rows 0..n-1."""
    out = RES / f"bank_{tag}.npz"
    if out.exists():
        raise FileExistsError(out)
    assert start % CHUNK == 0 and 0 <= start < n
    parts = RES / f"bank_{tag}.parts"
    parts.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_init,
                             initargs=_state()) as pool:
        for k in range(start, n, CHUNK):
            p = parts / f"chunk_{k:07d}.npz"
            if p.exists():
                continue
            res = sorted(pool.map(_bank_row, [(seed, r) for r in range(k, min(n, k + CHUNK))],
                                  chunksize=4), key=lambda r: r[0])
            atomic_npz(p, row=np.array([r[0] for r in res]), theta=np.stack([r[1] for r in res]),
                       pbs=np.stack([r[2] for r in res]), cells=np.stack([r[3] for r in res]),
                       shared=np.stack([r[4] for r in res]),
                       n_events=np.array([r[5] for r in res]),
                       draws=np.array([r[6] for r in res]))
            print(f"  {tag}: {min(n, k + CHUNK):,}/{n:,}  {time.perf_counter() - t0:.0f}s", flush=True)
    chunks = [dict(np.load(p)) for p in sorted(parts.glob("chunk_*.npz"))]
    z = {key: np.concatenate([c[key] for c in chunks]) for key in chunks[0]}
    assert np.array_equal(z["row"], np.arange(start, n))
    atomic_npz(out, **z)
    d = z["draws"].sum(0)
    atomic_json(out.with_suffix(".json"), {
        "tag": tag, "seed": seed, "n": n, "start": start,
        "pilot": json.loads((RES / "pilot.json").read_text()),
        "prior": {k: list(v) for k, v in C.PRIOR.items()}, "param_names": list(C.PARAM_NAMES),
        "size_window": list(C.N_WINDOW),
        "prior_draws_by_status": dict(zip(STATUS, map(int, d))),
        "seconds": time.perf_counter() - t0})
    print(f"wrote {out.name}: acceptance {d[0] / d.sum():.3f}")


def merge(tag, sources):
    """Concatenate banks of one seed whose rows are contiguous from 0 into bank_{tag}."""
    out = RES / f"bank_{tag}.npz"
    if out.exists():
        raise FileExistsError(out)
    banks = [dict(np.load(RES / f"bank_{s}.npz")) for s in sources]
    metas = [json.loads((RES / f"bank_{s}.json").read_text()) for s in sources]
    assert len({m["seed"] for m in metas}) == 1, "sources have different seeds"
    keys = ("row", "theta", "pbs", "cells", "shared", "n_events", "draws")
    z = {k: np.concatenate([b[k] for b in banks]) for k in keys}
    n = len(z["row"])
    assert np.array_equal(z["row"], np.arange(n)), "rows are not contiguous from 0"
    atomic_npz(out, **z)
    d = z["draws"].sum(0)
    atomic_json(out.with_suffix(".json"), dict(
        metas[0], tag=tag, n=n, start=0, merged_from=list(sources),
        prior_draws_by_status=dict(zip(STATUS, map(int, d)))))
    print(f"wrote {out.name}: {n:,} rows, acceptance {d[0] / d.sum():.3f}")


def observed():
    _init(*_state())
    cat = C.observed()
    pb, cells, shared = features(cat)
    atomic_npz(RES / "observed.npz", pbs=pb[None], cells=cells[None], shared=shared[None],
               n_events=np.array([len(cat.t)]))
    print(f"observed: n = {len(cat.t)}, cells ok = {bool(cells[-4])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("pilot", "bank", "merge", "observed"))
    ap.add_argument("--tag"); ap.add_argument("--n", type=int); ap.add_argument("--seed", type=int)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--sources", nargs="+")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.phase == "pilot":
        pilot(a.workers)
    elif a.phase == "bank":
        bank(a.tag, a.n, a.seed, a.workers, a.start)
    elif a.phase == "merge":
        merge(a.tag, a.sources)
    else:
        observed()
