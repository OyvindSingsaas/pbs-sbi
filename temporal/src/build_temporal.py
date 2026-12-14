"""Simulate the temporal ETAS catalogs and store their summaries.

    python build_temporal.py pilot
        results/pilot_{feature}.npz for every feature set in FEATURES.
    python build_temporal.py bank --split test --features bump_d128 exp_d128 bump_d512
        results/bank_{split}.npz        row, theta, n_events, sb39 of the kept catalogs (n <= 15,000)
        results/pbs_{feature}_{split}.npz   pbs, row-aligned with the bank
        Feature files already present are skipped; the catalogs are replayed for the missing ones.
        --limit L replays only the first L draws of the source (features of a training prefix;
        the bank must already exist and is checked against).
    python build_temporal.py catalogs
        results/catalogs_test.npz: the 1,016 kept test catalogs (ragged t, m), for the MCMC reference.
"""
from __future__ import annotations

import argparse
import time
from multiprocessing import get_context

import numpy as np

from catalogs import CFG, RES, SOURCES, TEST, atomic_npz, kept

# feature set -> (magnitude basis, number of random Fourier features)
FEATURES = {"bump_d128": ("bump", 128), "exp_d128": ("exp", 128), "bump_d512": ("bump", 512),
            "bump7_d128": ("bump7", 128), "bump7_d512": ("bump7", 512)}

_PILOTS = None


def _init(pilots):
    global _PILOTS
    _PILOTS = pilots


def _summaries(args):
    import pbs as B
    from summaries import sb39
    i, theta, t, m = args
    out = {"sb39": sb39(t, m, CFG.T)}
    for name, P in _PILOTS.items():
        out[name] = B.pbs(t, m, P, FEATURES[name][0], CFG)
    return i, theta, len(t), out


def pilot():
    import pbs as B
    for name, (basis, dim) in FEATURES.items():
        path = RES / f"pilot_{name}.npz"
        if not path.exists():
            atomic_npz(path, **B.pilot(basis, dim, CFG))
            print("wrote", path.name, flush=True)


def bank(split, features, workers, limit=None):
    bank_path = RES / f"bank_{split}.npz"
    todo = [f for f in features if not (RES / f"pbs_{f}_{split}.npz").exists()]
    if bank_path.exists() and not todo:
        print(split, "complete"); return
    if limit is not None and not bank_path.exists():
        raise FileNotFoundError(f"{bank_path.name}: build the full bank before a prefix")
    pilots = {f: dict(np.load(RES / f"pilot_{f}.npz")) for f in todo}
    cols = {k: [] for k in ("row", "theta", "n_events", "sb39", *todo)}
    t0 = time.perf_counter()
    with get_context("spawn").Pool(workers, initializer=_init, initargs=(pilots,)) as pool:
        for c, (i, theta, n, out) in enumerate(pool.imap(_summaries, kept(split, limit), chunksize=2)):
            cols["row"].append(i); cols["theta"].append(theta); cols["n_events"].append(n)
            for k, v in out.items():
                cols[k].append(v)
            if (c + 1) % 5000 == 0:
                print(f"  {split}: {c + 1:,} kept catalogs, {time.perf_counter() - t0:.0f}s", flush=True)
    arr = {k: np.asarray(v, np.int64 if k in ("row", "n_events") else np.float32) for k, v in cols.items()}
    if bank_path.exists():
        with np.load(bank_path) as z:
            k = len(arr["row"])
            assert np.array_equal(z["row"][:k], arr["row"]) and np.array_equal(z["theta"][:k], arr["theta"])
    else:
        atomic_npz(bank_path, **{k: arr[k] for k in ("row", "theta", "n_events", "sb39")})
    for f in todo:
        atomic_npz(RES / f"pbs_{f}_{split}.npz", pbs=arr[f])
    print(f"wrote {split}: {len(arr['row']):,} of {limit or SOURCES[split][1]:,} catalogs kept, "
          f"features {todo}, {time.perf_counter() - t0:.0f}s", flush=True)


def catalogs():
    ts, ms, th, rows, src = [], [], [], [], []
    for split in TEST:
        for i, theta, t, m in kept(split):
            ts.append(t); ms.append(m); th.append(theta); rows.append(i); src.append(split)
    n = np.array([len(t) for t in ts])
    atomic_npz(RES / "catalogs_test.npz", cat_n=n, t=np.concatenate(ts), m=np.concatenate(ms),
               theta=np.asarray(th, np.float32).astype(np.float64), source=np.array(src), row=np.array(rows),
               T=CFG.T, m0=CFG.m0, beta=CFG.beta)
    print(f"wrote catalogs_test.npz: {len(n)} catalogs, {n.sum():,} events, largest {n.max():,}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("pilot", "bank", "catalogs"))
    ap.add_argument("--split", choices=tuple(SOURCES))
    ap.add_argument("--features", nargs="*", default=["bump_d128"], choices=tuple(FEATURES))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    {"pilot": pilot, "catalogs": catalogs,
     "bank": lambda: bank(a.split, a.features, a.workers, a.limit)}[a.phase]()
