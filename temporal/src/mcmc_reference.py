"""MCMC reference posterior for the 1,016 test catalogs (results/catalogs_test.npz).

The likelihood is tractable (fast_loglik.py: exact near part, sum-of-exponentials far part, error
about n x 1e-10 nats). Sampling is on the unit cube, where the restricted prior is uniform. Two
independent emcee ensembles of 32 walkers per catalog, initialized from prior draws, 12,000 steps,
the first 2,000 discarded; 1,000 equally spaced draws of the pooled chains are kept. A catalog
counts as converged when R-hat < 1.01 for every parameter and the kept chain is longer than 50
integrated autocorrelation times.

    python mcmc_reference.py run --shard 3 --shards 16 --procs 32   # one job of an array
    python mcmc_reference.py merge                                   # results/mcmc_reference.npz
Catalogs are packed into shards by predicted cost (largest first); every ensemble has its own seed,
so the draws do not depend on the packing. The full run took about 270 core-hours.
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

from catalogs import RES, atomic_npz
from fast_loglik import logpost_unit_batch, theta_from_unit

DATA = RES / "catalogs_test.npz"
SHARDS = RES / "mcmc_shards"
NDIM, NWALK, NSTEP, BURN, NENS, N_KEEP = 5, 32, 12_000, 2_000, 2, 1000
SEED = 20261005


def _load():
    z = np.load(DATA)
    return z, np.r_[0, np.cumsum(z["cat_n"])]


def log_prob(U, t, m, T, m0, beta):
    return logpost_unit_batch(np.ascontiguousarray(U, dtype=np.float64), t, m, T, m0, beta)


def rhat(chains):
    """Gelman-Rubin R-hat per parameter from (chain, draw, parameter)."""
    _, n, _ = chains.shape
    B = n * chains.mean(1).var(0, ddof=1)
    W = chains.var(1, ddof=1).mean(0)
    return np.sqrt(((n - 1) / n * W + B / n) / W)


def run_ensemble(args):
    import emcee
    row, e, t, m, T, m0, beta = args
    t0 = time.perf_counter()
    rng = np.random.default_rng([SEED, row, e])
    p0 = rng.uniform(0.0, 1.0, (NWALK, NDIM))                    # prior draws on the unit cube
    sampler = emcee.EnsembleSampler(NWALK, NDIM, log_prob, args=(t, m, T, m0, beta), vectorize=True)
    sampler.random_state = np.random.RandomState(rng.integers(2**31)).get_state()
    sampler.run_mcmc(p0, NSTEP, progress=False)
    return {"row": row, "e": e, "chain": sampler.get_chain(discard=BURN).reshape(-1, NDIM),
            "accept": float(np.mean(sampler.acceptance_fraction)),
            "tau": sampler.get_autocorr_time(discard=BURN, quiet=True),
            "seconds": time.perf_counter() - t0, "n": len(t)}


def combine(parts, beta):
    parts = sorted(parts, key=lambda r: r["e"])
    k = min(len(r["chain"]) for r in parts)
    chains = np.stack([r["chain"][:k] for r in parts])
    rh = rhat(chains)
    tau = float(np.max(np.mean([r["tau"] for r in parts], 0)))
    pooled = chains.reshape(-1, NDIM)
    keep = pooled[np.linspace(0, len(pooled) - 1, N_KEEP).astype(int)]
    return {"row": parts[0]["row"], "draws": theta_from_unit(keep, beta).astype(np.float32),
            "rhat": rh, "tau": tau, "accept": float(np.mean([r["accept"] for r in parts])),
            "converged": bool(np.max(rh) < 1.01 and (NSTEP - BURN) > 50 * tau),
            "seconds": float(sum(r["seconds"] for r in parts)), "n": parts[0]["n"]}


def shard_rows(shard, n_shards):
    """Longest-processing-time packing on predicted cost (linear in n plus a fixed overhead)."""
    n = _load()[0]["cat_n"]
    cost = n.astype(float) + 300.0
    load, owner = np.zeros(n_shards), np.empty(len(n), int)
    for i in np.argsort(-cost, kind="stable"):
        k = int(np.argmin(load)); owner[i] = k; load[k] += cost[i]
    return np.flatnonzero(owner == shard).tolist()


def run(shard, n_shards, procs):
    z, off = _load()
    T, m0, beta = float(z["T"]), float(z["m0"]), float(z["beta"])
    rows = sorted(shard_rows(shard, n_shards), key=lambda i: -z["cat_n"][i])
    tasks = [(int(i), e, z["t"][off[i]:off[i + 1]], z["m"][off[i]:off[i + 1]], T, m0, beta)
             for i in rows for e in range(NENS)]
    res, pending = [], {}
    with Pool(procs) as pool:
        for part in pool.imap_unordered(run_ensemble, tasks):
            pending.setdefault(part["row"], []).append(part)
            if len(pending[part["row"]]) == NENS:
                r = combine(pending.pop(part["row"]), beta)
                res.append(r)
                print(f"  row {r['row']:4d} n={r['n']:6d} {r['seconds']:7.0f} core-s  tau {r['tau']:6.1f}  "
                      f"R-hat {r['rhat'].max():.4f}  converged {r['converged']}", flush=True)
    res.sort(key=lambda r: r["row"])
    atomic_npz(SHARDS / f"shard_{shard:03d}.npz",
               **{k: np.stack([r[k] for r in res]) for k in res[0]})


def merge():
    recs = [dict(np.load(p)) for p in sorted(SHARDS.glob("shard_*.npz"))]
    rows = np.concatenate([r["row"] for r in recs])
    order = np.argsort(rows)
    out = {k: np.concatenate([r[k] for r in recs])[order] for k in recs[0]}
    assert out["row"].tolist() == list(range(len(_load()[0]["cat_n"]))), "rows missing or duplicated"
    out["theta_test"] = _load()[0]["theta"]
    out["settings"] = json.dumps({"NENS": NENS, "NWALK": NWALK, "NSTEP": NSTEP, "BURN": BURN, "N_KEEP": N_KEEP})
    atomic_npz(RES / "mcmc_reference.npz", **out)
    c = out["converged"]
    print(f"wrote mcmc_reference.npz: {len(c)} catalogs, converged {c.sum()}, max R-hat {out['rhat'].max():.3f}, "
          f"compute {out['seconds'].sum() / 3600:.0f} core-h")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "merge"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    run(a.shard, a.shards, a.procs) if a.cmd == "run" else merge()
