"""Catalog sources, paths and file helpers for the temporal ETAS study.

Each source is a seed and a number of prior draws. Catalog i is the i-th (prior draw, simulation)
pair from one generator, so every catalog is reproduced exactly by replaying its source; nothing
but summaries is stored. The prior is truncated at n <= N_MAX events by dropping larger catalogs
from training and test sets alike. The selection depends on the data only through n, which is part
of every summary, so the posterior given a kept catalog is unchanged.

    training  "train" (50,000 draws) then "train2" (52,000): the first 100,000 kept catalogs
    test      "test" (500) then "test2" (540): 1,016 kept catalogs
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from model import SBETASConfig, sample_prior, simulate

EXP = Path(__file__).resolve().parents[1]
RES = EXP / "results"
FITS = RES / "fits"
OUT = EXP.parent / "output"
for _var, _sub in (("NUMBA_CACHE_DIR", "numba"), ("MPLCONFIGDIR", "matplotlib")):
    os.environ.setdefault(_var, str(EXP / ".cache" / _sub))

CFG = SBETASConfig()
SOURCES = {"train": (20260921, 50_000), "train2": (20261110, 52_000),
           "test": (2026090812, 500), "test2": (2026110401, 540)}
TRAIN, TEST = ("train", "train2"), ("test", "test2")
N_MAX = 15_000
SEEDS = (20260907, 20260908, 20260909)          # training seeds


def replay(split, limit=None):
    """Yield (row, theta, t, m) for every catalog of a source, kept or not."""
    seed, n = SOURCES[split]
    rng = np.random.default_rng(seed)
    for i in range(n if limit is None else min(n, limit)):
        th = sample_prior(1, rng, CFG)[0]
        cat = simulate(th, CFG, rng)
        yield i, th, np.asarray(cat.t, float), np.asarray(cat.m, float)


def kept(split, limit=None):
    """As :func:`replay`, only catalogs with n <= N_MAX."""
    return (r for r in replay(split, limit) if len(r[2]) <= N_MAX)


def load_split(group, name):
    """Concatenate ``results/{name}_{split}.npz`` over the splits of TRAIN or TEST, in order, up to
    the first split without that file (the d_h sweep features stop after "train")."""
    parts = []
    for s in group:
        if parts and not (RES / f"{name}_{s}.npz").exists():
            break
        parts.append(dict(np.load(RES / f"{name}_{s}.npz")))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)
