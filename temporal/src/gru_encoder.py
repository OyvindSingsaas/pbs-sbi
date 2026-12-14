"""Recurrent encoder of the raw catalog, trained jointly with the posterior estimator.

Each event enters as (log inter-event time, m - m0, 2 t / T - 1), standardized with the mean and
standard deviation over the events of the first 2,000 training catalogs. A two-layer bidirectional
GRU with 64 units per direction reads each catalog in chunks of 512 events; the top-layer states
are averaged over all events of the catalog, mapped to 128 dimensions by a two-layer perceptron,
and concatenated with the standardized log(1 + n). The estimator input x is the catalog index.

    python gru_encoder.py build --n-train 100000                  # event caches (about 1.4 GB)
    python gru_encoder.py fit --n-train 100000 --seed 20260907 --device cuda
Writes results/fits/npe_gru_n{n}_s{seed}.npz.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from catalogs import CFG, FITS, RES, TEST, TRAIN, atomic_json, atomic_npz, kept
import npe

CACHE = RES / "gru_cache"
TEST_OFFSET = 1_000_000
CHUNK, SUB, HIDDEN, OUT_DIM = 512, 256, 64, 128


def build(n_train):
    for name, group, limit in (("test", TEST, None), ("train", TRAIN, n_train)):
        out = CACHE / name
        if (out / "index.npz").exists():
            print(name, "complete"); continue
        out.mkdir(parents=True, exist_ok=True)
        offsets, pos, theta, counts, t0 = [0], 0, [], [], time.perf_counter()
        with open(out / "events.f32", "wb") as fh:
            for split in group:
                for i, th, t, m in kept(split):
                    if limit is not None and len(theta) == limit:
                        break
                    dt = np.diff(t, prepend=0.0)
                    f = np.stack([np.log(np.maximum(dt, 1e-10)), m - CFG.m0, 2 * t / CFG.T - 1], 1)
                    fh.write(f.astype(np.float32).tobytes())
                    pos += len(t); offsets.append(pos)
                    theta.append(th); counts.append(len(t))
                    if len(theta) % 10000 == 0:
                        print(f"  {name}: {len(theta):,} {time.perf_counter() - t0:.0f}s", flush=True)
        atomic_npz(out / "index.npz", offsets=np.asarray(offsets, np.int64),
                   theta=np.asarray(theta, np.float32), n_events=np.asarray(counts, np.int64))
        print(f"wrote {name}: {len(theta):,} catalogs, {pos:,} events", flush=True)


class Cache:
    def __init__(self, name):
        self.ix = dict(np.load(CACHE / name / "index.npz"))
        self.off = self.ix["offsets"]
        self.ev = np.memmap(CACHE / name / "events.f32", np.float32, "r", shape=(int(self.off[-1]), 3))

    def __len__(self):
        return len(self.off) - 1


def make_embedding(train, test, n_train, device):
    import torch
    from torch import nn
    k = int(train.off[min(2000, n_train)])                 # fixed standardization: first catalogs
    mu = torch.tensor(np.asarray(train.ev[:k]).mean(0)); sd = torch.tensor(np.asarray(train.ev[:k]).std(0))
    ln = np.log1p(train.ix["n_events"][:n_train])
    ln_mu, ln_sd = float(ln.mean()), float(ln.std())

    class GRUEncoder(nn.Module):
        """x = catalog index -> [standardized log1p n, head(mean of GRU states)]."""

        def __init__(self):
            super().__init__()
            self.f1, self.b1 = nn.GRU(3, HIDDEN, batch_first=True), nn.GRU(3, HIDDEN, batch_first=True)
            self.f2 = nn.GRU(2 * HIDDEN, HIDDEN, batch_first=True)
            self.b2 = nn.GRU(2 * HIDDEN, HIDDEN, batch_first=True)
            self.head = nn.Sequential(nn.Linear(2 * HIDDEN, OUT_DIM), nn.ReLU(), nn.Linear(OUT_DIM, OUT_DIM))
            self.register_buffer("mu", mu); self.register_buffer("sd", sd)

        def chunks(self, ids):
            parts, owner, logn = [], [], []
            for q, j in enumerate(ids):
                c, r = (train, j) if j < TEST_OFFSET else (test, j - TEST_OFFSET)
                lo, hi = int(c.off[r]), int(c.off[r + 1])
                for a in range(lo, hi, CHUNK):
                    parts.append(torch.from_numpy(np.array(c.ev[a:min(a + CHUNK, hi)]))); owner.append(q)
                logn.append((np.log1p(hi - lo) - ln_mu) / ln_sd)
            return parts, torch.tensor(owner), torch.tensor(logn, dtype=torch.float32)

        def forward(self, x):
            ids = x[:, 0].round().long().tolist()
            if str(self.mu.device) != device:      # sbi keeps the flow on the CPU; the encoder moves itself
                self.to(device)
            dev = self.mu.device
            if dev.type == "mps":
                torch.mps.empty_cache()
            parts, owner, logn = self.chunks(ids)
            owner, logn = owner.to(dev), logn.to(dev)
            # chunks padded to a multiple of SUB rows: few distinct tensor shapes on accelerators
            C = -(-len(parts) // SUB) * SUB
            L = torch.zeros(C, dtype=torch.long)
            L[:len(parts)] = torch.tensor([len(p) for p in parts])
            X = torch.zeros(C, CHUNK, 3)
            for q, p in enumerate(parts):
                X[q, :len(p)] = p
            owner = torch.cat([owner, torch.zeros(C - len(parts), dtype=torch.long, device=dev)])
            L, X = L.to(dev), (X.to(dev) - self.mu) / self.sd
            pos = torch.arange(CHUNK, device=dev)[None, :]
            mask = (pos < L[:, None])
            rev = torch.where(mask, L[:, None] - 1 - pos, pos)        # reverses the valid part of each row

            def flip(H):
                return torch.gather(H, 1, rev[:, :, None].expand(-1, -1, H.shape[2]))

            def bi(f, b, H):
                return torch.cat([f(H)[0], flip(b(flip(H))[0])], 2)

            Hs = (bi(self.f2, self.b2, bi(self.f1, self.b1, X)) * mask[:, :, None]).sum(1)
            s = torch.zeros(len(ids), Hs.shape[1], device=dev).index_add(0, owner, Hs)
            cnt = torch.zeros(len(ids), device=dev).index_add(0, owner, L.float())
            return torch.cat([logn[:, None], self.head(s / cnt[:, None])], 1).to(x.device)

    return GRUEncoder()


def fit(n, seed, device):
    out = FITS / f"npe_gru_n{n}_s{seed}.npz"
    if out.exists():
        print(out.name, "exists"); return
    train, test = Cache("train"), Cache("test")
    if len(train) < n:
        raise ValueError(f"training cache holds {len(train):,} catalogs; rebuild with --n-train {n}")
    truth = test.ix["theta"]
    prior = npe.prior_draws(seed)
    t0 = time.perf_counter()
    post, inference = npe.train(
        train.ix["theta"][:n], np.arange(n, dtype=np.float32)[:, None], seed, npe.MAX_EPOCHS["learned"],
        embedding=lambda h: make_embedding(train, test, n, device), log_name="gru")
    seconds = time.perf_counter() - t0
    draws = np.stack([npe.sample(post, [[float(TEST_OFFSET + j)]]) for j in range(len(truth))]).astype(np.float32)
    sc = npe.score(draws, truth, prior)
    atomic_npz(out, draws=draws, theta_test=truth, prior_draws=prior, **sc)
    res = {"arm": "gru", "n_train": n, "seed": seed, "device": device, "train_seconds": seconds,
           "epochs": len(inference.summary["validation_loss"]), "n_test": len(truth),
           "mean_crps_skill": float(sc["mean_crps_skill"].mean())}
    atomic_json(out.with_suffix(".json"), res)
    print(f"gru n{n} s{seed}: skill {res['mean_crps_skill']:.3f} ({seconds:.0f}s, {res['epochs']} epochs)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "fit"))
    ap.add_argument("--n-train", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=20260907)
    ap.add_argument("--device", default="cpu", help="device of the encoder (cuda, mps); the flow stays on the CPU")
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.n_train)
    else:
        fit(a.n_train, a.seed, a.device)
