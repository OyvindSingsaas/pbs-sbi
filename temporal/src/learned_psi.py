"""pbs with a learned event map: the random Fourier frequencies W and phases b are trained jointly
with the posterior estimator, starting from the frozen map of pilot_bump_d128.npz.

Everything else is the frozen pbs arm: the same standardized node vectors, the same output
[log(1 + n), mean_i sqrt(2 / D) cos(U_i W + b)], z-scored with sbi's own formula on the training
split of the frozen features (so the flow sees exactly the frozen pbs input at initialization),
the same training rows, seeds, prior draws and scoring. The estimator input x is the catalog index;
the embedding pools the cached node vectors of the indexed catalogs.

    python learned_psi.py build --n-train 100000 --workers 6   # node caches, checked against the pbs bank
    python learned_psi.py fit --n-train 100000 --seed 20260907 --device cuda
Writes results/fits/npe_pbs_learned_n{n}_s{seed}.npz. The training cache of 100,000 catalogs
takes about 29 GB; a smaller --n-train in build is enough for fits up to that size.
"""
from __future__ import annotations

import argparse
import time
from multiprocessing import get_context

import numpy as np

from catalogs import CFG, FITS, RES, TEST, TRAIN, atomic_json, atomic_npz, kept, load_split
import npe

CACHE = RES / "learned_cache"
TEST_OFFSET = 1_000_000          # test catalog j enters the estimator as index TEST_OFFSET + j
DIM = 128

_P = None


def _init(P):
    global _P
    _P = P


def _nodes(args):
    import pbs as B
    i, _, t, m = args
    return i, B.standardized_nodes(t, m, _P, "bump", CFG).astype(np.float32)


def build(n_train, workers):
    P = dict(np.load(RES / "pilot_bump_d128.npz"))
    for name, group, limit in (("test", TEST, None), ("train", TRAIN, n_train)):
        out = CACHE / name
        if (out / "index.npz").exists():
            print(name, "complete"); continue
        out.mkdir(parents=True, exist_ok=True)
        bank, pbs = load_split(group, "bank"), load_split(group, "pbs_bump_d128")["pbs"]
        total = len(bank["theta"]) if limit is None else limit
        offsets, pos, c, t0 = [0], 0, 0, time.perf_counter()
        with open(out / "nodes.f32", "wb") as fh, get_context("spawn").Pool(
                workers, initializer=_init, initargs=(P,)) as pool:
            for split in group:
                if c == total:
                    break
                rows = (r for r in kept(split))
                for i, U in pool.imap(_nodes, rows, chunksize=2):
                    # the frozen map on the cached nodes reproduces the stored pbs vector
                    f = (np.sqrt(2.0 / DIM) * np.cos(U.astype(np.float64) @ P["W"] + P["b"])).mean(0)
                    np.testing.assert_allclose(f, pbs[c, 1:], rtol=1e-4, atol=1e-5)
                    fh.write(U.tobytes())
                    pos += len(U); offsets.append(pos); c += 1
                    if c % 2000 == 0:
                        print(f"  {name}: {c:,}/{total:,} {time.perf_counter() - t0:.0f}s, {pos:,} nodes", flush=True)
                    if c == total:
                        pool.terminate()
                        break
        atomic_npz(out / "index.npz", offsets=np.asarray(offsets, np.int64), theta=bank["theta"][:c],
                   n_events=bank["n_events"][:c], pbs=pbs[:c])
        print(f"wrote {name}: {c:,} catalogs, {pos:,} nodes", flush=True)


class Cache:
    def __init__(self, name):
        self.ix = dict(np.load(CACHE / name / "index.npz"))
        self.off = self.ix["offsets"]
        self.nodes = np.memmap(CACHE / name / "nodes.f32", np.float32, "r",
                               shape=(int(self.off[-1]), self.nodes_dim()))

    def nodes_dim(self):
        import pbs as B
        return B.node_dim("bump")

    def __len__(self):
        return len(self.off) - 1


def make_embedding(train, test, holder, device):
    import torch
    from torch import nn
    P = np.load(RES / "pilot_bump_d128.npz")

    class LearnedPBS(nn.Module):
        """x = catalog index -> z-scored [log1p n, mean_i sqrt(2/D) cos(U_i W + b)]."""

        def __init__(self):
            super().__init__()
            self.W = nn.Parameter(torch.tensor(P["W"], dtype=torch.float32))
            self.b = nn.Parameter(torch.tensor(P["b"], dtype=torch.float32))
            self.register_buffer("mu", torch.zeros(1 + DIM))
            self.register_buffer("sd", torch.ones(1 + DIM))
            self.ready = False

        def _standardizer(self):
            # sbi's z-scoring of x on the training split, applied to the frozen pbs vectors
            idx = holder["inference"].train_indices.numpy()
            X = torch.tensor(train.ix["pbs"][idx], dtype=torch.float32)
            self.mu = torch.mean(X, dim=0)
            sd = torch.std(X, dim=0)
            sd[sd < 1e-7] = 1e-7
            self.sd = sd
            self.ready = True

        def pooled(self, ids):
            parts, owner, logn = [], [], []
            for k, j in enumerate(ids):
                c, r = (train, j) if j < TEST_OFFSET else (test, j - TEST_OFFSET)
                lo, hi = c.off[r], c.off[r + 1]
                parts.append(c.nodes[lo:hi]); owner.append(np.full(hi - lo, k))
                logn.append(c.ix["pbs"][r, 0])
            dev = self.W.device
            U = torch.from_numpy(np.concatenate(parts)).to(dev)
            own = torch.from_numpy(np.concatenate(owner)).to(dev)
            h = np.sqrt(2.0 / DIM) * torch.cos(U @ self.W + self.b)
            cnt = torch.bincount(own, minlength=len(ids)).clamp_min(1).to(h.dtype)
            s = torch.zeros(len(ids), DIM, dtype=h.dtype, device=dev).index_add(0, own, h)
            return torch.cat([torch.tensor(logn, dtype=h.dtype, device=dev)[:, None], s / cnt[:, None]], 1)

        def forward(self, x):
            if not self.ready:
                self._standardizer()
            if str(self.W.device) != device:       # sbi keeps the flow on the CPU; the map moves itself
                self.to(device)
                self.mu, self.sd = self.mu.to(device), self.sd.to(device)
            ids = x[:, 0].round().long().tolist()
            return ((self.pooled(ids) - self.mu) / self.sd).to(x.device)

    return LearnedPBS()


def fit(n, seed, device):
    out = FITS / f"npe_pbs_learned_n{n}_s{seed}.npz"
    if out.exists():
        print(out.name, "exists"); return
    train, test = Cache("train"), Cache("test")
    if len(train) < n:
        raise ValueError(f"training cache holds {len(train):,} catalogs; rebuild with --n-train {n}")
    truth = test.ix["theta"]
    prior = npe.prior_draws(seed)
    holder = {}
    t0 = time.perf_counter()
    post, inference = npe.train(
        train.ix["theta"][:n], np.arange(n, dtype=np.float32)[:, None], seed, npe.MAX_EPOCHS["learned"],
        embedding=lambda h: holder.setdefault("net", make_embedding(train, test, h, device)),
        log_name="learned")
    seconds = time.perf_counter() - t0
    draws = np.stack([npe.sample(post, [[float(TEST_OFFSET + j)]]) for j in range(len(truth))]).astype(np.float32)
    sc = npe.score(draws, truth, prior)
    atomic_npz(out, draws=draws, theta_test=truth, prior_draws=prior, **sc)
    W0 = np.load(RES / "pilot_bump_d128.npz")["W"]
    res = {"arm": "pbs_learned", "n_train": n, "seed": seed, "device": device, "train_seconds": seconds,
           "epochs": len(inference.summary["validation_loss"]), "n_test": len(truth),
           "mean_crps_skill": float(sc["mean_crps_skill"].mean()),
           "W_rel_change": float((holder["net"].W.detach().cpu().numpy() - W0).std() / W0.std())}
    atomic_json(out.with_suffix(".json"), res)
    print(f"learned n{n} s{seed}: skill {res['mean_crps_skill']:.3f} ({seconds:.0f}s, {res['epochs']} epochs)",
          flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "fit"))
    ap.add_argument("--n-train", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=20260907)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cpu", help="device of the event map; the flow stays on the CPU")
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.n_train, a.workers)
    else:
        fit(a.n_train, a.seed, a.device)
