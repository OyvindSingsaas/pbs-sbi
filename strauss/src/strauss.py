"""Strauss process with known interaction radius (additional result, not in the paper).

Two summaries under the same estimator:
    sufficient  (n, s_R), s_R the number of pairs within R
    pb-sum      (n, sum over pairs of six radial Gaussian functions): centers (0, 0.4, ..., 2) R,
                width 0.4 R, cutoff 2 R; the pbs construction with the identity event map
Estimator: 64-64 ReLU network predicting (log beta, log gamma), squared error on prior-standardized
targets, Adam (lr 1e-3, weight decay 1e-4), batch 256, at most 300 epochs, early stopping after 30
without improvement on the validation split; three seeds. Skill: 1 - MSE / prior variance per log
parameter on the 1,000 test patterns. Reconstruction: least-squares regression of s_R on the
standardized pb-sum vector, fitted on the training split.

    python strauss.py
        results/{catalogs,patterns}.txt (simulate.R), results/fits/fit_{arm}_{seed}.npz,
        results/report.json, output/pdf/strauss_known_r_{recovery,skill}.{pdf,png}
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
RES, OUT = EXP / "results", EXP.parent / "output" / "pdf"
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("MPLCONFIGDIR", str(EXP / ".cache" / "matplotlib"))

import numpy as np                                                          # noqa: E402
import torch                                                                # noqa: E402
from scipy.spatial.distance import pdist                                    # noqa: E402
from torch import nn                                                        # noqa: E402

RADIUS = 0.07
CENTERS = RADIUS * np.linspace(0.0, 2.0, 6)
WIDTH, CUTOFF = 0.4 * RADIUS, 2 * RADIUS
BOUNDS = np.log(np.array([[40.0, 160.0], [0.05, 1.0]]))
PRIOR_VAR = np.diff(BOUNDS, axis=1).ravel() ** 2 / 12
SEEDS = (731, 732, 733)
ARMS = {"sufficient": "#4676A3", "pb-sum": "#C0504D"}
N_BOOT, BOOT_SEED = 10_000, 20261002
INK = "#263544"


def summaries(xy):
    """(n, s_R) and (n, pooled radial sums), each unordered pair counted once."""
    d = pdist(xy)
    phi = np.exp(-((d[:, None] - CENTERS) / WIDTH) ** 2) * (d[:, None] <= CUTOFF)
    return np.array([len(xy), np.count_nonzero(d <= RADIUS)], float), np.r_[len(xy), phi.sum(0)]


def bank():
    if not (RES / "catalogs.txt").exists():
        subprocess.run(["Rscript", str(EXP / "src" / "simulate.R"), str(RES)], check=True)
    rows = np.loadtxt(RES / "catalogs.txt", skiprows=1)
    coords = np.loadtxt(RES / "patterns.txt", skiprows=1)
    counts = rows[:, 4].astype(int)
    off = np.r_[0, counts.cumsum()]
    np.testing.assert_array_equal(coords[:, 0], np.repeat(rows[:, 0], counts))
    pairs = [summaries(coords[off[i]:off[i + 1], 1:]) for i in range(len(rows))]
    sufficient = np.array([p[0] for p in pairs])
    np.testing.assert_array_equal(sufficient, rows[:, 4:6])         # R and Python agree
    return {"theta": rows[:, 2:4], "split": rows[:, 1].astype(int),
            "sufficient": sufficient, "pb-sum": np.array([p[1] for p in pairs])}


def fit(x, theta, split, seed):
    """Test-split point estimates of (log beta, log gamma) from inputs log(1 + x)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    train, val, test = (split == k for k in range(3))
    xx = np.log1p(x)
    xm, xs = xx[train].mean(0), np.maximum(xx[train].std(0), 1e-6)
    X = torch.tensor((xx - xm) / xs, dtype=torch.float32)
    ym, ys = BOUNDS.mean(1), np.sqrt(PRIOR_VAR)
    Y = torch.tensor((theta - ym) / ys, dtype=torch.float32)
    xt, yt, xv, yv = X[train], Y[train], X[val], Y[val]
    net = nn.Sequential(nn.Linear(x.shape[1], 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
                        nn.Linear(64, 2))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed + 1000)
    best, wait, epochs = float("inf"), 0, 0
    for epoch in range(300):
        net.train()
        for ix in torch.randperm(len(xt), generator=gen).split(256):
            opt.zero_grad()
            loss = (net(xt[ix]) - yt[ix]).square().mean()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            lv = (net(xv) - yv).square().mean().item()
        epochs = epoch + 1
        if lv < best:
            best, wait = lv, 0
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
        if wait >= 30:
            break
    net.load_state_dict(state)
    with torch.no_grad():
        pred = net(X[test]).numpy() * ys + ym
    return np.clip(pred, BOUNDS[:, 0], BOUNDS[:, 1]), epochs


def predictions(z):
    truth = z["theta"][z["split"] == 2]
    out = {}
    for arm in ARMS:
        pp = []
        for seed in SEEDS:
            path = RES / "fits" / f"fit_{arm}_{seed}.npz"
            if not path.exists():
                pred, epochs = fit(z[arm], z["theta"], z["split"], seed)
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, pred=pred, truth=truth, epochs=epochs)
                print(arm, seed, "skill", (1 - ((pred - truth) ** 2).mean(0) / PRIOR_VAR).round(3),
                      "epochs", epochs, flush=True)
            pp.append(np.load(path)["pred"])
        out[arm] = np.asarray(pp)
    return out, truth


def reconstruction(z):
    """Held-out reconstruction of s_R from [1, standardized pb-sum]."""
    train, test = z["split"] == 0, z["split"] == 2
    x = z["pb-sum"]
    A = np.c_[np.ones(len(x)), (x - x[train].mean(0)) / np.maximum(x[train].std(0), 1e-8)]
    s = z["sufficient"][:, 1]
    rec = A[test] @ np.linalg.lstsq(A[train], s[train], rcond=None)[0]
    return s[test], rec


def figures(pred, truth, s, rec):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": INK, "text.color": INK,
                         "legend.frameon": False, "pdf.fonttype": 42, "savefig.facecolor": "white"})
    OUT.mkdir(parents=True, exist_ok=True)

    def save(fig, stem):
        for ext in ("pdf", "png"):
            fig.savefig(OUT / f"{stem}.{ext}", dpi=240, bbox_inches="tight")
        plt.close(fig)
        print("wrote", OUT / f"{stem}.pdf")

    color = ARMS["pb-sum"]
    lo, hi = min(-1, rec.min() - 1), max(s.max(), rec.max()) * 1.04
    fig, ax = plt.subplots(figsize=(4.2, 3.5), layout="constrained")
    ax.scatter(s, rec, s=12, color=color, alpha=.28, linewidths=0, rasterized=True)
    ax.plot([lo, hi], [lo, hi], "--", color=INK, lw=1)
    ax.set(xlabel=r"Exact close-pair count $s_R$", ylabel=r"Linear prediction of $s_R$",
           xlim=(lo, hi), ylim=(lo, hi))
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=color, label="pb-sum: linear regression"),
                       Line2D([], [], color=INK, ls="--", label="Exact recovery")],
              loc="upper left", fontsize=9)
    save(fig, "strauss_known_r_recovery")

    fig, ax = plt.subplots(figsize=(4.2, 3.5), layout="constrained")
    x, width = np.arange(2), .30
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(truth), (N_BOOT, len(truth)))
    for k, (arm, color) in enumerate(ARMS.items()):
        by_seed = 1 - ((pred[arm] - truth) ** 2).mean(1) / PRIOR_VAR
        e = ((pred[arm] - truth) ** 2).mean(0) / PRIOR_VAR
        ci = np.quantile(1 - e[idx].mean(1), [.025, .975], axis=0)
        m, xx = by_seed.mean(0), x + (k - .5) * width
        ax.bar(xx, m, width * .93, color=color, label=arm)
        ax.errorbar(xx, m, yerr=[m - ci[0], ci[1] - m], fmt="none", ecolor=INK, elinewidth=.9,
                    capsize=3, zorder=5)
        for seed, offset in enumerate(np.linspace(-.04, .04, len(SEEDS))):
            ax.scatter(xx + offset, by_seed[seed], s=13, color=INK, edgecolors="white",
                       linewidths=.4, zorder=4)
    ax.set(xticks=x, xticklabels=[r"$\log\beta$", r"$\log\gamma$"], ylabel=r"$R^2$ skill", ylim=(0, 1))
    ax.grid(axis="y", alpha=.14)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.16), ncol=2)
    save(fig, "strauss_known_r_skill")


def main():
    t0 = time.perf_counter()
    z = bank()
    pred, truth = predictions(z)
    s, rec = reconstruction(z)
    report = {"skill": {}, "reconstruction": {"r2": float(1 - np.mean((rec - s) ** 2) / s.var()),
                                              "mae": float(np.abs(rec - s).mean())}}
    for arm in ARMS:
        by_seed = 1 - ((pred[arm] - truth) ** 2).mean(1) / PRIOR_VAR
        report["skill"][arm] = {"by_seed": by_seed.tolist(), "mean": by_seed.mean(0).tolist(),
                                "mean_over_parameters": float(by_seed.mean())}
        print(f"{arm:10s} skill log beta {by_seed.mean(0)[0]:.3f}, log gamma {by_seed.mean(0)[1]:.3f}, "
              f"mean {by_seed.mean():.3f}")
    print(f"reconstruction of s_R: R^2 {report['reconstruction']['r2']:.3f}, "
          f"MAE {report['reconstruction']['mae']:.2f} pairs ({time.perf_counter() - t0:.0f}s)")
    (RES / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    figures(pred, truth, s, rec)


if __name__ == "__main__":
    main()
