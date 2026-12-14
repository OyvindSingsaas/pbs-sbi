"""Strauss and Geyer saturation: linear reconstruction of the sufficient statistic (Figure fig:geyer).

Patterns with n = 200 on the unit square, R = 0.07 (simulate.R). The sufficient statistic for gamma
is T(X) = sum_i N_i / 2 (Strauss, s = Inf) or sum_i min(N_i, 2) (Geyer, s = 2), N_i the number of
other events within R of event i. Three pooled summaries of 27 entries each:
    linear     sum_i H_i on a table of 27 radial Gaussian functions over [0, 2R], width = spacing
    quadratic  the six-function table H_i and its 21 pairwise products, summed over events
    pbs        the first 27 of 64 random Fourier features of the sign-logged, standardized
               six-function table, summed over events
The six-function table: centers (0, 0.4, ..., 2) R, width 0.4 R, cutoff 2R + 3 widths.
Standardization and bandwidth ell come from 128 prior patterns per process with variable n; the
frequencies have bandwidths ell x (0.5, 1, 2), cycled. Each panel: least-squares regression of T on
[1, summary] fitted on the 2,000 training patterns, shown with its R^2 on the 1,000 test patterns.

    python readout.py       # writes output/pdf/geyer_readout.{pdf,png}
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
RES, OUT = EXP / "results", EXP.parent / "output" / "pdf"
os.environ.setdefault("MPLCONFIGDIR", str(EXP / ".cache" / "matplotlib"))

import numpy as np                                                          # noqa: E402
from scipy.spatial.distance import pdist, squareform                        # noqa: E402

RADIUS, SAT = 0.07, 2
CENTERS = RADIUS * np.linspace(0.0, 2.0, 6)
WIDTH = 0.4 * RADIUS
CUTOFF = float(CENTERS[-1] + 3 * WIDTH)
DIM, RFF_SEED, D = 64, 20260910, 27
IU = np.triu_indices(len(CENTERS))
BLUE, GREEN, RED, INK = "#4676A3", "#5B9A6B", "#C0504D", "#263544"
ROWS = (("strauss", r"Strauss ($s=\infty$)"), ("geyer", r"Geyer ($s=2$)"))
COLS = (("linear", r"linear $\psi$ (summed tables)", BLUE), ("quad", r"quadratic $\psi$", GREEN),
        ("pbs", r"random Fourier $\psi$ (pbs)", RED))


def signlog(v):
    return np.sign(v) * np.log1p(np.abs(v))


def load(kind, setting):
    folder = RES / f"{kind}_{setting}"
    if not (folder / "catalogs.txt").exists():
        subprocess.run(["Rscript", str(EXP / "src" / "simulate.R"), str(RES), kind, setting], check=True)
    rows = np.genfromtxt(folder / "catalogs.txt", skip_header=1)
    coords = np.loadtxt(folder / "patterns.txt", skiprows=1)
    off = np.r_[0, rows[:, 4].astype(int).cumsum()]
    return rows, [coords[off[i]:off[i + 1], 1:] for i in range(len(rows))]


def event_tables(xy):
    """Per event: neighbors within R, and the six-function radial table over the other events."""
    if len(xy) < 2:
        return np.zeros(len(xy)), np.zeros((len(xy), len(CENTERS)))
    d = squareform(pdist(xy))
    np.fill_diagonal(d, np.inf)
    H = (np.exp(-((d[..., None] - CENTERS) / WIDTH) ** 2) * (d[..., None] <= CUTOFF)).sum(1)
    return (d <= RADIUS).sum(1).astype(float), H


def summed_table(xy, k):
    """sum_i H_i for k radial functions over [0, 2R], width = spacing, cutoff + 3 widths."""
    centers = np.linspace(0.0, 2.0 * RADIUS, k)
    width = centers[1] - centers[0]
    d = pdist(xy)
    d = d[d <= centers[-1] + 3 * width]
    return 2.0 * np.exp(-((d[:, None] - centers) / width) ** 2).sum(0)


def event_map(setting):
    _, xy = load("pilot", setting)
    P = signlog(np.vstack([event_tables(p)[1] for p in xy]))
    mean, scale = P.mean(0), np.maximum(P.std(0), 1e-3)
    U = (P - mean) / scale
    a, b = np.random.default_rng(RFF_SEED + 3).integers(len(U), size=(2, 4096))
    dist = np.linalg.norm(U[a] - U[b], axis=1)
    ell = float(np.median(dist[dist > 0]))
    rng = np.random.default_rng(RFF_SEED)
    W = rng.normal(size=(len(CENTERS), DIM)) / (ell * np.array([0.5, 1.0, 2.0]))[np.arange(DIM) % 3]
    b0 = rng.uniform(0, 2 * np.pi, DIM)
    return lambda H: np.sqrt(2.0 / DIM) * np.cos(((signlog(H) - mean) / scale) @ W + b0)


def summaries(setting):
    rows, xy = load("fixed", setting)
    psi = event_map(setting)
    tabs = [event_tables(p) for p in xy]
    pairs = np.array([N.sum() for N, _ in tabs])
    capped = np.array([np.minimum(N, SAT).sum() for N, _ in tabs])
    np.testing.assert_array_equal(pairs, rows[:, 5])                # R and Python agree
    np.testing.assert_array_equal(capped, rows[:, 6])
    return {"split": rows[:, 1].astype(int), "stat": pairs / 2 if setting == "strauss" else capped,
            "linear": np.array([summed_table(p, D) for p in xy]),
            "quad": np.array([np.r_[H.sum(0), np.einsum("ik,il->kl", H, H)[IU]] for _, H in tabs]),
            "pbs": np.array([psi(H).sum(0)[:D] for _, H in tabs])}


def reconstruction(z, arm):
    tr, te = z["split"] == 0, z["split"] == 2
    y = z["stat"]
    A = np.c_[np.ones(len(y)), z[arm]]
    A = A / np.maximum(np.abs(A[tr]).max(0), 1e-12)
    rec = A @ np.linalg.lstsq(A[tr], y[tr], rcond=None)[0]
    return y[te], rec[te], 1 - np.mean((y[te] - rec[te]) ** 2) / np.var(y[te])


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": INK, "text.color": INK, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 3, figsize=(8.2, 5.2), layout="constrained")
    for i, (setting, row) in enumerate(ROWS):
        z = summaries(setting)
        data = [reconstruction(z, arm) for arm, _, _ in COLS]
        lo, hi = np.quantile(data[0][0], [0, .998])
        pad = .05 * (hi - lo)
        lo, hi = lo - pad, hi + pad
        for ax, (truth, rec, r2), (_, name, colour) in zip(axes[i], data, COLS):
            ax.plot([lo, hi], [lo, hi], color="0.6", lw=.8, zorder=0)
            ax.scatter(truth, rec, s=5, color=colour, alpha=.45, lw=0, rasterized=True)
            ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal")
            ax.text(.05, .93, f"$R^2 = {r2:.2f}$", transform=ax.transAxes, va="top")
            if i == 0:
                ax.set_title(name, fontsize=9, color=INK)
            if i == 1:
                ax.set_xlabel("sufficient statistic")
            print(f"{setting:8s} {name:32s} R^2 {r2:.3f}")
        axes[i, 0].set_ylabel(f"{row}\nreconstruction")
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"geyer_readout.{ext}", dpi=220, bbox_inches="tight")
    print("wrote", OUT / "geyer_readout.pdf")


if __name__ == "__main__":
    main()
