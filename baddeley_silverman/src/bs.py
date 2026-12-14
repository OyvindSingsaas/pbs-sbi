"""Baddeley-Silverman cell process against Poisson (Section 4, Figure fig:bs).

Baddeley and Silverman (1984): the 20 x 20 window is tiled with unit cells, and each cell receives
0, 1 or 10 uniform points with probabilities 1/10, 8/9, 1/90. Mean and variance of the cell count
are both 1, so the process has the intensity, count variance and K-function of a unit-rate Poisson
process. 500 realizations of each process.

Four 21-dimensional summaries (both processes share the distribution of n, so n is left out):
    K          K-hat on 21 radii in [0.1, 1.2], no edge correction
    linear     mean_i H_i on a 21-function radial table (identity event map)
    quadratic  mean_i H_ik H_il, k <= l, on a six-function radial table
    pbs        mean_i of 21 random Fourier features of the sign-logged, standardized six-function table
Radial tables: Gaussian functions with centers R (0, 0.4, ..., 2) and width 0.4 R, R = 0.5 (cell
units), cutoff 2R + 3 widths; the 21-function table spans the same range, width = spacing. The
standardization and the bandwidth ell come from 50 independent Poisson patterns; frequencies have
bandwidths ell x (0.5, 1, 2).

Outputs:
    output/pdf/bs_compact.{pdf,png}   PCA of each summary (left), K-hat(r) - pi r^2 with translation
                                      edge correction, mean and 5-95% band (right)
    results/classifiers.json          5-fold cross-validated accuracy (five fold seeds) of a linear
                                      logistic regression, gradient-boosted trees, a 64-64 MLP and a
                                      logistic regression on the features and their squares

    python bs.py
"""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
RES, OUT = EXP / "results", EXP.parent / "output" / "pdf"
os.environ.setdefault("MPLCONFIGDIR", str(EXP / ".cache" / "matplotlib"))

import numpy as np                                                          # noqa: E402
from scipy.spatial import cKDTree                                           # noqa: E402

SIDE, REPS, SEED = 20, 500, 20261024
R = 0.5
CENTERS = R * np.linspace(0.0, 2.0, 6)
WIDTH = 0.4 * R
CUTOFF = CENTERS[-1] + 3 * WIDTH
K_RADII = np.linspace(0.1, 1.2, 21)
N_LINEAR, PSI_D, PSI_SEED = 21, 21, 20260910
R_GRID = np.linspace(0.02, 2.5, 125)
ARMS = (("K", r"$\hat K$"), ("linear", r"linear $\psi$"), ("quadratic", r"quadratic $\psi$"),
        ("pbs", r"random Fourier $\psi$ (pbs)"))
INK = "#263544"
COLOR = {"poisson": "#4676A3", "bs": "#C0504D"}
NAME = {"poisson": "Poisson", "bs": "Baddeley–Silverman"}
FOLD_SEEDS = (0, 1, 2, 3, 4)


def poisson(rng):
    return rng.uniform(0, SIDE, (rng.poisson(SIDE ** 2), 2))


def baddeley_silverman(rng):
    counts = rng.choice([0, 1, 10], size=SIDE ** 2, p=[1 / 10, 8 / 9, 1 / 90])
    cell = np.repeat(np.arange(SIDE ** 2), counts)
    return np.c_[cell % SIDE, cell // SIDE] + rng.uniform(0, 1, (len(cell), 2))


def tables(xy, centers=CENTERS, width=WIDTH):
    """Per-event radial tables H_i and the pair distances within CUTOFF."""
    pairs = cKDTree(xy).query_pairs(CUTOFF, output_type="ndarray")
    d = np.linalg.norm(xy[pairs[:, 0]] - xy[pairs[:, 1]], axis=1)
    phi = np.exp(-((d[:, None] - centers) / width) ** 2)
    H = np.zeros((len(xy), len(centers)))
    np.add.at(H, pairs[:, 0], phi)
    np.add.at(H, pairs[:, 1], phi)
    return H, d


def signlog(v):
    return np.sign(v) * np.log1p(np.abs(v))


def pilot(rng):
    P = signlog(np.vstack([tables(poisson(rng))[0] for _ in range(50)]))
    mean, scale = P.mean(0), np.maximum(P.std(0), 1e-3)
    U = (P - mean) / scale
    a, b = np.random.default_rng(PSI_SEED + 1).integers(len(U), size=(2, 4096))
    d = np.linalg.norm(U[a] - U[b], axis=1)
    ell = float(np.median(d[d > 0]))
    g = np.random.default_rng(PSI_SEED)
    g.normal(size=(len(CENTERS) + 1) * PSI_D)      # draws of an earlier random ReLU map, kept so
    sigma = ell * np.array([0.5, 1.0, 2.0])[np.arange(PSI_D) % 3]   # the frequencies are unchanged
    return {"mean": mean, "scale": scale,
            "W": g.normal(size=(len(CENTERS), PSI_D)) / sigma, "b": g.uniform(0, 2 * np.pi, PSI_D)}


def summaries(xy, psi):
    n = len(xy)
    H, d = tables(xy)
    lin = R * np.linspace(0.0, 2.0, N_LINEAR)
    z = (signlog(H) - psi["mean"]) / psi["scale"]
    return {"K": SIDE ** 2 * 2 * (d[:, None] <= K_RADII).sum(0) / (n * (n - 1)),
            "linear": tables(xy, lin, lin[1] - lin[0])[0].mean(0),
            "quadratic": np.einsum("ik,il->kl", H, H)[np.triu_indices(len(CENTERS))] / n,
            "pbs": np.sqrt(2 / PSI_D) * np.cos(z @ psi["W"] + psi["b"]).mean(0)}


def k_translation(xy):
    """K-hat with translation edge correction on [0, SIDE]^2, on R_GRID."""
    n, S = len(xy), SIDE
    pairs = cKDTree(xy).query_pairs(R_GRID[-1], output_type="ndarray")
    u = np.abs(xy[pairs[:, 0]] - xy[pairs[:, 1]])
    d = np.hypot(*u.T)
    w = 1 / ((S - u[:, 0]) * (S - u[:, 1]))
    return S ** 4 / (n * (n - 1)) * 2 * np.array([w[d <= r].sum() for r in R_GRID])


def simulate():
    rng = np.random.default_rng(SEED)
    psi = pilot(rng)
    rows, kcurves = {}, {}
    for label, sim in (("poisson", poisson), ("bs", baddeley_silverman)):
        out, kc = [], []
        for _ in range(REPS):
            xy = sim(rng)
            out.append(summaries(xy, psi))
            kc.append(k_translation(xy))
        rows[label] = {k: np.array([o[k] for o in out]) for k in out[0]}
        kcurves[label] = np.array(kc)
    return rows, kcurves


def figure(rows, kcurves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": INK, "text.color": INK,
                         "legend.frameon": False, "pdf.fonttype": 42, "savefig.facecolor": "white"})
    fig = plt.figure(figsize=(9.0, 4.6), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[1.15, 1], wspace=.04)
    for a, (key, label) in zip(left.subplots(2, 2).ravel(), ARMS):
        X = np.vstack([rows["poisson"][key], rows["bs"][key]])
        X = (X - X.mean(0)) / np.maximum(X.std(0), 1e-12)
        _, s, Vt = np.linalg.svd(X, full_matrices=False)
        P, ev = X @ Vt[:2].T, s ** 2 / (s ** 2).sum()
        for k, part in (("poisson", P[:REPS]), ("bs", P[REPS:])):
            a.scatter(*part.T, s=3, color=COLOR[k], alpha=.45, lw=0, rasterized=True)
        a.set(xticks=[], yticks=[])
        a.set_xlabel(f"PC1 ({ev[0]:.0%})", fontsize=8.5)
        a.set_ylabel(f"PC2 ({ev[1]:.0%})", fontsize=8.5)
        a.text(.03, .97, label, transform=a.transAxes, va="top", fontsize=9)
        a.margins(.08)
        lo, hi = a.get_ylim()
        a.set_ylim(lo, hi + .2 * (hi - lo))
    ax = right.subplots()
    for k in ("poisson", "bs"):
        D = kcurves[k] - np.pi * R_GRID ** 2
        ax.fill_between(R_GRID, *np.quantile(D, [.05, .95], 0), color=COLOR[k], alpha=.18, lw=0)
        ax.plot(R_GRID, D.mean(0), color=COLOR[k], lw=1.8)
    ax.axhline(0, color=INK, lw=1, ls="--")
    ax.set(xlabel="Distance r (cell side)", ylabel=r"$\hat K(r) - \pi r^2$", xlim=(0, R_GRID[-1]))
    fig.legend(handles=[Line2D([], [], marker="o", ls="-", color=COLOR[k], label=NAME[k])
                        for k in ("poisson", "bs")], loc="outside lower center", ncol=2)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"bs_compact.{ext}", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / "bs_compact.pdf")


def classifiers(rows):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler
    warnings.filterwarnings("ignore")
    c = 1 / (2 * 1e-2 * 800)                # L2 penalty 1e-2 |w|^2 on the mean loss of 800 rows
    models = {
        "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000)),
        "boosted trees": lambda: HistGradientBoostingClassifier(early_stopping=True, random_state=0),
        "mlp": lambda: make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(64, 64), early_stopping=True, max_iter=500, random_state=0)),
        "logistic, squares": lambda: make_pipeline(
            StandardScaler(), FunctionTransformer(lambda X: np.c_[X, X ** 2]), StandardScaler(),
            LogisticRegression(C=c, max_iter=5000))}
    y = np.r_[np.zeros(REPS), np.ones(REPS)].astype(int)
    report = {}
    print(f"{'summary':10s}" + "".join(f"{m:>20s}" for m in models))
    for key, _ in ARMS:
        X = np.vstack([rows["poisson"][key], rows["bs"][key]])
        report[key] = {m: float(np.mean([cross_val_score(make(), X, y, scoring="accuracy", cv=StratifiedKFold(
            5, shuffle=True, random_state=s)).mean() for s in FOLD_SEEDS])) for m, make in models.items()}
        print(f"{key:10s}" + "".join(f"{v:20.3f}" for v in report[key].values()), flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "classifiers.json").write_text(json.dumps(report, indent=1) + "\n")


def main():
    rows, kcurves = simulate()
    figure(rows, kcurves)
    classifiers(rows)


if __name__ == "__main__":
    main()
