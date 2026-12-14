"""Per-parameter CRPS skill against the true value of that parameter (additional result, not in
the paper).

Top row: temporal ETAS at 100,000 training catalogs (1,016 test catalogs): sb39, pbs and the exact
posterior (MCMC). Two lower rows: synthetic ETASI in the Southern California setting at 100,000
training catalogs (1,000 test catalogs): cells and pbs at d_h = 256. Skill is seed-averaged per
catalog. Test catalogs are binned into eight quantile bins of the true value; each point is the bin
mean at the bin's median true value, with a band of +-1.96 standard errors. Reads the fits of
temporal/run.sh and etasi/run.sh.

    python paper_skill_vs_theta.py      # writes output/pdf/skill_vs_theta.{pdf,png}
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".cache" / "matplotlib"))

import numpy as np                                                          # noqa: E402

BLUE, RED, GREY = "#4676A3", "#C0504D", "0.3"
N_BINS, LN10, SEC = 8, np.log(10.0), 86400.0
N_TRAIN = 100_000
ETASI_FITS = HERE / "etasi" / "results" / "california" / "fits"


def temporal():
    sys.path.insert(0, str(HERE / "temporal" / "src"))
    import paper_temporal as P
    theta = P.load("pbs", N_TRAIN)[0]["theta_test"]
    arms = [("sb39", P.skill("sb39", N_TRAIN), BLUE, "-"), ("pbs", P.skill("pbs", N_TRAIN), RED, "-"),
            ("exact", P.reference()[1], GREY, "--")]
    params = [(r"$\mu$", 0, 1, False), (r"$K$", 1, 1, False), (r"$\alpha$", 2, 1, False),
              (r"$c$", 3, 1, False), (r"$p$", 4, 1, False)]
    return theta, arms, params


def etasi():
    def skill(name):
        z = [np.load(ETASI_FITS / f"npe_{name}_n{N_TRAIN}_s{s}.npz") for s in (1, 2, 3)]
        return np.mean([x["crps_skill"] for x in z], 0), z[0]["theta_test"]
    cells, theta = skill("cells")
    pbs, theta_pbs = skill("pbs_D256")
    assert np.array_equal(theta, theta_pbs)
    # (label, column, scale to display units, log axis); b = beta / ln 10, delta t0 in seconds
    params = [(r"$\mu$", 0, 1, True), (r"$b$", 1, 1 / LN10, False), (r"$K$", 2, 1, True),
              (r"$\alpha$", 3, 1, False), (r"$p$", 4, 1, False), (r"$c$", 5, 1, True),
              (r"$d$", 6, 1, True), (r"$\gamma$", 7, 1, False), (r"$q$", 8, 1, False),
              (r"$\delta t_0$ (s)", 9, SEC, True)]
    return theta, [("cells", cells, BLUE, "-"), ("pbs (256)", pbs, RED, "-")], params


def panel(ax, x, arms, j, log):
    q = np.quantile(x, np.linspace(0, 1, N_BINS + 1))
    b = np.clip(np.searchsorted(q, x, side="right") - 1, 0, N_BINS - 1)
    xc = np.array([np.median(x[b == k]) for k in range(N_BINS)])
    for label, y, colour, ls in arms:
        m = np.array([y[b == k, j].mean() for k in range(N_BINS)])
        se = np.array([y[b == k, j].std(ddof=1) / np.sqrt((b == k).sum()) for k in range(N_BINS)])
        ax.plot(xc, m, marker="o", ms=3, lw=1.3, color=colour, ls=ls, label=label,
                mfc="white" if ls == "--" else colour)
        ax.fill_between(xc, m - 1.96 * se, m + 1.96 * se, color=colour, alpha=.15, lw=0)
    ax.axhline(0, color="0.6", lw=.6, zorder=0)
    if log:
        ax.set_xscale("log")


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(3, 5, figsize=(11, 7.2), layout="constrained")
    for (theta, arms, params), row, name in ((temporal(), axes[0], "temporal ETAS"),
                                             (etasi(), axes[1:].ravel(), "ETASI")):
        for ax, (label, j, scale, log) in zip(row, params):
            panel(ax, theta[:, j] * scale, arms, j, log)
            ax.set_xlabel(f"true {label}")
        row[0].set_ylabel(f"{name}: CRPS skill")
        row[0].legend(loc="lower left", fontsize=8)
    axes[2, 0].set_ylabel("ETASI: CRPS skill")
    dest = HERE / "output" / "pdf"
    dest.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(dest / f"skill_vs_theta.{ext}", dpi=200, bbox_inches="tight")
    print("wrote", dest / "skill_vs_theta.pdf")


if __name__ == "__main__":
    main()
