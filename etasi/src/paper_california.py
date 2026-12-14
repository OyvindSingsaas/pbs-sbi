"""Paper outputs for the Southern California catalog (pbs at d_h = 256 and cells, 100,000
training catalogs, three seeds pooled).

    table_posterior   tab:california: posterior median and 90% interval per parameter, with
                      the synthetic CRPS skill and coverage on the 1,000 test catalogs
    fig_ppc           posterior predictive check (ppc_california.py): 95% and 50% intervals of
                      seven statistics per arm, observed value as a horizontal line
    fig_outliers      additional result: the model without the fixed large events, simulated at pbs
                      posterior draws: events with m >= 7 and the share of events in the 30 days
                      after an m >= 6.5 event

Writes output/california_posterior_table.tex and output/pdf/california_{ppc,outliers}.{pdf,png}.

    python paper_california.py
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

import california as C

OUT = C.EXP.parent / "output"
SEEDS = (1, 2, 3)
ARMS = (("cells", "#4676A3", "s"), ("pbs", "#C0504D", "o"))
SIM = "#4676A3"
SHOW = ("mu", "beta", "K", "alpha", "p", "c", "d", "gamma", "q", "dt0")
TEX = {"mu": r"$\mu$ (day$^{-1}$)", "beta": r"$b$", "K": r"$K$", "alpha": r"$\alpha$",
       "p": r"$p$", "c": r"$c$ (days)", "d": r"$d$ (deg$^2$)", "gamma": r"$\gamma$", "q": r"$q$",
       "dt0": r"$\delta t_0$ (s)"}
PPC_STATS = ("n", "pairs60", "pairs3600", "b_ge4", "n_ge5", "d1day_med_km", "d1day_lt2km")
LOG_STATS = {"pairs60", "pairs3600"}
PPC_LABEL = {"n": "catalog\nsize", "pairs60": "pairs\nwithin 60 s", "pairs3600": "pairs\nwithin 1 h",
             "d1day_med_km": "median 1-day\npair dist. (km)", "d1day_lt2km": "1-day pairs\nwithin 2 km",
             "b_ge4": "$\\hat b$\n($m \\geq 4$)", "n_ge5": "events\n$m \\geq 5$"}
OUTLIER_SEED = 20261107


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "pdf.fonttype": 42})
    return plt


def save(fig, stem):
    (OUT / "pdf").mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / "pdf" / f"{stem}.{ext}", dpi=220, bbox_inches="tight")
    print("Wrote", OUT / "pdf" / f"{stem}.pdf")


def scale(p):
    return {"dt0": C.SEC, "beta": 1.0 / C.LN10}.get(p, 1.0)


def posterior(arm):
    return np.concatenate([np.load(C.fit_path(arm, s))["draws_observed"] for s in SEEDS])


def fmt(v, p):
    v = v * scale(p)
    if p in ("c", "d"):
        s = f"{v:.2g}"
        return s.replace("e-0", r"\times10^{-") + "}" if "e-0" in s else s
    return f"{v:.3g}"


def table_posterior():
    D = {a: posterior(a) for a, *_ in ARMS}
    rows = []
    for p in SHOW:
        j = C.PARAM_NAMES.index(p)
        cells = []
        for arm, *_ in ARMS:
            lo, me, hi = np.quantile(D[arm][:, j], [.05, .5, .95])
            cells.append(f"${fmt(me, p)}$ {{\\scriptsize $[{fmt(lo, p)}, {fmt(hi, p)}]$}}")
        rows.append(f"  {TEX[p]} & " + " & ".join(cells) + " \\\\")
    sk = {a: np.mean([np.load(C.fit_path(a, s))["crps_skill"] for s in SEEDS], 0).mean()
          for a, *_ in ARMS}
    cov = {a: np.mean([np.load(C.fit_path(a, s))["covered90"].mean() for s in SEEDS])
           for a, *_ in ARMS}
    tex = ("\\begin{table}[htbp]\n \\centering\n \\small\n \\begin{tabular}{lcc}\n  \\toprule\n"
           "  Parameter & \\arm{cells} & \\arm{pbs} \\\\\n  \\midrule\n" + "\n".join(rows) +
           "\n  \\midrule\n"
           f"  synthetic CRPS skill & ${sk['cells']:.3f}$ & ${sk['pbs']:.3f}$ \\\\\n"
           f"  synthetic 90\\% coverage & ${cov['cells']:.3f}$ & ${cov['pbs']:.3f}$ \\\\\n"
           "  \\bottomrule\n \\end{tabular}\n"
           " \\caption{Southern California, $m \\ge 3.0$, 1981--2023: posterior median and 90\\%\n"
           " interval (three training seeds pooled). The last two rows are the synthetic CRPS skill\n"
           " and 90\\% coverage on $1{,}000$ test catalogs ($100{,}000$ training catalogs).}\n"
           " \\label{tab:california}\n\\end{table}\n")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "california_posterior_table.tex"
    path.write_text(tex)
    print("Wrote", path)


def fig_ppc():
    plt = style()
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter
    P = {}
    for arm, *_ in ARMS:
        z = np.load(C.RES / f"ppc_{arm}.npz")
        P[arm] = (z["S"], z["observed"], [str(n) for n in z["names"]])
    names = P["pbs"][2]
    fig, axes = plt.subplots(1, len(PPC_STATS), figsize=(7.0, 2.1), layout="constrained")
    for ax, nm in zip(axes, PPC_STATS):
        j = names.index(nm)
        vals = {a: P[a][0][:, j][np.isfinite(P[a][0][:, j])] for a, *_ in ARMS}
        obs = P["pbs"][1][j]
        for x, (arm, col, mk) in enumerate(ARMS):
            q = np.quantile(vals[arm], [.025, .25, .5, .75, .975])
            ax.plot([x, x], [q[0], q[4]], color=col, lw=1.2)
            ax.plot([x, x], [q[1], q[3]], color=col, lw=4.0)
            ax.plot(x, q[2], marker=mk, ms=5, color=col, mec="white", mew=1.0, zorder=3)
        ax.axhline(obs, color="k", lw=1.2)
        lo_all = min(min(v.min() for v in vals.values()), obs)
        hi_all = max(max(v.max() for v in vals.values()), obs)
        if nm in LOG_STATS and lo_all > 0:
            ax.set_yscale("log")
            ticks = [t for t in (10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000)
                     if lo_all <= t <= hi_all]
            ax.set_yticks(ticks, [f"{t // 1000}k" if t >= 1000 else str(t) for t in ticks])
            ax.yaxis.set_minor_formatter(NullFormatter())
        elif nm in LOG_STATS:
            ax.set_yscale("symlog", linthresh=1)
            hi = hi_all * 1.3
            ax.set_ylim(0, hi)
            ticks = [0] + [10 ** e for e in range(0, int(np.log10(hi)) + 1)]
            ax.set_yticks(ticks, [str(int(t)) if t < 1000 else f"$10^{int(np.log10(t))}$" for t in ticks])
            ax.minorticks_off()
        else:
            ax.yaxis.set_major_locator(MaxNLocator(4))
        if nm == "n":
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k"))
        ax.set_xticks([]); ax.set_xlim(-0.6, len(ARMS) - 0.4)
        ax.spines["bottom"].set_visible(False)
        ax.set_xlabel(PPC_LABEL[nm], fontsize=7.5, labelpad=2)
        ax.tick_params(labelsize=7)
    fig.get_layout_engine().set(w_pad=0.04)
    handles = [Line2D([], [], color=c, marker=m, lw=1.2, label=a) for a, c, m in ARMS]
    handles.append(Line2D([], [], color="k", lw=1.2, label="observed catalog"))
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), fontsize=7.5)
    save(fig, "california_ppc")


def outlier_stats(t, m):
    w = np.zeros(len(t), bool)
    for tb in t[m >= C.COND_MC]:
        w |= (t >= tb) & (t < tb + 30.0)
    return int((m >= 7.0).sum()), float(w.mean())


def _outlier_row(args):
    th, r = args
    cat = C.simulate(th, np.random.default_rng([OUTLIER_SEED, r]), conditioned=False)
    return outlier_stats(cat.t, cat.m) if cat.status != "runaway" else (np.nan, np.nan)


def fig_outliers(n, workers):
    """The model without the fixed large events at n pbs posterior draws (no size window)."""
    cache = C.RES / f"outliers_post_{n}.npz"
    if cache.exists():
        S = np.load(cache)["S"]
    else:
        D = posterior("pbs")
        idx = np.random.default_rng(OUTLIER_SEED).choice(len(D), n, replace=False)
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            S = np.array(list(pool.map(_outlier_row, [(D[i].astype(float), k) for k, i in
                                                      enumerate(idx)], chunksize=16)))
        np.savez(cache, S=S, draws=D[idx])
    S = S[np.isfinite(S).all(1)]
    obs = C.observed()
    o7, oshare = outlier_stats(obs.t, obs.m)
    n7, share = S[:, 0], S[:, 1]
    b_aki = 1.0 / (C.LN10 * (obs.m - C.M0).mean())
    print(f"outliers: observed m>=7 {o7}, share {oshare:.3f}; P(count >= {o7}) {(n7 >= o7).mean():.4f}, "
          f"P(share >= obs) {(share >= oshare).mean():.4f}")
    plt = style()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig, ax = plt.subplots(1, 3, figsize=(9.0, 2.9), layout="constrained")
    m = np.sort(obs.m)[::-1]
    grid = np.arange(3.0, 7.41, 0.05)
    N = np.array([(obs.m >= g).sum() for g in grid])
    ax[0].semilogy(grid, np.maximum(N, 0.5), color="k", lw=1.4, drawstyle="steps-post")
    ax[0].semilogy(grid, len(obs.m) * 10.0 ** (-b_aki * (grid - C.M0)), color=SIM, lw=1.4, ls="--")
    ax[0].plot(m[m >= 7.0], np.arange(1, (m >= 7.0).sum() + 1), "o", ms=5, color="k")
    ax[0].set_xlabel("magnitude $m$"); ax[0].set_ylabel(r"events with magnitude $\geq m$")
    ax[0].set_ylim(0.3, 2e4)
    kmax = max(o7 + 2, int(np.quantile(n7, .995)))
    k = np.arange(0, kmax + 1)
    ax[1].bar(k, [(np.minimum(n7, kmax) == v).mean() for v in k], width=0.8, color=SIM)
    ax[1].axvline(o7, color="k", lw=1.4)
    ax[1].set_xticks(k[::2] if kmax > 10 else k); ax[1].set_xlabel(r"events with $m \geq 7$")
    ax[1].set_ylabel("fraction of simulations")
    top = max(np.quantile(share, .995), oshare) * 1.2
    ax[2].hist(np.minimum(share, top), bins=np.linspace(0, top, 40), color=SIM,
               weights=np.full(len(share), 1 / len(share)))
    ax[2].set_xlim(0, top)
    ax[2].axvline(oshare, color="k", lw=1.4)
    ax[2].set_xlabel("share of events within 30 days\n" + r"after an $m \geq 6.5$ event")
    ax[2].set_ylabel("fraction of simulations")
    fig.legend(handles=[Line2D([], [], color="k", lw=1.4, label="observed catalog"),
                        Line2D([], [], color=SIM, lw=1.4, ls="--",
                               label=f"Gutenberg\u2013Richter, $b = {b_aki:.2f}$ (Aki\u2013Utsu)"),
                        Patch(color=SIM, label="simulations at pbs posterior draws, without the fixed large events")],
               loc="outside lower center", ncol=3)
    save(fig, "california_outliers")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outliers-n", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    table_posterior()
    fig_ppc()
    fig_outliers(a.outliers_n, a.workers)
