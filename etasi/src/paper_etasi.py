"""Synthetic ETASI results in the Southern California setting (fit_california.py): the
training-size curve and the tables of Section 5.3.

Mean CRPS skill is averaged over three training seeds per test catalog (1,000 test catalogs);
intervals are 95% bootstrap intervals over test catalogs. mu, c, d and dt0 are scored on the log
scale; interval widths are relative to the 90% width of the prior reference sample on the same
scale.

Writes
    output/pdf/etasi_curve.{pdf,png}   skill against training size, cells and pbs at each d_h
    output/etasi_tables.tex            1. mean skill by training size and d_h;
                                       2. tab:etasi rows at 100,000 training catalogs;
                                       3. the paired differences quoted in the text.

    python paper_etasi.py
"""
from __future__ import annotations

import numpy as np

import california as C

OUT = C.EXP.parent / "output"
SEEDS, SIZES, DIMS, N_REF = (1, 2, 3), (10000, 20000, 50000, 100000), (64, 128, 256, 512), 5000
BLUE = "#4676A3"
N_BOOT, BOOT_SEED = 10_000, 20261002


def boot(x):
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(x), (N_BOOT, len(x)))
    return np.quantile(x[idx].mean(1), [.025, .975], axis=0)


def per(arm, n, key, dim=256):
    """Seed-averaged per-catalog, per-parameter score (1000, 10)."""
    return np.mean([np.load(C.fit_path(arm, s, n, dim))[key] for s in SEEDS], 0)


def prior_width():
    """90% width of the prior reference sample (rows 0..49,999, rng(seed + 555)), seed-averaged."""
    th = np.load(C.RES / "bank_cal_train.npz")["theta"][:50_000].astype(float)
    out = []
    for s in SEEDS:
        ref = th[np.random.default_rng(s + 555).choice(len(th), N_REF, replace=False)]
        ref[:, list(C.LOG_COLS)] = np.log(ref[:, list(C.LOG_COLS)])
        lo, hi = np.quantile(ref, [.05, .95], axis=0)
        out.append(hi - lo)
    return np.mean(out, 0)


def tables():
    L = ["% 1. mean CRPS skill by training size and RFF width",
         r"   Training & \arm{cells} & " + " & ".join(map(str, DIMS)) + r" \\", r"   \midrule"]
    for n in SIZES:
        v = [per("cells", n, "crps_skill").mean()] + [per("pbs", n, "crps_skill", d).mean() for d in DIMS]
        L.append(f"   {n // 1000}k & " + " & ".join(f"{x:.2f}" for x in v) + r" \\")
    n, pw = 100000, prior_width()
    A = {a: {k: per(a, n, k) for k in ("crps_skill", "covered90", "width90")} for a in ("cells", "pbs")}
    for a in A:
        A[a]["rel"] = A[a]["width90"] / pw
    L += ["", "% 2. tab:etasi rows (per-parameter skill, mean, coverage %, relative width; "
              "95% intervals below)"]
    for a, lab in (("cells", r"\arm{cells}"), ("pbs", r"\arm{pbs}  ")):
        sk = A[a]["crps_skill"]
        L.append(f"  {lab} & " + " & ".join(f"{sk[:, j].mean():.2f}" for j in range(len(C.PARAM_NAMES)))
                 + f" & {sk.mean():.2f} & {100 * A[a]['covered90'].mean():.0f} & {A[a]['rel'].mean():.2f} \\\\")
        b = [boot(sk.mean(1)), 100 * boot(A[a]["covered90"].mean(1)), boot(A[a]["rel"].mean(1))]
        L.append("              " + "&      " * (len(C.PARAM_NAMES) + 1) + " & ".join(
            "{\\scriptsize[" + f.format(lo) + ", " + f.format(hi) + "]}"
            for (lo, hi), f in zip(b, ("{:.2f}", "{:.0f}", "{:.2f}"))) + " \\\\")
    L += ["", "% 3. paired differences in mean CRPS skill"]
    for d in (128, 256):
        for n in SIZES:
            g = (per("pbs", n, "crps_skill", d) - per("cells", n, "crps_skill")).mean(1)
            lo, hi = boot(g)
            L.append(f"%  pbs (d_h = {d}) minus cells, {n // 1000}k: {g.mean():.3f} [{lo:.3f}, {hi:.3f}]")
    for n in (10000, 100000):
        g = (per("pbs", n, "crps_skill", 512) - per("pbs", n, "crps_skill", 256)).mean(1)
        lo, hi = boot(g)
        L.append(f"%  d_h 512 minus 256, {n // 1000}k: {g.mean():.3f} [{lo:.3f}, {hi:.3f}]")
    cov = [per("cells", n, "covered90").mean() for n in SIZES] + \
          [per("pbs", n, "covered90", d).mean() for n in SIZES for d in DIMS]
    L.append(f"%  coverage over sizes and arms: {100 * min(cov):.0f}-{100 * max(cov):.0f}%")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "etasi_tables.tex"
    path.write_text("\n".join(L) + "\n")
    print("\n".join(L)); print("Wrote", path)


def curve():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "pdf.fonttype": 42})
    reds = plt.get_cmap("Reds")(np.linspace(.35, .95, len(DIMS)))
    arms = [("cells", 256, "cells", BLUE)] + [("pbs", d, f"pbs ($d_h={d}$)", c) for d, c in zip(DIMS, reds)]
    fig, ax = plt.subplots(figsize=(4.6, 3.4), layout="constrained")
    for arm, dim, label, colour in arms[::-1]:
        rows = [per(arm, n, "crps_skill", dim).mean(1) for n in SIZES]
        m, ci = np.array([r.mean() for r in rows]), np.array([boot(r) for r in rows])
        ax.plot(SIZES, m, marker="o", ms=4, lw=1.5, color=colour, label=label)
        ax.fill_between(SIZES, ci[:, 0], ci[:, 1], color=colour, alpha=.18, lw=0)
    ax.set_xscale("log")
    ax.set_xticks(SIZES, [f"{n // 1000}k" for n in SIZES])
    ax.minorticks_off()
    ax.set_xlabel("training simulations"); ax.set_ylabel("mean CRPS skill")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    (OUT / "pdf").mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / "pdf" / f"etasi_curve.{ext}", dpi=220, bbox_inches="tight")
    print("Wrote", OUT / "pdf" / "etasi_curve.pdf")


if __name__ == "__main__":
    tables()
    curve()
