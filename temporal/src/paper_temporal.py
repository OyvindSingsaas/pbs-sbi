"""Tables, figures and quoted numbers of the temporal ETAS study (read-only).

    python paper_temporal.py
Writes, under output/:
    temporal_table.tex          Table (tab:sbetas): 100,000 training catalogs, 1,016 test catalogs
    temporal_mse_table.tex      Additional table: MSE skill of the posterior mean
    pdf/temporal_curve.*        Figure (a): mean CRPS skill against training size, with MCMC reference
    pdf/temporal_dim.*          Figure (b): mean CRPS skill against d_h, one line per training size
    pdf/temporal_curve_exp.*    Additional figure: bump vs exponential magnitude channels
and prints the paired differences quoted in the text and, as additional results not in the
paper, an exploration of the large-catalog gap (exploration()).

Skill is averaged over the three training seeds per test catalog; intervals are 95% bootstrap
intervals over test catalogs (paired where arms are compared). The CRPS skill of the MCMC
reference uses the prior denominator of each seed, as the arms do.
"""
from __future__ import annotations

import json

import numpy as np

from catalogs import FITS, OUT, RES, SEEDS
from fit_temporal import DIMS, fit_path
from model import PARAM_NAMES, SBETASConfig, sample_prior

N_BOOT, BOOT_SEED = 10_000, 20261002
BLUE, RED, PURPLE = "#4676A3", "#C0504D", "#7E5A9B"
SIZES = (2000, 5000, 10000, 20000, 49000, 100000)
N_TABLE = 100_000
ARMS = {"sb39": "sb39", "pbs": "pbs", "pbs_learned": "pbs, learned $\\psi$", "gru": "recurrent encoder"}


def boot(x):
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(x), (N_BOOT, len(x)))
    return np.quantile(x[idx].mean(1), [.025, .975], axis=0)


def load(arm, n):
    """Seed list of fit files, or None if any is missing."""
    paths = [fit_path(arm, n, s) for s in SEEDS]
    return [np.load(p) for p in paths] if all(p.exists() for p in paths) else None


def skill(arm, n):
    """(catalog, parameter) CRPS skill averaged over seeds."""
    return np.mean([z["crps_skill"] for z in load(arm, n)], 0)


def reference():
    """MCMC draws and its (catalog, parameter) CRPS skill with each seed's prior denominator."""
    from npe import crps
    z = np.load(RES / "mcmc_reference.npz")
    pbs = load("pbs", N_TABLE)
    truth = pbs[0]["theta_test"]
    np.testing.assert_allclose(z["theta_test"], truth, rtol=1e-6)
    c = crps(z["draws"].astype(np.float64), truth)
    return z["draws"], np.mean([1 - c / p["crps_normalizer"] for p in pbs], 0)


def prior_width90():
    th = sample_prior(200_000, np.random.default_rng(7), SBETASConfig())
    lo, hi = np.quantile(th, [.05, .95], axis=0)
    return hi - lo


def minutes(arm, n):
    m = [json.loads(fit_path(arm, n, s).with_suffix(".json").read_text())["train_seconds"] / 60 for s in SEEDS]
    return f"{min(m):.0f}--{max(m):.0f} min"


def table():
    pw = prior_width90()
    draws_ref, ref = reference()
    truth = load("pbs", N_TABLE)[0]["theta_test"]
    rows, means = [], {}
    for arm, label in (*ARMS.items(), ("mcmc", "MCMC reference")):
        if arm == "mcmc":
            S = ref
            lo, hi = np.quantile(draws_ref, (.05, .95), axis=1)
            cov, wid, time_ = ((lo <= truth) & (truth <= hi)).mean(), ((hi - lo).mean(0) / pw).mean(), ""
        else:
            fits = load(arm, N_TABLE)
            S = skill(arm, N_TABLE)
            cov = np.mean([z["covered90"].mean() for z in fits])
            wid = np.mean([(z["width90"].mean(0) / pw).mean() for z in fits])
            time_ = minutes(arm, N_TABLE)
        means[arm] = S.mean(1)
        lo, hi = boot(S.mean(1))
        label = {"pbs": "\\arm{pbs}", "sb39": "\\arm{sb39}", "pbs_learned": "\\arm{pbs}, learned $\\psi$",
                 "gru": "Recurrent encoder"}.get(arm, label)
        rows.append(f"  {label} & " + " & ".join(f"{v:.2f}" for v in S.mean(0))
                    + f" & {S.mean():.3f} & {100 * cov:.0f} & {wid:.2f} & {time_} \\\\\n"
                    + "  " + " & " * 6 + f"{{\\scriptsize[{lo:.3f}, {hi:.3f}]}} & & & \\\\")
    rows.insert(-1, "  \\midrule")
    tex = ("\\begin{tabular}{lccccccccl}\n  \\toprule\n"
           "  & \\multicolumn{6}{c}{CRPS skill} & & & \\\\\n  \\cmidrule(lr){2-7}\n"
           "  Summary & $\\mu$ & $K$ & $\\alpha$ & $c$ & $p$ & Mean & Cov.\\ (\\%) & Width & Training \\\\\n"
           "  \\midrule\n" + "\n".join(rows) + "\n  \\bottomrule\n\\end{tabular}\n")
    (OUT / "temporal_table.tex").write_text(tex)
    print("Wrote", OUT / "temporal_table.tex")
    print(f"paired differences, {N_TABLE:,} training catalogs:")
    for a, b in (("pbs", "sb39"), ("pbs_learned", "pbs"), ("gru", "pbs_learned"), ("mcmc", "gru")):
        d = means[a] - means[b]
        lo, hi = boot(d)
        print(f"  {a} - {b}: {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
    gap = (means["pbs"].mean() - means["sb39"].mean()) / (means["mcmc"].mean() - means["sb39"].mean())
    print(f"  pbs closes {gap:.0%} of the sb39 -> MCMC gap")
    d = skill("pbs", N_TABLE).mean(0) - skill("sb39", N_TABLE).mean(0)
    print("  pbs - sb39 by parameter: " + ", ".join(f"{p} {v:+.2f}" for p, v in zip(PARAM_NAMES, d)))


def mse_table():
    """1 - MSE / Var_prior of the posterior mean, natural scale; Var_prior from the reference prior
    draws of the first seed."""
    draws_ref, _ = reference()
    first = load("pbs", N_TABLE)[0]
    truth, pv = first["theta_test"], first["prior_draws"].var(0)
    arms = {"sb39": "\\arm{sb39}", "pbs": "\\arm{pbs}", "pbs_exp": "\\arm{pbs}, exponential magnitude channels",
            "pbs_learned": "\\arm{pbs}, learned $\\psi$", "gru": "Recurrent encoder"}
    S = {a: np.mean([1 - (z["draws"].mean(1) - truth) ** 2 / pv for z in load(a, N_TABLE)], 0) for a in arms}
    S["mcmc"] = 1 - (draws_ref.mean(1) - truth) ** 2 / pv
    arms["mcmc"] = "MCMC reference"
    rows = [f"{arms[a]:43s}& " + " & ".join(f"{v:.2f}" for v in S[a].mean(0)) + f" & {S[a].mean():.3f} \\\\"
            for a in arms]
    rows.insert(-1, "\\midrule")
    tex = ("\\begin{tabular}{lcccccc}\n\\toprule\n"
           "Summary & $\\mu$ & $K$ & $\\alpha$ & $c$ & $p$ & Mean \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    (OUT / "temporal_mse_table.tex").write_text(tex)
    print("Wrote", OUT / "temporal_mse_table.tex", "| paired differences in mean MSE skill:")
    for a, b in (("pbs", "sb39"), ("pbs_exp", "pbs"), ("pbs_learned", "pbs"), ("gru", "pbs_learned"), ("mcmc", "gru")):
        d = S[a].mean(1) - S[b].mean(1)
        lo, hi = boot(d)
        print(f"  {a} - {b}: {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "pdf.fonttype": 42})
    return plt


def save(fig, stem):
    dest = OUT / "pdf"
    dest.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(dest / f"{stem}.{ext}", dpi=220, bbox_inches="tight")
    print("Wrote", dest / f"{stem}.pdf")


def size_label(n):
    return "50k" if n == 49000 else f"{n / 1000:g}k"     # 49,000 kept catalogs of the first 50,000


def figure_curve():
    plt = style()
    fig, ax = plt.subplots(figsize=(4.6, 3.4), layout="constrained")
    style_ = {"pbs_learned": dict(color=RED, ls="--", mfc="white"), "gru": dict(color=PURPLE)}
    for (arm, label), colour in zip(ARMS.items(), (BLUE, RED, RED, PURPLE)):
        per = [skill(arm, n).mean(1) for n in SIZES]
        m = np.array([r.mean() for r in per])
        ci = np.array([boot(r) for r in per])
        kw = dict(color=colour) | style_.get(arm, {})
        ax.plot(SIZES, m, marker="o", ms=4, lw=1.5, label=label, **kw)
        ax.fill_between(SIZES, ci[:, 0], ci[:, 1], color=kw["color"], alpha=.12 if arm in style_ else .18, lw=0)
        print(f"  {label:20s} " + " ".join(f"{v:.3f}" for v in m))
    ax.set_xscale("log")
    ax.set_xticks(SIZES, [size_label(n) for n in SIZES])
    ax.minorticks_off()
    ax.set_xlabel("training simulations")
    ax.set_ylabel("mean CRPS skill")
    ref = reference()[1].mean(1)
    lo, hi = boot(ref)
    ax.axhline(ref.mean(), color="0.25", lw=1.4, ls="--")
    ax.axhspan(lo, hi, color="0.25", alpha=.12, lw=0)
    ax.text(SIZES[0], ref.mean() + .004, "MCMC reference", color="0.25", fontsize=9, va="bottom")
    ax.legend(loc="lower right")
    save(fig, "temporal_curve")
    print(f"  MCMC reference {ref.mean():.3f} [{lo:.3f}, {hi:.3f}]")


def figure_dim(sizes=(2000, 5000, 10000, 20000, 49000)):
    plt = style()
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(4.6, 3.4), layout="constrained")
    shades = plt.get_cmap("Reds")(np.linspace(.35, .95, len(sizes)))
    dodge = 2 ** (np.linspace(-1, 1, len(sizes)) * .08)                     # small x offsets
    for n, c, f in zip(sizes, shades, dodge):
        S = [skill(f"pbs_D{d}", n).mean(1) for d in DIMS]
        m = np.array([x.mean() for x in S])
        err = np.abs(np.array([boot(x) for x in S]) - m[:, None]).T
        ax.errorbar(np.array(DIMS) * f, m, yerr=err, marker="o", ms=3.5, lw=1.4, capsize=2,
                    elinewidth=.9, color=c, label=size_label(n))
        sb = skill("sb39", n).mean()
        ax.axhline(sb, color=c, lw=.9, ls=":")
        print(f"  n = {n:6d}: " + "  ".join(f"{d}:{v:.3f}" for d, v in zip(DIMS, m)) + f"  | sb39 {sb:.3f}")
    ref = reference()[1].mean(1)
    lo, hi = boot(ref)
    ax.axhline(ref.mean(), color="0.25", lw=1.4, ls="--")
    ax.axhspan(lo, hi, color="0.25", alpha=.12, lw=0)
    ax.text(DIMS[0], ref.mean() + .004, "MCMC reference", color="0.25", fontsize=9, va="bottom")
    ax.set_xscale("log", base=2)
    ax.set_xticks(DIMS, [str(d) for d in DIMS])
    ax.minorticks_off()
    ax.set_xlabel("number of random Fourier features $d_h$")
    ax.set_ylabel("mean CRPS skill (pbs)")
    h, l = ax.get_legend_handles_labels()
    h, l = h[::-1] + [Line2D([], [], color="0.4", lw=.9, ls=":")], l[::-1] + ["sb39"]
    ax.legend(h, l, loc="upper left", bbox_to_anchor=(1.0, 1.0), title="training", fontsize=9, title_fontsize=9)
    save(fig, "temporal_dim")


def figure_exp():
    plt = style()
    sizes = (2000, 5000, 10000, 20000, 30000, 49000, 100000)
    fig, ax = plt.subplots(figsize=(5.6, 3.6), layout="constrained")
    for arm, label, colour, ls in (("sb39", "sb39", BLUE, "-"),
                                   ("pbs", "pbs, bump magnitude channels", RED, "--"),
                                   ("pbs_exp", "pbs, exponential magnitude channels", RED, "-")):
        n = [k for k in sizes if load(arm, k) is not None]
        per = [skill(arm, k).mean(1) for k in n]
        m = np.array([p.mean() for p in per])
        ci = np.array([boot(p) for p in per])
        ax.plot(n, m, marker="o", ms=4, lw=1.5, color=colour, ls=ls, label=label)
        ax.fill_between(n, ci[:, 0], ci[:, 1], color=colour, alpha=.15, lw=0)
        print(f"  {label:38s} " + "  ".join(f"{k // 1000}k {v:.3f}" for k, v in zip(n, m)))
    ref = reference()[1].mean(1)
    lo, hi = boot(ref)
    ax.axhline(ref.mean(), color="0.25", lw=1.4, ls=":", label="exact posterior")
    ax.axhspan(lo, hi, color="0.25", alpha=.10, lw=0)
    ax.set_xscale("log")
    ax.set_xticks(sizes, [f"{n // 1000}k" for n in sizes])
    ax.minorticks_off()
    ax.set_xlabel("training simulations")
    ax.set_ylabel("mean CRPS skill")
    ax.legend(loc="lower right", fontsize=8.5)
    save(fig, "temporal_curve_exp")


def exploration():
    """Additional results (not in the paper) on where pbs falls behind the exact posterior."""
    ref = reference()[1]
    z = np.load(RES / "mcmc_reference.npz")
    n, alpha = z["n_events"], z["theta_test"][:, PARAM_NAMES.index("alpha")]
    print("\nAdditional: large catalogs with a large productivity exponent")
    m = (alpha >= 1) & (n > 940)
    print(f"  alpha >= 1, n > 940 ({m.sum()} catalogs), 20k: pbs {skill('pbs', 20000)[m].mean():.3f}, "
          f"exact posterior {ref[m].mean():.3f}")

    print("Additional: magnitude centers extended to 4.5 (pbs_m7), 20k, skill change against pbs")
    for d, base, ext in ((128, "pbs", "pbs_m7"), (256, "pbs_D256", "pbs_m7_D256"),
                         (512, "pbs_D512", "pbs_m7_D512")):
        if load(ext, 20000) is None:
            continue
        diff = skill(ext, 20000) - skill(base, 20000)
        print(f"  d_h {d:3d}: mean {diff.mean():+.3f}  " +
              "  ".join(f"{p} {v:+.3f}" for p, v in zip(PARAM_NAMES, diff.mean(0))))

    if load("pbs_split", 49000) is not None:
        diff = (skill("pbs_split", 49000) - skill("pbs", 49000)).mean(1)
        lo, hi = boot(diff)
        print(f"Additional: separate estimators by catalog size, 49k: {skill('pbs_split', 49000).mean():.3f} "
              f"vs one estimator {skill('pbs', 49000).mean():.3f}, paired {diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")

    print("Additional: exponential magnitude channels, 49k")
    r, s0 = ref.mean(), skill("sb39", 49000).mean()
    for arm in ("pbs", "pbs_exp"):
        print(f"  {arm:8s} share of the sb39-to-exact gap closed {(skill(arm, 49000).mean() - s0) / (r - s0):.1%}")
    large = n >= np.quantile(n, .8)
    for name, m in (("alpha >= 1.2", large & (alpha >= 1.2)), ("alpha < 1.2", large & (alpha < 1.2))):
        gaps = [ref[m].mean() - skill(arm, 49000)[m].mean() for arm in ("pbs", "pbs_exp")]
        print(f"  largest fifth of catalogs, {name} ({m.sum()}): gap to exact {gaps[0]:.3f} -> {gaps[1]:.3f}")


if __name__ == "__main__":
    assert FITS.exists(), "no fits; run run.sh first"
    table()
    mse_table()
    figure_curve()
    figure_dim()
    figure_exp()
    exploration()
