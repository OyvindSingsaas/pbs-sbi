"""ETASI model for the Southern California catalog: prior, background density and simulator.

theta = (mu, beta, K, alpha, p, c, d, gamma, q, dt0). The prior is uniform (or log-uniform) in the
sampling coordinates, where K is replaced by the branching ratio n*. Magnitudes are
Gutenberg-Richter with rate beta; triggering is Omori in time and a power law in distance, with
a magnitude-dependent spatial scale d exp(gamma (m - m0)). Detection after an earlier event is
p_det = Phi((m - m_th) / sigma), sigma = 0.3, where m_th is the largest magnitude of an earlier
event within dt0 and dr0 = 0.45 deg (planar degrees); an event with no such predecessor is
always detected.

Three choices specific to the real catalog:

    background  u(s) is a Gaussian kernel density of the declustered background events with
                2.5 <= m < 3.0 (events that are not included in model fit), truncated to the region and
                mixed with a 2% uniform floor. Bandwidth by leave-one-out likelihood. Held
                fixed as a plug-in; background epicentres are sampled from the same mixture.
    conditioning  the six observed M >= 6.5 events are fixed parents at their observed times,
                epicentres and magnitudes; all other magnitudes are GR truncated below 6.5.
    size window   simulations are kept only if the catalog has 0.6-1.4 x the observed 11,899
                events (build_california.accepted).

A 5-year burn-in precedes the 42.67-year target window. Offspring outside the region are not
generated. The background rate mu is per day over the region.

    python california.py background      # builds results/california/background.npz
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numba as nb
import numpy as np

EXP = Path(__file__).resolve().parents[1]
EXT = EXP / "external" / "sbi_etas"                 # clone of PolyzoisB/SBI-ETAS (see README)
CATALOGUE = EXT / "datasets" / "sc_1981_31_8_2023_all_conv.txt"
RES = EXP / "results" / "california"
BACKGROUND = RES / "background.npz"
FITS = RES / "fits"

LON = (-121.0, -114.0)
LAT = (32.0, 37.0)
YEAR = 365.25
SEC = 86400.0
T_BURN = 5.0 * YEAR
T_TARGET = 42.67 * YEAR
T_TOTAL = T_BURN + T_TARGET
M0 = 3.0
M_MAX = 7.5                   # GR truncation used for n* <-> K
COND_MC = 6.5                 # observed events at or above this are fixed parents
SIGMA_DET = 0.3
DR0 = 0.45                    # degrees
N_OBS = 11_899
N_WINDOW = (int(N_OBS * 0.6), int(N_OBS * 1.4))
ABORT_GENERATED = 4 * N_WINDOW[1]
LN10 = math.log(10.0)

PARAM_NAMES = ("mu", "beta", "K", "alpha", "p", "c", "d", "gamma", "q", "dt0")
SAMPLING_NAMES = ("mu", "beta", "nstar", "alpha", "p", "c", "d", "gamma", "q", "dt0")
PRIOR = {
    "mu":    (0.03, 1.0, "log"),                      # per day over the region
    "beta":  (0.8 * LN10, 1.3 * LN10, "linear"),      # b in [0.8, 1.3]
    "nstar": (0.25, 0.95, "linear"),
    "alpha": (1.40, 2.80, "linear"),
    "p":     (1.02, 1.30, "linear"),
    "c":     (1e-5, 0.20, "log"),                     # days
    "d":     (1e-7, 5e-4, "log"),                     # deg^2
    "gamma": (0.50, 2.60, "linear"),
    "q":     (1.25, 2.60, "linear"),
    "dt0":   (1.0 / SEC, 3600.0 / SEC, "log"),        # days; 1 s to 1 h
}
_K_AT, _NSTAR_AT = PARAM_NAMES.index("K"), SAMPLING_NAMES.index("nstar")
# Columns of theta with a log-uniform prior: scored on the log scale (npe.score log_cols).
LOG_COLS = tuple(PARAM_NAMES.index(k) for k in PARAM_NAMES if k != "K" and PRIOR[k][2] == "log")


def fit_path(arm, seed, n_train=100_000, dim=256):
    """Fit file of fit_california.py: arm 'pbs' (at width dim) or 'cells'."""
    name = f"pbs_D{dim}" if arm == "pbs" else arm
    return FITS / f"npe_{name}_n{n_train}_s{seed}.npz"


# ---------------------------------------------------------------- prior


def _productivity_factor(beta, alpha):
    """n* / K under the GR mark law truncated to [M0, M_MAX]."""
    D = M_MAX - M0
    beta, gap = np.asarray(beta, float), np.asarray(beta, float) - np.asarray(alpha, float)
    ratio = np.where(np.abs(gap) < 1e-9, D, -np.expm1(-gap * D) / gap)
    return beta / -np.expm1(-beta * D) * ratio


def k_from_nstar(nstar, beta, alpha):
    return np.asarray(nstar, float) / _productivity_factor(beta, alpha)


def nstar_from_k(K, beta, alpha):
    return np.asarray(K, float) * _productivity_factor(beta, alpha)


def theta_from_sampling(z):
    out = np.atleast_2d(np.asarray(z, float)).copy()
    out[:, _K_AT] = k_from_nstar(out[:, _NSTAR_AT], out[:, 1], out[:, 3])
    return out


def sampling_from_theta(theta):
    out = np.atleast_2d(np.asarray(theta, float)).copy()
    out[:, _NSTAR_AT] = nstar_from_k(out[:, _K_AT], out[:, 1], out[:, 3])
    return out


def _bounds():
    lo = np.array([PRIOR[k][0] for k in SAMPLING_NAMES])
    hi = np.array([PRIOR[k][1] for k in SAMPLING_NAMES])
    islog = np.array([PRIOR[k][2] == "log" for k in SAMPLING_NAMES])
    return lo, hi, islog


def unit_from_theta(theta):
    """Natural parameters -> the prior's unit cube (in the sampling coordinates)."""
    lo, hi, islog = _bounds()
    z = sampling_from_theta(theta)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(islog, (np.log(z) - np.log(lo)) / (np.log(hi) - np.log(lo)),
                        (z - lo) / (hi - lo))


def theta_from_unit(u):
    lo, hi, islog = _bounds()
    u = np.atleast_2d(np.asarray(u, float))
    z = np.where(islog, np.exp(np.log(lo) * (1 - u) + np.log(hi) * u), lo + u * (hi - lo))
    return theta_from_sampling(z)


def sample_prior(n, rng):
    """Independent uniforms on the unit cube; no rejection (n* < 0.95 by construction)."""
    return theta_from_unit(rng.random((n, len(SAMPLING_NAMES))))


# ---------------------------------------------------------------- background density


AREA = (LON[1] - LON[0]) * (LAT[1] - LAT[0])
FLOOR = 0.02


@dataclass(frozen=True)
class Background:
    """Gaussian kernel density of the declustered background epicentres, truncated to the region,
    over a uniform floor.

    k(x) = sum_k phi_h(x - c_k) / sum_k P_k for x in the region, where P_k is the mass of kernel k
    inside the region, and u(x) = (1 - floor) k(x) + floor / |region|. Sampling: with probability
    floor a uniform point, otherwise a uniform centre plus N(0, h^2 I), redrawn if outside.
    """
    centres: np.ndarray      # (n, 2) lon, lat
    h: float                 # degrees
    floor: float = FLOOR

    def masses(self):
        from scipy.special import ndtr
        c, h = self.centres, self.h
        return ((ndtr((LON[1] - c[:, 0]) / h) - ndtr((LON[0] - c[:, 0]) / h))
                * (ndtr((LAT[1] - c[:, 1]) / h) - ndtr((LAT[0] - c[:, 1]) / h)))

    @property
    def log_norm(self):
        return float(np.log(self.masses().sum()))

    def log_pdf(self, x):
        x = np.ascontiguousarray(np.atleast_2d(x), dtype=np.float64)
        s = _kernel_sum(x, np.ascontiguousarray(self.centres), self.h)
        return np.log((1.0 - self.floor) * s / np.exp(self.log_norm) + self.floor / AREA)

    def sample(self, n, rng):
        n_floor = rng.binomial(n, self.floor)
        out = np.column_stack([rng.uniform(*LON, n_floor), rng.uniform(*LAT, n_floor)])
        while len(out) < n:
            k = 2 * (n - len(out)) + 8
            x = self.centres[rng.integers(0, len(self.centres), k)] + self.h * rng.normal(size=(k, 2))
            out = np.vstack([out, x[_inside(x[:, 0], x[:, 1])]])
        return out[:n][rng.permutation(n)]


@nb.njit(cache=True)
def _kernel_sum(x, c, h):
    """sum_k phi_h(x_i - c_k), isotropic Gaussian in the plane, cut at 8 h (< 1e-13 relative)."""
    out = np.zeros(x.shape[0])
    cut2 = (8.0 * h) ** 2
    norm = 1.0 / (2.0 * math.pi * h * h)
    for i in range(x.shape[0]):
        s = 0.0
        for k in range(c.shape[0]):
            d2 = (x[i, 0] - c[k, 0]) ** 2 + (x[i, 1] - c[k, 1]) ** 2
            if d2 < cut2:
                s += math.exp(-0.5 * d2 / (h * h))
        out[i] = s * norm
    return out


def loo_log_likelihood(centres, h):
    """Mean leave-one-out log density of the centres under the truncated KDE of the others."""
    c = np.ascontiguousarray(centres, dtype=np.float64)
    s = _kernel_sum(c, c, h) - 1.0 / (2.0 * math.pi * h * h)        # drop the self term
    mass = Background(c, h).masses()
    return float(np.mean(np.log(np.maximum(s, 1e-300)) - np.log(mass.sum() - mass)))


_BG = None


def background():
    global _BG
    if _BG is None:
        with np.load(BACKGROUND) as z:
            _BG = Background(z["centres"], float(z["h"]))
    return _BG


def log_background_density(x):
    return background().log_pdf(x)


def build_background(grid=None):
    """Kernel centres from events NOT analysed: decluster the whole file (m >= 2.5) and keep the
    background events with m < M0, so the analysed events never enter u. Bandwidth by
    leave-one-out likelihood."""
    from susclust import SusClustConfig, decluster
    if BACKGROUND.exists():
        raise FileExistsError(BACKGROUND)
    d = np.loadtxt(CATALOGUE)                                       # all events, m >= 2.5
    d = d[np.argsort(d[:, 0], kind="stable")]
    trig, _, meta = decluster(d[:, 0], d[:, 1], d[:, 2], d[:, 4], SusClustConfig(), planar=False)
    use = ~trig & (d[:, 4] < M0)
    centres = np.column_stack([d[use, 2], d[use, 1]])                       # (lon, lat)
    grid = np.geomspace(0.01, 0.5, 30) if grid is None else np.asarray(grid)
    ll = np.array([loo_log_likelihood(centres, h) for h in grid])
    k = int(np.argmax(ll))
    if k in (0, len(grid) - 1):
        raise RuntimeError(f"bandwidth optimum at the grid edge ({grid[k]:.3g} deg)")
    RES.mkdir(parents=True, exist_ok=True)
    np.savez(BACKGROUND, centres=centres, h=grid[k], grid=grid, loo=ll,
             n_events=len(d), n_background=len(centres),
             declustering=str({k_: v for k_, v in meta.items() if k_ != "config"}))
    print(f"background: {len(centres):,} declustered events with m < {M0} "
          f"({int((~trig).sum()):,} background of {len(d):,}); h = {grid[k]:.4f} deg "
          f"(LOO log-lik {ll[k]:.3f})")


# ---------------------------------------------------------------- simulation


def _inside(lon, lat):
    return (lon > LON[0]) & (lon < LON[1]) & (lat > LAT[0]) & (lat < LAT[1])


def _marks(n, beta, rng, upper=COND_MC):
    """GR magnitudes truncated to [M0, upper)."""
    top = -np.expm1(-beta * (upper - M0))
    return M0 - np.log1p(-rng.random(n) * top) / beta


_FIXED = None


def fixed_events():
    """(t in simulation time, lon, lat, m) of the observed events with m >= COND_MC."""
    global _FIXED
    if _FIXED is None:
        d = np.loadtxt(CATALOGUE)
        d = d[d[:, 4] >= COND_MC]
        d = d[np.argsort(d[:, 0], kind="stable")]
        _FIXED = (d[:, 0] / SEC + T_BURN, d[:, 2], d[:, 1], d[:, 4])
    return _FIXED


@nb.njit(cache=True)
def detection_threshold(t, lon, lat, m, dt0, dr0):
    """(m_th, has) per event: largest magnitude of an earlier event within dt0 and dr0 (planar
    degrees), and whether there is one. Events must be time-sorted."""
    n = t.shape[0]
    m_th = np.full(n, -np.inf)
    has = np.zeros(n, dtype=np.bool_)
    r2 = dr0 * dr0
    for i in range(1, n):
        j = i - 1
        while j >= 0 and t[i] - t[j] <= dt0:
            if (lon[i] - lon[j]) ** 2 + (lat[i] - lat[j]) ** 2 <= r2 and m[j] > m_th[i]:
                m_th[i] = m[j]
                has[i] = True
            j -= 1
    return m_th, has


def detection_probability(m, m_th, has):
    from scipy.special import ndtr
    return np.where(has, ndtr((m - np.where(has, m_th, 0.0)) / SIGMA_DET), 1.0)


@dataclass
class Catalog:
    t: np.ndarray            # days since the start of the target window
    x: np.ndarray            # (n, 2) lon, lat
    m: np.ndarray
    theta: np.ndarray
    n_generated: int
    status: str              # "ok", "small", "large", "runaway"


def simulate(theta, rng, conditioned=True):
    """One catalog. conditioned=False drops the fixed large events (all magnitudes GR up to
    M_MAX); it is used only for the additional outlier check, never for training."""
    mu, beta, K, alpha, p, c, d, gamma, q, dt0 = (float(v) for v in np.asarray(theta, float))
    upper = COND_MC if conditioned else M_MAX
    n_bg = rng.poisson(mu * T_TOTAL)
    xy = background().sample(n_bg, rng)
    t = rng.uniform(0.0, T_TOTAL, n_bg)
    m = _marks(n_bg, beta, rng, upper)
    ft_, fx_, fy_, fm_ = fixed_events() if conditioned else (np.empty(0),) * 4
    fixed = np.r_[np.zeros(n_bg, bool), np.ones(len(ft_), bool)]
    t, lon, lat, m = np.r_[t, ft_], np.r_[xy[:, 0], fx_], np.r_[xy[:, 1], fy_], np.r_[m, fm_]
    T_, X_, Y_, M_, F_ = [t], [lon], [lat], [m], [fixed]
    total = len(t)
    ft, fx, fy, fm = t, lon, lat, m
    while len(ft):
        n_off = rng.poisson(K * np.exp(alpha * (fm - M0)))
        par = np.repeat(np.arange(len(ft)), n_off)
        if len(par) == 0:
            break
        with np.errstate(over="ignore"):    # p near 1: a draw near 0 gives inf, dropped below
            ct = ft[par] + c * ((1.0 - rng.random(len(par))) ** (1.0 / (1.0 - p)) - 1.0)
            delta = d * np.exp(gamma * (fm[par] - M0))
            dr = np.sqrt(delta * ((1.0 - rng.random(len(par))) ** (1.0 / (1.0 - q)) - 1.0))
        ang = 2.0 * np.pi * rng.random(len(par))
        cx, cy = fx[par] + dr * np.cos(ang), fy[par] + dr * np.sin(ang)
        ok = np.isfinite(ct) & np.isfinite(cx) & np.isfinite(cy) & (ct <= T_TOTAL) & _inside(cx, cy)
        ct, cx, cy = ct[ok], cx[ok], cy[ok]
        cm = _marks(len(ct), beta, rng, upper)
        total += len(ct)
        if total > ABORT_GENERATED:
            return Catalog(np.empty(0), np.empty((0, 2)), np.empty(0), np.asarray(theta, float),
                           total, "runaway")
        T_.append(ct); X_.append(cx); Y_.append(cy); M_.append(cm); F_.append(np.zeros(len(ct), bool))
        ft, fx, fy, fm = ct, cx, cy, cm
    t, lon, lat, m, fixed = (np.concatenate(v) for v in (T_, X_, Y_, M_, F_))
    o = np.argsort(t, kind="stable")
    t, lon, lat, m, fixed = t[o], lon[o], lat[o], m[o], fixed[o]
    m_th, has = detection_threshold(t, lon, lat, m, dt0, DR0)
    seen = fixed | (rng.random(len(t)) < detection_probability(m, m_th, has))
    tgt = seen & (t >= T_BURN)
    t, lon, lat, m = t[tgt] - T_BURN, lon[tgt], lat[tgt], m[tgt]
    n = len(t)
    status = "ok" if N_WINDOW[0] <= n <= N_WINDOW[1] else ("small" if n < N_WINDOW[0] else "large")
    return Catalog(t, np.column_stack([lon, lat]), m, np.asarray(theta, float), total, status)


def observed():
    """The real catalog at m_c = 3.0, in the simulator's units."""
    d = np.loadtxt(CATALOGUE)
    d = d[d[:, 4] >= M0]
    d = d[np.argsort(d[:, 0], kind="stable")]
    return Catalog(d[:, 0] / SEC, np.column_stack([d[:, 2], d[:, 1]]), d[:, 4],
                   np.full(len(PARAM_NAMES), np.nan), len(d), "observed")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["background"]:
        build_background()
    else:
        raise SystemExit("usage: python california.py background")
