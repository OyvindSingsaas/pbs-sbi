"""Temporal marked ETAS model of Stockman, Lawson and Werner (2024).

Normalized Omori kernel, so ``K`` is the expected number of direct offspring at the reference
magnitude. Observed on ``[0, T]`` without a pre-history. Magnitudes follow a fixed
Gutenberg--Richter law above ``m0`` and do not enter the likelihood because ``beta`` is fixed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PARAM_NAMES = ("mu", "K", "alpha", "c", "p")


@dataclass(frozen=True)
class SBETASConfig:
    """Fixed constants of the temporal model."""

    T: float = 2_000.0
    m0: float = 3.0
    beta: float = 2.4
    max_events: int = 5_000_000


@dataclass
class TemporalCatalog:
    """Time-sorted temporal ETAS catalog."""

    t: np.ndarray
    m: np.ndarray
    theta: np.ndarray
    n_star: float

    def __len__(self) -> int:
        return len(self.t)


def branching_ratio(theta: np.ndarray, beta: float) -> np.ndarray:
    """Return ``K beta / (beta - alpha)`` or ``inf`` outside the valid region."""
    theta = np.atleast_2d(np.asarray(theta, dtype=float))
    K, alpha = theta[:, 1], theta[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = K * beta / (beta - alpha)
    return np.where((K <= 0.0) | (alpha >= beta), np.inf, out)


def sample_prior(n: int, rng: np.random.Generator, cfg: SBETASConfig) -> np.ndarray:
    """Draw from the prior: ``mu ~ U(.05, .3)``, ``K, alpha, c ~ U(0, 10)``, ``p ~ U(1, 10)``,
    accepting only ``K beta < beta - alpha`` (branching ratio below one). The small positive lower
    bounds only protect numerical computation.
    """
    out = np.empty((n, len(PARAM_NAMES)), dtype=float)
    filled = 0
    while filled < n:
        draw = np.column_stack([
            rng.uniform(0.05, 0.30, 4 * (n - filled) + 32),
            rng.uniform(1e-8, 10.0, 4 * (n - filled) + 32),
            rng.uniform(1e-8, 10.0, 4 * (n - filled) + 32),
            rng.uniform(1e-8, 10.0, 4 * (n - filled) + 32),
            rng.uniform(1.0 + 1e-8, 10.0, 4 * (n - filled) + 32),
        ])
        keep = draw[branching_ratio(draw, cfg.beta) < 1.0]
        take = min(len(keep), n - filled)
        out[filled:filled + take] = keep[:take]
        filled += take
    return out


def _draw_marks(n: int, cfg: SBETASConfig, rng: np.random.Generator) -> np.ndarray:
    return cfg.m0 + rng.exponential(1.0 / cfg.beta, size=n)


def _draw_delays(n: int, c: float, p: float, rng: np.random.Generator) -> np.ndarray:
    """Draw from ``c^(p-1)(p-1)(tau+c)^(-p)`` on ``tau >= 0``."""
    u = rng.random(n)
    return c * ((1.0 - u) ** (-1.0 / (p - 1.0)) - 1.0)


def simulate(theta: np.ndarray, cfg: SBETASConfig, rng: np.random.Generator,
             progress=None) -> TemporalCatalog:
    """Simulate on [0, T] by generations, thinning offspring analytically before allocating them.

    Each parent has Poisson(rho * F(T - t_parent)) offspring inside the window, with Omori delays
    conditional on that horizon: the same distribution as simulating all offspring and discarding
    late ones. The random-number stream is fixed by ``rng``, so a catalog is reproduced exactly from
    the generator state. A resource-limit failure raises; it is never replaced by another draw.
    """
    mu, K, alpha, c, p = np.asarray(theta, dtype=float)
    nstar = float(branching_ratio(np.asarray(theta), cfg.beta)[0])
    if not np.isfinite(nstar) or nstar >= 1.0 or min(mu, K, c) <= 0.0 or p <= 1.0:
        raise ValueError("theta is outside the subcritical SB-ETAS parameter region")

    n_bg = int(rng.poisson(mu * cfg.T))
    if n_bg > cfg.max_events:
        raise RuntimeError(f"background exceeds max_events={cfg.max_events:,}")
    t0 = rng.uniform(0.0, cfg.T, n_bg)
    m0 = _draw_marks(n_bg, cfg, rng)
    all_t, all_m = [t0], [m0]
    ft, fm = t0, m0
    total = n_bg
    generation = 0
    while len(ft):
        generation += 1
        if progress is not None:
            progress(f"simulation generation={generation}, events={total:,}, frontier={len(ft):,}")
        mass = -np.expm1(-(p - 1.0) * np.log1p((cfg.T - ft) / c))
        mean = K * np.exp(alpha * (fm - cfg.m0)) * mass
        if not np.isfinite(mean).all():
            raise RuntimeError("non-finite offspring mean; this draw was not replaced")
        n_off = rng.poisson(mean)
        n_new = int(n_off.sum())
        if total + n_new > cfg.max_events:
            raise RuntimeError(
                f"catalog requires {total + n_new:,} events, above "
                f"max_events={cfg.max_events:,}; stopped before offspring allocation")
        parent = np.repeat(np.arange(len(ft)), n_off)
        if len(parent) == 0:
            break
        u = rng.random(n_new)
        delay = c * np.expm1(-np.log1p(-u * mass[parent]) / (p - 1.0))
        child_t = ft[parent] + delay
        # Protect strict [0,T) against floating-point rounding at the endpoint.
        child_t = np.minimum(child_t, np.nextafter(cfg.T, 0.0))
        child_m = _draw_marks(n_new, cfg, rng)
        total += len(child_t)
        all_t.append(child_t); all_m.append(child_m)
        ft, fm = child_t, child_m

    t = np.concatenate(all_t)
    m = np.concatenate(all_m)
    order = np.argsort(t, kind="stable")
    return TemporalCatalog(t=t[order], m=m[order], theta=np.asarray(theta, dtype=float),
                           n_star=nstar)


def loglik(theta: np.ndarray, t: np.ndarray, m: np.ndarray, cfg: SBETASConfig) -> float:
    """Exact temporal ETAS log likelihood, excluding fixed Gutenberg--Richter terms.

    A simple ``O(n^2)`` reference implementation, used to test :mod:`fast_loglik`.
    """
    mu, K, alpha, c, p = np.asarray(theta, dtype=float)
    if (min(mu, K, c) <= 0.0 or p <= 1.0 or alpha >= cfg.beta
            or not np.isfinite(branching_ratio(np.asarray(theta), cfg.beta)[0])):
        return -np.inf
    t = np.asarray(t, dtype=float)
    m = np.asarray(m, dtype=float)
    if len(t) != len(m) or np.any(np.diff(t) < 0.0):
        raise ValueError("t and m must be time-sorted arrays of equal length")

    out = 0.0
    for i in range(len(t)):
        tau = t[i] - t[:i]
        lam = mu + np.sum(K * np.exp(alpha * (m[:i] - cfg.m0))
                          * c ** (p - 1.0) * (p - 1.0) * (tau + c) ** (-p))
        out += np.log(lam)

    horizon = cfg.T - t
    H = 1.0 - (c / (horizon + c)) ** (p - 1.0)
    out -= mu * cfg.T + np.sum(K * np.exp(alpha * (m - cfg.m0)) * H)
    return float(out)
