"""Temporal ETAS log likelihood in O(n Q) time, for the likelihood reference (MCMC).

The exact likelihood (model.loglik) sums every earlier event into every intensity, O(n^2). The
test set's size distribution is heavy-tailed (median 649 events, maximum 110,956), and an MCMC
chain needs ~10^5-10^6 evaluations, so the exact sum is infeasible for the largest catalogues.

Split each intensity at lag L:

    lambda(t_i) = mu + sum_{t_i - t_j <  L} k_j g(t_i - t_j)      NEAR: exact
                     + sum_{t_i - t_j >= L} k_j g(t_i - t_j)      FAR: sum of exponentials

with k_j = K exp(alpha (m_j - m0)) and g(tau) = (p-1) c^(p-1) (tau + c)^(-p). For the far part,

    x^(-p) = Gamma(p)^(-1) int exp(p v) exp(-e^v x) dv,       x = tau + c in [L + c, T + c],

and the trapezoid rule in v (step H0 / sqrt(p), since the integrand's width in v shrinks like
1/sqrt(p)) on a truncated range turns the kernel into a finite sum of
exponentials, sum_q w_q exp(-s_q x). Each exponential is carried forward by a decaying running
sum, so the far part costs O(n Q) for Q nodes. The integrand is analytic and decays double-
exponentially above and exponentially below, so the trapezoid rule converges geometrically in
1/H; the range is set per evaluation from p so that the truncated mass is below TOL relative to
x^(-p) on the whole interval. The relative error of each far kernel term is therefore of order
TOL, and the log-likelihood error is at most about n * TOL (checked against model.loglik in
tests/test_fast_loglik.py). The compensator is computed exactly in closed form.
"""
from __future__ import annotations

import math

import numba as nb
import numpy as np

L_NEAR = 0.1          # days; lags below this are summed exactly
TOL = 1e-10           # relative truncation tolerance of the exponential-sum kernel
H0 = 0.3              # trapezoid step in v = log(rate) is H0 / sqrt(p)


@nb.njit(cache=True)
def _nodes(p, a, b):
    """Rates s_q and weights w_q with x^(-p) ~= sum_q w_q exp(-s_q x) for x in [a, b]."""
    lg = math.lgamma(p)
    v_lo = (math.log(TOL * p) + lg) / p - math.log(b)        # lower tail <= TOL x^-p at x = b
    v_hi = math.log((2.0 * p + 40.0) / a)                    # upper tail: Q(p, 2p + 40) < TOL
    h = H0 / math.sqrt(p)                                     # integrand width in v ~ 1/sqrt(p)
    nq = int(math.ceil((v_hi - v_lo) / h)) + 1
    s = np.empty(nq)
    w = np.empty(nq)
    for q in range(nq):
        v = v_lo + q * h
        s[q] = math.exp(v)
        w[q] = h * math.exp(p * v - lg)
    return s, w


@nb.njit(cache=True)
def loglik_fast(mu, K, alpha, c, p, t, m, T, m0):
    n = t.shape[0]
    k = np.empty(n)
    for j in range(n):
        k[j] = K * math.exp(alpha * (m[j] - m0))
    pre = (p - 1.0) * c ** (p - 1.0)
    s, w = _nodes(p, L_NEAR + c, T + c)
    nq = s.shape[0]
    ec = np.empty(nq)                       # exp(-s_q c): the "+ c" shift of every far lag
    for q in range(nq):
        ec[q] = math.exp(-s[q] * c)
    S = np.zeros(nq)                        # S_q = sum_{far j} k_j exp(-s_q (t_now - t_j))
    t_now = 0.0
    far = 0                                 # events [0, far) are in the far set
    out = 0.0
    for i in range(n):
        ti = t[i]
        dt = ti - t_now
        if dt > 0.0:
            for q in range(nq):
                S[q] *= math.exp(-s[q] * dt)
            t_now = ti
        while far < i and ti - t[far] >= L_NEAR:      # events crossing into the far set
            lag = ti - t[far]
            for q in range(nq):
                S[q] += k[far] * math.exp(-s[q] * lag)
            far += 1
        lam_far = 0.0
        for q in range(nq):
            lam_far += w[q] * ec[q] * S[q]
        lam_near = 0.0
        for j in range(far, i):                         # events within L before t_i
            lam_near += k[j] * (ti - t[j] + c) ** (-p)
        lam = mu + pre * (lam_near + lam_far)
        out += math.log(lam)
    comp = mu * T
    for j in range(n):
        comp += k[j] * (1.0 - (c / (T - t[j] + c)) ** (p - 1.0))
    return out - comp


def loglik(theta, t, m, T, m0, beta):
    """Same contract as model.loglik: -inf outside the valid region."""
    mu, K, alpha, c, p = (float(v) for v in theta)
    if min(mu, K, c) <= 0.0 or p <= 1.0 or alpha >= beta or K * beta / (beta - alpha) >= 1.0:
        return -np.inf
    return float(loglik_fast(mu, K, alpha, c, p, np.asarray(t, float), np.asarray(m, float),
                             float(T), float(m0)))


@nb.njit(cache=True)
def loglik_exact(mu, K, alpha, c, p, t, m, T, m0):
    """model.loglik in numba (O(n^2)); the validation reference for the fast version."""
    n = t.shape[0]
    pre = (p - 1.0) * c ** (p - 1.0)
    out = 0.0
    for i in range(n):
        lam = 0.0
        for j in range(i):
            lam += math.exp(alpha * (m[j] - m0)) * (t[i] - t[j] + c) ** (-p)
        out += math.log(mu + K * pre * lam)
    comp = mu * T
    for j in range(n):
        comp += K * math.exp(alpha * (m[j] - m0)) * (1.0 - (c / (T - t[j] + c)) ** (p - 1.0))
    return out - comp


def theta_from_unit(u, beta):
    """parameterization.theta_from_unit (numpy only, so the cluster env needs no torch)."""
    u = np.asarray(u, float)
    root = np.sqrt(np.clip(1.0 - u[..., 1], 0.0, None))
    return np.stack((.05 + .25 * u[..., 0], root * u[..., 2], beta * (1.0 - root),
                     10.0 * u[..., 3], 1.0 + 9.0 * u[..., 4]), axis=-1)


@nb.njit(cache=True)
def logpost_unit_batch(U, t, m, T, m0, beta):
    """Log posterior on the unit cube for a batch of walkers (emcee vectorize=True).

    The restricted prior is uniform on the cube, so this is the log likelihood at
    theta_from_unit(u) inside (0, 1)^5 and -inf outside. The map is
    parameterization.theta_from_unit, repeated here so the whole batch stays in numba.
    """
    out = np.empty(U.shape[0])
    for w in range(U.shape[0]):
        u = U[w]
        if np.any(u <= 0.0) or np.any(u >= 1.0):
            out[w] = -np.inf
            continue
        root = math.sqrt(1.0 - u[1])
        alpha = beta * (1.0 - root)
        mu, K, c, p = 0.05 + 0.25 * u[0], root * u[2], 10.0 * u[3], 1.0 + 9.0 * u[4]
        if K * beta / (beta - alpha) >= 1.0 or p <= 1.0 or c <= 0.0 or K <= 0.0:
            out[w] = -np.inf
            continue
        out[w] = loglik_fast(mu, K, alpha, c, p, t, m, T, m0)
    return out
