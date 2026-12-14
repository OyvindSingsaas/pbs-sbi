"""An exact unit-cube parameterisation of the SB-ETAS restricted prior.

SB-ETAS uses independent box priors conditioned on
``K beta < beta - alpha``. A generic normalising flow does not automatically
respect that sloping boundary in later SNPE rounds. These maps turn the exact
conditional prior into five independent Uniform(0, 1) coordinates.
"""
from __future__ import annotations

import numpy as np
import torch


def theta_from_unit(z: np.ndarray | torch.Tensor, beta: float):
    """Map a unit cube to natural ``(mu, K, alpha, c, p)`` parameters.

    The conditional prior has density for ``alpha`` proportional to
    ``beta-alpha``. Hence ``alpha=beta*(1-sqrt(1-u_alpha))`` and, given alpha,
    ``K`` is uniform on ``(0,(beta-alpha)/beta)``. Their joint Jacobian is
    constant, giving precisely the paper's restricted box prior.
    """
    if isinstance(z, torch.Tensor):
        one = torch.ones((), dtype=z.dtype, device=z.device)
        root = torch.sqrt(torch.clamp(one - z[..., 1], min=0.0))
        alpha = beta * (one - root)
        return torch.stack((.05 + .25 * z[..., 0], root * z[..., 2], alpha,
                            10.0 * z[..., 3], 1.0 + 9.0 * z[..., 4]), dim=-1)
    z = np.asarray(z, dtype=float)
    root = np.sqrt(np.clip(1.0 - z[..., 1], 0.0, None))
    alpha = beta * (1.0 - root)
    return np.stack((.05 + .25 * z[..., 0], root * z[..., 2], alpha,
                     10.0 * z[..., 3], 1.0 + 9.0 * z[..., 4]), axis=-1)


def unit_from_theta(theta: np.ndarray | torch.Tensor, beta: float):
    """Inverse of :func:`theta_from_unit` inside the valid ETAS region."""
    if isinstance(theta, torch.Tensor):
        root = torch.clamp(1.0 - theta[..., 2] / beta, min=1e-12)
        return torch.stack(((theta[..., 0] - .05) / .25, 1.0 - root**2,
                            theta[..., 1] / root, theta[..., 3] / 10.0,
                            (theta[..., 4] - 1.0) / 9.0), dim=-1)
    theta = np.asarray(theta, dtype=float)
    root = np.clip(1.0 - theta[..., 2] / beta, 1e-12, None)
    return np.stack(((theta[..., 0] - .05) / .25, 1.0 - root**2,
                     theta[..., 1] / root, theta[..., 3] / 10.0,
                     (theta[..., 4] - 1.0) / 9.0), axis=-1)


# Flow targets on the LOGIT scale, as in ETASI: a flow on the unit cube can put mass
# outside [0, 1]^5, which sbi then rejects without bound. On logit(u) with sigmoid draws, every
# draw lies in the box by construction. The matching prior is a product of standard logistics.
UNIT_EPS = 1e-6


def logit_from_unit(u):
    u = np.clip(np.asarray(u, float), UNIT_EPS, 1.0 - UNIT_EPS)
    return np.log(u) - np.log1p(-u)


def unit_from_logit(y):
    return 1.0 / (1.0 + np.exp(-np.asarray(y, float)))


def logit_prior(dim: int = 5):
    """U(0,1)^dim pushed through the logit: independent standard logistics."""
    from torch.distributions import Independent, SigmoidTransform, TransformedDistribution, Uniform
    base = Uniform(torch.zeros(dim), torch.ones(dim))
    return Independent(TransformedDistribution(base, [SigmoidTransform().inv]), 1)


def unit_prior():
    """Independent U(0,1)^5 prior for sbi after the exact transformation."""
    from sbi.utils import BoxUniform
    return BoxUniform(low=torch.zeros(5), high=torch.ones(5))
