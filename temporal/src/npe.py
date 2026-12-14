"""Neural posterior estimation and scoring, shared by every temporal arm.

The flow is an NSF (five transforms, width 64) from sbi 0.24 on logit-scale targets: the prior is
mapped exactly to the unit cube (parameterization.py), then through the logit, where the prior is
a product of standard logistics and every sigmoid draw lies inside the prior support. Adam with
learning rate 5e-4, batch 256, 10% validation, stop after 20 epochs without improvement, at most
200 epochs for the frozen summaries and 400 for the learned representations.
"""
from __future__ import annotations

import os

import numpy as np

from catalogs import CFG, EXP

N_DRAWS = 1000
MAX_EPOCHS = {"frozen": 200, "learned": 400}


def crps(draws: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Empirical CRPS per case and parameter from (case, draw, parameter) samples, in O(S log S)."""
    x = np.sort(np.asarray(draws, float), axis=1)
    _, s, _ = x.shape
    e_abs_y = np.abs(x - truth[:, None, :]).mean(axis=1)
    weights = (2 * np.arange(1, s + 1) - s - 1).reshape(1, s, 1)
    return e_abs_y - (x * weights).sum(axis=1) / (s * s)


def score(draws: np.ndarray, truth: np.ndarray, prior_draws: np.ndarray) -> dict[str, np.ndarray]:
    """Per-case CRPS and its skill against the prior, 90% interval coverage and width.

    The skill denominator is the prior's mean CRPS per parameter, fixed within a training seed.
    """
    posterior_crps = crps(draws, truth)
    prior_cube = np.broadcast_to(prior_draws[None], (len(truth), *prior_draws.shape))
    denominator = crps(prior_cube, truth).mean(axis=0)
    lo, hi = np.quantile(draws, (0.05, 0.95), axis=1)
    covered = (lo <= truth) & (truth <= hi)
    return {"crps": posterior_crps, "crps_normalizer": denominator,
            "crps_skill": 1.0 - posterior_crps / denominator,
            "mean_crps_skill": 1.0 - posterior_crps.mean(axis=0) / denominator,
            "covered90": covered, "width90": hi - lo, "coverage90": covered.mean(axis=0)}


def prior_draws(seed):
    """Reference prior draws of one training seed (the CRPS skill denominator)."""
    import torch
    from parameterization import theta_from_unit, unit_prior
    torch.manual_seed(seed + 10_000)
    return theta_from_unit(unit_prior().sample((N_DRAWS,)).cpu().numpy(), CFG.beta)


def targets(theta):
    from parameterization import logit_from_unit, unit_from_theta
    return logit_from_unit(unit_from_theta(theta, CFG.beta))


def train(theta, x, seed, max_epochs, embedding=None, log_name="fit"):
    """Fit the flow to (logit targets of theta, x). ``embedding`` builds an embedding network
    from the sbi inference object; it is called after seeding, so its initial weights are fixed
    by ``seed``. Without one, x is z-scored inside sbi. Returns (posterior, inference)."""
    import torch
    from parameterization import logit_prior
    from sbi.inference import SNPE
    from sbi.neural_nets import posterior_nn
    from torch.utils.tensorboard import SummaryWriter
    torch.manual_seed(seed)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS") or 3))
    holder = {}
    net = None if embedding is None else embedding(holder)
    kw = {"z_score_x": "independent"} if net is None else {"z_score_x": "none", "embedding_net": net}
    density = posterior_nn(model="nsf", z_score_theta="independent", hidden_features=64,
                           num_transforms=5, **kw)
    writer = SummaryWriter(log_dir=str(EXP / ".cache" / "sbi-logs" / f"{log_name}_{seed}"))
    inference = SNPE(prior=logit_prior(), density_estimator=density, device="cpu",
                     show_progress_bars=False, summary_writer=writer)
    holder["inference"] = inference
    estimator = inference.append_simulations(
        torch.as_tensor(targets(theta), dtype=torch.float32), torch.as_tensor(x, dtype=torch.float32)
    ).train(training_batch_size=min(256, len(theta)), learning_rate=5e-4, validation_fraction=0.1,
            stop_after_epochs=20, max_num_epochs=max_epochs, show_train_summary=True)
    writer.close()
    return inference.build_posterior(estimator), inference


def sample(posterior, x):
    """(N_DRAWS, 5) posterior draws on the natural scale for one estimator input x."""
    import torch
    from parameterization import theta_from_unit, unit_from_logit
    y = posterior.sample((N_DRAWS,), x=torch.as_tensor(x, dtype=torch.float32), show_progress_bars=False)
    return theta_from_unit(unit_from_logit(y.cpu().numpy()), CFG.beta)
