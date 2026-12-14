"""Neural posterior estimation for the ETASI / Southern California study: one arm, training size,
RFF width and seed per call.

Arms (inputs standardized by the training mean and sd):
    pbs     [first d_h of the 512 random Fourier features, log(1 + n)]
    cells   [sign-log cells block, the eight-number shared vector]
Estimator: npe.SETTINGS (neural spline flow, 5 x 64; batch 256, lr 5e-4, 10% validation, early
stopping after 20 epochs, at most 400 epochs), logit unit-cube targets in the sampling
coordinates (n* for K).

Training rows are the first n_train rows of bank_cal_train. Scoring is on the 1,000-row test bank
(npe.score): CRPS skill against 5,000 prior reference draws, the thetas of training rows
0..49,999 chosen with rng(seed + 555), the same for every arm, width and training size within a
seed. Each fit is also applied to the observed catalog (20,000 posterior draws).

Writes results/california/fits/npe_{arm}[_D{d_h}]_n{N}_s{seed}.{npz,json}. Test-set draws are
stored only with --save-draws.

    python fit_california.py --arm pbs --dim 256 --n-train 100000 --seed 1
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch

import california as C
from npe import SETTINGS, atomic_json, atomic_npz, logit, logit_prior, score

RES = C.RES
N_TEST_DRAWS, N_OBS_DRAWS, N_REF, N_REF_POOL = 1000, 20_000, 5000, 50_000
N_PBS = 512


def compose(b, arm, dim):
    if arm == "pbs":
        main, glob = b["pbs"][:, :dim].astype(np.float64), b["shared"][:, [0]]
    else:
        main, glob = np.sign(b["cells"]) * np.log1p(np.abs(b["cells"].astype(np.float64))), b["shared"]
    return np.concatenate([main, glob.astype(np.float64)], 1)


def train_rows(n_train):
    with np.load(RES / "bank_cal_train.npz") as z:
        if len(z["row"]) < n_train:
            raise ValueError(f"bank_cal_train has {len(z['row']):,} rows, fewer than {n_train:,}")
        b = {k: z[k][:n_train] for k in ("row", "theta", "pbs", "cells", "shared")}
    assert np.array_equal(b["row"], np.arange(n_train))
    return b


def reference(seed):
    with np.load(RES / "bank_cal_train.npz") as z:
        theta = z["theta"][:N_REF_POOL]
    return theta[np.random.default_rng(seed + 555).choice(N_REF_POOL, N_REF, replace=False)]


def draw(est, x, n):
    cond = torch.as_tensor(x, dtype=torch.float32).reshape(1, -1)
    with torch.no_grad():
        y = est.sample(torch.Size([n]), condition=cond)[:, 0].cpu().numpy().astype(np.float64)
    return C.theta_from_unit(1.0 / (1.0 + np.exp(-y)))


def main(arm, dim, n_train, seed, save_draws):
    from sbi.inference import SNPE
    from sbi.neural_nets import posterior_nn
    if arm == "pbs" and not 0 < dim <= N_PBS:
        raise ValueError(f"dim must be in 1..{N_PBS}")
    out = C.fit_path(arm, seed, n_train, dim)
    if out.exists():
        print(f"{out.name} exists; skipping", flush=True)
        return
    out.parent.mkdir(parents=True, exist_ok=True)

    tr = train_rows(n_train)
    te = dict(np.load(RES / "bank_cal_test.npz"))
    ob = dict(np.load(RES / "observed.npz"))
    x_tr, x_te, x_ob = (compose(b, arm, dim) for b in (tr, te, ob))
    mu, sd = x_tr.mean(0), np.maximum(x_tr.std(0), 1e-6)
    x_tr, x_te, x_ob = (((x - mu) / sd).astype(np.float32) for x in (x_tr, x_te, x_ob))
    z_tr = logit(C.unit_from_theta(tr["theta"])).astype(np.float32)

    torch.manual_seed(seed)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS") or 3))
    est = posterior_nn(model="nsf", z_score_theta="independent", z_score_x=None,
                       hidden_features=SETTINGS["hidden"], num_transforms=SETTINGS["transforms"])
    inf = SNPE(prior=logit_prior(z_tr.shape[1]), density_estimator=est, device="cpu",
               show_progress_bars=False)
    t0 = time.perf_counter()
    density = inf.append_simulations(torch.as_tensor(z_tr), torch.as_tensor(x_tr)).train(
        training_batch_size=SETTINGS["batch"], learning_rate=SETTINGS["lr"],
        validation_fraction=SETTINGS["validation_fraction"], stop_after_epochs=SETTINGS["stop_after"],
        max_num_epochs=SETTINGS["max_epochs"], show_train_summary=False)
    train_s = time.perf_counter() - t0
    epochs = len(inf.summary["validation_loss"])
    est_ = inf.build_posterior(density).posterior_estimator

    draws_te = np.stack([draw(est_, x, N_TEST_DRAWS) for x in x_te]).astype(np.float32)
    sc = score(draws_te, te["theta"], reference(seed), C.LOG_COLS)
    obs_draws = draw(est_, x_ob[0], N_OBS_DRAWS).astype(np.float32)

    extra = {"draws_test": draws_te} if save_draws else {}
    atomic_npz(out, theta_test=te["theta"], draws_observed=obs_draws, **extra,
               **{k: np.asarray(v) for k, v in sc.items()})
    atomic_json(out.with_suffix(".json"), {
        "arm": arm, "dim": dim if arm == "pbs" else None, "seed": seed, "n_train": n_train,
        "n_test": int(len(x_te)), "input_dim": int(x_tr.shape[1]), "settings": SETTINGS,
        "epochs": epochs, "cap_hit": bool(epochs > SETTINGS["max_epochs"]),
        "train_seconds": train_s, "param_names": list(C.PARAM_NAMES),
        "mean_crps_skill": float(sc["crps_skill"].mean()),
        "coverage90": float(sc["covered90"].mean()),
        "observed_median": dict(zip(C.PARAM_NAMES, map(float, np.median(obs_draws, 0))))})
    print(f"{out.stem}: skill {sc['crps_skill'].mean():.3f} cov {sc['covered90'].mean():.3f} "
          f"({train_s:.0f}s, {epochs} epochs)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("pbs", "cells"), required=True)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--n-train", type=int, required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--save-draws", action="store_true")
    a = ap.parse_args()
    main(a.arm, a.dim, a.n_train, a.seed, a.save_draws)
