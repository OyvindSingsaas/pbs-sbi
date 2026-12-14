"""Node tables, the pbs vector, sb39 and the CRPS estimator against direct definitions."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import catalogs  # noqa: E402,F401  (sets cache directories)
import pbs as B  # noqa: E402
from model import SBETASConfig, sample_prior, simulate  # noqa: E402
from npe import crps  # noqa: E402
from summaries import K_LAGS, sb39  # noqa: E402


def lag_channels(lag):
    x = lag - B.LAG_CENTERS
    x[-1] = min(x[-1], 0.0)
    return np.exp(-(x / B.LAG_WIDTHS) ** 2)


def naive_nodes(t, m, m0, basis):
    marks = B.mark_channels(m, m0, basis)
    L, M = len(B.LAG_CENTERS), marks.shape[1]
    out = np.zeros((len(t), L * M + L + M))
    for i in range(len(t)):
        for j in range(len(t)):
            lag = abs(t[i] - t[j])
            if j == i or lag > B.LAG_LIMIT:
                continue
            if j < i:
                out[i, :L * M] += np.outer(lag_channels(lag), marks[j]).ravel()
            else:
                out[i, L * M:L * M + L] += lag_channels(lag)
        out[i, L * M + L:] = marks[i]
    return out


class Temporal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = SBETASConfig(T=400.0)
        rng = np.random.default_rng(1)
        cat = simulate(sample_prior(1, rng, cls.cfg)[0], cls.cfg, rng)
        cls.t, cls.m = np.asarray(cat.t), np.asarray(cat.m)

    def test_node_table(self):
        for basis in B.BASES:
            np.testing.assert_allclose(B.node_table(self.t, self.m, 3.0, basis),
                                       naive_nodes(self.t, self.m, 3.0, basis), rtol=1e-10, atol=1e-12)

    def test_magnitude_channels(self):
        m = np.array([3.0, 3.75, 6.0, 9.0])
        bump = B.mark_channels(m, 3.0, "bump")
        np.testing.assert_allclose(bump[[2, 3], -1], 1.0)          # top channel saturates
        np.testing.assert_allclose(B.mark_channels(m, 3.0, "exp")[:, 2], np.exp(m - 3.0))

    def test_pbs_vector(self):
        P = {"mean": np.zeros(B.node_dim("bump")), "scale": np.ones(B.node_dim("bump")),
             "W": np.random.default_rng(0).normal(size=(B.node_dim("bump"), 8)), "b": np.zeros(8)}
        g = naive_nodes(self.t, self.m, 3.0, "bump")
        g[:, :B.n_table("bump")] /= len(self.t) / self.cfg.T
        U = np.sign(g) * np.log1p(np.abs(g))
        expect = np.r_[np.log1p(len(self.t)), (np.sqrt(2 / 8) * np.cos(U @ P["W"])).mean(0)]
        np.testing.assert_allclose(B.pbs(self.t, self.m, P, "bump", self.cfg), expect, rtol=1e-9)

    def test_sb39_ripley(self):
        s = sb39(self.t, self.m, self.cfg.T)
        n = len(self.t)
        for k, w in enumerate(K_LAGS):
            pairs = sum(((self.t > ti) & (self.t <= ti + w)).sum() for ti in self.t)
            self.assertAlmostEqual(s[5 + k], self.cfg.T / n ** 2 * pairs)

    def test_crps(self):
        rng = np.random.default_rng(2)
        draws, truth = rng.normal(size=(3, 200, 2)), rng.normal(size=(3, 2))
        direct = (np.abs(draws - truth[:, None]).mean(1)
                  - 0.5 * np.abs(draws[:, :, None] - draws[:, None]).mean((1, 2)))
        np.testing.assert_allclose(crps(draws, truth), direct, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
