"""The O(nQ) likelihood used by the MCMC reference agrees with the exact O(n^2) likelihood.

Tolerance: 1e-6 nats in absolute terms, against a design bound of about n * 1e-10. An error this
small is invisible to a Metropolis ratio (log-ratio errors are compared with O(1) differences).
"""
import sys
import unittest
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from fast_loglik import L_NEAR, _nodes, loglik, loglik_exact, loglik_fast   # noqa: E402
from model import SBETASConfig, loglik as loglik_py, sample_prior, simulate  # noqa: E402

CORNERS = [(0.2, 0.3, 1.0, 1e-6, 1.0001), (0.2, 0.3, 1.0, 10.0, 1.0001),
           (0.2, 0.2, 1.5, 1e-6, 10.0), (0.2, 0.2, 1.5, 10.0, 10.0),
           (0.05, 0.9, 0.05, 1e-3, 1.05), (0.3, 0.05, 2.3, 5.0, 2.0)]


class FastLoglik(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = SBETASConfig()
        rng = np.random.default_rng(20261005)
        cls.cats = []
        for nstar_hi in (0.5, 0.8, 0.95):                 # small to large catalogues
            while True:
                th = sample_prior(1, rng, cls.cfg)[0]
                if th[1] * cls.cfg.beta / (cls.cfg.beta - th[2]) < nstar_hi:
                    cat = simulate(th, cls.cfg, rng)
                    if 100 < len(cat) < 6000:
                        cls.cats.append(cat); break
        cls.thetas = list(sample_prior(20, rng, cls.cfg)) + [np.array(q) for q in CORNERS]

    def test_kernel_relative_error(self):
        for p in (1.0001, 1.5, 3.0, 10.0):
            for c in (1e-8, 1e-2, 10.0):
                a, b = L_NEAR + c, self.cfg.T + c
                s, w = _nodes(p, a, b)
                x = np.geomspace(a, b, 3000)
                rel = np.abs((w * np.exp(-np.outer(x, s))).sum(1) * x ** p - 1)
                self.assertLess(rel.max(), 1e-9, (p, c))

    def test_numba_exact_matches_reference(self):
        cat = self.cats[0]
        for th in self.thetas[:5]:
            a = loglik_py(th, cat.t, cat.m, self.cfg)
            b = loglik_exact(*th, cat.t, cat.m, self.cfg.T, self.cfg.m0)
            self.assertAlmostEqual(a, b, delta=1e-8 * max(1.0, abs(a)))

    def test_fast_matches_exact(self):
        for cat in self.cats:
            for th in self.thetas:
                a = loglik_exact(*th, cat.t, cat.m, self.cfg.T, self.cfg.m0)
                b = loglik_fast(*th, cat.t, cat.m, self.cfg.T, self.cfg.m0)
                self.assertLess(abs(a - b), 1e-6, (len(cat), th))

    def test_unit_map_and_batch_posterior(self):
        import parameterization as P
        from fast_loglik import logpost_unit_batch, theta_from_unit
        U = np.random.default_rng(3).uniform(0, 1, (40, 5))
        np.testing.assert_allclose(theta_from_unit(U, self.cfg.beta),
                                   P.theta_from_unit(U, self.cfg.beta), rtol=1e-12)
        cat = self.cats[0]
        lp = logpost_unit_batch(U, cat.t, cat.m, self.cfg.T, self.cfg.m0, self.cfg.beta)
        ref = [loglik_exact(*th, cat.t, cat.m, self.cfg.T, self.cfg.m0)
               for th in theta_from_unit(U, self.cfg.beta)]
        np.testing.assert_allclose(lp, ref, atol=1e-6)
        U[0, 2] = 1.1
        self.assertEqual(logpost_unit_batch(U[:1], cat.t, cat.m, self.cfg.T, self.cfg.m0,
                                            self.cfg.beta)[0], -np.inf)

    def test_invalid_region(self):
        cat = self.cats[0]
        for th in ((0.1, 0.5, 2.5, 1.0, 1.5), (0.1, 0.9, 1.5, 1.0, 1.5), (0.1, 0.5, 1.0, 1.0, 1.0)):
            self.assertEqual(loglik(th, cat.t, cat.m, self.cfg.T, self.cfg.m0, self.cfg.beta),
                             -np.inf)


if __name__ == "__main__":
    unittest.main()
