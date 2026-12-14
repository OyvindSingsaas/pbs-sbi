"""Tests for the California simulator: prior, background density, detection, simulation."""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import california as C                                                       # noqa: E402


class TestPrior(unittest.TestCase):
    def test_round_trip_and_bounds(self):
        rng = np.random.default_rng(1)
        th = C.sample_prior(2000, rng)
        u = C.unit_from_theta(th)
        self.assertTrue(np.all((u >= 0) & (u <= 1)))
        np.testing.assert_allclose(C.theta_from_unit(u), th, rtol=1e-10)
        z = C.sampling_from_theta(th)
        self.assertLess(z[:, C._NSTAR_AT].max(), 0.95 + 1e-12)
        b = th[:, 1] / C.LN10
        self.assertGreaterEqual(b.min(), 0.8); self.assertLessEqual(b.max(), 1.3)


@unittest.skipUnless(C.BACKGROUND.exists(), "run `python src/california.py background` first")
class TestBackground(unittest.TestCase):
    def setUp(self):
        self.bg = C.background()

    def test_density_integrates_to_one(self):
        nx, ny = 700, 500
        gx = C.LON[0] + (np.arange(nx) + 0.5) * (C.LON[1] - C.LON[0]) / nx
        gy = C.LAT[0] + (np.arange(ny) + 0.5) * (C.LAT[1] - C.LAT[0]) / ny
        X, Y = np.meshgrid(gx, gy)
        dens = np.exp(self.bg.log_pdf(np.column_stack([X.ravel(), Y.ravel()])))
        area = (C.LON[1] - C.LON[0]) * (C.LAT[1] - C.LAT[0]) / (nx * ny)
        self.assertAlmostEqual(float(dens.sum() * area), 1.0, delta=0.01)

    def test_sampler_follows_density(self):
        """Cell frequencies of 200k samples against the density integrated over 1-degree cells."""
        rng = np.random.default_rng(2)
        s = self.bg.sample(200_000, rng)
        self.assertTrue(np.all(C._inside(s[:, 0], s[:, 1])))
        ex, ey = np.arange(C.LON[0], C.LON[1] + 1e-9, 1.0), np.arange(C.LAT[0], C.LAT[1] + 1e-9, 1.0)
        obs, _, _ = np.histogram2d(s[:, 0], s[:, 1], bins=[ex, ey])
        k = 40                                      # quadrature points per cell side
        exp = np.zeros_like(obs)
        for i in range(len(ex) - 1):
            for j in range(len(ey) - 1):
                gx = ex[i] + (np.arange(k) + 0.5) / k
                gy = ey[j] + (np.arange(k) + 0.5) / k
                X, Y = np.meshgrid(gx, gy)
                exp[i, j] = np.exp(self.bg.log_pdf(np.column_stack([X.ravel(), Y.ravel()]))).mean()
        exp *= len(s) / exp.sum()
        z = (obs - exp) / np.sqrt(np.maximum(exp, 1.0))
        self.assertLess(np.abs(z).max(), 5.0)

    def test_floor_bounds_log_density(self):
        rng = np.random.default_rng(6)
        x = np.column_stack([rng.uniform(*C.LON, 50_000), rng.uniform(*C.LAT, 50_000)])
        lo = self.bg.log_pdf(x)
        self.assertGreaterEqual(lo.min(), np.log(C.FLOOR / C.AREA) - 1e-9)

    def test_bandwidth_inside_grid(self):
        with np.load(C.BACKGROUND) as z:
            self.assertEqual(int(z["n_background"]), 7510)
            self.assertGreater(float(z["h"]), z["grid"][0])
            self.assertLess(float(z["h"]), z["grid"][-1])


class TestDetection(unittest.TestCase):
    def test_threshold_matches_brute_force(self):
        rng = np.random.default_rng(3)
        n = 400
        t = np.sort(rng.uniform(0, 1.0, n))
        lon, lat = rng.uniform(0, 1.5, n), rng.uniform(0, 1.5, n)
        m = 3.0 + rng.exponential(0.5, n)
        dt0 = 0.01
        m_th, has = C.detection_threshold(t, lon, lat, m, dt0, C.DR0)
        for i in range(n):
            near = [j for j in range(i) if t[i] - t[j] <= dt0
                    and (lon[i] - lon[j]) ** 2 + (lat[i] - lat[j]) ** 2 <= C.DR0 ** 2]
            self.assertEqual(bool(has[i]), bool(near))
            if near:
                self.assertEqual(m_th[i], max(m[j] for j in near))

    def test_probability(self):
        m = np.array([3.0, 4.0, 4.0, 4.3])
        m_th = np.array([-np.inf, 4.0, 4.3, 4.0])
        has = np.array([False, True, True, True])
        p = C.detection_probability(m, m_th, has)
        np.testing.assert_allclose(p, [1.0, 0.5, ndtr(-1.0), ndtr(1.0)])


class TestSimulate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not C.BACKGROUND.exists():
            raise unittest.SkipTest("background not built")
        z = np.array([0.15, 1.06 * C.LN10, 0.6, 2.0, 1.1, 0.002, 2e-6, 1.6, 1.6, 30.0 / C.SEC])
        cls.theta = C.theta_from_sampling(z)[0]
        cls.cat = C.simulate(cls.theta, np.random.default_rng(4))

    def test_reproducible(self):
        again = C.simulate(self.theta, np.random.default_rng(4))
        np.testing.assert_array_equal(again.t, self.cat.t)
        np.testing.assert_array_equal(again.m, self.cat.m)

    def test_catalogue_invariants(self):
        cat = self.cat
        self.assertTrue(np.all(np.diff(cat.t) >= 0))
        self.assertTrue(np.all((cat.t >= 0) & (cat.t <= C.T_TARGET)))
        self.assertTrue(np.all(C._inside(cat.x[:, 0], cat.x[:, 1])))
        self.assertGreaterEqual(cat.m.min(), C.M0)

    def test_fixed_events_present_and_only_large(self):
        ft, fx, fy, fm = C.fixed_events()
        self.assertEqual(len(fm), 6)
        big = self.cat.m >= C.COND_MC
        self.assertEqual(int(big.sum()), 6)
        np.testing.assert_allclose(np.sort(self.cat.t[big]), np.sort(ft - C.T_BURN))
        np.testing.assert_allclose(np.sort(self.cat.m[big]), np.sort(fm))

    def test_marks_truncated_gr(self):
        rng = np.random.default_rng(5)
        beta = 2.44
        m = C._marks(400_000, beta, rng)
        D = C.COND_MC - C.M0
        mean = 1 / beta - D * np.exp(-beta * D) / -np.expm1(-beta * D)
        self.assertAlmostEqual(float((m - C.M0).mean()), mean, delta=0.003)
        self.assertLess(m.max(), C.COND_MC)


class TestObserved(unittest.TestCase):
    def test_size(self):
        obs = C.observed()
        self.assertEqual(len(obs.t), C.N_OBS)
        self.assertTrue(np.all(np.diff(obs.t) >= 0))


class TestPairEngine(unittest.TestCase):
    def test_node_table_matches_reference(self):
        from pair_engine import BasisConfig, node_table, reference_node_table, KERNEL_CUT
        rng = np.random.default_rng(7)
        n = 150
        t = np.sort(rng.uniform(0, 400.0, n))
        x = rng.uniform(0, 0.8, (n, 2))
        m = 3.0 + rng.exponential(0.5, n)
        lu = rng.normal(size=n)
        for cfg in (BasisConfig(), BasisConfig(r_tail=False, t_tail=False)):
            g, rows, _ = node_table(t, x, m, 3.0, cfg, log_u=lu)
            ref = reference_node_table(t, x, m, 3.0, cfg, log_u=lu)
            np.testing.assert_allclose(g, ref[rows], atol=n * KERNEL_CUT * 10, rtol=1e-10)


class TestScore(unittest.TestCase):
    def test_shared_reference_crps(self):
        from npe import crps, crps_shared_reference
        rng = np.random.default_rng(8)
        ref, y = rng.normal(size=(500, 3)), rng.normal(size=(40, 3))
        direct = crps(np.repeat(ref[None], len(y), 0), y)
        np.testing.assert_allclose(crps_shared_reference(y, ref), direct, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
