"""Unit tests for the benchmark metrics, baselines (`Wasserstein1DMorpher`, `EvermoreHistFactoryMorpher`), and testbeds.

Verifies exact metric identities, shifted-Gaussian Wasserstein distances,
horizontal peak-shift recovery, `StandardGPInterpolator` uncertainty outputs,
and empirical coverage calibration summaries.
"""

from __future__ import annotations

import unittest

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

import ambientfisher as af
from benchmarks.baselines import EvermoreHistFactoryMorpher, Wasserstein1DMorpher
from benchmarks.metrics import (
    calibration_summary,
    gaussian_crps,
    poisson_deviance,
    total_variation,
    wasserstein1_binned,
    wasserstein2_binned,
)
from benchmarks.testbeds import make_horizontal_shift, make_multi_2d, make_vertical_reweight


class TestBenchmarkMetricsAndBaselines(unittest.TestCase):
    def test_metrics_identity_and_shifted_gaussian_w2(self) -> None:
        edges = np.linspace(-10.0, 10.0, 201)
        centers = 0.5 * (edges[:-1] + edges[1:])
        p0 = np.exp(-0.5 * (centers / 1.0) ** 2)
        p0 /= np.sum(p0)
        p1 = np.exp(-0.5 * ((centers - 2.0) / 1.0) ** 2)
        p1 /= np.sum(p1)

        self.assertAlmostEqual(float(poisson_deviance(100 * p0, 100 * p0)), 0.0, places=10)
        self.assertAlmostEqual(float(total_variation(p0, p0)), 0.0, places=12)
        # W1 and W2 between N(0,1) and N(2,1) are both exactly 2.0
        self.assertAlmostEqual(float(wasserstein1_binned(p0, p1, bin_width=edges[1] - edges[0])), 2.0, delta=0.02)
        self.assertAlmostEqual(float(wasserstein2_binned(p0, p1, bin_edges=edges)), 2.0, delta=0.03)

    def test_wasserstein_1d_morpher_recovers_large_horizontal_shift(self) -> None:
        tb = make_horizontal_shift(delta_over_sigma=2.0)
        anc = tb.anchor_templates()
        w2 = Wasserstein1DMorpher(anc[0], [anc[1]], [anc[2]], tb.bin_edges, blend="c2")
        pred_mid = w2.predict(np.array([[0.5]]))[0]
        true_mid = tb.truth_fn(np.array([0.5]))
        # Horizontal OT morpher recovers shifted peak tightly (TV << 0.05)
        self.assertLess(float(total_variation(true_mid, pred_mid)), 0.05)
        # Strictly non-negative
        self.assertGreaterEqual(float(np.min(pred_mid)), 0.0)

    def test_standard_gp_return_std(self) -> None:
        tb = make_vertical_reweight()
        anc = tb.anchor_templates()
        sgp = af.StandardGPInterpolator(tb.anchor_alphas, anc, variance=10.0, noise=1e-4)
        mu, std = sgp.predict(np.array([[0.5], [1.5]]), return_std=True)
        self.assertEqual(mu.shape, (2, anc.shape[1]))
        self.assertEqual(std.shape, (2, anc.shape[1]))
        self.assertTrue(np.all(np.asarray(std) >= 0.0))

    def test_evermore_and_calibration_summary(self) -> None:
        tb = make_multi_2d(interacting=False, mesh="star")
        anc = tb.anchor_templates()
        evm_m = EvermoreHistFactoryMorpher(anc[0], [anc[1], anc[3]], [anc[2], anc[4]])
        out = evm_m.predict(tb.query_splits["interior"])
        self.assertEqual(out.shape, (len(tb.query_splits["interior"]), anc.shape[1]))

        rng = np.random.default_rng(0)
        mean = np.full((200, 10), 20.0)
        std = np.full((200, 10), 2.0)
        truth = mean + rng.normal(scale=2.0, size=mean.shape)
        cal = calibration_summary(truth, mean, std)
        self.assertAlmostEqual(cal["cov68"], 0.68, delta=0.05)
        self.assertAlmostEqual(cal["cov95"], 0.95, delta=0.03)
        self.assertGreater(float(np.mean(gaussian_crps(truth, mean, std))), 0.0)


if __name__ == "__main__":
    unittest.main()
