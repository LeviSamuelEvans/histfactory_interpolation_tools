"""Verification tests for HistFactory v2 upgrades.

Covers:
1. Pure-JAX differentiable 1D Wasserstein-2 horizontal morphing (`WassersteinMorpher`, `wasserstein_morph_jax`).
2. Pure-JAX differentiable `TangentGPInterpolator` (Cholesky dual-weight backend, Matérn Hessians, joint posterior draws).
3. Composable `evermore` effects and modifiers (shared-NP `C2NormEffect` + `HistoSys` with exact zero shape-norm leakage).
4. Barlow-Beeston / Laplace epistemic variance likelihood propagation (`epistemic_poisson_nll`), including empty-bin and high-count limits.
"""

from __future__ import annotations

import unittest

import evermore as evm
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

import ambientfisher as af


def _make_shift_templates():
    edges = np.linspace(-8.0, 8.0, 33)
    centers = 0.5 * (edges[:-1] + edges[1:])

    def family(theta: float) -> np.ndarray:
        peak = np.exp(-0.5 * ((centers - 1.8 * theta) / 1.1) ** 2)
        peak /= np.sum(peak)
        bg = np.full_like(centers, 1.0 / len(centers))
        return (400.0 * np.exp(0.12 * theta)) * (0.95 * peak + 0.05 * bg)

    return edges, family(0.0), family(+1.0), family(-1.0), family


class TestWassersteinJAX(unittest.TestCase):
    def test_shift_recovery_positivity_normalization_and_autodiff(self) -> None:
        edges, nom, up, down, family = _make_shift_templates()
        wm = af.WassersteinMorpher(nom, up, down, bin_edges=edges, blend="c2", yield_mode="c2_exp")

        # Interior (+0.5) and extrapolated (+2.0) shifted peaks recovered cleanly
        for th in (0.0, 0.5, 1.0, 2.0, -1.5):
            pred = wm.predict(th)
            shape = wm.predict_shape(th)
            truth = family(th)
            self.assertTrue(np.all(pred > 0.0))
            self.assertAlmostEqual(float(np.sum(shape)), 1.0, places=12)
            # Shape TV stays small even at +2.0 sigma (3.6 units > 3x width, with 5% static bg)
            tv = 0.5 * float(np.sum(np.abs(shape - truth / np.sum(truth))))
            self.assertLess(tv, 0.05)

        # JAX jit + grad + hessian are finite and match central finite differences
        obs = jnp.asarray(family(0.6), dtype=jnp.float64)

        @jax.jit
        def loss(a):
            lam = wm.predict_jax(a)
            return af.epistemic_poisson_nll(obs, lam, mode="none")

        g_fn = jax.jit(jax.grad(loss))
        h_fn = jax.jit(jax.hessian(loss))
        for th in (-1.5, -1.0, 0.0, 0.6, 1.0, 2.0):
            a = jnp.asarray(th, dtype=jnp.float64)
            g_ad = float(g_fn(a))
            h_ad = float(h_fn(a))
            self.assertTrue(np.isfinite(g_ad) and np.isfinite(h_ad))
            eps = 1e-5
            g_fd = float((loss(a + eps) - loss(a - eps)) / (2.0 * eps))
            np.testing.assert_allclose(g_ad, g_fd, rtol=1e-4, atol=1e-4)

    def test_tiny_cell_mass_and_tail_score(self) -> None:
        sparse = np.zeros(13)
        sparse[[0, 6, 12]] = [1e13, 1.0, 1e13]
        parameter = evm.NormalParameter(value=jnp.asarray(0.0))
        morpher = af.WassersteinMorpher(sparse, sparse, sparse)
        modifier = af.WassersteinShapeEffect(parameter, sparse, sparse, sparse)
        for result in (morpher.predict(0.0), modifier(jnp.asarray(sparse))):
            self.assertAlmostEqual(float(result[6]), 0.840423109224, places=11)

        edges = np.array([-3., -2., -1., 0., .2, .20021, 1., 1. + 1e-13, 2., 3., 4.])
        tiny_bin = np.eye(len(edges) - 1)[4]
        morpher = af.WassersteinMorpher(tiny_bin, tiny_bin, tiny_bin, bin_edges=edges)
        from scipy.special import ndtr
        h = morpher.smooth_width
        density = (ndtr((.20021 - 1.) / h) - ndtr((.2 - 1.) / h)) / .00021
        np.testing.assert_allclose(morpher.predict(0.)[6], np.diff(edges)[6] * density, rtol=1e-10, atol=0)

        # On CPUs flushing subnormal Phi to zero, I(z) must still decrease into the tail.
        edges = np.r_[0., .15, 37. + np.arange(600) * .002, 40.]
        anchor = np.eye(1, len(edges) - 1)[0]
        morpher = af.WassersteinMorpher(anchor, anchor, anchor, bin_edges=edges,
                                        smooth=1. / np.median(np.diff(edges)))
        self.assertTrue(np.all(morpher.predict(0.) > 0.))

        nom, up, down = 1e5 * np.eye(9)[[3, 4, 2]]
        morpher = af.WassersteinMorpher(nom, up, down)
        obs = jnp.eye(9)[0]
        score = jax.grad(lambda a: af.epistemic_poisson_nll(obs, morpher.predict_jax(a)))
        for alpha in (-0.50503130 - 1e-8, -0.50503130 + 1e-8):
            self.assertAlmostEqual(float(score(alpha)), 77.29579, places=4)
        parameter = evm.NormalParameter(value=jnp.asarray(3.0))
        modifier = af.WassersteinShapeEffect(parameter, nom, up, down)
        tail = morpher.predict(3.0)[3]
        self.assertGreater(tail, 0.0)
        np.testing.assert_allclose(modifier(jnp.asarray(nom))[3], tail, rtol=1e-12, atol=0)

    def test_functional_wasserstein_matches_class(self) -> None:
        edges, nom, up, down, _ = _make_shift_templates()
        wm = af.WassersteinMorpher(nom, up, down, bin_edges=edges)
        p_cls = wm.predict_jax(0.75)
        p_fn = af.wasserstein_morph_jax(nom, up, down, edges, 0.75)
        np.testing.assert_allclose(np.asarray(p_cls), np.asarray(p_fn), atol=1e-12)

    def test_public_wasserstein_default_converges_on_40bin_shift_crossover(self) -> None:
        from benchmarks.metrics import poisson_deviance
        from benchmarks.testbeds import make_horizontal_shift

        tb = make_horizontal_shift(0.75)
        nom = tb.truth_fn(np.array([0.0]))
        up = tb.truth_fn(np.array([1.0]))
        dn = tb.truth_fn(np.array([-1.0]))
        q_int = tb.query_splits["interior"]
        y_int = [tb.truth_fn(a) for a in q_int]

        wm_def = af.WassersteinMorpher(nom, up, dn, bin_edges=tb.bin_edges)
        geo = af.GeodesicMorpher(nom, up, dn, blend="c2", yield_mode="c2_exp")

        dev_def = float(np.mean([poisson_deviance(yt, wm_def.predict(a[0])) for yt, a in zip(y_int, q_int)]))
        dev_geo = float(np.mean([poisson_deviance(yt, geo.predict(a[0])) for yt, a in zip(y_int, q_int)]))

        # Exact cell-integrated Wasserstein morpher must beat Geodesic at Delta/sigma=0.75
        self.assertLess(dev_def, dev_geo)
        self.assertLess(dev_def, 0.25)

        # 1. Sparse interior populated bin between two large peaks matches the exact
        #    smooth=0.2 Gaussian-convolved bin mass (~8.4042 out of 10) to machine precision
        sparse_mid = np.array([10000.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10000.0])
        wm_sparse = af.WassersteinMorpher(sparse_mid, sparse_mid, sparse_mid)
        pred_sparse = wm_sparse.predict(0.0)
        self.assertAlmostEqual(float(pred_sparse[4]), 8.404231, places=4)
        a0 = evm.NormalParameter(value=jnp.asarray(0.0, dtype=jnp.float64))
        mod_sparse = af.WassersteinShapeEffect(a0, sparse_mid, sparse_mid, sparse_mid)
        out_mod_sparse = mod_sparse(jnp.asarray(sparse_mid, dtype=jnp.float64))
        self.assertAlmostEqual(float(out_mod_sparse[4]), 8.404231, places=4)

        # 2. Exact analytical cell integration preserves a flat 1,000-bin interior identically
        flat_1000 = np.ones(1000, dtype=float)
        wm_flat = af.WassersteinMorpher(flat_1000, flat_1000, flat_1000)
        pred_flat = wm_flat.predict(0.0)
        np.testing.assert_allclose(pred_flat[5:-5], 1.0, rtol=1e-12, atol=1e-12)


class TestTangentGPJAX(unittest.TestCase):
    def test_joint_posterior_samples(self) -> None:
        templates = [[4., 6.], [8., 5.], [6., 3.]]
        gp = af.TangentGPInterpolator([0., 1., -1.], templates, noise=0., jitter=0.)
        draws = gp.sample([0.4, 0.41, 0.4, -1.], n_samples=500, seed=3)
        np.testing.assert_array_equal(draws[:, 0], draws[:, 2])
        np.testing.assert_array_equal(draws[:, 3], np.broadcast_to(draws[0, 3], (500, 2)))
        np.testing.assert_allclose(draws[0, 3], templates[-1], atol=1e-12)
        yields = draws[:, :2].sum(axis=2)
        shapes = draws[:, :2, 0] / yields
        for values in (np.log(yields), shapes):
            self.assertGreater(np.corrcoef(values.T)[0, 1], 0.995)

    def test_coherent_variance_at_training_points(self) -> None:
        templates = np.array([[4., 6.], [8., 5.], [6., 3.]])
        hist = jnp.asarray(templates[0])
        for options in (dict(noise=0., jitter=0.), {}):
            gp = af.TangentGPInterpolator([0., 1., -1.], templates, **options)
            z = jnp.ones(gp.n_epistemic_modes())
            def prediction(alpha, shift):
                modifier = af.TangentGPModifier((evm.NormalParameter(value=alpha),), gp)
                return modifier.predict_with_nuisances(hist, shift)
            for a, template in zip([0., 1., -1.], templates):
                if options:
                    np.testing.assert_array_equal(prediction(a, z), prediction(a, 0*z))
                    np.testing.assert_allclose(prediction(a, z), template, atol=1e-12)
                    self.assertTrue(np.all(np.isfinite(jax.jacfwd(prediction)(a, 0*z))))
                else:
                    eps = 1e-5
                    hess = jax.jacfwd(jax.jacfwd(prediction))(a, z)
                    fd = (prediction(a + eps, z) - 2*prediction(a, z) + prediction(a - eps, z)) / eps**2
                    np.testing.assert_allclose(hess, fd, rtol=1e-3, atol=1e-3)

    def test_jax_predictor_matches_gpjax_across_kernels_and_autodiff(self) -> None:
        anchors = np.array([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
        x = np.linspace(0.0, 10.0, 16)
        u = (x - 5.0) / 5.0
        base = 30.0 * np.exp(-0.5 * ((x - 5.0) / 2.0) ** 2) + 5.0
        templates = [
            base * np.exp(0.25 * a[0] * u - 0.18 * a[1] * (u ** 2 - 0.3) + 0.1 * a[0])
            for a in anchors
        ]
        q_pt = np.array([0.7, -0.55])

        for kernel in ("rbf", "matern32", "matern52", "additive_rbf", "additive_matern52"):
            for mean in ("zero", "linear"):
                for ymode in ("log_gp", "shape_only"):
                    tgp = af.TangentGPInterpolator(
                        anchors,
                        templates,
                        kernel=kernel,
                        lengthscale=1.3,
                        noise=1e-6,
                        mean=mean,
                        yield_mode=ymode,
                    )
                    mu_np, std_np = tgp.predict(q_pt, return_std=True)
                    mu_jx, var_jx = tgp.predict_jax(jnp.asarray(q_pt), return_var=True)
                    np.testing.assert_allclose(np.asarray(mu_jx), mu_np, rtol=1e-5, atol=1e-6)
                    # GPJax adds 1e-6 test-point jitter to K_** while pure-JAX is exact
                    np.testing.assert_allclose(np.sqrt(np.asarray(var_jx)), std_np, rtol=5e-4, atol=1e-5)

        # Verify jit + grad + hessian on RBF linear TangentGP
        tgp = af.TangentGPInterpolator(anchors, templates, kernel="rbf", mean="linear", yield_mode="log_gp")
        obs = jnp.asarray(templates[0], dtype=jnp.float64)

        @jax.jit
        def nll(a_vec):
            mu, var = tgp.predict_jax(a_vec, return_var=True)
            return af.epistemic_poisson_nll(obs, mu, var, mode="laplace")

        a = jnp.asarray(q_pt, dtype=jnp.float64)
        g = np.asarray(jax.grad(nll)(a))
        H = np.asarray(jax.hessian(nll)(a))
        self.assertEqual(g.shape, (2,))
        self.assertEqual(H.shape, (2, 2))
        self.assertTrue(np.all(np.isfinite(g)) and np.all(np.isfinite(H)))
        # Finite-difference gradient agreement
        eps = 1e-5
        for k in range(2):
            e = jnp.zeros(2).at[k].set(eps)
            g_fd = float((nll(a + e) - nll(a - e)) / (2.0 * eps))
            self.assertAlmostEqual(float(g[k]), g_fd, delta=1e-4)

    def test_matern_hessians_at_training_anchors_match_finite_differences(self) -> None:
        anchors = np.array([[0.0], [1.0], [-1.0]])
        templates = [np.array([50.0, 50.0]), np.array([70.0, 40.0]), np.array([35.0, 60.0])]
        for kernel in ("matern52", "matern32", "additive_matern52", "additive_matern32"):
            tgp = af.TangentGPInterpolator(
                anchors, templates, kernel=kernel, lengthscale=1.2, noise=1e-6, mean="linear"
            )
            f0 = lambda a: tgp.predict_jax(a)[0]
            a_anc = jnp.asarray([0.0], dtype=jnp.float64)
            h_ad = float(jax.hessian(f0)(a_anc)[0, 0])
            eps = 1e-4
            h_fd = float((f0(a_anc + eps) - 2.0 * f0(a_anc) + f0(a_anc - eps)) / (eps * eps))
            self.assertTrue(np.isfinite(h_ad))
            np.testing.assert_allclose(h_ad, h_fd, rtol=1e-3, atol=1e-3)

    def test_xgrid_shape_only_constant_yield_and_jitter_controls(self) -> None:
        # 1. Non-unit x_grid (dx = 0.2) must preserve hist total in shape_only mode
        x_grid = np.array([0.0, 0.2])
        anchors = np.array([[0.0], [1.0], [-1.0]])
        const_t = [np.array([2.0, 3.0]), np.array([2.0, 3.0]), np.array([2.0, 3.0])]
        tgp_const = af.TangentGPInterpolator(anchors, const_t, x_grid=x_grid, kernel="rbf")
        a_p = evm.NormalParameter(value=jnp.asarray(0.0, dtype=jnp.float64))

        mod_so = af.TangentGPModifier((a_p,), tgp_const, mode="shape_only")
        out_so = mod_so(jnp.asarray([2.0, 3.0], dtype=jnp.float64))
        np.testing.assert_allclose(np.asarray(out_so), np.array([2.0, 3.0]), atol=1e-10)

        # Constant shape + constant yield -> 0 epistemic modes; empty epistemic_parameters works
        self.assertEqual(tgp_const.n_epistemic_modes("full"), 0)
        mod_empty_ep = af.TangentGPModifier((a_p,), tgp_const, mode="full", epistemic_parameters=())
        out_empty = mod_empty_ep(jnp.asarray([2.0, 3.0], dtype=jnp.float64))
        np.testing.assert_allclose(np.asarray(out_empty), np.array([2.0, 3.0]), atol=1e-10)

        # 2. Varying shape + constant total yield -> n_epistemic_modes("full") == rank (not rank+1)
        const_y = [np.array([50.0, 50.0]), np.array([70.0, 30.0]), np.array([30.0, 70.0])]
        tgp_cy = af.TangentGPInterpolator(anchors, const_y, kernel="rbf")
        self.assertFalse(tgp_cy.has_yield_gp)
        self.assertEqual(tgp_cy.n_epistemic_modes("full"), tgp_cy.rank)
        ep_cy = tuple(evm.NormalParameter(value=jnp.asarray(0.0, dtype=jnp.float64)) for _ in range(tgp_cy.n_epistemic_modes("full")))
        mod_cy = af.TangentGPModifier((a_p,), tgp_cy, mode="full", epistemic_parameters=ep_cy)
        np.testing.assert_allclose(np.asarray(mod_cy(jnp.asarray(const_y[0]))), const_y[0], atol=1e-6)

        # 3. Configurable jitter allows close noise-free anchors without over-smoothing
        #    AND predict(..., return_std=True), predict_jax, and TangentGPModifier agree identically
        tgp_tight = af.TangentGPInterpolator(
            np.array([[1.0], [1.0001]]),
            [np.array([11000.0, 9000.0]), np.array([9000.0, 11000.0])],
            noise=0.0,
            jitter=1e-12,
        )
        mu_np, std_np = tgp_tight.predict(1.0, return_std=True)
        mu_jx, var_jx = tgp_tight.predict_jax(1.0, return_var=True)
        a_one = evm.NormalParameter(value=jnp.asarray(1.0, dtype=jnp.float64))
        mu_mod, var_mod = af.TangentGPModifier((a_one,), tgp_tight, mode="full").predict_with_var(
            jnp.asarray([11000.0, 9000.0], dtype=jnp.float64)
        )
        np.testing.assert_allclose(np.asarray(mu_jx), [11000.0, 9000.0], rtol=1e-3)
        np.testing.assert_allclose(np.asarray(tgp_tight.predict_jax(1.0001)), [9000.0, 11000.0], rtol=1e-3)
        np.testing.assert_allclose(mu_np, np.asarray(mu_jx), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(std_np, np.sqrt(np.asarray(var_jx)), rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(std_np, np.sqrt(np.asarray(var_mod)), rtol=1e-8, atol=1e-10)
        self.assertLess(float(std_np[0]), 0.01)


class TestEvermoreEffectsAndSharedNP(unittest.TestCase):
    def test_shared_np_drives_both_norm_and_shape_with_zero_leakage(self) -> None:
        x = np.linspace(0.0, 20.0, 20)
        nom = 40.0 * np.exp(-0.5 * ((x - 9.0) / 2.2) ** 2) + 8.0 * np.exp(-0.12 * x)
        up1 = 1.15 * (40.0 * np.exp(-0.5 * ((x - 10.2) / 2.4) ** 2) + 7.0 * np.exp(-0.11 * x))
        dn1 = 0.88 * (40.0 * np.exp(-0.5 * ((x - 8.1) / 2.0) ** 2) + 9.0 * np.exp(-0.13 * x))
        up2 = 1.08 * (40.0 * np.exp(-0.5 * ((x - 9.0) / 3.0) ** 2) + 8.0 * np.exp(-0.12 * x))
        dn2 = 0.93 * (40.0 * np.exp(-0.5 * ((x - 9.0) / 1.6) ** 2) + 8.0 * np.exp(-0.12 * x))

        hist = jnp.asarray(nom, dtype=jnp.float64)
        mu = evm.Parameter(value=jnp.asarray(1.25, dtype=jnp.float64))
        a1 = evm.NormalParameter(value=jnp.asarray(0.7, dtype=jnp.float64))
        a2 = evm.NormalParameter(value=jnp.asarray(-1.3, dtype=jnp.float64))

        # Single-NP GeodesicShapeEffect preserves total yield identically
        shape_effect_1 = af.GeodesicShapeEffect(up_template=up1, down_template=dn1)
        self.assertIsInstance(shape_effect_1, evm.effect.BaseEffect)
        shape_only_1 = evm.Modifier(value=a1.get_value(), effect=shape_effect_1)
        out_shape_1 = shape_only_1(hist)
        self.assertAlmostEqual(float(jnp.sum(out_shape_1)), float(jnp.sum(hist)), places=10)
        self.assertTrue(bool(jnp.all(out_shape_1 >= 0.0)))

        # Shared NPs (a1, a2) driving BOTH C2NormEffect and GeodesicMultiShapeModifier + POI mu
        k1_up, k1_dn = float(np.sum(up1) / np.sum(nom)), float(np.sum(dn1) / np.sum(nom))
        k2_up, k2_dn = float(np.sum(up2) / np.sum(nom)), float(np.sum(dn2) / np.sum(nom))
        norm_effect_1 = af.C2NormEffect(up=k1_up, down=k1_dn)
        self.assertIsInstance(norm_effect_1, evm.effect.BaseEffect)
        norm1 = evm.Modifier(value=a1.get_value(), effect=norm_effect_1)
        norm2 = evm.Modifier(value=a2.get_value(), effect=af.C2NormEffect(up=k2_up, down=k2_dn))
        shape_multi = af.GeodesicMultiShapeModifier(
            parameters=(a1, a2), up_templates=[up1, up2], down_templates=[dn1, dn2], blend="c2"
        )
        full_mod = shape_multi @ norm1 @ norm2 @ mu.scale()
        out_full = nnx.jit(full_mod)(hist)

        # Must match GeodesicMorpher(yield_mode="c2_exp") * mu identically!
        ref_morph = af.GeodesicMorpher(
            nom,
            systematics=[af.Systematic(up1, dn1), af.Systematic(up2, dn2)],
            blend="c2",
            yield_mode="c2_exp",
        )
        ref_out = 1.25 * ref_morph.predict([0.7, -1.3])
        np.testing.assert_allclose(np.asarray(out_full), ref_out, rtol=1e-10, atol=1e-10)

        # Differentiable w.r.t. pytree of evermore parameters via jax.grad & jax.hessian
        def loss_fn(params_vec):
            p_mu = evm.Parameter(value=params_vec[0])
            p_a1 = evm.NormalParameter(value=params_vec[1])
            p_a2 = evm.NormalParameter(value=params_vec[2])
            mod = (
                af.GeodesicMultiShapeModifier((p_a1, p_a2), [up1, up2], [dn1, dn2])
                @ evm.Modifier(p_a1.get_value(), af.C2NormEffect(up=k1_up, down=k1_dn))
                @ evm.Modifier(p_a2.get_value(), af.C2NormEffect(up=k2_up, down=k2_dn))
                @ p_mu.scale()
            )
            return af.epistemic_poisson_nll(hist, mod(hist), mode="none") + p_a1.get_value() ** 2 + p_a2.get_value() ** 2

        v0 = jnp.asarray([1.25, 0.7, -1.3], dtype=jnp.float64)
        g = jax.jit(jax.grad(loss_fn))(v0)
        H = jax.jit(jax.hessian(loss_fn))(v0)
        self.assertTrue(bool(jnp.all(jnp.isfinite(g))) and bool(jnp.all(jnp.isfinite(H))))

    def test_wasserstein_and_tangent_gp_evermore_modifiers_compose_cleanly(self) -> None:
        edges, nom, up, down, _ = _make_shift_templates()
        hist = jnp.asarray(nom, dtype=jnp.float64)
        a = evm.NormalParameter(value=jnp.asarray(1.4, dtype=jnp.float64))
        mu = evm.Parameter(value=jnp.asarray(1.1, dtype=jnp.float64))

        k_up = float(np.sum(up) / np.sum(nom))
        k_dn = float(np.sum(down) / np.sum(nom))
        w_mod = af.WassersteinShapeEffect(a, nom, up, down, bin_edges=edges)
        norm_mod = evm.Modifier(a.get_value(), af.C2NormEffect(up=k_up, down=k_dn))
        out_w = (w_mod @ norm_mod @ mu.scale())(hist)
        self.assertTrue(bool(jnp.all(out_w > 0.0)))
        self.assertAlmostEqual(
            float(jnp.sum(out_w)),
            float(1.1 * np.sum(nom) * (k_up ** 1.4)),
            places=8,
        )

        # TangentGPModifier in both shape_only and full modes
        tgp = af.TangentGPInterpolator(
            np.array([[0.0], [1.0], [-1.0]]), [nom, up, down], kernel="rbf", mean="linear", yield_mode="log_gp"
        )
        tgp_mod_full = af.TangentGPModifier((a,), tgp, mode="full")
        pred_full, var_full = tgp_mod_full.predict_with_var(hist)
        ref_mu, ref_var = tgp.predict_jax(jnp.asarray([1.4]), return_var=True)
        np.testing.assert_allclose(np.asarray(pred_full), np.asarray(ref_mu), atol=1e-10)
        np.testing.assert_allclose(np.asarray(var_full), np.asarray(ref_var), atol=1e-10)

        tgp_mod_shape = af.TangentGPModifier((a,), tgp, mode="shape_only")
        out_shape = (tgp_mod_shape @ norm_mod)(hist)
        self.assertAlmostEqual(float(jnp.sum(out_shape)), float(np.sum(nom) * (k_up ** 1.4)), places=8)

        # Ensure fresh TangentGP can be wrapped inside jax.jit/hessian without tracer leaks
        tgp_fresh = af.TangentGPInterpolator(
            np.array([[0.0], [1.0], [-1.0]]), [nom, up, down], kernel="rbf", mean="linear"
        )

        @jax.jit
        def _jit_nll(v):
            mod = af.TangentGPModifier((evm.NormalParameter(value=v[0]),), tgp_fresh, mode="full")
            mu_b, var_b = mod.predict_with_var(hist)
            return af.epistemic_poisson_nll(hist, mu_b, var_b, mode="laplace")

        v_t = jnp.asarray([0.5], dtype=jnp.float64)
        self.assertTrue(bool(jnp.all(jnp.isfinite(jax.grad(_jit_nll)(v_t)))))
        self.assertTrue(bool(jnp.all(jnp.isfinite(jax.hessian(_jit_nll)(v_t)))))

        # Coherent rank-r epistemic_parameters on TangentGPModifier:
        # at z=0 matches deterministic shape; at z!=0 stays strictly positive & unit shape sum
        n_ep = tgp_fresh.rank + 1
        ep_zeros = tuple(evm.NormalParameter(value=jnp.asarray(0.0, dtype=jnp.float64)) for _ in range(n_ep))
        ep_shifted = tuple(evm.NormalParameter(value=jnp.asarray(1.0, dtype=jnp.float64)) for _ in range(n_ep))
        mod_ep0 = af.TangentGPModifier((a,), tgp_fresh, mode="full", epistemic_parameters=ep_zeros)
        mod_ep1 = af.TangentGPModifier((a,), tgp_fresh, mode="full", epistemic_parameters=ep_shifted)
        out_ep0 = mod_ep0(hist)
        out_ep1 = mod_ep1(hist)
        self.assertTrue(bool(jnp.all(out_ep0 > 0.0)) and bool(jnp.all(out_ep1 > 0.0)))
        # Non-zero shift at alpha=1.4 (away from anchors) actually moves the template
        self.assertGreater(float(jnp.linalg.norm(out_ep1 - out_ep0)), 1e-2)


class TestEpistemicLikelihood(unittest.TestCase):
    def test_extreme_profiled_yields(self) -> None:
        for mode in ("none", "profile", "laplace"):
            def loss(mu, var):
                return af.epistemic_poisson_nll(1e5, mu, var, mode=mode)
            np.testing.assert_allclose(loss(2e-12, 0.), 7490159.880067766, rtol=1e-14)
            self.assertTrue(np.all(np.isfinite(jax.grad(loss, argnums=(0, 1))(2e-12, 0.))))
        self.assertEqual(float(af.epistemic_poisson_nll(0., 1e12, 4e24, mode="profile")), 0.25)
        np.testing.assert_allclose(af.epistemic_poisson_nll(1e-14, 10., 100.), 37.63064046, atol=1e-8)

    def test_reduces_to_poisson_at_zero_var_and_penalizes_variance_gaming(self) -> None:
        obs = jnp.asarray([10.0, 25.0, 15.0, 5.0], dtype=jnp.float64)
        mu = jnp.asarray([12.0, 22.0, 16.0, 6.0], dtype=jnp.float64)
        zero_var = jnp.zeros_like(mu)

        nll_none = float(af.epistemic_poisson_nll(obs, mu, None, mode="none"))
        nll_prof0 = float(af.epistemic_poisson_nll(obs, mu, zero_var, mode="profile"))
        nll_lap0 = float(af.epistemic_poisson_nll(obs, mu, zero_var, mode="laplace"))
        self.assertAlmostEqual(nll_prof0, nll_none, places=12)
        self.assertAlmostEqual(nll_lap0, nll_none, places=12)

        # At exact data match (obs == mu), Laplace Occam term strictly increases with variance
        # (preventing optimizer from gaming parameter-dependent GP variance!)
        nll_at_match_small = float(af.epistemic_poisson_nll(obs, obs, jnp.full_like(obs, 0.1), mode="laplace"))
        nll_at_match_large = float(af.epistemic_poisson_nll(obs, obs, jnp.full_like(obs, 10.0), mode="laplace"))
        self.assertGreater(nll_at_match_large, nll_at_match_small)

        # Under tension (obs != mu), positive epistemic variance softens profiled NLL
        nll_prof_pos = float(af.epistemic_poisson_nll(obs, mu, jnp.full_like(mu, 4.0), mode="profile"))
        self.assertLess(nll_prof_pos, nll_none)

        # Zero-count boundary case (obs == 0):
        # 1. Profile mode at mu=5, var=12.5 (delta^2=0.5, mu*delta^2=2.5>=1): penalty = 1/delta^2 = 2.0
        obs_z = jnp.asarray([0.0], dtype=jnp.float64)
        mu_z = jnp.asarray([5.0], dtype=jnp.float64)
        var_z = jnp.asarray([12.5], dtype=jnp.float64)
        nll_z_prof = float(af.epistemic_poisson_nll(obs_z, mu_z, var_z, mode="profile"))
        self.assertAlmostEqual(nll_z_prof, 2.0, places=6)

        # 2. Laplace mode uses exact marginal integral int_0^inf exp(-gamma*mu)*N(gamma|1,delta^2) dgamma:
        #    at mu=5, var=10 -> 5.73210; var=100 -> 6.61301 (strictly increasing with variance!)
        from scipy.integrate import quad
        for var_val in (0.5, 2.5, 10.0, 100.0, 1e4):
            delta = np.sqrt(var_val) / 5.0
            exact_p, _ = quad(
                lambda g: np.exp(-g * 5.0) * np.exp(-0.5 * ((g - 1.0) / delta) ** 2) / (np.sqrt(2.0 * np.pi) * delta),
                0.0,
                np.inf,
            )
            exact_dev = -2.0 * np.log(exact_p)
            got_dev = float(af.epistemic_poisson_nll(obs_z, mu_z, jnp.asarray([var_val]), mode="laplace"))
            self.assertAlmostEqual(got_dev, exact_dev, places=6)

        dev_10 = float(af.epistemic_poisson_nll(obs_z, mu_z, jnp.asarray([10.0]), mode="laplace"))
        dev_100 = float(af.epistemic_poisson_nll(obs_z, mu_z, jnp.asarray([100.0]), mode="laplace"))
        self.assertGreater(dev_100, dev_10)

        # 3. No NaN gradients at the transition mu == 1, var == 1 (mu * delta^2 == 1) in either mode
        for m_mode in ("profile", "laplace"):
            f_mu = lambda m: af.epistemic_poisson_nll(jnp.asarray([0.0]), jnp.asarray([m]), jnp.asarray([1.0]), mode=m_mode)
            f_v = lambda v: af.epistemic_poisson_nll(jnp.asarray([0.0]), jnp.asarray([1.0]), jnp.asarray([v]), mode=m_mode)
            g_mu = float(jax.grad(f_mu)(jnp.asarray(1.0, dtype=jnp.float64)))
            g_v = float(jax.grad(f_v)(jnp.asarray(1.0, dtype=jnp.float64)))
            self.assertTrue(np.isfinite(g_mu) and np.isfinite(g_v))
            if m_mode == "laplace":
                # Smooth C^inf across mu * delta^2 == 1 -> matches central finite differences
                eps = 1e-5
                g_mu_fd = float((f_mu(1.0 + eps) - f_mu(1.0 - eps)) / (2.0 * eps))
                g_v_fd = float((f_v(1.0 + eps) - f_v(1.0 - eps)) / (2.0 * eps))
                self.assertAlmostEqual(g_mu, g_mu_fd, places=5)
                self.assertAlmostEqual(g_v, g_v_fd, places=5)

        # 4. Exact Hessian at zero epistemic variance v(alpha) = alpha^2 at alpha = 0:
        #    for obs=0, mu=5: d0(5, alpha^2) = 10 - alpha^2 + O(exp(-1/a^2)) -> d2/da2 = -2.0
        for m_mode in ("profile", "laplace"):
            f_v0 = lambda a: af.epistemic_poisson_nll(
                jnp.asarray([0.0]), jnp.asarray([5.0]), jnp.asarray([a * a]), mode=m_mode
            )
            h_ad = float(jax.hessian(f_v0)(jnp.asarray(0.0, dtype=jnp.float64)))
            eps = 1e-4
            h_fd = float((f_v0(eps) - 2.0 * f_v0(0.0) + f_v0(-eps)) / (eps * eps))
            self.assertAlmostEqual(h_ad, -2.0, places=5)
            self.assertAlmostEqual(h_ad, h_fd, places=4)

        # 5. Noiseless two-bin GP fit at training anchors (including roundoff-negative base_var ~ -2.2e-16):
        #    Laplace Hessian matches centered finite differences across both predict_jax and TangentGPModifier
        for ls, obs_arr, anc_pt, tmpls in [
            (1.2, [55.0, 45.0], 0.0, [np.array([50.0, 50.0]), np.array([70.0, 40.0]), np.array([35.0, 60.0])]),
            (0.6, [8.0, 2.0], -1.0, [np.array([5.0, 5.0]), np.array([2.0, 8.0]), np.array([8.0, 2.0])]),
        ]:
            tgp_2b = af.TangentGPInterpolator(
                np.array([[0.0], [1.0], [-1.0]]),
                tmpls,
                kernel="rbf",
                lengthscale=ls,
                noise=0.0,
                jitter=0.0,
                mean="linear",
            )
            obs_2b = jnp.asarray(obs_arr, dtype=jnp.float64)
            nom_2b = jnp.asarray(tmpls[0], dtype=jnp.float64)

            def nll_2b_jax(a, _tgp=tgp_2b, _obs=obs_2b):
                mu_b, var_b = _tgp.predict_jax(jnp.asarray([a]), return_var=True)
                return af.epistemic_poisson_nll(_obs, mu_b, var_b, mode="laplace") + a * a

            def nll_2b_mod(a, _tgp=tgp_2b, _obs=obs_2b, _nom=nom_2b):
                p = evm.NormalParameter(value=a)
                mu_b, var_b = af.TangentGPModifier((p,), _tgp, mode="full").predict_with_var(_nom)
                return af.epistemic_poisson_nll(_obs, mu_b, var_b, mode="laplace") + a * a

            eps = 1e-4
            a_j = jnp.asarray(anc_pt, dtype=jnp.float64)
            for fn in (nll_2b_jax, nll_2b_mod):
                h_ad = float(jax.hessian(fn)(a_j))
                h_fd = float((fn(anc_pt + eps) - 2.0 * fn(anc_pt) + fn(anc_pt - eps)) / (eps * eps))
                np.testing.assert_allclose(h_ad, h_fd, rtol=1e-3, atol=1e-3)

        # 6. High-count cancellation resistance: n=1.05e8, mu=1e8, delta=2 (var=4e16) -> profile dev = 0.000625
        dev_hi = float(
            af.epistemic_poisson_nll(
                jnp.asarray([1.05e8], dtype=jnp.float64),
                jnp.asarray([1.0e8], dtype=jnp.float64),
                jnp.asarray([4.0e16], dtype=jnp.float64),
                mode="profile",
            )
        )
        self.assertAlmostEqual(dev_hi, 0.000625, places=7)

        # 7. Extreme empty-bin input mu=3e12, delta^2=9e-13 (mu*delta^2 = 2.7 > 1): strictly positive & finite
        mu_ext = jnp.asarray([3.0e12], dtype=jnp.float64)
        var_ext = jnp.asarray([9.0e-13 * (3.0e12 ** 2)], dtype=jnp.float64)
        dev_ext = float(af.epistemic_poisson_nll(jnp.asarray([0.0]), mu_ext, var_ext, mode="laplace"))
        self.assertTrue(np.isfinite(dev_ext))
        self.assertGreater(dev_ext, 1.0e12)


if __name__ == "__main__":
    unittest.main()
