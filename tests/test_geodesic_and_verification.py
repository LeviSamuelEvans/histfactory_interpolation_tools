"""Verification suite for spherical geodesic, Fréchet simplex, and Tangent-GP algorithms.

Covers gnomonic vs `Log`/`Exp` geometry, shared-edge continuity repairs on the
5-anchor Poisson cross, the 1D Gaussian analytic variance counterexample,
two-sided smoothness hierarchies (`slerp`, `quadratic`, `c1`, `c2`), multi-NP
parallel transport holonomy, and `TangentGPInterpolator` manifold constraints.

Run with:
    `.pixi/envs/default/bin/python -m unittest discover -s tests -v`
"""

from __future__ import annotations

import math
import unittest

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

import ambientfisher as af


def _poisson_pdf(nu: float):
    def pdf(n_obs):
        n = np.asarray(n_obs, dtype=float)
        lg = np.vectorize(math.lgamma)(n + 1.0)
        return np.exp(n * np.log(nu) - nu - lg)

    return pdf


class TestSection7AlgebraAndGeometry(unittest.TestCase):
    """Verify gnomonic projection identities, vertex recovery, `Log`/`Exp` plane departure, and midpoint speeds."""

    def setUp(self) -> None:
        self.p0 = np.array([0.82, 0.12, 0.06])
        self.p1 = np.array([0.08, 0.82, 0.10])
        self.p2 = np.array([0.18, 0.12, 0.70])
        self.qs = np.sqrt(np.stack([self.p0, self.p1, self.p2], axis=0))
        self.lam = np.array([0.20, 0.35, 0.45])

    def test_direct_gnomonic_matches_tan_beta_tangents_and_extrinsic(self) -> None:
        p_direct = af.direct_gnomonic(self.qs, self.lam, reference=self.qs[0])

        # tan(beta_i) * u_i construction from Section 2
        z = np.zeros_like(self.qs[0])
        for i in (1, 2):
            a_i = float(np.dot(self.qs[0], self.qs[i]))
            beta_i = math.acos(a_i)
            u_i = (self.qs[i] - a_i * self.qs[0]) / math.sin(beta_i)
            z += self.lam[i] * math.tan(beta_i) * u_i
        r = math.atan(float(np.linalg.norm(z)))
        q_tan = math.cos(r) * self.qs[0] + math.sin(r) * (z / np.linalg.norm(z))
        p_tan = q_tan ** 2

        self.assertLess(np.max(np.abs(p_direct - p_tan)), 1e-14)
        np.testing.assert_allclose(
            p_direct, np.array([0.237209, 0.395277, 0.367514]), atol=1e-6
        )

        # Also check AmbientFisherInterpolator extrinsic vs intrinsic agree
        anchors = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        x_grid = np.array([0.0, 1.0, 2.0])
        interp = af.AmbientFisherInterpolator(
            anchors, [self.p0, self.p1, self.p2], x_grid, reference=0
        )
        alpha = self.lam[0] * anchors[0] + self.lam[1] * anchors[1] + self.lam[2] * anchors[2]
        p_intr = interp.predict_intrinsic(alpha)
        self.assertLess(np.max(np.abs(p_intr - p_direct)), 1e-14)

    def test_vertex_recovery(self) -> None:
        for i in range(3):
            w = np.zeros(3)
            w[i] = 1.0
            p_g = af.direct_gnomonic(self.qs, w, reference=self.qs[0])
            q_f, _ = af.frechet_mean(self.qs, w)
            np.testing.assert_allclose(p_g, self.qs[i] ** 2, atol=1e-14)
            np.testing.assert_allclose(q_f ** 2, self.qs[i] ** 2, atol=1e-14)

    def test_gnomonic_vs_log_exp_tv_distance_and_plane_departure(self) -> None:
        p_gnom = af.direct_gnomonic(self.qs, self.lam, reference=self.qs[0])
        v_log = (
            self.lam[1] * af.sphere_log(self.qs[0], self.qs[1])
            + self.lam[2] * af.sphere_log(self.qs[0], self.qs[2])
        )
        p_logexp = af.sphere_exp(self.qs[0], v_log) ** 2

        np.testing.assert_allclose(
            p_logexp, np.array([0.303012, 0.358766, 0.338222]), atol=1e-6
        )
        tv = 0.5 * float(np.sum(np.abs(p_gnom - p_logexp)))
        self.assertAlmostEqual(tv, 0.06580, places=4)

        # Non-radial log-map segment midpoint departs from endpoint great-circle plane
        w1 = af.sphere_log(self.qs[0], self.qs[1])
        w2 = af.sphere_log(self.qs[0], self.qs[2])
        a_pair = np.array([0.05, 0.60])
        b_pair = np.array([0.60, 0.10])
        m_pair = 0.5 * (a_pair + b_pair)

        qa = af.sphere_exp(self.qs[0], a_pair[0] * w1 + a_pair[1] * w2)
        qb = af.sphere_exp(self.qs[0], b_pair[0] * w1 + b_pair[1] * w2)
        qm = af.sphere_exp(self.qs[0], m_pair[0] * w1 + m_pair[1] * w2)

        normal = np.cross(qa, qb)
        normal /= np.linalg.norm(normal)
        dist_plane = abs(float(np.dot(qm, normal)))
        self.assertAlmostEqual(dist_plane, 0.00812, places=4)

    def test_section3_speed_midpoint_60_degrees(self) -> None:
        beta = math.radians(60.0)
        q0 = np.array([1.0, 0.0])
        q1 = np.array([math.cos(beta), math.sin(beta)])
        qs = np.stack([q0, q1], axis=0)
        w_mid = np.array([0.5, 0.5])

        # Gnomonic midpoint angle = arctan(0.5 * tan(60 deg)) = 40.8934 deg
        p_gnom = af.direct_gnomonic(qs, w_mid, reference=q0)
        q_gnom = np.sqrt(p_gnom)
        angle_gnom = math.degrees(math.acos(float(np.dot(q0, q_gnom))))
        self.assertAlmostEqual(angle_gnom, 40.8934, places=3)

        # Constant-speed SLERP and Fréchet mean both give exact 30.0 deg
        q_slerp = af.slerp(q0, q1, 0.5)
        q_frechet, _ = af.frechet_mean(qs, w_mid)
        angle_slerp = math.degrees(math.acos(float(np.dot(q0, q_slerp))))
        angle_frechet = math.degrees(math.acos(float(np.dot(q0, q_frechet))))
        self.assertAlmostEqual(angle_slerp, 30.0, places=10)
        self.assertAlmostEqual(angle_frechet, 30.0, places=10)


class TestSection8HistFactoryContinuity(unittest.TestCase):
    """Reproduce the shared-edge Ambient Fisher discontinuity and verify `common`, Fréchet, and geodesic repairs."""

    def setUp(self) -> None:
        self.anchors = np.array(
            [[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]
        )
        self.nus = np.array([5.0, 7.0, 3.0, 6.0, 4.0])
        self.x = np.arange(0, 26, dtype=float)
        self.pdfs = [_poisson_pdf(nu) for nu in self.nus]
        self.n_obs = np.array([5.0])

    def test_local_reference_jump_and_shared_reference_repair(self) -> None:
        eps = 1e-8
        local_interp = af.AmbientFisherInterpolator(
            self.anchors, self.pdfs, self.x, reference="local"
        )
        p_below = float(local_interp.predict_intrinsic(np.array([0.5, -eps]), xobs=self.n_obs)[0])
        p_above = float(local_interp.predict_intrinsic(np.array([0.5, +eps]), xobs=self.n_obs)[0])
        self.assertAlmostEqual(p_above - p_below, 0.00109668, places=6)

        # Shared reference eliminates the jump
        common_interp = af.AmbientFisherInterpolator(
            self.anchors, self.pdfs, self.x, reference="common"
        )
        self.assertEqual(common_interp.reference_index, 0)
        for pt_a, pt_b in [
            ([0.5, -eps], [0.5, +eps]),
            ([-0.5, -eps], [-0.5, +eps]),
            ([-eps, 0.5], [+eps, 0.5]),
            ([-eps, -0.5], [+eps, -0.5]),
        ]:
            pa = float(common_interp.predict_intrinsic(np.array(pt_a), xobs=self.n_obs)[0])
            pb = float(common_interp.predict_intrinsic(np.array(pt_b), xobs=self.n_obs)[0])
            self.assertLess(abs(pb - pa), 1e-7)

    def test_frechet_simplex_continuity_and_edge_slerp(self) -> None:
        eps = 1e-8
        frechet = af.FrechetSimplexInterpolator(self.anchors, self.pdfs, self.x)
        for pt_a, pt_b in [
            ([0.5, -eps], [0.5, +eps]),
            ([-0.5, -eps], [-0.5, +eps]),
            ([-eps, 0.5], [+eps, 0.5]),
            ([-eps, -0.5], [+eps, -0.5]),
        ]:
            pa = float(frechet.predict(np.array(pt_a), xobs=self.n_obs)[0])
            pb = float(frechet.predict(np.array(pt_b), xobs=self.n_obs)[0])
            self.assertLess(abs(pb - pa), 1e-7)

        # Along edge (0,0) -> (1,0), Fréchet mean reduces identically to SLERP
        q0, _ = af.to_sphere(self.pdfs[0](self.x), dx=1.0)
        q1, _ = af.to_sphere(self.pdfs[1](self.x), dx=1.0)
        for t in (0.2, 0.5, 0.8):
            q_fr = frechet.predict_sqrt(np.array([t, 0.0]))
            q_sl = af.slerp(q0, q1, t, dx=1.0)
            np.testing.assert_allclose(q_fr, q_sl, atol=1e-11)

        # Extrapolation outside the diamond works when extrapolate=True
        frechet_ext = af.FrechetSimplexInterpolator(
            self.anchors, self.pdfs, self.x, extrapolate=True
        )
        p_corner = frechet_ext.predict(np.array([0.8, 0.8]))
        self.assertIsNotNone(p_corner)
        self.assertTrue(np.all(p_corner >= 0.0))
        self.assertAlmostEqual(float(np.sum(p_corner)), 1.0, places=10)

    def test_geodesic_morpher_full_domain_and_extrapolation(self) -> None:
        nom = self.pdfs[0](self.x)
        s1 = af.Systematic(up=self.pdfs[1](self.x), down=self.pdfs[2](self.x), name="alpha1")
        s2 = af.Systematic(up=self.pdfs[3](self.x), down=self.pdfs[4](self.x), name="alpha2")
        morph = af.GeodesicMorpher(
            nom, systematics=[s1, s2], blend="c2", yield_mode="shape_only", dx=1.0
        )
        for pt in ([0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]):
            idx = int(np.where(np.all(self.anchors == pt, axis=1))[0][0])
            expected, _ = af.to_sphere(self.pdfs[idx](self.x), dx=1.0)
            np.testing.assert_allclose(morph.predict(pt), expected ** 2, atol=1e-11)

        # Outside the diamond (e.g. (0.8, 0.8) and (2.0, -2.0)) stays valid & normalized
        for pt in ([0.8, 0.8], [-1.5, 1.5], [2.0, -2.0]):
            p = morph.predict(pt)
            self.assertTrue(np.all(p >= 0.0))
            self.assertAlmostEqual(float(np.sum(p)), 1.0, places=10)


class TestSection6GaussianCounterexample(unittest.TestCase):
    """Verify the analytic Ambient Fisher SLERP midpoint variance for the 1D `N(theta, 1)` family."""

    def test_ambient_fisher_midpoint_variance(self) -> None:
        x = np.linspace(-10.0, 10.0, 4001)
        dx = float(x[1] - x[0])

        def gauss(mu: float) -> np.ndarray:
            return np.exp(-0.5 * (x - mu) ** 2) / math.sqrt(2.0 * math.pi)

        q_m1, _ = af.to_sphere(gauss(-1.0), dx=dx)
        q_p1, _ = af.to_sphere(gauss(+1.0), dx=dx)
        q_mid = af.slerp(q_m1, q_p1, 0.5, dx=dx)
        p_mid = q_mid ** 2

        mean = float(np.sum(x * p_mid) * dx)
        var = float(np.sum(((x - mean) ** 2) * p_mid) * dx)
        expected_var = 1.0 + 1.0 / (1.0 + math.exp(-0.5))

        self.assertAlmostEqual(mean, 0.0, places=10)
        self.assertAlmostEqual(var, expected_var, places=5)
        self.assertAlmostEqual(expected_var, 1.6224593, places=6)


class TestGeodesicMorpherProperties(unittest.TestCase):
    """Verify 1D asymmetric two-sided morphing invariants, `C^0`/`C^1`/`C^2` smoothness, constant speed, and JAX autodiff."""

    def setUp(self) -> None:
        bins = np.linspace(0.0, 10.0, 20)
        # Asymmetric binned HEP-like templates with different shifts, widths, and yields,
        # plus an empty/near-zero tail bin to verify zero-bin floor protection.
        self.nom = 40.0 * np.exp(-0.5 * ((bins - 4.0) / 1.4) ** 2) + 8.0 * np.exp(-0.35 * bins)
        self.up = 48.0 * np.exp(-0.5 * ((bins - 4.8) / 1.65) ** 2) + 7.0 * np.exp(-0.32 * bins)
        self.down = 34.0 * np.exp(-0.5 * ((bins - 3.5) / 1.25) ** 2) + 9.0 * np.exp(-0.40 * bins)
        self.nom[-1] = 0.0
        self.up[-1] = 1e-3
        self.down[-1] = 0.0

    def test_anchor_recovery_positivity_and_normalization(self) -> None:
        for blend in ("slerp", "quadratic", "c1", "c2"):
            for ymode in ("shape_only", "piecewise_exp", "c1_exp", "c2_exp"):
                m = af.GeodesicMorpher(
                    self.nom, self.up, self.down, blend=blend, yield_mode=ymode
                )
                for theta, ref in ((0.0, self.nom), (1.0, self.up), (-1.0, self.down)):
                    pred = m.predict(theta)
                    if ymode == "shape_only":
                        q_ref, _ = af.to_sphere(ref)
                        np.testing.assert_allclose(pred, q_ref ** 2, atol=1e-10)
                    else:
                        q_ref, y_ref = af.to_sphere(ref)
                        np.testing.assert_allclose(pred, y_ref * (q_ref ** 2), atol=1e-10)

                for theta in np.linspace(-4.0, 4.0, 33):
                    p_shape = m.predict_shape(float(theta))
                    self.assertTrue(np.all(p_shape >= 0.0))
                    self.assertAlmostEqual(float(np.sum(p_shape)), 1.0, places=12)

    def test_constant_extrapolation_speed(self) -> None:
        for blend in ("slerp", "quadratic", "c1", "c2"):
            m = af.GeodesicMorpher(self.nom, self.up, self.down, blend=blend)
            wp = float(m.omega_plus[0])
            wm = float(m.omega_minus[0])
            for theta in (1.5, 2.5, 3.5):
                self.assertAlmostEqual(m.fisher_speed(theta), 2.0 * wp, places=6)
                self.assertAlmostEqual(m.fisher_speed(-theta), 2.0 * wm, places=6)

    def test_smoothness_hierarchy_at_zero_and_unit_knots(self) -> None:
        h = 1e-5

        def d1_jump(morph: af.GeodesicMorpher, t0: float) -> float:
            d_left = (morph.predict_sqrt(t0) - morph.predict_sqrt(t0 - h)) / h
            d_right = (morph.predict_sqrt(t0 + h) - morph.predict_sqrt(t0)) / h
            return float(np.linalg.norm(d_right - d_left))

        def d2_jump(morph: af.GeodesicMorpher, t0: float) -> float:
            h2 = 1e-4
            dd_left = (
                morph.predict_sqrt(t0) - 2.0 * morph.predict_sqrt(t0 - h2) + morph.predict_sqrt(t0 - 2 * h2)
            ) / (h2 ** 2)
            dd_right = (
                morph.predict_sqrt(t0 + 2 * h2) - 2.0 * morph.predict_sqrt(t0 + h2) + morph.predict_sqrt(t0)
            ) / (h2 ** 2)
            return float(np.linalg.norm(dd_right - dd_left))

        m_slerp = af.GeodesicMorpher(self.nom, self.up, self.down, blend="slerp")
        m_quad = af.GeodesicMorpher(self.nom, self.up, self.down, blend="quadratic")
        m_c1 = af.GeodesicMorpher(self.nom, self.up, self.down, blend="c1")
        m_c2 = af.GeodesicMorpher(self.nom, self.up, self.down, blend="c2")

        # SLERP has a C0 kink at 0
        self.assertGreater(d1_jump(m_slerp, 0.0), 1e-2)
        # Quadratic is C1 at 0, but has a first-derivative kink at +/-1 when asymmetric
        self.assertLess(d1_jump(m_quad, 0.0), 1e-4)
        self.assertGreater(d1_jump(m_quad, 1.0), 1e-2)
        # C1 is C1 at 0 AND at +/-1, but has a second-derivative jump at +/-1
        self.assertLess(d1_jump(m_c1, 0.0), 1e-4)
        self.assertLess(d1_jump(m_c1, 1.0), 1e-4)
        self.assertLess(d1_jump(m_c1, -1.0), 1e-4)
        self.assertGreater(d2_jump(m_c1, 1.0), 1e-2)
        # C2 is both C1 and C2 across 0 AND +/-1
        self.assertLess(d1_jump(m_c2, 0.0), 1e-4)
        self.assertLess(d1_jump(m_c2, 1.0), 1e-4)
        self.assertLess(d1_jump(m_c2, -1.0), 1e-4)
        self.assertLess(d2_jump(m_c2, 1.0), 1e-3)
        self.assertLess(d2_jump(m_c2, -1.0), 1e-3)

    def test_pure_normalization_degenerate_systematic(self) -> None:
        up_norm = 1.2 * self.nom
        down_norm = 0.85 * self.nom
        m = af.GeodesicMorpher(self.nom, up_norm, down_norm, blend="c2", yield_mode="c2_exp")
        self.assertAlmostEqual(float(m.omega_plus[0]), 0.0, places=12)
        self.assertAlmostEqual(float(m.omega_minus[0]), 0.0, places=12)
        for theta in (-2.0, -0.5, 0.0, 0.5, 2.0):
            pred = m.predict(theta)
            self.assertTrue(np.all(np.isfinite(pred)))
            q0, _ = af.to_sphere(self.nom)
            np.testing.assert_allclose(pred / np.sum(pred), q0 ** 2, atol=1e-12)

    def test_jax_matches_numpy_and_autodiff_at_zero_and_knots(self) -> None:
        for blend in ("quadratic", "c1", "c2"):
            m = af.GeodesicMorpher(
                self.nom, self.up, self.down, blend=blend, yield_mode="c2_exp"
            )
            nom_j = jnp.asarray(self.nom)
            up_j = jnp.asarray(self.up)
            down_j = jnp.asarray(self.down)

            fn = jax.jit(
                lambda a: af.geodesic_morph_jax(
                    nom_j, up_j, down_j, a, blend=blend, yield_mode="c2_exp"
                )
            )
            scalar_fn = lambda a: jnp.sum(jnp.arange(len(self.nom), dtype=jnp.float64) * fn(a))
            grad_fn = jax.grad(scalar_fn)
            hess_fn = jax.hessian(scalar_fn)

            for theta in (-2.0, -0.5, 0.0, 0.5, 2.0):
                pred_np = m.predict(theta)
                pred_jx = np.asarray(fn(theta))
                np.testing.assert_allclose(pred_jx, pred_np, rtol=1e-10, atol=1e-10)

                g_auto = float(grad_fn(theta))
                h_auto = float(hess_fn(theta))
                self.assertTrue(np.isfinite(g_auto))
                self.assertTrue(np.isfinite(h_auto))

                eps = 1e-6
                g_fd = float((scalar_fn(theta + eps) - scalar_fn(theta - eps)) / (2.0 * eps))
                self.assertAlmostEqual(g_auto, g_fd, places=5)

            # Check pure-normalization JAX gradient at theta=0 is finite too
            g_norm = float(
                jax.grad(
                    lambda a: jnp.sum(
                        af.geodesic_morph_jax(nom_j, 1.15 * nom_j, 0.9 * nom_j, a)
                    )
                )(0.0)
            )
            self.assertTrue(np.isfinite(g_norm))


class TestMultiSystematicComposition(unittest.TestCase):
    """Verify additive tangent-space permutation invariance vs sequential and symmetrized parallel transport holonomy."""

    def setUp(self) -> None:
        bins = np.linspace(0.0, 10.0, 25)
        self.nom = 50.0 * np.exp(-0.5 * ((bins - 5.0) / 1.4) ** 2) + 5.0
        # Sys 1: mean shift
        self.s1 = af.Systematic(
            up=52.0 * np.exp(-0.5 * ((bins - 5.8) / 1.4) ** 2) + 5.0,
            down=48.0 * np.exp(-0.5 * ((bins - 4.2) / 1.4) ** 2) + 5.0,
            name="shift",
        )
        # Sys 2: width broadening
        self.s2 = af.Systematic(
            up=50.0 * np.exp(-0.5 * ((bins - 5.0) / 2.0) ** 2) + 5.0,
            down=50.0 * np.exp(-0.5 * ((bins - 5.0) / 1.0) ** 2) + 5.0,
            name="width",
        )

    def test_parallel_transport_preserves_norm_and_orthogonality(self) -> None:
        q0, _ = af.to_sphere(self.nom)
        q1, _ = af.to_sphere(self.s1.up)
        q2, _ = af.to_sphere(self.s2.up)
        v = af.sphere_log(q0, q1)
        w = af.sphere_log(q0, q2)
        q_end = af.sphere_exp(q0, v)
        w_pt = af.parallel_transport(q0, v, w)

        self.assertAlmostEqual(float(np.linalg.norm(w_pt)), float(np.linalg.norm(w)), places=12)
        self.assertAlmostEqual(float(np.dot(w_pt, q_end)), 0.0, places=12)

    def test_tangent_order_invariance_and_transport_holonomy(self) -> None:
        m_12 = af.GeodesicMorpher(self.nom, systematics=[self.s1, self.s2], blend="c2")
        m_21 = af.GeodesicMorpher(self.nom, systematics=[self.s2, self.s1], blend="c2")

        theta = np.array([1.5, 1.5])
        # Additive tangent sum is strictly permutation invariant
        p_t12 = m_12.predict(theta, combine="tangent")
        p_t21 = m_21.predict(theta[::-1], combine="tangent")
        np.testing.assert_allclose(p_t12, p_t21, atol=1e-14)

        # JAX multi-systematic matches NumPy tangent sum
        ups_j = jnp.asarray(np.stack([self.s1.up, self.s2.up], axis=0))
        downs_j = jnp.asarray(np.stack([self.s1.down, self.s2.down], axis=0))
        p_jx = np.asarray(
            af.geodesic_morph_multi_jax(
                jnp.asarray(self.nom), ups_j, downs_j, jnp.asarray(theta)
            )
        )
        np.testing.assert_allclose(p_jx, p_t12, rtol=1e-10, atol=1e-10)

        # Sequential parallel transport agrees on both 1D axes
        np.testing.assert_allclose(
            m_12.predict([1.2, 0.0], combine="transport", order=(0, 1)),
            m_12.predict([1.2, 0.0], combine="tangent"),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            m_12.predict([0.0, -1.2], combine="transport", order=(0, 1)),
            m_12.predict([0.0, -1.2], combine="tangent"),
            atol=1e-12,
        )

        # Off-axis, sphere curvature produces non-zero holonomy between (0, 1) and (1, 0)
        p_pt_01 = m_12.predict(theta, combine="transport", order=(0, 1))
        p_pt_10 = m_12.predict(theta, combine="transport", order=(1, 0))
        holonomy_tv = 0.5 * float(np.sum(np.abs(p_pt_01 - p_pt_10)) / np.sum(p_pt_01))
        self.assertGreater(holonomy_tv, 1e-4)

        # Symmetrized transport is strictly invariant to ordering
        p_sym_01 = m_12.predict(theta, combine="transport_sym", order=(0, 1))
        p_sym_10 = m_12.predict(theta, combine="transport_sym", order=(1, 0))
        np.testing.assert_allclose(p_sym_01, p_sym_10, atol=1e-12)


class TestTangentGPInterpolator(unittest.TestCase):
    """Verify anchor recovery, basis orthogonality, epistemic uncertainty growth, and unit-sphere sampling of `TangentGPInterpolator`."""

    def setUp(self) -> None:
        self.anchors_2d = np.array(
            [[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]
        )
        self.nus_2d = np.array([5.0, 7.0, 3.0, 6.0, 4.0])
        self.x = np.arange(0, 26, dtype=float)
        self.pdfs_2d = [_poisson_pdf(nu) for nu in self.nus_2d]

    def test_anchor_recovery_basis_orthogonality_and_corner_uncertainty(self) -> None:
        tgp = af.TangentGPInterpolator(
            self.anchors_2d,
            self.pdfs_2d,
            self.x,
            kernel="rbf",
            lengthscale=1.2,
            noise=1e-8,
            yield_mode="shape_only",
        )
        self.assertEqual(tgp.reference_index, 0)
        # Orthonormal basis strictly orthogonal to q0
        self.assertLess(float(np.max(np.abs(tgp.q0 @ tgp.basis))), 1e-12)
        np.testing.assert_allclose(tgp.basis.T @ tgp.basis, np.eye(tgp.rank), atol=1e-12)

        # Anchor recovery and near-zero epistemic uncertainty at anchors
        for i, a in enumerate(self.anchors_2d):
            pred, std = tgp.predict(a, return_std=True)
            q_true, _ = af.to_sphere(self.pdfs_2d[i](self.x), dx=1.0)
            np.testing.assert_allclose(pred, q_true ** 2, atol=1e-4)
            self.assertLess(tgp.geodesic_std(a), 1e-3)
            self.assertLess(float(np.max(std)), 1e-3)

        # Unanchored off-axis corner (0.8, 0.8) and extrapolation (1.8, 1.8) have larger epistemic uncertainty
        u_anchor = tgp.geodesic_std(np.array([0.0, 0.0]))
        u_edge = tgp.geodesic_std(np.array([0.5, 0.0]))
        u_corner = tgp.geodesic_std(np.array([0.8, 0.8]))
        u_extrap = tgp.geodesic_std(np.array([1.8, 1.8]))
        self.assertLess(u_anchor, u_edge)
        self.assertLess(u_edge, u_corner)
        self.assertLess(u_corner, u_extrap)

    def test_samples_stay_valid_on_sphere_and_match_delta_std(self) -> None:
        bins = np.linspace(0.5, 19.5, 20)
        nom = 35.0 * np.exp(-0.5 * ((bins - 8.5) / 2.2) ** 2) + 10.0 * np.exp(-0.18 * bins)
        up = 42.0 * np.exp(-0.5 * ((bins - 10.0) / 2.5) ** 2) + 9.0 * np.exp(-0.16 * bins)
        down = 30.0 * np.exp(-0.5 * ((bins - 7.3) / 1.9) ** 2) + 12.0 * np.exp(-0.21 * bins)

        tgp = af.TangentGPInterpolator(
            np.array([-1.0, 0.0, 1.0]),
            [down, nom, up],
            kernel="matern52",
            mean="linear",
            lengthscale=1.5,
            noise=1e-8,
            yield_mode="log_gp",
        )

        # Every MC draw stays strictly non-negative even at theta = +3.0
        draws_ext = tgp.sample(3.0, n_samples=150, seed=42)
        self.assertEqual(draws_ext.shape, (150, len(bins)))
        self.assertTrue(np.all(draws_ext >= 0.0))

        # Shape-only draws sum identically to 1.0
        tgp_shape = af.TangentGPInterpolator(
            np.array([-1.0, 0.0, 1.0]),
            [down, nom, up],
            kernel="rbf",
            mean="linear",
            lengthscale=1.5,
            yield_mode="shape_only",
        )
        shape_draws = tgp_shape.sample(2.5, n_samples=100, seed=7)
        self.assertTrue(np.all(shape_draws >= 0.0))
        np.testing.assert_allclose(np.sum(shape_draws, axis=-1), 1.0, atol=1e-12)

        # Delta-method std agrees closely with MC std in moderate-uncertainty interior
        _, std_delta = tgp_shape.predict(0.5, return_std=True)
        draws_mid = tgp_shape.sample(0.5, n_samples=1500, seed=123)
        std_mc = np.std(draws_mid, axis=0)
        np.testing.assert_allclose(std_delta, std_mc, rtol=0.15, atol=5e-4)

    def test_pure_normalization_degenerate_rank_zero(self) -> None:
        bins = np.linspace(1.0, 10.0, 10)
        nom = np.exp(-0.3 * bins) * 20.0
        tgp = af.TangentGPInterpolator(
            np.array([-1.0, 0.0, 1.0]),
            [0.85 * nom, nom, 1.2 * nom],
            mean="linear",
            yield_mode="log_gp",
        )
        self.assertEqual(tgp.rank, 0)
        self.assertEqual(tgp.geodesic_std(0.5), 0.0)
        pred, std = tgp.predict(0.5, return_std=True)
        self.assertTrue(np.all(np.isfinite(pred)) and np.all(np.isfinite(std)))
        self.assertGreater(float(np.max(std)), 0.0)


if __name__ == "__main__":
    unittest.main()
