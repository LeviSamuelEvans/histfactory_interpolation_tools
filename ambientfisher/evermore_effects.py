"""Composable effects and modifiers.

The following module allows us to decouple HistFactory's `NormSys` (total yield in `log Y`) from `HistoSys`
(unit-sum shape `P` on `S^{B-1}` or 1D Wasserstein-2 quantiles) with exact zero shape-norm "cross-talk",
strict positivity, and full `nnx.jit`, `jax.jit`, `jax.grad`, and `jax.hessian` compatibility.

Shape modifiers encode the morphed histogram using `OffsetAndScale`, so composing via `@` with any `NormSys` or POI `scale` modifier yields:

    (shape_mod @ norm_mod @ mu_mod)(hist) == mu * Y(alpha) * P(alpha)

even when the same `evm.NormalParameter` drives both shape and normalization.
"""

from collections.abc import Sequence
from typing import Literal

import evermore as evm
import jax.numpy as jnp
import jax.scipy.linalg as jla
import numpy as np
from evermore.binned.effect import BaseEffect, OffsetAndScale
from evermore.binned.modifier import ModifierBase
from flax import nnx
from jaxtyping import Array, ArrayLike, Float

from ambientfisher.geodesic import (
    BlendMode,
    _jax_blend,
    _jax_sphere_exp,
    _jax_sphere_log,
)
from ambientfisher.gp_interpolators import (
    TangentGPInterpolator,
    _jax_kernel_cross,
    _nonneg_preserve_grad,
)
from ambientfisher.wasserstein import (
    _anchor_cells,
    _jax_cell_quantiles_to_probs,
)


def _as_f64(x: ArrayLike) -> jnp.ndarray:
    return jnp.asarray(x, dtype=jnp.float64)


def _param_value(p: evm.BaseParameter | ArrayLike) -> jnp.ndarray:
    raw = p.get_value() if isinstance(p, nnx.Variable) else p
    return jnp.reshape(jnp.asarray(raw, dtype=jnp.float64), ())


def _embed_shape(hist: jnp.ndarray, eps: float = 1e-12) -> tuple[jnp.ndarray, jnp.ndarray]:
    y = jnp.sum(hist)
    q = jnp.sqrt(jnp.maximum(hist / y, eps))
    return q / jnp.sqrt(jnp.sum(q * q)), y

# TODO: better name
class C2NormEffect(BaseEffect):
    """Smooth `C^2` two-sided multiplicative `NormSys` effect in `log Y`.

    Interpolates `log(scale)` to match `up` at `alpha = +1`, `down` at `alpha = -1`, and `1.0` at `alpha = 0`,
    remains `C^2`-smooth across `{-1, 0, +1}`, and extrapolates exponentially outside `[-1, 1]`.

    Parameters
    ----------
    up, down : ArrayLike
        Positive multiplicative scale factors at `+1` and `-1` sigma.
    blend : {"slerp", "quadratic", "c1", "c2"}, default="c2"
        Two-sided blending curve applied in `log Y`.
    """

    def __init__(
        self,
        up: ArrayLike,
        down: ArrayLike,
        *,
        blend: BlendMode = "c2",
    ) -> None:
        self.up = _as_f64(up)
        self.down = _as_f64(down)
        self.blend: BlendMode = blend

    def __call__(
        self,
        value: evm.BaseParameter | ArrayLike,
        hist: Float[Array, "..."],
    ) -> OffsetAndScale:
        a = _param_value(value)
        lp = jnp.log(self.up)
        lm = jnp.log(self.down)
        log_scale = _jax_blend(a, lp, lm, self.blend)
        return OffsetAndScale(
            offset=jnp.zeros_like(hist),
            scale=jnp.exp(log_scale),
        ).broadcast()


class GeodesicShapeEffect(BaseEffect):
    """Single-NP shape-only spherical geodesic `HistoSys` effect on `S^{B-1}`.

    Normalises `up_template` and `down_template` to pure shapes on the Hellinger
    sphere and morphs along the blended tangent trajectory, preserving
    `sum(morphed_hist) == sum(hist)` identically so `NormSys` consists only of the total
    yield and `HistoSys` of the total shape.

    #TODO: understanding many-channel models,combinations etc.

    Parameters
    ----------
    up_template, down_template : ArrayLike
        Non-negative `+1` and `-1` sigma histogram templates.
    blend : {"slerp", "quadratic", "c1", "c2"}, default="c2"
        Two-sided tangent-space blending kernel.
    eps : float, default=1e-12
        Probability floor applied before taking square roots on `S^{B-1}`.
    """

    def __init__(
        self,
        up_template: ArrayLike,
        down_template: ArrayLike,
        *,
        blend: BlendMode = "c2",
        eps: float = 1e-12,
    ) -> None:
        self.up_template = _as_f64(up_template)
        self.down_template = _as_f64(down_template)
        self.blend: BlendMode = blend
        self.eps = float(eps)

    def __call__(
        self,
        value: evm.BaseParameter | ArrayLike,
        hist: Float[Array, "..."],
    ) -> OffsetAndScale:
        h = jnp.asarray(hist, dtype=jnp.float64)
        a = _param_value(value)
        q0, y0 = _embed_shape(h, self.eps)
        qp, _ = _embed_shape(self.up_template, self.eps)
        qm, _ = _embed_shape(self.down_template, self.eps)

        wp = _jax_sphere_log(q0, qp)
        wm = _jax_sphere_log(q0, qm)
        v = _jax_blend(a, wp, wm, self.blend)
        q_m = _jax_sphere_exp(q0, v)
        morphed = y0 * (q_m * q_m)
        return OffsetAndScale(offset=morphed - h, scale=jnp.ones_like(h)).broadcast()


class GeodesicMultiShapeModifier(ModifierBase):
    """A Multi-parameter spherical geodesic `HistoSys` modifier, composing all NPs on `S^{B-1}`.

    Maps each systematic's `(up, down)` shapes into the common tangent space `T_{q0} S^{B-1}`,then sums the
    blended tangent vectors `V_k(alpha_k)` before applying a single Riemannian exponential map, preserving
    total yield to allow for composition via `@` with any number of `evermore` `NormSys` or POI
    `scale` modifiers.

    Parameters
    ----------
    parameters : Sequence[evm.BaseParameter or ArrayLike]
        Sequence of `K` nuisance parameters driving the shape variations.
    up_templates, down_templates : Array or Sequence[np.ndarray]
        Corresponding `+1` and `-1` sigma templates of shape `(K, B)` (or `(B,)` for `K = 1`).
    blend : {"slerp", "quadratic", "c1", "c2"}, default="c2"
        Two-sided tangent-space blending kernel.
    eps : float, default=1e-12
        Probability floor applied when embedding histograms on `S^{B-1}`.
    """

    def __init__(
        self,
        parameters: Sequence[evm.BaseParameter | ArrayLike],
        up_templates: Array | Sequence[np.ndarray],
        down_templates: Array | Sequence[np.ndarray],
        *,
        blend: BlendMode = "c2",
        eps: float = 1e-12,
    ) -> None:
        self.values = jnp.stack([_param_value(p) for p in parameters])
        self.up_templates = jnp.asarray(up_templates, dtype=jnp.float64)
        self.down_templates = jnp.asarray(down_templates, dtype=jnp.float64)
        if self.up_templates.ndim == 1:
            self.up_templates = self.up_templates[None, :]
            self.down_templates = self.down_templates[None, :]
        if self.up_templates.shape[0] != len(parameters):
            raise ValueError(
                f"Expected {len(parameters)} template pairs, got {self.up_templates.shape[0]}."
            )
        self.n_params = int(self.up_templates.shape[0])
        self.blend: BlendMode = blend
        self.eps = float(eps)

    def offset_and_scale(self, hist: Float[Array, "B"]) -> OffsetAndScale:
        h = jnp.asarray(hist, dtype=jnp.float64)
        q0, y0 = _embed_shape(h, self.eps)
        v_total = jnp.zeros_like(q0)
        for k in range(self.n_params):
            a_k = self.values[k]
            qp, _ = _embed_shape(self.up_templates[k], self.eps)
            qm, _ = _embed_shape(self.down_templates[k], self.eps)
            wp = _jax_sphere_log(q0, qp)
            wm = _jax_sphere_log(q0, qm)
            v_total = v_total + _jax_blend(a_k, wp, wm, self.blend)
        q_m = _jax_sphere_exp(q0, v_total)
        morphed = y0 * (q_m * q_m)
        return OffsetAndScale(offset=morphed - h, scale=jnp.ones_like(h)).broadcast()


class WassersteinMultiShapeModifier(ModifierBase):
    """Pure-JAX differentiable 1D Wasserstein-2 horizontal `HistoSys` modifier.

    Precomputes exact common quantile cells and quantile displacements from
    `(nominal, up_templates, down_templates)` on initialisation so evaluation,
    `nnx.jit`, `jax.grad`, and `jax.hessian` are fast, strictly positive, and
    smooth. Preserves total yield `sum(hist)` so it composes orthogonally via
    `@` with any `NormSys` or POI `scale` modifier.

    Parameters
    ----------
    parameters : Sequence[evm.BaseParameter or ArrayLike]
        Sequence of `K` nuisance parameters.
    nominal : np.ndarray
        Nominal 1D histogram template of shape `(B,)`.
    up_templates, down_templates : Sequence[np.ndarray]
        Sequences of `K` `+1` and `-1` sigma templates matching `nominal`.
    bin_edges : np.ndarray, optional
        Strictly increasing bin edges of shape `(B + 1,)`. Defaults to `0, 1, ..., B`.
    blend : {"slerp", "quadratic", "c1", "c2"}, default="c2"
        Two-sided quantile blending kernel.
    smooth : float, default=0.2
        Gaussian pushforward kernel width as a fraction of the median bin width.
    """

    def __init__(
        self,
        parameters: Sequence[evm.BaseParameter | ArrayLike],
        nominal: np.ndarray,
        up_templates: Sequence[np.ndarray],
        down_templates: Sequence[np.ndarray],
        bin_edges: np.ndarray | None = None,
        *,
        blend: BlendMode = "c2",
        smooth: float = 0.2,
    ) -> None:
        nom = np.asarray(nominal, dtype=float)
        edges = np.arange(len(nom) + 1, dtype=float) if bin_edges is None else np.asarray(bin_edges, dtype=float)
        if len(up_templates) != len(parameters) or len(down_templates) != len(parameters):
            raise ValueError(f"Expected {len(parameters)} up and down templates.")
        templates = [nom] + list(up_templates) + list(down_templates)
        _, u_weights, quantiles = _anchor_cells(templates, edges)
        q0_lo_np, q0_hi_np, _ = quantiles[0]

        dq_lo_p, dq_lo_m, dq_hi_p, dq_hi_m = [], [], [], []
        for (qp_lo, qp_hi, _), (qm_lo, qm_hi, _) in zip(
            quantiles[1:1 + len(parameters)], quantiles[1 + len(parameters):]
        ):
            dq_lo_p.append(qp_lo - q0_lo_np)
            dq_lo_m.append(qm_lo - q0_lo_np)
            dq_hi_p.append(qp_hi - q0_hi_np)
            dq_hi_m.append(qm_hi - q0_hi_np)

        self.values = jnp.stack([_param_value(p) for p in parameters])
        self.n_params = int(len(parameters))
        self.q0_lo = jnp.asarray(q0_lo_np, dtype=jnp.float64)
        self.q0_hi = jnp.asarray(q0_hi_np, dtype=jnp.float64)
        self.dq_lo_plus = jnp.asarray(np.stack(dq_lo_p, axis=0), dtype=jnp.float64)
        self.dq_lo_minus = jnp.asarray(np.stack(dq_lo_m, axis=0), dtype=jnp.float64)
        self.dq_hi_plus = jnp.asarray(np.stack(dq_hi_p, axis=0), dtype=jnp.float64)
        self.dq_hi_minus = jnp.asarray(np.stack(dq_hi_m, axis=0), dtype=jnp.float64)
        self.weights = jnp.asarray(u_weights, dtype=jnp.float64)
        self.interior_edges = jnp.asarray(edges[1:-1], dtype=jnp.float64)
        self.smooth_width = float(smooth * np.median(np.diff(edges)))
        self.blend: BlendMode = blend

    def offset_and_scale(self, hist: Float[Array, "B"]) -> OffsetAndScale:
        h = jnp.asarray(hist, dtype=jnp.float64)
        y0 = jnp.sum(h)
        q_lo = self.q0_lo
        q_hi = self.q0_hi
        for k in range(self.n_params):
            a_k = self.values[k]
            q_lo = q_lo + _jax_blend(a_k, self.dq_lo_plus[k], self.dq_lo_minus[k], self.blend)
            q_hi = q_hi + _jax_blend(a_k, self.dq_hi_plus[k], self.dq_hi_minus[k], self.blend)
        probs = _jax_cell_quantiles_to_probs(q_lo, q_hi, self.weights, self.interior_edges, self.smooth_width)
        morphed = y0 * probs
        # Apply the probability as a scale where an additive shift would cancel h.
        depleted = morphed < 0.5 * h
        return OffsetAndScale(
            offset=jnp.where(depleted, y0 - h, morphed - h),
            scale=jnp.where(depleted, probs, 1.0),
        ).broadcast()


def WassersteinShapeEffect(
    parameter: evm.BaseParameter | ArrayLike,
    nominal: np.ndarray,
    up_template: np.ndarray,
    down_template: np.ndarray,
    bin_edges: np.ndarray | None = None,
    *,
    blend: BlendMode = "c2",
    smooth: float = 0.2,
) -> WassersteinMultiShapeModifier:
    """Construct a single-NP 1D Wasserstein-2 `HistoSys` modifier.

    Thin wrapper around `WassersteinMultiShapeModifier` for the common case of a
    single nuisance parameter with one `(up_template, down_template)` pair.
    """
    return WassersteinMultiShapeModifier(
        parameters=(parameter,),
        nominal=nominal,
        up_templates=[up_template],
        down_templates=[down_template],
        bin_edges=bin_edges,
        blend=blend,
        smooth=smooth,
    )



class TangentGPModifier(ModifierBase):
    """A Pure-JAX `evermore` modifier using a fitted `TangentGPInterpolator`.

    Evaluates the cached Cholesky GP posterior directly in JAX (for compatibility
    with `nnx.jit`, `jax.grad`, and `jax.hessian`).

    Supports two modes:

        - `mode="shape_only"`: preserves total yield `sum(hist)` so it composes
        orthogonally with `C2NormEffect` / `NormSys` via `@`.

        - `mode="full"`: predicts both shape and total yield from the Tangent-Space GP.

    Also exposes `predict_with_var` returning `(expected_bins, epistemic_var)`
    for direct propagation into `ambientfisher.epistemic_poisson_nll`, and
    `predict_with_nuisances` for coherent rank-`r` latent-mode propagation via
    standard-normal epistemic nuisance parameters `epistemic_parameters`.
    """

    def __init__(
        self,
        parameters: Sequence[evm.BaseParameter | ArrayLike],
        gp: TangentGPInterpolator,
        *,
        mode: Literal["shape_only", "full"] = "full",
        epistemic_parameters: Sequence[evm.BaseParameter | ArrayLike] | None = None,
    ) -> None:
        if len(parameters) != gp.n_params:
            raise ValueError(
                f"Expected {gp.n_params} parameters for TangentGP, got {len(parameters)}."
            )
        if mode not in ("shape_only", "full"):
            raise ValueError(f"Unknown mode={mode!r}; expected 'shape_only' or 'full'.")

        gp._ensure_jax_cache()
        self.values = jnp.stack([_param_value(p) for p in parameters])
        self.X_train = gp._jax_X
        self.L = gp._jax_L
        self.q0 = gp._jax_q0
        self.alpha0 = gp._jax_alpha0
        self.basis = gp._jax_basis
        self.coord_trend = gp._jax_coord_trend
        self.coord_scales = gp._jax_coord_scales
        self.coord_dual = gp._jax_coord_dual
        self.yield_trend = gp._jax_yield_trend
        self.yield_dual = gp._jax_yield_dual
        self.y0 = float(gp.y0)
        self.yield_scale = float(gp._jax_yield_scale)
        self.has_yield_gp = bool(gp._jax_has_yield_gp and gp.yield_mode == "log_gp")
        self.noiseless = gp.noise == 0.0 and gp.jitter == 0.0
        self.kernel_additive = bool(gp._kernel_additive)
        self.kernel_base = str(gp._kernel_base)
        self.lengthscale = float(gp.lengthscale)
        self.variance = float(gp.variance)
        self.weight = float(gp._jax_weight)
        self.mode: Literal["shape_only", "full"] = mode
        self.rank = int(gp.rank)
        if epistemic_parameters is None:
            self.epistemic_values: jnp.ndarray | None = None
        else:
            expected_ep = gp.n_epistemic_modes(mode)
            if len(epistemic_parameters) != expected_ep:
                raise ValueError(
                    f"Expected {expected_ep} epistemic_parameters "
                    f"(rank={self.rank}, yield_gp={mode == 'full' and self.has_yield_gp}), "
                    f"got {len(epistemic_parameters)}."
                )
            if expected_ep == 0:
                self.epistemic_values = jnp.zeros((0,), dtype=jnp.float64)
            else:
                self.epistemic_values = jnp.stack([_param_value(p) for p in epistemic_parameters])

    def _alpha_vec(self) -> jnp.ndarray:
        return self.values

    def _dexp_dc(self, v: jnp.ndarray) -> jnp.ndarray:
        if self.rank == 0:
            return jnp.zeros((self.q0.shape[0], 0), dtype=jnp.float64)
        phi_sq = self.weight * jnp.sum(v * v)
        phi_sq_safe = jnp.where(phi_sq > 1e-8, phi_sq, 1.0)
        phi_safe = jnp.sqrt(phi_sq_safe)
        sinc = jnp.where(
            phi_sq > 1e-8,
            jnp.sin(phi_safe) / phi_safe,
            1.0 - phi_sq / 6.0 + (phi_sq * phi_sq) / 120.0,
        )
        c_minus_sinc_over_sq = jnp.where(
            phi_sq > 1e-8,
            (jnp.cos(phi_safe) - sinc) / phi_sq_safe,
            -1.0 / 3.0 + phi_sq / 30.0 - (phi_sq * phi_sq) / 840.0,
        )
        proj = self.weight * (v @ self.basis)
        return (
            -sinc * jnp.outer(self.q0, proj)
            + c_minus_sinc_over_sq * jnp.outer(v, proj)
            + sinc * self.basis
        )

    def predict_with_var(self, hist: Float[Array, "B"]) -> tuple[Float[Array, "B"], Float[Array, "B"]]:
        """Return `(expected_bins, epistemic_var)` as pure-JAX differentiable arrays.

        Computes the posterior mean bin yields and delta-method per-bin epistemic
        variance (including log-normal yield variance when `mode="full"` and a
        log-yield GP is active), suitable for passing directly into
        `epistemic_poisson_nll`.
        """
        h = jnp.asarray(hist, dtype=jnp.float64)
        a = self._alpha_vec()
        k_star = _jax_kernel_cross(
            a,
            self.X_train,
            additive=self.kernel_additive,
            base_name=self.kernel_base,
            lengthscale=self.lengthscale,
            variance=self.variance,
        )
        d_a = a - self.alpha0
        if self.rank > 0:
            mu_c = d_a @ self.coord_trend + self.coord_scales * (k_star @ self.coord_dual)
            v = self.basis @ mu_c
        else:
            v = jnp.zeros_like(self.q0)

        q = _jax_sphere_exp(self.q0, v, weight=self.weight)
        p_mean = q * q

        v_solve = jla.solve_triangular(self.L, k_star, lower=True)
        base_var = _nonneg_preserve_grad(self.variance - jnp.sum(v_solve * v_solve))
        if self.rank > 0:
            var_c = (self.coord_scales ** 2) * base_var
            dq_dc = self._dexp_dc(v)
            dp_dc = (2.0 * q)[:, None] * dq_dc
            p_var = _nonneg_preserve_grad((dp_dc * dp_dc) @ var_c)
        else:
            p_var = jnp.zeros_like(p_mean)

        if self.mode == "shape_only":
            # convert weighted density (weight * sum(p_mean) == 1) to discrete unit-sum
            # probabilities (sum(probs) == 1) so sum(hist) is preserved identically.
            y_h = jnp.sum(h)
            probs = self.weight * p_mean
            probs_var = (self.weight * self.weight) * p_var
            return y_h * probs, (y_h * y_h) * probs_var

        base_log = jnp.log(self.y0) + jnp.dot(d_a, self.yield_trend)
        if self.has_yield_gp:
            mu_l = base_log + self.yield_scale * jnp.dot(k_star, self.yield_dual)
            var_l = (self.yield_scale ** 2) * base_var
        else:
            mu_l = base_log
            var_l = jnp.asarray(0.0, dtype=jnp.float64)

        y_mean = jnp.exp(mu_l + 0.5 * var_l)
        y_var = jnp.exp(2.0 * mu_l + var_l) * jnp.expm1(var_l)
        mu = y_mean * p_mean
        tot_var = (y_mean * y_mean) * p_var + y_var * (p_mean * p_mean) + y_var * p_var
        return mu, _nonneg_preserve_grad(tot_var)

    def predict_with_nuisances(
        self,
        hist: Float[Array, "B"],
        z_epistemic: Float[Array, "E"],
    ) -> Float[Array, "B"]:
        """Apply coherent rank-`r` epistemic propagation using standard-normal nuisances.

        Perturbs the GP latent tangent coordinates,

            `c_j = mu_c[j] + std_c[j] * z[j]`,

        and optional log-yield `l = mu_l + std_l * z[rank]`), before pushing through
        `Exp_{q0}`, preserving cross-bin correlations and strict unit-sphere normalisation.
        Note that with nonzero `z`, the posterior standard deviation can have a cusp at noiseless
        anchors, so smooth Hessians require resolved positive posterior variance.

        Parameters
        ----------
        hist : Float[Array, "B"]
            Input nominal histogram (used for total yield when `mode="shape_only"`).
        z_epistemic : Float[Array, "E"]
            Standard-normal nuisance draws of length `gp.n_epistemic_modes(mode)`.

        Returns
        -------
        Float[Array, "B"]
            Epistemically perturbed expected bin yields of shape `(B,)`.
        """
        h = jnp.asarray(hist, dtype=jnp.float64)
        z = jnp.reshape(jnp.asarray(z_epistemic, dtype=jnp.float64), (-1,))
        a = self._alpha_vec()
        k_star = _jax_kernel_cross(
            a,
            self.X_train,
            additive=self.kernel_additive,
            base_name=self.kernel_base,
            lengthscale=self.lengthscale,
            variance=self.variance,
        )
        v_solve = jla.solve_triangular(self.L, k_star, lower=True)
        base_var = self.variance - jnp.sum(v_solve * v_solve)
        positive = base_var > 0
        if self.noiseless:
            positive &= ~jnp.any(jnp.all(a == self.X_train, axis=1))
        base_std = jnp.where(positive, jnp.sqrt(jnp.where(positive, base_var, 1.0)), 0.0)
        d_a = a - self.alpha0

        if self.rank > 0:
            mu_c = d_a @ self.coord_trend + self.coord_scales * (k_star @ self.coord_dual)
            std_c = self.coord_scales * base_std
            c_eff = mu_c + std_c * z[: self.rank]
            v = self.basis @ c_eff
        else:
            v = jnp.zeros_like(self.q0)

        q = _jax_sphere_exp(self.q0, v, weight=self.weight)
        p_eff = q * q

        if self.mode == "shape_only":
            return jnp.sum(h) * (self.weight * p_eff)

        base_log = jnp.log(self.y0) + jnp.dot(d_a, self.yield_trend)
        if self.has_yield_gp:
            mu_l = base_log + self.yield_scale * jnp.dot(k_star, self.yield_dual)
            std_l = self.yield_scale * base_std
            l_eff = mu_l + std_l * z[self.rank]
        else:
            l_eff = base_log
        return jnp.exp(l_eff) * p_eff

    def offset_and_scale(self, hist: Float[Array, "B"]) -> OffsetAndScale:
        h = jnp.asarray(hist, dtype=jnp.float64)
        if self.epistemic_values is not None:
            mu = self.predict_with_nuisances(h, self.epistemic_values)
        else:
            mu, _ = self.predict_with_var(h)
        return OffsetAndScale(offset=mu - h, scale=jnp.ones_like(h)).broadcast()
