"""A JAX-differentiable 1D Wasserstein-2 (quantile/horizontal) template morphing.

This complements the spherical Fisher-Rao morphing (`ambientfisher.geodesic`) for 1D
binned observables, specifically where systematics induce a horizontal peak translation or scale
shift that exceeds roughly a standard deviation.

Anchor histograms are decomposed into exact piecewise-linear inverse-CDF cells,
morphed additively in quantile space with smooth two-sided blends, and pushed
forward onto the observable bins using an exact analytical Gaussian-CDF kernel
on the bin edges so that:
    - Every predicted bin probability is strictly positive (`> 0`).
    - Bin probabilities sum identically to `1.0` for every parameter value.
    - `jax.jit`, `jax.grad`, and `jax.hessian` are exact and smooth everywhere.
"""

from collections.abc import Sequence
from fractions import Fraction
from itertools import accumulate

import jax
import jax.numpy as jnp
import jax.scipy.special as jsp
import numpy as np

from ambientfisher.geodesic import (
    BlendMode,
    GeometryError,
    Systematic,
    YieldMode,
    _jax_blend,
)


def _anchor_cells(anchor_templates, bin_edges):
    """Build exact common quantile cells and linear inverse-CDF endpoints across anchors.

    Computes cumulative probabilities in exact rational (`Fraction`) arithmetic so
    that every anchor's piecewise-linear inverse CDF is partitioned on the exact
    union of CDF breakpoints, without floating-point tie-breaking artifacts, before
    converting cell weights and endpoints to `float64`.

    Parameters
    ----------
    anchor_templates : Sequence[array_like]
        Non-negative 1D histogram templates sharing `bin_edges`.
    bin_edges : np.ndarray
        Strictly increasing 1D array of histogram bin edges of shape `(B + 1,)`.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray, float]]]
        `(edges, weights, quantiles)` containing the common probability breakpoints,
        cell probability masses summing to 1, and per-anchor `(q_lo, q_hi, total_yield)`
        tuples.
    """
    cdfs, totals = [], []
    for template in anchor_templates:
        arr = np.asarray(template, dtype=float)
        if arr.shape != (len(bin_edges) - 1,):
            raise GeometryError(f"Template shape {arr.shape} incompatible with bin edges.")
        if np.any(arr < -1e-15):
            raise GeometryError("Template contains negative entries.")
        counts = list(accumulate(map(Fraction, np.maximum(arr, 0.0)), initial=Fraction(0)))
        total = counts[-1]
        if not total:
            raise GeometryError("Template has non-positive total yield.")
        cdfs.append(np.array([count / total for count in counts], dtype=object))
        totals.append(float(total))

    edges = np.array(sorted(set().union(*cdfs)), dtype=object)
    lo, hi = edges[:-1], edges[1:]
    weights = np.asarray(hi - lo, dtype=float)
    quantiles = []
    for cdf, total in zip(cdfs, totals):
        idx = np.searchsorted(cdf, lo, side="right") - 1
        mass = cdf[idx + 1] - cdf[idx]
        width = bin_edges[idx + 1] - bin_edges[idx]
        q_lo = bin_edges[idx] + width * np.asarray((lo - cdf[idx]) / mass, dtype=float)
        q_hi = bin_edges[idx] + width * np.asarray((hi - cdf[idx]) / mass, dtype=float)
        quantiles.append((q_lo, q_hi, total))
    return np.asarray(edges, dtype=float), weights, quantiles


def _jax_phi_cell_average(z0: jnp.ndarray, z1: jnp.ndarray) -> jnp.ndarray:
    """Compute the exact analytical cell average,

        `(1 / (z1 - z0)) * int_{z0}^{z1} Phi(t) dt`.

    Expects pairs already reflected into the lower tail (`z0 + z1 <= 0`) so that
    `Phi(t) -> 0` retains relative precision instead of cancelling against `1` in
    the upper tail (`t > 8.3`).

    Long Details
    ------------
    1. Exact antiderivative (integration by parts; Owen 1980, entry `10010.1`):
       `I(x) = int_{-inf}^{x} Phi(t) dt = x * Phi(x) + phi(x)`.
    2. Far-tail Mills' ratio expansion for `x < -35` (Abramowitz & Stegun 26.2.12;
       NIST DLMF 7.12.1): substituting the asymptotic series for `Phi(x)` cancels
       the leading `phi(x)` terms analytically, giving
       `I(x) ~ phi(x) * sum_{k=1}^6 (-1)^{k-1} (2k - 1)!! / x^{2k}`.
       This avoids both cancellation in `x * Phi(x) + phi(x)` and `float64`
       subnormal underflow of `ndtr(x)` near `x ~ -37.5` (first omitted term at
       `x = -35` is `135135 / 35^12 ~ 4e-14`). A temporary exponent shift of `+64`
       keeps `phi(x)` in normal `float64` range out to `|x| ~ 39.3` before
       differencing and unscaling by `exp(-64)`.
    3. 4th-order midpoint Taylor series for `|z1 - z0| < 1e-3`: averaging
       `Phi(z_mid + s)` over `[-dz/2, +dz/2]` cancels odd powers and yields
       `Phi(z_mid) + (dz^2 / 24) * Phi''(z_mid) + (dz^4 / 1920) * Phi''''(z_mid)`
       using `Phi^{(n+1)}(z) = (-1)^n He_n(z) phi(z)`. At `|dz| = 1e-3`, the
       omitted `O(dz^6 / 322560)` remainder is `<= 1e-23 << eps_float64`, avoiding
       `0 / 0` cancellation and keeping `jax.grad`/`jax.hessian` smooth at `z1 == z0`.
    """
    inv_sqrt_2pi = 1.0 / jnp.sqrt(2.0 * jnp.pi)
    dz = z1 - z0
    z_mid = 0.5 * (z0 + z1)
    is_small = jnp.abs(dz) < 1e-3

    # 4th-order midpoint Taylor expansion for |dz| < 1e-3 (weights 1/24 = 1/(2!*3*2^2), 1/1920 = 1/(4!*5*2^4))
    phi_mid = inv_sqrt_2pi * jnp.exp(-0.5 * z_mid * z_mid)
    dz2 = dz * dz
    taylor = (
        jsp.ndtr(z_mid)
        - (dz2 / 24.0) * z_mid * phi_mid
        + (dz2 * dz2 / 1920.0) * (3.0 * z_mid - z_mid * z_mid * z_mid) * phi_mid
    )

    # shift exponent by +64 below -35 so exp(-0.5 * x^2) stays normal float64 past |x| = 37.6
    # before differencing and unscaling by exp(-64).
    shift = jnp.where(jnp.maximum(z0, z1) < -35.0, 64.0, 0.0)

    def integral(x):
        pdf = inv_sqrt_2pi * jnp.exp(shift - 0.5 * x**2)
        u = 1.0 / jnp.where(x < -35.0, x, -35.0)**2
        # horner form of u * sum_{k=0}^5 (-1)^k * (2k+1)!! * u^k
        mills = u * (1 - u * (3 - u * (15 - u * (105 - u * (945 - u * 10395)))))
        return jnp.where(x < -35.0, pdf * mills, x * jsp.ndtr(x) + pdf)

    dz_safe = jnp.where(is_small, 1.0, dz)
    exact = (integral(z1) - integral(z0)) / dz_safe * jnp.exp(-shift)

    return jnp.where(is_small, taylor, exact)


def _normal_density_cell_average(z0, z1):
    """Average the standard-normal PDF `phi(t)` across each linear quantile cell `[z0, z1]`.

    Long Details:
    -------------
    Evaluates `(1 / (z1 - z0)) * int_{z0}^{z1} phi(t) dt = (Phi(z1) - Phi(z0)) / (z1 - z0)`
    after reflecting into the lower tail (`mid > 0 -> -z`) to avoid upper-tail
    cancellation against `1`. For `|z1 - z0| < 1e-3`, switches to the 4th-order midpoint Taylor series
    using probabilists' Hermite derivatives `phi''(z) = (z^2 - 1) * phi(z)` and `phi''''(z) = (z^4 - 6*z^2 + 3) * phi(z)`,
    whose omitted `O(dz^6 / 322560)` remainder is below `float64` machine epsilon.
    """
    mid = 0.5 * (z0 + z1)
    dz = z1 - z0
    small = jnp.abs(dz) < 1e-3
    # reflect to keep both CDFs in the lower tail and use the midpoint series at dz=0.
    sign = jnp.where(mid > 0, -1.0, 1.0)
    gap = jsp.ndtr(sign * z1) - jsp.ndtr(sign * z0)
    analytic = sign * gap / jnp.where(small, 1.0, dz)
    pdf = jnp.exp(-0.5 * mid**2) / jnp.sqrt(2 * jnp.pi)
    series = pdf * (1 + dz**2 * (mid**2 - 1) / 24
                    + dz**4 * (mid**4 - 6 * mid**2 + 3) / 1920)
    return jnp.where(small, series, analytic)


@jax.jit
def _narrow_bin_masses(interior, z0, z1, width):
    # For narrow observable bins, CDF subtraction also loses precision within a cell.
    # Integrate the convolved density across these bins with two-point Gauss quadrature.
    narrow = width < 1e-3

    def repair_narrow(masses):
        center0 = z0[:-1] + 0.5 * width
        center1 = z1[:-1] + 0.5 * width
        node = width / jnp.sqrt(12.0)
        density = (_normal_density_cell_average(center0 - node, center1 - node)
                   + _normal_density_cell_average(center0 + node, center1 + node)) / 2
        return jnp.where(narrow, width * density, masses)

    return jax.lax.cond(jnp.any(narrow), repair_narrow, lambda masses: masses, interior)


def _jax_cell_quantiles_to_probs(
    q_lo: jnp.ndarray,
    q_hi: jnp.ndarray,
    weights: jnp.ndarray,
    interior_edges: jnp.ndarray,
    smooth_width: float,
) -> jnp.ndarray:
    """Push piecewise-linear quantile cells onto observable bins via Gaussian-CDF convolution.

    Integrates a Gaussian smoothing kernel of width `smooth_width` analytically
    over every linear quantile cell `[q_lo[c], q_hi[c]]` weighted by `weights[c]`,
    repairing narrow bins with two-point Gauss quadrature to prevent cancellation.

    Returns strictly positive bin probabilities summing identically to `1.0`.
    """
    if interior_edges.size == 0:
        return jnp.ones((1,), dtype=q_lo.dtype)
    z0 = (interior_edges[:, None] - q_lo[None, :]) / smooth_width
    z1 = (interior_edges[:, None] - q_hi[None, :]) / smooth_width
    upper = (z0 + z1) > 0
    tail = _jax_phi_cell_average(jnp.where(upper, -z0, z0), jnp.where(upper, -z1, z1))
    # difference the smaller tails within each cell before mixing its mass into each bin.
    interior = jnp.where(upper[:-1], tail[:-1] - tail[1:],
                         jnp.where(upper[1:], 1.0 - tail[:-1] - tail[1:], tail[1:] - tail[:-1]))
    width = jnp.diff(interior_edges)[:, None] / smooth_width
    interior = _narrow_bin_masses(interior, z0, z1, width)
    first = jnp.where(upper[:1], 1.0 - tail[:1], tail[:1])
    last = jnp.where(upper[-1:], tail[-1:], 1.0 - tail[-1:])
    probs = jnp.concatenate([first, interior, last]) @ weights
    # At float64 precision the normalisation of this uniform addition is exactly one.
    return probs / jnp.sum(probs) + jnp.finfo(probs.dtype).tiny


def wasserstein_morph_multi_jax(
    q0: jnp.ndarray,
    dq_plus: jnp.ndarray,
    dq_minus: jnp.ndarray,
    y0: jnp.ndarray,
    log_kappa_plus: jnp.ndarray,
    log_kappa_minus: jnp.ndarray,
    interior_edges: jnp.ndarray,
    alphas: jnp.ndarray,
    *,
    smooth_width: float,
    weights: jnp.ndarray | None = None,
    blend: BlendMode = "c2",
    yield_mode: YieldMode = "c2_exp",
) -> jnp.ndarray:
    """Pure-JAX multi-systematic 1D Wasserstein-2 quantile morphing.

    Adds smooth two-sided quantile displacements across all `K` systematics onto
    the nominal quantile grid `q0`, pushes the morphed quantiles back onto the
    observable bins via the smooth Gaussian-CDF kernel, and scales by the
    interpolated total yield unless `yield_mode="shape_only"`.

    Parameters
    ----------
    q0 : jnp.ndarray
        Nominal quantile positions of shape `(M,)`.
    dq_plus, dq_minus : jnp.ndarray
        Quantile displacements for `+1` and `-1` sigma shifts, shape `(K, M)`.
    y0 : jnp.ndarray
        Scalar nominal total yield.
    log_kappa_plus, log_kappa_minus : jnp.ndarray
        Log yield ratios `log(Y_up / Y_0)` and `log(Y_down / Y_0)` of shape `(K,)`.
    interior_edges : jnp.ndarray
        Interior histogram bin edges of shape `(B - 1,)`.
    alphas : jnp.ndarray
        Nuisance parameter vector of shape `(K,)`.
    smooth_width : float
        Gaussian smoothing kernel width `h` in observable units.
    weights : jnp.ndarray or None, optional
        Quadrature weights of shape `(M,)` summing to 1. Defaults to uniform `1 / M`.
    blend : {"slerp", "quadratic", "c1", "c2"}, default="c2"
        Two-sided blending kernel applied to quantile displacements.
    yield_mode : {"shape_only", "piecewise_exp", "c1_exp", "c2_exp"}, default="c2_exp"
        Total-yield interpolation mode (`"shape_only"` returns unit-sum probabilities).

    Returns
    -------
    jnp.ndarray
        Predicted bin probabilities or expected bin yields of shape `(B,)`.
    """
    a_vec = jnp.atleast_1d(jnp.asarray(alphas, dtype=jnp.float64))
    q_cur = jnp.asarray(q0, dtype=jnp.float64)
    log_scale = jnp.asarray(0.0, dtype=jnp.float64)

    ymap: dict[YieldMode, BlendMode] = {
        "piecewise_exp": "slerp",
        "c1_exp": "c1",
        "c2_exp": "c2",
    }

    for k in range(dq_plus.shape[0]):
        q_cur = q_cur + _jax_blend(a_vec[k], dq_plus[k], dq_minus[k], blend)
        if yield_mode != "shape_only":
            log_scale = log_scale + _jax_blend(
                a_vec[k], log_kappa_plus[k], log_kappa_minus[k], ymap[yield_mode]
            )

    if weights is None:
        weights = jnp.full_like(q_cur, 1.0 / q_cur.size)
    probs = _jax_cell_quantiles_to_probs(q_cur, q_cur, weights, interior_edges, smooth_width)
    if yield_mode == "shape_only":
        return probs
    return (y0 * jnp.exp(log_scale)) * probs


def wasserstein_morph_jax(
    nom: np.ndarray,
    up: np.ndarray,
    down: np.ndarray,
    bin_edges: np.ndarray,
    alpha: jnp.ndarray | float,
    *,
    blend: BlendMode = "c2",
    yield_mode: YieldMode = "c2_exp",
    smooth: float = 0.2,
) -> jnp.ndarray:
    """Convenience single-NP functional 1D Wasserstein-2 morphing in JAX.

    Constructs a `WassersteinMorpher` for `(nom, up, down)` on `bin_edges` and
    evaluates it at `alpha`. For repeated evaluations inside a fit or JIT loop,
    instantiate `WassersteinMorpher` once outside the traced function so anchor
    quantile cells are precomputed only once.

    Parameters
    ----------
    nom, up, down : np.ndarray
        Nominal, `+1` sigma, and `-1` sigma 1D histogram templates of shape `(B,)`.
    bin_edges : np.ndarray
        Strictly increasing bin edges of shape `(B + 1,)`.
    alpha : jnp.ndarray or float
        Scalar nuisance parameter value.
    blend : {"slerp", "quadratic", "c1", "c2"}, default="c2"
        Two-sided quantile blending scheme.
    yield_mode : {"shape_only", "piecewise_exp", "c1_exp", "c2_exp"}, default="c2_exp"
        Total-yield scaling scheme.
    smooth : float, default=0.2
        Gaussian kernel width expressed as a fraction of the median bin width.

    Returns
    -------
    jnp.ndarray
        Differentiable predicted bin yields (or shape probabilities) of shape `(B,)`.
    """
    morpher = WassersteinMorpher(
        nom,
        up,
        down,
        bin_edges=bin_edges,
        blend=blend,
        yield_mode=yield_mode,
        smooth=smooth,
    )
    return morpher.predict_jax(alpha)


class WassersteinMorpher:
    """JAX-differentiable 1D horizontal (Wasserstein-2 quantile) template morpher.

    Precomputes exact common piecewise-linear inverse-CDF cells and anchor
    quantile displacements once on construction, then evaluates smooth,
    strictly positive, unit-shape-sum predictions in JAX or NumPy for one or
    more systematics.
    """

    def __init__(
        self,
        nominal: np.ndarray,
        up: np.ndarray | None = None,
        down: np.ndarray | None = None,
        systematics: Sequence[Systematic] | None = None,
        *,
        bin_edges: np.ndarray | None = None,
        blend: BlendMode = "c2",
        yield_mode: YieldMode = "c2_exp",
        smooth: float = 0.2,
    ) -> None:
        """Wasserstein-2 morpher and cache anchor quantile cells.

        Parameters
        ----------
        nominal : np.ndarray
            Nominal 1D bin yields of shape `(B,)`.
        up, down : np.ndarray, optional
            Single-systematic `+1` and `-1` sigma templates (mutually exclusive
            with `systematics`).
        systematics : Sequence[Systematic], optional
            Sequence of `K` two-sided `Systematic` templates for multi-NP morphing.
        bin_edges : np.ndarray, optional
            Strictly increasing bin edges of shape `(B + 1,)`. Defaults to `0, 1, ..., B`.
        blend : {"slerp", "quadratic", "c1", "c2"}, default="c2"
            Two-sided blending curve applied to quantile displacements.
        yield_mode : {"shape_only", "piecewise_exp", "c1_exp", "c2_exp"}, default="c2_exp"
            Total-yield interpolation scheme.
        smooth : float, default=0.2
            Gaussian pushforward smoothing width as a fraction of the median bin width.
        """
        if systematics is None:
            if up is None or down is None:
                raise GeometryError("Provide either (up, down) or systematics.")
            systs = [Systematic(up=up, down=down, name="sys_0")]
        else:
            if up is not None or down is not None:
                raise GeometryError("Provide either (up, down) or systematics, not both.")
            systs = list(systematics)
            if len(systs) == 0:
                raise GeometryError("systematics must be non-empty.")

        if blend not in ("slerp", "quadratic", "c1", "c2"):
            raise ValueError(f"Unknown blend={blend!r}.")
        if yield_mode not in ("shape_only", "piecewise_exp", "c1_exp", "c2_exp"):
            raise ValueError(f"Unknown yield_mode={yield_mode!r}.")
        if smooth <= 0.0:
            raise ValueError("smooth must be strictly positive (fraction of median bin width).")

        self.nominal = np.asarray(nominal, dtype=float)
        self.n_bins = self.nominal.shape[0]
        if bin_edges is None:
            self.bin_edges = np.arange(self.n_bins + 1, dtype=float)
        else:
            self.bin_edges = np.asarray(bin_edges, dtype=float)
            if self.bin_edges.ndim != 1 or len(self.bin_edges) != self.n_bins + 1:
                raise GeometryError("bin_edges must be 1D with length n_bins + 1.")
            if np.any(np.diff(self.bin_edges) <= 0.0):
                raise GeometryError("bin_edges must be strictly increasing.")

        self.blend: BlendMode = blend
        self.yield_mode: YieldMode = yield_mode
        self.smooth = float(smooth)
        self.smooth_width = float(smooth * np.median(np.diff(self.bin_edges)))
        self.systematics = tuple(systs)
        self.n_params = len(self.systematics)

        all_templates = [self.nominal] + [t for sys in self.systematics for t in (sys.up, sys.down)]
        u_edges, self.u_weights, quantiles = _anchor_cells(all_templates, self.bin_edges)
        self.u_lo, self.u_hi = u_edges[:-1], u_edges[1:]
        self.u_grid = 0.5 * (self.u_lo + self.u_hi)
        q0_lo, q0_hi, y0 = quantiles[0]
        self.y0 = y0
        self.q0 = 0.5 * (q0_lo + q0_hi)

        dq_lo_p, dq_lo_m, dq_hi_p, dq_hi_m, lp, lm = [], [], [], [], [], []
        for (qp_lo, qp_hi, yp), (qm_lo, qm_hi, ym) in zip(quantiles[1::2], quantiles[2::2]):
            dq_lo_p.append(qp_lo - q0_lo)
            dq_lo_m.append(qm_lo - q0_lo)
            dq_hi_p.append(qp_hi - q0_hi)
            dq_hi_m.append(qm_hi - q0_hi)
            lp.append(float(np.log(yp / y0)))
            lm.append(float(np.log(ym / y0)))

        # Store JAX arrays for fast jit/grad/hessian calls
        self._q0_lo_j = jnp.asarray(q0_lo, dtype=jnp.float64)
        self._q0_hi_j = jnp.asarray(q0_hi, dtype=jnp.float64)
        self._dq_lo_p_j = jnp.asarray(np.stack(dq_lo_p, axis=0), dtype=jnp.float64)
        self._dq_lo_m_j = jnp.asarray(np.stack(dq_lo_m, axis=0), dtype=jnp.float64)
        self._dq_hi_p_j = jnp.asarray(np.stack(dq_hi_p, axis=0), dtype=jnp.float64)
        self._dq_hi_m_j = jnp.asarray(np.stack(dq_hi_m, axis=0), dtype=jnp.float64)
        self._y0_j = jnp.asarray(y0, dtype=jnp.float64)
        self._lp_j = jnp.asarray(lp, dtype=jnp.float64)
        self._lm_j = jnp.asarray(lm, dtype=jnp.float64)
        self._interior_edges_j = jnp.asarray(self.bin_edges[1:-1], dtype=jnp.float64)
        self._weights_j = jnp.asarray(self.u_weights, dtype=jnp.float64)

    def _eval_jax(self, alpha: jnp.ndarray, *, yield_mode: YieldMode) -> jnp.ndarray:
        a_vec = jnp.atleast_1d(jnp.asarray(alpha, dtype=jnp.float64))
        q_lo = self._q0_lo_j
        q_hi = self._q0_hi_j
        log_scale = jnp.asarray(0.0, dtype=jnp.float64)
        ymap: dict[YieldMode, BlendMode] = {
            "piecewise_exp": "slerp",
            "c1_exp": "c1",
            "c2_exp": "c2",
        }
        for k in range(self.n_params):
            q_lo = q_lo + _jax_blend(a_vec[k], self._dq_lo_p_j[k], self._dq_lo_m_j[k], self.blend)
            q_hi = q_hi + _jax_blend(a_vec[k], self._dq_hi_p_j[k], self._dq_hi_m_j[k], self.blend)
            if yield_mode != "shape_only":
                log_scale = log_scale + _jax_blend(
                    a_vec[k], self._lp_j[k], self._lm_j[k], ymap[yield_mode]
                )
        probs = _jax_cell_quantiles_to_probs(
            q_lo, q_hi, self._weights_j, self._interior_edges_j, self.smooth_width
        )
        if yield_mode == "shape_only":
            return probs
        return (self._y0_j * jnp.exp(log_scale)) * probs

    def predict_shape_jax(self, alpha: jnp.ndarray | float | Sequence[float]) -> jnp.ndarray:
        """Return differentiable JAX shape probabilities `P(alpha)` summing identically to `1`."""
        return self._eval_jax(jnp.asarray(alpha, dtype=jnp.float64), yield_mode="shape_only")

    def predict_jax(self, alpha: jnp.ndarray | float | Sequence[float]) -> jnp.ndarray:
        """Return differentiable JAX expected bin yields `Y(alpha) * P(alpha)` (or shape if `shape_only`)."""
        return self._eval_jax(jnp.asarray(alpha, dtype=jnp.float64), yield_mode=self.yield_mode)

    def predict_shape(self, alpha: float | Sequence[float] | np.ndarray) -> np.ndarray:
        """Evaluate morphed unit-sum shape probabilities `P(alpha)` as a NumPy array."""
        return np.asarray(self.predict_shape_jax(alpha), dtype=float)

    def predict(self, alpha: float | Sequence[float] | np.ndarray) -> np.ndarray:
        """Evaluate morphed expected bin yields `Y(alpha) * P(alpha)` as a NumPy array."""
        return np.asarray(self.predict_jax(alpha), dtype=float)
