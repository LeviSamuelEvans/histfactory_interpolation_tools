"""Spherical geodesic template morphing and Riemannian Frechet simplex interpolation.

This module implements Hellinger/square-root sphere interpolation algorithms for binned
templates and continuous densities in a variety of formulations, given by:

    - Constant-speed spherical linear interpolation (slerp) and smooth two-sided geodesic morphing
      (`quadratic`,`c1`, and `c2` tangent-space blends followed by a Riemannian exponential map).

    - Multi-systematic composition via additive tangent-space sums or sequential (symmetrised)
      parallel transport on the unit sphere `S^{N-1}`.

    - N-simplex Riemannian center of mass (called the Frechet mean) interpolation with exact C0 shared-face
      continuity and constant-speed slerp edges.

    - Pure-JAX differentiable functional variants (`geodesic_morph_jax`, `geodesic_morph_multi_jax`)
      for gradient- and Hessian-based profile likelihood fits.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import jax.numpy as jnp
import numpy as np
from scipy.spatial import Delaunay

from ambientfisher.utils import (
    _extract_xobs,
    barycentric_weights_simplex,
    return_measure,
)

BlendMode = Literal["slerp", "quadratic", "c1", "c2"]
CombineMode = Literal["tangent", "transport", "transport_sym"]
YieldMode = Literal["shape_only", "piecewise_exp", "c1_exp", "c2_exp"]


class GeometryError(ValueError):
    """Raised when spherical density geometry inputs, charts, or iterative solves are degenerate."""

# Lightweight (up, down) container used only by the standalone GeodesicMorpher
# and WassersteinMorpher classes (evermore modifiers take up/down templates directly).
# TODO: reconsider whether to drop Systematic in favour of just accepting (K, B) up/down
# arrays directly (matching evermore_effects), or make `name` usable in predict().
@dataclass(frozen=True)
class Systematic:
    """Two-sided systematic template variation (`+1` sigma and `-1` sigma).

    Attributes
    ----------
    up : np.ndarray
        Template corresponding to the `+1` sigma nuisance parameter shift.
    down : np.ndarray
        Template corresponding to the `-1` sigma nuisance parameter shift.
    name : str, default=""
        Optional human-readable identifier for the systematic.
    """

    up: np.ndarray
    down: np.ndarray
    name: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "up", np.asarray(self.up, dtype=float))
        object.__setattr__(self, "down", np.asarray(self.down, dtype=float))
        if self.up.shape != self.down.shape:
            raise GeometryError(
                f"Systematic {self.name!r} up/down shapes differ: "
                f"{self.up.shape} vs {self.down.shape}."
            )

# euclidean dot product (discrete bins) or Riemann-weighted L2 inner product (uniform grid spacing dx)
def _dot(a: np.ndarray, b: np.ndarray, dx: float | None = None) -> float:
    val = float(np.dot(a, b))
    return val if dx is None else val * dx

# the L2 norm induced by _dot, clamped at 0 to guard against tiny negative floating-point roundoff
def _norm(a: np.ndarray, dx: float | None = None) -> float:
    val = _dot(a, a, dx=dx)
    return float(np.sqrt(max(val, 0.0)))

def to_sphere(
    values: np.ndarray,
    dx: float | None = None,
    eps: float = 1e-12,
) -> tuple[np.ndarray, float]:
    """Map non-negative yields or densities to a unit vector `q` on `S^{N-1}`.

    Separates total yield (or integral) from shape, floors the resulting
    probabilities at `eps`, takes square roots, and normalises so `<q, q> == 1`
    under the Euclidean inner product (`dx=None`) or the uniform grid inner
    product `dx * sum`.

    Parameters
    ----------
    values : np.ndarray
        1D array of non-negative bin yields or density values.
    dx : float or None, optional
        Uniform grid spacing for continuous densities (`None` for discrete bins).
    eps : float, default=1e-12
        Lower floor applied to normalised probabilities before taking `sqrt`.

    Returns
    -------
    tuple[np.ndarray, float]
        `(q, total_yield)` where `q` is unit-norm on `S^{N-1}` and `total_yield`
        is the original sum (or Riemann integral `dx * sum`).
    """
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise GeometryError(f"Expected 1D template array, got shape {arr.shape}.")
    if np.any(arr < -1e-15):
        raise GeometryError(f"Template contains negative entries (min={arr.min():.3e}).")

    total = float(np.sum(arr)) if dx is None else float(np.sum(arr) * dx)
    if total <= 0.0:
        raise GeometryError("Template has non-positive total yield/integral.")

    prob = np.maximum(arr / total, eps)
    q = np.sqrt(prob)
    norm = _norm(q, dx=dx)
    if norm <= 0.0:
        raise GeometryError("Square-root density has zero norm.")
    return q / norm, total


def sphere_log(
    q0: np.ndarray,
    q1: np.ndarray,
    dx: float | None = None,
) -> np.ndarray:
    """Compute the Riemannian logarithm `Log_{q0}(q1)` on the unit sphere `S^{N-1}`.

    Returns the tangent vector `v` in `T_{q0} S^{N-1}` whose length `||v||` equals
    the geodesic angle `omega = arccos(<q0, q1>)` and satisfies `Exp_{q0}(v) = q1`.
    Uses a Taylor expansion of `omega / sin(omega)` for small angles (`omega < 1e-6`).
    """
    cos_w = float(np.clip(_dot(q0, q1, dx=dx), -1.0, 1.0))
    if cos_w <= -1.0 + 1e-12:
        raise GeometryError("Logarithm is undefined for antipodal points on the sphere.")
    omega = float(np.arccos(cos_w))
    raw = q1 - cos_w * q0
    if omega < 1e-6:
        scale = 1.0 + (omega * omega) / 6.0 + 7.0 * (omega ** 4) / 360.0
    else:
        scale = omega / float(np.sin(omega))
    return scale * raw


def sphere_exp(
    q0: np.ndarray,
    v: np.ndarray,
    dx: float | None = None,
) -> np.ndarray:
    """Compute the Riemannian exponential `Exp_{q0}(v)` on the unit sphere `S^{N-1}`.

    Maps a tangent vector `v` in `T_{q0} S^{N-1}` along the great circle starting at
    `q0` with initial velocity `v`, using a Taylor expansion of `cos(phi)` and
    `sin(phi) / phi` near `||v|| = 0` and renormalising against floating-point drift.
    """
    phi_sq = _dot(v, v, dx=dx)
    if phi_sq < 1e-12:
        c = 1.0 - 0.5 * phi_sq + (phi_sq * phi_sq) / 24.0
        sinc = 1.0 - phi_sq / 6.0 + (phi_sq * phi_sq) / 120.0
    else:
        phi = float(np.sqrt(phi_sq))
        c = float(np.cos(phi))
        sinc = float(np.sin(phi)) / phi
    q = c * q0 + sinc * v
    norm = _norm(q, dx=dx)
    return q / norm if norm > 0.0 else q


def parallel_transport(
    q0: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    dx: float | None = None,
) -> np.ndarray:
    """Parallel transport tangent vector `w` at `q0` along `Exp_{q0}(t * v)` to `t = 1`.

    Preserves inner products and norms between tangent vectors as they move from
    `T_{q0} S^{N-1}` to `T_{Exp_{q0}(v)} S^{N-1}` along the unit-sphere geodesic.
    """
    phi_sq = _dot(v, v, dx=dx)
    wv = _dot(w, v, dx=dx)
    if phi_sq < 1e-12:
        sinc = 1.0 - phi_sq / 6.0 + (phi_sq * phi_sq) / 120.0
        one_minus_cos_over_sq = 0.5 - phi_sq / 24.0 + (phi_sq * phi_sq) / 720.0
    else:
        phi = float(np.sqrt(phi_sq))
        sinc = float(np.sin(phi)) / phi
        one_minus_cos_over_sq = (1.0 - float(np.cos(phi))) / phi_sq
    return w - (sinc * wv) * q0 - (one_minus_cos_over_sq * wv) * v


def slerp(
    q0: np.ndarray,
    q1: np.ndarray,
    t: float,
    dx: float | None = None,
) -> np.ndarray:
    """Constant-speed spherical linear interpolation/extrapolation on `S^{N-1}`.

    Evaluates `Exp_{q0}(t * Log_{q0}(q1))`, tracing the great circle through `q0`
    at `t = 0` and `q1` at `t = 1` with constant Fisher-Rao speed `2 * omega`.
    """
    return sphere_exp(q0, float(t) * sphere_log(q0, q1, dx=dx), dx=dx)


def frechet_mean(
    qs: np.ndarray,
    weights: np.ndarray,
    dx: float | None = None,
    max_iter: int = 80,
    tol: float = 1e-12,
    step: float = 1.0,
) -> tuple[np.ndarray, int]:
    """Compute the Riemannian center of mass on `S^{N-1}`.

    Solves the intrinsic optimality condition

        `sum_i weights[i] * Log_q(q_i) = 0`

    using backtracking-damped Riemannian gradient steps. Reduces identically to
    constant-speed SLERP on 2-vertex edges and supports both interior
    (`weights >= 0`) and extrapolated (negative-weight) barycentric coordinates.

    Parameters
    ----------
    qs : np.ndarray
        Unit-sphere vertices of shape `(m, B)`.
    weights : np.ndarray
        Barycentric weights of shape `(m,)` summing to 1.
    dx : float or None, optional
        Uniform grid spacing for continuous L2 inner products (`None` for discrete bins).
    max_iter : int, default=80
        Maximum number of Riemannian gradient iterations.
    tol : float, default=1e-12
        Convergence tolerance on the residual tangent norm `||sum_i w_i Log_q(q_i)||`.
    step : float, default=1.0
        Initial step size for backtracking line search.

    Returns
    -------
    tuple[np.ndarray, int]
        `(q_mean, n_iter)` containing the converged unit vector on `S^{N-1}` and
        the number of iterations performed.
    """
    q_arr = np.asarray(qs, dtype=float)
    w = np.asarray(weights, dtype=float)
    if q_arr.shape[0] != w.shape[0]:
        raise GeometryError("Number of vertices and weights must match.")

    # each vertex short-circuit
    if np.any(np.isclose(w, 1.0, atol=1e-14)) and np.allclose(np.sum(np.abs(w)), 1.0, atol=1e-13):
        idx = int(np.argmax(w))
        return q_arr[idx].copy(), 0

    # init from normalised linear combination (with a fallback to largest weight vertex)
    q_init = np.tensordot(w, q_arr, axes=(0, 0))
    init_norm = _norm(q_init, dx=dx)
    if init_norm > 1e-8 and np.all(q_init >= -0.5):
        q = q_init / init_norm
    else:
        q = q_arr[int(np.argmax(w))].copy()

    def _residual(q_cur: np.ndarray) -> np.ndarray:
        logs = np.array([sphere_log(q_cur, qi, dx=dx) for qi in q_arr], dtype=float)
        return np.tensordot(w, logs, axes=(0, 0))

    res = _residual(q)
    res_norm = _norm(res, dx=dx)
    if res_norm <= tol:
        return q, 0

    for it in range(1, max_iter + 1):
        eta = float(step)
        accepted = False
        for _ in range(20):
            cand = sphere_exp(q, eta * res, dx=dx)
            try:
                cand_res = _residual(cand)
            except GeometryError:
                eta *= 0.5
                continue
            cand_norm = _norm(cand_res, dx=dx)
            if cand_norm < res_norm or eta < 1e-6:
                q = cand
                res = cand_res
                res_norm = cand_norm
                accepted = True
                break
            eta *= 0.5
        if not accepted:
            raise GeometryError(
                f"Frechet mean update failed to descend (residual={res_norm:.3e})."
            )
        if res_norm <= tol:
            return q, it

    if res_norm > 1e-6:
        raise GeometryError(
            f"Frechet mean did not converge in {max_iter} iterations (residual={res_norm:.3e})."
        )
    return q, max_iter


def fisher_speed(
    q_fn: Callable[[float], np.ndarray],
    theta: float,
    eps: float = 1e-6,
    dx: float | None = None,
) -> float:
    """Estimate the Fisher-Rao speed `v(theta) = 2 * ||dq / dtheta||` via central differences.

    Because the Fisher-Rao metric on square-root densities is `4 * <dq, dq>`,
    the factor of `2` converts the Euclidean tangent norm on `S^{N-1}` into
    exact Fisher-Rao arc-length speed.
    """
    dq = (q_fn(theta + eps) - q_fn(theta - eps)) / (2.0 * eps)
    return 2.0 * _norm(dq, dx=dx)


def _blend_two_sided(
    theta: float,
    w_plus: np.ndarray | float,
    w_minus: np.ndarray | float,
    mode: BlendMode,
) -> np.ndarray | float:
    """Evaluate a two-sided vector/scalar blend matching

        `V(+1) = w_plus`, `V(-1) = w_minus`, `V(0) = 0`.

    Extrapolates linearly along `theta * w_plus` for `theta >= 1` and
    `(-theta) * w_minus` for `theta <= -1` (or on both rays directly for `mode="slerp"`),
    and joins the rays smoothly inside `(-1, 1)` using `quadratic`, `c1`, or `c2`
    polynomial blending.
    """
    t = float(theta)
    if mode == "slerp":
        return t * w_plus if t >= 0.0 else (-t) * w_minus
    if t >= 1.0:
        return t * w_plus
    if t <= -1.0:
        return (-t) * w_minus

    if mode == "quadratic":
        return 0.5 * t * (1.0 + t) * w_plus - 0.5 * t * (1.0 - t) * w_minus

    d = 0.5 * (w_plus - w_minus)
    s = 0.5 * (w_plus + w_minus)
    t2 = t * t
    if mode == "c1":
        return t * d + 0.5 * t2 * (3.0 - t2) * s
    if mode == "c2":
        return t * d + 0.125 * t2 * (15.0 - 10.0 * t2 + 3.0 * t2 * t2) * s
    raise ValueError(f"Unknown blend mode {mode!r}; expected 'slerp', 'quadratic', 'c1', or 'c2'.")


class GeodesicMorpher:
    """Constant-speed and smooth two-sided geodesic template morphing on `S^{N-1}`.

    Separates total yield from shape probability, embeds shapes on the unit
    Hellinger sphere `q = sqrt(P)`, builds smooth tangent-space trajectories
    `V_k(theta_k)` in `T_{q0} S^{N-1}` for one or more systematics, and maps
    back to the sphere via the Riemannian exponential map (`combine="tangent"`)
    or sequential parallel transport (`combine="transport"` or `"transport_sym"`).

    Parameters
    ----------
    nominal : np.ndarray
        Nominal 1D bin yields or density values.
    up, down : np.ndarray, optional
        Single-systematic `+1` and `-1` sigma templates (mutually exclusive
        with `systematics`).
    systematics : Sequence[Systematic], optional
        Sequence of `K` two-sided `Systematic` templates.
    blend : {"slerp", "quadratic", "c1", "c2"}, default="c2"
        Two-sided tangent-space blending kernel.
    combine : {"tangent", "transport", "transport_sym"}, default="tangent"
        Multi-systematic composition rule on `S^{N-1}`.
    yield_mode : {"shape_only", "piecewise_exp", "c1_exp", "c2_exp"}, default="c2_exp"
        Total-yield interpolation scheme (`"shape_only"` returns unit-normalised shapes).
    order : Sequence[int], optional
        Permutation of `0 .. K - 1` used when `combine` involves parallel transport.
    dx : float or None, optional
        Uniform grid spacing for continuous densities (`None` for discrete histograms).
    eps : float, default=1e-12
        Probability floor applied before mapping templates to `S^{N-1}`.
    """

    def __init__(
        self,
        nominal: np.ndarray,
        up: np.ndarray | None = None,
        down: np.ndarray | None = None,
        systematics: Sequence[Systematic] | None = None,
        *,
        blend: BlendMode = "c2",
        combine: CombineMode = "tangent",
        yield_mode: YieldMode = "c2_exp",
        order: Sequence[int] | None = None,
        dx: float | None = None,
        eps: float = 1e-12,
    ) -> None:
        if systematics is None:
            if up is None or down is None:
                raise GeometryError(
                    "Provide either (up, down) or a sequence of Systematic objects."
                )
            systs = [Systematic(up=up, down=down, name="sys_0")]
        else:
            if up is not None or down is not None:
                raise GeometryError("Provide either (up, down) or systematics, not both.")
            systs = list(systematics)
            if len(systs) == 0:
                raise GeometryError("systematics must be non-empty.")

        if blend not in ("slerp", "quadratic", "c1", "c2"):
            raise ValueError(f"Unknown blend={blend!r}.")
        if combine not in ("tangent", "transport", "transport_sym"):
            raise ValueError(f"Unknown combine={combine!r}.")
        if yield_mode not in ("shape_only", "piecewise_exp", "c1_exp", "c2_exp"):
            raise ValueError(f"Unknown yield_mode={yield_mode!r}.")

        self.dx = dx
        self.eps = float(eps)
        self.blend: BlendMode = blend
        self.combine: CombineMode = combine
        self.yield_mode: YieldMode = yield_mode
        self.systematics: tuple[Systematic, ...] = tuple(systs)
        self.n_params = len(self.systematics)

        self.nominal = np.asarray(nominal, dtype=float)
        self.q0, self.y0 = to_sphere(self.nominal, dx=dx, eps=self.eps)

        self.w_plus: list[np.ndarray] = []
        self.w_minus: list[np.ndarray] = []
        self.omega_plus: np.ndarray = np.empty(self.n_params, dtype=float)
        self.omega_minus: np.ndarray = np.empty(self.n_params, dtype=float)
        self.kappa_plus: np.ndarray = np.empty(self.n_params, dtype=float)
        self.kappa_minus: np.ndarray = np.empty(self.n_params, dtype=float)

        for k, sys in enumerate(self.systematics):
            if sys.up.shape != self.nominal.shape:
                raise GeometryError(
                    f"Systematic {k} shape {sys.up.shape} != nominal shape {self.nominal.shape}."
                )
            qp, yp = to_sphere(sys.up, dx=dx, eps=self.eps)
            qm, ym = to_sphere(sys.down, dx=dx, eps=self.eps)
            wp = sphere_log(self.q0, qp, dx=dx)
            wm = sphere_log(self.q0, qm, dx=dx)
            self.w_plus.append(wp)
            self.w_minus.append(wm)
            self.omega_plus[k] = _norm(wp, dx=dx)
            self.omega_minus[k] = _norm(wm, dx=dx)
            self.kappa_plus[k] = yp / self.y0
            self.kappa_minus[k] = ym / self.y0

        if order is None:
            self.order: tuple[int, ...] = tuple(range(self.n_params))
        else:
            ord_t = tuple(int(i) for i in order)
            if sorted(ord_t) != list(range(self.n_params)):
                raise ValueError(f"order must be a permutation of 0..{self.n_params - 1}.")
            self.order = ord_t

    def _as_theta_vec(self, theta: float | Sequence[float] | np.ndarray) -> np.ndarray:
        arr = np.atleast_1d(np.asarray(theta, dtype=float))
        if arr.ndim != 1 or arr.shape[0] != self.n_params:
            raise ValueError(
                f"Expected theta with {self.n_params} parameter(s), got shape {arr.shape}."
            )
        return arr

    def tangent(self, k: int, theta_k: float) -> np.ndarray:
        """Evaluate the blended tangent vector `V_k(theta_k)` in `T_{q0} S^{N-1}` for systematic `k`."""
        return np.asarray(
            _blend_two_sided(theta_k, self.w_plus[k], self.w_minus[k], self.blend),
            dtype=float,
        )

    def _apply_transport_order(
        self,
        tangents: list[np.ndarray],
        order: Sequence[int],
    ) -> np.ndarray:
        q = self.q0.copy()
        rem = [tangents[i].copy() for i in order]
        for step_idx in range(len(rem)):
            v = rem[step_idx]
            q_next = sphere_exp(q, v, dx=self.dx)
            for j in range(step_idx + 1, len(rem)):
                rem[j] = parallel_transport(q, v, rem[j], dx=self.dx)
            q = q_next
        return q

    def predict_sqrt(
        self,
        theta: float | Sequence[float] | np.ndarray,
        *,
        combine: CombineMode | None = None,
        order: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Return the morphed unit-norm square-root density `q(theta)` on `S^{N-1}`."""
        t_vec = self._as_theta_vec(theta)
        tangents = [self.tangent(k, float(t_vec[k])) for k in range(self.n_params)]
        mode = self.combine if combine is None else combine

        if mode == "tangent" or self.n_params == 1:
            v_total = np.sum(tangents, axis=0)
            return sphere_exp(self.q0, v_total, dx=self.dx)

        ord_use = self.order if order is None else tuple(order)
        if mode == "transport":
            return self._apply_transport_order(tangents, ord_use)

        if mode == "transport_sym":
            q_fwd = self._apply_transport_order(tangents, ord_use)
            q_rev = self._apply_transport_order(tangents, tuple(reversed(ord_use)))
            q_mid, _ = frechet_mean(
                np.stack([q_fwd, q_rev], axis=0),
                np.array([0.5, 0.5]),
                dx=self.dx,
            )
            return q_mid

        raise ValueError(f"Unknown combine mode {mode!r}.")

    def predict_shape(
        self,
        theta: float | Sequence[float] | np.ndarray,
        *,
        combine: CombineMode | None = None,
        order: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Return the morphed shape probability density `P(theta) = q(theta)^2`."""
        q = self.predict_sqrt(theta, combine=combine, order=order)
        return q * q

    def predict_yield(self, theta: float | Sequence[float] | np.ndarray) -> float:
        """Return the morphed total yield `Y(theta)` (or `1.0` when `yield_mode="shape_only"`)."""
        if self.yield_mode == "shape_only":
            return 1.0
        t_vec = self._as_theta_vec(theta)
        log_scale = 0.0
        blend_map: dict[YieldMode, BlendMode] = {
            "piecewise_exp": "slerp",
            "c1_exp": "c1",
            "c2_exp": "c2",
        }
        ymode = blend_map[self.yield_mode]
        for k in range(self.n_params):
            lp = float(np.log(self.kappa_plus[k]))
            lm = float(np.log(self.kappa_minus[k]))
            log_scale += float(_blend_two_sided(float(t_vec[k]), lp, lm, ymode))
        return float(self.y0 * np.exp(log_scale))

    def predict(
        self,
        theta: float | Sequence[float] | np.ndarray,
        *,
        combine: CombineMode | None = None,
        order: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Return the morphed expected bin yields `Y(theta) * P(theta)`."""
        shape = self.predict_shape(theta, combine=combine, order=order)
        return self.predict_yield(theta) * shape

    def fisher_speed(
        self,
        theta: float | Sequence[float] | np.ndarray,
        direction: Sequence[float] | np.ndarray | None = None,
        eps: float = 1e-6,
    ) -> float:
        """Compute the directional Fisher-Rao speed `2 * ||d/dt q(theta + t * direction)||` at `t = 0`."""
        t0 = self._as_theta_vec(theta)
        if direction is None:
            if self.n_params != 1:
                raise ValueError("direction must be provided for multi-parameter morphers.")
            d_vec = np.array([1.0])
        else:
            d_vec = np.asarray(direction, dtype=float)
            if d_vec.shape != (self.n_params,):
                raise ValueError(f"direction must have shape ({self.n_params},).")
        return fisher_speed(lambda s: self.predict_sqrt(t0 + s * d_vec), 0.0, eps=eps, dx=self.dx)

# TODO: naming
class FrechetSimplexInterpolator:
    """N-simplex spherical interpolator using the Riemannian Frechet mean on `S^{N-1}`.

    Completely symmetric in the simplex vertices (no chart reference vertex
    needed), so it is C0 continuous across all shared faces of any triangulation,
    reduces identically to constant-speed SLERP along every 1D edge, and
    optionally extrapolates beyond the convex hull via the nearest simplex.

    Parameters
    ----------
    anchor_alphas : np.ndarray
        Anchor coordinates in parameter space of shape `(M,)` or `(M, d)`.
    anchor_pdfs : Sequence[callable or np.ndarray]
        Anchor probability densities or histograms at each anchor point.
    x_grid : np.ndarray or None, optional
        Uniform observable grid for continuous densities (`None` for discrete bins).
    extrapolate : bool, default=False
        If `True`, extrapolate outside the convex hull using the nearest simplex's
        barycentric weights (otherwise return `None`).
    eps : float, default=1e-12
        Probability floor applied before mapping anchors onto `S^{N-1}`.
    """

    def __init__(
        self,
        anchor_alphas: np.ndarray,
        anchor_pdfs,
        x_grid: np.ndarray | None = None,
        *,
        extrapolate: bool = False,
        eps: float = 1e-12,
    ) -> None:
        alphas = np.asarray(anchor_alphas, dtype=float)
        if alphas.ndim == 1:
            alphas = alphas[:, None]
        self.anchor_alphas = alphas
        self.n_anchors, self.n_params = alphas.shape
        self.x = None if x_grid is None else np.asarray(x_grid, dtype=float)
        self.dx = None if self.x is None else float(return_measure(self.x))
        self.extrapolate = bool(extrapolate)
        self.eps = float(eps)

        qs = []
        for p in anchor_pdfs:
            vals = p(self.x) if callable(p) else np.asarray(p, dtype=float)
            q_i, _ = to_sphere(vals, dx=self.dx, eps=self.eps)
            qs.append(q_i)
        self.q = np.array(qs, dtype=float)

        if self.n_params == 1:
            self.triangulation = None
            order = np.argsort(self.anchor_alphas[:, 0])
            self.simplices = np.column_stack([order[:-1], order[1:]])
        else:
            self.triangulation = Delaunay(self.anchor_alphas)
            self.simplices = self.triangulation.simplices

        self._simplex_centroids = np.array(
            [self.anchor_alphas[s].mean(axis=0) for s in self.simplices],
            dtype=float,
        )

    def _locate_simplex(self, alpha: np.ndarray) -> int:
        if self.triangulation is not None:
            idx = int(self.triangulation.find_simplex(alpha))
            if idx != -1:
                return idx
            if not self.extrapolate:
                return -1
            dists = np.linalg.norm(self._simplex_centroids - alpha[None, :], axis=1)
            return int(np.argmin(dists))

        # 1D interval lookup
        a = float(alpha[0])
        for idx, (i0, i1) in enumerate(self.simplices):
            lo, hi = self.anchor_alphas[i0, 0], self.anchor_alphas[i1, 0]
            if lo <= a <= hi:
                return idx
        if not self.extrapolate:
            return -1
        if a < self.anchor_alphas[self.simplices[0, 0], 0]:
            return 0
        return len(self.simplices) - 1

    def predict_sqrt(self, alpha: float | Sequence[float] | np.ndarray) -> np.ndarray | None:
        """Predict the unit-norm square-root density `q(alpha)` via the Frechet mean on `S^{N-1}`."""
        alpha_arr = np.atleast_1d(np.asarray(alpha, dtype=float))
        simplex_idx = self._locate_simplex(alpha_arr)
        if simplex_idx == -1:
            return None
        verts = self.simplices[simplex_idx]
        anchors = self.anchor_alphas[verts]
        weights = barycentric_weights_simplex(alpha_arr, anchors)
        q_mean, _ = frechet_mean(self.q[verts], weights, dx=self.dx)
        return q_mean

    def predict(
        self,
        alpha: float | Sequence[float] | np.ndarray,
        xobs=None,
    ) -> np.ndarray | None:
        """Predict the interpolated probability density `p(alpha) = q(alpha)^2` (or at `xobs`)."""
        q = self.predict_sqrt(alpha)
        if q is None:
            return None
        p_alpha = q * q
        if xobs is not None:
            if self.x is None:
                raise ValueError("xobs requires x_grid to be provided.")
            p_alpha = _extract_xobs(p_alpha, self.x, xobs)
        return p_alpha


def _jax_sphere_log(q0: jnp.ndarray, q1: jnp.ndarray) -> jnp.ndarray:
    cos_w = jnp.clip(jnp.sum(q0 * q1), -1.0 + 1e-7, 1.0)
    raw = q1 - cos_w * q0
    # avoid arccos gradient singularity by using atan2(||raw||, cos_w)
    sin_w_sq = jnp.sum(raw * raw)
    sin_w = jnp.sqrt(jnp.where(sin_w_sq > 0.0, sin_w_sq, 1.0))
    omega = jnp.where(sin_w_sq > 0.0, jnp.arctan2(sin_w, cos_w), 0.0)
    scale = jnp.where(
        omega < 1e-4,
        1.0 + (omega * omega) / 6.0,
        omega / jnp.where(omega < 1e-4, 1.0, jnp.sin(omega)),
    )
    return scale * raw


def _jax_sphere_exp(q0: jnp.ndarray, v: jnp.ndarray, weight: float = 1.0) -> jnp.ndarray:
    phi_sq = weight * jnp.sum(v * v)
    phi_safe = jnp.sqrt(jnp.where(phi_sq > 1e-8, phi_sq, 1.0))
    c = jnp.where(
        phi_sq > 1e-8,
        jnp.cos(phi_safe),
        1.0 - 0.5 * phi_sq + (phi_sq * phi_sq) / 24.0,
    )
    sinc = jnp.where(
        phi_sq > 1e-8,
        jnp.sin(phi_safe) / phi_safe,
        1.0 - phi_sq / 6.0 + (phi_sq * phi_sq) / 120.0,
    )
    return c * q0 + sinc * v


def _jax_blend(
    alpha: jnp.ndarray,
    w_plus: jnp.ndarray,
    w_minus: jnp.ndarray,
    blend: BlendMode,
) -> jnp.ndarray:
    if blend == "slerp":
        return jnp.where(alpha >= 0.0, alpha * w_plus, (-alpha) * w_minus)

    out_p = alpha * w_plus
    out_m = (-alpha) * w_minus
    if blend == "quadratic":
        v_in = 0.5 * alpha * (1.0 + alpha) * w_plus - 0.5 * alpha * (1.0 - alpha) * w_minus
    elif blend == "c1":
        d = 0.5 * (w_plus - w_minus)
        s = 0.5 * (w_plus + w_minus)
        a2 = alpha * alpha
        v_in = alpha * d + 0.5 * a2 * (3.0 - a2) * s
    elif blend == "c2":
        d = 0.5 * (w_plus - w_minus)
        s = 0.5 * (w_plus + w_minus)
        a2 = alpha * alpha
        v_in = alpha * d + 0.125 * a2 * (15.0 - 10.0 * a2 + 3.0 * a2 * a2) * s
    else:
        raise ValueError(f"Unknown blend={blend!r}.")

    return jnp.where(alpha >= 1.0, out_p, jnp.where(alpha <= -1.0, out_m, v_in))


def geodesic_morph_jax(
    nom: jnp.ndarray,
    up: jnp.ndarray,
    down: jnp.ndarray,
    alpha: jnp.ndarray | float,
    *,
    blend: BlendMode = "c2",
    yield_mode: YieldMode = "c2_exp",
    eps: float = 1e-12,
) -> jnp.ndarray:
    """JAX-differentiable two-sided spherical geodesic template morphing.

    Separates total yield from shape on `S^{N-1}`, computes the smooth blended
    tangent trajectory for a single systematic, and maps back via `Exp_{q0}`.
    Safe for `jax.jit`, `jax.grad`, and `jax.hessian` at `alpha = 0` and for
    degenerate pure-normalisation systematics (`up_shape == nom_shape`).

    Parameters
    ----------
    nom, up, down : jnp.ndarray
        Nominal, `+1` sigma, and `-1` sigma non-negative 1D bin yield arrays.
    alpha : jnp.ndarray or float
        Scalar nuisance parameter value.
    blend : {"slerp", "quadratic", "c1", "c2"}, default="c2"
        Two-sided tangent-space blending kernel.
    yield_mode : {"shape_only", "piecewise_exp", "c1_exp", "c2_exp"}, default="c2_exp"
        Total-yield interpolation scheme (`"shape_only"` returns unit-sum probabilities).
    eps : float, default=1e-12
        Probability floor applied before mapping templates onto `S^{N-1}`.

    Returns
    -------
    jnp.ndarray
        Differentiable predicted bin yields (or shape probabilities) of shape `(B,)`.
    """
    nom_arr = jnp.asarray(nom, dtype=jnp.float64)
    up_arr = jnp.asarray(up, dtype=jnp.float64)
    down_arr = jnp.asarray(down, dtype=jnp.float64)
    a = jnp.asarray(alpha, dtype=jnp.float64)

    y0 = jnp.sum(nom_arr)
    yp = jnp.sum(up_arr)
    ym = jnp.sum(down_arr)

    def _embed(arr: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
        q = jnp.sqrt(jnp.maximum(arr / y, eps))
        return q / jnp.sqrt(jnp.sum(q * q))

    q0 = _embed(nom_arr, y0)
    qp = _embed(up_arr, yp)
    qm = _embed(down_arr, ym)

    wp = _jax_sphere_log(q0, qp)
    wm = _jax_sphere_log(q0, qm)

    v = _jax_blend(a, wp, wm, blend)
    q_morphed = _jax_sphere_exp(q0, v)
    prob = q_morphed * q_morphed

    if yield_mode == "shape_only":
        return prob

    lp = jnp.log(yp / y0)
    lm = jnp.log(ym / y0)
    ymap: dict[YieldMode, BlendMode] = {
        "piecewise_exp": "slerp",
        "c1_exp": "c1",
        "c2_exp": "c2",
    }
    log_scale = _jax_blend(a, lp, lm, ymap[yield_mode])
    return (y0 * jnp.exp(log_scale)) * prob


def geodesic_morph_multi_jax(
    nom: jnp.ndarray,
    ups: jnp.ndarray,
    downs: jnp.ndarray,
    alphas: jnp.ndarray,
    *,
    blend: BlendMode = "c2",
    yield_mode: YieldMode = "c2_exp",
    eps: float = 1e-12,
) -> jnp.ndarray:
    """JAX-differentiable multi-systematic additive tangent-space geodesic morphing.

    Sums the blended tangent vectors `V_k(alphas[k])` across all `K` systematics
    in `T_{q0} S^{N-1}`, applies a single Riemannian exponential map, and scales
    by the combined log-yield factor unless `yield_mode="shape_only"`.

    Parameters
    ----------
    nom : jnp.ndarray
        Nominal template of shape `(N_bins,)`.
    ups : jnp.ndarray
        `+1` sigma templates of shape `(K, N_bins)`.
    downs : jnp.ndarray
        `-1` sigma templates of shape `(K, N_bins)`.
    alphas : jnp.ndarray
        Nuisance parameter vector of shape `(K,)`.
    blend : {"slerp", "quadratic", "c1", "c2"}, default="c2"
        Two-sided tangent-space blending kernel.
    yield_mode : {"shape_only", "piecewise_exp", "c1_exp", "c2_exp"}, default="c2_exp"
        Total-yield interpolation scheme.
    eps : float, default=1e-12
        Probability floor applied before mapping templates onto `S^{N-1}`.

    Returns
    -------
    jnp.ndarray
        Differentiable predicted bin yields (or shape probabilities) of shape `(N_bins,)`.
    """
    nom_arr = jnp.asarray(nom, dtype=jnp.float64)
    ups_arr = jnp.asarray(ups, dtype=jnp.float64)
    downs_arr = jnp.asarray(downs, dtype=jnp.float64)
    a_vec = jnp.asarray(alphas, dtype=jnp.float64)

    y0 = jnp.sum(nom_arr)

    def _embed(arr: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
        q = jnp.sqrt(jnp.maximum(arr / y, eps))
        return q / jnp.sqrt(jnp.sum(q * q))

    q0 = _embed(nom_arr, y0)

    v_total = jnp.zeros_like(q0)
    log_scale = jnp.asarray(0.0, dtype=jnp.float64)
    ymap: dict[YieldMode, BlendMode] = {
        "piecewise_exp": "slerp",
        "c1_exp": "c1",
        "c2_exp": "c2",
    }

    for k in range(ups_arr.shape[0]):
        yp = jnp.sum(ups_arr[k])
        ym = jnp.sum(downs_arr[k])
        qp = _embed(ups_arr[k], yp)
        qm = _embed(downs_arr[k], ym)
        wp = _jax_sphere_log(q0, qp)
        wm = _jax_sphere_log(q0, qm)
        v_total = v_total + _jax_blend(a_vec[k], wp, wm, blend)
        if yield_mode != "shape_only":
            log_scale = log_scale + _jax_blend(
                a_vec[k], jnp.log(yp / y0), jnp.log(ym / y0), ymap[yield_mode]
            )

    q_morphed = _jax_sphere_exp(q0, v_total)
    prob = q_morphed * q_morphed
    if yield_mode == "shape_only":
        return prob
    return (y0 * jnp.exp(log_scale)) * prob
