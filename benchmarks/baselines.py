"""Unified method adapters and external baselines (`evermore` HistFactory and 1D Wasserstein-2 OT).

Wraps every benchmarked interpolation family—vertical HistFactory morphing,
1D optimal transport, simplex Ambient Fisher, spherical geodesic morphers, and
Gaussian process surrogates—behind a consistent `MethodAdapter` interface.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import evermore as evm
import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import Delaunay

import ambientfisher as af
from ambientfisher.geodesic import _blend_two_sided
from ambientfisher.utils import barycentric_weights_simplex

# ---------------------------------------------------------------------------
# Baseline 1: HistFactory interpCode=4 via evermore
# ---------------------------------------------------------------------------


class EvermoreHistFactoryMorpher:
    """HistFactory `interpCode=4` (`poly6` + linear) vertical morpher via `evermore`.

    Accepts a nominal template plus lists of `(up, down)` templates for `K`
    systematics on a star mesh, and compiles JIT-vectorized batch evaluation
    in JAX.
    """

    def __init__(
        self,
        nominal: np.ndarray,
        ups: list[np.ndarray],
        downs: list[np.ndarray],
    ) -> None:
        self.nominal = jnp.asarray(nominal, dtype=jnp.float64)
        self.ups = [jnp.asarray(u, dtype=jnp.float64) for u in ups]
        self.downs = [jnp.asarray(d, dtype=jnp.float64) for d in downs]
        self.n_params = len(self.ups)
        self.n_bins = int(self.nominal.shape[0])

        # Build a JIT-compiled vectorized evaluation function
        def _eval_one(alpha_vec: jnp.ndarray) -> jnp.ndarray:
            mod = None
            for k in range(self.n_params):
                p = evm.NormalParameter(value=alpha_vec[k])
                m_k = p.morphing(up_template=self.ups[k], down_template=self.downs[k])
                mod = m_k if mod is None else (mod @ m_k)
            return mod(self.nominal)

        self._eval_one_jit = jax.jit(_eval_one)
        self._eval_batch_jit = jax.jit(jax.vmap(_eval_one))

    def predict(self, alphas: np.ndarray) -> np.ndarray:
        arr = np.asarray(alphas, dtype=float)
        if arr.ndim == 0:
            arr = arr.reshape(1, 1)
        elif arr.ndim == 1:
            arr = arr[:, None] if self.n_params == 1 else arr[None, :]
        out = self._eval_batch_jit(jnp.asarray(arr, dtype=jnp.float64))
        return np.asarray(out, dtype=float)


# ---------------------------------------------------------------------------
# Baseline 2: 1D Wasserstein-2 (quantile / inverse-CDF horizontal morphing)
# ---------------------------------------------------------------------------


def _histogram_quantiles(probs: np.ndarray, bin_edges: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Evaluate the exact inverse CDF `Q(u)` for a piecewise-uniform binned probability `probs`."""
    p = np.maximum(np.asarray(probs, dtype=float), 0.0)
    p = p / max(float(np.sum(p)), 1e-15)
    cdf = np.concatenate([[0.0], np.cumsum(p)])
    cdf[-1] = 1.0
    idx = np.searchsorted(cdf, u, side="right") - 1
    idx = np.clip(idx, 0, len(p) - 1)
    lo_c = cdf[idx]
    hi_c = cdf[idx + 1]
    denom = np.where(hi_c > lo_c, hi_c - lo_c, 1.0)
    frac = np.where(hi_c > lo_c, (u - lo_c) / denom, 0.5)
    return bin_edges[idx] + frac * (bin_edges[idx + 1] - bin_edges[idx])


def _quantiles_to_histogram(
    q_vals: np.ndarray,
    bin_edges: np.ndarray,
) -> np.ndarray:
    """Pushforward a uniform quantile grid through `q_vals` back onto `bin_edges`.

    Uses exact piecewise-linear CDF inversion of `q_vals` (guaranteed monotone via
    isotonic sorting if extrapolation introduces tiny crossings) so bin probabilities
    are strictly non-negative and sum to `1` within `[bin_edges[0], bin_edges[-1]]`.
    """
    q_sorted = np.sort(q_vals)
    # Deposit equal mass 1/M per quantile sample with linear fractional binning into bin_edges
    # Equivalently evaluate CDF at bin_edges via interpolation of (q_sorted, u_grid)
    m = len(q_sorted)
    u_mid = (np.arange(m) + 0.5) / m
    cdf_at_edges = np.interp(bin_edges, q_sorted, u_mid, left=0.0, right=1.0)
    probs = np.diff(cdf_at_edges)
    # Handle mass that moved outside [edge_0, edge_-1]: clamp onto boundary bins so shape sums to 1
    probs[0] += cdf_at_edges[0]
    probs[-1] += 1.0 - cdf_at_edges[-1]
    probs = np.maximum(probs, 0.0)
    total = float(np.sum(probs))
    return probs / total if total > 0.0 else np.full(len(bin_edges) - 1, 1.0 / (len(bin_edges) - 1))


class Wasserstein1DMorpher:
    """NumPy reference 1D Wasserstein-2 (quantile / displacement) horizontal template morpher.

    For `K = 1` (or multi-`K` additive displacement in quantile space),
    interpolates quantile displacements `dQ_k(u) = Q_k(u) - Q_0(u)` using a
    smooth `c2` (or piecewise linear `slerp`) two-sided blend, pushes quantiles
    back to histogram bins, and multiplies by `c2_exp` total yield scaling.

    Exact for arbitrary 1D translations and affine scale changes, even when
    peaks shift by more than their width and have zero bin overlap.
    """

    def __init__(
        self,
        nominal: np.ndarray,
        ups: list[np.ndarray],
        downs: list[np.ndarray],
        bin_edges: np.ndarray,
        *,
        blend: Literal["slerp", "c2"] = "c2",
        n_quantiles: int = 1024,
    ) -> None:
        self.bin_edges = np.asarray(bin_edges, dtype=float)
        self.n_params = len(ups)
        self.blend = blend
        self.u = (np.arange(n_quantiles) + 0.5) / n_quantiles

        nom = np.maximum(np.asarray(nominal, dtype=float), 0.0)
        self.y0 = float(np.sum(nom))
        self.q0 = _histogram_quantiles(nom / self.y0, self.bin_edges, self.u)

        self.dq_plus = []
        self.dq_minus = []
        self.lp = []
        self.lm = []
        for u_t, d_t in zip(ups, downs):
            ua = np.maximum(np.asarray(u_t, dtype=float), 0.0)
            da = np.maximum(np.asarray(d_t, dtype=float), 0.0)
            yp = float(np.sum(ua))
            ym = float(np.sum(da))
            qp = _histogram_quantiles(ua / yp, self.bin_edges, self.u)
            qm = _histogram_quantiles(da / ym, self.bin_edges, self.u)
            self.dq_plus.append(qp - self.q0)
            self.dq_minus.append(qm - self.q0)
            self.lp.append(float(np.log(yp / self.y0)))
            self.lm.append(float(np.log(ym / self.y0)))

    def predict(self, alphas: np.ndarray) -> np.ndarray:
        arr = np.asarray(alphas, dtype=float)
        if arr.ndim == 0:
            arr = arr.reshape(1, 1)
        elif arr.ndim == 1:
            arr = arr[:, None] if self.n_params == 1 else arr[None, :]

        out = np.empty((arr.shape[0], len(self.bin_edges) - 1), dtype=float)
        for i in range(arr.shape[0]):
            q_cur = self.q0.copy()
            log_scale = 0.0
            for k in range(self.n_params):
                t = float(arr[i, k])
                q_cur = q_cur + _blend_two_sided(t, self.dq_plus[k], self.dq_minus[k], self.blend)
                log_scale += float(_blend_two_sided(t, self.lp[k], self.lm[k], self.blend))
            p_cur = _quantiles_to_histogram(q_cur, self.bin_edges)
            out[i] = (self.y0 * np.exp(log_scale)) * p_cur
        return out


# ---------------------------------------------------------------------------
# Simplex-based yield + shape wrappers for AF & PoissonAF
# ---------------------------------------------------------------------------


class SimplexYieldHelper:
    """Barycentric `log(yield)` interpolator on a 1D interval or `K`-D Delaunay simplex mesh.

    Paired with shape-only simplex interpolators (`AmbientFisherInterpolator` and
    `FrechetSimplexInterpolator`) to reconstruct full expected bin yields.
    """

    def __init__(self, anchor_alphas: np.ndarray, anchor_yields: np.ndarray, extrapolate: bool = False) -> None:
        self.alphas = np.asarray(anchor_alphas, dtype=float)
        if self.alphas.ndim == 1:
            self.alphas = self.alphas[:, None]
        self.n_params = self.alphas.shape[1]
        self.log_y = np.log(np.maximum(np.asarray(anchor_yields, dtype=float), 1e-15))
        self.extrapolate = extrapolate
        if self.n_params == 1:
            self.tri = None
            order = np.argsort(self.alphas[:, 0])
            self.simplices = np.column_stack([order[:-1], order[1:]])
        else:
            self.tri = Delaunay(self.alphas)
            self.simplices = self.tri.simplices
        self.centroids = np.array([self.alphas[s].mean(axis=0) for s in self.simplices])

    def _locate(self, a: np.ndarray) -> int:
        if self.tri is not None:
            idx = int(self.tri.find_simplex(a))
            if idx != -1:
                return idx
            if not self.extrapolate:
                return -1
            return int(np.argmin(np.linalg.norm(self.centroids - a[None, :], axis=1)))
        x = float(a[0])
        for idx, (i0, i1) in enumerate(self.simplices):
            if self.alphas[i0, 0] <= x <= self.alphas[i1, 0]:
                return idx
        if not self.extrapolate:
            return -1
        return 0 if x < self.alphas[self.simplices[0, 0], 0] else len(self.simplices) - 1

    def predict(self, a: np.ndarray) -> float | None:
        idx = self._locate(a)
        if idx == -1:
            return None
        verts = self.simplices[idx]
        w = barycentric_weights_simplex(a, self.alphas[verts])
        return float(np.exp(np.dot(w, self.log_y[verts])))


class PoissonAFAdapter:
    """Unified 1D and `K`-D wrapper for piecewise-linear `sqrt(nu)` simplex interpolation.

    Delegates `K >= 2` to `PoissonAFInterpolator` and handles `K = 1` via sorted
    linear interpolation in `sqrt(nu)` space, returning `NaN` outside the convex hull.
    """

    def __init__(self, anchor_alphas: np.ndarray, anchor_nus: np.ndarray) -> None:
        alphas = np.asarray(anchor_alphas, dtype=float)
        if alphas.ndim == 1:
            alphas = alphas[:, None]
        self.n_params = alphas.shape[1]
        self.n_bins = anchor_nus.shape[1]
        self.alphas = alphas
        self.sqrt_nus = np.sqrt(np.maximum(np.asarray(anchor_nus, dtype=float), 0.0))
        if self.n_params >= 2:
            self._impl = af.PoissonAFInterpolator(alphas, np.maximum(anchor_nus, 0.0))
        else:
            self._impl = None
            order = np.argsort(alphas[:, 0])
            self._x = alphas[order, 0]
            self._sq = self.sqrt_nus[order]

    def predict(self, query_alphas: np.ndarray) -> np.ndarray:
        q = np.atleast_2d(np.asarray(query_alphas, dtype=float))
        out = np.full((q.shape[0], self.n_bins), np.nan, dtype=float)
        for i in range(q.shape[0]):
            if self._impl is not None:
                try:
                    out[i] = np.asarray(self._impl.predict(q[i]), dtype=float)
                except Exception:
                    pass
            else:
                x = float(q[i, 0])
                if self._x[0] <= x <= self._x[-1]:
                    idx = int(np.searchsorted(self._x, x, side="right")) - 1
                    idx = min(max(idx, 0), len(self._x) - 2)
                    t = (x - self._x[idx]) / (self._x[idx + 1] - self._x[idx])
                    sq = (1.0 - t) * self._sq[idx] + t * self._sq[idx + 1]
                    out[i] = sq * sq
        return out


# ---------------------------------------------------------------------------
# Unified Benchmark Method Registry
# ---------------------------------------------------------------------------


@dataclass
class MethodAdapter:
    """Unified callable interface wrapping a benchmarked interpolation method.

    The `fit_predict` callable accepts
    `(anchor_alphas, anchor_templates, query_alphas, bin_edges, meta)` and returns
    `(y_pred, y_std_or_None, p_pred_raw_or_None)`.
    """

    name: str
    family: str
    is_probabilistic: bool
    requires_star: bool
    fit_predict: Callable[
        [np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict],
        tuple[np.ndarray, np.ndarray | None, np.ndarray | None],
    ]
    # fit_predict(anchor_alphas, anchor_templates, query_alphas, bin_edges, meta)
    # -> (y_pred, y_std_or_None, p_pred_raw_or_None)


def _extract_star_templates(
    anchor_alphas: np.ndarray,
    anchor_templates: np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Extract `(nominal, ups, downs)` from an anchor set containing `0` and `+/- e_k` for each axis."""
    alphas = np.atleast_2d(np.asarray(anchor_alphas, dtype=float))
    n_params = alphas.shape[1]

    def _find(target: np.ndarray) -> int:
        dists = np.linalg.norm(alphas - target[None, :], axis=1)
        idx = int(np.argmin(dists))
        if dists[idx] > 1e-8:
            raise ValueError(f"Star anchor {target} not found in anchor_alphas.")
        return idx

    nom = anchor_templates[_find(np.zeros(n_params))]
    ups = []
    downs = []
    for k in range(n_params):
        e = np.zeros(n_params)
        e[k] = 1.0
        ups.append(anchor_templates[_find(+e)])
        downs.append(anchor_templates[_find(-e)])
    return nom, ups, downs


def _anchor_empirical_var(vals: np.ndarray, floor: float = 1e-4) -> float:
    """Estimate prior GP variance strictly from anchor templates (zero test-set leakage)."""
    v = float(np.mean(np.var(vals, axis=0)))
    return max(v, floor)


def _make_gp_adapter(
    name: str,
    gp_kind: Literal["standard", "hellinger", "log", "tangent"],
    kernel: str,
    *,
    tangent_mean: Literal["zero", "linear"] = "linear",
    lengthscale: float = 1.5,
    noise_override: float | None = None,
) -> MethodAdapter:
    def _run(anchor_alphas, anchor_templates, query_alphas, bin_edges, meta):
        ls = float(meta.get("gp_lengthscale", lengthscale))
        rel_noise = float(meta.get("gp_rel_noise", 1e-6 if noise_override is None else noise_override))
        alphas = np.atleast_2d(anchor_alphas)
        q = np.atleast_2d(query_alphas)
        y_anc = np.asarray(anchor_templates, dtype=float)

        if gp_kind == "tangent":
            model = af.TangentGPInterpolator(
                alphas,
                list(y_anc),
                kernel=kernel,
                lengthscale=ls,
                variance=1.0,
                noise=rel_noise,
                mean=tangent_mean,
                yield_mode="log_gp",
                scale_modes=True,
            )
            mu, std = model.predict(q, return_std=True)
            p_raw = model.predict_shape(q, return_std=False)
            return np.atleast_2d(mu), np.atleast_2d(std), np.atleast_2d(p_raw)

        if gp_kind == "standard":
            var_emp = _anchor_empirical_var(y_anc)
            noise_abs = max(rel_noise * var_emp, 1e-8)
            model = af.StandardGPInterpolator(
                alphas, y_anc, lengthscale=ls, variance=var_emp, noise=noise_abs, kernel=kernel
            )
            mu, std = model.predict(q, return_std=True)
            return np.atleast_2d(np.asarray(mu, dtype=float)), np.atleast_2d(np.asarray(std, dtype=float)), None

        if gp_kind == "hellinger":
            sq = np.sqrt(np.maximum(y_anc, 1e-10))
            var_emp = _anchor_empirical_var(sq)
            noise_abs = max(rel_noise * var_emp, 1e-8)
            model = af.HellingerGPInterpolator(
                alphas, y_anc, lengthscale=ls, variance=var_emp, noise=noise_abs, kernel=kernel
            )
            mu, std = model.predict(q, return_std=True)
            return np.atleast_2d(np.asarray(mu, dtype=float)), np.atleast_2d(np.asarray(std, dtype=float)), None

        if gp_kind == "log":
            lg = np.log(np.maximum(y_anc, 1e-10))
            var_emp = _anchor_empirical_var(lg)
            noise_abs = max(rel_noise * var_emp, 1e-8)
            model = af.LogGPInterpolator(
                alphas, y_anc, lengthscale=ls, variance=var_emp, noise=noise_abs, kernel=kernel
            )
            mu, std = model.predict(q, return_std=True)
            return np.atleast_2d(np.asarray(mu, dtype=float)), np.atleast_2d(np.asarray(std, dtype=float)), None

        raise ValueError(gp_kind)

    return MethodAdapter(
        name=name,
        family="GP",
        is_probabilistic=True,
        requires_star=False,
        fit_predict=_run,
    )


def build_method_registry(include_multi_only: bool = True) -> list[MethodAdapter]:
    """Return the full matrix of benchmark `MethodAdapter` instances.

    Covers HistFactory (`evermore`), 1D Wasserstein-2 OT, Simplex Ambient Fisher
    (direct gnomonic, Fréchet simplex, Poisson AF), spherical geodesic morphers,
    and full/additive GP surrogates (`StandardGP`, `HellingerGP`, `LogGP`, `TangentGP`).
    """
    methods: list[MethodAdapter] = []

    # 1. HEP vertical baseline: HistFactory interpCode=4 via evermore
    def _run_evermore(anchor_alphas, anchor_templates, query_alphas, bin_edges, meta):
        nom, ups, downs = _extract_star_templates(anchor_alphas, anchor_templates)
        m = EvermoreHistFactoryMorpher(nom, ups, downs)
        return m.predict(query_alphas), None, None

    methods.append(MethodAdapter("HistFactory (evermore)", "HEP Vertical", False, True, _run_evermore))

    # 2. Horizontal / OT baseline: public JAX 1D Wasserstein-2 quantile morphing
    def _run_w2(anchor_alphas, anchor_templates, query_alphas, bin_edges, meta):
        nom, ups, downs = _extract_star_templates(anchor_alphas, anchor_templates)
        systs = [af.Systematic(up=u, down=d, name=f"s{k}") for k, (u, d) in enumerate(zip(ups, downs))]
        m = af.WassersteinMorpher(nom, systematics=systs, bin_edges=bin_edges, blend="c2", yield_mode="c2_exp")
        q = np.atleast_2d(query_alphas)
        y = np.array([m.predict(row) for row in q], dtype=float)
        p = np.array([m.predict_shape(row) for row in q], dtype=float)
        return y, None, p

    methods.append(MethodAdapter("Wasserstein-2 (1D OT)", "Horizontal OT", False, True, _run_w2))

    # 3. Simplex Ambient Fisher: Shared-reference Direct Gnomonic
    def _run_gnomonic(anchor_alphas, anchor_templates, query_alphas, bin_edges, meta):
        alphas = np.atleast_2d(anchor_alphas)
        q = np.atleast_2d(query_alphas)
        x_grid = np.arange(anchor_templates.shape[1], dtype=float)
        af_m = af.AmbientFisherInterpolator(alphas, list(anchor_templates), x_grid, reference="common")
        y_helper = SimplexYieldHelper(alphas, np.sum(anchor_templates, axis=1), extrapolate=False)
        out_y = np.full((q.shape[0], anchor_templates.shape[1]), np.nan, dtype=float)
        out_p = np.full_like(out_y, np.nan)
        for i in range(q.shape[0]):
            p = af_m.predict_intrinsic(q[i])
            if p is not None:
                y_tot = y_helper.predict(q[i])
                out_p[i] = p
                out_y[i] = y_tot * p
        return out_y, None, out_p

    methods.append(MethodAdapter("Direct Gnomonic (common)", "Simplex AF", False, False, _run_gnomonic))

    # 4. Simplex Ambient Fisher: Fréchet Simplex (with extrapolation)
    def _run_frechet(anchor_alphas, anchor_templates, query_alphas, bin_edges, meta):
        alphas = np.atleast_2d(anchor_alphas)
        q = np.atleast_2d(query_alphas)
        fm = af.FrechetSimplexInterpolator(alphas, list(anchor_templates), extrapolate=True)
        y_helper = SimplexYieldHelper(alphas, np.sum(anchor_templates, axis=1), extrapolate=True)
        out_y = np.full((q.shape[0], anchor_templates.shape[1]), np.nan, dtype=float)
        out_p = np.full_like(out_y, np.nan)
        for i in range(q.shape[0]):
            try:
                p = fm.predict(q[i])
                y_tot = y_helper.predict(q[i])
                if p is not None and y_tot is not None:
                    out_p[i] = p
                    out_y[i] = y_tot * p
            except af.GeometryError:
                pass
        return out_y, None, out_p

    methods.append(MethodAdapter("Frechet Simplex", "Simplex AF", False, False, _run_frechet))

    # 5. Poisson AF (yield-only bin-wise sqrt(nu) simplex)
    def _run_poisson_af(anchor_alphas, anchor_templates, query_alphas, bin_edges, meta):
        m = PoissonAFAdapter(anchor_alphas, anchor_templates)
        return m.predict(query_alphas), None, None

    methods.append(MethodAdapter("Poisson AF", "Simplex AF", False, False, _run_poisson_af))

    # 6. Spherical Geodesic Morphers
    for label, blend, combine, ymode in [
        ("Geodesic (SLERP)", "slerp", "tangent", "piecewise_exp"),
        ("Geodesic (Quadratic)", "quadratic", "tangent", "c1_exp"),
        ("Geodesic (C2, tangent)", "c2", "tangent", "c2_exp"),
    ]:
        def _make_geo(b=blend, c=combine, ym=ymode):
            def _run(anchor_alphas, anchor_templates, query_alphas, bin_edges, meta):
                nom, ups, downs = _extract_star_templates(anchor_alphas, anchor_templates)
                systs = [af.Systematic(up=u, down=d, name=f"s{k}") for k, (u, d) in enumerate(zip(ups, downs))]
                m = af.GeodesicMorpher(nom, systematics=systs, blend=b, combine=c, yield_mode=ym)
                q = np.atleast_2d(query_alphas)
                out_y = np.array([m.predict(row) for row in q], dtype=float)
                out_p = np.array([m.predict_shape(row) for row in q], dtype=float)
                return out_y, None, out_p
            return _run

        methods.append(MethodAdapter(label, "Geodesic", False, True, _make_geo()))

    if include_multi_only:
        def _run_geo_sym(anchor_alphas, anchor_templates, query_alphas, bin_edges, meta):
            nom, ups, downs = _extract_star_templates(anchor_alphas, anchor_templates)
            systs = [af.Systematic(up=u, down=d, name=f"s{k}") for k, (u, d) in enumerate(zip(ups, downs))]
            m = af.GeodesicMorpher(nom, systematics=systs, blend="c2", combine="transport_sym", yield_mode="c2_exp")
            q = np.atleast_2d(query_alphas)
            out_y = np.array([m.predict(row) for row in q], dtype=float)
            out_p = np.array([m.predict_shape(row) for row in q], dtype=float)
            return out_y, None, out_p

        methods.append(MethodAdapter("Geodesic (C2, transport_sym)", "Geodesic", False, True, _run_geo_sym))

    # 7. Probabilistic / GP Surrogates (full RBF and additive RBF; zero vs linear mean for TangentGP)
    methods.extend([
        _make_gp_adapter("StandardGP (full)", "standard", "rbf"),
        _make_gp_adapter("StandardGP (additive)", "standard", "additive_rbf"),
        _make_gp_adapter("HellingerGP (full)", "hellinger", "rbf"),
        _make_gp_adapter("HellingerGP (additive)", "hellinger", "additive_rbf"),
        _make_gp_adapter("LogGP (full)", "log", "rbf"),
        _make_gp_adapter("LogGP (additive)", "log", "additive_rbf"),
        _make_gp_adapter("TangentGP (zero, full)", "tangent", "rbf", tangent_mean="zero"),
        _make_gp_adapter("TangentGP (linear, full)", "tangent", "rbf", tangent_mean="linear"),
        _make_gp_adapter("TangentGP (linear, additive)", "tangent", "additive_rbf", tangent_mean="linear"),
    ])

    return methods
