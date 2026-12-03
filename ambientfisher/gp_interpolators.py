"""Gaussian process template interpolators in tangent, Hellinger, log, and linear spaces.

TODO: add SLE kernel next (https://arxiv.org/pdf/2609.19083, Code reproducer https://github.com/malghal/SLE_Kernel/tree/v1.0.1)

Provides the epistemic-uncertainty `TangentGPInterpolator` on the unit Hellinger
sphere `S^{N-1}` (with exact pure-JAX Cholesky posterior evaluation, delta-method
variance propagation, and coherent posterior sampling), alongside baseline
bin-wise GP interpolators (`HellingerGPInterpolator`, `LogGPInterpolator`, and
`StandardGPInterpolator`).
"""

from typing import Literal

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jla
import gpjax as gpx
import numpy as np

from ambientfisher.geodesic import GeometryError, _jax_sphere_exp, sphere_exp, sphere_log, to_sphere
from ambientfisher.utils import _extract_xobs, choose_base_vertex, return_measure


def _nonneg_preserve_grad(x: jnp.ndarray) -> jnp.ndarray:
    """Clamp tiny negative floating-point roundoff to `0` while preserving exact higher derivatives.

    Adds a `stop_gradient`-wrapped correction `max(-x, 0)` so values are guaranteed
    non-negative without introducing a zero-gradient dead zone or subgradient kink
    at `x == 0`.
    """
    return x + jax.lax.stop_gradient(jnp.maximum(-x, 0.0))


def _parse_kernel_spec(kernel_type: str) -> tuple[bool, str]:
    """Parse a composable kernel name (`"<base>"` or `"additive_<base>"`) into `(is_additive, base_name)`."""
    additive = kernel_type.startswith("additive")
    base_name = kernel_type.removeprefix("additive_").removeprefix("additive")
    if base_name == "":
        base_name = "rbf"
    if base_name not in _KERNEL_CLASSES:
        raise ValueError(
            f"Unknown kernel '{kernel_type}'. "
            f"Base kernels: {list(_KERNEL_CLASSES)}. "
            f"Prefix with 'additive_' for additive structure."
        )
    return additive, base_name


def _jax_kernel_cross(
    x: jnp.ndarray,
    X_train: jnp.ndarray,
    *,
    additive: bool,
    base_name: str,
    lengthscale: float,
    variance: float,
) -> jnp.ndarray:
    """Evaluate the cross-covariance vector `k(x, X_train)` of shape `(M,)` in pure JAX.

    Uses exact `C^2` double-`where` Taylor expansions at zero distance
    (`r^2 <= 1e-12`) for Matern-3/2 and Matern-5/2 kernels so both gradients
    and Hessians at training anchors remain exact rather than corrupted by a
    distance floor.
    """
    diff = (x[None, :] - X_train) / lengthscale
    if additive:
        d2 = diff * diff
        per_var = variance / X_train.shape[1]
        if base_name == "rbf":
            comp = jnp.exp(-0.5 * d2)
        elif base_name == "matern32":
            d_safe = jnp.sqrt(jnp.where(d2 > 1e-12, d2, 1.0))
            s3 = jnp.sqrt(3.0) * d_safe
            comp = jnp.where(d2 > 1e-12, (1.0 + s3) * jnp.exp(-s3), 1.0 - 1.5 * d2)
        elif base_name == "matern52":
            d_safe = jnp.sqrt(jnp.where(d2 > 1e-12, d2, 1.0))
            s5 = jnp.sqrt(5.0) * d_safe
            comp = jnp.where(
                d2 > 1e-12,
                (1.0 + s5 + (5.0 / 3.0) * d2) * jnp.exp(-s5),
                1.0 - (5.0 / 6.0) * d2,
            )
        else:
            raise ValueError(base_name)
        return per_var * jnp.sum(comp, axis=-1)

    r2 = jnp.sum(diff * diff, axis=-1)

    if base_name == "rbf":
        return variance * jnp.exp(-0.5 * r2)
    r_safe = jnp.sqrt(jnp.where(r2 > 1e-12, r2, 1.0))

    if base_name == "matern32":
        s3 = jnp.sqrt(3.0) * r_safe
        return variance * jnp.where(r2 > 1e-12, (1.0 + s3) * jnp.exp(-s3), 1.0 - 1.5 * r2)

    if base_name == "matern52":
        s5 = jnp.sqrt(5.0) * r_safe
        return variance * jnp.where(
            r2 > 1e-12,
            (1.0 + s5 + (5.0 / 3.0) * r2) * jnp.exp(-s5),
            1.0 - (5.0 / 6.0) * r2,
        )

    raise ValueError(base_name)


_KERNEL_CLASSES = {
    "rbf": gpx.kernels.RBF,
    "matern32": gpx.kernels.Matern32,
    "matern52": gpx.kernels.Matern52,
}


def _build_kernel(
    kernel_type: str,
    n_params: int,
    lengthscale: float,
    variance: float,
    dtype=jnp.float64,
) -> gpx.kernels.AbstractKernel:
    """Build a GPJax kernel from a composable kernel specification string, where here kernel is a function that maps
    two inputs to a scalar (and valid kernels must correpsond to a variance function/Gram matrix that is PSD, where
    the Gram matrix is the pair- wise kernel evaluation matrix of all input points).
    See https://gpjax.quantclimate.com/reference/kernels.html# for all kernels provided by GPJax.

    Mainly focuses on kernels that are referred to as isotropic, namely those that are invariant to
    translations in the input space and only depend on the displacement

    TODO: double-check property is preserved throughout all the mappings and that ...

    Kernel names have the form `"<base>"` or `"additive_<base>"`.

    Base kernels:
    - `"rbf"`: squared-exponential / RBF (`C^inf` smooth).
    - `"matern32"`: Matern-3/2 (`C^1` smooth).
    - `"matern52"`: Matern-5/2 (`C^2` smooth).

    Structure:
    - Full (default): single ARD* kernel over all input dimensions, allowing
      implicit interactions between nuisance parameters.
    - `"additive"` / `"additive_<base>"`: sum of independent per-dimension
      kernels with no cross-term interactions. Each component receives variance
      `variance / n_params` so the total marginal variance equals `variance`.

    Examples:
    `"rbf"`, `"matern52"`, `"additive"`, `"additive_matern32"`.

    * Automatic Relevance Determination (https://gpjax.quantclimate.com/glossary.html)
    """
    # parse the structure and base kernel name (using the rbf kernel by default.)
    additive = kernel_type.startswith("additive")
    base_name = kernel_type.removeprefix("additive_").removeprefix("additive")
    if base_name == "":
        base_name = "rbf"

    # flag whether the requested kernel is not available
    if base_name not in _KERNEL_CLASSES:
        raise ValueError(
            f"Unknown kernel '{kernel_type}'. "
            f"Base kernels: {list(_KERNEL_CLASSES)}. "
            f"Prefix with 'additive_' for additive structure."
        )

    kernel_cls = _KERNEL_CLASSES[base_name]

    # additive decomposition kernel for on-axis only anchors
    if additive:
        per_dim_var = jnp.asarray(variance / n_params, dtype=dtype)
        ls_scalar = jnp.asarray(lengthscale, dtype=dtype)
        return gpx.kernels.SumKernel(kernels=[
            kernel_cls(
                active_dims=[k],
                lengthscale=ls_scalar,
                variance=per_dim_var,
            )
            for k in range(n_params)
        ])


    ls = jnp.full(n_params, lengthscale, dtype=dtype)
    var = jnp.asarray(variance, dtype=dtype)
    return kernel_cls(lengthscale=ls, variance=var)


class HellingerGPInterpolator:
    """Independent bin-wise GP interpolator in square-root yield (`sqrt(nu)`) space.

    Fits an independent Gaussian process to `sqrt(nu_b)` for each bin `b`, squares
    the posterior mean to enforce non-negativity, and propagates uncertainty back
    to yield space via the first-order delta method (`Var(nu_b) = 4 * nu_b * Var(sqrt(nu_b))`).

    This was mostly prototyping work.
    """

    def __init__(
        self,
        anchor_alphas: jnp.ndarray,
        anchor_nus: jnp.ndarray,
        lengthscale: float = 1.0,
        variance: float = 1.0,
        noise: float = 1e-4,
        kernel: str = "rbf",
    ):
        self.anchor_alphas = jnp.asarray(anchor_alphas, dtype=jnp.float64)
        self.anchor_nus    = jnp.atleast_2d(jnp.asarray(anchor_nus, dtype=jnp.float64))
        if self.anchor_nus.shape[0] == 1 and self.anchor_nus.shape[0] != self.anchor_alphas.shape[0]:
            self.anchor_nus = self.anchor_nus.T

        self.n_anchors, self.n_params = self.anchor_alphas.shape
        self.n_bins = self.anchor_nus.shape[1]

        self.sqrt_nus = jnp.sqrt(jnp.maximum(self.anchor_nus, 1e-10))
        self.obs_std  = jnp.sqrt(noise)

        kern = _build_kernel(kernel, self.n_params, lengthscale, variance)

        def make_gp(y: jnp.ndarray):
            D = gpx.Dataset(X=self.anchor_alphas, y=y[:, None])
            mean_fn  = gpx.mean_functions.Constant(y.mean().astype(jnp.float64))
            lik      = gpx.likelihoods.Gaussian(obs_stddev=self.obs_std,
                                                num_datapoints=self.n_anchors)
            posterior = gpx.gps.Prior(kernel=kern, mean_function=mean_fn) * lik
            return posterior, D

        self.gps_and_datasets = [make_gp(self.sqrt_nus[:, i]) for i in range(self.n_bins)]

    def _predict_one(self, gp, D, X):
        pred_dist = gp.predict(X, train_data=D)
        return pred_dist.mean.squeeze(), pred_dist.variance.squeeze()

    def predict(
        self,
        alpha: jnp.ndarray,
        return_std: bool = False,
    ) -> jnp.ndarray | tuple[jnp.ndarray, jnp.ndarray]:
        alpha = jnp.atleast_2d(alpha).astype(jnp.float64)

        means_and_vars = [
            self._predict_one(gp, D, alpha)
            for gp, D in self.gps_and_datasets
        ]

        sqrt_mu  = jnp.stack([m for m, v in means_and_vars], axis=-1)
        sqrt_var = jnp.stack([v for m, v in means_and_vars], axis=-1)

        mu = sqrt_mu ** 2

        if not return_std:
            return mu.squeeze()

        # using the delta-method for uncertainty propagation
        nu_var = 4.0 * mu * sqrt_var
        std    = jnp.sqrt(jnp.maximum(nu_var, 0.0))
        return mu.squeeze(), std.squeeze()


class LogGPInterpolator:
    """Independent bin-wise GP interpolator in log-yield (`log(nu)`) space.

    Regresses on `log(nu_b)` for each bin and maps back via `exp` using exact
    log-normal moments:
    - Bias-corrected mean: `E[exp(g)] = exp(m + v / 2)`
    - Exact variance: `Var(exp(g)) = exp(2 * m + v) * (exp(v) - 1)`

    Useful as another reference baseline.
    """

    def __init__(
        self,
        anchor_alphas: jnp.ndarray,
        anchor_nus: jnp.ndarray,
        lengthscale: float = 1.0,
        variance: float = 1.0,
        noise: float = 1e-4,
        kernel: str = "rbf",
    ):
        self.anchor_alphas = jnp.asarray(anchor_alphas, dtype=jnp.float64)
        self.anchor_nus    = jnp.atleast_2d(jnp.asarray(anchor_nus, dtype=jnp.float64))
        if self.anchor_nus.shape[0] == 1 and self.anchor_nus.shape[0] != self.anchor_alphas.shape[0]:
            self.anchor_nus = self.anchor_nus.T

        self.n_anchors, self.n_params = self.anchor_alphas.shape
        self.n_bins = self.anchor_nus.shape[1]

        self.log_nus = jnp.log(jnp.maximum(self.anchor_nus, 1e-10))
        self.obs_std = jnp.sqrt(noise)

        kern = _build_kernel(kernel, self.n_params, lengthscale, variance)

        def make_gp(y: jnp.ndarray):
            D = gpx.Dataset(X=self.anchor_alphas, y=y[:, None])
            mean_fn  = gpx.mean_functions.Constant(y.mean().astype(jnp.float64))
            lik      = gpx.likelihoods.Gaussian(obs_stddev=self.obs_std,
                                                num_datapoints=self.n_anchors)
            posterior = gpx.gps.Prior(kernel=kern, mean_function=mean_fn) * lik
            return posterior, D

        self.gps_and_datasets = [make_gp(self.log_nus[:, i]) for i in range(self.n_bins)]

    def _predict_one(self, gp, D, X):
        pred_dist = gp.predict(X, train_data=D)
        return pred_dist.mean.squeeze(), pred_dist.variance.squeeze()

    def predict(
        self,
        alpha: jnp.ndarray,
        return_std: bool = False,
    ) -> jnp.ndarray | tuple[jnp.ndarray, jnp.ndarray]:
        alpha = jnp.atleast_2d(alpha).astype(jnp.float64)

        means_and_vars = [
            self._predict_one(gp, D, alpha)
            for gp, D in self.gps_and_datasets
        ]

        log_mu  = jnp.stack([m for m, v in means_and_vars], axis=-1)
        log_var = jnp.stack([v for m, v in means_and_vars], axis=-1)

        # bias-corrected mean E[exp(g)] = exp(m + v/2) for Gaussian g
        nu = jnp.exp(log_mu + log_var / 2.0)

        if not return_std:
            return nu.squeeze()

        # exact log-normal variance Var(exp(g)) = exp(2m + v)(exp(v) - 1)
        nu_var = jnp.exp(2.0 * log_mu + log_var) * (jnp.exp(log_var) - 1.0)
        std    = jnp.sqrt(jnp.maximum(nu_var, 0.0))
        return nu.squeeze(), std.squeeze()


class StandardGPInterpolator:
    """Baseline independent bin-wise GP interpolator directly in linear yield (`nu`) space.

    Fits an unconstrained Gaussian process per bin without positivity or unit-sum
    constraints.

    Useful as another reference baseline.
    """

    def __init__(
        self,
        anchor_alphas: jnp.ndarray,
        anchor_nus: jnp.ndarray,
        lengthscale: float = 1.0,
        variance: float = 1.0,
        noise: float = 1e-4,
        kernel: str = "rbf",
    ):
        self.anchor_alphas = jnp.asarray(anchor_alphas, dtype=jnp.float64)
        self.anchor_nus = jnp.atleast_2d(jnp.asarray(anchor_nus, dtype=jnp.float64))
        if self.anchor_nus.shape[0] == 1 and self.anchor_nus.shape[0] != self.anchor_alphas.shape[0]:
            self.anchor_nus = self.anchor_nus.T
        self.n_anchors, self.n_params = self.anchor_alphas.shape
        self.n_bins = self.anchor_nus.shape[1]

        obs_std = jnp.sqrt(jnp.asarray(noise, dtype=jnp.float64))
        kern = _build_kernel(kernel, self.n_params, lengthscale, variance,
                             dtype=jnp.float64)

        def make_gp(y):
            D = gpx.Dataset(X=self.anchor_alphas, y=y[:, None])
            mean_fn = gpx.mean_functions.Constant(y.mean().astype(jnp.float64))
            lik = gpx.likelihoods.Gaussian(obs_stddev=obs_std, num_datapoints=self.n_anchors)
            return gpx.gps.Prior(kernel=kern, mean_function=mean_fn) * lik, D

        self.gps_and_datasets = [make_gp(self.anchor_nus[:, i]) for i in range(self.n_bins)]

    def predict(
        self,
        alpha: jnp.ndarray,
        return_std: bool = False,
    ) -> jnp.ndarray | tuple[jnp.ndarray, jnp.ndarray]:
        alpha = jnp.atleast_2d(alpha).astype(jnp.float64)
        dists = [gp.predict(alpha, train_data=D) for gp, D in self.gps_and_datasets]
        mu = jnp.stack([d.mean.squeeze() for d in dists], axis=-1).squeeze()
        if not return_std:
            return mu
        var = jnp.stack([jnp.maximum(d.variance.squeeze(), 0.0) for d in dists], axis=-1).squeeze()
        return mu, jnp.sqrt(var)


class TangentGPInterpolator:
    """An "epistemic"-uncertainty GP interpolator in the Fisher-Rao/Hellinger tangent space `T_{q0} S^{N-1}`.

    Maps the anchor templates/densities to the unit square-root sphere `q_i = sqrt(P_i)`,
    then projects them via `Log_{q0}(q_i)` onto an orthonormal SVD basis of the spanned
    tangent subspace, fits independent GPs to the standardised tangent coordinates
    (and optionally to `log(yield)`), and pushes the posterior back to the sphere
    via `Exp_{q0}`.

    Every posterior mean and posterior sample is guaranteed to stay strictly
    non-negative and exactly normalised on `S^{N-1}`, while providing principled
    epistemic uncertainty that vanishes at anchors and grows in unanchored corners,
    and importantly extrapolation regions.

    Parameters
    ----------
    anchor_alphas : np.ndarray
        Anchor coordinates in parameter space of shape `(M,)` or `(M, d)`.
    anchor_templates : Sequence[callable or np.ndarray]
        Anchor histogram yields or probability densities.
    x_grid : np.ndarray or None, optional
        Uniform observable grid for continuous densities (`None` for discrete bins).
    reference : int or {"common"}, default="common"
        Index of the chart base anchor `q0`, or `"common"` to pick the anchor
        maximising minimum overlap with all other anchors.
    lengthscale : float, default=1.0
        Kernel lengthscale shared across dimensions.
    variance : float, default=1.0
        Prior marginal kernel variance on standardised coordinates.
    noise : float, default=1e-6
        Observation noise variance added to the GP kernel diagonal.
    jitter : float, default=1e-6
        Numerical Cholesky jitter added to the GP kernel diagonal.
    kernel : str, default="rbf"
        Composable kernel specification (`"rbf"`, `"matern32"`, `"matern52"`,
        optionally prefixed with `"additive_"`).
    mean : {"zero", "linear"}, default="zero"
        Prior mean trend in tangent space and log-yield (`"linear"` fits an
        anchor-centered linear trend via least squares).
    yield_mode : {"log_gp", "shape_only"}, default="log_gp"
        Whether to model total yield with a log-space GP or return pure shapes.
    scale_modes : bool, default=True
        If `True`, standardise each tangent SVD mode by its RMS before GP fitting.
    eps : float, default=1e-12
        Probability floor applied before mapping templates onto `S^{N-1}`.
    """

    def __init__(
        self,
        anchor_alphas: np.ndarray,
        anchor_templates,
        x_grid: np.ndarray | None = None,
        *,
        reference: int | Literal["common"] = "common",
        lengthscale: float = 1.0,
        variance: float = 1.0,
        noise: float = 1e-6,
        jitter: float = 1e-6,
        kernel: str = "rbf",
        mean: Literal["zero", "linear"] = "zero",
        yield_mode: Literal["log_gp", "shape_only"] = "log_gp",
        scale_modes: bool = True,
        eps: float = 1e-12,
    ) -> None:
        alphas = np.asarray(anchor_alphas, dtype=float)
        if alphas.ndim == 1:
            alphas = alphas[:, None]
        if alphas.ndim != 2:
            raise GeometryError(f"anchor_alphas must be 1D or 2D, got shape {alphas.shape}.")

        if mean not in ("zero", "linear"):
            raise ValueError(f"Unknown mean={mean!r}; expected 'zero' or 'linear'.")
        if yield_mode not in ("log_gp", "shape_only"):
            raise ValueError(f"Unknown yield_mode={yield_mode!r}; expected 'log_gp' or 'shape_only'.")

        self.anchor_alphas = alphas
        self.n_anchors, self.n_params = alphas.shape
        self.x = None if x_grid is None else np.asarray(x_grid, dtype=float)
        self.dx = None if self.x is None else float(return_measure(self.x))
        self.mean_mode = mean
        self.yield_mode = yield_mode
        self.eps = float(eps)
        self.kernel_type = kernel
        self.lengthscale = float(lengthscale)
        self.variance = float(variance)
        self.noise = float(noise)
        self.jitter = float(jitter)
        self._kernel_additive, self._kernel_base = _parse_kernel_spec(kernel)

        qs = []
        yields = []
        for tmpl in anchor_templates:
            vals = tmpl(self.x) if callable(tmpl) else np.asarray(tmpl, dtype=float)
            q_i, y_i = to_sphere(vals, dx=self.dx, eps=self.eps)
            qs.append(q_i)
            yields.append(y_i)
        self.q = np.array(qs, dtype=float)
        self.anchor_yields = np.array(yields, dtype=float)
        self.n_bins = self.q.shape[1]

        # here we select a shared chart base q0, the origin point on the unit sphere
        weight = 1.0 if self.dx is None else self.dx
        gram = weight * (self.q @ self.q.T)
        if reference == "common":
            self.reference_index = choose_base_vertex(gram)
        elif isinstance(reference, (int, np.integer)):
            idx = int(reference)
            if not (0 <= idx < self.n_anchors):
                raise IndexError(f"reference index {idx} out of range [0, {self.n_anchors}).")
            self.reference_index = idx
        else:
            raise ValueError(f"Unknown reference={reference!r}; expected 'common' or int.")

        self.q0 = self.q[self.reference_index].copy()
        self.alpha0 = self.anchor_alphas[self.reference_index].copy()
        self.y0 = float(self.anchor_yields[self.reference_index])

        # project all anchors to tangent space T_{q0} S^{N-1}
        tangents = np.array(
            [sphere_log(self.q0, qi, dx=self.dx) for qi in self.q], dtype=float
        )

        # build orthonormal basis U for span(tangents) under inner product <a, b> = weight * a.b
        sqrt_w = float(np.sqrt(weight))
        _, svals, vt = np.linalg.svd(sqrt_w * tangents, full_matrices=False)
        tol_sv = max(svals[0] * 1e-10, 1e-12) if len(svals) > 0 else 1e-12
        rank = int(np.sum(svals > tol_sv))

        self.rank = rank

        # conditions to satisfy orthonormality
        if rank > 0:
            # the basis columns u_j satisfy weight * u_j . u_k = delta_{jk} and weight * u_j . q0 = 0
            basis = vt[:rank].T / sqrt_w
            # enforce exact orthogonality to q0 against numerical roundoff
            basis = basis - np.outer(self.q0, weight * (self.q0 @ basis))
            self.basis = basis  # (n_bins, rank)
            coords = weight * (tangents @ self.basis)  # (n_anchors, rank)
        else:
            self.basis = np.zeros((self.n_bins, 0), dtype=float)
            coords = np.zeros((self.n_anchors, 0), dtype=float)

        self.anchor_coords = coords

        # optional linear trend anchored at alpha0 (passing through 0 at reference anchor)
        d_alpha = self.anchor_alphas - self.alpha0[None, :]
        if self.mean_mode == "linear" and rank > 0:
            self._coord_trend, _, _, _ = np.linalg.lstsq(d_alpha, coords, rcond=None)
        else:
            self._coord_trend = np.zeros((self.n_params, rank), dtype=float)

        coord_residuals = coords - d_alpha @ self._coord_trend
        X_jax = jnp.asarray(self.anchor_alphas, dtype=jnp.float64)

        # TODO: double-check
        # need to normalise each tangent mode to unit scale so GPJax's internal jitter (~1e-6)
        # never dominates small singular modes, then rescale posterior mean & variance back.
        self._coord_scales = np.ones(rank, dtype=float)
        self._coord_gps = []
        for j in range(rank):
            y_res = coord_residuals[:, j]
            if scale_modes:
                rms = float(np.sqrt(np.mean(coords[:, j] ** 2)))
                scale_j = max(rms, 1e-12)
            else:
                scale_j = 1.0
            self._coord_scales[j] = scale_j
            y_norm = y_res / scale_j
            kern = _build_kernel(kernel, self.n_params, lengthscale, float(variance))
            D = gpx.Dataset(X=X_jax, y=jnp.asarray(y_norm[:, None], dtype=jnp.float64))
            mean_fn = gpx.mean_functions.Zero()
            lik = gpx.likelihoods.Gaussian(
                obs_stddev=jnp.sqrt(jnp.asarray(float(noise), dtype=jnp.float64)),
                num_datapoints=self.n_anchors,
            )
            posterior = gpx.gps.ConjugatePosterior(
                prior=gpx.gps.Prior(kernel=kern, mean_function=mean_fn, jitter=self.jitter),
                likelihood=lik,
                jitter=self.jitter,
            )
            self._coord_gps.append((posterior, D))

        # optional log-yield GP
        self._yield_scale = 1.0
        if self.yield_mode == "log_gp":
            log_ratios = np.log(self.anchor_yields / self.y0)
            if self.mean_mode == "linear":
                self._yield_trend, _, _, _ = np.linalg.lstsq(d_alpha, log_ratios, rcond=None)
            else:
                self._yield_trend = np.zeros(self.n_params, dtype=float)
            y_res = log_ratios - d_alpha @ self._yield_trend
            y_rms = float(np.sqrt(np.mean(log_ratios ** 2)))
            if y_rms < 1e-12:
                self._yield_gp = None
            else:
                self._yield_scale = y_rms if scale_modes else 1.0
                y_norm = y_res / self._yield_scale
                kern_y = _build_kernel(kernel, self.n_params, lengthscale, float(variance))
                D_y = gpx.Dataset(X=X_jax, y=jnp.asarray(y_norm[:, None], dtype=jnp.float64))
                lik_y = gpx.likelihoods.Gaussian(
                    obs_stddev=jnp.sqrt(jnp.asarray(float(noise), dtype=jnp.float64)),
                    num_datapoints=self.n_anchors,
                )
                self._yield_gp = (
                    gpx.gps.ConjugatePosterior(
                        prior=gpx.gps.Prior(
                            kernel=kern_y,
                            mean_function=gpx.mean_functions.Zero(),
                            jitter=self.jitter,
                        ),
                        likelihood=lik_y,
                        jitter=self.jitter,
                    ),
                    D_y,
                )
        else:
            self._yield_trend = np.zeros(self.n_params, dtype=float)
            self._yield_gp = None

        # precompute Cholesky & dual-weight cache outside any JIT trace
        self._ensure_jax_cache()

    @property
    def has_yield_gp(self) -> bool:
        """Whether a non-degenerate log-yield GP is active."""
        return bool(self._yield_gp is not None and self.yield_mode == "log_gp")

    def n_epistemic_modes(self, mode: Literal["full", "shape_only"] = "full") -> int:
        """Number of coherent unit-normal epistemic nuisance parameters required."""
        if mode not in ("full", "shape_only"):
            raise ValueError(f"Unknown mode={mode!r}; expected 'full' or 'shape_only'.")
        return int(self.rank) + (1 if (mode == "full" and self.has_yield_gp) else 0)

    def _format_alpha(self, alpha) -> tuple[np.ndarray, bool]:
        arr = np.asarray(alpha, dtype=float)
        if arr.ndim == 0:
            return arr.reshape(1, 1), True
        if arr.ndim == 1:
            if self.n_params == 1 and arr.shape[0] != 1:
                return arr[:, None], False
            if arr.shape[0] != self.n_params:
                raise ValueError(f"Expected {self.n_params} parameter(s), got {arr.shape[0]}.")
            return arr[None, :], True
        if arr.ndim == 2 and arr.shape[1] == self.n_params:
            return arr, False
        raise ValueError(f"Invalid alpha shape {arr.shape} for {self.n_params} parameter(s).")

    def _predict_tangent_coords(self, alpha_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact Cholesky GP posterior mean and variance for latent tangent coordinates (matches `predict_jax`)."""
        n_q = alpha_2d.shape[0]
        if self.rank == 0:
            return np.zeros((n_q, 0)), np.zeros((n_q, 0))

        self._ensure_jax_cache()
        X_q = jnp.asarray(alpha_2d, dtype=jnp.float64)
        K_star = jax.vmap(
            lambda xq: _jax_kernel_cross(
                xq,
                self._jax_X,
                additive=self._kernel_additive,
                base_name=self._kernel_base,
                lengthscale=self.lengthscale,
                variance=self.variance,
            )
        )(X_q)  # (n_q, M)
        d_alpha = alpha_2d - self.alpha0[None, :]
        trend = d_alpha @ self._coord_trend

        mu_res = np.asarray(K_star @ self._jax_coord_dual, dtype=float) * self._coord_scales[None, :]
        V_solve = jla.solve_triangular(self._jax_L, K_star.T, lower=True)  # (M, n_q)
        base_var = np.maximum(self.variance - np.asarray(jnp.sum(V_solve * V_solve, axis=0), dtype=float), 0.0)
        var_c = base_var[:, None] * (self._coord_scales[None, :] ** 2)
        return trend + mu_res, var_c

    def _predict_log_yield(self, alpha_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact Cholesky GP posterior mean and variance for `log(yield)` (matches `predict_jax`)."""
        n_q = alpha_2d.shape[0]
        if self.yield_mode == "shape_only":
            return np.zeros(n_q), np.zeros(n_q)
        base_log = np.log(self.y0) + (alpha_2d - self.alpha0[None, :]) @ self._yield_trend
        if self._yield_gp is None:
            return base_log, np.zeros(n_q)

        self._ensure_jax_cache()
        X_q = jnp.asarray(alpha_2d, dtype=jnp.float64)
        K_star = jax.vmap(
            lambda xq: _jax_kernel_cross(
                xq,
                self._jax_X,
                additive=self._kernel_additive,
                base_name=self._kernel_base,
                lengthscale=self.lengthscale,
                variance=self.variance,
            )
        )(X_q)  # (n_q, M)
        mu_l = base_log + self._yield_scale * np.asarray(K_star @ self._jax_yield_dual, dtype=float)
        V_solve = jla.solve_triangular(self._jax_L, K_star.T, lower=True)
        base_var = np.maximum(self.variance - np.asarray(jnp.sum(V_solve * V_solve, axis=0), dtype=float), 0.0)
        var_l = (self._yield_scale ** 2) * base_var
        return mu_l, var_l

    def _dexp_dc(self, v: np.ndarray) -> np.ndarray:
        """Compute the exact Jacobian `d Exp_{q0}(v) / d c_j` of shape `(n_bins, rank)`."""
        if self.rank == 0:
            return np.zeros((self.n_bins, 0), dtype=float)
        weight = 1.0 if self.dx is None else self.dx
        phi_sq = float(weight * np.dot(v, v))
        if phi_sq < 1e-10:
            return self.basis.copy()

        phi = float(np.sqrt(phi_sq))
        v_hat = v / phi
        sin_p = float(np.sin(phi))
        cos_p = float(np.cos(phi))
        sinc = sin_p / phi

        # For each basis column u_j: <v_hat, u_j>
        proj = weight * (v_hat @ self.basis)  # (rank,)
        return (
            -sin_p * np.outer(self.q0, proj)
            + (cos_p - sinc) * np.outer(v_hat, proj)
            + sinc * self.basis
        )

    def geodesic_std(self, alpha) -> np.ndarray | float:
        """Compute the epistemic Fisher-Rao distance uncertainty `2 * sqrt(sum_j Var(c_j))` at `alpha`."""
        alpha_2d, single = self._format_alpha(alpha)
        _, var_c = self._predict_tangent_coords(alpha_2d)
        fr_std = 2.0 * np.sqrt(np.sum(var_c, axis=-1))
        return float(fr_std[0]) if single else fr_std

    def predict_shape(
        self,
        alpha,
        return_std: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Predict the unit-sphere shape density `P(alpha)` and optional delta-method standard deviation."""
        alpha_2d, single = self._format_alpha(alpha)
        mu_c, var_c = self._predict_tangent_coords(alpha_2d)

        n_q = alpha_2d.shape[0]
        p_mean = np.empty((n_q, self.n_bins), dtype=float)
        p_std = np.empty((n_q, self.n_bins), dtype=float)

        for i in range(n_q):
            v = self.basis @ mu_c[i] if self.rank > 0 else np.zeros(self.n_bins)
            q = sphere_exp(self.q0, v, dx=self.dx)
            p_mean[i] = q * q
            if return_std:
                dq_dc = self._dexp_dc(v)
                dp_dc = (2.0 * q)[:, None] * dq_dc
                p_var = (dp_dc ** 2) @ var_c[i] if self.rank > 0 else np.zeros(self.n_bins)
                p_std[i] = np.sqrt(np.maximum(p_var, 0.0))

        if single:
            return (p_mean[0], p_std[0]) if return_std else p_mean[0]
        return (p_mean, p_std) if return_std else p_mean

    def predict(
        self,
        alpha,
        return_std: bool = False,
        xobs=None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Predict expected bin yields `nu(alpha)` (or shape densities if `yield_mode="shape_only"`).

        When `return_std=True`, combines the delta-method shape variance with the
        exact log-normal total-yield variance (if active) to return per-bin
        epistemic standard deviations.
        """
        alpha_2d, single = self._format_alpha(alpha)
        p_mean, p_std = self.predict_shape(alpha_2d, return_std=True)

        if self.yield_mode == "shape_only":
            mu = p_mean
            std = p_std
        else:
            mu_l, var_l = self._predict_log_yield(alpha_2d)
            y_mean = np.exp(mu_l + 0.5 * var_l)
            y_var = np.exp(2.0 * mu_l + var_l) * np.expm1(var_l)
            mu = y_mean[:, None] * p_mean
            p_var = p_std ** 2
            tot_var = (
                (y_mean[:, None] ** 2) * p_var
                + y_var[:, None] * (p_mean ** 2)
                + y_var[:, None] * p_var
            )
            std = np.sqrt(np.maximum(tot_var, 0.0))

        if xobs is not None:
            if self.x is None:
                raise ValueError("xobs requires x_grid to be provided.")
            mu = np.stack([_extract_xobs(row, self.x, xobs) for row in mu], axis=0)
            std = np.stack([_extract_xobs(row, self.x, xobs) for row in std], axis=0)

        if single:
            return (mu[0], std[0]) if return_std else mu[0]
        return (mu, std) if return_std else mu

    def sample(
        self,
        alpha,
        n_samples: int = 200,
        seed: int = 0,
    ) -> np.ndarray:
        """Draw valid joint posterior templates/densities pushed through `Exp_{q0}`.

        Samples correlated latent tangent-mode trajectories and log-yields from
        the exact GP posterior covariance across all query points, then maps
        every draw onto the sphere so each sample is strictly non-negative and
        has unit shape integral on `S^{N-1}`.

        Returns shape `(n_samples, n_bins)` for a single `alpha` or
        `(n_samples, n_queries, n_bins)` for a batch of query points.
        """
        alpha_2d, single = self._format_alpha(alpha)
        queries, inverse = np.unique(alpha_2d, axis=0, return_inverse=True)
        xq = jnp.asarray(queries)

        def kernel_matrix(reference):
            return jax.vmap(lambda x: _jax_kernel_cross(
                x, reference, additive=self._kernel_additive, base_name=self._kernel_base,
                lengthscale=self.lengthscale, variance=self.variance,
            ))(xq)

        cross = kernel_matrix(self._jax_X)
        v = jla.solve_triangular(self._jax_L, cross.T, lower=True)
        cov = np.asarray(kernel_matrix(xq) - v.T @ v)
        # factor only stochastic queries so exact training values receive no roundoff noise.
        stochastic = np.ones(len(queries), dtype=bool)
        # TODO: nicer way to do this without float comparison
        if self.noise == 0.0 and self.jitter == 0.0:
            stochastic &= ~np.any(np.all(queries[:, None] == self.anchor_alphas, axis=-1), axis=1)
        subcov = cov[np.ix_(stochastic, stochastic)]
        eigvals, eigvecs = np.linalg.eigh((subcov + subcov.T) * 0.5)
        roundoff = 16 * np.finfo(float).eps * max(self.n_anchors, len(queries)) * self.variance
        if eigvals.size and eigvals[0] < -roundoff:
            raise np.linalg.LinAlgError(
                f"Indefinite GP posterior covariance (minimum eigenvalue {eigvals[0]:.3g})."
            )
        root = eigvecs * np.sqrt(np.maximum(eigvals, 0.0))
        rng = np.random.default_rng(seed)
        n_modes = self.n_epistemic_modes()
        innovations = np.zeros((n_samples, n_modes, len(queries)))
        innovations[:, :, stochastic] = rng.standard_normal((n_samples, n_modes, len(root))) @ root.T

        d_alpha = queries - self.alpha0
        mu_c = d_alpha @ self._coord_trend + np.asarray(cross @ self._jax_coord_dual) * self._coord_scales
        mu_l = np.log(self.y0) + d_alpha @ self._yield_trend
        if self.has_yield_gp:
            mu_l += self._yield_scale * np.asarray(cross @ self._jax_yield_dual)

        draws = np.empty((n_samples, len(queries), self.n_bins), dtype=float)
        for i in range(len(queries)):
            coords = mu_c[i] + self._coord_scales * innovations[:, :self.rank, i]
            v_draws = coords @ self.basis.T
            if self.yield_mode == "shape_only":
                y_draws = np.ones(n_samples)
            elif self.has_yield_gp:
                y_draws = np.exp(mu_l[i] + self._yield_scale * innovations[:, self.rank, i])
            else:
                y_draws = np.full(n_samples, np.exp(mu_l[i]))

            for s in range(n_samples):
                q_s = sphere_exp(self.q0, v_draws[s], dx=self.dx)
                draws[s, i] = y_draws[s] * (q_s * q_s)

        return draws[:, 0, :] if single else draws[:, inverse.reshape(-1), :]


    def _ensure_jax_cache(self) -> None:
        """Precompute Cholesky factor and dual weights for fast pure-JAX inference."""
        if hasattr(self, "_jax_ready") and self._jax_ready:
            return

        X_j = jnp.asarray(self.anchor_alphas, dtype=jnp.float64)
        # Build (M, M) Gram matrix K(X, X) + (noise + jitter) * I matching GPJax
        K = jax.vmap(
            lambda xi: _jax_kernel_cross(
                xi,
                X_j,
                additive=self._kernel_additive,
                base_name=self._kernel_base,
                lengthscale=self.lengthscale,
                variance=self.variance,
            )
        )(X_j)
        K_reg = K + (self.noise + self.jitter) * jnp.eye(self.n_anchors, dtype=jnp.float64)
        L = jla.cholesky(K_reg, lower=True)

        d_alpha = self.anchor_alphas - self.alpha0[None, :]
        coord_residuals = self.anchor_coords - d_alpha @ self._coord_trend
        if self.rank > 0:
            y_coord_norm = jnp.asarray(
                coord_residuals / self._coord_scales[None, :], dtype=jnp.float64
            )  # (M, rank)
            coord_dual = jla.cho_solve((L, True), y_coord_norm)  # (M, rank)
        else:
            coord_dual = jnp.zeros((self.n_anchors, 0), dtype=jnp.float64)

        if self.yield_mode == "log_gp" and self._yield_gp is not None:
            log_ratios = np.log(self.anchor_yields / self.y0)
            y_res = log_ratios - d_alpha @ self._yield_trend
            y_norm = jnp.asarray(y_res / self._yield_scale, dtype=jnp.float64)
            yield_dual = jla.cho_solve((L, True), y_norm)  # (M,)
            has_yield_gp = True
        else:
            yield_dual = jnp.zeros((self.n_anchors,), dtype=jnp.float64)
            has_yield_gp = False

        self._jax_X = X_j
        self._jax_L = L
        self._jax_q0 = jnp.asarray(self.q0, dtype=jnp.float64)
        self._jax_alpha0 = jnp.asarray(self.alpha0, dtype=jnp.float64)
        self._jax_basis = jnp.asarray(self.basis, dtype=jnp.float64)  # (B, rank)
        self._jax_coord_trend = jnp.asarray(self._coord_trend, dtype=jnp.float64)
        self._jax_coord_scales = jnp.asarray(self._coord_scales, dtype=jnp.float64)
        self._jax_coord_dual = coord_dual
        self._jax_yield_trend = jnp.asarray(self._yield_trend, dtype=jnp.float64)
        self._jax_yield_scale = float(self._yield_scale)
        self._jax_yield_dual = yield_dual
        self._jax_has_yield_gp = has_yield_gp
        self._jax_weight = 1.0 if self.dx is None else float(self.dx)
        self._jax_ready = True

    def _jax_dexp_dc(self, v: jnp.ndarray) -> jnp.ndarray:
        """Compute the pure-JAX exact Jacobian `d Exp_{q0}(v) / d c_j` of shape `(B, rank)`."""
        if self.rank == 0:
            return jnp.zeros((self.n_bins, 0), dtype=jnp.float64)
        phi_sq = self._jax_weight * jnp.sum(v * v)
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
        proj = self._jax_weight * (v @ self._jax_basis)  # (rank,)
        return (
            -sinc * jnp.outer(self._jax_q0, proj)
            + c_minus_sinc_over_sq * jnp.outer(v, proj)
            + sinc * self._jax_basis
        )

    def predict_shape_jax(
        self,
        alpha: jnp.ndarray | float,
        *,
        return_var: bool = False,
    ) -> jnp.ndarray | tuple[jnp.ndarray, jnp.ndarray]:
        """Pure-JAX differentiable shape prediction `P(alpha)` (and optional delta-method variance).

        Safe for `jax.jit`, `jax.grad`, and `jax.hessian` with respect to `alpha`.
        """
        self._ensure_jax_cache()
        a = jnp.atleast_1d(jnp.asarray(alpha, dtype=jnp.float64))
        k_star = _jax_kernel_cross(
            a,
            self._jax_X,
            additive=self._kernel_additive,
            base_name=self._kernel_base,
            lengthscale=self.lengthscale,
            variance=self.variance,
        )
        d_a = a - self._jax_alpha0
        if self.rank > 0:
            mu_c = d_a @ self._jax_coord_trend + self._jax_coord_scales * (k_star @ self._jax_coord_dual)
            v = self._jax_basis @ mu_c
        else:
            v = jnp.zeros_like(self._jax_q0)

        q = _jax_sphere_exp(self._jax_q0, v, weight=self._jax_weight)
        p_mean = q * q

        if not return_var:
            return p_mean

        if self.rank == 0:
            return p_mean, jnp.zeros_like(p_mean)

        v_solve = jla.solve_triangular(self._jax_L, k_star, lower=True)
        base_var = _nonneg_preserve_grad(self.variance - jnp.sum(v_solve * v_solve))
        var_c = (self._jax_coord_scales ** 2) * base_var
        dq_dc = self._jax_dexp_dc(v)
        dp_dc = (2.0 * q)[:, None] * dq_dc
        p_var = (dp_dc * dp_dc) @ var_c
        return p_mean, _nonneg_preserve_grad(p_var)

    def predict_jax(
        self,
        alpha: jnp.ndarray | float,
        *,
        return_var: bool = False,
    ) -> jnp.ndarray | tuple[jnp.ndarray, jnp.ndarray]:
        """Pure-JAX differentiable prediction `nu(alpha)` (and optional epistemic bin variance).

        Combines shape predictions on `S^{N-1}` with the log-yield GP (unless
        `yield_mode="shape_only"`), and is safe for `jax.jit`, `jax.grad`, and
        `jax.hessian` with respect to `alpha`.
        """
        self._ensure_jax_cache()
        a = jnp.atleast_1d(jnp.asarray(alpha, dtype=jnp.float64))
        p_mean, p_var = self.predict_shape_jax(a, return_var=True)

        if self.yield_mode == "shape_only":
            return (p_mean, p_var) if return_var else p_mean

        d_a = a - self._jax_alpha0
        base_log = jnp.log(self.y0) + jnp.dot(d_a, self._jax_yield_trend)
        if self._jax_has_yield_gp:
            k_star = _jax_kernel_cross(
                a,
                self._jax_X,
                additive=self._kernel_additive,
                base_name=self._kernel_base,
                lengthscale=self.lengthscale,
                variance=self.variance,
            )
            mu_l = base_log + self._jax_yield_scale * jnp.dot(k_star, self._jax_yield_dual)
            v_solve = jla.solve_triangular(self._jax_L, k_star, lower=True)
            base_var = _nonneg_preserve_grad(self.variance - jnp.sum(v_solve * v_solve))
            var_l = (self._jax_yield_scale ** 2) * base_var
        else:
            mu_l = base_log
            var_l = jnp.asarray(0.0, dtype=jnp.float64)

        y_mean = jnp.exp(mu_l + 0.5 * var_l)
        mu = y_mean * p_mean
        if not return_var:
            return mu

        y_var = jnp.exp(2.0 * mu_l + var_l) * jnp.expm1(var_l)
        tot_var = (y_mean * y_mean) * p_var + y_var * (p_mean * p_mean) + y_var * p_var
        return mu, _nonneg_preserve_grad(tot_var)
