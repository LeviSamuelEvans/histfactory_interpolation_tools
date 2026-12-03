"""Evaluation metrics for distribution fidelity, positivity/normalization invariants, smoothness, and calibration.

Provides binned divergences (Poisson deviance, Total Variation, Hellinger,
Fisher-Rao geodesic, 1D Wasserstein-1 and Wasserstein-2), derivative knot-jump
and Fisher-Rao speed diagnostics, and probabilistic uncertainty calibration
summaries (empirical 68%/95% coverage, NLPD, and Gaussian CRPS).
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
from scipy.special import erf


def _to_shape(y: np.ndarray, floor: float = 1e-15) -> np.ndarray:
    """Normalize non-negative (or zero-clipped) bin yields of shape `(..., B)` into unit-sum shape probabilities."""
    arr = np.maximum(np.asarray(y, dtype=float), 0.0)
    totals = np.sum(arr, axis=-1, keepdims=True)
    safe = np.where(totals > floor, totals, 1.0)
    return arr / safe


def poisson_deviance(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    floor: float = 1e-12,
) -> np.ndarray:
    """Compute per-query Poisson deviance `2 * sum_b [y * log(y / yhat) - (y - yhat)]`.

    Floors non-positive predictions at `floor` inside the logarithm while
    retaining exact zero-count contributions `2 * yhat` where `y_true == 0`.
    """
    yt = np.maximum(np.asarray(y_true, dtype=float), 0.0)
    yp_raw = np.maximum(np.asarray(y_pred, dtype=float), 0.0)
    yp_log = np.where(yp_raw > 0.0, np.maximum(yp_raw, np.minimum(yt, floor)), floor)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(yt > 0.0, yt / yp_log, 1.0)
        term = np.where(yt > 0.0, yt * np.log(ratio) - (yt - yp_log), yp_raw)
    return 2.0 * np.sum(np.maximum(term, 0.0), axis=-1)


def total_variation(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Compute per-query shape Total Variation distance `0.5 * sum_b |P_b - Phat_b|`."""
    pt = _to_shape(y_true)
    pp = _to_shape(y_pred)
    return 0.5 * np.sum(np.abs(pt - pp), axis=-1)


def hellinger_distance(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Compute per-query shape Hellinger distance `sqrt(1 - sum_b sqrt(P_b * Phat_b))`."""
    pt = _to_shape(y_true)
    pp = _to_shape(y_pred)
    overlap = np.clip(np.sum(np.sqrt(pt * pp), axis=-1), 0.0, 1.0)
    return np.sqrt(np.maximum(1.0 - overlap, 0.0))


def fisher_rao_distance(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Compute per-query Fisher-Rao geodesic distance `2 * arccos(sum_b sqrt(P_b * Phat_b))`."""
    pt = _to_shape(y_true)
    pp = _to_shape(y_pred)
    overlap = np.clip(np.sum(np.sqrt(pt * pp), axis=-1), 0.0, 1.0)
    return 2.0 * np.arccos(overlap)


def wasserstein1_binned(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    bin_width: float = 1.0,
) -> np.ndarray:
    """Compute the exact 1D Wasserstein-1 (earth-mover) distance between binned shapes on a uniform grid."""
    pt = _to_shape(y_true)
    pp = _to_shape(y_pred)
    cdf_t = np.cumsum(pt, axis=-1)
    cdf_p = np.cumsum(pp, axis=-1)
    return float(bin_width) * np.sum(np.abs(cdf_t - cdf_p), axis=-1)


def _piecewise_linear_quantiles(
    probs: np.ndarray,
    bin_edges: np.ndarray,
    u_grid: np.ndarray,
) -> np.ndarray:
    """Evaluate the inverse CDF `Q(u)` of a piecewise-uniform histogram density on `bin_edges`."""
    p = np.maximum(np.asarray(probs, dtype=float), 0.0)
    s = float(np.sum(p))
    if s <= 0.0:
        return np.full_like(u_grid, 0.5 * (bin_edges[0] + bin_edges[-1]))
    p = p / s
    cdf = np.concatenate([[0.0], np.cumsum(p)])
    cdf[-1] = 1.0
    # Ensure strictly increasing interpolation knots by collapsing zero-mass plateaus carefully
    # np.interp with left-to-right monotonic x handles flat regions cleanly when we invert via searchsorted
    idx = np.searchsorted(cdf, u_grid, side="right") - 1
    idx = np.clip(idx, 0, len(p) - 1)
    lo_c = cdf[idx]
    hi_c = cdf[idx + 1]
    denom = np.where(hi_c > lo_c, hi_c - lo_c, 1.0)
    frac = np.where(hi_c > lo_c, (u_grid - lo_c) / denom, 0.5)
    return bin_edges[idx] + frac * (bin_edges[idx + 1] - bin_edges[idx])


def wasserstein2_binned(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    bin_edges: np.ndarray,
    n_quantiles: int = 256,
) -> np.ndarray:
    """Compute the 1D Wasserstein-2 distance via midpoint quantile integration on `bin_edges`."""
    pt = np.atleast_2d(_to_shape(y_true))
    pp = np.atleast_2d(_to_shape(y_pred))
    u = (np.arange(n_quantiles) + 0.5) / n_quantiles
    out = np.empty(pt.shape[0], dtype=float)
    for i in range(pt.shape[0]):
        qt = _piecewise_linear_quantiles(pt[i], bin_edges, u)
        qp = _piecewise_linear_quantiles(pp[i], bin_edges, u)
        out[i] = float(np.sqrt(np.mean((qt - qp) ** 2)))
    return out if np.asarray(y_true).ndim > 1 else float(out[0])


def neg_bin_fraction(y_pred: np.ndarray, tol: float = -1e-12) -> float:
    """Return the fraction of finite predicted bin entries strictly below `tol`."""
    arr = np.asarray(y_pred, dtype=float)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return float("nan")
    return float(np.mean(arr[finite] < tol))


def max_norm_error(p_pred: np.ndarray) -> float:
    """Return the maximum absolute shape normalization error `|sum_b P_b - 1|` across valid queries."""
    arr = np.atleast_2d(np.asarray(p_pred, dtype=float))
    valid = np.all(np.isfinite(arr), axis=-1)
    if not np.any(valid):
        return float("nan")
    return float(np.max(np.abs(np.sum(arr[valid], axis=-1) - 1.0)))


def yield_rel_error(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Compute per-query relative total-yield error `|Yhat - Y| / Y`."""
    yt = np.sum(np.asarray(y_true, dtype=float), axis=-1)
    yp = np.sum(np.asarray(y_pred, dtype=float), axis=-1)
    return np.abs(yp - yt) / np.maximum(yt, 1e-15)


def knot_derivative_jumps(
    pred_fn: Callable[[float], np.ndarray],
    knot: float,
    h: float = 1e-4,
) -> tuple[float, float]:
    """Return `(c1_jump, c2_jump)` L2 norm discontinuities of 1st and 2nd derivatives at `knot`.

    Uses one-sided finite-difference stencils of step `h` immediately to the
    left and right of `knot` to diagnose `C^1` and `C^2` smoothness across
    interpolation boundaries such as `theta in {-1, 0, +1}`.
    """
    f0 = np.asarray(pred_fn(knot), dtype=float)
    fp1 = np.asarray(pred_fn(knot + h), dtype=float)
    fp2 = np.asarray(pred_fn(knot + 2.0 * h), dtype=float)
    fm1 = np.asarray(pred_fn(knot - h), dtype=float)
    fm2 = np.asarray(pred_fn(knot - 2.0 * h), dtype=float)

    # 2nd-order one-sided first derivatives
    d1_right = (-3.0 * f0 + 4.0 * fp1 - fp2) / (2.0 * h)
    d1_left = (3.0 * f0 - 4.0 * fm1 + fm2) / (2.0 * h)
    c1_jump = float(np.linalg.norm(d1_right - d1_left))

    # One-sided second derivatives
    fp3 = np.asarray(pred_fn(knot + 3.0 * h), dtype=float)
    fm3 = np.asarray(pred_fn(knot - 3.0 * h), dtype=float)
    d2_right = (2.0 * f0 - 5.0 * fp1 + 4.0 * fp2 - fp3) / (h * h)
    d2_left = (2.0 * f0 - 5.0 * fm1 + 4.0 * fm2 - fm3) / (h * h)
    c2_jump = float(np.linalg.norm(d2_right - d2_left))
    return c1_jump, c2_jump


def fisher_speed_1d(
    pred_fn: Callable[[float], np.ndarray],
    theta: float,
    h: float = 1e-5,
) -> float:
    """Compute the numerical Fisher-Rao speed `2 * ||d sqrt(P) / d theta||` of the predicted shape."""
    qp = np.sqrt(_to_shape(pred_fn(theta + h)))
    qm = np.sqrt(_to_shape(pred_fn(theta - h)))
    dq = (qp - qm) / (2.0 * h)
    return float(2.0 * np.linalg.norm(dq))


def gaussian_crps(y_true: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Evaluate the exact closed-form Continuous Ranked Probability Score for `N(mean, std^2)`."""
    s = np.maximum(np.asarray(std, dtype=float), 1e-12)
    z = (np.asarray(y_true, dtype=float) - np.asarray(mean, dtype=float)) / s
    phi = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    Phi = 0.5 * (1.0 + erf(z / math.sqrt(2.0)))
    return s * (z * (2.0 * Phi - 1.0) + 2.0 * phi - 1.0 / math.sqrt(math.pi))


def calibration_summary(
    y_true: np.ndarray,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    std_floor: float = 1e-6,
) -> dict[str, float]:
    """Compute epistemic uncertainty calibration metrics across `(N_q, B)` predictions.

    Returns a dictionary with empirical 68% and 95% coverage (`cov68`, `cov95`),
    mean Gaussian negative log predictive density (`nlpd`), mean CRPS (`crps`),
    and mean relative interval width (`rel_width`).
    """
    yt = np.asarray(y_true, dtype=float)
    ym = np.asarray(y_mean, dtype=float)
    ys = np.asarray(y_std, dtype=float)
    mask = np.isfinite(ym) & np.isfinite(ys) & (yt > 1e-10)
    if not np.any(mask):
        return {
            "cov68": float("nan"),
            "cov95": float("nan"),
            "nlpd": float("nan"),
            "crps": float("nan"),
            "rel_width": float("nan"),
        }

    yt_m = yt[mask]
    ym_m = ym[mask]
    ys_m = np.maximum(ys[mask], std_floor)
    z = np.abs(yt_m - ym_m) / ys_m

    cov68 = float(np.mean(z <= 1.0))
    cov95 = float(np.mean(z <= 1.959963984540054))
    nlpd = float(np.mean(0.5 * np.log(2.0 * math.pi * ys_m * ys_m) + 0.5 * (z * z)))
    crps = float(np.mean(gaussian_crps(yt_m, ym_m, ys_m)))
    rel_width = float(np.mean(ys_m / np.maximum(yt_m, 1e-3)))
    return {
        "cov68": cov68,
        "cov95": cov95,
        "nlpd": nlpd,
        "crps": crps,
        "rel_width": rel_width,
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    bin_edges: np.ndarray,
    *,
    y_std: np.ndarray | None = None,
    p_pred_raw: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute the full suite of distribution, invariant, and optional calibration metrics over a query split.

    Evaluates convex-hull coverage (`hull_frac`), mean divergences (`deviance`,
    `tv`, `hellinger`, `fisher_rao`, `w1`, `w2`), relative total-yield error,
    negative-bin diagnostics (`neg_bin_frac`, `min_bin`), shape normalization
    error (`max_norm_err`), and calibration summaries when `y_std` is provided.
    """
    yt = np.atleast_2d(np.asarray(y_true, dtype=float))
    yp = np.atleast_2d(np.asarray(y_pred, dtype=float))
    valid = np.all(np.isfinite(yp), axis=-1)
    n_total = yt.shape[0]
    n_valid = int(np.sum(valid))
    coverage_hull = float(n_valid / n_total) if n_total > 0 else 0.0

    if n_valid == 0:
        res = {
            "hull_frac": 0.0,
            "deviance": float("nan"),
            "tv": float("nan"),
            "hellinger": float("nan"),
            "fisher_rao": float("nan"),
            "w1": float("nan"),
            "w2": float("nan"),
            "yield_rel_err": float("nan"),
            "neg_bin_frac": float("nan"),
            "min_bin": float("nan"),
            "max_norm_err": float("nan"),
        }
        if y_std is not None:
            res.update({"cov68": float("nan"), "cov95": float("nan"), "nlpd": float("nan"), "crps": float("nan"), "rel_width": float("nan")})
        return res

    yt_v = yt[valid]
    yp_v = yp[valid]
    bw = float(bin_edges[1] - bin_edges[0])

    res = {
        "hull_frac": coverage_hull,
        "deviance": float(np.mean(poisson_deviance(yt_v, yp_v))),
        "tv": float(np.mean(total_variation(yt_v, yp_v))),
        "hellinger": float(np.mean(hellinger_distance(yt_v, yp_v))),
        "fisher_rao": float(np.mean(fisher_rao_distance(yt_v, yp_v))),
        "w1": float(np.mean(wasserstein1_binned(yt_v, yp_v, bin_width=bw))),
        "w2": float(np.mean(wasserstein2_binned(yt_v, yp_v, bin_edges=bin_edges))),
        "yield_rel_err": float(np.mean(yield_rel_error(yt_v, yp_v))),
        "neg_bin_frac": neg_bin_fraction(yp_v),
        "min_bin": float(np.min(yp_v)),
        "max_norm_err": max_norm_error(p_pred_raw[valid]) if p_pred_raw is not None else max_norm_error(_to_shape(yp_v)),
    }
    if y_std is not None:
        ys_v = np.atleast_2d(np.asarray(y_std, dtype=float))[valid]
        res.update(calibration_summary(yt_v, yp_v, ys_v))
    return res
