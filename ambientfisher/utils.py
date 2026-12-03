"""Geometry, inner-product, and gnomonic projection utilities for `ambientfisher`.

Provides low-level building blocks shared across the Ambient Fisher and spherical geodesic interpolators,
including simplex barycentric coordinate solvers, uniform-grid L2 inner products and chord distances,
spherical embedding from chord distances, and intrinsic/direct gnomonic projection.
"""

import numpy as np
import pandas as pd
from typing import Union
import matplotlib.pyplot as plt
from scipy.spatial import Delaunay

##################################################
##### Barycentric coordinates
##################################################

def barycentric_weights_simplex(alpha, anchors):
    r'''
    Return the barycentric weights w_i s.t. alpha = \sum_i w_i * a_i and \sum_i w_i = 1
    '''

    # Applying \sum_i w_i = 1, w_1 = 1 - \sum_i w_i
    # Using this, we form a system of linear equations to solve for w_i
    num_anchors         = anchors.shape[0]
    M                   = np.column_stack([anchors[i] - anchors[0] for i in range(1, num_anchors)])
    y                   = alpha - anchors[0]
    weights_arr         = np.linalg.solve(M, y)
    sum_weights_arr     = np.sum(weights_arr)
    w1                  = 1.0 - sum_weights_arr
    weights_arr         = np.insert(weights_arr, 0, w1)
    return np.array(weights_arr)


#########################################################
######### Inner Product
##########################################################

def return_measure(xarray):
    """Return the uniform grid spacing `dx = (xmax - xmin) / (N - 1)` for `xarray`.

    Parameters
    ----------
    xarray : array_like
        1D uniformly spaced observable grid of length `N >= 2`.

    Returns
    -------
    float
        Grid spacing `dx` used as the Riemann integration measure.
    """
    xmin = np.amin(xarray)
    xmax = np.amax(xarray)
    num = len(xarray)

    return (xmax-xmin)/(num-1)

def inner_product(q1, q2, xarray):
    """Compute the L2 inner product `<q1, q2> = sum(q1 * q2) * dx` on a uniform grid.

    Parameters
    ----------
    q1, q2 : np.ndarray or callable
        Square-root densities evaluated on `xarray`, or callables accepting `xarray`.
    xarray : array_like
        1D uniformly spaced observable grid defining the integration measure `dx`.

    Returns
    -------
    float
        Discrete L2 inner product between `q1` and `q2`.
    """
    dx = return_measure(xarray)

    if callable(q1) and callable(q2):
        return np.sum(q1(xarray) * q2(xarray))*dx
    else:
        return np.sum(q1 * q2) * dx

def getChordDistance(q1, q2, xarray):
    """Compute the Euclidean chord distance on the unit sphere between `q1` and `q2`.

    Uses `2 * sin(arccos(<q1, q2>) / 2)` with the inner product clipped to `[-1, 1]`
    for numerical safety.

    Parameters
    ----------
    q1, q2 : np.ndarray or callable
        Unit-norm square-root densities on `xarray`.
    xarray : array_like
        1D uniformly spaced observable grid.

    Returns
    -------
    float
        Chord distance `||q1 - q2||_2` in `[0, 2]`.
    """
    overlap = np.clip(inner_product(q1, q2, xarray), -1.0, 1.0)
    return 2.0 * np.sin(np.arccos(overlap) / 2.0)

def l2_normalize(q, xarray):
    """Normalize a square-root density `q` to unit L2 norm with respect to `xarray`.

    Parameters
    ----------
    q : np.ndarray
        Square-root density values on `xarray`.
    xarray : array_like
        1D uniformly spaced observable grid defining `dx`.

    Returns
    -------
    np.ndarray
        Unit-norm array satisfying `inner_product(q_norm, q_norm, xarray) == 1`.
    """
    norm_squared = inner_product(q, q, xarray)
    return q / np.sqrt(norm_squared)

def compute_l2_norm(q, xarray):
    """Compute the squared L2 norm `<q, q>` of `q` on `xarray`.

    Parameters
    ----------
    q : np.ndarray or callable
        Square-root density evaluated on `xarray`.
    xarray : array_like
        1D uniformly spaced observable grid.

    Returns
    -------
    float
        Squared L2 norm `inner_product(q, q, xarray)`.
    """
    norm_squared = inner_product(q, q, xarray)
    return norm_squared

#########################################################
######### Gnomonic Projection
##########################################################

def choose_base_vertex(inner_product_matrix):
    """Select the most central reference vertex from an overlap Gram matrix.

    Picks the anchor index that maximizes its minimum inner product with all
    other anchors, improving numerical stability of gnomonic and tangent charts.

    Parameters
    ----------
    inner_product_matrix : np.ndarray
        Symmetric `(m, m)` matrix of pairwise inner products `<q_i, q_j>`.

    Returns
    -------
    int
        Index of the selected base vertex in `0 .. m - 1`.
    """

    m = inner_product_matrix.shape[0]
    scores = [np.min(inner_product_matrix[i, np.arange(m)!=i]) for i in range(m)]
    return int(np.argmax(scores))

#########################################################
######### Euclidean Embedding for Extrinsic Interpolation
##########################################################
def embed_points_on_unit_sphere_from_chord_distances(chord_dist: np.array):
    """Reconstruct `m` points on the unit sphere `S^{m-1}` from pairwise chord distances.

    Places the first point at the south pole `(0, ..., 0, -1)` and sequentially
    solves for each subsequent vertex in the southern hemisphere so that all
    pairwise chord distances match `chord_dist`. Adapted from
    https://github.com/anjishnu1991/interpolation/tree/master.

    Parameters
    ----------
    chord_dist : np.ndarray
        Symmetric `(m, m)` matrix of Euclidean chord distances between anchors.

    Returns
    -------
    np.ndarray
        Embedded unit-sphere coordinates of shape `(m, m)`.
    """
    m = chord_dist.shape[0]
    sphere_dim = m - 1

    pts = np.zeros((m, m), dtype=float)
    pts[0, -1] = -1.0  # south pole in last coordinate

    for k in range(1, m):
        M = np.empty((k, k), dtype=float)
        y = np.zeros(k, dtype=float)

        for j in range(k):
            d = chord_dist[j, k]
            y[j] = 1.0 - 0.5 * d ** 2      # dot product computation
            M[j, :] = pts[j, -k:]         # last k coordinates of previous point

        tail = np.linalg.solve(M, y)
        rem_sq = 1.0 - np.dot(tail, tail)
        first = -np.sqrt(rem_sq)        # choose southern hemisphere

        active = np.concatenate([[first], tail])      # length k+1
        pts[k, :] = np.concatenate([np.zeros(sphere_dim - k), active])

    return pts

#########################################################
######### Building the interpolant
##########################################################

def _extract_xobs(p_alpha: np.ndarray, xarray: np.ndarray, xobs) -> np.ndarray:
    """Extract values of `p_alpha` at requested observable coordinates `xobs` in `xarray`.

    Matches each coordinate in `xobs` against `xarray` using a tight absolute
    tolerance (`1e-12`) to tolerate floating-point grid representation error.

    Parameters
    ----------
    p_alpha : np.ndarray
        Interpolated density values evaluated on `xarray`.
    xarray : np.ndarray
        1D observable coordinate grid.
    xobs : float or array_like
        Target coordinate(s) to extract from `p_alpha`.

    Returns
    -------
    np.ndarray
        Copy of `p_alpha` restricted to the matched indices of `xobs`.

    Raises
    ------
    ValueError
        If any requested value in `xobs` is not present in `xarray`.
    """
    xobs_arr = np.atleast_1d(np.asarray(xobs))
    x_list = xarray.tolist()
    indices = []
    for val in xobs_arr:
        matches = np.where(np.isclose(xarray, val, rtol=0.0, atol=1e-12))[0]
        if len(matches) == 0:
            if val not in x_list:
                raise ValueError(f"x={val!r} not in domain")
            indices.append(x_list.index(val))
        else:
            indices.append(int(matches[0]))
    return p_alpha[indices].copy()


def direct_gnomonic(
    q_array: np.ndarray,
    weights: np.ndarray,
    reference: np.ndarray,
    xarray: np.ndarray | None = None,
    xobs=None,
) -> np.ndarray:
    """Compute the direct Hilbert-space gnomonic interpolant with an explicit reference `q_r`.

    Projects simplex vertices onto the gnomonic tangent plane at `q_r`, forms
    the weighted combination, and renormalizes back to the unit sphere:

        h = sum_i (weights[i] / <q_r, q_i>) * q_i
        q = h / ||h||
        p = q ** 2

    Using a single shared reference `q_r` across adjacent simplices guarantees
    C0 continuity across all shared simplex faces.

    Parameters
    ----------
    q_array : np.ndarray
        Unit-norm square-root densities at the simplex vertices, shape `(m, B)`.
    weights : np.ndarray
        Barycentric weights for the simplex vertices, shape `(m,)`.
    reference : np.ndarray
        Shared reference square-root density `q_r` of shape `(B,)`.
    xarray : np.ndarray or None, optional
        Uniform observable grid for L2 inner products. If `None`, uses the
        discrete Euclidean inner product.
    xobs : float or array_like, optional
        Optional subset of coordinates in `xarray` at which to return `p`.

    Returns
    -------
    np.ndarray
        Interpolated non-negative probability density `p = q^2`.

    Raises
    ------
    ValueError
        If any vertex has non-positive overlap with `reference`, if the combined
        vector has zero norm, or if `xobs` is passed without `xarray`.
    """
    qs = np.asarray(q_array, dtype=float)
    w = np.asarray(weights, dtype=float)
    q_ref = np.asarray(reference, dtype=float)

    if xarray is None:
        overlaps = qs @ q_ref
    else:
        overlaps = np.array([inner_product(q_ref, qi, xarray) for qi in qs], dtype=float)

    if np.any(overlaps <= 0.0):
        raise ValueError(
            f"Gnomonic chart singular: non-positive reference overlap {overlaps.min():.3e}."
        )

    h = np.tensordot(w / overlaps, qs, axes=(0, 0))
    if xarray is None:
        norm = float(np.linalg.norm(h))
        if norm <= 0.0:
            raise ValueError("Interpolated square-root density has zero norm.")
        q_alpha = h / norm
    else:
        q_alpha = l2_normalize(h, xarray)

    p_alpha = q_alpha ** 2
    if xobs is not None:
        if xarray is None:
            raise ValueError("xobs requires xarray to be provided.")
        p_alpha = _extract_xobs(p_alpha, xarray, xobs)
    return p_alpha


def intrinsic_gnomonic_from_triangle(q_array, xarray, barycentric_weights, xobs = None):
    '''
    Given unit-norm sqrt densities q_i and barycentric weights for the target alpha,
    with q0 mapped to 0 in its own tangent place, the function returns interpolated pdf at alpha.

    This is the direct Hilber-space modification to the original AF.

    Gnomonic projection formula in the intrinsic space:
    g_i = q_i / <q0, q_i> - q0

    And the interpolation is done using the standard AF formula:
    g = w2*g2 + w3*g3
    q(alpha) = normalize(q0 + g)
    p(alpha) = q(alpha)**2
    '''

    gnomonic_projections = []
    anchor_length = q_array.shape[0]

    for i in range(1, anchor_length):

        c_i0 = inner_product(q_array[0], q_array[i], xarray)
        if callable(q_array[0]):
            gnomonic_projections.append((q_array[i](xarray) / c_i0) - q_array[0](xarray))
        else:
            gnomonic_projections.append((q_array[i] / c_i0 ) - q_array[0])

    gnomonic_projections =  np.array(gnomonic_projections)

    g = np.dot(barycentric_weights[1:], gnomonic_projections)

    if callable(q_array[0]):
        q_alpha = q_array[0](xarray) + g
    else:
        q_alpha = q_array[0] + g

    q_alpha = l2_normalize(q_alpha, xarray)

    p_alpha = q_alpha**2

    if xobs is not None:
        p_alpha = _extract_xobs(p_alpha, xarray, xobs)

    return p_alpha
