"""Ambient Fisher and Poisson-manifold simplex interpolators.

Implements the original Ambient Fisher density interpolator (both extrinsic
Euclidean-sphere embedding and intrinsic Hilbert-space gnomonic variants, with
optional shared reference for C0 face continuity) as well as the flat
square-root Poisson yield interpolator over a Delaunay triangulation of anchor
parameters.
"""

import numpy as np
import time
import pandas as pd
from typing import Union
import matplotlib.pyplot as plt
from scipy.spatial import Delaunay

from ambientfisher.utils import barycentric_weights_simplex, \
    inner_product, choose_base_vertex, l2_normalize, \
    intrinsic_gnomonic_from_triangle, getChordDistance, \
    embed_points_on_unit_sphere_from_chord_distances, \
    direct_gnomonic, _extract_xobs

class PoissonAFInterpolator:
    """Delaunay simplex interpolator in the flat square-root Poisson manifold.

    Embeds expected bin yields `nu` via `sqrt(nu)` (which makes the Fisher-Rao
    metric of independent Poisson counts Euclidean), performs barycentric linear
    interpolation inside the enclosing Delaunay simplex, and squares back to
    recover strictly non-negative predicted yields.
    """

    def __init__(self,
                 anchor_alphas: np.ndarray, 
                 anchor_nus: np.ndarray,
                 plot_simplex=False):
        """Initialize the Poisson Ambient Fisher interpolator from anchor yields.

        Parameters
        ----------
        anchor_alphas : np.ndarray
            Parameter coordinates of the anchor points, shape `(M, d)` with `d >= 2`.
        anchor_nus : np.ndarray
            Expected bin yields (or scalar yields) at each anchor point.
        plot_simplex : bool, default=False
            If `True` and `d == 2`, display the Delaunay triangulation with Matplotlib.
        """
        self.anchor_alphas = anchor_alphas
        self.anchor_nus = list(anchor_nus)

        self.ambient_dim = len(anchor_alphas[0]) + 1
        self.sphere_dim = self.ambient_dim - 1

        # Delauney triangulation
        self.triangulation = Delaunay(self.anchor_alphas)
        self.simplices = self.triangulation.simplices
        self.neighbors = self.triangulation.neighbors

        if plot_simplex:
            if self.sphere_dim>2: 
                print(f"Cannot plot simplex in high-dimensional space")
            else:
                plt.triplot(anchor_alphas[:,0], anchor_alphas[:,1], self.simplices)
                plt.plot(anchor_alphas[:,0], anchor_alphas[:,1], 'o')
                plt.xlabel(r"$\alpha_1$")
                plt.ylabel(r"$\alpha_2$")
                plt.show()

        self.sqrtnus = []
        for nu in self.anchor_nus:
            sqrtnu = np.sqrt(nu)
            self.sqrtnus.append(sqrtnu)

        self.sqrtnus = np.array(self.sqrtnus)

    def enclosing_simplex_indices(self, 
                                alpha: np.array):
        """Return the index of the Delaunay simplex containing `alpha`.

        Parameters
        ----------
        alpha : np.ndarray
            Query point in parameter space of shape `(d,)`.

        Returns
        -------
        int
            Index into `self.simplices` for the enclosing simplex.

        Raises
        ------
        Exception
            If `alpha` lies outside the convex hull of `anchor_alphas`.
        """
        simplex_indices = int(self.triangulation.find_simplex(alpha))
        if simplex_indices==-1:
            raise Exception("Needs extrapolation")
        return simplex_indices

    def predict(self, alpha: np.ndarray) -> float:
        """Predict interpolated Poisson expected yield(s) `nu(alpha)`.

        Evaluates the barycentric linear combination of `sqrt(nu)` across the
        vertices of the enclosing simplex and squares the result.

        Parameters
        ----------
        alpha : np.ndarray
            Query point inside the convex hull of `anchor_alphas`.

        Returns
        -------
        np.ndarray or float
            Interpolated non-negative expected yield(s) at `alpha`.
        """
        simplex_indices = self.enclosing_simplex_indices(alpha)

        verts_init = self.simplices[simplex_indices]
        anchors = self.anchor_alphas[verts_init]

        barycentric_weights = barycentric_weights_simplex(alpha, anchors)

        sqrtnu_anchors = self.sqrtnus[verts_init]

        sqrtnu_interpolated = np.dot(barycentric_weights, sqrtnu_anchors)

        nu_interpolated = sqrtnu_interpolated ** 2

        return nu_interpolated

class AmbientFisherInterpolator:
    """Ambient Fisher probability-density interpolator on the unit Hellinger sphere.

    Based on Cranmer, Streets, and Bandyopadhyay, this interpolator embeds
    anchor densities as unit-norm square-root functions `q = sqrt(p)` on the
    Hilbert sphere and interpolates within Delaunay simplices (or 1D intervals)
    using gnomonic projection. Supports both intrinsic Hilbert-space evaluation
    (`predict_intrinsic`) and the original extrinsic Euclidean-sphere embedding
    (`predict_extrinsic`).
    """

    def __init__(self,
                 anchor_alphas: np.ndarray,
                 anchor_pdfs,
                 x_grid: np.ndarray,
                 plot_simplex: bool = False,
                 reference: int | str = "local"):
        """Initialize the Ambient Fisher interpolator from anchor densities.

        Parameters
        ----------
        anchor_alphas : np.ndarray
            Anchor coordinates in parameter space, shape `(M,)` or `(M, d)`.
        anchor_pdfs : Sequence[callable or np.ndarray]
            Anchor probability densities, either callables evaluated on `x_grid`
            or 1D arrays aligned with `x_grid`.
        x_grid : np.ndarray
            1D uniformly spaced observable grid defining the L2 inner product.
        plot_simplex : bool, default=False
            If `True` and parameter space is 2D, plot the Delaunay triangulation.
        reference : {"local", "common"} or int, default="local"
            Strategy for choosing the gnomonic chart reference vertex:
            - `"local"`: legacy per-simplex `choose_base_vertex` selection
              (can produce value discontinuities across shared simplex edges).
            - `"common"`: single shared reference across all simplices, chosen
              to maximize minimum overlap with all anchors (restores C0 continuity).
            - `int`: explicit anchor index used as the shared global reference.
        """
        self.anchor_alphas = np.asarray(anchor_alphas, dtype=float)
        if self.anchor_alphas.ndim == 1:
            self.anchor_alphas = self.anchor_alphas[:, None]
        self.ambient_dim = self.anchor_alphas.shape[1] + 1
        self.sphere_dim = self.ambient_dim - 1

        self.anchor_pdfs = list(anchor_pdfs)
        self.x = np.asarray(x_grid, dtype=float)
        self.reference = reference

        # Delaunay triangulation (for d >= 2)
        if self.sphere_dim >= 2:
            self.triangulation = Delaunay(self.anchor_alphas)
            self.simplices = self.triangulation.simplices
            self.neighbors = self.triangulation.neighbors
        else:
            self.triangulation = None
            order = np.argsort(self.anchor_alphas[:, 0])
            self.simplices = np.column_stack([order[:-1], order[1:]])
            self.neighbors = None

        if plot_simplex:
            if self.sphere_dim != 2:
                print("Cannot plot simplex unless parameter space is 2D")
            else:
                plt.triplot(self.anchor_alphas[:, 0], self.anchor_alphas[:, 1], self.simplices)
                plt.plot(self.anchor_alphas[:, 0], self.anchor_alphas[:, 1], 'o')
                plt.xlabel(r"$\alpha_1$")
                plt.ylabel(r"$\alpha_2$")
                plt.show()

        self.q = []
        for p in self.anchor_pdfs:
            vals = p(self.x) if callable(p) else np.asarray(p, dtype=float)
            q_alpha = np.sqrt(np.maximum(vals, 0.0))
            q_alpha = l2_normalize(q_alpha, self.x)
            self.q.append(q_alpha)

        self.q = np.array(self.q)

        # Precompute global overlap matrix & shared reference if requested
        n_anchors = len(self.q)
        self.gram = np.array(
            [[inner_product(self.q[i], self.q[j], self.x) for j in range(n_anchors)]
             for i in range(n_anchors)],
            dtype=float,
        )
        if reference == "local":
            self.reference_index: int | None = None
        elif reference == "common":
            self.reference_index = choose_base_vertex(self.gram)
        elif isinstance(reference, (int, np.integer)):
            idx = int(reference)
            if not (0 <= idx < n_anchors):
                raise IndexError(f"reference index {idx} out of range [0, {n_anchors}).")
            self.reference_index = idx
        else:
            raise ValueError(
                f"Unknown reference={reference!r}; expected 'local', 'common', or an int index."
            )

    def enclosing_simplex_indices(self,
                                  alpha: np.ndarray) -> int:
        """Locate the index of the simplex (or 1D interval) enclosing `alpha`.

        Parameters
        ----------
        alpha : np.ndarray or float
            Query coordinate(s) in parameter space.

        Returns
        -------
        int
            Simplex index in `self.simplices`, or `-1` if `alpha` lies outside
            the convex hull of the anchors.
        """
        alpha_arr = np.atleast_1d(np.asarray(alpha, dtype=float))
        if self.triangulation is not None:
            return int(self.triangulation.find_simplex(alpha_arr))
        # 1D interval lookup
        a = float(alpha_arr[0])
        for idx, (i0, i1) in enumerate(self.simplices):
            lo, hi = self.anchor_alphas[i0, 0], self.anchor_alphas[i1, 0]
            if lo <= a <= hi:
                return idx
        return -1

    def predict_intrinsic(self, alpha: np.ndarray, xobs=None):
        """Predict the interpolated density at `alpha` intrinsically in Hilbert space.

        Uses `direct_gnomonic` when a shared reference (`"common"` or explicit
        index) is configured, or `intrinsic_gnomonic_from_triangle` with a
        per-simplex base vertex when `reference="local"`. No finite-dimensional
        Euclidean embedding step is required.

        Parameters
        ----------
        alpha : np.ndarray or float
            Query point in parameter space.
        xobs : float or array_like, optional
            Optional subset of coordinates in `self.x` at which to extract the density.

        Returns
        -------
        np.ndarray or None
            Interpolated density on `self.x` (or at `xobs`), or `None` if `alpha`
            is outside the convex hull of the anchors.
        """
        simplex_indices = self.enclosing_simplex_indices(alpha)

        if simplex_indices == -1:
            return None

        verts_init = self.simplices[simplex_indices]
        anchors = self.anchor_alphas[verts_init]
        alpha_arr = np.atleast_1d(np.asarray(alpha, dtype=float))

        barycentric_weights_init = barycentric_weights_simplex(alpha_arr, anchors)
        simplex_qs = self.q[verts_init]

        if self.reference_index is not None:
            return direct_gnomonic(
                simplex_qs,
                barycentric_weights_init,
                reference=self.q[self.reference_index],
                xarray=self.x,
                xobs=xobs,
            )

        inner_product_matrix = self.gram[np.ix_(verts_init, verts_init)]
        base_vertex = choose_base_vertex(inner_product_matrix)

        simplex_qs_reordered = np.concatenate((simplex_qs[base_vertex:base_vertex+1],
                                               simplex_qs[:base_vertex],
                                               simplex_qs[base_vertex+1:]))

        barycentric_weights = np.concatenate((barycentric_weights_init[base_vertex:base_vertex+1],
                                              barycentric_weights_init[:base_vertex],
                                              barycentric_weights_init[base_vertex+1:]))

        pdf_alpha = intrinsic_gnomonic_from_triangle(simplex_qs_reordered,
                                                     self.x,
                                                     barycentric_weights,
                                                     xobs=xobs)

        return pdf_alpha

    def predict_extrinsic(self, alpha: np.ndarray, xobs = None):
        """Predict the interpolated density at `alpha` using the extrinsic AF embedding.

        Implements the original Ambient Fisher procedure: computes pairwise
        Hilbert-space chord distances for the enclosing simplex, embeds the
        vertices onto a finite-dimensional unit sphere, interpolates in the
        south-pole gnomonic plane, and lifts the direction back to the Hilbert
        sphere via the exponential map.

        Parameters
        ----------
        alpha : np.ndarray
            Query point in parameter space.
        xobs : float or array_like, optional
            Optional subset of coordinates in `self.x` at which to extract the density.

        Returns
        -------
        np.ndarray or None
            Interpolated density on `self.x` (or at `xobs`), or `None` if `alpha`
            is outside the convex hull of the anchors.
        """
        simplex_indices = self.enclosing_simplex_indices(alpha)

        if simplex_indices==-1:
            return None
        
        verts_init      = self.simplices[simplex_indices]
        anchors         = self.anchor_alphas[verts_init]

        simplex_qs = self.q[verts_init]

        inner_product_matrix=[]
        for f1 in simplex_qs:
            inner_product_arr = []
            for f2 in simplex_qs:
                inner_product_arr.append(inner_product(f1, f2, self.x))
            inner_product_matrix.append(inner_product_arr)
        inner_product_matrix=np.array(inner_product_matrix)

        # choose base vertex for stability, then reorder (base first)
        base_vertex = choose_base_vertex(inner_product_matrix)

        simplex_qs_reordered = np.concatenate((simplex_qs[base_vertex:base_vertex+1], 
                                                simplex_qs[:base_vertex], 
                                                simplex_qs[base_vertex+1:]))


        # Step 1: chord distances in Hilbert space
        chordDistMatrix=[]
        for f1 in simplex_qs_reordered:
            chord_distance_arr = []
            for f2 in simplex_qs_reordered:
                chord_distance_arr.append(getChordDistance(f1, f2, self.x))
            chordDistMatrix.append(chord_distance_arr)
        chordDistMatrix=np.array(chordDistMatrix)

        # Step 2: Euclidean embedding of the N points onto S^N-1 sphere 
        sphere_embedded_pts = embed_points_on_unit_sphere_from_chord_distances(chordDistMatrix) 

        # Step 3: gnomonic projection to plane z = -1 (south tangent plane) 
        z = sphere_embedded_pts[:, -1]
        gnomonic_projection = (-sphere_embedded_pts / z[:, None])     # scale so last coord is -1
        gnomonic_projection_vertices = gnomonic_projection[:, :self.sphere_dim].copy()

        # baryCoords_ = self.triangulation.transform[simplex_indices, :self.sphere_dim].dot(np.transpose(alpha - self.triangulation.transform[simplex_indices, self.sphere_dim]))
        # baryCoords = np.concatenate([baryCoords_, [1.0 - baryCoords_.sum()]])

        baryCoords = barycentric_weights_simplex(alpha, anchors)

        baryCoords_reordered = np.concatenate((baryCoords[base_vertex:base_vertex+1], 
                                                baryCoords[:base_vertex], 
                                                baryCoords[base_vertex+1:]))

        gnomonicTarget = np.zeros(self.sphere_dim)
        for i in range(self.ambient_dim):
            gnomonicTarget      += baryCoords_reordered[i] * gnomonic_projection_vertices[i]

        t                       = np.arctan(np.linalg.norm(gnomonicTarget))

        # Get tangents on the Hilbert plane
        tangents_to_vertices_on_plane = []
        for i in range(1, self.ambient_dim):
            ci = inner_product(simplex_qs_reordered[0], simplex_qs_reordered[i], self.x)
            if not callable(simplex_qs_reordered[0]):
                tangents_to_vertices_on_plane.append(simplex_qs_reordered[i] - ci * simplex_qs_reordered[0])
            else:
                tangents_to_vertices_on_plane.append(simplex_qs_reordered[i](self.x) - ci * simplex_qs_reordered[0](self.x))

        # Step 4: Find the tangent direction in Hilbert space plane
        u = []
        for i in range(self.ambient_dim-1):
            u.append(l2_normalize(tangents_to_vertices_on_plane[i], self.x))
        
        normedVertices          = gnomonic_projection_vertices.copy()
        for i in range(1, normedVertices.shape[0]):
            normedVertices[i] /= np.linalg.norm(normedVertices[i])

        # # This Delaunay business seems to break the ordering from original Barycentric coords calculation
        # normedSimplex           = Delaunay(normedVertices)
        # normedBaryCoords_       = normedSimplex.transform[0, :self.sphere_dim].dot(np.transpose(gnomonicTarget - normedSimplex.transform[0, self.sphere_dim]))
        # normedBaryCoords        = np.concatenate([normedBaryCoords_, [1.0 - normedBaryCoords_.sum()]])
        normedBaryCoords = barycentric_weights_simplex(gnomonicTarget, normedVertices)

        tangent_dir_target = np.zeros_like(simplex_qs_reordered[0])
        for i in range(self.sphere_dim):
            tangent_dir_target += u[i] * normedBaryCoords[i+1]

        tangent_dir_target = l2_normalize(tangent_dir_target, self.x)

        # Step 5: exp map on Hilbert sphere
        q_alpha         = l2_normalize(np.cos(t) * simplex_qs_reordered[0] + np.sin(t) * tangent_dir_target, self.x)
        pdf_alpha       = q_alpha ** 2

        if xobs is not None:
            pdf_alpha = _extract_xobs(pdf_alpha, self.x, xobs)

        return pdf_alpha