"""Ground-truth physical testbeds spanning six distinct HEP interpolation regimes.

Defines the `Testbed` dataclass and constructors for pure multiplicative yield
scaling, vertical shape reweighting, horizontal peak translations across
`Delta / sigma`, asymmetric broadening with empty tails, and 2D/5D multi-parameter
independent and interacting star/LHS meshes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class Testbed:
    """Known ground-truth physical family paired with anchor points and held-out query splits.

    Attributes
    ----------
    name : str
        Unique identifier used in benchmark tables and figures.
    regime : str
        Physical regime label (e.g. `"vertical_reweight"`, `"horizontal_shift"`).
    n_params : int
        Number of nuisance parameters `K`.
    bin_edges : np.ndarray
        Strictly increasing 1D bin edges of shape `(B + 1,)`.
    truth_fn : Callable[[np.ndarray], np.ndarray]
        Ground-truth expected bin-yield generator mapping `alpha` of shape `(K,)`
        to expected yields of shape `(B,)`.
    anchor_alphas : np.ndarray
        Anchor coordinates of shape `(M, K)`.
    query_splits : dict[str, np.ndarray]
        Mapping from split name (`"interior"`, `"corner"`, `"extrapolation"`) to
        query coordinates of shape `(N_q, K)`.
    has_star_anchors : bool, default=True
        Whether `anchor_alphas` includes the nominal `0` and on-axis `+/- e_k` star anchors.
    meta : dict
        Optional regime metadata dictionary.
    """

    name: str
    regime: str
    n_params: int
    bin_edges: np.ndarray
    truth_fn: Callable[[np.ndarray], np.ndarray]  # alpha (K,) -> expected bin yields (B,)
    anchor_alphas: np.ndarray  # (M, K)
    query_splits: dict[str, np.ndarray]  # split_name -> (N_q, K)
    has_star_anchors: bool = True
    meta: dict = field(default_factory=dict)

    def anchor_templates(self, n_mc: int | None = None, seed: int = 0) -> np.ndarray:
        """Evaluate exact (or finite-MC Poisson-sampled) anchor bin templates of shape `(M, B)`.

        When `n_mc` is provided, draws Poisson counts corresponding to `n_mc`
        simulated Monte Carlo events per anchor and rescales back to the anchor's
        expected total yield.
        """
        exact = np.array([self.truth_fn(a) for a in self.anchor_alphas], dtype=float)
        if n_mc is None:
            return exact
        rng = np.random.default_rng(seed)
        noisy = np.empty_like(exact)
        for i in range(exact.shape[0]):
            total_y = float(np.sum(exact[i]))
            probs = np.maximum(exact[i], 0.0) / total_y
            counts = rng.poisson(n_mc * probs)
            # Keep total normalization realistic (Poisson on total MC events scaled back)
            noisy[i] = (counts / float(n_mc)) * total_y
        return noisy

    def query_truth(self, split: str) -> np.ndarray:
        """Evaluate exact ground-truth expected bin yields for every query in `split`."""
        return np.array([self.truth_fn(a) for a in self.query_splits[split]], dtype=float)


def _star_anchors(k: int) -> np.ndarray:
    """Construct the `2 * k + 1` star anchor mesh `{0} U {+e_j, -e_j}` in `R^k`."""
    pts = [np.zeros(k)]
    for j in range(k):
        e = np.zeros(k)
        e[j] = 1.0
        pts.append(+e)
        pts.append(-e)
    return np.array(pts, dtype=float)


def _lhs_2d_with_star(seed: int = 42) -> np.ndarray:
    """Build a 15-point 2D anchor mesh combining the 5 star anchors, 4 `(+/-1, +/-1)` corners, and 6 LHS interior points."""
    star = _star_anchors(2)
    corners = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
    rng = np.random.default_rng(seed)
    n_lhs = 6
    grid = (np.arange(n_lhs) + rng.uniform(0.15, 0.85, size=n_lhs)) / n_lhs
    x1 = -0.85 + 1.7 * grid
    x2 = -0.85 + 1.7 * rng.permutation(grid)
    lhs = np.column_stack([x1, x2])
    return np.vstack([star, corners, lhs])


# ---------------------------------------------------------------------------
# Regime 1: Pure multiplicative normalization / yield scaling (1D sanity check)
# ---------------------------------------------------------------------------


def make_pure_yield() -> Testbed:
    bin_edges = np.linspace(0.0, 20.0, 21)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    base = 40.0 * np.exp(-0.5 * ((centers - 9.0) / 2.5) ** 2) + 12.0 * np.exp(-0.14 * centers)

    def truth(a: np.ndarray) -> np.ndarray:
        t = float(a[0])
        return base * np.exp(0.25 * t)

    return Testbed(
        name="01_pure_yield",
        regime="pure_yield",
        n_params=1,
        bin_edges=bin_edges,
        truth_fn=truth,
        anchor_alphas=np.array([[0.0], [1.0], [-1.0]]),
        query_splits={
            "interior": np.linspace(-0.9, 0.9, 19)[:, None],
            "extrapolation": np.concatenate([np.linspace(-2.5, -1.2, 8), np.linspace(1.2, 2.5, 8)])[:, None],
        },
    )


# ---------------------------------------------------------------------------
# Regime 2: Vertical shape reweighting (mixture + spectral tilt + yield)
# ---------------------------------------------------------------------------


def make_vertical_reweight() -> Testbed:
    bin_edges = np.linspace(0.0, 25.0, 26)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    u = (centers - 12.5) / 12.5  # [-1, 1]
    comp_a = np.exp(-0.18 * centers)
    comp_a /= np.sum(comp_a)
    comp_b = np.exp(-0.5 * ((centers - 14.0) / 3.2) ** 2)
    comp_b /= np.sum(comp_b)

    def truth(a: np.ndarray) -> np.ndarray:
        t = float(a[0])
        # Smooth logistic mixture fraction + exponential spectral tilt + log-linear yield
        w_b = 1.0 / (1.0 + np.exp(-(0.35 * t)))  # 0.5 at t=0, ~0.59 at +1, ~0.41 at -1
        raw = ((1.0 - w_b) * comp_a + w_b * comp_b) * np.exp(0.32 * t * u)
        shape = raw / np.sum(raw)
        total_yield = 500.0 * np.exp(0.12 * t)
        return total_yield * shape

    return Testbed(
        name="02_vertical_reweight",
        regime="vertical_reweight",
        n_params=1,
        bin_edges=bin_edges,
        truth_fn=truth,
        anchor_alphas=np.array([[0.0], [1.0], [-1.0]]),
        query_splits={
            "interior": np.linspace(-0.9, 0.9, 19)[:, None],
            "extrapolation": np.concatenate([np.linspace(-2.5, -1.2, 8), np.linspace(1.2, 2.5, 8)])[:, None],
        },
    )


# ---------------------------------------------------------------------------
# Regime 3: Horizontal peak translation sweep (Delta / sigma in {0.25, 0.75, 1.5, 3.0})
# ---------------------------------------------------------------------------


def make_horizontal_shift(delta_over_sigma: float) -> Testbed:
    bin_edges = np.linspace(-10.0, 10.0, 41)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bw = float(bin_edges[1] - bin_edges[0])
    sigma = 1.2
    delta = delta_over_sigma * sigma

    def truth(a: np.ndarray) -> np.ndarray:
        t = float(a[0])
        mu = delta * t
        # Gaussian peak + tiny smooth background floor so tail logs remain well-defined
        peak = np.exp(-0.5 * ((centers - mu) / sigma) ** 2)
        peak = peak / max(float(np.sum(peak)), 1e-15)
        bg = np.full_like(centers, 1.0 / len(centers))
        shape = 0.96 * peak + 0.04 * bg
        return 400.0 * shape

    return Testbed(
        name=f"03_horizontal_shift_{delta_over_sigma:.2f}",
        regime="horizontal_shift",
        n_params=1,
        bin_edges=bin_edges,
        truth_fn=truth,
        anchor_alphas=np.array([[0.0], [1.0], [-1.0]]),
        query_splits={
            "interior": np.linspace(-0.9, 0.9, 19)[:, None],
            "extrapolation": np.concatenate([np.linspace(-2.0, -1.2, 6), np.linspace(1.2, 2.0, 6)])[:, None],
        },
        meta={"delta_over_sigma": delta_over_sigma, "sigma": sigma, "bin_width": bw},
    )


# ---------------------------------------------------------------------------
# Regime 4: Asymmetric broadening + near-zero/empty tail bins
# ---------------------------------------------------------------------------


def make_asymmetric_broadening_tails() -> Testbed:
    bin_edges = np.linspace(0.0, 25.0, 26)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    def truth(a: np.ndarray) -> np.ndarray:
        t = float(a[0])
        # Asymmetric width growth (faster for +t than -t) and mild mean shift, sharp Gaussian tail
        width = 2.0 * np.exp(0.28 * t + 0.06 * t * t / (1.0 + 0.3 * abs(t)))
        mean = 11.0 + 0.75 * t + 0.15 * max(t, 0.0) ** 2 / (1.0 + abs(t))
        raw = np.exp(-0.5 * ((centers - mean) / width) ** 2)
        # Zero out far-tail bins below 1e-7 to stress-test empty-bin handling
        raw = np.where(raw < 1e-7, 0.0, raw)
        shape = raw / np.sum(raw)
        total = 450.0 * np.exp(0.15 * t + 0.03 * (t * t))
        return total * shape

    return Testbed(
        name="04_asymmetric_broadening_tails",
        regime="asymmetric_broadening",
        n_params=1,
        bin_edges=bin_edges,
        truth_fn=truth,
        anchor_alphas=np.array([[0.0], [1.0], [-1.0]]),
        query_splits={
            "interior": np.linspace(-0.9, 0.9, 19)[:, None],
            "extrapolation": np.concatenate([np.linspace(-2.5, -1.2, 8), np.linspace(1.2, 2.5, 8)])[:, None],
        },
    )


# ---------------------------------------------------------------------------
# Regime 5: Multi-parameter independent vs interacting (2D star vs LHS, + 5D star)
# ---------------------------------------------------------------------------


def _make_2d_family(interacting: bool) -> Callable[[np.ndarray], np.ndarray]:
    bin_edges = np.linspace(0.0, 25.0, 26)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    u = (centers - 12.5) / 12.5
    comp1 = np.exp(-0.15 * centers)
    comp1 /= np.sum(comp1)
    comp2 = np.exp(-0.5 * ((centers - 13.0) / 3.0) ** 2)
    comp2 /= np.sum(comp2)
    bump_int = np.exp(-0.5 * ((centers - 7.5) / 2.2) ** 2)
    bump_int /= np.sum(bump_int)

    def truth(a: np.ndarray) -> np.ndarray:
        t1, t2 = float(a[0]), float(a[1])
        # Sys 1: exponential spectral tilt; Sys 2: peak-to-continuum ratio + slight broadening
        w2 = 1.0 / (1.0 + np.exp(-0.45 * t2))
        base_shape = (1.0 - w2) * comp1 + w2 * comp2
        tilt = np.exp(0.35 * t1 * u)
        raw = base_shape * tilt
        if interacting:
            # Genuine non-additive cross-interaction: activates off-axis (t1 * t2 != 0)
            cross = t1 * t2
            raw = raw * np.exp(0.28 * cross * (u * u - 0.33)) + 0.14 * max(cross, 0.0) * bump_int
        shape = raw / np.sum(raw)
        yield_log = 0.10 * t1 - 0.08 * t2 + (0.07 * t1 * t2 if interacting else 0.0)
        return (500.0 * np.exp(yield_log)) * shape

    return truth


def make_multi_2d(interacting: bool, mesh: str = "star") -> Testbed:
    bin_edges = np.linspace(0.0, 25.0, 26)
    truth = _make_2d_family(interacting=interacting)
    anchors = _star_anchors(2) if mesh == "star" else _lhs_2d_with_star(seed=42)

    # Interior inside diamond |t1| + |t2| <= 0.9
    interior = np.array([
        [0.4, 0.0], [-0.4, 0.0], [0.0, 0.4], [0.0, -0.4],
        [0.35, 0.35], [0.35, -0.35], [-0.35, 0.35], [-0.35, -0.35],
        [0.6, 0.2], [-0.2, 0.6], [0.2, -0.6], [-0.6, -0.2],
    ])
    # Off-axis corners inside [-1, 1]^2 but outside the star diamond |t1|+|t2| > 1
    corners = np.array([
        [0.8, 0.8], [0.8, -0.8], [-0.8, 0.8], [-0.8, -0.8],
        [0.9, 0.5], [0.5, 0.9], [-0.9, 0.5], [-0.5, -0.9],
    ])
    # Extrapolation outside [-1, 1]^2
    extrap = np.array([
        [1.5, 0.0], [-1.5, 0.0], [0.0, 1.5], [0.0, -1.5],
        [1.4, 1.4], [1.4, -1.4], [-1.4, 1.4], [-1.4, -1.4],
        [2.0, 0.5], [-2.0, -0.5],
    ])
    tag = "interacting" if interacting else "independent"
    return Testbed(
        name=f"05_multi2d_{tag}_{mesh}",
        regime=f"multi2d_{tag}_{mesh}",
        n_params=2,
        bin_edges=bin_edges,
        truth_fn=truth,
        anchor_alphas=anchors,
        query_splits={"interior": interior, "corner": corners, "extrapolation": extrap},
        has_star_anchors=True,
        meta={"interacting": interacting, "mesh": mesh},
    )


def make_multi_5d_star() -> Testbed:
    """Build a `K = 5` independent vertical shape + yield testbed on a star mesh (11 anchors).

    Uses 5 smooth spectral basis distortions with independent log-linear yield
    scalings, split into interior (`L1 <= 0.9`), off-axis corner (`{+/-0.65}^5`),
    and extrapolation (`L2 = 2.0`) query sets.
    """
    bin_edges = np.linspace(0.0, 25.0, 26)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    u = (centers - 12.5) / 12.5  # [-1, 1]
    # 5 orthogonal-ish Legendre/Fourier spectral distortion basis modes
    modes = np.stack([
        u,
        1.5 * u ** 2 - 0.5,
        np.sin(np.pi * u),
        np.cos(np.pi * u),
        np.exp(-0.5 * ((centers - 16.0) / 2.5) ** 2) - 0.2,
    ], axis=0)
    scales = np.array([0.22, 0.18, 0.16, 0.15, 0.25])
    yield_coeffs = np.array([0.08, -0.05, 0.06, 0.04, -0.07])
    base = 35.0 * np.exp(-0.5 * ((centers - 11.0) / 3.5) ** 2) + 12.0 * np.exp(-0.12 * centers)
    base /= np.sum(base)

    def truth(a: np.ndarray) -> np.ndarray:
        t = np.asarray(a, dtype=float)
        log_mod = np.sum((scales * t)[:, None] * modes, axis=0)
        raw = base * np.exp(log_mod)
        shape = raw / np.sum(raw)
        y_tot = 600.0 * np.exp(float(np.dot(yield_coeffs, t)))
        return y_tot * shape

    rng = np.random.default_rng(123)
    # Interior: inside L1 ball sum(|t|) <= 0.9
    raw_int = rng.normal(size=(20, 5))
    raw_int /= np.sum(np.abs(raw_int), axis=1, keepdims=True)
    interior = raw_int * rng.uniform(0.3, 0.9, size=(20, 1))
    # Corners: inside [-0.8, 0.8]^5 with L1 > 1.5
    corners = rng.choice([-0.65, 0.65], size=(20, 5))
    # Extrapolation: norm ~ 2.0
    extrap = rng.normal(size=(20, 5))
    extrap = 2.0 * extrap / np.linalg.norm(extrap, axis=1, keepdims=True)

    return Testbed(
        name="05_multi5d_star",
        regime="multi5d_star",
        n_params=5,
        bin_edges=bin_edges,
        truth_fn=truth,
        anchor_alphas=_star_anchors(5),
        query_splits={"interior": interior, "corner": corners, "extrapolation": extrap},
        has_star_anchors=True,
    )
