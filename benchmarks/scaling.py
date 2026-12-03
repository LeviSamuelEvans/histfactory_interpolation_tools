"""Scaling and JAX autodiff latency benchmarks across bin counts `B` and parameter counts `K`.

Measures construction (fit) time, batched evaluation time, and post-JIT
`jax.grad` / `jax.hessian` latencies for `GeodesicMorpher`, `TangentGPInterpolator`
(`O(r)` latent GPs), `LogGPInterpolator` (`O(B)` bin-wise GPs), and `evermore`
HistFactory morphing.
"""

from __future__ import annotations

import time

import evermore as evm
import jax
import jax.numpy as jnp
import numpy as np

import ambientfisher as af
from benchmarks.baselines import EvermoreHistFactoryMorpher


def _make_synthetic_star(n_bins: int, n_params: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, n_bins)
    nom = 40.0 * np.exp(-0.5 * ((x - 0.45) / 0.16) ** 2) + 8.0 * np.exp(-1.5 * x)
    alphas = [np.zeros(n_params)]
    templates = [nom]
    ups, downs = [], []
    for k in range(n_params):
        e = np.zeros(n_params)
        e[k] = 1.0
        mode = np.sin((k + 1) * np.pi * x) + 0.25 * rng.normal(size=n_bins)
        up = nom * np.exp(0.18 * mode)
        down = nom * np.exp(-0.16 * mode)
        ups.append(up)
        downs.append(down)
        alphas.append(+e)
        templates.append(up)
        alphas.append(-e)
        templates.append(down)
    return np.array(alphas, dtype=float), np.array(templates, dtype=float), nom, ups, downs


def _time_fn(fn, repeats: int = 3) -> float:
    """Measure the median wall-clock execution time of zero-argument callable `fn` in milliseconds."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(times))


def run_scaling_benchmark(
    bin_counts: tuple[int, ...] = (10, 50, 200, 1000),
    param_counts: tuple[int, ...] = (1, 2, 5, 10),
    n_eval_queries: int = 20,
) -> dict:
    """Benchmark fit time, query evaluation time, and post-JIT `grad`/`hessian` latency.

    Runs three sweeps:
    1. Bin-count sweep over `bin_counts` at fixed `K = 2` (star mesh with 5 anchors).
    2. Parameter-count sweep over `param_counts` at fixed `B = 50`.
    3. Post-JIT `jax.grad` and `jax.hessian` latency of a binned Poisson NLL
       comparing `geodesic_morph_multi_jax` against `evermore`.

    Returns a dictionary containing `n_eval_queries`, `by_bins`, `by_params`,
    and `autodiff` timing tables.
    """
    rng = np.random.default_rng(11)
    by_bins: list[dict] = []
    by_params: list[dict] = []
    autodiff_rows: list[dict] = []

    # 1. Sweep over number of bins B (fixed K=2 star -> 5 anchors)
    k_fixed = 2
    q_2d = rng.uniform(-1.5, 1.5, size=(n_eval_queries, k_fixed))
    for n_bins in bin_counts:
        alphas, templates, nom, ups, downs = _make_synthetic_star(n_bins, k_fixed)
        systs = [af.Systematic(up=u, down=d) for u, d in zip(ups, downs)]

        # GeodesicMorpher (NumPy)
        t_fit_geo = _time_fn(lambda: af.GeodesicMorpher(nom, systematics=systs, blend="c2"))
        m_geo = af.GeodesicMorpher(nom, systematics=systs, blend="c2")
        t_eval_geo = _time_fn(lambda: [m_geo.predict(row) for row in q_2d])

        # Evermore (JAX)
        m_evm = EvermoreHistFactoryMorpher(nom, ups, downs)
        _ = m_evm.predict(q_2d)  # warm up JIT
        t_eval_evm = _time_fn(lambda: m_evm.predict(q_2d))

        # TangentGP (O(r) GPs, independent of B!)
        t_fit_tgp = _time_fn(lambda: af.TangentGPInterpolator(alphas, list(templates), kernel="rbf", mean="linear"))
        m_tgp = af.TangentGPInterpolator(alphas, list(templates), kernel="rbf", mean="linear")
        _ = m_tgp.predict(q_2d, return_std=True)
        t_eval_tgp = _time_fn(lambda: m_tgp.predict(q_2d, return_std=True))

        # Bin-wise LogGP (O(B) GPs) — skip B=1000 only if too slow, otherwise time cleanly
        if n_bins <= 200:
            t_fit_lgp = _time_fn(lambda: af.LogGPInterpolator(alphas, templates, kernel="rbf"), repeats=1)
            m_lgp = af.LogGPInterpolator(alphas, templates, kernel="rbf")
            _ = m_lgp.predict(q_2d, return_std=True)
            t_eval_lgp = _time_fn(lambda: m_lgp.predict(q_2d, return_std=True), repeats=2)
        else:
            # Extrapolate/measure 1 repeat cleanly for B=1000? Let's time 1 repeat of 100 bins and report measured vs note
            # Actually let's measure B=1000 directly only if fast; 200 bins takes ~0.5s, so 1000 takes ~2.5s — totally fine!
            t_fit_lgp = _time_fn(lambda: af.LogGPInterpolator(alphas, templates, kernel="rbf"), repeats=1)
            m_lgp = af.LogGPInterpolator(alphas, templates, kernel="rbf")
            t_eval_lgp = _time_fn(lambda: m_lgp.predict(q_2d, return_std=True), repeats=1)

        by_bins.append({
            "n_bins": n_bins,
            "n_params": k_fixed,
            "tgp_rank": m_tgp.rank,
            "geodesic_fit_ms": t_fit_geo,
            "geodesic_eval_ms": t_eval_geo,
            "evermore_eval_ms": t_eval_evm,
            "tangent_gp_fit_ms": t_fit_tgp,
            "tangent_gp_eval_ms": t_eval_tgp,
            "log_gp_fit_ms": t_fit_lgp,
            "log_gp_eval_ms": t_eval_lgp,
        })

    # 2. Sweep over number of systematics K (fixed B=50)
    b_fixed = 50
    for k in param_counts:
        alphas, templates, nom, ups, downs = _make_synthetic_star(b_fixed, k)
        systs = [af.Systematic(up=u, down=d) for u, d in zip(ups, downs)]
        q_kd = rng.uniform(-1.5, 1.5, size=(n_eval_queries, k))

        t_fit_geo = _time_fn(lambda: af.GeodesicMorpher(nom, systematics=systs, blend="c2"))
        m_geo = af.GeodesicMorpher(nom, systematics=systs, blend="c2")
        t_eval_geo = _time_fn(lambda: [m_geo.predict(row) for row in q_kd])

        m_evm = EvermoreHistFactoryMorpher(nom, ups, downs)
        _ = m_evm.predict(q_kd)
        t_eval_evm = _time_fn(lambda: m_evm.predict(q_kd))

        t_fit_tgp = _time_fn(lambda: af.TangentGPInterpolator(alphas, list(templates), kernel="additive_rbf", mean="linear"), repeats=2)
        m_tgp = af.TangentGPInterpolator(alphas, list(templates), kernel="additive_rbf", mean="linear")
        _ = m_tgp.predict(q_kd, return_std=True)
        t_eval_tgp = _time_fn(lambda: m_tgp.predict(q_kd, return_std=True), repeats=2)

        t_fit_lgp = _time_fn(lambda: af.LogGPInterpolator(alphas, templates, kernel="additive_rbf"), repeats=1)
        m_lgp = af.LogGPInterpolator(alphas, templates, kernel="additive_rbf")
        _ = m_lgp.predict(q_kd, return_std=True)
        t_eval_lgp = _time_fn(lambda: m_lgp.predict(q_kd, return_std=True), repeats=2)

        by_params.append({
            "n_bins": b_fixed,
            "n_params": k,
            "tgp_rank": m_tgp.rank,
            "geodesic_fit_ms": t_fit_geo,
            "geodesic_eval_ms": t_eval_geo,
            "evermore_eval_ms": t_eval_evm,
            "tangent_gp_fit_ms": t_fit_tgp,
            "tangent_gp_eval_ms": t_eval_tgp,
            "log_gp_fit_ms": t_fit_lgp,
            "log_gp_eval_ms": t_eval_lgp,
        })

        # 3. JAX autodiff (jit + grad + hessian) latency for scalar Poisson NLL
        nom_j = jnp.asarray(nom, dtype=jnp.float64)
        ups_j = jnp.asarray(ups, dtype=jnp.float64)
        downs_j = jnp.asarray(downs, dtype=jnp.float64)
        obs_j = nom_j
        a0 = jnp.full((k,), 0.35, dtype=jnp.float64)

        def _nll_geo(a_vec):
            pred = af.geodesic_morph_multi_jax(nom_j, ups_j, downs_j, a_vec, blend="c2", yield_mode="c2_exp")
            lam = jnp.maximum(pred, 1e-12)
            return 2.0 * jnp.sum(lam - obs_j * jnp.log(lam)) + jnp.sum(a_vec ** 2)

        def _nll_evm(a_vec):
            mod = None
            for idx in range(k):
                p = evm.NormalParameter(value=a_vec[idx])
                mk = p.morphing(up_template=ups_j[idx], down_template=downs_j[idx])
                mod = mk if mod is None else (mod @ mk)
            lam = jnp.maximum(mod(nom_j), 1e-12)
            return 2.0 * jnp.sum(lam - obs_j * jnp.log(lam)) + jnp.sum(a_vec ** 2)

        g_geo = jax.jit(jax.grad(_nll_geo))
        h_geo = jax.jit(jax.hessian(_nll_geo))
        g_evm = jax.jit(jax.grad(_nll_evm))
        h_evm = jax.jit(jax.hessian(_nll_evm))

        # Warmup JIT compilation
        g_geo(a0).block_until_ready()
        h_geo(a0).block_until_ready()
        g_evm(a0).block_until_ready()
        h_evm(a0).block_until_ready()

        t_g_geo = _time_fn(lambda: g_geo(a0).block_until_ready(), repeats=10)
        t_h_geo = _time_fn(lambda: h_geo(a0).block_until_ready(), repeats=10)
        t_g_evm = _time_fn(lambda: g_evm(a0).block_until_ready(), repeats=10)
        t_h_evm = _time_fn(lambda: h_evm(a0).block_until_ready(), repeats=10)

        autodiff_rows.append({
            "n_bins": b_fixed,
            "n_params": k,
            "geo_grad_ms": t_g_geo,
            "geo_hess_ms": t_h_geo,
            "evm_grad_ms": t_g_evm,
            "evm_hess_ms": t_h_evm,
        })

    return {
        "n_eval_queries": n_eval_queries,
        "by_bins": by_bins,
        "by_params": by_params,
        "autodiff": autodiff_rows,
    }
