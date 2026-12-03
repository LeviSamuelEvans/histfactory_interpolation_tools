"""Downstream HEP signal + background profile likelihood inference benchmark.

Compares morphing methods on two binned Poisson + Gaussian-constraint toy analyses:
1. Vertical shape systematic (mixture + spectral tilt + yield).
2. Horizontal peak-shift systematic (`Delta / sigma = 0.8`).

Evaluates:
- Asimov (`theta_true = 0.0`) and pulled Asimov (`theta_true in {+1.0, +2.0}`) scans.
- Poisson pseudo-experiment ensembles at `theta_true = 0.0` and `theta_true = +1.8`.
- POI bias (`mu_hat - mu_true`) and POI pull `(mu_hat - mu_true) / sigma_mu`.
- Nuisance bias (`theta_hat - theta_true`) and constraint distortion `sigma_th / sigma_th_true`.
- Profile likelihood curve error `sup_theta |-2 * dlnL - (-2 * dlnL_true)|`.
- Optimizer convergence rate and positive-definite Hessian rate.
"""

from __future__ import annotations

from typing import Callable

import evermore as evm
import jax
import jax.numpy as jnp
import numpy as np
from iminuit import Minuit

import ambientfisher as af
from benchmarks.baselines import Wasserstein1DMorpher


def _make_vertical_sb_model():
    bin_edges = np.linspace(0.0, 20.0, 21)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    u = (centers - 10.0) / 10.0
    sig_nom = 22.0 * np.exp(-0.5 * ((centers - 12.0) / 1.9) ** 2)

    comp_a = np.exp(-0.19 * centers)
    comp_a /= np.sum(comp_a)
    comp_b = np.exp(-0.5 * ((centers - 11.0) / 3.5) ** 2)
    comp_b /= np.sum(comp_b)

    def bkg_true(theta: float) -> np.ndarray:
        w = 1.0 / (1.0 + np.exp(-0.4 * theta))
        raw = ((1.0 - w) * comp_a + w * comp_b) * np.exp(0.38 * theta * u)
        shape = raw / np.sum(raw)
        return (420.0 * np.exp(0.10 * theta)) * shape

    return bin_edges, sig_nom, bkg_true


def _make_horizontal_sb_model():
    bin_edges = np.linspace(0.0, 20.0, 21)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    sig_nom = 20.0 * np.exp(-0.5 * ((centers - 12.5) / 1.8) ** 2)

    def bkg_true(theta: float) -> np.ndarray:
        # Peak shifts by 0.8 * width per sigma (width = 2.0 -> delta = 1.6)
        mu = 7.5 + 1.6 * theta
        peak = np.exp(-0.5 * ((centers - mu) / 2.0) ** 2)
        peak /= np.sum(peak)
        bg = np.exp(-0.14 * centers)
        bg /= np.sum(bg)
        shape = 0.82 * peak + 0.18 * bg
        return (420.0 * np.exp(0.08 * theta)) * shape

    return bin_edges, sig_nom, bkg_true


def _nll_np(obs: np.ndarray, expected: np.ndarray, theta: float, floor: float = 1e-6) -> float:
    lam = np.maximum(expected, floor)
    # 2 * Poisson NLL (shifted by data-only constant) + theta^2 Gaussian constraint
    pois = 2.0 * float(np.sum(lam - obs * np.log(lam)))
    return pois + float(theta * theta)


def _fit_2d_np(
    obs: np.ndarray,
    sig_nom: np.ndarray,
    bkg_fn: Callable[[float], np.ndarray],
    x0: tuple[float, float] = (1.0, 0.0),
) -> dict:
    """Minimize `2 * NLL(mu, theta)` via `iminuit` MIGRAD and compute the HESSE covariance.

    Returns best-fit estimates (`mu_hat`, `theta_hat`), HESSE uncertainties
    (`sigma_mu`, `sigma_theta`), minimum objective value (`nll_min`), and
    convergence/positive-definiteness flags (`converged`, `hess_pd`).
    """
    def obj(x: np.ndarray) -> float:
        mu, th = float(x[0]), float(x[1])
        exp_bins = mu * sig_nom + bkg_fn(th)
        return _nll_np(obs, exp_bins, th)

    m = Minuit(obj, np.array(x0, dtype=float), name=("mu", "theta"))
    m.errordef = Minuit.LEAST_SQUARES  # obj returns 2 * NLL (deviance)
    m.tol = 1e-6
    m.migrad()
    m.hesse()

    mu_hat, th_hat = float(m.values["mu"]), float(m.values["theta"])
    nll_min = float(m.fval)
    hess_pd = bool(
        m.fmin.has_covariance
        and m.fmin.has_accurate_covar
        and m.fmin.has_posdef_covar
        and not m.fmin.has_made_posdef_covar
        and m.covariance is not None
    )
    if hess_pd:
        sigma_mu = float(m.errors["mu"])
        sigma_th = float(m.errors["theta"])
    else:
        sigma_mu, sigma_th = float("nan"), float("nan")

    return {
        "mu_hat": mu_hat,
        "theta_hat": th_hat,
        "sigma_mu": sigma_mu,
        "sigma_theta": sigma_th,
        "nll_min": nll_min,
        "converged": bool(m.valid),
        "hess_pd": hess_pd,
    }


def _profile_scan_np(
    obs: np.ndarray,
    sig_nom: np.ndarray,
    bkg_fn: Callable[[float], np.ndarray],
    theta_grid: np.ndarray,
    mu_init: float = 1.0,
) -> tuple[dict, np.ndarray]:
    """Run a global 2D fit and profile likelihood scan `-2 * Delta ln L(theta)` over `theta_grid`.

    Starts the global 2D fit from both `(mu_init, 0.0)` and `(mu_init, 1.5)` to
    avoid local minima on pulled datasets, then profiles over `mu` at every grid
    point in `theta_grid`.
    """
    best = _fit_2d_np(obs, sig_nom, bkg_fn, x0=(mu_init, 0.0))
    # Also try warm-starting from +1.5 to avoid local minima on pulled data
    best_alt = _fit_2d_np(obs, sig_nom, bkg_fn, x0=(mu_init, 1.5))
    if best_alt["nll_min"] < best["nll_min"]:
        best = best_alt

    dnll = np.empty_like(theta_grid, dtype=float)
    mu_cur = best["mu_hat"]
    for i, th in enumerate(theta_grid):
        th_f = float(th)
        bkg = bkg_fn(th_f)

        # 1D profile over mu for fixed theta via iminuit MIGRAD
        def _obj_mu(mu_val: float) -> float:
            return _nll_np(obs, mu_val * sig_nom + bkg, th_f)

        m_mu = Minuit(_obj_mu, mu_val=mu_cur)
        m_mu.errordef = Minuit.LEAST_SQUARES
        m_mu.tol = 1e-6
        m_mu.migrad()
        mu_cur = float(m_mu.values["mu_val"])
        dnll[i] = float(m_mu.fval) - best["nll_min"]

    dnll = np.maximum(dnll, 0.0)
    return best, dnll


def _build_inference_methods(
    bin_edges: np.ndarray,
    bkg_true: Callable[[float], np.ndarray],
) -> dict[str, Callable[[float], np.ndarray]]:
    bkg_nom = bkg_true(0.0)
    bkg_up = bkg_true(+1.0)
    bkg_down = bkg_true(-1.0)

    geo_c2 = af.GeodesicMorpher(bkg_nom, bkg_up, bkg_down, blend="c2", yield_mode="c2_exp")
    geo_slerp = af.GeodesicMorpher(bkg_nom, bkg_up, bkg_down, blend="slerp", yield_mode="piecewise_exp")
    w2 = af.WassersteinMorpher(bkg_nom, bkg_up, bkg_down, bin_edges=bin_edges, blend="c2", yield_mode="c2_exp")

    nom_j = jnp.asarray(bkg_nom, dtype=jnp.float64)
    up_j = jnp.asarray(bkg_up, dtype=jnp.float64)
    down_j = jnp.asarray(bkg_down, dtype=jnp.float64)

    @jax.jit
    def _evm_eval(th: jnp.ndarray) -> jnp.ndarray:
        p = evm.NormalParameter(value=th)
        return p.morphing(up_template=up_j, down_template=down_j)(nom_j)

    # Gnomonic extrapolation helper (shape gnomonic + c2_exp yield)
    q0, y0 = af.to_sphere(bkg_nom)
    qp, yp = af.to_sphere(bkg_up)
    qm, ym = af.to_sphere(bkg_down)
    ap = float(np.dot(q0, qp))
    am = float(np.dot(q0, qm))
    lp, lm = float(np.log(yp / y0)), float(np.log(ym / y0))

    def _gnomonic(theta: float) -> np.ndarray:
        if theta >= 0.0:
            h = (1.0 - theta) * q0 + (theta / ap) * qp
        else:
            t = -theta
            h = (1.0 - t) * q0 + (t / am) * qm
        q = h / np.linalg.norm(h)
        y_scale = np.exp(theta * lp if theta >= 0.0 else (-theta) * lm)
        return (y0 * y_scale) * (q * q)

    tgp = af.TangentGPInterpolator(
        np.array([[0.0], [1.0], [-1.0]]),
        [bkg_nom, bkg_up, bkg_down],
        kernel="rbf",
        lengthscale=1.5,
        variance=1.0,
        noise=1e-6,
        mean="linear",
        yield_mode="log_gp",
    )

    return {
        "Oracle (True Family)": bkg_true,
        "Geodesic (C2)": lambda th: geo_c2.predict(th),
        "Geodesic (SLERP)": lambda th: geo_slerp.predict(th),
        "HistFactory (evermore)": lambda th: np.asarray(_evm_eval(jnp.asarray(th, dtype=jnp.float64))),
        "Direct Gnomonic": _gnomonic,
        "Wasserstein-2 (1D OT)": lambda th: w2.predict(th),
        "TangentGP (linear)": lambda th: np.asarray(tgp.predict(th), dtype=float),
    }


def run_inference_benchmark(n_toys: int = 30, seed: int = 7) -> dict:
    """Run the full downstream HEP profile-likelihood inference benchmark across both scenarios.

    Evaluates Asimov and pulled-Asimov profile scans alongside `n_toys` Poisson
    pseudo-experiments per shift (`theta_true in {0.0, +1.8}`) for all compared
    morphing methods.
    """
    scenarios = {
        "vertical_tilt": _make_vertical_sb_model(),
        "horizontal_shift": _make_horizontal_sb_model(),
    }
    results: dict = {"scenarios": {}}

    for sc_name, (bin_edges, sig_nom, bkg_true) in scenarios.items():
        methods = _build_inference_methods(bin_edges, bkg_true)
        sc_res: dict = {"asimov": {}, "toys": {}, "scans": {}}

        # 1. Asimov & Pulled Asimov scans
        for label, th_true, th_grid in [
            ("asimov_0.0", 0.0, np.linspace(-1.0, 1.0, 51)),
            ("pulled_1.0", 1.0, np.linspace(0.0, 2.0, 51)),
            ("pulled_2.0", 2.0, np.linspace(0.6, 2.8, 55)),
        ]:
            obs = 1.0 * sig_nom + bkg_true(th_true)
            oracle_best, oracle_dnll = _profile_scan_np(obs, sig_nom, methods["Oracle (True Family)"], th_grid)
            sc_res["asimov"][label] = {}
            sc_res["scans"][label] = {"theta_grid": th_grid.tolist(), "curves": {}}

            for m_name, bkg_fn in methods.items():
                best, dnll = _profile_scan_np(obs, sig_nom, bkg_fn, th_grid)
                sup_err = float(np.max(np.abs(dnll - oracle_dnll)))
                constraint_ratio = (
                    best["sigma_theta"] / oracle_best["sigma_theta"]
                    if np.isfinite(best["sigma_theta"]) and oracle_best["sigma_theta"] > 0
                    else float("nan")
                )
                sc_res["asimov"][label][m_name] = {
                    "mu_hat": best["mu_hat"],
                    "mu_bias": best["mu_hat"] - 1.0,
                    "sigma_mu": best["sigma_mu"],
                    "theta_hat": best["theta_hat"],
                    "theta_bias": best["theta_hat"] - th_true,
                    "sigma_theta": best["sigma_theta"],
                    "constraint_ratio": constraint_ratio,
                    "sup_dnll_err": sup_err,
                    "converged": best["converged"],
                    "hess_pd": best["hess_pd"],
                    "min_bin_at_hat": float(np.min(bkg_fn(best["theta_hat"]))),
                }
                sc_res["scans"][label]["curves"][m_name] = dnll.tolist()

        # 2. Toy ensembles (Poisson pseudo-experiments) at theta_true = 0.0 and +1.8
        rng = np.random.default_rng(seed)
        for t_label, th_true in [("toys_0.0", 0.0), ("toys_1.8", 1.8)]:
            expected_true = 1.0 * sig_nom + bkg_true(th_true)
            toy_datasets = rng.poisson(expected_true, size=(n_toys, len(expected_true))).astype(float)
            sc_res["toys"][t_label] = {}
            for m_name, bkg_fn in methods.items():
                mu_biases, mu_pulls, th_biases = [], [], []
                conv_cnt, pd_cnt = 0, 0
                for toy_obs in toy_datasets:
                    fit = _fit_2d_np(toy_obs, sig_nom, bkg_fn, x0=(1.0, th_true * 0.5))
                    if fit["converged"]:
                        conv_cnt += 1
                    if fit["hess_pd"]:
                        pd_cnt += 1
                        mu_biases.append(fit["mu_hat"] - 1.0)
                        mu_pulls.append((fit["mu_hat"] - 1.0) / fit["sigma_mu"])
                        th_biases.append(fit["theta_hat"] - th_true)
                sc_res["toys"][t_label][m_name] = {
                    "n_toys": n_toys,
                    "conv_rate": conv_cnt / n_toys,
                    "hess_pd_rate": pd_cnt / n_toys,
                    "mu_bias_mean": float(np.mean(mu_biases)) if mu_biases else float("nan"),
                    "mu_pull_mean": float(np.mean(mu_pulls)) if mu_pulls else float("nan"),
                    "mu_pull_std": float(np.std(mu_pulls)) if mu_pulls else float("nan"),
                    "theta_bias_mean": float(np.mean(th_biases)) if th_biases else float("nan"),
                }

        results["scenarios"][sc_name] = sc_res

    return results
