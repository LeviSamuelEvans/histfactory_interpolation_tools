"""End-to-end reproducible benchmark suite across all five evaluation axes.

Evaluates distribution fidelity, knot smoothness and extrapolation geometry,
finite-MC anchor noise robustness, GP lengthscale sensitivity, downstream HEP
profile-likelihood inference, and `B`/`K` scaling + JAX autodiff latency, then
writes CSV/JSON artifacts, publication figures, and `benchmarks/RESULTS.md`.

Run:
    `PYTHONPATH=. .pixi/envs/default/bin/python benchmarks/run_benchmarks.py`
    `PYTHONPATH=. .pixi/envs/default/bin/python benchmarks/run_benchmarks.py --quick`
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import jax
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

jax.config.update("jax_enable_x64", True)

import ambientfisher as af
af.use_plot_style()
from benchmarks.baselines import EvermoreHistFactoryMorpher, Wasserstein1DMorpher, build_method_registry
from benchmarks.inference import run_inference_benchmark
from benchmarks.metrics import evaluate_predictions, fisher_speed_1d, knot_derivative_jumps
from benchmarks.scaling import run_scaling_benchmark
from benchmarks.testbeds import (
    Testbed,
    make_asymmetric_broadening_tails,
    make_horizontal_shift,
    make_multi_2d,
    make_multi_5d_star,
    make_pure_yield,
    make_vertical_reweight,
)


RESULTS_DIR = Path(__file__).resolve().parent / "results"
FIGURES_DIR = Path(__file__).resolve().parent / "figures"
REPORT_PATH = Path(__file__).resolve().parent / "RESULTS.md"


def _estimate_anchor_rel_noise(n_mc: int, n_bins: int) -> float:
    """Estimate anchor-only Poisson MC relative noise variance without test-set leakage.

    In normalized template coordinates, relative variance per bin is `~ B / N_MC`,
    while shape-projected tangent variance scales as `~ 1 / N_MC`.
    """
    return float(min(0.25, max(1e-6, 4.0 / float(n_mc))))


def run_accuracy_and_calibration(methods, testbeds: list[Testbed], gp_lengthscale: float = 1.5) -> list[dict]:
    """Evaluate all compatible methods across every testbed and held-out query split.

    Computes distribution fidelity, positivity/normalization invariants, and
    (for probabilistic GPs) uncertainty calibration metrics using a fixed
    `gp_lengthscale` with no per-testbed tuning.
    """
    rows: list[dict] = []
    meta = {"gp_lengthscale": gp_lengthscale, "gp_rel_noise": 1e-6}

    for tb in testbeds:
        anchor_y = tb.anchor_templates(n_mc=None)
        for m in methods:
            if m.requires_star and not tb.has_star_anchors:
                continue
            if m.name == "Geodesic (C2, transport_sym)" and tb.n_params < 2:
                continue
            # Skip additive GP duplicates in 1D (identical to full kernel when K=1)
            if tb.n_params == 1 and "(additive)" in m.name:
                continue
            # Skip Simplex AF methods in 5D star (Delaunay hull has tiny/degenerate volume on 11 points)
            if tb.n_params >= 5 and m.family == "Simplex AF":
                continue

            for split_name, q_alphas in tb.query_splits.items():
                y_true = tb.query_truth(split_name)
                y_pred, y_std, p_raw = m.fit_predict(tb.anchor_alphas, anchor_y, q_alphas, tb.bin_edges, meta)
                stats = evaluate_predictions(y_true, y_pred, tb.bin_edges, y_std=y_std, p_pred_raw=p_raw)
                row = {
                    "testbed": tb.name,
                    "regime": tb.regime,
                    "n_params": tb.n_params,
                    "split": split_name,
                    "method": m.name,
                    "family": m.family,
                    "is_probabilistic": m.is_probabilistic,
                    **stats,
                }
                row.update({f"meta_{k}": v for k, v in tb.meta.items()})
                rows.append(row)
    return rows


def run_smoothness_and_geometry() -> list[dict]:
    """Measure `C^1`/`C^2` knot jumps at `theta in {0, +1}`, extrapolation Fisher-Rao speed ratio, and `+3 sigma` minimum bin."""
    tb = make_asymmetric_broadening_tails()
    anchor_y = tb.anchor_templates()
    nom, up, down = anchor_y[0], anchor_y[1], anchor_y[2]

    evm_m = EvermoreHistFactoryMorpher(nom, [up], [down])
    w2_m = af.WassersteinMorpher(nom, up, down, bin_edges=tb.bin_edges, blend="c2", yield_mode="c2_exp")
    geo_slerp = af.GeodesicMorpher(nom, up, down, blend="slerp", yield_mode="piecewise_exp")
    geo_quad = af.GeodesicMorpher(nom, up, down, blend="quadratic", yield_mode="c1_exp")
    geo_c2 = af.GeodesicMorpher(nom, up, down, blend="c2", yield_mode="c2_exp")
    tgp = af.TangentGPInterpolator(tb.anchor_alphas, list(anchor_y), kernel="rbf", lengthscale=1.5, mean="linear")

    q0, y0 = af.to_sphere(nom)
    qp, yp = af.to_sphere(up)
    qm, ym = af.to_sphere(down)
    ap, am = float(np.dot(q0, qp)), float(np.dot(q0, qm))

    def _gnom(th: float) -> np.ndarray:
        h = (1.0 - th) * q0 + (th / ap) * qp if th >= 0 else (1.0 + th) * q0 + (-th / am) * qm
        q = h / np.linalg.norm(h)
        return (y0 * ((yp / y0) ** th if th >= 0 else (ym / y0) ** (-th))) * (q * q)

    eval_fns = {
        "HistFactory (evermore)": lambda t: evm_m.predict(np.array([[t]]))[0],
        "Wasserstein-2 (1D OT)": lambda t: w2_m.predict(t),
        "Direct Gnomonic": _gnom,
        "Geodesic (SLERP)": lambda t: geo_slerp.predict(t),
        "Geodesic (Quadratic)": lambda t: geo_quad.predict(t),
        "Geodesic (C2, tangent)": lambda t: geo_c2.predict(t),
        "TangentGP (linear, full)": lambda t: np.asarray(tgp.predict(t), dtype=float),
    }

    rows = []
    for name, fn in eval_fns.items():
        c1_0, c2_0 = knot_derivative_jumps(fn, 0.0)
        c1_p1, c2_p1 = knot_derivative_jumps(fn, 1.0)
        v_15 = fisher_speed_1d(fn, 1.5)
        v_25 = fisher_speed_1d(fn, 2.5)
        speed_ratio = v_25 / max(v_15, 1e-12)
        min_at_3 = float(np.min(fn(3.0)))
        rows.append({
            "method": name,
            "c1_jump_at_0": c1_0,
            "c2_jump_at_0": c2_0,
            "c1_jump_at_1": c1_p1,
            "c2_jump_at_1": c2_p1,
            "fr_speed_1.5": v_15,
            "fr_speed_2.5": v_25,
            "speed_ratio_2.5_to_1.5": speed_ratio,
            "min_bin_at_3sigma": min_at_3,
        })
    return rows


def run_noisy_mc_benchmark(methods, n_seeds: int = 5) -> list[dict]:
    """Benchmark robustness to Poisson-sampled finite-MC anchor histograms (`N_MC in {1e3, 1e4, inf}`).

    Evaluates deterministic morphers and both default (`noise=1e-6`) and
    anchor-noise-aware GP configurations across `n_seeds` random draws.
    """
    tb = make_vertical_reweight()
    selected = [
        m for m in methods
        if m.name in {
            "HistFactory (evermore)",
            "Geodesic (C2, tangent)",
            "StandardGP (full)",
            "HellingerGP (full)",
            "LogGP (full)",
            "TangentGP (linear, full)",
        }
    ]
    rows = []
    for n_mc in [1000, 10000, None]:
        seeds = [0] if n_mc is None else list(range(n_seeds))
        # Both exact-noise (1e-6) and anchor-estimated Poisson noise for GPs
        rel_noise = 1e-6 if n_mc is None else _estimate_anchor_rel_noise(n_mc, len(tb.bin_edges) - 1)
        for m in selected:
            # Evaluate both fixed small noise and noise-aware GP when n_mc is finite
            configs = [("default", 1e-6)]
            if m.is_probabilistic and n_mc is not None:
                configs.append(("noise_aware", rel_noise))
            for cfg_name, r_noise in configs:
                for split_name in ("interior", "extrapolation"):
                    q_alphas = tb.query_splits[split_name]
                    y_true = tb.query_truth(split_name)
                    devs, tvs, cov95s = [], [], []
                    for sd in seeds:
                        anc_y = tb.anchor_templates(n_mc=n_mc, seed=100 + sd)
                        # Guard exact zero bins only where methods require it via natural behavior
                        yp, ys, pr = m.fit_predict(
                            tb.anchor_alphas, anc_y, q_alphas, tb.bin_edges,
                            {"gp_lengthscale": 1.5, "gp_rel_noise": r_noise},
                        )
                        st = evaluate_predictions(y_true, yp, tb.bin_edges, y_std=ys, p_pred_raw=pr)
                        devs.append(st["deviance"])
                        tvs.append(st["tv"])
                        if ys is not None:
                            cov95s.append(st["cov95"])
                    rows.append({
                        "n_mc": "inf" if n_mc is None else str(n_mc),
                        "method": f"{m.name}" if cfg_name == "default" else f"{m.name} [noise-aware]",
                        "config": cfg_name,
                        "split": split_name,
                        "deviance_mean": float(np.mean(devs)),
                        "deviance_std": float(np.std(devs)),
                        "tv_mean": float(np.mean(tvs)),
                        "cov95_mean": float(np.mean(cov95s)) if cov95s else float("nan"),
                    })
    return rows


def run_gp_lengthscale_sensitivity(methods) -> list[dict]:
    """Report GP accuracy and calibration sensitivity across fixed lengthscales `{0.8, 1.5, 2.5}` without test-set tuning."""
    tb = make_multi_2d(interacting=False, mesh="star")
    anc_y = tb.anchor_templates()
    gp_methods = [
        m for m in methods
        if m.name in {
            "LogGP (additive)",
            "HellingerGP (additive)",
            "TangentGP (linear, full)",
            "TangentGP (linear, additive)",
        }
    ]
    rows = []
    for ls in (0.8, 1.5, 2.5):
        for m in gp_methods:
            for split_name in ("interior", "corner", "extrapolation"):
                q = tb.query_splits[split_name]
                yt = tb.query_truth(split_name)
                yp, ys, pr = m.fit_predict(tb.anchor_alphas, anc_y, q, tb.bin_edges, {"gp_lengthscale": ls, "gp_rel_noise": 1e-6})
                st = evaluate_predictions(yt, yp, tb.bin_edges, y_std=ys, p_pred_raw=pr)
                rows.append({
                    "lengthscale": ls,
                    "method": m.name,
                    "split": split_name,
                    "deviance": st["deviance"],
                    "tv": st["tv"],
                    "cov68": st["cov68"],
                    "cov95": st["cov95"],
                    "nlpd": st["nlpd"],
                })
    return rows


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------


def _plot_accuracy_heatmap(acc_rows: list[dict]) -> None:
    """Render Figure 1 (`bench_01_accuracy_heatmap.png`): regime-by-split heatmap of `log10(Poisson deviance)` and negative-bin flags."""
    key_regimes = [
        ("01_pure_yield", "interior", "Pure Yield\n(int)"),
        ("01_pure_yield", "extrapolation", "Pure Yield\n(extrap)"),
        ("02_vertical_reweight", "interior", "Vertical\n(int)"),
        ("02_vertical_reweight", "extrapolation", "Vertical\n(extrap)"),
        ("03_horizontal_shift_1.50", "interior", "Horiz 1.5σ\n(int)"),
        ("04_asymmetric_broadening_tails", "extrapolation", "Asym+Tails\n(extrap)"),
        ("05_multi2d_independent_star", "corner", "2D Indep\nStar (corner)"),
        ("05_multi2d_interacting_lhs", "corner", "2D Inter\nLHS (corner)"),
        ("05_multi5d_star", "corner", "5D Star\n(corner)"),
    ]
    method_order = [
        "HistFactory (evermore)",
        "Wasserstein-2 (1D OT)",
        "Direct Gnomonic (common)",
        "Frechet Simplex",
        "Poisson AF",
        "Geodesic (SLERP)",
        "Geodesic (C2, tangent)",
        "StandardGP (full)",
        "HellingerGP (full)",
        "LogGP (full)",
        "LogGP (additive)",
        "TangentGP (zero, full)",
        "TangentGP (linear, full)",
        "TangentGP (linear, additive)",
    ]
    lookup = {(r["testbed"], r["split"], r["method"]): r for r in acc_rows}

    mat = np.full((len(method_order), len(key_regimes)), np.nan)
    neg_flag = np.zeros_like(mat, dtype=bool)
    for i, m in enumerate(method_order):
        for j, (tb, sp, _) in enumerate(key_regimes):
            rec = lookup.get((tb, sp, m))
            # Fallback for 1D where additive == full
            if rec is None and "(additive)" in m:
                rec = lookup.get((tb, sp, m.replace("(additive)", "(full)")))
            if rec is not None and np.isfinite(rec["deviance"]):
                mat[i, j] = np.log10(max(rec["deviance"], 1e-8))
                neg_flag[i, j] = rec["neg_bin_frac"] > 0.0

    fig, ax = plt.subplots(figsize=(13.5, 7.2), constrained_layout=True)
    cmap = plt.cm.viridis_r.copy()
    cmap.set_bad(color="#ececec")
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=-4.0, vmax=2.5)
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label(r"$\log_{10}(\mathrm{Mean\ Poisson\ Deviance})$  (lower / darker-yellow is better)", fontsize=10)

    ax.set_xticks(range(len(key_regimes)))
    ax.set_xticklabels([c[2] for c in key_regimes], fontsize=9)
    ax.set_yticks(range(len(method_order)))
    ax.set_yticklabels(method_order, fontsize=9.5)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if np.isnan(val):
                ax.text(j, i, "N/A", ha="center", va="center", fontsize=7.5, color="#666666")
            else:
                raw = 10.0 ** val
                txt = f"{raw:.1e}" if raw < 0.01 or raw >= 100 else f"{raw:.2f}"
                if neg_flag[i, j]:
                    txt += "*"
                color = "white" if val > 0.3 else "black"
                ax.text(j, i, txt, ha="center", va="center", fontsize=7.5, color=color, fontweight="bold" if neg_flag[i, j] else "normal")

    ax.set_title("Benchmark Accuracy Across Regimes & Splits (Poisson Deviance; * = negative bins produced, N/A = outside convex hull)", fontsize=11)
    fig.savefig(FIGURES_DIR / "bench_01_accuracy_heatmap.png", dpi=170)
    plt.close(fig)


def _plot_horizontal_crossover(acc_rows: list[dict]) -> None:
    """Render Figure 2 (`bench_02_horizontal_crossover.png`): horizontal peak-shift sweep across `Delta / sigma in {0.25, 0.75, 1.5, 3.0}`."""
    deltas = [0.25, 0.75, 1.5, 3.0]
    plot_methods = [
        ("Wasserstein-2 (1D OT)", "#4CAF50", "-o"),
        ("Geodesic (C2, tangent)", "#2196F3", "-s"),
        ("HistFactory (evermore)", "#EF5350", "--^"),
        ("Direct Gnomonic (common)", "#EC407A", ":d"),
        ("TangentGP (linear, full)", "#AE81FF", "-v"),
        ("LogGP (full)", "#FFA726", "-.P"),
    ]
    lookup = {(r["testbed"], r["split"], r["method"]): r for r in acc_rows}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    specs = [
        ("tv", "interior", "Interior Shape TV Distance"),
        ("w2", "interior", "Interior Wasserstein-2 Distance"),
        ("deviance", "extrapolation", "Extrapolation Poisson Deviance"),
    ]
    for ax, (metric, split, title) in zip(axes, specs):
        for m_name, col, style in plot_methods:
            ys = []
            for d in deltas:
                rec = lookup.get((f"03_horizontal_shift_{d:.2f}", split, m_name))
                ys.append(rec[metric] if rec is not None else np.nan)
            ax.plot(deltas, ys, style, color=col, lw=2.0, ms=6, label=m_name)
        ax.set_yscale("log")
        ax.set_xlabel(r"Peak shift per $1\sigma$ ($\Delta / \sigma$)")
        ax.set_ylabel(metric.upper())
        ax.set_title(title)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8.5, loc="upper left")
    fig.suptitle("Horizontal Peak-Translation Crossover: Vertical/Spherical Morphing vs 1D Wasserstein-2 OT", fontsize=12)
    fig.savefig(FIGURES_DIR / "bench_02_horizontal_crossover.png", dpi=170)
    plt.close(fig)


def _plot_2d_and_noisy_mc(acc_rows: list[dict], noisy_rows: list[dict]) -> None:
    """Render Figure 3 (`bench_03_2d_anchors_and_noisy_mc.png`): 2D independent vs interacting corner deviance and finite-MC anchor robustness."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)

    # Panel A & B: 2D corner deviance for independent vs interacting under star vs LHS
    lookup = {(r["testbed"], r["split"], r["method"]): r for r in acc_rows}
    m_list = [
        "HistFactory (evermore)",
        "Geodesic (C2, tangent)",
        "Frechet Simplex",
        "LogGP (additive)",
        "LogGP (full)",
        "TangentGP (linear, additive)",
        "TangentGP (linear, full)",
    ]
    short = ["HF (evm)", "Geo C2", "Frechet", "LogGP\n(add)", "LogGP\n(full)", "TanGP\n(add)", "TanGP\n(full)"]
    x = np.arange(len(m_list))
    w = 0.36

    for ax, interacting, title in [
        (axes[0], False, "2D Independent (Off-Axis Corners)"),
        (axes[1], True, "2D Interacting (Off-Axis Corners)"),
    ]:
        tag = "interacting" if interacting else "independent"
        v_star = [lookup.get((f"05_multi2d_{tag}_star", "corner", m), {}).get("deviance", np.nan) for m in m_list]
        v_lhs = [lookup.get((f"05_multi2d_{tag}_lhs", "corner", m), {}).get("deviance", np.nan) for m in m_list]
        ax.bar(x - w / 2, v_star, width=w, label="Star mesh (5 anchors)", color="#2196F3")
        ax.bar(x + w / 2, v_lhs, width=w, label="Star+Corners+LHS (15 anchors)", color="#FFA726")
        ax.set_yscale("log")
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax * 6.0)
        ax.set_xticks(x)
        ax.set_xticklabels(short, fontsize=8, rotation=20)
        ax.set_ylabel("Mean Poisson Deviance (log)")
        ax.set_title(title)
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(axis="y", alpha=0.25)

    # Panel C: Noisy MC anchor robustness (interior deviance vs N_MC)
    ax = axes[2]
    nmc_labels = ["1000", "10000", "inf"]
    nmc_x = np.arange(len(nmc_labels))
    noisy_lookup = {(r["n_mc"], r["split"], r["method"]): r for r in noisy_rows}
    series = [
        ("Geodesic (C2, tangent)", "#2196F3", "-o"),
        ("HistFactory (evermore)", "#EF5350", "--^"),
        ("TangentGP (linear, full)", "#AE81FF", ":s"),
        ("TangentGP (linear, full) [noise-aware]", "#AE81FF", "-s"),
        ("LogGP (full) [noise-aware]", "#FFA726", "-D"),
    ]
    for m_name, col, st in series:
        ys = []
        for lbl in nmc_labels:
            rec = noisy_lookup.get((lbl, "interior", m_name))
            if rec is None and "[noise-aware]" in m_name and lbl == "inf":
                rec = noisy_lookup.get((lbl, "interior", m_name.replace(" [noise-aware]", "")))
            ys.append(rec["deviance_mean"] if rec is not None else np.nan)
        ax.plot(nmc_x, ys, st, color=col, lw=2.0, ms=6, label=m_name)
    ax.set_yscale("log")
    ax.set_xticks(nmc_x)
    ax.set_xticklabels([r"$N_{\mathrm{MC}}=10^3$", r"$N_{\mathrm{MC}}=10^4$", r"$N_{\mathrm{MC}}=\infty$"])
    ax.set_ylabel("Interior Poisson Deviance (log)")
    ax.set_title("Finite-MC Anchor Noise Robustness")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.25)

    fig.savefig(FIGURES_DIR / "bench_03_2d_anchors_and_noisy_mc.png", dpi=170)
    plt.close(fig)


def _plot_calibration_and_scaling(acc_rows: list[dict], scaling_res: dict) -> None:
    """Render Figure 4 (`bench_04_gp_calibration_and_scaling.png`): GP 95% empirical coverage, `B`-bin scaling, and JAX autodiff latency."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)

    # Panel A: Empirical 68%/95% coverage on 2D independent star split by interior/corner/extrap
    ax = axes[0]
    gp_names = [
        "StandardGP (additive)",
        "HellingerGP (additive)",
        "LogGP (additive)",
        "TangentGP (zero, full)",
        "TangentGP (linear, additive)",
    ]
    short = ["StdGP", "HellGP", "LogGP", "TanGP\n(zero)", "TanGP\n(lin)"]
    lookup = {(r["testbed"], r["split"], r["method"]): r for r in acc_rows}
    splits = [("interior", "#2196F3"), ("corner", "#FFA726"), ("extrapolation", "#4CAF50")]
    x = np.arange(len(gp_names))
    w = 0.25
    for idx, (sp, col) in enumerate(splits):
        vals = [lookup.get(("05_multi2d_independent_star", sp, g), {}).get("cov95", np.nan) for g in gp_names]
        ax.bar(x + (idx - 1) * w, vals, width=w, color=col, label=f"{sp} (95% cov)")
    ax.axhline(0.95, color="#838383", ls="--", lw=1.2, label="Nominal 95%")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.5)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Empirical 95% Coverage")
    ax.set_title("GP Epistemic Calibration (2D Star)")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Fit + eval scaling vs number of bins B
    ax = axes[1]
    bins = [r["n_bins"] for r in scaling_res["by_bins"]]
    ax.plot(bins, [r["geodesic_fit_ms"] + r["geodesic_eval_ms"] for r in scaling_res["by_bins"]], "-o", lw=2, label="Geodesic (NumPy)")
    ax.plot(bins, [r["tangent_gp_fit_ms"] + r["tangent_gp_eval_ms"] for r in scaling_res["by_bins"]], "-s", lw=2, label="TangentGP (O(r) GPs)")
    ax.plot(bins, [r["log_gp_fit_ms"] + r["log_gp_eval_ms"] for r in scaling_res["by_bins"]], "-^", lw=2, label="LogGP (O(B) GPs)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of histogram bins B (K=2 star)")
    ax.set_ylabel("Fit + 20-query Eval Time [ms]")
    ax.set_title("Scaling with Bin Count B: O(r) vs O(B)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel C: JAX autodiff (grad & hessian) latency vs K systematics
    ax = axes[2]
    ks = [r["n_params"] for r in scaling_res["autodiff"]]
    ax.plot(ks, [r["geo_grad_ms"] for r in scaling_res["autodiff"]], "-o", color="#2196F3", lw=2, label="Geodesic C2: jit(grad)")
    ax.plot(ks, [r["geo_hess_ms"] for r in scaling_res["autodiff"]], "--o", color="#2196F3", lw=2, label="Geodesic C2: jit(hessian)")
    ax.plot(ks, [r["evm_grad_ms"] for r in scaling_res["autodiff"]], "-^", color="#EF5350", lw=2, label="Evermore: jit(grad)")
    ax.plot(ks, [r["evm_hess_ms"] for r in scaling_res["autodiff"]], "--^", color="#EF5350", lw=2, label="Evermore: jit(hessian)")
    ax.set_yscale("log")
    ax.set_xlabel("Number of systematics K (B=50)")
    ax.set_ylabel("Latency per call [ms]")
    ax.set_title("JAX Autodiff Latency (Post-JIT)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.savefig(FIGURES_DIR / "bench_04_gp_calibration_and_scaling.png", dpi=170)
    plt.close(fig)


def _plot_downstream_inference(inf_res: dict) -> None:
    """Render Figure 5 (`bench_05_downstream_inference.png`): pulled profile-likelihood curves and toy POI bias for vertical vs horizontal systematics."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), constrained_layout=True)

    styles = {
        "Oracle (True Family)": ("#838383", "-", 2.6),
        "Geodesic (C2)": ("#2196F3", "-", 2.0),
        "HistFactory (evermore)": ("#EF5350", "--", 2.0),
        "Direct Gnomonic": ("#EC407A", ":", 2.0),
        "Wasserstein-2 (1D OT)": ("#4CAF50", "-.", 2.0),
        "TangentGP (linear)": ("#AE81FF", "-", 1.8),
    }

    for row_idx, (sc_key, sc_title) in enumerate([
        ("vertical_tilt", "Vertical Tilt Systematic"),
        ("horizontal_shift", "Horizontal Shift Systematic (Δ/σ = 0.8)"),
    ]):
        sc = inf_res["scenarios"][sc_key]

        # Left column: Pulled +2.0 sigma profile likelihood curve
        ax = axes[row_idx, 0]
        scan = sc["scans"]["pulled_2.0"]
        th_grid = np.array(scan["theta_grid"])
        for m_name, (col, ls, lw) in styles.items():
            ax.plot(th_grid, scan["curves"][m_name], color=col, ls=ls, lw=lw, label=m_name)
        ax.axhline(1.0, color="gray", ls=":", lw=1.0)
        ax.axhline(4.0, color="gray", ls=":", lw=1.0)
        ax.set_ylim(-0.2, 12.0)
        ax.set_xlabel(r"Nuisance parameter $\theta$")
        ax.set_ylabel(r"$-2\Delta\ln L(\theta)$")
        ax.set_title(f"{sc_title}: Pulled Asimov ($\\theta_{{\\mathrm{{true}}}}=+2.0$)")
        ax.grid(alpha=0.25)
        if row_idx == 0:
            ax.legend(fontsize=8)

        # Right column: Toy ensemble POI bias & constraint ratio at theta_true = +1.8
        ax = axes[row_idx, 1]
        toys = sc["toys"]["toys_1.8"]
        m_names = list(styles.keys())
        short = ["Oracle", "Geo C2", "HF (evm)", "Gnomonic", "W2 (OT)", "TanGP"]
        biases = [toys[m]["mu_bias_mean"] for m in m_names]
        cols = [styles[m][0] for m in m_names]
        x = np.arange(len(m_names))
        ax.bar(x, biases, color=cols, alpha=0.85)
        ax.axhline(0.0, color="#838383", lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(short, fontsize=8.5)
        ax.set_ylabel(r"Mean POI Bias $\langle \hat{\mu} - \mu_{\mathrm{true}} \rangle$")
        ax.set_title(f"{sc_title}: Toy POI Bias ($\\theta_{{\\mathrm{{true}}}}=+1.8$)", fontsize=10.5)
        ax.grid(axis="y", alpha=0.25)

    fig.savefig(FIGURES_DIR / "bench_05_downstream_inference.png", dpi=170)
    plt.close(fig)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for r in rows:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _fmt(v: float, prec: int = 3) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "—"
    if abs(v) < 1e-3 and v != 0.0:
        return f"{v:.1e}"
    return f"{v:.{prec}f}"


def _write_markdown_report(
    acc_rows: list[dict],
    smooth_rows: list[dict],
    noisy_rows: list[dict],
    sens_rows: list[dict],
    inf_res: dict,
    scaling_res: dict,
) -> None:
    lines: list[str] = []
    lines.append("# Comprehensive Interpolation Benchmark Results\n")
    lines.append("Generated by `benchmarks/run_benchmarks.py` with zero test-set hyperparameter tuning.\n")

    # 1. Core Regime Table (Poisson Deviance & TV)
    lines.append("## 1. Distribution Fidelity by Regime (Mean Poisson Deviance / Shape TV)\n")
    cols = [
        ("01_pure_yield", "extrapolation", "Pure Yield (extrap)"),
        ("02_vertical_reweight", "interior", "Vertical (int)"),
        ("02_vertical_reweight", "extrapolation", "Vertical (extrap)"),
        ("03_horizontal_shift_0.25", "interior", "Horiz 0.25σ (int)"),
        ("03_horizontal_shift_1.50", "interior", "Horiz 1.50σ (int)"),
        ("04_asymmetric_broadening_tails", "extrapolation", "Asym+Tails (extrap)"),
        ("05_multi2d_independent_star", "corner", "2D Indep Star (corner)"),
        ("05_multi2d_interacting_lhs", "corner", "2D Inter LHS (corner)"),
    ]
    lookup = {(r["testbed"], r["split"], r["method"]): r for r in acc_rows}
    methods = sorted({r["method"] for r in acc_rows})
    lines.append("| Method | " + " | ".join(c[2] for c in cols) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(cols)) + "|")
    for m in methods:
        vals = []
        for tb, sp, _ in cols:
            r = lookup.get((tb, sp, m))
            if r is None and "(additive)" in m:
                r = lookup.get((tb, sp, m.replace("(additive)", "(full)")))
            if r is None or not np.isfinite(r["deviance"]):
                vals.append("—")
            else:
                star = "*" if r["neg_bin_frac"] > 0 else ""
                vals.append(f"{_fmt(r['deviance'], 2)}{star}")
        lines.append(f"| {m} | " + " | ".join(vals) + " |")
    lines.append("\n_* indicates negative bin yields were produced before Poisson-deviance flooring._\n")

    # 2. Smoothness & Geometry
    lines.append("## 2. Smoothness, Knot Continuity & Extrapolation Speed (Asymmetric Broadening)\n")
    lines.append("| Method | C1 Jump @0 | C2 Jump @0 | C1 Jump @1 | C2 Jump @1 | FR Speed (2.5/1.5) | Min Bin @+3σ |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in smooth_rows:
        lines.append(
            f"| {r['method']} | {_fmt(r['c1_jump_at_0'], 3)} | {_fmt(r['c2_jump_at_0'], 3)} | "
            f"{_fmt(r['c1_jump_at_1'], 3)} | {_fmt(r['c2_jump_at_1'], 3)} | "
            f"{_fmt(r['speed_ratio_2.5_to_1.5'], 3)} | {_fmt(r['min_bin_at_3sigma'], 3)} |"
        )
    lines.append("")

    # 3. GP Uncertainty Calibration (2D Star)
    lines.append("## 3. GP Uncertainty Calibration (2D Independent Star Mesh)\n")
    lines.append("| Method | Split | Cov68 | Cov95 | NLPD | CRPS | Rel. Width |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for r in acc_rows:
        if r["testbed"] == "05_multi2d_independent_star" and r["is_probabilistic"]:
            lines.append(
                f"| {r['method']} | {r['split']} | {_fmt(r['cov68'], 2)} | {_fmt(r['cov95'], 2)} | "
                f"{_fmt(r['nlpd'], 2)} | {_fmt(r['crps'], 3)} | {_fmt(r['rel_width'], 3)} |"
            )
    lines.append("")

    # 4. Noisy MC Anchors
    lines.append("## 4. Finite-MC Anchor Noise Robustness (1D Vertical Reweight, Interior)\n")
    lines.append("| Method | N_MC=10^3 Dev | N_MC=10^4 Dev | N_MC=inf Dev |")
    lines.append("|---|---:|---:|---:|")
    n_lookup = {(r["n_mc"], r["split"], r["method"]): r for r in noisy_rows}
    n_methods = sorted({r["method"] for r in noisy_rows})
    for m in n_methods:
        v1 = n_lookup.get(("1000", "interior", m), {}).get("deviance_mean", float("nan"))
        v2 = n_lookup.get(("10000", "interior", m), {}).get("deviance_mean", float("nan"))
        v3 = n_lookup.get(("inf", "interior", m), {}).get("deviance_mean", float("nan"))
        lines.append(f"| {m} | {_fmt(v1, 3)} | {_fmt(v2, 3)} | {_fmt(v3, 3)} |")
    lines.append("")

    # 5. Downstream Inference
    lines.append("## 5. Downstream HEP Profile Likelihood Inference (Pulled +2.0σ Asimov & +1.8σ Toys)\n")
    for sc_key, sc_label in [("vertical_tilt", "Vertical Tilt"), ("horizontal_shift", "Horizontal Shift (Δ/σ=0.8)")]:
        lines.append(f"### {sc_label}\n")
        lines.append("| Method | Pulled +2σ: μ_hat | θ_hat | σ_θ / σ_θ,true | sup Δ(-2lnL) | Toys(+1.8σ) μ Bias | Pull Std | Hess PD % |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        asi = inf_res["scenarios"][sc_key]["asimov"]["pulled_2.0"]
        toys = inf_res["scenarios"][sc_key]["toys"]["toys_1.8"]
        for m_name in asi:
            a = asi[m_name]
            t = toys[m_name]
            lines.append(
                f"| {m_name} | {_fmt(a['mu_hat'], 3)} | {_fmt(a['theta_hat'], 3)} | "
                f"{_fmt(a['constraint_ratio'], 3)} | {_fmt(a['sup_dnll_err'], 2)} | "
                f"{_fmt(t['mu_bias_mean'], 3)} | {_fmt(t['mu_pull_std'], 2)} | {100.0 * t['hess_pd_rate']:.0f}% |"
            )
        lines.append("")

    # 6. Scaling & Autodiff
    lines.append("## 6. Scaling & JAX Autodiff Latency\n")
    lines.append("### Scaling with Bin Count B (K=2 Star, 20-query eval)\n")
    lines.append("| B | TangentGP Rank | Geodesic Fit+Eval (ms) | Evermore Eval (ms) | TangentGP Fit+Eval (ms) | LogGP Fit+Eval (ms) |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for r in scaling_res["by_bins"]:
        lines.append(
            f"| {r['n_bins']} | {r['tgp_rank']} | "
            f"{_fmt(r['geodesic_fit_ms'] + r['geodesic_eval_ms'], 2)} | "
            f"{_fmt(r['evermore_eval_ms'], 2)} | "
            f"{_fmt(r['tangent_gp_fit_ms'] + r['tangent_gp_eval_ms'], 2)} | "
            f"{_fmt(r['log_gp_fit_ms'] + r['log_gp_eval_ms'], 2)} |"
        )
    lines.append("\n### Post-JIT JAX Autodiff Latency vs Systematics K (B=50)\n")
    lines.append("| K | Geodesic grad (ms) | Geodesic hessian (ms) | Evermore grad (ms) | Evermore hessian (ms) |")
    lines.append("|---:|---:|---:|---:|---:|")
    for r in scaling_res["autodiff"]:
        lines.append(
            f"| {r['n_params']} | {_fmt(r['geo_grad_ms'], 3)} | {_fmt(r['geo_hess_ms'], 3)} | "
            f"{_fmt(r['evm_grad_ms'], 3)} | {_fmt(r['evm_hess_ms'], 3)} |"
        )
    lines.append("")

    # 7. GP Lengthscale Sensitivity
    lines.append("## 7. GP Lengthscale Sensitivity (2D Independent Star, No Test-Set Tuning)\n")
    lines.append("| Lengthscale | Method | Interior Dev | Corner Dev | Corner Cov95 | Extrap Dev |")
    lines.append("|---:|---|---:|---:|---:|---:|")
    s_lookup = {(r["lengthscale"], r["method"], r["split"]): r for r in sens_rows}
    for ls in (0.8, 1.5, 2.5):
        for m in sorted({r["method"] for r in sens_rows}):
            ri = s_lookup[(ls, m, "interior")]
            rc = s_lookup[(ls, m, "corner")]
            re = s_lookup[(ls, m, "extrapolation")]
            lines.append(
                f"| {ls:.1f} | {m} | {_fmt(ri['deviance'], 2)} | {_fmt(rc['deviance'], 2)} | "
                f"{_fmt(rc['cov95'], 2)} | {_fmt(re['deviance'], 2)} |"
            )

    REPORT_PATH.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run comprehensive HistFactory / Ambient Fisher benchmarks.")
    parser.add_argument("--quick", action="store_true", help="Faster run with fewer toys and scaling points.")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    methods = build_method_registry(include_multi_only=True)
    testbeds = [
        make_pure_yield(),
        make_vertical_reweight(),
        make_horizontal_shift(0.25),
        make_horizontal_shift(0.75),
        make_horizontal_shift(1.50),
        make_horizontal_shift(3.00),
        make_asymmetric_broadening_tails(),
        make_multi_2d(interacting=False, mesh="star"),
        make_multi_2d(interacting=False, mesh="lhs"),
        make_multi_2d(interacting=True, mesh="star"),
        make_multi_2d(interacting=True, mesh="lhs"),
        make_multi_5d_star(),
    ]

    print("[1/6] Running accuracy & uncertainty calibration across 12 testbeds...")
    acc_rows = run_accuracy_and_calibration(methods, testbeds, gp_lengthscale=1.5)

    print("[2/6] Running smoothness, knot-jump & extrapolation-speed diagnostics...")
    smooth_rows = run_smoothness_and_geometry()

    print("[3/6] Running finite-MC noisy anchor robustness benchmark...")
    noisy_rows = run_noisy_mc_benchmark(methods, n_seeds=2 if args.quick else 5)

    print("[4/6] Running GP lengthscale sensitivity check (no test-set tuning)...")
    sens_rows = run_gp_lengthscale_sensitivity(methods)

    print("[5/6] Running downstream HEP S+B profile likelihood inference benchmark...")
    inf_res = run_inference_benchmark(n_toys=8 if args.quick else 30, seed=7)

    print("[6/6] Running B/K scaling & JAX autodiff latency benchmark...")
    scaling_res = run_scaling_benchmark(
        bin_counts=(10, 50, 200) if args.quick else (10, 50, 200, 1000),
        param_counts=(1, 2, 5) if args.quick else (1, 2, 5, 10),
    )

    # Save structured artifacts
    _write_csv(RESULTS_DIR / "accuracy_by_regime.csv", acc_rows)
    _write_csv(RESULTS_DIR / "smoothness_and_geometry.csv", smooth_rows)
    _write_csv(RESULTS_DIR / "noisy_mc_robustness.csv", noisy_rows)
    _write_csv(RESULTS_DIR / "gp_lengthscale_sensitivity.csv", sens_rows)
    _write_csv(
        RESULTS_DIR / "gp_calibration.csv",
        [r for r in acc_rows if r["is_probabilistic"]],
    )
    _write_csv(RESULTS_DIR / "scaling_by_bins.csv", scaling_res["by_bins"])
    _write_csv(RESULTS_DIR / "scaling_by_params.csv", scaling_res["by_params"])
    _write_csv(RESULTS_DIR / "scaling_autodiff.csv", scaling_res["autodiff"])

    # Flattened inference summary CSV
    inf_csv_rows = []
    for sc_name, sc in inf_res["scenarios"].items():
        for ds_label, m_dict in sc["asimov"].items():
            for m_name, vals in m_dict.items():
                inf_csv_rows.append({"scenario": sc_name, "dataset": ds_label, "method": m_name, **vals})
    _write_csv(RESULTS_DIR / "inference_summary.csv", inf_csv_rows)

    full_payload = {
        "accuracy": acc_rows,
        "smoothness": smooth_rows,
        "noisy_mc": noisy_rows,
        "lengthscale_sensitivity": sens_rows,
        "inference": inf_res,
        "scaling": scaling_res,
    }
    (RESULTS_DIR / "benchmark_results.json").write_text(json.dumps(full_payload, indent=2))

    # Generate figures and Markdown report
    _plot_accuracy_heatmap(acc_rows)
    _plot_horizontal_crossover(acc_rows)
    _plot_2d_and_noisy_mc(acc_rows, noisy_rows)
    _plot_calibration_and_scaling(acc_rows, scaling_res)
    _plot_downstream_inference(inf_res)
    _write_markdown_report(acc_rows, smooth_rows, noisy_rows, sens_rows, inf_res, scaling_res)

    print(f"Done! Wrote results to {RESULTS_DIR}, figures to {FIGURES_DIR}, and report to {REPORT_PATH}.")


if __name__ == "__main__":
    main()
