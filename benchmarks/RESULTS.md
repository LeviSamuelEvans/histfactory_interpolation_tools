# Benchmark

from `benchmarks/run_benchmarks.py`

## 1. Distribution Fidelity by Regime (Mean Poisson Deviance / Shape TV)

| Method | Pure Yield (extrap) | Vertical (int) | Vertical (extrap) | Horiz 0.25σ (int) | Horiz 1.50σ (int) | Asym+Tails (extrap) | 2D Indep Star (corner) | 2D Inter LHS (corner) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct Gnomonic (common) | — | 0.00 | — | 0.01 | 10.38 | — | — | 0.07 |
| Frechet Simplex | 1.5e-14 | 0.00 | 0.52 | 0.01 | 8.92 | 97.95 | 0.01 | 0.07 |
| Geodesic (C2, tangent) | 2.0e-14 | 0.00 | 0.52 | 0.00 | 5.86 | 97.95 | 0.01 | 5.05 |
| Geodesic (C2, transport_sym) | — | — | — | — | — | — | 0.01 | 5.05 |
| Geodesic (Quadratic) | 2.0e-14 | 6.6e-04 | 0.52 | 1.5e-04 | 5.02 | 97.95 | 0.01 | 5.04 |
| Geodesic (SLERP) | 2.0e-14 | 0.00 | 0.52 | 0.01 | 8.92 | 97.95 | 0.01 | 5.06 |
| HellingerGP (additive) | 18.07 | 0.13 | 30.74 | 0.07 | 3.56 | 125.00 | 0.19 | 3.92 |
| HellingerGP (full) | 18.07 | 0.13 | 30.74 | 0.07 | 3.56 | 125.00 | 0.10 | 0.24 |
| HistFactory (evermore) | 1.55 | 0.01 | 32.16* | 0.01 | 48.49* | 200.00* | 0.08 | 4.84 |
| LogGP (additive) | 18.34 | 0.15 | 32.92 | 0.07 | 1.10 | 664214.15 | 0.21 | 3.86 |
| LogGP (full) | 18.34 | 0.15 | 32.92 | 0.07 | 1.10 | 664214.15 | 0.12 | 0.32 |
| Poisson AF | — | 0.01 | — | 0.01 | 11.75 | — | — | 0.07 |
| StandardGP (additive) | 18.25 | 0.13 | 31.50 | 0.07 | 164.31* | 169.15 | 0.25 | 4.21 |
| StandardGP (full) | 18.25 | 0.13 | 31.50 | 0.07 | 164.31* | 169.15 | 0.11 | 0.10 |
| TangentGP (linear, additive) | 0.01 | 7.2e-04 | 0.53 | 4.0e-04 | 4.77 | 99.67 | 0.01 | 4.55 |
| TangentGP (linear, full) | 0.01 | 7.2e-04 | 0.53 | 4.0e-04 | 4.77 | 99.67 | 0.01 | 0.16 |
| TangentGP (zero, full) | 18.34 | 0.14 | 31.61 | 0.07 | 3.32 | 133.04 | 0.07 | 0.17 |
| Wasserstein-2 (1D OT) | 0.05 | 0.99 | 137.61 | 0.18 | 0.22 | 16.90 | 2.37 | 9.27 |

_* indicates negative bin yields were produced before Poisson-deviance flooring._

## 2. Smoothness, Knot Continuity & Extrapolation Speed (Asymmetric Broadening)

| Method | C1 Jump @0 | C2 Jump @0 | C1 Jump @1 | C2 Jump @1 | FR Speed (2.5/1.5) | Min Bin @+3σ |
|---|---:|---:|---:|---:|---:|---:|
| HistFactory (evermore) | 6.6e-10 | 1.5e-05 | 1.2e-06 | 2.6e-05 | 0.803 | 0.007 |
| Wasserstein-2 (1D OT) | 3.9e-09 | 5.2e-05 | 4.1e-07 | 6.4e-05 | 0.962 | 1.453 |
| Direct Gnomonic | 41.837 | 28.386 | 3.7e-09 | 3.8e-05 | 0.778 | 0.018 |
| Geodesic (SLERP) | 40.932 | 26.939 | 1.8e-09 | 1.7e-05 | 1.000 | 0.023 |
| Geodesic (Quadratic) | 9.2e-10 | 1.3e-04 | 27.163 | 79.292 | 1.000 | 0.023 |
| Geodesic (C2, tangent) | 9.2e-10 | 2.8e-05 | 1.3e-06 | 5.0e-05 | 1.000 | 0.023 |
| TangentGP (linear, full) | 8.2e-09 | 8.4e-05 | 1.9e-09 | 3.9e-05 | 0.847 | 0.014 |

## 3. GP Uncertainty Calibration (2D Independent Star Mesh)

| Method | Split | Cov68 | Cov95 | NLPD | CRPS | Rel. Width |
|---|---|---:|---:|---:|---:|---:|
| StandardGP (full) | interior | 0.60 | 0.84 | 0.42 | 0.165 | 0.039 |
| StandardGP (full) | corner | 0.99 | 1.00 | 0.74 | 0.224 | 0.153 |
| StandardGP (full) | extrapolation | 0.44 | 0.71 | 3.17 | 1.672 | 0.331 |
| StandardGP (additive) | interior | 0.35 | 0.56 | 2.50 | 0.207 | 0.021 |
| StandardGP (additive) | corner | 0.21 | 0.43 | 5.62 | 0.294 | 0.023 |
| StandardGP (additive) | extrapolation | 0.36 | 0.51 | 4.63 | 1.047 | 0.126 |
| HellingerGP (full) | interior | 0.52 | 0.84 | 0.10 | 0.157 | 0.015 |
| HellingerGP (full) | corner | 1.00 | 1.00 | 0.41 | 0.191 | 0.055 |
| HellingerGP (full) | extrapolation | 0.31 | 0.64 | 2.86 | 1.650 | 0.111 |
| HellingerGP (additive) | interior | 0.20 | 0.45 | 2.17 | 0.205 | 0.008 |
| HellingerGP (additive) | corner | 0.15 | 0.32 | 5.11 | 0.285 | 0.008 |
| HellingerGP (additive) | extrapolation | 0.22 | 0.42 | 4.79 | 1.061 | 0.042 |
| LogGP (full) | interior | 0.51 | 0.82 | 0.18 | 0.158 | 0.013 |
| LogGP (full) | corner | 0.99 | 1.00 | 0.44 | 0.250 | 0.046 |
| LogGP (full) | extrapolation | 0.35 | 0.64 | 3.01 | 1.561 | 0.088 |
| LogGP (additive) | interior | 0.24 | 0.45 | 2.30 | 0.200 | 0.007 |
| LogGP (additive) | corner | 0.21 | 0.38 | 4.05 | 0.291 | 0.007 |
| LogGP (additive) | extrapolation | 0.27 | 0.45 | 5.79 | 1.048 | 0.033 |
| TangentGP (zero, full) | interior | 0.39 | 0.82 | 0.05 | 0.151 | 0.011 |
| TangentGP (zero, full) | corner | 0.98 | 1.00 | 0.23 | 0.185 | 0.040 |
| TangentGP (zero, full) | extrapolation | 0.21 | 0.57 | 3.02 | 1.602 | 0.079 |
| TangentGP (linear, full) | interior | 1.00 | 1.00 | -1.11 | 0.046 | 0.011 |
| TangentGP (linear, full) | corner | 1.00 | 1.00 | 0.19 | 0.164 | 0.040 |
| TangentGP (linear, full) | extrapolation | 1.00 | 1.00 | 0.64 | 0.311 | 0.074 |
| TangentGP (linear, additive) | interior | 1.00 | 1.00 | -1.66 | 0.026 | 0.006 |
| TangentGP (linear, additive) | corner | 0.56 | 0.82 | -0.68 | 0.057 | 0.006 |
| TangentGP (linear, additive) | extrapolation | 0.82 | 0.93 | 0.14 | 0.171 | 0.028 |

## 4. Finite-MC Anchor Noise Robustness (1D Vertical Reweight, Interior)

| Method | N_MC=10^3 Dev | N_MC=10^4 Dev | N_MC=inf Dev |
|---|---:|---:|---:|
| Geodesic (C2, tangent) | 13.102 | 0.924 | 0.001 |
| HellingerGP (full) | 14.558 | 1.124 | 0.132 |
| HellingerGP (full) [noise-aware] | 13.183 | 1.117 | — |
| HistFactory (evermore) | 15.209 | 0.912 | 0.010 |
| LogGP (full) | 45.425 | 1.151 | 0.155 |
| LogGP (full) [noise-aware] | 40.499 | 1.143 | — |
| StandardGP (full) | 18.150 | 1.140 | 0.132 |
| StandardGP (full) [noise-aware] | 17.082 | 1.132 | — |
| TangentGP (linear, full) | 14.001 | 0.981 | 7.2e-04 |
| TangentGP (linear, full) [noise-aware] | 12.313 | 0.976 | — |

## 5. Downstream HEP Profile Likelihood Inference (Pulled +2.0σ Asimov & +1.8σ Toys)

### Vertical Tilt

| Method | Pulled +2σ: μ_hat | θ_hat | σ_θ / σ_θ,true | sup Δ(-2lnL) | Toys(+1.8σ) μ Bias | Pull Std | Hess PD % |
|---|---:|---:|---:|---:|---:|---:|---:|
| Oracle (True Family) | 1.047 | 1.925 | 1.000 | 0.00 | 0.065 | 1.12 | 100% |
| Geodesic (C2) | 1.051 | 1.849 | 0.860 | 21.19 | 0.061 | 1.13 | 100% |
| Geodesic (SLERP) | 1.051 | 1.849 | 0.860 | 21.19 | 0.061 | 1.13 | 100% |
| HistFactory (evermore) | 1.099 | 1.842 | 0.842 | 91.30 | 0.086 | 1.14 | 100% |
| Direct Gnomonic | 1.041 | 1.884 | 0.928 | 8.76 | 0.054 | 1.13 | 100% |
| Wasserstein-2 (1D OT) | 1.287 | 1.493 | 0.678 | 121.56 | 0.248 | 1.09 | 100% |
| TangentGP (linear) | 1.052 | 1.848 | 0.858 | 22.22 | 0.061 | 1.13 | 100% |

### Horizontal Shift (Δ/σ=0.8)

| Method | Pulled +2σ: μ_hat | θ_hat | σ_θ / σ_θ,true | sup Δ(-2lnL) | Toys(+1.8σ) μ Bias | Pull Std | Hess PD % |
|---|---:|---:|---:|---:|---:|---:|---:|
| Oracle (True Family) | 1.036 | 1.979 | 1.000 | 0.00 | 0.063 | 1.00 | 100% |
| Geodesic (C2) | 1.954 | 1.542 | 0.855 | 213.99 | 0.704 | 0.91 | 100% |
| Geodesic (SLERP) | 1.954 | 1.542 | 0.855 | 213.99 | 0.704 | 0.91 | 100% |
| HistFactory (evermore) | 2.152 | 1.401 | 0.689 | 1190.04 | 0.864 | 0.91 | 100% |
| Direct Gnomonic | 1.954 | 1.604 | 1.046 | 94.15 | 0.704 | 0.90 | 100% |
| Wasserstein-2 (1D OT) | 1.014 | 1.993 | 1.173 | 15.63 | 2.7e-04 | 1.13 | 100% |
| TangentGP (linear) | 1.875 | 1.556 | 0.768 | 212.16 | 0.634 | 0.91 | 100% |

## 6. Scaling & JAX Autodiff Latency

### Scaling with Bin Count B (K=2 Star, 20-query eval)

| B | TangentGP Rank | Geodesic Fit+Eval (ms) | Evermore Eval (ms) | TangentGP Fit+Eval (ms) | LogGP Fit+Eval (ms) |
|---:|---:|---:|---:|---:|---:|
| 10 | 4 | 0.27 | 0.06 | 35.42 | 581.51 |
| 50 | 4 | 0.26 | 0.06 | 27.10 | 1853.22 |
| 200 | 4 | 0.28 | 0.06 | 16.25 | 7013.49 |
| 1000 | 4 | 0.37 | 0.10 | 22.66 | 40135.00 |

### Post-JIT JAX Autodiff Latency vs Systematics K (B=50)

| K | Geodesic grad (ms) | Geodesic hessian (ms) | Evermore grad (ms) | Evermore hessian (ms) |
|---:|---:|---:|---:|---:|
| 1 | 0.033 | 0.043 | 0.008 | 0.008 |
| 2 | 0.038 | 0.049 | 0.016 | 0.022 |
| 5 | 0.131 | 0.191 | 0.015 | 0.027 |
| 10 | 0.468 | 0.410 | 0.035 | 0.050 |

## 7. GP Lengthscale Sensitivity (2D Independent Star, No Test-Set Tuning)

| Lengthscale | Method | Interior Dev | Corner Dev | Corner Cov95 | Extrap Dev |
|---:|---|---:|---:|---:|---:|
| 0.8 | HellingerGP (additive) | 0.62 | 0.75 | 0.82 | 12.80 |
| 0.8 | LogGP (additive) | 0.64 | 0.77 | 0.92 | 13.00 |
| 0.8 | TangentGP (linear, additive) | 6.3e-04 | 0.01 | 1.00 | 0.16 |
| 0.8 | TangentGP (linear, full) | 6.4e-04 | 0.02 | 1.00 | 0.19 |
| 1.5 | HellingerGP (additive) | 0.11 | 0.19 | 0.32 | 3.69 |
| 1.5 | LogGP (additive) | 0.12 | 0.21 | 0.38 | 3.94 |
| 1.5 | TangentGP (linear, additive) | 5.6e-04 | 0.01 | 0.82 | 0.12 |
| 1.5 | TangentGP (linear, full) | 5.6e-04 | 0.01 | 1.00 | 0.13 |
| 2.5 | HellingerGP (additive) | 0.02 | 0.07 | 0.10 | 0.89 |
| 2.5 | LogGP (additive) | 0.02 | 0.10 | 0.16 | 1.05 |
| 2.5 | TangentGP (linear, additive) | 5.7e-04 | 0.01 | 0.35 | 0.10 |
| 2.5 | TangentGP (linear, full) | 5.7e-04 | 0.01 | 1.00 | 0.11 |
