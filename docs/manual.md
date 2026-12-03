# HistFactory v2: A Geometric, Differentiable Framework for Binned Statistical Models with JAX and `evermore`

*A structural mirror and modern geometric extension of CERN-OPEN-2012-016 (Cranmer, Lewis, Moneta, Shibata, Verkerke, 2012).*

---

## Contents

1. [Introduction](#1-introduction)
   - 1.1 [Preliminaries](#11-preliminaries)
   - 1.2 [Generalizations and Use-Cases](#12-generalizations-and-use-cases)
2. [The Likelihood Template](#2-the-likelihood-template)
   - 2.1 [Index Convention](#21-index-convention)
   - 2.2 [The Template and Fisher-Rao Orthogonal Decomposition](#22-the-template-and-fisher-rao-orthogonal-decomposition)
   - 2.2.1 [Incorporating Monte Carlo Statistical and Epistemic Template Uncertainty](#221-incorporating-monte-carlo-statistical-and-epistemic-template-uncertainty)
   - 2.2.2 [Statistical Soundness, Caveats, and Choosing an Epistemic Propagation Mode](#222-statistical-soundness-caveats-and-choosing-an-epistemic-propagation-mode)
3. [Using HistFactory v2 (`ambientfisher` + `evermore`)](#3-using-histfactory-v2-ambientfisher--evermore)
   - 3.1 [Composable Modifier Architecture](#31-composable-modifier-architecture)
   - 3.2 [Normalization Conventions](#32-normalization-conventions)
   - 3.3 [Usage with JAX Autodiff and Optimizers](#33-usage-with-jax-autodiff-and-optimizers)
4. [Interpolation & Constraints](#4-interpolation--constraints)
   - 4.1 [Interpolation Options](#41-interpolation-options)
   - 4.1.1 [Defaults in HistFactory v2](#411-defaults-in-histfactory-v2)
   - 4.2 [Constraint Terms (+ global observables and nuisance parameter priors)](#42-constraint-terms--global-observables-and-nuisance-parameter-priors)
   - 4.2.1 [Consistent Bayesian and Frequentist Modeling](#421-consistent-bayesian-and-frequentist-modeling)
   - 4.2.2 [Options for Constraint Terms](#422-options-for-constraint-terms)
5. [Examples](#5-examples)
   - 5.1 [A Simple Multi-Sample Example with Correlated Norm and Shape Systematics](#51-a-simple-multi-sample-example-with-correlated-norm-and-shape-systematics)
   - 5.2 [Horizontal Peak-Shift Fit and Multi-Point Surrogate Example](#52-horizontal-peak-shift-fit-and-multi-point-surrogate-example)
6. [Declarative Model Schema (JSON Format)](#6-declarative-model-schema-json-format)
7. [API Reference Entries](#7-api-reference-entries)
8. [Appendix A: Mathematical Notation and Symbol Glossary](#8-appendix-a-mathematical-notation-and-symbol-glossary)

---

## 1. Introduction

The original **HistFactory** (CERN-OPEN-2012-016) introduced a modular blueprint for constructing parametrized binned probability models in RooFit/RooStats from template histograms organized in XML. As noted in Section 4.1 of CERN-OPEN-2012-016:

> *"In the future the HistFactory may support other types of shape interpolation, but as of ROOT 5.32 the shape interpolation is a 'vertical' style interpolation that is treated independently per-bin."*

**HistFactory v2** (prototyped in `ambientfisher` on top of `evermore`, `flax.nnx`, and JAX) fulfills that vision while preserving the exact conceptual modularity of CERN-OPEN-2012-016. Rather than modifying bin counts additively in Euclidean space, HistFactory v2 exploits the **exact orthogonal Fisher-Rao decomposition** of the Poisson histogram manifold into total yield (`NormSys` / `OverallSys`) and unit-norm shape (`HistoSys`), providing:
- non-negative ($P_b \ge 0$), exact-unit-sum shape morphing on the $(B-1)$-dimensional unit Hellinger sphere $S^{B-1} = \{q \in \mathbb{R}^B : \|q\|_2 = 1\}$ (`GeodesicMultiShapeModifier`) with global $C^2$ continuity (continuous value, first, and second derivatives) and constant radial Fisher-Rao extrapolation speed;
- smooth, JAX-differentiable 1D optimal-transport shape morphing (`WassersteinShapeEffect`) for horizontal peak translations whose shift-to-width ratio satisfies $\Delta/\sigma \gtrsim 0.7$ (where $\Delta$ is the peak displacement and $\sigma$ is the nominal peak width);
- non-parametric rank-$r$ Tangent-Space Gaussian Process (GP) surrogates (`TangentGPModifier`) for off-axis/Latin-hypercube anchor meshes, finite-MC noisy templates, and epistemic uncertainty quantification (where $r$ is the effective tangent-subspace dimension);
- two complementary epistemic uncertainty propagation mechanisms: **coherent rank-$r$ tangent-space nuisance modes** (`epistemic_parameters`) and a **closed-form diagonal Barlow–Beeston–Laplace marginalized Poisson likelihood** (`epistemic_poisson_nll`), with coherent Hessians subject to the positive-variance condition in Section 2.2.1.

### 1.1 Preliminaries

Consider a single channel with discriminating observable $x$, one signal sample with total expected yield $S$ and normalized shape probability density $f_{\mathrm{S}}(x)$ ($\int f_{\mathrm{S}}(x)\,dx = 1$), one background sample with total expected yield $B$ and normalized shape density $f_{\mathrm{B}}(x)$, and dimensionless signal strength parameter of interest (POI) $\mu$. For an observed dataset $\{x_1, \dots, x_n\}$ of $n$ events, the marked Poisson probability model is
$$\mathcal{P}(\{x_1, \dots, x_n\} \mid \mu) = \operatorname{Pois}(n \mid \mu S + B)\prod_{e=1}^{n}\frac{\mu S f_{\mathrm{S}}(x_e) + B f_{\mathrm{B}}(x_e)}{\mu S + B}, \tag{1}$$
where $\operatorname{Pois}(n \mid \nu) = \nu^n e^{-\nu} / n!$ is the Poisson probability mass function with mean $\nu > 0$. Taking the negative logarithm yields the extended negative log-likelihood
$$-\ln L(\mu) = (\mu S + B) + \ln n! - \sum_{e=1}^{n}\ln\!\bigl[\mu S f_{\mathrm{S}}(x_e) + B f_{\mathrm{B}}(x_e)\bigr]. \tag{2}$$
For binned template histograms $\nu_b^{\mathrm{sig}}$ and $\nu_b^{\mathrm{bkg}}$ indexed by $b \in \{1,\dots,B_{\text{bins}}\}$ with bin widths $\Delta_b > 0$ (denoting the bin index of event $e$ by $b_e$), the piecewise-constant densities satisfy
$$f_{\mathrm{S}}(x_e) = \frac{\nu_{b_e}^{\mathrm{sig}}}{S\,\Delta_{b_e}} = \frac{P_{b_e}^{\mathrm{sig}}}{\Delta_{b_e}}, \qquad f_{\mathrm{B}}(x_e) = \frac{\nu_{b_e}^{\mathrm{bkg}}}{B\,\Delta_{b_e}} = \frac{P_{b_e}^{\mathrm{bkg}}}{\Delta_{b_e}}, \tag{3}$$
where $S = \sum_b \nu_b^{\mathrm{sig}}$, $B = \sum_b \nu_b^{\mathrm{bkg}}$, and $P_b^{\mathrm{sig}}, P_b^{\mathrm{bkg}} \in [0, 1]$ are discrete bin shape probabilities summing to unity ($\sum_b P_b = 1$). Grouping events into observed bin counts $n_b$ gives the binned Poisson likelihood (up to the data-only multinomial combinatorial constant $\mathcal{N}_{\text{comb}} = n! / \prod_b n_b!$):
$$\mathcal{P}(\{n_b\} \mid \mu) = \mathcal{N}_{\text{comb}} \prod_{b=1}^{B_{\text{bins}}} \operatorname{Pois}\!\bigl(n_b \mid \mu \nu_b^{\mathrm{sig}} + \nu_b^{\mathrm{bkg}}\bigr). \tag{4}$$
*(From Section 2 onward, $B_c$ or $B$ denotes the number of histogram bins rather than background yield; complete symbol definitions are collected in [Appendix A](#8-appendix-a-mathematical-notation-and-symbol-glossary).)*

### 1.2 Generalizations and Use-Cases

HistFactory v2 retains every requirement of CERN-OPEN-2012-016 Section 1.2 (multiple samples, unconstrained rate factors, constrained normalization and coherent shape systematics, bin-by-bin MC statistical errors, data-driven control regions, multi-channel combinations, and reparametrization) and adds four geometric and computational requirements:
- **Exact shape–norm orthogonality:** Coherent shape modifiers preserve $\sum_b P_{csb}(\boldsymbol{\alpha}) \equiv 1$ identically under composition, preventing yield leakage into `OverallSys`/`NormFactor`.
- **Non-negativity and global $C^2$ smoothness:** Expected yields remain non-negative ($P_b \ge 0$ for geodesic morphing; strictly positive $P_b > 0$ for `Wasserstein` and `C2NormEffect`) without ad-hoc `max(0)` clipping, yielding smooth second derivatives for Newton/BFGS/Minuit Hessians.
- **Pluggable shape geometry:** Support both intrinsic spherical Fisher-Rao (`Geodesic`), 1D horizontal optimal transport (`Wasserstein`), and non-parametric multi-anchor surrogates (`TangentGP`) behind one modifier algebra.
- **End-to-end JAX differentiability and epistemic awareness:** Full `jit`/`grad`/`hessian` support across all modifiers, plus principled propagation of template interpolation variance into the likelihood.

| Variation Type | Constrained | Unconstrained |
|---|---|---|
| **Normalization Variation** | `OverallSys` / `C2NormEffect` ($\eta_{cs}$) | `NormFactor` ($\phi_p$) |
| **Coherent Shape Variation (Vertical / $N$-D)** | `GeodesicMultiShapeModifier` ($P_{csb} \in \Delta^{B-1}$) | — |
| **Coherent Shape Variation (1D Horizontal OT)** | `WassersteinMultiShapeModifier` ($P_{csb} \in \Delta^{B-1}$) | — |
| **Multi-Anchor Surrogate (Shape + Yield)** | `TangentGPModifier` ($P_{csb}, Y_{cs}, \sigma_{\mathrm{GP},csb}^2$) | — |
| **Bin-by-Bin Variation** | `ShapeSys`, `StatError`, `EpistemicLaplace` ($\gamma_{cb}$) | `ShapeFactor` ($\gamma_{csb}$) |

*Table 1: Conceptual building blocks of HistFactory v2, extending Table 1 of CERN-OPEN-2012-016.*

---

## 2. The Likelihood Template

### 2.1 Index Convention

Following CERN-OPEN-2012-016, a *channel* denotes a disjoint event-selection region and a *sample* denotes a set of scattering processes summed incoherently:
- $e \in \text{events}$, $b \in \{1,\dots,B_c\}$ (bins of channel $c$, with $B_c$ total bins; abbreviated $B$ in single-channel equations), $c \in \text{channels}$, $s \in \text{samples}$, $p \in \text{parameters}$.
- Parameter subsets:
  - $\mathbb{N} = \{\phi_p\}$: unconstrained normalization factors (`NormFactor`, including POIs such as $\mu$), with $\mathbb{N}_{cs} \subseteq \mathbb{N}$ denoting those acting on sample $s$ in channel $c$;
  - $\mathbb{S} = \{\alpha_p\}_{p=1}^K$: constrained systematic nuisance parameters collected into the vector $\boldsymbol{\alpha} = (\alpha_1, \dots, \alpha_K)^\top \in \mathbb{R}^K$, driving `OverallSys`/`C2NormEffect` and coherent `Geodesic`/`Wasserstein`/`TangentGP` shape modifiers;
  - $\mathbf{\Gamma} = \{\gamma_{cb}\}$ or $\{\gamma_{csb}\}$: constrained bin-by-bin `StatError`/`ShapeSys` or diagonal epistemic scale nuisances;
  - $\mathbb{E} = \{z_j\}_{j=1}^E$: optional unit-normal coherent epistemic GP nuisance parameters (`epistemic_parameters`, Section 2.2.1).
- Probability spaces: $\Delta^{B-1} = \{P \in \mathbb{R}_{\ge 0}^B : \sum_{b=1}^B P_b = 1\}$ denotes the $(B-1)$-dimensional probability simplex; $S^{B-1} = \{q \in \mathbb{R}^B : \|q\|_2 = 1\}$ denotes the unit sphere in $\mathbb{R}^B$ under the Euclidean $\ell_2$ norm $\|q\|_2 = (\sum_{b=1}^B q_b^2)^{1/2}$; and $S_+^{B-1} = \{q \in S^{B-1} : q_b \ge 0\;\forall b\}$ denotes its non-negative orthant.
- Greek letters denote model parameters; Roman letters denote observables, bin counts, and auxiliary measurements.

### 2.2 The Template and Fisher-Rao Orthogonal Decomposition

In bin-product form, the full HistFactory v2 probability model is
$$\mathcal{P}(n_{cb}, a_p \mid \phi_p, \alpha_p, \gamma_{cb}) = \prod_{c \in \text{channels}} \prod_{b=1}^{B_c} \operatorname{Pois}\!\bigl(n_{cb} \mid \nu_{cb}\bigr) \cdot G(L_0 \mid \lambda, \Delta_L) \cdot \prod_{p \in \mathbb{S} + \mathbf{\Gamma}} f_p(a_p \mid \alpha_p), \tag{5}$$
where $n_{cb}$ is the observed event count in bin $b$ of channel $c$, $G(L_0 \mid \lambda, \Delta_L)$ is the Gaussian luminosity constraint (with nominal measured luminosity $L_0$, true luminosity parameter $\lambda$, and absolute uncertainty $\Delta_L$), and $f_p(a_p \mid \alpha_p)$ is the auxiliary-measurement constraint PDF for nuisance parameter $\alpha_p$ with global observable $a_p$. The total expected count in bin $b$ of channel $c$ sums over samples $s$, $\nu_{cb} = \sum_s \nu_{csb}$, and each sample expectation factorizes as
$$\nu_{csb}(\phi_p, \alpha_p, \gamma_{cb}) \;=\; \lambda_{cs}\,\gamma_{cb}\,\phi_{cs}\,\eta_{cs}(\boldsymbol{\alpha})\,\sigma_{csb}(\boldsymbol{\alpha}), \qquad \phi_{cs} = \prod_{p \in \mathbb{N}_{cs}} \phi_p, \tag{6}$$
where $\lambda_{cs}$ equals $\lambda$ if sample $s$ is normalized by theory (and $1$ otherwise), $\gamma_{cb}$ is the bin-by-bin statistical/shape scale factor, $\phi_{cs}$ is the product of unconstrained rate factors, $\eta_{cs}(\boldsymbol{\alpha}) > 0$ is the product of constrained normalization systematics, and $\sigma_{csb}(\boldsymbol{\alpha}) \ge 0$ is the shape-morphed sample histogram prior to rate scaling.

#### Upgrade from HistFactory v1: Exact Orthogonal Factorization of $\sigma_{csb}(\boldsymbol{\alpha})$
In HistFactory v1, $\sigma_{csb}(\boldsymbol{\alpha}) = \sigma_{csb}^0 + \sum_p I(\alpha_p; \sigma_{csb}^0, \sigma_{pcsb}^+, \sigma_{pcsb}^-)$ (with nominal template $\sigma_{csb}^0$, $\pm 1\sigma$ variation templates $\sigma_{pcsb}^\pm$, and additive interpolator $I$) mixes shape and total yield additively. In HistFactory v2, write any positive sample histogram $\sigma_{csb} = Y_{cs} P_{csb}$ in terms of total yield $Y_{cs} = \sum_{b=1}^{B_c} \sigma_{csb} > 0$ and unit-sphere square-root shape $q_{csb} = \sqrt{P_{csb}} \in S_+^{B_c - 1}$ ($\sum_{b=1}^{B_c} q_{csb}^2 = 1$). Because $\sum_b q_{csb}\,dq_{csb} = \tfrac{1}{2} d(\sum_b q_{csb}^2) \equiv 0$, the Poisson Fisher-Rao metric splits **orthogonally** (zero cross-term between $dY_{cs}$ and $dq_{cs}$):
$$\sum_{b=1}^{B_c} \frac{d\sigma_{csb}^2}{\sigma_{csb}} \;=\; \underbrace{\frac{dY_{cs}^2}{Y_{cs}}}_{\text{Yield } (\eta_{cs})} \;+\; \underbrace{4 Y_{cs} \|dq_{cs}\|_2^2}_{\text{Shape } (P_{csb})}. \tag{7}$$
HistFactory v2 therefore separates nominal total yield $Y_{cs}^0 = \sum_b \sigma_{csb}^0$ from pure shape probability $P_{csb}(\boldsymbol{\alpha}) \in \Delta^{B_c - 1}$:
$$\sigma_{csb}(\boldsymbol{\alpha}) \;=\; Y_{cs}^0 \, P_{csb}(\boldsymbol{\alpha}), \qquad \sum_{b=1}^{B_c} P_{csb}(\boldsymbol{\alpha}) \equiv 1, \quad P_{csb}(\boldsymbol{\alpha}) \ge 0. \tag{8}$$
When the same nuisance parameter $\alpha_p$ appears in both `C2NormEffect` ($\eta_{cs}$) and a shape modifier ($P_{csb}$), total yield is governed exclusively by $\lambda_{cs}\phi_{cs}Y_{cs}^0\eta_{cs}(\boldsymbol{\alpha})$ and shape exclusively by $P_{csb}(\boldsymbol{\alpha})$, with zero cross-talk.

### 2.2.1 Incorporating Monte Carlo Statistical and Epistemic Template Uncertainty

CERN-OPEN-2012-016 Section 2.2.1 introduces the **Barlow–Beeston-lite** treatment for finite Monte Carlo statistics in bin $b$, using one shared nuisance scale factor $\gamma_b > 0$ per bin with Poisson auxiliary constraint $\operatorname{Pois}(m_b \mid \gamma_b \tau_b)$ (where $m_b$ is the auxiliary observed MC count, nominally $m_b = \tau_b$, and $\tau_b = (\nu_b^{\mathrm{MC}} / \delta_b^{\mathrm{MC}})^2$ is the effective MC count for MC-limited expectation $\nu_b^{\mathrm{MC}}$ with absolute MC uncertainty $\delta_b^{\mathrm{MC}}$, alongside any fixed-template expectation $\nu_b^{\text{fixed}}$):
$$\operatorname{Pois}\!\bigl(n_b \mid \nu_b^{\text{fixed}}(\boldsymbol{\alpha}) + \gamma_b \nu_b^{\mathrm{MC}}(\boldsymbol{\alpha})\bigr)\,\operatorname{Pois}(m_b \mid \gamma_b \tau_b), \tag{9}$$
whose conditional maximum-likelihood estimate (MLE) $\hat{\hat{\gamma}}_b(\boldsymbol{\alpha})$ at fixed $\boldsymbol{\alpha}$ solves a closed-form quadratic (Eqs. 10–13 of CERN-OPEN-2012-016). *(Implementation note: the pinned `evermore.staterror.StatErrors` modifier implements a Gaussian-constrained linear scale factor $\gamma_b = 1 + \alpha_b / \sqrt{\tau_b}$ with $\alpha_b \sim \mathcal{N}(0, 1)$, which matches Eq. (9) asymptotically for $\tau_b \gg 1$ but differs in sparse MC bins with $\tau_b \sim O(1)$ and can become negative for $\alpha_b < -\sqrt{\tau_b}$. Analyses with sparse MC bins requiring Eq. (9) verbatim should attach an explicit Poisson auxiliary term $\operatorname{Pois}(m_b \mid \gamma_b \tau_b)$ with $\gamma_b > 0$.)*

#### HistFactory v2 Extension: Two Mechanisms for GP Epistemic Template Uncertainty
When a non-parametric surrogate (`TangentGPModifier`, Section 4.1) interpolates templates between simulated MC anchors, its posterior carries **epistemic interpolation uncertainty** that is minimal at noise-free anchors (up to numerical Cholesky jitter $\epsilon_{\text{jit}}$; Section 4.1) and grows between or outside them. HistFactory v2 provides **two distinct mechanisms** for propagating this uncertainty into inference, with importantly different statistical properties:

---

##### Mechanism A: Coherent Low-Rank Tangent-Space Nuisance Modes (`epistemic_parameters`, Recommended Default for Correlated / Fine-Binned Shapes)
Rather than treating bin uncertainties independently, `TangentGPModifier` exposes the $r$-dimensional orthonormal tangent basis $U \in \mathbb{R}^{B\times r}$ and latent posterior standard deviations $\sigma_{c,j}(\boldsymbol{\alpha}) \ge 0$ ($j = 1, \dots, r$) — plus optional log-yield posterior standard deviation $\sigma_\ell(\boldsymbol{\alpha}) \ge 0$ when `mode="full"` and `yield_mode="log_gp"`. Introducing $E = r$ (or $r+1$) unit-normal latent nuisance parameters $\mathbf{z} = (z_1, \dots, z_E)^\top \sim \mathcal{N}(\mathbf{0}, I_E)$ (`evm.NormalParameter`), the perturbed tangent coordinates and log-yield are
$$c_{\text{eff}, j}(\boldsymbol{\alpha}, \mathbf{z}) = \mu_{c,j}(\boldsymbol{\alpha}) + \sigma_{c,j}(\boldsymbol{\alpha})\,z_j \quad (j=1,\dots,r), \qquad \ell_{\text{eff}}(\boldsymbol{\alpha}, \mathbf{z}) = \mu_\ell(\boldsymbol{\alpha}) + \sigma_\ell(\boldsymbol{\alpha})\,z_{r+1}, \tag{10a}$$
which are pushed through the spherical exponential map and exponential yield map:
$$P_{\text{eff}}(\boldsymbol{\alpha}, \mathbf{z}) = \Bigl[\operatorname{Exp}_{q_0}\!\bigl(U\,\mathbf{c}_{\text{eff}}(\boldsymbol{\alpha}, \mathbf{z})\bigr)\Bigr]^2 \in \Delta^{B-1}, \qquad \nu_{\text{eff}}(\boldsymbol{\alpha}, \mathbf{z}) = \exp\!\bigl(\ell_{\text{eff}}(\boldsymbol{\alpha}, \mathbf{z})\bigr)\,P_{\text{eff}}(\boldsymbol{\alpha}, \mathbf{z}), \tag{10b}$$
paired with standard unit-Gaussian constraints $\prod_{j=1}^E G(a_j^{\mathrm{ep}} \mid z_j, 1)$ (nominal global observables $a_j^{\mathrm{ep}} = 0$). Because all perturbations act in tangent space *before* $\operatorname{Exp}_{q_0}$, Mechanism A guarantees **exact bin-to-bin covariance** (e.g., peak-up $\Rightarrow$ tails-down via $\sum_b P_{\text{eff}, b} \equiv 1$), **non-negativity ($P_{\text{eff}, b} = q_b^2 \ge 0$, even in empty/low-count bins, touching zero only at an orthant crossing)**, and **exact compatibility with standard frequentist profile-likelihood machinery** using only $E \ll B$ extra nuisances (analogous to PCA/eigenvector systematics in ATLAS/CMS).

At an exact training point with `noise=jitter=0`, the latent standard deviation is zero and all coherent shifts vanish. For nonzero $z_j$ the standard deviation can grow as $|\alpha-\alpha_i|$, giving a cusp. A smooth coherent Hessian requires numerically resolved positive posterior variance, as provided by the default regularization.

---

##### Mechanism B: Diagonal Barlow–Beeston–Laplace Marginalization (`epistemic_poisson_nll(..., mode="laplace")`)
When an analytic bin-by-bin likelihood without extra outer nuisance parameters is preferred, `TangentGPModifier.predict_with_var` projects the GP covariance to a per-bin epistemic variance $\sigma_{\mathrm{GP}, b}^2(\boldsymbol{\alpha})$ (Eq. 19) on the total expected count $\nu_b = \mu S_b + B_b(\boldsymbol{\alpha})$. Modeling the unknown true bin expectation as $\tilde\nu_b = \gamma_b \nu_b$ with independent bin-wise Gaussian prior $\gamma_b \sim \mathcal{N}(1, \delta_b^2(\boldsymbol{\alpha}))$, where $\delta_b(\boldsymbol{\alpha}) = \sigma_{\mathrm{GP}, b}(\boldsymbol{\alpha}) / \nu_b$ is the relative epistemic standard deviation, the hierarchical marginal likelihood of bin $b$ is
$$p(n_b \mid \nu_b, \delta_b) = \int_0^\infty \operatorname{Pois}(n_b \mid \gamma_b \nu_b)\,\mathcal{N}(\gamma_b \mid 1, \delta_b^2)\,d\gamma_b, \tag{10c}$$
whose joint log-integrand (up to bin-data constants and $-\tfrac{1}{2}\ln(2\pi\delta_b^2)$) is
$$\mathcal{L}_b(\gamma_b) = n_b \ln(\gamma_b \nu_b) - \gamma_b \nu_b - \frac{(\gamma_b - 1)^2}{2\delta_b^2}. \tag{10d}$$
Because $\mathcal{L}_b''(\gamma_b) = -n_b/\gamma_b^2 - \delta_b^{-2} < 0$, $\mathcal{L}_b$ is strictly concave on $\gamma_b > 0$. Setting $\partial\mathcal{L}_b / \partial\gamma_b = 0$ yields the unique closed-form conditional mode (eliminating all $B$ auxiliary $\gamma_b$ parameters analytically from the outer optimizer):
$$\hat{\gamma}_b(\nu_b, \delta_b) = \frac{1 - \nu_b\delta_b^2 + \sqrt{(1 - \nu_b\delta_b^2)^2 + 4 n_b \delta_b^2}}{2}. \tag{11}$$
Applying the 1D Laplace approximation around $\hat{\gamma}_b$ to Eq. (10c) for populated bins ($n_b > 0$) and evaluating Eq. (10c) **analytically in closed form** for empty bins ($n_b = 0$) gives the **Laplace-marginalized epistemic deviance** (`mode="laplace"`):
$$2\,\mathrm{NLL}_{\text{Laplace}}(\mu, \boldsymbol{\alpha}) = \sum_{b:\,n_b > 0}\!\left[2\Bigl(\hat{\gamma}_b\nu_b - n_b + n_b\ln\frac{n_b}{\hat{\gamma}_b\nu_b}\Bigr) + \frac{(\hat{\gamma}_b - 1)^2}{\delta_b^2} + \ln\!\Bigl(1 + \frac{n_b\delta_b^2}{\hat{\gamma}_b^2}\Bigr)\right] + \sum_{b:\,n_b = 0} d_0(\nu_b, \delta_b), \tag{12a}$$
where the exact empty-bin marginal deviance $d_0(\nu_b, \delta_b) = -2\ln p(n_b = 0 \mid \nu_b, \delta_b)$ integrates $\int_0^\infty e^{-\gamma_b\nu_b}\mathcal{N}(\gamma_b\mid 1,\delta_b^2)\,d\gamma_b$ exactly:
$$d_0(\nu_b, \delta_b) = \begin{cases}
2\nu_b, & \delta_b = 0, \\
2\nu_b - \nu_b^2\delta_b^2 - 2\ln\Phi\!\left(\dfrac{1 - \nu_b\delta_b^2}{\delta_b}\right), & 0 < \nu_b\delta_b^2 \le 1, \\[8pt]
\dfrac{1}{\delta_b^2} - 2\ln\!\left[\tfrac{1}{2}\operatorname{erfcx}\!\left(\dfrac{\nu_b\delta_b^2 - 1}{\sqrt{2}\,\delta_b}\right)\right], & \nu_b\delta_b^2 > 1,
\end{cases} \tag{12b}$$
with $\operatorname{erfcx}(u) = e^{u^2}\operatorname{erfc}(u)$ the scaled complementary error function (evaluated via a 5-term asymptotic series for $u \ge 20$).
- **Why the Laplace Occam determinant and exact empty-bin branch are both essential:** Unlike fixed MC `StatError` where $\tau_b$ is constant, $\delta_b(\boldsymbol{\alpha})$ varies with $\boldsymbol{\alpha}$ (growing away from anchors). Pure profiling without a normalization determinant (`mode="profile"`) suffers from a variance-inflation loophole where the optimizer lowers the NLL by inflating $\delta_b(\boldsymbol{\alpha})$. For $n_b > 0$, the Laplace Occam determinant $\ln(1 + n_b\delta_b^2/\hat{\gamma}_b^2)$ — from $-\mathcal{L}_b''(\hat{\gamma}_b) = \delta_b^{-2}(1 + n_b\delta_b^2/\hat{\gamma}_b^2)$ — closes this loophole. For $n_b = 0$, the naive boundary-clamped Laplace term drops the integration boundary at $\gamma_b = 0$ and decays monotonically toward zero as $\delta_b \to \infty$; Eq. (12b) replaces it with the exact 1D marginal, which legitimately softens data–model tension ($n_b = 0 < \nu_b$) at moderate $\delta_b$ (decreasing from $2\nu_b$ near $\delta_b = 0$ as $2\nu_b - \nu_b^2\delta_b^2$) before turning upward and diverging as $2\ln(\sqrt{2\pi}\,\nu_b\delta_b) \to +\infty$ for large $\delta_b$—preventing unbounded variance gaming while staying $C^\infty$-smooth across both $\delta_b = 0$ (exact second derivative) and $\nu_b\delta_b^2 = 1$ (no `sqrt'(0)` NaN gradient).
- **Zero-variance stability:** For $n_b > 0$, $\hat{\gamma}_b > 0$ satisfies $(\hat{\gamma}_b - 1)/\delta_b^2 = n_b/\hat{\gamma}_b - \nu_b$, so the quadratic penalty rewrites identically as $\delta_b^2(n_b/\hat{\gamma}_b - \nu_b)^2$ with no $0/0$ singularity as $\delta_b \to 0$ (reducing smoothly to exact Poisson deviance at anchor points). In `mode="profile"`, empty bins compute $\hat{\gamma}_b = \max(1 - \nu_b\delta_b^2, 0)$ directly without differentiating $\sqrt{0}$ at $\nu_b\delta_b^2 = 1$.

### 2.2.2 Statistical Soundness, Caveats, and Choosing an Epistemic Propagation Mode

While Eq. (12) is mathematically grounded as a Laplace approximation to the hierarchical Poisson–Gaussian integral (Eq. 10c), practitioners should account for **three genuine statistical caveats** before choosing between Mechanism A and Mechanism B:

1. **Diagonal bin-independence and $O(B)$ anchor-attraction bias (Mechanism B only):**
   Eq. (12) treats $\gamma_1, \dots, \gamma_B$ as **mutually independent across bins**. In reality, a rank-$r$ Tangent-Space GP induces strong bin-to-bin correlations (both from the unit-sum constraint $\sum_b P_b = 1$ and from global log-yield uncertainty). Ignoring off-diagonal bin covariance has two consequences when $B \gg r$:
   - *Variance under-propagation on coherent modes:* independent bin fluctuations can partially average down as $\sim 1/\sqrt{B}$ relative to a coherent shape shift.
   - *Anchor-attraction bias:* summing $B$ independent Occam terms $\sum_{b=1}^B \ln(1 + n_b\delta_b^2/\hat{\gamma}_b^2)$ penalizes moving away from training anchors $O(B/r)$ times more strongly than the true $r$-dimensional GP covariance warrants, potentially pulling $\hat{\boldsymbol{\alpha}}$ back toward anchor points in fine-binned channels.
   *Remedy:* Use **Mechanism A** (`epistemic_parameters`) whenever bin-to-bin correlations or large bin counts ($B \gg r$) are important.

2. **Bayesian epistemic prior vs. frequentist coverage guarantee (Both mechanisms):**
   A GP posterior variance $\sigma_{\mathrm{GP}, b}^2(\boldsymbol{\alpha})$ is a **Bayesian prior statement** conditioned on the chosen kernel, lengthscale, and training design — not a distribution-free frequentist guarantee against arbitrary model misspecification.
   - When the true physical variation lies *in-span* of the GP prior (smooth nonlinearity along sampled directions), epistemic propagation protects frequentist coverage well (in [prototype.ipynb](../prototype.ipynb)'s full joint frequentist ensemble of 40 toys fluctuating both physical and epistemic auxiliaries with $40/40$ PD-Hessian fits, 68%/95% coverage rises from `75%/95%` to `82%/97%` with `BB Laplace`, while coherent rank-$r$ gives `57%/95%`).
   - When the true physics contains an **unseen interaction orthogonal to the anchor design** (e.g., a $\alpha_1\alpha_2$ cross-term when only axis-aligned star anchors were simulated), GP variance softens under-coverage (`42%` $\to$ `72%` at 95% CL) because the GP has zero information along the unobserved cross-direction; **only adding off-axis anchors removes the bias** (restoring `65%/93%` coverage).

3. **Low-count Gaussian support approximation (Mechanism B only):**
   As in classic Gaussian Barlow–Beeston-lite, placing a Gaussian prior directly on $\gamma_b$ assigns non-zero prior mass to $\gamma_b \le 0$ whenever $\delta_b(\boldsymbol{\alpha}) \gtrsim 1$ (very low-count tail bins with large relative uncertainty). In Eq. (10c), integrating over $\gamma_b \in (0, \infty)$ leaves this prior unnormalized by $\Phi(1/\delta_b) \in (\tfrac{1}{2}, 1]$, which bounds the difference to at most $2\ln 2$ while ensuring Eq. (12b) diverges as $2\ln(\sqrt{2\pi}\,\nu_b\delta_b)$ for large $\delta_b$. **Mechanism A** avoids the $\gamma_b \le 0$ support issue completely because perturbations live in $T_{q_0} S^{B-1}$ and map into $S^{B-1}$ via $\operatorname{Exp}_{q_0}$ (guaranteeing $P_b = q_b^2 \ge 0$).

*(Note on Mechanism A profiling: when $\mathbf{z}$ is profiled simultaneously with $\boldsymbol{\alpha}$ inside a pure frequentist profile likelihood, $\sigma_{c,j}(\boldsymbol{\alpha})$ still varies with $\boldsymbol{\alpha}$ without an explicit $\ln\det$ term on $\boldsymbol{\alpha}$; however, because $r \ll B$ coherent modes cannot absorb arbitrary bin-by-bin Poisson fluctuations, this effect is far milder than per-bin profiling and vanishes identically when $\mathbf{z}$ is marginalized or evaluated in a toy ensemble.)*

| Regime / Use Case | Recommended Epistemic Mode | Reason |
|---|---|---|
| Fine-binned ($B \gg r$), strongly correlated shape GP, or low-count tails | **Mechanism A:** `TangentGPModifier(..., epistemic_parameters=z_params)` | Exact bin-to-bin covariance, non-negativity ($P_b \ge 0$), only $E \ll B$ extra nuisances, no $O(B)$ anchor attraction |
| Coarse-binned ($B \sim O(10\text{--}25)$), quick closed-form likelihood without extra NPs | **Mechanism B:** `epistemic_poisson_nll(..., mode="laplace")` | Eliminates nuisance parameters analytically; Occam log-det prevents variance-inflation loophole |
| Exact / noiseless parametric templates (`Geodesic`, `Wasserstein`) | `epistemic_poisson_nll(..., mode="none")` | Standard exact binned Poisson deviance |

*Table 1b: Practical selection guide for epistemic template uncertainty propagation in HistFactory v2.*

---

## 3. Using HistFactory v2 (`ambientfisher` + `evermore`)

### 3.1 Composable Modifier Architecture

Where HistFactory v1 serialized channels and samples into XML files compiled into a `RooWorkspace` by `hist2workspace`, HistFactory v2 represents models directly as composable **Flax NNX / JAX pytrees** compatible with `evermore`:

![Object diagram of the prototype JSON. The root contains measurement settings and channels. Each channel holds samples, and each sample has a list of rate modifiers and at most one joint shape modifier.](figures/composable_modifiers.svg)

**Figure 3.1a.** Arrows connect fields to the objects they contain in the proposed declarative JSON design specification ([Section 6](#6-declarative-model-schema-json-format); no JSON loader is implemented yet—current models are assembled in Python). The shape object shown uses geodesic interpolation; the same slot can hold a Wasserstein modifier for ordered 1D bins or a tangent-space GP for multi-anchor templates.

<details>
<summary>Modifier API reference</summary>

```text
Measurement (POIs, GlobalObservables, ConstraintTerms)
 └── Channel (name, observed_counts, bin_edges)
      └── Sample (name, nominal_hist, normalize_by_theory)
           ├── Rate / Norm Modifiers (offset = 0, scale = factor)
           │    ├── evm.Parameter.scale()              [NormFactor / POI]
           │    └── evm.Modifier(p, C2NormEffect)      [OverallSys / NormSys]
           ├── Joint Shape Modifier (ONE per sample; applies Y0*P)
           │    ├── GeodesicMultiShapeModifier         [Default vertical / N-D HistoSys]
           │    ├── WassersteinMultiShapeModifier      [Opt-in 1D horizontal OT HistoSys]
           │    └── TangentGPModifier                  [Opt-in multi-anchor / noisy GP]
           └── Bin-by-Bin / Epistemic Terms
                ├── evm.staterror.StatErrors           [Gaussian linear MC StatError; see §2.2.1]
                └── epistemic_poisson_nll(..., "laplace") [Diagonal epistemic variance]
```

</details>

**Composition invariant (`@`):** In `evermore`, `ApplyFn` evaluates $\text{scale} \odot (\nu_0 + \text{offset})$, and `Compose` (`@`) multiplies scales while summing offsets. For a depleted Wasserstein bin the modifier uses offset $Y_0-h_b$ and scale $P_b$ so the small residual yield survives floating-point evaluation. Consequently, composing **one joint shape modifier** per sample with any number of `C2NormEffect`, `AsymmetricExponential`, and POI `scale()` modifiers via `@` produces $\mu(\boldsymbol{\alpha})\,Y(\boldsymbol{\alpha})\,P(\boldsymbol{\alpha})$ identically — even when the exact same `evm.NormalParameter` drives both norm and shape, and even when nominal bins contain zeros. *(Do not compose two separate single-NP shape modifiers via `@`, as summing their offsets reverts to additive bin morphing.)*

<details>
<summary>Worked histogram example</summary>

![Three histograms compare the same nominal template with rate only, shape only, and both effects. Their modified totals are 125, 100, and 125 events, respectively.](figures/modifier_composition_example.svg)

**Figure 3.1b.** A constructed seven-bin example evaluated with `C2NormEffect` and `GeodesicMultiShapeModifier`. At the up anchor ($\alpha=+1$), the rate factor is 1.25. The shape modifier transfers events into the initially empty seventh bin while preserving the 100-event total. Composing both modifiers recovers the full 125-event up template, including 7.5 expected events in bin seven.

</details>

### 3.2 Normalization Conventions

All three normalization conventions of CERN-OPEN-2012-016 Section 3.2 (Option 1: `Lumi` in $\text{fb}^{-1}$ with histograms in $\text{fb}$; Option 2: `Lumi=1`, unit-normalized histograms, expected yields in `NormFactor`; Option 3: `Lumi=1`, histograms in expected event counts) remain fully supported. Because every HistFactory v2 shape modifier normalizes its inputs to unit shape $P_{csb}$ and rescales by $Y_{cs}^0 = \sum_b \nu_{csb}^0$, total normalization is strictly invariant to shape variations under all three conventions.

### 3.3 Usage with JAX Autodiff and Optimizers

```python
import numpy as np, jax, jax.numpy as jnp, evermore as evm, ambientfisher as af
from iminuit import Minuit

jax.config.update("jax_enable_x64", True)

# Define loss_fn(theta_vec) -> 2 * NLL using composable evermore modifiers
f_jit    = jax.jit(loss_fn)
grad_jit = jax.jit(jax.grad(loss_fn))

m = Minuit(
    lambda x: float(f_jit(jnp.asarray(x))),
    x_init,
    grad=lambda x: np.asarray(grad_jit(jnp.asarray(x)), float),
)
m.errordef = Minuit.LEAST_SQUARES  # loss_fn returns 2 * NLL (deviance)
m.tol = 1e-6
m.migrad()
m.hesse()
# Asymptotic covariance from HESSE (or exact: np.linalg.inv(0.5 * jax.hessian(loss_fn)(m.values)))
cov = np.asarray(m.covariance, float)
```

Post-JIT evaluation of `grad` and full `hessian` takes `0.02–0.10 ms` and `0.04–0.31 ms` respectively for up to $K=10$ systematics ($B=50$ bins).

---

## 4. Interpolation & Constraints

As in CERN-OPEN-2012-016 Section 4, we separate the **source** of a systematic uncertainty ($\alpha_p$, standardized so $\alpha_p = 0$ is nominal and $\alpha_p = \pm 1$ are $\pm 1\sigma$ variations) from its **effect** on each sample ($\eta_{ps}^\pm$ for normalization; $\sigma_{psb}^\pm$ or a multi-point anchor table $\{(\boldsymbol{\alpha}_i, \sigma_{sb}^{(i)})\}_{i=1}^M$ for shape). Note that $\pm$ labels the variation of the *source*, not the ordering of the effect ($\eta^+$ need not exceed $\eta^-$).

| Systematic | Sample 1 | $\dots$ | Sample $N$ |
|---|---|---|---|
| Nominal ($\alpha=0$) | $\eta_{1}^0 = 1$ | $\dots$ | $\eta_{N}^0 = 1$ |
| `C2NormEffect` $p=1$ | $\eta_{1,1}^+, \eta_{1,1}^-$ | $\dots$ | $\eta_{1,N}^+, \eta_{1,N}^-$ |
| $\vdots$ | $\vdots$ | $\ddots$ | $\vdots$ |
| Net Effect | $\eta_{1}(\boldsymbol{\alpha}) = \exp\!\bigl(\sum_p \phi_{C^2}(\alpha_p; \ln\eta_{p,1}^+, \ln\eta_{p,1}^-)\bigr)$ | $\dots$ | $\eta_{N}(\boldsymbol{\alpha})$ |

*Table 2: Correlated normalization uncertainties (`C2NormEffect`), mirroring Table 2 of CERN-OPEN-2012-016.*

| Systematic / Anchor | Sample 1 (Shape $P_{1,b} = \sigma_{1,b}/Y_1$) | $\dots$ | Sample $N$ |
|---|---|---|---|
| Nominal ($\boldsymbol{\alpha}=\mathbf{0}$) | $P_{1,b}^0$ | $\dots$ | $P_{N,b}^0$ |
| Star `HistoSys` $p=1,\dots,K$ | $P_{p,1,b}^+, P_{p,1,b}^-$ | $\dots$ | $P_{p,N,b}^+, P_{p,N,b}^-$ |
| Optional Off-Axis Anchors (`TangentGP`) | $\{(\boldsymbol{\alpha}_i, \sigma_{1,b}^{(i)})\}_{i=1}^M$ | $\dots$ | $\{(\boldsymbol{\alpha}_i, \sigma_{N,b}^{(i)})\}_{i=1}^M$ |
| Net Shape Effect | $P_{1,b}(\boldsymbol{\alpha}) \in \Delta^{B-1}$ | $\dots$ | $P_{N,b}(\boldsymbol{\alpha}) \in \Delta^{B-1}$ |

*Table 3: Correlated shape uncertainties (`Geodesic`, `Wasserstein`, `TangentGP`), extending Table 3 of CERN-OPEN-2012-016.*

### 4.1 Interpolation Options

#### Legacy HistFactory v1 Options (CERN-OPEN-2012-016 Summary)
- **`InterpCode=0` (Piecewise Linear):** $C^0$ kink at $\alpha=0$; extrapolates to negative yields.
- **`InterpCode=1` (Piecewise Exponential):** Non-negative, but $C^0$ kink at $\alpha=0$ (even for symmetric shifts $\eta^+ - 1 = 1 - \eta^-$).
- **`InterpCode=2` (Quadratic Interp / Linear Extrap):** Smooth at $\alpha=0$, but can invert trend or extrapolate negative.
- **`InterpCode=4` (Poly-6 Interp / Exp or Linear Extrap):** $C^2$ smooth; positive for `OverallSys` (exponential extrap), but additive vertical `HistoSys` (`evermore.VerticalTemplateMorphing`) still produces negative bins and shape–norm leakage under extrapolation.

#### Unified HistFactory v2 Blend Kernel ($\phi_{C^2}$)
All parametric HistFactory v2 modifiers share one two-sided $C^2$ blend between $0$ (at $\alpha=0$) and arbitrary (scalar or vector) asymmetric endpoints $w_+$ (at $\alpha = +1$) and $w_-$ (at $\alpha = -1$):
$$\phi_{C^2}(\alpha; w_+, w_-) = \begin{cases}
\alpha\,w_+, & \alpha \ge 1, \\
|\alpha|\,w_-, & \alpha \le -1, \\
\alpha\,d + \tfrac{1}{8}\alpha^2(15 - 10\alpha^2 + 3\alpha^4)\,s, & |\alpha| < 1,
\end{cases}
\qquad d = \frac{w_+ - w_-}{2},\quad s = \frac{w_+ + w_-}{2}, \tag{13}$$
where $d$ is the antisymmetric half-difference and $s$ is the symmetric half-sum of the $\pm 1\sigma$ endpoints. This kernel satisfies $\phi_{C^2}(0)=0$, $\phi_{C^2}(\pm 1)=w_\pm$, exact $C^2$ continuity at $\alpha \in \{-1, 0, +1\}$, constant extrapolation velocity $\|\partial_\alpha \phi_{C^2}\|_2 = \|w_\pm\|_2$ for $|\alpha| \ge 1$ (where $\partial_\alpha \equiv \partial/\partial\alpha$), and exact linearity $\alpha w_+$ whenever $w_- = -w_+$.

---

#### Option V2-Norm: Smooth $C^2$ Multiplicative Log-Yield (`C2NormEffect`)
For sample $s$ with multiplicative $\pm 1\sigma$ yield ratios $\eta_{ps}^+, \eta_{ps}^- > 0$ under systematic $p$:
$$\eta_s(\boldsymbol{\alpha}) = \exp\!\Bigl(\sum_{p \in \text{NormSys}} \phi_{C^2}(\alpha_p; \ln\eta_{ps}^+, \ln\eta_{ps}^-)\Bigr). \tag{14}$$
- **Pros:** Strictly positive; multiplicative across systematics; globally $C^2$; exact exponential extrapolation; uses the exact same $\phi_{C^2}$ kernel as shape modifiers.
- **Cons:** Assumes multiplicative composition when only axis anchors are supplied.

---

#### Option V2-Geo: Spherical Geodesic Shape Morphing (`GeodesicMultiShapeModifier`)
Embed each normalized template $P \in \Delta^{B-1}$ onto the positive orthant of the unit Hellinger sphere $q = \sqrt{\max(P, \epsilon)} / \|\sqrt{\max(P, \epsilon)}\|_2 \in S_+^{B-1}$ with positivity floor $\epsilon = 10^{-12}$, denoting the Euclidean inner product by $\langle u, v\rangle = \sum_{b=1}^B u_b v_b$. Compute anchor tangent vectors at nominal $q_0$ in the tangent hyperplane $T_{q_0} S^{B-1} = \{v \in \mathbb{R}^B : \langle q_0, v\rangle = 0\}$ via the Riemannian logarithm map $\operatorname{Log}_{q_0}$:
$$w_{p,\pm} = \operatorname{Log}_{q_0}(q_{p,\pm}) = \frac{\omega}{\sin\omega}\bigl(q_{p,\pm} - \cos\omega\,q_0\bigr), \qquad \omega = \operatorname{atan2}\bigl(\|q_{p,\pm} - \langle q_0, q_{p,\pm}\rangle q_0\|_2,\; \langle q_0, q_{p,\pm}\rangle\bigr), \tag{15}$$
where $\omega \in [0, \pi/2]$ is the geodesic angle between $q_0$ and $q_{p,\pm}$, using the Taylor guard $\omega/\sin\omega \approx 1 + \omega^2/6$ for $\omega < 10^{-4}$. Sum blended tangents in $T_{q_0} S^{B-1}$ and map back onto $S^{B-1}$ via the Riemannian exponential map $\operatorname{Exp}_{q_0}(V)$:
$$V(\boldsymbol{\alpha}) = \sum_{p \in \text{HistoSys}} \phi_{C^2}(\alpha_p; w_{p,+}, w_{p,-}), \qquad q(\boldsymbol{\alpha}) = \cos\|V\|_2\,q_0 + \frac{\sin\|V\|_2}{\|V\|_2}\,V, \qquad P(\boldsymbol{\alpha}) = q(\boldsymbol{\alpha})^2, \tag{16}$$
with quartic Taylor guards for $\cos\|V\|_2$ and unnormalized $\operatorname{sinc}(\|V\|_2) = \frac{\sin\|V\|_2}{\|V\|_2}$ (not `jnp.sinc`, which includes $\pi$) at $\|V\|_2^2 < 10^{-8}$.
- **Pros:** Exact $\sum_b P_b \equiv 1$ and $P_b \ge 0$; order-independent across systematics; globally $C^2$; strictly constant Fisher-Rao speed $2\|\partial_{\alpha_p} q\|_2 = 2\|w_{p,\pm}\|_2$ along every radial ray ($|\alpha_p| \ge 1$, $\alpha_{j\neq p}=0$, avoiding gnomonic freeze-out); invariant to bin ordering (works for any $N$-D unrolled histogram); sub-millisecond JAX `grad`/`hessian`.
- **Cons:** (i) Vertical/Fisher-Rao geometry broadens peaks under large horizontal translations ($\Delta/\sigma \gtrsim 0.7$); (ii) along unit tangent direction $\hat{v} = V/\|V\|_2$, once the geodesic crosses the positive-orthant boundary at radial distance $\|V\|_2 = \phi^* = \min_{b:\,\hat{v}_b<0}\arctan(q_{0,b}/(-\hat{v}_b)) < \pi/2$, the corresponding bin probability $q_b^2$ touches zero and folds back upward while preserving unit sum. Crucially, this can occur not only under large extrapolation ($|\alpha| > 1$) but also **inside the interpolation interval $(-1, 1)$** for strongly one-sided/asymmetric anchors (e.g., $w_- \approx 0$ with $w_+ \gg q_{0,b}$, where the $C^2$ poly-6 blend overshoots in the opposite direction—the spherical analogue of `interpCode=4` overshoot). Using `blend="slerp"` eliminates one-sided overshoot inside $(-1, 1)$ at the cost of a $C^0$ kink at $\alpha = 0$.

---

#### Option V2-W2: Differentiable 1D Optimal-Transport Shape (`WassersteinMultiShapeModifier`)
For 1D histograms defined on ordered bin edges $e_0 < e_1 < \dots < e_B$ with bin widths $\Delta e_b = e_b - e_{b-1}$, form the exact probability partition $0 = u_{\text{edge}, 0} < \dots < u_{\text{edge}, M'} = 1$ from the **union of all anchor templates' cumulative probability breakpoints** $\{C_b^{(m)}\}$ (cell widths $w_j = u_{\text{edge}, j} - u_{\text{edge}, j-1}$, $\sum_{j=1}^{M'} w_j \equiv 1$). Because every anchor's inverse CDF $Q^{(m)}(u)$ is strictly linear on every cell $[u_{\text{edge}, j-1}, u_{\text{edge}, j}]$, extracting left and right cell limits $(Q_{\mathrm{lo}, j}^{(m)}, Q_{\mathrm{hi}, j}^{(m)})$ and applying the $C^2$ quantile flow
$$Q_{\mathrm{lo}, j}(\boldsymbol{\alpha}) = Q_{0,\mathrm{lo}, j} + \sum_{p} \phi_{C^2}\bigl(\alpha_p;\, \Delta Q_{p,+,\mathrm{lo}, j},\, \Delta Q_{p,-,\mathrm{lo}, j}\bigr) \qquad (\text{and analogously } Q_{\mathrm{hi}, j}(\boldsymbol{\alpha})) \tag{17}$$
yields a piecewise-linear map whose Gaussian-CDF convolution with bandwidth $h = \tau\cdot\operatorname{median}_b(\Delta e_b)$ ($\tau = 0.2$) integrates **analytically in closed form** via $\int \Phi(t)\,dt = t\Phi(t) + \phi(t)$:
$$F(e_b) = \sum_{j=1}^{M'} w_j\,\frac{I(z_{1,bj}) - I(z_{0,bj})}{z_{1,bj} - z_{0,bj}}, \qquad z_{0,bj} = \frac{e_b - Q_{\mathrm{lo}, j}(\boldsymbol{\alpha})}{h},\quad z_{1,bj} = \frac{e_b - Q_{\mathrm{hi}, j}(\boldsymbol{\alpha})}{h}, \tag{18}$$
with $I(z) = z\Phi(z) + \phi(z)$ (evaluated with reflection $I(z) = z + I(-z)$ for $z_0 + z_1 > 0$ and a 4th-order Taylor expansion for $|z_1 - z_0| < 10^{-3}$), $F(e_0)=0$, $F(e_B)=1$, and $P_b = F(e_b) - F(e_{b-1})$ for $b = 1,\dots,B$. The implementation differences CDFs or reflected survival probabilities within each cell before summing the weighted bin masses. For observable bins narrower than $10^{-3}h$, two-point Gaussian quadrature integrates the convolved density across the bin to avoid cancellation. After normalization, each bin receives the smallest normal float64 probability, whose total addition rounds away at unit sum.
- **Pros:** Exact partition of the quantile axis (preserves flat interiors identically and recovers exact Gaussian-convolved mass even on sparse interior bins); eliminates peak broadening and POI bias on large horizontal translations/scale shifts ($\Delta/\sigma \gtrsim 0.7$: on the 40-bin $\Delta/\sigma = 0.75$ benchmark, the public default achieves mean interior Poisson deviance `0.207` vs `0.276` for Geodesic; at $+2\sigma$ shift it gives $\hat{\mu} = 1.01$ vs Oracle `1.03` and HistFactory v1 `1.97`); strictly positive; exact unit sum; smooth JAX `jit`/`grad`/`hessian` ($C^2$ jump $5.0 \times 10^{-5}$ at $\alpha = +1$).
- **Cons:** Restricted to 1D ordered observables; inferior to `Geodesic` on vertical spectral reweighting or mixture-fraction shifts; $h > 0$ introduces mild bin-level smoothing at anchor points, and mass shifted past $[e_0, e_B]$ clamps to the boundary bins. For asymmetric anchors the default $C^2$ blend can reverse quantile order even inside $(-1,1)$. The cell pushforward still defines a probability distribution. For one active nuisance, `blend="slerp"` preserves quantile order on $[-1,1]$ by convex interpolation on each side of zero.

---

#### Option V2-TGP: Non-Parametric Tangent-Space GP Surrogate (`TangentGPModifier`)
Given $M$ arbitrary training anchors $\{(\boldsymbol{\alpha}_i, \sigma^{(i)})\}_{i=1}^M$ ($\boldsymbol{\alpha}_i \in \mathbb{R}^K$, $\sigma^{(i)} \in \mathbb{R}_{\ge 0}^B$), select the shared base point $q_0 \in S_+^{B-1}$ (with anchor parameter $\boldsymbol{\alpha}_0$ and yield $Y_0$) maximizing minimum anchor overlap, map $v_i = \operatorname{Log}_{q_0}(q_i) \in T_{q_0}S^{B-1}$, and form an orthonormal tangent basis $U \in \mathbb{R}^{B \times r}$ ($r \le \min(M-1, B-1)$, $U^\top U = I_r$, $U^\top q_0 = \mathbf{0}$) via thin SVD with projected coordinates $c_i = U^\top v_i \in \mathbb{R}^r$. Fit a least-squares linear trend matrix $T \in \mathbb{R}^{K\times r}$ anchored at $\boldsymbol{\alpha}_0$, normalize each detrended residual coordinate mode $j \in \{1,\dots,r\}$ by its raw anchor-coordinate root-mean-square scale $s_j = \sqrt{\frac{1}{M}\sum_{i=1}^M c_{ij}^2}$ to form the normalized residual matrix $\tilde{C} \in \mathbb{R}^{M\times r}$, and precompute the lower-triangular Cholesky factor $L \in \mathbb{R}^{M\times M}$ of $K_{XX} + (\sigma_n^2 + \epsilon_{\text{jit}})I_M$ (where $K_{XX}$ is the $M\times M$ GP kernel Gram matrix, $\sigma_n^2$ is the observation noise variance, $\epsilon_{\text{jit}}$ is configurable numerical Cholesky jitter with default `1e-6`, and $I_M$ is the $M\times M$ identity matrix) together with dual weights $W = (L^\top)^{-1} L^{-1} \tilde{C} \in \mathbb{R}^{M\times r}$ (and analogously for log-yield $\ell = \ln Y$).

At query $\boldsymbol{\alpha}$, latent posterior means and variances $(\mu_c, \sigma_c^2) \in \mathbb{R}^r \times \mathbb{R}_{\ge 0}^r$ and $(\mu_\ell, \sigma_\ell^2) \in \mathbb{R} \times \mathbb{R}_{\ge 0}$ evaluate in $O(M^2 + MK)$ independent of $B$ (with exact $C^2$ double-where Taylor expansions at zero distance for Matérn-3/2 and Matérn-5/2 so Hessians at training anchors are exact), then project to bin space in $O(Br)$ via $q(\boldsymbol{\alpha}) = \operatorname{Exp}_{q_0}(U\mu_c)$ and the exact $B\times r$ Jacobian $J_q = \partial\operatorname{Exp}_{q_0}(v)/\partial c$. With exact log-normal total-yield moments $\bar{Y} = \exp(\mu_\ell + \tfrac{1}{2}\sigma_\ell^2)$ and $\sigma_Y^2 = \exp(2\mu_\ell + \sigma_\ell^2)(e^{\sigma_\ell^2}-1)$, the predicted mean bin count is $\bar{Y} P_b$ and the diagonal per-bin epistemic variance is
$$\sigma_{P,b}^2(\boldsymbol{\alpha}) = \sum_{j=1}^{r}\bigl(2 q_b J_{q,bj}\bigr)^2 \sigma_{c,j}^2(\boldsymbol{\alpha}), \qquad \sigma_{\mathrm{GP}, b}^2(\boldsymbol{\alpha}) = \bar{Y}^2\sigma_{P,b}^2 + \sigma_Y^2\bigl(P_b^2 + \sigma_{P,b}^2\bigr), \tag{19}$$
where $\sigma_{P,b}^2(\boldsymbol{\alpha})$ is the linearized shape probability variance in bin $b$.
- **Pros:** Ingests arbitrary anchor meshes (corners/LHS), capturing $\alpha_i\alpha_j$ interactions; noise-regularizes finite-MC noisy anchors; handles empty tail bins safely (unlike `LogGP`); scales as $O(r)$ GPs instead of $O(B)$ (`~30 ms` flat up to $B=1000$, $175\times$ faster than bin-wise `LogGP`); supports both coherent rank-$r$ tangent-space epistemic nuisances (Eqs. 10a–10b) and differentiable per-bin epistemic variance for Eq. (12a–12b).
- **Cons:** (i) Epistemic variance is prior-dependent (kernel/lengthscale) and zero in the orthogonal complement $T_{q_0}^\perp$ of the $r$-dimensional training subspace inside $T_{q_0}S^{B-1}$; cannot guarantee frequentist coverage for unseen out-of-span cross-terms without off-axis anchors (Section 2.2.2); (ii) numerical Cholesky jitter $\epsilon_{\text{jit}}$ (default `1e-6`) materially smooths near-coincident anchors separated by $\|\Delta\boldsymbol{\alpha}\|/\ell \lesssim \sqrt{\epsilon_{\text{jit}}}$ even when `noise=0` (lower `jitter`, e.g. `1e-12`, if tightly spaced noiseless anchors must be interpolated tightly).

### 4.1.1 Defaults in HistFactory v2

| Role | Default in HistFactory v2 | Opt-In Alternatives |
|---|---|---|
| Normalization (`OverallSys`) | `C2NormEffect` (`blend="c2"`) | `AsymmetricExponential` (`evermore`) |
| Coherent Shape (`HistoSys`) | `GeodesicMultiShapeModifier` (`blend="c2"`) | `WassersteinMultiShapeModifier` (1D shifts $\Delta/\sigma \gtrsim 0.7$); `TangentGPModifier` (`mean="linear"`, multi-anchor/noisy MC) |
| Epistemic Template Variance (GP) | **Mechanism A:** `epistemic_parameters` (coherent rank-$r$, large $B$) or **Mechanism B:** `epistemic_poisson_nll(..., mode="laplace")` (analytic diagonal, small $B$) | `mode="none"` (exact parametric templates), `mode="profile"` (not recommended when $\delta_b$ varies with $\boldsymbol{\alpha}$) |

### 4.2 Constraint Terms (+ global observables and nuisance parameter priors)

#### 4.2.1 Consistent Bayesian and Frequentist Modeling

HistFactory v2 preserves the exact frequentist/Bayesian correspondence of CERN-OPEN-2012-016 Section 4.2.1: systematic parameters $\alpha_p$ are constrained by idealized auxiliary-measurement PDFs $f_p(a_p \mid \alpha_p)$ with global observables $a_p$ that fluctuate across frequentist toy ensembles, and pair with consistent ur-priors $\pi_0$ for Bayesian inference (producing posterior density $\pi$).

| Constraint Type | Frequentist PDF | Likelihood $\propto$ | Ur-Prior $\pi_0$ | Posterior $\pi$ |
|---|---|---|---|---|
| **Gaussian** | $G(a_p \mid \alpha_p, \sigma_p)$ | $G(\alpha_p \mid a_p, \sigma_p)$ | $\pi_0(\alpha_p) \propto \text{const}$ | $G(\alpha_p \mid a_p, \sigma_p)$ |
| **Poisson ("Gamma")** | $\operatorname{Pois}(n_p \mid \tau_p \beta_p)$ | $P_\Gamma(\beta_p \mid A=\tau_p, B=1+n_p)$ | $\pi_0(\beta_p) \propto \text{const}$ | $P_\Gamma(\beta_p \mid A=\tau_p, B=1+n_p)$ |
| **Log-Normal** | $P_{\mathrm{LN}}(n_p \mid \beta_p, \kappa_p)$ | $\beta_p\,P_{\mathrm{LN}}(\beta_p \mid n_p, \kappa_p)$ | $\pi_0(\beta_p) \propto 1/\beta_p$ | $P_{\mathrm{LN}}(\beta_p \mid n_p, \kappa_p)$ |
| **Coherent Epistemic GP (Mech. A)** | $\prod_{j=1}^E G(a_j^{\mathrm{ep}} \mid z_j, 1)$ | $\prod_{j=1}^E G(z_j \mid a_j^{\mathrm{ep}}, 1)$ | $\pi_0(z_j) \propto \text{const}$ | $\prod_{j=1}^E G(z_j \mid a_j^{\mathrm{ep}}, 1)$ |
| **Diagonal BB-Laplace (Mech. B)** | $\operatorname{Pois}(n_b \mid \gamma_b\nu_b)\,G(1 \mid \gamma_b, \delta_b(\boldsymbol{\alpha}))$ | Marginalized via Eq. (12) | $\gamma_b \sim \mathcal{N}(1, \delta_b^2(\boldsymbol{\alpha}))$ | Laplace approx. in Eq. (12) |

*Table 4: Consistent treatment of PDF, likelihood, ur-prior, and posterior for nuisance constraints, extending Table 4 of CERN-OPEN-2012-016. Here $P_\Gamma(\beta \mid A, B) = A^B \beta^{B-1} e^{-A\beta} / \Gamma(B)$ is the Gamma density with rate $A$ and shape $B$, and $P_{\mathrm{LN}}(n_p \mid \beta_p, \kappa_p)$ is the log-normal density with median $\beta_p > 0$ and multiplicative spread factor $\kappa_p > 1$.*

#### 4.2.2 Options for Constraint Terms

- **Gaussian constraint (default for `C2NormEffect` / `HistoSys` / Mechanism A `epistemic_parameters`):**
  $$G(a_p \mid \alpha_p, \sigma_p) = \frac{1}{\sqrt{2\pi\sigma_p^2}}\exp\!\left[-\frac{(a_p - \alpha_p)^2}{2\sigma_p^2}\right], \qquad \sigma_p = 1,\; a_p^0 = 0, \tag{20}$$
  where $\sigma_p$ is the auxiliary measurement width and $a_p^0$ is the nominal global observable value. Because HistFactory v2's `C2NormEffect` stays strictly positive ($>0$) and its geometric shape modifiers stay non-negative ($P_b \ge 0$; strictly positive $>0$ for `Wasserstein`) for all $\alpha_p \in \mathbb{R}$, the classic HistFactory v1 pathology where $\alpha_p < -2$ drove linear backgrounds negative is eliminated without truncating the Gaussian domain.
- **Poisson ("Gamma") constraint:** $\operatorname{Pois}(n_p \mid \tau_p \beta_p)$ for positive scale parameter $\beta_p > 0$, auxiliary count $n_p$, nominal count $n_p^0 = \tau_p = (1/\sigma_p^{\mathrm{rel}})^2$ (with relative uncertainty $\sigma_p^{\mathrm{rel}}$), and standardized equivalent $\alpha_p(\beta_p) = \sqrt{\tau_p}(\beta_p - 1)$, appropriate for control-region counting and `StatError`.
- **Log-normal constraint:** $P_{\mathrm{LN}}(n_p \mid \beta_p, \kappa_p) = \frac{1}{\sqrt{2\pi}\ln\kappa_p}\frac{1}{n_p}\exp\!\bigl[-\frac{(\ln(n_p/\beta_p))^2}{2(\ln\kappa_p)^2}\bigr]$, paired with Jeffreys-like ur-prior $\pi_0(\beta_p) \propto 1/\beta_p$ for a log-normal posterior.

---

## 5. Examples

### 5.1 A Simple Multi-Sample Example with Correlated Norm and Shape Systematics

Mirroring CERN-OPEN-2012-016 Section 5.1 (one signal + two backgrounds with correlated `syst3` acting in opposite directions, extended here so `jes` drives both `C2NormEffect` and `GeodesicMultiShapeModifier` on `background1`):

```python
import jax, jax.numpy as jnp, evermore as evm, ambientfisher as af

jax.config.update("jax_enable_x64", True)

# Parameters: 1 POI (mu) + 3 correlated NPs (syst1, jes, syst3)
mu    = evm.Parameter(value=jnp.asarray(1.0, dtype=jnp.float64), name="SigXsecOverSM")
a1    = evm.NormalParameter(value=jnp.asarray(0.0, dtype=jnp.float64), name="syst1")
a_jes = evm.NormalParameter(value=jnp.asarray(0.0, dtype=jnp.float64), name="jes")
a3    = evm.NormalParameter(value=jnp.asarray(0.0, dtype=jnp.float64), name="syst3")

# Signal: POI * C2NormEffect(syst1)
sig_mod = mu.scale() @ evm.Modifier(a1.get_value(), af.C2NormEffect(up=1.05, down=0.95))

# Background 1: correlated JES (both Norm + Geodesic Shape) + syst3
bkg1_mod = (
    af.GeodesicMultiShapeModifier((a_jes,), [bkg1_jes_up], [bkg1_jes_dn], blend="c2")
    @ evm.Modifier(a_jes.get_value(), af.C2NormEffect(up=1.07, down=0.93))
    @ evm.Modifier(a3.get_value(),    af.C2NormEffect(up=1.03, down=0.95))
)

# Background 2: anti-correlated syst3 (same NormalParameter a3!)
bkg2_mod = evm.Modifier(a3.get_value(), af.C2NormEffect(up=0.97, down=1.02))

expected = sig_mod(h_sig) + bkg1_mod(h_bkg1) + bkg2_mod(h_bkg2)
nll = af.epistemic_poisson_nll(h_data, expected, mode="none") + a1.get_value()**2 + a_jes.get_value()**2 + a3.get_value()**2
```

### 5.2 Horizontal Peak-Shift Fit and Multi-Point Surrogate Example

When a 1D background peak shifts by $\Delta/\sigma \gtrsim 0.7$, swap `GeodesicMultiShapeModifier` for `WassersteinShapeEffect`:

```python
w_mod = af.WassersteinShapeEffect(a_jes, bkg_nom, bkg_up, bkg_dn, bin_edges=edges, blend="c2")
bkg_mod = w_mod @ evm.Modifier(a_jes.get_value(), af.C2NormEffect(up=k_up, down=k_dn))
```

When multi-point/corner MC anchors are available (or epistemic uncertainty is desired), fit `TangentGPInterpolator` once and wrap it in `TangentGPModifier` — using either **Mechanism A** (coherent rank-$r$ tangent-space nuisances) or **Mechanism B** (diagonal Barlow–Beeston–Laplace):

```python
tgp = af.TangentGPInterpolator(anchor_alphas, anchor_templates, kernel="rbf", mean="linear")

# Mechanism A (recommended for fine-binned / correlated shapes): coherent rank-r nuisances
z_params = [evm.NormalParameter(value=jnp.asarray(0.0, dtype=jnp.float64), name=f"ep_{j}")
            for j in range(tgp.n_epistemic_modes("full"))]  # rank shape modes (+1 if yield varies)
tgp_coherent = af.TangentGPModifier((a1, a2), tgp, mode="full", epistemic_parameters=z_params)
nll_coherent = (
    af.epistemic_poisson_nll(h_data, mu.scale()(h_sig) + tgp_coherent(h_bkg_nom), mode="none")
    + a1.get_value()**2 + a2.get_value()**2 + sum(z.get_value()**2 for z in z_params)
)

# Mechanism B (analytic diagonal approximation, no extra outer NPs): BB-Laplace
tgp_diag = af.TangentGPModifier((a1, a2), tgp, mode="full")
bkg_mean, bkg_var = tgp_diag.predict_with_var(h_bkg_nom)
nll_laplace = af.epistemic_poisson_nll(h_data, mu.scale()(h_sig) + bkg_mean, bkg_var, mode="laplace") + a1.get_value()**2 + a2.get_value()**2
```

#### Summary of Verified Benchmarks (`benchmarks/RESULTS.md` & `prototype.ipynb`)

| Benchmark | Baseline | HistFactory v2 (`ambientfisher`) |
|---|---|---|
| Shape–norm leakage $\lvert\sum\nu_{\text{shape}} - Y_0\rvert$ ($Y_0 \approx 285$) | Non-zero / ad-hoc renorm (`HF1`) | **$1.14 \times 10^{-13}$** ($\lvert\sum P - 1\rvert \approx 4 \times 10^{-16}$) |
| Post-JIT autodiff ($K=2, B=50$) | `0.008 / 0.021 ms` (`evermore`) | **`0.040 / 0.049 ms`** (`Geodesic C2`) |
| Vertical extrap. deviance ($\lvert\theta\rvert \in [1.2, 2.5]$) | `32.16` w/ neg. bins (`HF1`) | **`0.52`** (`Geodesic C2`), **`0.53`** (`TangentGP linear`) |
| 40-bin horizontal shift crossover ($\Delta/\sigma = 0.75$, interior) | `0.276` (`Geodesic C2`) | **`0.207`** (public `WassersteinMorpher` $M=1024$ $\sin^2$) |
| Pulled $+2\sigma$ horizontal shift ($\Delta/\sigma=0.84$) | $\hat{\mu}=1.97$ (`HF1`; Oracle `1.03`) | **$\hat{\mu}=1.01$** (`WassersteinShapeEffect` JAX) |
| GP fit+eval at $B=1000$ ($K=2$ star) | `5315 ms` (`LogGP`) | **`30.4 ms`** (`TangentGP`, $175\times$ faster) |
| Joint frequentist POI 68%/95% cov ($40/40$ PD fits): on-axis / in-span corner / out-of-span corner | `62%/97%` / `75%/95%` / `7%/42%` (star, none) | **`62%/97%`** (`72%/97%` coh.) / **`82%/97%`** (`BB Laplace`; `57%/95%` coh.) / **`23%/72%`** $\to$ **`65%/93%`** (`Star+4 Corners`) |

---

## 6. Declarative Model Schema (JSON Design Specification)

Mirroring CERN-OPEN-2012-016 Section 6 (DTD XML schema), the JSON schema below defines a **proposed declarative serialization format** for HistFactory v2 measurements. *(Note: no JSON loader or workspace builder consumes this schema in the current prototype; all working examples and notebooks construct models directly in Python using `ambientfisher` and `evermore`.)*

```json
{
  "version": "histfactory-v2-prototype",
  "measurement": {
    "name": "SignalStrengthMeasurement",
    "lumi": 1.0,
    "lumi_rel_err": 0.02,
    "poi": ["SigXsecOverSM"],
    "constraints": [
      {"name": "jes", "type": "Gaussian", "sigma": 1.0},
      {"name": "jer", "type": "Gaussian", "sigma": 1.0}
    ],
    "epistemic_likelihood": {"mode": "laplace"}
  },
  "channels": [
    {
      "name": "SR_1D",
      "bin_edges": [0.0, 1.0, "..."],
      "observed": [12, 25, "..."],
      "samples": [
        {
          "name": "background",
          "nominal": [10.0, 22.0, "..."],
          "normalize_by_theory": true,
          "norm_modifiers": [
            {"type": "C2NormEffect", "parameter": "jes", "up": 1.14, "down": 0.89},
            {"type": "C2NormEffect", "parameter": "jer", "up": 1.06, "down": 0.95}
          ],
          "shape_modifier": {
            "type": "GeodesicMultiShapeModifier",
            "blend": "c2",
            "parameters": ["jes", "jer"],
            "up_templates":   [["..."], ["..."]],
            "down_templates": [["..."], ["..."]]
          }
        }
      ]
    }
  ]
}
```
*(Swap `"shape_modifier.type"` to `"WassersteinMultiShapeModifier"` with `"smooth": 0.2` for 1D peak-shifting channels, or `"TangentGPModifier"` with `"anchor_alphas"`, `"anchor_templates"`, `"kernel": "rbf"`, `"mean": "linear"`, `"mode": "full" | "shape_only"` for multi-anchor/noisy-MC channels.)*

---

## 7. API Reference Entries

Mirroring CERN-OPEN-2012-016 Section 7 (*Manual entries*), all public HistFactory v2 components are exported flatly from `import ambientfisher as af`:

- **`af.C2NormEffect(up, down, blend="c2")`** — `evermore.effect.BaseEffect` implementing Eq. (14). Composes via `evm.Modifier(param.get_value(), effect)`.
- **`af.GeodesicShapeEffect(up_template, down_template, blend="c2", eps=1e-12)`** — Single-NP spherical geodesic shape-only `BaseEffect` (Eqs. 15–16).
- **`af.GeodesicMultiShapeModifier(parameters, up_templates, down_templates, blend="c2", eps=1e-12)`** — Joint multi-NP spherical geodesic `ModifierBase`; composes via `@` with any `C2NormEffect` / POI modifiers with zero shape–norm leakage.
- **`af.WassersteinMorpher(nominal, up, down, systematics=None, bin_edges=None, blend="c2", yield_mode="c2_exp", smooth=0.2)`** & **`af.WassersteinShapeEffect` / `af.WassersteinMultiShapeModifier`** — Pure-JAX 1D differentiable optimal-transport shape morphers with exact analytic integration on the union of anchor CDF breakpoints (Eqs. 17–18).
- **`af.TangentGPInterpolator(anchor_alphas, anchor_templates, kernel="rbf", lengthscale=1.0, variance=1.0, noise=1e-6, jitter=1e-6, mean="zero"|"linear", yield_mode="log_gp"|"shape_only")`** — Rank-$r$ Tangent-Space GP with `predict(alpha, return_std=True)`, `sample(alpha, n_samples)`, `geodesic_std(alpha)`, `n_epistemic_modes(mode)`, and pure-JAX `predict_jax(alpha, return_var=True)` (Eq. 19). A batch passed to `sample` draws the latent GP jointly across query points. Repeated points have identical templates within each draw.
- **`af.TangentGPModifier(parameters, gp, mode="full"|"shape_only", epistemic_parameters=None)`** — Pure-JAX `evermore` `ModifierBase` exposing `predict_with_var(hist)` and `predict_with_nuisances(hist, z_epistemic)`.
- **`af.epistemic_poisson_nll(observed, expected, epistemic_var=None, mode="laplace"|"profile"|"none")`** — Closed-form Barlow–Beeston-lite + Laplace-marginalized binned Poisson deviance with exact empty-bin marginal (Eqs. 11–12b).
- **`af.use_plot_style()`** — Applies the repository's minimalist transparent Matplotlib stylesheet (`ambientfisher/plot_style.mplstyle`).

---

## 8. Appendix A: Mathematical Notation and Symbol Glossary

| Symbol | Domain / Type | Definition |
|---|---|---|
| $c, s, b, p, e$ | Indices | Channel, sample, bin ($1,\dots,B_c$), parameter ($1,\dots,K$), and event index ($1,\dots,n$) |
| $B_c$ (or $B$) | $\mathbb{Z}_{>0}$ | Number of bins in channel $c$ (in §1.1 only, $B$ is total background yield and $B_{\text{bins}}$ is bin count) |
| $n_{cb}$ (or $n_b$) | $\mathbb{Z}_{\ge 0}$ | Observed event count in bin $b$ of channel $c$ |
| $\nu_{cb}, \nu_{csb}$ | $\mathbb{R}_{>0}$ | Expected event count in bin $b$ (total and for sample $s$) |
| $\mu, \phi_p$ | $\mathbb{R}$ | Signal strength POI and unconstrained normalization factors (`NormFactor`, $\phi_p \in \mathbb{N}$) |
| $\boldsymbol{\alpha} = (\alpha_1,\dots,\alpha_K)^\top$ | $\mathbb{R}^K$ | Constrained systematic nuisance parameters ($\alpha_p = 0$ nominal, $\alpha_p = \pm 1$ for $\pm 1\sigma$) |
| $a_p, a_p^0, \sigma_p$ | $\mathbb{R}, \mathbb{R}, \mathbb{R}_{>0}$ | Auxiliary global observable, its nominal value ($0$), and constraint width ($1$) |
| $\lambda, L_0, \Delta_L, \lambda_{cs}$ | $\mathbb{R}_{>0}$ | True luminosity parameter, nominal measured luminosity, uncertainty, and per-sample luminosity factor |
| $Y_{cs}, Y_{cs}^0$ | $\mathbb{R}_{>0}$ | Total expected yield of sample $s$ in channel $c$ and its nominal value $\sum_b \sigma_{csb}^0$ |
| $\eta_{cs}(\boldsymbol{\alpha}), \eta_{ps}^\pm$ | $\mathbb{R}_{>0}$ | Net constrained normalization factor and $\pm 1\sigma$ yield ratios for systematic $p$ on sample $s$ |
| $\sigma_{csb}(\boldsymbol{\alpha}), \sigma_{csb}^0$ | $\mathbb{R}_{\ge 0}$ | Shape-morphed sample histogram prior to rate scaling, and nominal histogram |
| $P_{csb} \in \Delta^{B-1}$ | $[0,1]^B$ | Discrete bin shape probabilities on the simplex $\Delta^{B-1} = \{P \ge 0 : \sum_b P_b = 1\}$ |
| $q \in S_+^{B-1}$ | $[0,1]^B$ | Square-root Hellinger embedding $q_b = \sqrt{P_b}$ on the positive orthant of the unit sphere $S^{B-1}$ |
| $\langle u, v\rangle, \|v\|_2$ | $\mathbb{R}, \mathbb{R}_{\ge 0}$ | Euclidean inner product $\sum_b u_b v_b$ and Euclidean $\ell_2$ norm $\sqrt{\langle v, v\rangle}$ |
| $T_{q_0} S^{B-1}, T_{q_0}^\perp$ | $\mathbb{R}^B$ | Tangent hyperplane $\{v : \langle q_0, v\rangle = 0\}$ at $q_0$, and orthogonal complement of the rank-$r$ GP subspace |
| $\operatorname{Log}_{q_0}, \operatorname{Exp}_{q_0}$ | Maps | Riemannian logarithm ($S^{B-1}\!\to\!T_{q_0}S^{B-1}$) and exponential ($T_{q_0}S^{B-1}\!\to\!S^{B-1}$) maps (Eqs. 15–16) |
| $\omega, \phi^*$ | $[0, \pi/2]$ | Geodesic angle between two sphere points; radial distance where a ray exits $S_+^{B-1}$ |
| $\phi_{C^2}(\alpha; w_+, w_-)$ | $\mathbb{R}$ or $\mathbb{R}^B$ | Unified two-sided $C^2$ blend kernel between $0$ and endpoints $w_\pm$ with $d=\tfrac{w_+-w_-}{2}$, $s=\tfrac{w_++w_-}{2}$ |
| $e_b, \Delta e_b, u_j, w_j, Q(\boldsymbol{\alpha}; u_j)$ | $\mathbb{R}$ | 1D bin edges ($b=0,\dots,B$), bin widths, anchor-CDF partition levels & cell widths ($j=1,\dots,M$), and quantile function |
| $h, \tau, \Phi(z), F(e_b)$ | $\mathbb{R}$ | Gaussian-CDF kernel bandwidth $h = \tau\operatorname{median}(\Delta e)$, standard normal CDF, smoothed CDF at $e_b$ |
| $\Delta / \sigma$ | $\mathbb{R}_{\ge 0}$ | Ratio of horizontal peak shift $\Delta$ to nominal peak width $\sigma$ |
| $M, r, U, c_i, T, s_j$ | GP quantities | Training anchor count ($M$), subspace rank ($r \le \min(M-1,B-1)$), orthonormal basis $U\in\mathbb{R}^{B\times r}$, coords, linear trend, RMS scales |
| $K_{XX}, \sigma_n^2, \epsilon_{\text{jit}}, L, W$ | GP quantities | $M\times M$ kernel Gram matrix, noise variance, jitter, Cholesky factor, and dual weight matrix |
| $\mu_c, \sigma_c^2, \mu_\ell, \sigma_\ell^2$ | GP posterior | Posterior means and variances of latent tangent coordinates $c \in \mathbb{R}^r$ and log-yield $\ell = \ln Y$ |
| $J_q, \bar{Y}, \sigma_Y^2, \sigma_{P,b}^2, \sigma_{\mathrm{GP},b}^2$ | Propagation | Exponential-map Jacobian $\partial q/\partial c$, log-normal yield moments, bin shape variance, total epistemic variance |
| $\mathbf{z} = (z_1,\dots,z_E)^\top, a_j^{\mathrm{ep}}$ | $\mathbb{R}^E, \mathbb{R}$ | Coherent unit-normal epistemic nuisance parameters (`epistemic_parameters`, Mechanism A, $E = r$ or $r+1$) and their auxiliary observables ($a_j^{\mathrm{ep}}=0$) |
| $\gamma_b, \hat{\gamma}_b, \delta_b(\boldsymbol{\alpha})$ | $\mathbb{R}_{>0}$ | Per-bin Barlow–Beeston scale nuisance, its conditional MLE (Eq. 11), and relative epistemic std $\sigma_{\mathrm{GP},b}/\nu_b$ |
| $d_0(\nu_b, \delta_b), \operatorname{erfcx}(u)$ | $\mathbb{R}_{\ge 0}$ | Exact empty-bin ($n_b = 0$) marginal deviance (Eq. 12b) and scaled complementary error function $e^{u^2}\operatorname{erfc}(u)$ |
| $m_b, \tau_b, \nu_b^{\mathrm{MC}}, \delta_b^{\mathrm{MC}}$ | MC stats | Auxiliary MC count, effective MC count $(\nu_b^{\mathrm{MC}}/\delta_b^{\mathrm{MC}})^2$, MC expectation, and MC stat uncertainty |
| $\operatorname{Pois}, G, P_\Gamma, P_{\mathrm{LN}}$ | Densities | Poisson PMF, Gaussian PDF, Gamma PDF (rate $A$, shape $B$), and log-normal PDF (median $\beta_p$, spread $\kappa_p$) |
| $\pi_0, \pi$ | Densities | Bayesian ur-prior and posterior probability density |
