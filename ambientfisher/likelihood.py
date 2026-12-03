"""A differentiable binned Poisson likelihood, with an epistemic template variance propagation.

Here, epistemic is with reference to the uncertainty on the true underlying model/function due to
evaluation on only a finte set of points (reducible under more data), in contrast to an aleatoric uncertainty which represents
the irreducible randomness in the data-generating process.

The module implements a procedure akin to the Barlow-Beeston-lite method in the profiling procedure,
whereby an additional parameter is added per-bin (only acts on said bin), to account for the uncertainty
within the interpolation (variance of the GP).

However, when the uncertainty of the interpolation itself depends on parameters of the model being fit,
the penalty term can be wrongly exploited by the minimiser. As such, a Laplace-marginalised likelihood
is therefore provided as a regularisation method and allow for the parameter instead to be integrated out of the model.
(See MacKay, D. J. C. 1992. Bayesian Interpolation).

The epistemic interpolation variance `sigma_gp^2(alpha)`, e.g. from `TangentGPInterpolator`
propagates smoothly into profile likelihood fits, with zero extra optimiser parameters.

In short, extra nuisance parameters to account for the interpolation used within the statistical model are not
maximised over by the solver (e.g. minuit), with each bins template uncertainty instead being calculated
analytically, allowing for a smooth propagation to the final fit uncertainty and prevent variance inflation
by the optimiser.
"""

from typing import Literal

import jax
import jax.numpy as jnp
import jax.scipy.special as jsp

# TODO: better name
EpistemicMode = Literal["none", "profile", "laplace"]


# If the laplace mode is used, this function handles empty bins
def _exact_empty_bin_laplace_dev(mu: jnp.ndarray, delta2: jnp.ndarray) -> jnp.ndarray:
    r"""Computes the exact marginal deviance:

            `-2 * log p(n=0 | mu, delta)`

     for empty bins by evaluating the truncated-normal marginal integral:

        `int_0^inf exp(-gamma * mu) * N(gamma | 1, delta^2) d gamma`

    across three instances of the same smooth function:

    - `delta2 <= 1e-12` and `mu * delta2 <= 0.5` (where `(1 - mu * delta2) / delta >= 5e5`
      and `log Phi(...) == 0` to all orders): uses `2 * mu - mu^2 * delta2`,
      preserving exact first and second derivatives at `delta2 == 0`.

    - Otherwise with `mu * delta2 <= 1`:
      uses `2 * mu - mu^2 * delta2 - 2 * log Phi((1 - mu * delta2) / delta)`.

    - Otherwise (`mu * delta2 > 1`):
      uses `1 / delta2 - 2 * log(0.5 * erfcx((mu * delta2 - 1) / (sqrt(2) * delta)))`
      with a 5-term asymptotic expansion for large arguments.

    The piecewise evaluation avoids underflow, catastrophic cancellation,
    incorrect zero-variance Hessians, negative deviances when `mu * delta2 > 1`
    with tiny `delta2`, and NaN gradients at `mu * delta2 == 1`.

    Parameters
    ----------
    mu : jnp.ndarray
        Expected bin yields for empty bins (`n_b == 0`).
    delta2 : jnp.ndarray
        Relative per-bin template variance `sigma_b^2 / mu_b^2`.

    Returns
    -------
    jnp.ndarray
        Exact per-bin marginal deviance `-2 * log p(n=0 | mu, delta)`.
    """
    md2_raw = mu * delta2

    # valid iff both delta2 <= 1e-12 && mu*delta2 <= 0.5 (guarantees t >= 5e5 -> log Phi(t) == 0)
    use_tiny = (delta2 <= 1e-12) & (md2_raw <= 0.5)
    d2_safe = jnp.where(use_tiny, 1.0, delta2)
    delta_safe = jnp.sqrt(d2_safe)
    md2 = mu * d2_safe

    # for cases mu * delta2 <= 1  (argument t >= 0 -> log_ndtr(t) in [-log(2), 0])
    t_pos = (1.0 - md2) / delta_safe
    t_pos_safe = jnp.where(md2 <= 1.0, t_pos, 0.0)
    dev_left = 2.0 * mu - (mu * mu) * d2_safe - 2.0 * jsp.log_ndtr(t_pos_safe)

    # for cases: mu * delta2 > 1  (u > 0 -> exact scaled complementary error function)
    u = (md2 - 1.0) / (jnp.sqrt(2.0) * delta_safe)
    u_safe = jnp.where(md2 > 1.0, u, 1.0)

    # exact log(0.5 * erfcx(u)): exact log_ndtr + u^2 for u < 20, 5-term asymptotic for u >= 20
    u_mid = jnp.where(u_safe < 20.0, u_safe, 1.0)
    log_half_erfcx_mid = jsp.log_ndtr(-jnp.sqrt(2.0) * u_mid) + u_mid * u_mid
    u_big = jnp.where(u_safe >= 20.0, u_safe, 20.0)
    inv_u2 = 1.0 / (u_big * u_big)
    asymp_series = (
        1.0
        - 0.5 * inv_u2
        + 0.75 * (inv_u2 ** 2)
        - 1.875 * (inv_u2 ** 3)
        + 6.5625 * (inv_u2 ** 4)
    )
    log_half_erfcx_big = -jnp.log(2.0 * jnp.sqrt(jnp.pi) * u_big) + jnp.log(asymp_series)
    log_half_erfcx = jnp.where(u_safe < 20.0, log_half_erfcx_mid, log_half_erfcx_big)
    dev_right = (1.0 / d2_safe) - 2.0 * log_half_erfcx

    dev_pos_var = jnp.where(md2 > 1.0, dev_right, dev_left)
    dev_tiny_var = 2.0 * mu - (mu * mu) * delta2
    return jnp.where(use_tiny, dev_tiny_var, dev_pos_var)

#TODO: better name
def epistemic_poisson_nll(
    observed: jnp.ndarray,
    expected: jnp.ndarray,
    epistemic_var: jnp.ndarray | None = None,
    *,
    mode: EpistemicMode = "laplace",
    floor: float = 1e-12,
) -> jnp.ndarray:
    """Evaluate binned Poisson `2 * NLL` with optional epistemic variance.

    Given per-bin expected yield `mu_b` and epistemic template variance `sigma_b^2`,
    this introduces an independent per-bin multiplicative template nuisance
    `gamma_b ~ N(1, delta_b^2)` with relative variance `delta_b^2 = sigma_b^2 / mu_b^2`.

    Maximising the joint likelihood over `gamma_b` yields the exact closed-form
    positive root:

        gamma_hat_b = 0.5 * (1 - mu_b * delta_b^2 + sqrt((1 - mu_b * delta_b^2)^2 + 4 * n_b * delta_b^2))

    allowing for an interpolation uncertainty to be propagated smoothly inside
    `jax.jit`, `jax.grad`, and `jax.hessian` without adding extra parameters
    that one would need to optimised over.

    Parameters
    ----------
    observed : jnp.ndarray
        Observed bin counts `n_b` of shape `(B,)`.
    expected : jnp.ndarray
        Expected bin yields `mu_b` (for example `mu * S_b + B_b(alpha)`) of shape `(B,)`.
    epistemic_var : jnp.ndarray or None, optional
        Optional per-bin epistemic template variance `sigma_b^2` of shape `(B,)`.
        If `None`, falls back to the standard Poisson deviance.
    mode : {"none", "profile", "laplace"}, default="laplace"
        How epistemic variance is incorporated into the deviance:
        - `"none"`: standard Poisson deviance `2 * sum(mu - n * log(mu) + const)`.
        - `"profile"`: exact Barlow-Beeston-lite profiled `2 * NLL`.
        - `"laplace"`: exact 1D marginal for empty bins (`n_b == 0`) and
          Laplace-marginalised Barlow-Beeston-lite deviance with Occam factor
          `log(1 + n_b * delta_b^2 / gamma_hat_b^2)` for `n_b > 0`, preventing
          unbounded variance gaming.
    floor : float, default=1e-12
        Lower bound applied to `expected` yields for numerical stability.

    Returns
    -------
    jnp.ndarray
        Scalar total deviance (`2 * NLL`) summed across all bins.

    Raises
    ------
    ValueError
        If `mode` is not one of `"none"`, `"profile"`, or `"laplace"`.
    """
    obs = jnp.asarray(observed, dtype=jnp.float64)
    mu = jnp.maximum(jnp.asarray(expected, dtype=jnp.float64), floor)
    is_pos = obs > 0.0

    # poisson deviance: 2 * n * (r - log1p(r)) with r = (lam - n) / n
    def _pois_dev_per_bin(lam: jnp.ndarray) -> jnp.ndarray:
        obs_safe = jnp.where(is_pos, obs, 1.0)
        near = is_pos & (lam >= 0.5 * obs_safe) & (lam <= 2.0 * obs_safe)
        r = (jnp.where(near, lam, obs_safe) - obs_safe) / obs_safe
        unit_dev = jnp.where(
            jnp.abs(r) < 1e-4,
            (r * r) * (0.5 - r * (1.0 / 3.0 - r * (0.25 - r * (0.2 - r / 6.0)))),
            r - jnp.log1p(r),
        )
        far_dev = (lam - obs_safe) + obs_safe * (jnp.log(obs_safe) - jnp.log(lam))
        return 2.0 * jnp.where(is_pos, jnp.where(near, obs_safe * unit_dev, far_dev), lam)

    if mode == "none" or epistemic_var is None:
        return jnp.sum(_pois_dev_per_bin(mu))
    if mode not in ("profile", "laplace"):
        raise ValueError(f"Unknown mode={mode!r}; expected 'none', 'profile', or 'laplace'.")

    # clamp negative roundoff to 0 while preserving exact higher derivatives at var == 0
    # (avoids both jnp.maximum's 0.5 subgradient and discarding curvature on -1e-16 roundoff).
    var_raw = jnp.asarray(epistemic_var, dtype=jnp.float64)
    var = jnp.where(
        var_raw >= -1e-12 * jnp.maximum(mu * mu, 1.0),
        var_raw + jax.lax.stop_gradient(jnp.maximum(-var_raw, 0.0)),
        0.0,
    )
    delta2 = var / (mu * mu)

    # exact cancellation-free root
    # for obs == 0, disc = |b_term| so gamma_hat = max(b_term, 0) without differentiating sqrt(0).
    b_term = 1.0 - mu * delta2
    radicand_pos = jnp.where(is_pos, b_term * b_term + 4.0 * obs * delta2, 1.0)
    disc_pos = jnp.sqrt(radicand_pos)
    gamma_pos_hi = 0.5 * (b_term + disc_pos)
    denom_lo = jnp.where(b_term < 0.0, disc_pos - b_term, 1.0)
    gamma_pos_lo = (2.0 * obs * delta2) / denom_lo
    gamma_hat_pos = jnp.where(b_term >= 0.0, gamma_pos_hi, gamma_pos_lo)

    gamma = jnp.where(is_pos, gamma_hat_pos, 1.0)
    pois = _pois_dev_per_bin(gamma * mu)

    # rationalising (gamma - 1) keeps the penalty accurate even as delta2 tends to zero.
    resid = 2.0 * (obs - mu) / (1.0 + mu * delta2 + disc_pos)
    dev_pos = pois + delta2 * resid ** 2

    if mode == "profile":
        boundary = mu * delta2 > 1.0
        dev_zero = jnp.where(boundary, 1.0 / jnp.where(boundary, delta2, 1.0),
                             mu * (2.0 - mu * delta2))
    else:
        dev_pos = dev_pos + jnp.log1p((obs * delta2 / gamma) / gamma)
        dev_zero = _exact_empty_bin_laplace_dev(
            jnp.where(is_pos, 1.0, mu), jnp.where(is_pos, 0.0, delta2)
        )
    return jnp.sum(jnp.where(is_pos, dev_pos, dev_zero))
