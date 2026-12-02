"""Bayesian Online Changepoint Detection (BOCPD) with conjugate Normal-Inverse-Gamma priors."""

import math

import numpy as np
from numpy.typing import NDArray
from scipy.special import gammaln, logsumexp

from bocpd_kalman_ntz.domain.config import EngineConfig
from bocpd_kalman_ntz.domain.errors import NumericalInstabilityError
from bocpd_kalman_ntz.domain.types import BocpdState

_PRE_RENORM_MASS_TOL = 1e-9


def initial_bocpd_state(config: EngineConfig) -> BocpdState:
    """Create the initial BOCPD run-length posterior state from NIG priors."""
    if not (
        math.isfinite(config.nig_mu_0)
        and math.isfinite(config.nig_kappa_0)
        and math.isfinite(config.nig_alpha_0)
        and math.isfinite(config.nig_beta_0)
        and config.nig_kappa_0 > 0.0
        and config.nig_alpha_0 > 0.0
        and config.nig_beta_0 > 0.0
    ):
        raise NumericalInstabilityError("Invalid NIG prior parameters in EngineConfig.")

    return BocpdState(
        log_run_probs=(0.0,),
        run_probs=(1.0,),
        mu=(float(config.nig_mu_0),),
        kappa=(float(config.nig_kappa_0),),
        alpha=(float(config.nig_alpha_0),),
        beta=(float(config.nig_beta_0),),
        p_cp=1.0,
        step_count=0,
    )


def student_t_log_predictive(
    z: float,
    mu: NDArray[np.float64],
    kappa: NDArray[np.float64],
    alpha: NDArray[np.float64],
    beta: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate exact Student-t log predictive density across all run-length NIG bins."""
    if not math.isfinite(z):
        raise NumericalInstabilityError(
            f"Standardized return z must be finite, got {z!r}."
        )

    mu_arr = np.asarray(mu, dtype=np.float64)
    kappa_arr = np.asarray(kappa, dtype=np.float64)
    alpha_arr = np.asarray(alpha, dtype=np.float64)
    beta_arr = np.asarray(beta, dtype=np.float64)

    if mu_arr.size == 0 or not (
        mu_arr.shape == kappa_arr.shape == alpha_arr.shape == beta_arr.shape
    ):
        raise NumericalInstabilityError(
            "NIG parameter arrays must be non-empty and share identical shapes."
        )

    if not (
        np.all(np.isfinite(mu_arr))
        and np.all(np.isfinite(kappa_arr))
        and np.all(np.isfinite(alpha_arr))
        and np.all(np.isfinite(beta_arr))
    ):
        raise NumericalInstabilityError("NIG parameter arrays must contain only finite values.")

    if bool(np.any(kappa_arr <= 0.0) or np.any(alpha_arr <= 0.0) or np.any(beta_arr <= 0.0)):
        raise NumericalInstabilityError("NIG parameters kappa, alpha, and beta must be > 0.")

    scale_sq = (2.0 * beta_arr * (kappa_arr + 1.0)) / kappa_arr
    if not np.all(np.isfinite(scale_sq)) or bool(np.any(scale_sq <= 0.0)):
        raise NumericalInstabilityError(
            "Student-t predictive scale_sq became non-finite or non-positive."
        )

    diff = float(z) - mu_arr
    log_pdf = np.asarray(
        gammaln(alpha_arr + 0.5)
        - gammaln(alpha_arr)
        - 0.5 * np.log(np.pi * scale_sq)
        - (alpha_arr + 0.5) * np.log1p((diff * diff) / scale_sq),
        dtype=np.float64,
    )
    if not np.all(np.isfinite(log_pdf)):
        raise NumericalInstabilityError("Student-t log predictive produced non-finite values.")

    return log_pdf


def update_bocpd(state: BocpdState, z_t: float, config: EngineConfig) -> BocpdState:
    """Update run-length posterior and conjugate NIG sufficient statistics in log space."""
    if not math.isfinite(z_t):
        raise NumericalInstabilityError(
            f"Standardized return z_t must be finite, got {z_t!r}."
        )
    if state.step_count < 0:
        raise NumericalInstabilityError(
            f"BOCPD state step_count must be non-negative, got {state.step_count}."
        )
    if not math.isfinite(state.p_cp) or not (0.0 <= state.p_cp <= 1.0):
        raise NumericalInstabilityError(
            f"BOCPD state p_cp must lie in [0, 1], got {state.p_cp!r}."
        )

    n_bins = len(state.log_run_probs)
    if n_bins == 0 or any(
        len(seq) != n_bins
        for seq in (state.run_probs, state.mu, state.kappa, state.alpha, state.beta)
    ):
        raise NumericalInstabilityError(
            "BOCPD state tuples must be non-empty and have identical lengths."
        )

    log_r = np.asarray(state.log_run_probs, dtype=np.float64)
    run_r = np.asarray(state.run_probs, dtype=np.float64)
    mu = np.asarray(state.mu, dtype=np.float64)
    kappa = np.asarray(state.kappa, dtype=np.float64)
    alpha = np.asarray(state.alpha, dtype=np.float64)
    beta = np.asarray(state.beta, dtype=np.float64)

    if not (
        np.all(np.isfinite(log_r))
        and np.all(np.isfinite(run_r))
        and np.all(np.isfinite(mu))
        and np.all(np.isfinite(kappa))
        and np.all(np.isfinite(alpha))
        and np.all(np.isfinite(beta))
    ):
        raise NumericalInstabilityError("BOCPD state contains non-finite values.")

    if bool(np.any(run_r < 0.0)):
        raise NumericalInstabilityError("BOCPD run probabilities must be non-negative.")

    if bool(np.any(kappa <= 0.0) or np.any(alpha <= 0.0) or np.any(beta <= 0.0)):
        raise NumericalInstabilityError("BOCPD NIG parameters kappa, alpha, beta must be > 0.")

    z_val = float(z_t)
    log_pred = student_t_log_predictive(z_val, mu, kappa, alpha, beta)

    hazard = config.hazard_rate
    if not math.isfinite(hazard) or not (0.0 < hazard < 1.0):
        raise NumericalInstabilityError(
            f"Hazard rate must lie strictly in (0, 1), got {hazard!r}."
        )

    log_h = math.log(hazard)
    log_1_minus_h = math.log1p(-hazard)

    log_growth = log_r + log_pred + log_1_minus_h
    log_cp = float(np.asarray(logsumexp(log_r + log_pred + log_h), dtype=np.float64))
    if not math.isfinite(log_cp) or not np.all(np.isfinite(log_growth)):
        raise NumericalInstabilityError("BOCPD joint log-probabilities became non-finite.")

    log_joint = np.concatenate((np.array([log_cp], dtype=np.float64), log_growth))

    # Conjugate NIG sufficient-statistic updates for surviving run lengths.
    kappa_post = kappa + 1.0
    mu_post = (kappa * mu + z_val) / kappa_post
    alpha_post = alpha + 0.5
    beta_post = beta + (kappa * np.square(z_val - mu)) / (2.0 * kappa_post)

    mu_new = np.concatenate((np.array([config.nig_mu_0], dtype=np.float64), mu_post))
    kappa_new = np.concatenate((np.array([config.nig_kappa_0], dtype=np.float64), kappa_post))
    alpha_new = np.concatenate((np.array([config.nig_alpha_0], dtype=np.float64), alpha_post))
    beta_new = np.concatenate((np.array([config.nig_beta_0], dtype=np.float64), beta_post))

    # Truncate at l_max by absorbing overflow tail bins into slot l_max via moment matching.
    if log_joint.size > config.l_max + 1:
        tail_slice = log_joint[config.l_max :]
        log_merged = float(np.asarray(logsumexp(tail_slice), dtype=np.float64))
        if not math.isfinite(log_merged):
            raise NumericalInstabilityError("BOCPD tail-merge logsumexp is non-finite.")

        weights = np.exp(tail_slice - log_merged)
        weight_sum = float(np.sum(weights))
        if not math.isfinite(weight_sum) or weight_sum <= 0.0:
            raise NumericalInstabilityError(
                "BOCPD tail-merge weights are non-finite or non-positive."
            )
        weights = weights / weight_sum

        log_joint[config.l_max] = log_merged
        mu_new[config.l_max] = float(np.dot(weights, mu_new[config.l_max :]))
        kappa_new[config.l_max] = float(np.dot(weights, kappa_new[config.l_max :]))
        alpha_new[config.l_max] = float(np.dot(weights, alpha_new[config.l_max :]))
        beta_new[config.l_max] = float(np.dot(weights, beta_new[config.l_max :]))

        keep_len = config.l_max + 1
        log_joint = log_joint[:keep_len]
        mu_new = mu_new[:keep_len]
        kappa_new = kappa_new[:keep_len]
        alpha_new = alpha_new[:keep_len]
        beta_new = beta_new[:keep_len]

    log_evidence = float(np.asarray(logsumexp(log_joint), dtype=np.float64))
    if not math.isfinite(log_evidence):
        raise NumericalInstabilityError("BOCPD log evidence is non-finite.")

    log_probs = log_joint - log_evidence
    probs_raw = np.exp(log_probs)
    prob_sum = float(np.sum(probs_raw))
    if not math.isfinite(prob_sum) or prob_sum <= 0.0:
        raise NumericalInstabilityError("BOCPD probability sum is non-finite or non-positive.")

    pre_norm_tol = max(_PRE_RENORM_MASS_TOL, config.mass_norm_tol)
    if not (abs(prob_sum - 1.0) < pre_norm_tol):
        raise NumericalInstabilityError(
            f"BOCPD pre-renormalization mass drift exceeded tolerance: sum={prob_sum!r}."
        )

    probs = probs_raw / prob_sum
    if not (
        np.all(np.isfinite(log_probs))
        and np.all(np.isfinite(probs))
        and np.all(np.isfinite(mu_new))
        and np.all(np.isfinite(kappa_new))
        and np.all(np.isfinite(alpha_new))
        and np.all(np.isfinite(beta_new))
    ):
        raise NumericalInstabilityError("BOCPD posterior arrays contain non-finite values.")

    if bool(np.any(kappa_new <= 0.0) or np.any(alpha_new <= 0.0) or np.any(beta_new <= 0.0)):
        raise NumericalInstabilityError("BOCPD updated NIG parameters must remain > 0.")

    norm_sum = float(np.sum(probs))
    if not (abs(norm_sum - 1.0) < config.mass_norm_tol):
        raise NumericalInstabilityError(
            f"BOCPD probability mass drift after normalization: sum={norm_sum!r}."
        )

    p_cp = float(min(1.0, max(0.0, float(np.sum(probs[: config.k_cp + 1])))))
    if not math.isfinite(p_cp):
        raise NumericalInstabilityError(
            f"BOCPD changepoint probability p_cp is non-finite: {p_cp!r}."
        )

    return BocpdState(
        log_run_probs=tuple(float(x) for x in log_probs),
        run_probs=tuple(float(x) for x in probs),
        mu=tuple(float(x) for x in mu_new),
        kappa=tuple(float(x) for x in kappa_new),
        alpha=tuple(float(x) for x in alpha_new),
        beta=tuple(float(x) for x in beta_new),
        p_cp=p_cp,
        step_count=state.step_count + 1,
    )
