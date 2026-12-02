"""Causal winsorized EWMA volatility estimator."""

import math

from bocpd_kalman_ntz.domain.config import EngineConfig
from bocpd_kalman_ntz.domain.errors import NumericalInstabilityError
from bocpd_kalman_ntz.domain.types import VolatilityState, VolatilityStep


def initial_volatility_state(config: EngineConfig) -> VolatilityState:
    """Create the initial causal volatility state from engine configuration."""
    if (
        not math.isfinite(config.sigma_min)
        or config.sigma_min <= 0.0
        or not math.isfinite(config.sigma_init)
        or config.sigma_init < config.sigma_min
    ):
        raise NumericalInstabilityError(
            "Invalid initial volatility bounds: require sigma_init >= sigma_min > 0."
        )
    return VolatilityState(
        sigma=float(config.sigma_init),
        last_close=None,
        step_count=0,
    )


def safe_log_return(price_curr: float, price_prev: float, eps: float = 1e-12) -> float:
    """Compute strictly positive guarded log return ln(max(P_t, eps) / max(P_{t-1}, eps))."""
    if not math.isfinite(price_curr) or price_curr <= 0.0:
        raise NumericalInstabilityError(
            f"Current price must be finite and strictly positive, got {price_curr!r}."
        )
    if not math.isfinite(price_prev) or price_prev <= 0.0:
        raise NumericalInstabilityError(
            f"Previous price must be finite and strictly positive, got {price_prev!r}."
        )
    if not math.isfinite(eps) or eps <= 0.0:
        raise NumericalInstabilityError(
            f"Epsilon floor must be finite and strictly positive, got {eps!r}."
        )

    log_ret = math.log(max(price_curr, eps) / max(price_prev, eps))
    if not math.isfinite(log_ret):
        raise NumericalInstabilityError(
            f"Computed log return is non-finite for prices ({price_curr!r}, {price_prev!r})."
        )
    return log_ret


def update_volatility(
    state: VolatilityState,
    close_price: float,
    config: EngineConfig,
) -> VolatilityStep:
    """Advance causal winsorized EWMA volatility using strictly prior sigma_{t-1}."""
    if not math.isfinite(close_price) or close_price <= 0.0:
        raise NumericalInstabilityError(
            f"Close price must be finite and strictly positive, got {close_price!r}."
        )
    if not math.isfinite(config.sigma_min) or config.sigma_min <= 0.0:
        raise NumericalInstabilityError(
            f"config.sigma_min must be finite and strictly positive, got {config.sigma_min!r}."
        )
    if not math.isfinite(state.sigma) or state.sigma < config.sigma_min:
        raise NumericalInstabilityError(
            f"State sigma must be finite and >= sigma_min ({config.sigma_min}), "
            f"got {state.sigma!r}."
        )
    if state.step_count < 0:
        raise NumericalInstabilityError(
            f"Volatility state step_count must be non-negative, got {state.step_count}."
        )

    close_val = float(close_price)

    if state.last_close is None:
        sigma_prev = max(float(state.sigma), config.sigma_min)
        next_state = VolatilityState(
            sigma=sigma_prev,
            last_close=close_val,
            step_count=state.step_count + 1,
        )
        return VolatilityStep(
            state=next_state,
            sigma_prev=sigma_prev,
            sigma_curr=sigma_prev,
            log_return=0.0,
            winsorized_return=0.0,
            z_score=0.0,
        )

    sigma_prev = float(state.sigma)
    r_t = safe_log_return(close_val, state.last_close, config.eps)
    # Strictly causal: standardize using prior volatility sigma_{t-1}, never sigma_t.
    z_t = r_t / sigma_prev
    bound = config.winsor_clip_z * sigma_prev
    r_tilde = min(max(r_t, -bound), bound)
    alpha = config.alpha_sigma
    var_curr = max(
        config.sigma_min * config.sigma_min,
        (1.0 - alpha) * (sigma_prev * sigma_prev) + alpha * (r_tilde * r_tilde),
    )
    sigma_curr = max(config.sigma_min, math.sqrt(var_curr))

    if not (
        math.isfinite(r_t)
        and math.isfinite(z_t)
        and math.isfinite(r_tilde)
        and math.isfinite(sigma_curr)
    ):
        raise NumericalInstabilityError(
            "Non-finite value encountered during causal volatility update."
        )

    next_state = VolatilityState(
        sigma=sigma_curr,
        last_close=close_val,
        step_count=state.step_count + 1,
    )
    return VolatilityStep(
        state=next_state,
        sigma_prev=sigma_prev,
        sigma_curr=sigma_curr,
        log_return=r_t,
        winsorized_return=r_tilde,
        z_score=z_t,
    )
