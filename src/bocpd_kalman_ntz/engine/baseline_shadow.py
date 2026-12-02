"""Strictly causal Baseline Shadow (Donchian 20/10 + Dual-EMA 12/48) benchmark."""

import math

from bocpd_kalman_ntz.domain.config import EngineConfig
from bocpd_kalman_ntz.domain.errors import NumericalInstabilityError, RiskGateViolationError
from bocpd_kalman_ntz.domain.types import BaselineAssetState, CovarianceState, VolatilityStep
from bocpd_kalman_ntz.engine.portfolio_ntz import (
    enforce_risk_budget,
    shrunk_annualized_covariance,
)


def initial_baseline_state(symbol: str) -> BaselineAssetState:
    """Create initial causal state for the Donchian + Dual-EMA Baseline Shadow."""
    return BaselineAssetState(
        symbol=symbol,
        prior_highs=(),
        prior_lows=(),
        ema_fast=0.0,
        ema_slow=0.0,
        donchian_pos=0.0,
        step_count=0,
    )


def update_baseline_asset(
    state: BaselineAssetState,
    high_price: float,
    low_price: float,
    close_price: float,
    config: EngineConfig,
) -> BaselineAssetState:
    """Advance causal Donchian 20/10 + Dual-EMA 12/48 state using strictly prior channel bounds."""
    if not (
        math.isfinite(high_price)
        and math.isfinite(low_price)
        and math.isfinite(close_price)
        and high_price > 0.0
        and low_price > 0.0
        and close_price > 0.0
    ):
        raise NumericalInstabilityError(
            f"Baseline OHLC prices must be finite and positive for {state.symbol!r}: "
            f"high={high_price!r}, low={low_price!r}, close={close_price!r}."
        )
    if high_price < low_price:
        raise NumericalInstabilityError(
            f"Baseline high_price ({high_price}) < low_price ({low_price}) for {state.symbol!r}."
        )
    if state.step_count < 0:
        raise NumericalInstabilityError(
            f"Baseline step_count must be non-negative for {state.symbol!r}."
        )

    win = config.donchian_entry_window
    high_val = float(high_price)
    low_val = float(low_price)
    close_val = float(close_price)

    if state.step_count == 0:
        ema_fast = close_val
        ema_slow = close_val
        pos = 0.0
    else:
        alpha_fast = 2.0 / float(config.ema_fast_span + 1)
        alpha_slow = 2.0 / float(config.ema_slow_span + 1)
        ema_fast = (1.0 - alpha_fast) * state.ema_fast + alpha_fast * close_val
        ema_slow = (1.0 - alpha_slow) * state.ema_slow + alpha_slow * close_val
        pos = state.donchian_pos

        if len(state.prior_highs) >= config.donchian_entry_window:
            entry_high = max(state.prior_highs[-config.donchian_entry_window :])
            entry_low = min(state.prior_lows[-config.donchian_entry_window :])
            exit_high = max(state.prior_highs[-config.donchian_exit_window :])
            exit_low = min(state.prior_lows[-config.donchian_exit_window :])

            if close_val > entry_high:
                pos = 1.0
            elif close_val < entry_low:
                pos = -1.0
            elif (state.donchian_pos > 0.0 and close_val < exit_low) or (
                state.donchian_pos < 0.0 and close_val > exit_high
            ):
                pos = 0.0

    new_highs = (*state.prior_highs, high_val)[-win:]
    new_lows = (*state.prior_lows, low_val)[-win:]

    return BaselineAssetState(
        symbol=state.symbol,
        prior_highs=new_highs,
        prior_lows=new_lows,
        ema_fast=ema_fast,
        ema_slow=ema_slow,
        donchian_pos=pos,
        step_count=state.step_count + 1,
    )


def compute_baseline_weights(
    states: dict[str, BaselineAssetState],
    vol_steps: dict[str, VolatilityStep],
    cov_state: CovarianceState,
    config: EngineConfig,
) -> dict[str, float]:
    """Compute risk-targeted Baseline Shadow weights sharing identical risk/covariance gates."""
    if set(states.keys()) != set(config.symbols) or set(vol_steps.keys()) != set(config.symbols):
        raise RiskGateViolationError(
            "Baseline states and vol_steps keys must match config.symbols."
        )

    bars_per_year_sqrt = math.sqrt(float(config.bars_per_year))
    raw_weights: dict[str, float] = {}
    variances_fallback: dict[str, float] = {}

    for sym in config.symbols:
        st = states[sym]
        vs = vol_steps[sym]
        if vs.sigma_curr < config.sigma_min:
            raise NumericalInstabilityError(
                f"Baseline volatility below sigma_min for {sym!r}: {vs.sigma_curr!r}."
            )
        if st.step_count < config.ema_slow_span:
            raw_sig = 0.0
        else:
            if st.ema_fast > st.ema_slow:
                ema_sig = 1.0
            elif st.ema_fast < st.ema_slow:
                ema_sig = -1.0
            else:
                ema_sig = 0.0
            raw_sig = 0.5 * st.donchian_pos + 0.5 * ema_sig

        sigma_ann = vs.sigma_curr * bars_per_year_sqrt
        raw_weights[sym] = raw_sig * (config.sigma_target / sigma_ann)
        variances_fallback[sym] = vs.sigma_curr * vs.sigma_curr

    sigma_ann_mat = shrunk_annualized_covariance(cov_state, variances_fallback, config)
    return enforce_risk_budget(raw_weights, sigma_ann_mat, config)
