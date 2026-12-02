"""Multi-asset portfolio targeting, covariance shrinkage, and cubic NTZ control."""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from bocpd_kalman_ntz.domain.config import EngineConfig
from bocpd_kalman_ntz.domain.errors import NumericalInstabilityError, RiskGateViolationError
from bocpd_kalman_ntz.domain.types import (
    AssetSignal,
    BocpdState,
    CovarianceState,
    KalmanState,
    PortfolioDecision,
    RebalanceAction,
    VolatilityStep,
)


def _validate_symbol_mapping(
    mapping: dict[str, float],
    symbols: tuple[str, ...],
    label: str,
) -> None:
    if set(mapping.keys()) != set(symbols):
        raise RiskGateViolationError(
            f"{label} keys {sorted(mapping.keys())} do not match config symbols {list(symbols)}."
        )
    for sym in symbols:
        val = mapping[sym]
        if not math.isfinite(val):
            raise NumericalInstabilityError(
                f"{label}[{sym!r}] must be finite, got {val!r}."
            )


def _validate_covariance_matrix(
    matrix: NDArray[np.float64],
    n: int,
    min_var: float,
    psd_tol: float,
    label: str,
) -> None:
    if matrix.shape != (n, n):
        raise NumericalInstabilityError(
            f"{label} must have shape ({n}, {n}), got {matrix.shape}."
        )
    if not bool(np.all(np.isfinite(matrix))):
        raise NumericalInstabilityError(f"{label} contains non-finite values.")
    diag = np.diag(matrix)
    if bool(np.any(diag < min_var - psd_tol)):
        raise NumericalInstabilityError(
            f"{label} diagonal variance fell below minimum variance floor ({min_var})."
        )
    sym_mat = 0.5 * (matrix + matrix.T)
    eigvals = np.linalg.eigvalsh(sym_mat)
    min_eig = float(np.min(eigvals))
    if not math.isfinite(min_eig) or min_eig < -psd_tol:
        raise NumericalInstabilityError(
            f"{label} failed positive-semidefinite check (min eigenvalue={min_eig:.3e})."
        )


def initial_covariance_state(config: EngineConfig) -> CovarianceState:
    """Create initial diagonal per-bar covariance matrix state."""
    n = len(config.symbols)
    init_var = float(config.sigma_init) * float(config.sigma_init)
    matrix = tuple(
        tuple(init_var if i == j else 0.0 for j in range(n))
        for i in range(n)
    )
    return CovarianceState(symbols=config.symbols, matrix=matrix, step_count=0)


def update_covariance(
    state: CovarianceState,
    winsorized_returns: dict[str, float],
    config: EngineConfig,
) -> CovarianceState:
    """Update causal EWMA per-bar covariance matrix using winsorized asset returns."""
    if state.symbols != config.symbols:
        raise NumericalInstabilityError(
            f"CovarianceState symbols {state.symbols} do not match config {config.symbols}."
        )
    _validate_symbol_mapping(winsorized_returns, config.symbols, "winsorized_returns")

    n = len(config.symbols)
    min_var = float(config.sigma_min) * float(config.sigma_min)
    cov_prev = np.asarray(state.matrix, dtype=np.float64)
    _validate_covariance_matrix(cov_prev, n, min_var, config.eps, "prev covariance")

    ret_vec = np.array([winsorized_returns[s] for s in config.symbols], dtype=np.float64)
    outer = np.outer(ret_vec, ret_vec)
    alpha = config.alpha_sigma
    cov_raw = (1.0 - alpha) * cov_prev + alpha * outer
    cov_sym = 0.5 * (cov_raw + cov_raw.T)

    diag_floored = np.maximum(np.diag(cov_sym), min_var)
    np.fill_diagonal(cov_sym, diag_floored)
    _validate_covariance_matrix(cov_sym, n, min_var, config.eps, "updated covariance")

    matrix_tuple = tuple(
        tuple(float(cov_sym[i, j]) for j in range(n))
        for i in range(n)
    )
    return CovarianceState(
        symbols=config.symbols,
        matrix=matrix_tuple,
        step_count=state.step_count + 1,
    )


def shrunk_annualized_covariance(
    state: CovarianceState,
    variances_fallback: dict[str, float],
    config: EngineConfig,
) -> NDArray[np.float64]:
    """Compute diagonally shrunk annualized covariance matrix verified finite and PSD."""
    if state.symbols != config.symbols:
        raise NumericalInstabilityError(
            f"CovarianceState symbols {state.symbols} do not match config {config.symbols}."
        )
    _validate_symbol_mapping(variances_fallback, config.symbols, "variances_fallback")

    n = len(config.symbols)
    min_var = float(config.sigma_min) * float(config.sigma_min)

    if state.step_count > 1:
        raw_mat = np.asarray(state.matrix, dtype=np.float64)
        _validate_covariance_matrix(raw_mat, n, min_var, config.eps, "raw covariance")
    else:
        diag_vars = np.array(
            [max(float(variances_fallback[s]), min_var) for s in config.symbols],
            dtype=np.float64,
        )
        raw_mat = np.diag(diag_vars)

    lam = config.cov_shrinkage
    diag_mat = np.diag(np.diag(raw_mat))
    shrunk = (1.0 - lam) * raw_mat + lam * diag_mat
    np.fill_diagonal(shrunk, np.maximum(np.diag(shrunk), min_var))
    shrunk_sym = 0.5 * (shrunk + shrunk.T)

    ann_mat = np.asarray(shrunk_sym * float(config.bars_per_year), dtype=np.float64)
    _validate_covariance_matrix(
        ann_mat,
        n,
        min_var * float(config.bars_per_year),
        config.eps,
        "annualized covariance",
    )
    return ann_mat


def enforce_risk_budget(
    raw_weights: dict[str, float],
    sigma_ann_mat: NDArray[np.float64],
    config: EngineConfig,
) -> dict[str, float]:
    """Clip per-asset weights and jointly scale to satisfy volatility and gross leverage caps."""
    _validate_symbol_mapping(raw_weights, config.symbols, "raw_weights")

    n = len(config.symbols)
    if sigma_ann_mat.shape != (n, n) or not bool(np.all(np.isfinite(sigma_ann_mat))):
        raise NumericalInstabilityError(
            "sigma_ann_mat must be a finite square matrix matching config.symbols."
        )
    sym_cov = 0.5 * (sigma_ann_mat + sigma_ann_mat.T)
    min_eig = float(np.min(np.linalg.eigvalsh(sym_cov)))
    if not math.isfinite(min_eig) or min_eig < -config.eps:
        raise NumericalInstabilityError(
            f"sigma_ann_mat failed PSD check (min eigenvalue={min_eig:.3e})."
        )

    w_clipped = np.array(
        [
            max(-config.max_asset_weight, min(config.max_asset_weight, float(raw_weights[s])))
            for s in config.symbols
        ],
        dtype=np.float64,
    )
    port_var = float(w_clipped @ sym_cov @ w_clipped)
    port_vol = math.sqrt(max(0.0, port_var))
    gross = float(np.sum(np.abs(w_clipped)))

    vol_scale = config.sigma_target / port_vol if port_vol > config.sigma_target else 1.0
    lev_scale = config.max_gross_leverage / gross if gross > config.max_gross_leverage else 1.0
    scale = min(1.0, vol_scale, lev_scale)

    w_scaled = w_clipped * scale
    w_clean = np.where(np.abs(w_scaled) < config.flat_weight_eps, 0.0, w_scaled)

    final_var = float(w_clean @ sym_cov @ w_clean)
    final_gross = float(np.sum(np.abs(w_clean)))
    tol = config.flat_weight_eps
    if not math.isfinite(final_var) or not math.isfinite(final_gross):
        raise NumericalInstabilityError("Risk budget verification produced non-finite values.")
    if final_var > (config.sigma_target * config.sigma_target) + tol:
        raise RiskGateViolationError(
            f"Post-clamp portfolio variance {final_var:.6e} exceeds target^2 "
            f"{config.sigma_target * config.sigma_target:.6e}."
        )
    if final_gross > config.max_gross_leverage + tol:
        raise RiskGateViolationError(
            f"Post-clamp gross leverage {final_gross:.6f} exceeds max "
            f"{config.max_gross_leverage:.6f}."
        )

    return {sym: float(w_clean[idx]) for idx, sym in enumerate(config.symbols)}


def update_funding_ewma(
    prev_funding_bar: float,
    new_funding_rate: float | None,
    funding_interval_minutes: int,
    config: EngineConfig,
) -> float:
    """Update causal per-4H-bar funding drift EWMA from settled perpetual funding rate."""
    if not math.isfinite(prev_funding_bar):
        raise NumericalInstabilityError(
            f"prev_funding_bar must be finite, got {prev_funding_bar!r}."
        )
    if new_funding_rate is None:
        return float(prev_funding_bar)
    if not math.isfinite(new_funding_rate):
        raise NumericalInstabilityError(
            f"new_funding_rate must be finite, got {new_funding_rate!r}."
        )
    if funding_interval_minutes <= 0:
        raise NumericalInstabilityError(
            f"funding_interval_minutes must be positive, got {funding_interval_minutes}."
        )

    rate_per_bar = float(new_funding_rate) * (
        float(config.bar_minutes) / float(funding_interval_minutes)
    )
    alpha = config.alpha_funding
    updated = (1.0 - alpha) * float(prev_funding_bar) + alpha * rate_per_bar
    if not math.isfinite(updated):
        raise NumericalInstabilityError("Updated funding EWMA is non-finite.")
    return updated


def compute_ntz_band(
    c_eff: float,
    sigma_w_sq: float,
    gamma: float,
    sigma_t: float,
    config: EngineConfig,
) -> float:
    """Compute cubic No-Trade Zone half-width delta_t clamped to [delta_min, delta_max]."""
    if not (
        math.isfinite(c_eff)
        and math.isfinite(sigma_w_sq)
        and math.isfinite(gamma)
        and math.isfinite(sigma_t)
    ):
        raise NumericalInstabilityError("All NTZ band inputs must be finite.")
    if c_eff < 0.0:
        raise NumericalInstabilityError(f"c_eff must be non-negative, got {c_eff!r}.")
    if gamma <= 0.0:
        raise NumericalInstabilityError(f"gamma must be strictly positive, got {gamma!r}.")
    if sigma_t < config.sigma_min:
        raise NumericalInstabilityError(
            f"sigma_t must be >= sigma_min ({config.sigma_min}), got {sigma_t!r}."
        )

    effective_sw2 = max(float(sigma_w_sq), config.sigma_w_sq_min)
    denom = 2.0 * float(gamma) * (float(sigma_t) * float(sigma_t))
    raw_delta = float(((3.0 * float(c_eff) * effective_sw2) / denom) ** (1.0 / 3.0))
    if not math.isfinite(raw_delta):
        raise NumericalInstabilityError("Computed NTZ band delta_t is non-finite.")
    return min(config.delta_max, max(config.delta_min, raw_delta))


def compute_hard_stop_price(
    close_price: float,
    sigma_prev: float,
    weight: float,
    config: EngineConfig,
) -> float | None:
    """Compute catastrophe hard-stop price P_t * exp(-/+ k * sigma_{t-1}) for active weights."""
    if not math.isfinite(close_price) or close_price <= 0.0:
        raise NumericalInstabilityError(
            f"close_price must be finite and positive, got {close_price!r}."
        )
    if not math.isfinite(sigma_prev) or sigma_prev < config.sigma_min:
        raise NumericalInstabilityError(
            f"sigma_prev must be finite and >= sigma_min ({config.sigma_min}), got {sigma_prev!r}."
        )
    if not math.isfinite(weight):
        raise NumericalInstabilityError(f"weight must be finite, got {weight!r}.")

    if abs(weight) <= config.flat_weight_eps:
        return None

    mult = config.hard_stop_sigma_mult * float(sigma_prev)
    stop_price = (
        float(close_price) * math.exp(-mult)
        if weight > 0.0
        else float(close_price) * math.exp(mult)
    )
    if not math.isfinite(stop_price) or stop_price <= 0.0:
        raise NumericalInstabilityError(
            f"Computed hard-stop price is invalid: {stop_price!r}."
        )
    return stop_price


@dataclass(frozen=True, slots=True)
class NtzControlResult:
    """Output of the reusable cubic No-Trade Zone and post-NTZ risk-budget kernel."""

    final_weights: dict[str, float]
    ntz_deltas: dict[str, float]
    actions: dict[str, RebalanceAction]
    hard_stop_prices: dict[str, float | None]
    sigma_w_sq: dict[str, float]
    portfolio_ann_vol: float
    gross_leverage: float


def apply_ntz_control(
    symbols: tuple[str, ...],
    target_weights: dict[str, float],
    prev_weights: dict[str, float],
    prev_target_weights: dict[str, float],
    sigma_w_sq: dict[str, float],
    sigma_curr: dict[str, float],
    sigma_prev: dict[str, float],
    close_prices: dict[str, float],
    cov_ann: NDArray[np.float64],
    config: EngineConfig,
    mu_net_by_symbol: dict[str, float] | None = None,
    fixed_delta: float | None = None,
) -> NtzControlResult:
    """Apply cubic or fixed NTZ, optional 3x friction gate, risk budget, and hard stops."""
    if symbols != config.symbols:
        raise RiskGateViolationError(
            f"symbols {symbols} do not match config.symbols {config.symbols}."
        )
    _validate_symbol_mapping(target_weights, symbols, "target_weights")
    _validate_symbol_mapping(prev_weights, symbols, "prev_weights")
    _validate_symbol_mapping(prev_target_weights, symbols, "prev_target_weights")
    _validate_symbol_mapping(sigma_w_sq, symbols, "sigma_w_sq")
    _validate_symbol_mapping(sigma_curr, symbols, "sigma_curr")
    _validate_symbol_mapping(sigma_prev, symbols, "sigma_prev")
    _validate_symbol_mapping(close_prices, symbols, "close_prices")
    if mu_net_by_symbol is not None:
        _validate_symbol_mapping(mu_net_by_symbol, symbols, "mu_net_by_symbol")

    for sym in symbols:
        if close_prices[sym] <= 0.0:
            raise NumericalInstabilityError(
                f"close_prices[{sym!r}] must be strictly positive, got {close_prices[sym]!r}."
            )
        if sigma_curr[sym] < config.sigma_min or sigma_prev[sym] < config.sigma_min:
            raise NumericalInstabilityError(
                f"Volatility below sigma_min for {sym!r}: prev={sigma_prev[sym]}, "
                f"curr={sigma_curr[sym]}."
            )

    if fixed_delta is not None and (
        isinstance(fixed_delta, bool) or not math.isfinite(fixed_delta) or fixed_delta <= 0.0
    ):
        raise NumericalInstabilityError(
            f"fixed_delta must be finite and strictly positive, got {fixed_delta!r}."
        )

    new_sigma_w_sq: dict[str, float] = {}
    ntz_deltas: dict[str, float] = {}
    cand_weights: dict[str, float] = {}
    actions: dict[str, RebalanceAction] = {}

    friction_threshold = 2.0 * config.friction_multiplier * config.c_eff

    for sym in symbols:
        dw = target_weights[sym] - prev_target_weights[sym]
        sw2 = max(
            config.sigma_w_sq_min,
            (1.0 - config.alpha_sigma) * sigma_w_sq[sym] + config.alpha_sigma * (dw * dw),
        )
        new_sigma_w_sq[sym] = sw2

        if fixed_delta is not None:
            delta_t = float(fixed_delta)
        else:
            delta_t = compute_ntz_band(
                config.c_eff,
                sw2,
                config.risk_aversion_gamma,
                sigma_curr[sym],
                config,
            )
        ntz_deltas[sym] = delta_t

        prev_w = float(prev_weights[sym])
        target_w = target_weights[sym]
        diff = target_w - prev_w

        if abs(diff) <= delta_t:
            w_cand = prev_w
            action = RebalanceAction.HOLD_NTZ
        else:
            w_cand = target_w - math.copysign(delta_t, diff)
            action = RebalanceAction.REBALANCE
            if mu_net_by_symbol is not None:
                passes_friction = (abs(mu_net_by_symbol[sym]) * config.h_eff) > friction_threshold
                if not passes_friction and (
                    abs(prev_w) <= config.flat_weight_eps or prev_w * w_cand < 0.0
                ):
                    w_cand = 0.0
                    action = RebalanceAction.BLOCKED_FRICTION_GATE

        cand_weights[sym] = w_cand
        actions[sym] = action

    final_weights = enforce_risk_budget(cand_weights, cov_ann, config)
    for sym in symbols:
        if abs(final_weights[sym] - cand_weights[sym]) > config.flat_weight_eps:
            actions[sym] = RebalanceAction.RISK_CLAMP

    hard_stop_prices = {
        sym: compute_hard_stop_price(
            close_prices[sym],
            sigma_prev[sym],
            final_weights[sym],
            config,
        )
        for sym in symbols
    }

    w_final_vec = np.array([final_weights[s] for s in symbols], dtype=np.float64)
    portfolio_ann_vol = math.sqrt(max(0.0, float(w_final_vec @ cov_ann @ w_final_vec)))
    gross_leverage = float(np.sum(np.abs(w_final_vec)))

    return NtzControlResult(
        final_weights=final_weights,
        ntz_deltas=ntz_deltas,
        actions=actions,
        hard_stop_prices=hard_stop_prices,
        sigma_w_sq=new_sigma_w_sq,
        portfolio_ann_vol=portfolio_ann_vol,
        gross_leverage=gross_leverage,
    )


def compute_portfolio_decision(
    close_time_ms: int,
    close_prices: dict[str, float],
    vol_steps: dict[str, VolatilityStep],
    bocpd_states: dict[str, BocpdState],
    kalman_states: dict[str, KalmanState],
    cov_state: CovarianceState,
    funding_bars: dict[str, float],
    prev_weights: dict[str, float],
    prev_target_weights: dict[str, float],
    prev_sigma_w_sq: dict[str, float],
    config: EngineConfig,
) -> tuple[PortfolioDecision, dict[str, float]]:
    """Compute risk-targeted multi-asset weights with cubic NTZ and 3x friction gate."""
    _validate_symbol_mapping(close_prices, config.symbols, "close_prices")
    _validate_symbol_mapping(funding_bars, config.symbols, "funding_bars")
    _validate_symbol_mapping(prev_weights, config.symbols, "prev_weights")
    _validate_symbol_mapping(prev_target_weights, config.symbols, "prev_target_weights")
    _validate_symbol_mapping(prev_sigma_w_sq, config.symbols, "prev_sigma_w_sq")

    if (
        set(vol_steps.keys()) != set(config.symbols)
        or set(bocpd_states.keys()) != set(config.symbols)
        or set(kalman_states.keys()) != set(config.symbols)
    ):
        raise RiskGateViolationError("Input state dictionaries must match config.symbols.")

    signals: dict[str, AssetSignal] = {}
    raw_weights: dict[str, float] = {}
    variances_fallback: dict[str, float] = {}

    bars_per_year_sqrt = math.sqrt(float(config.bars_per_year))

    for sym in config.symbols:
        close_price = float(close_prices[sym])
        if close_price <= 0.0:
            raise NumericalInstabilityError(
                f"close_prices[{sym!r}] must be strictly positive, got {close_price!r}."
            )
        vol_step = vol_steps[sym]
        bocpd_state = bocpd_states[sym]
        kalman_state = kalman_states[sym]
        funding_bar = float(funding_bars[sym])

        if vol_step.sigma_curr < config.sigma_min or vol_step.sigma_prev < config.sigma_min:
            raise NumericalInstabilityError(
                f"Volatility below sigma_min for {sym!r}: prev={vol_step.sigma_prev}, "
                f"curr={vol_step.sigma_curr}."
            )
        if not (
            math.isfinite(kalman_state.x_hat)
            and math.isfinite(kalman_state.v_hat)
            and math.isfinite(kalman_state.p22)
            and math.isfinite(bocpd_state.p_cp)
        ):
            raise NumericalInstabilityError(f"Non-finite Kalman/BOCPD state for {sym!r}.")

        mu_net = kalman_state.v_hat - funding_bar
        t_stat = mu_net / math.sqrt(max(kalman_state.p22, config.eps))
        psi = math.tanh(t_stat / config.tau_z)
        sigma_ann = vol_step.sigma_curr * bars_per_year_sqrt
        w_raw = psi * (config.sigma_target / sigma_ann)

        signals[sym] = AssetSignal(
            symbol=sym,
            close_time_ms=close_time_ms,
            close_price=close_price,
            log_return=vol_step.log_return,
            z_score=vol_step.z_score,
            sigma_prev=vol_step.sigma_prev,
            sigma_curr=vol_step.sigma_curr,
            sigma_ann=sigma_ann,
            p_cp=bocpd_state.p_cp,
            x_hat=kalman_state.x_hat,
            v_hat=kalman_state.v_hat,
            p22=kalman_state.p22,
            funding_bar=funding_bar,
            mu_net=mu_net,
            t_stat=t_stat,
            psi=psi,
        )
        raw_weights[sym] = w_raw
        variances_fallback[sym] = vol_step.sigma_curr * vol_step.sigma_curr

    sigma_ann_mat = shrunk_annualized_covariance(cov_state, variances_fallback, config)
    target_weights = enforce_risk_budget(raw_weights, sigma_ann_mat, config)

    ntz_result = apply_ntz_control(
        symbols=config.symbols,
        target_weights=target_weights,
        prev_weights=prev_weights,
        prev_target_weights=prev_target_weights,
        sigma_w_sq=prev_sigma_w_sq,
        sigma_curr={sym: vol_steps[sym].sigma_curr for sym in config.symbols},
        sigma_prev={sym: vol_steps[sym].sigma_prev for sym in config.symbols},
        close_prices=close_prices,
        cov_ann=sigma_ann_mat,
        config=config,
        mu_net_by_symbol={sym: signals[sym].mu_net for sym in config.symbols},
    )

    decision = PortfolioDecision(
        close_time_ms=close_time_ms,
        signals=signals,
        target_weights=target_weights,
        prev_weights={sym: float(prev_weights[sym]) for sym in config.symbols},
        final_weights=ntz_result.final_weights,
        ntz_deltas=ntz_result.ntz_deltas,
        actions=ntz_result.actions,
        hard_stop_prices=ntz_result.hard_stop_prices,
        portfolio_ann_vol=ntz_result.portfolio_ann_vol,
        gross_leverage=ntz_result.gross_leverage,
    )
    return decision, ntz_result.sigma_w_sq
