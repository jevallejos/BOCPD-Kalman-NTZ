"""Adversarial unit tests for cubic NTZ, 3x friction gate, risk clamp, and hard stops."""

import dataclasses
import math
from decimal import Decimal

import numpy as np
import pytest

from bocpd_kalman_ntz.domain import (
    BocpdState,
    CovarianceState,
    EngineConfig,
    KalmanState,
    OrderIntent,
    OrderSide,
    RebalanceAction,
    VolatilityState,
    VolatilityStep,
)
from bocpd_kalman_ntz.engine import (
    compute_hard_stop_price,
    compute_ntz_band,
    compute_portfolio_decision,
    enforce_risk_budget,
    initial_covariance_state,
)
from bocpd_kalman_ntz.math import initial_bocpd_state


def _make_vol_step(close_price: float, sigma_prev: float, sigma_curr: float) -> VolatilityStep:
    return VolatilityStep(
        state=VolatilityState(sigma=sigma_curr, last_close=close_price, step_count=10),
        sigma_prev=sigma_prev,
        sigma_curr=sigma_curr,
        log_return=0.0,
        winsorized_return=0.0,
        z_score=0.0,
    )


def _make_kalman_state(close_price: float, v_hat: float, p22: float) -> KalmanState:
    return KalmanState(
        x_hat=math.log(close_price),
        v_hat=v_hat,
        cov=((1e-4, 0.0), (0.0, p22)),
        step_count=10,
    )


def _uniform_context(
    config: EngineConfig,
    v_hats: dict[str, float],
    p22: float = 1e-10,
    sigma_curr: float = 0.015,
    sigma_prev: float = 0.015,
    prev_weights: dict[str, float] | None = None,
    prev_target_weights: dict[str, float] | None = None,
    prev_sigma_w_sq: dict[str, float] | None = None,
    cov_state: CovarianceState | None = None,
) -> tuple[
    dict[str, float],
    dict[str, VolatilityStep],
    dict[str, BocpdState],
    dict[str, KalmanState],
    CovarianceState,
    dict[str, float],
    dict[str, float],
    dict[str, float],
    dict[str, float],
]:
    close_prices = {sym: 100.0 for sym in config.symbols}
    vol_steps = {
        sym: _make_vol_step(close_prices[sym], sigma_prev, sigma_curr) for sym in config.symbols
    }
    bocpd_states = {sym: initial_bocpd_state(config) for sym in config.symbols}
    kalman_states = {
        sym: _make_kalman_state(close_prices[sym], v_hats[sym], p22) for sym in config.symbols
    }
    cov = cov_state if cov_state is not None else initial_covariance_state(config)
    funding_bars = {sym: 0.0 for sym in config.symbols}
    p_weights = prev_weights if prev_weights is not None else {sym: 0.0 for sym in config.symbols}
    p_targets = (
        prev_target_weights
        if prev_target_weights is not None
        else {sym: 0.0 for sym in config.symbols}
    )
    p_sw2 = (
        prev_sigma_w_sq
        if prev_sigma_w_sq is not None
        else {sym: config.sigma_w_sq_init for sym in config.symbols}
    )
    return (
        close_prices,
        vol_steps,
        bocpd_states,
        kalman_states,
        cov,
        funding_bars,
        p_weights,
        p_targets,
        p_sw2,
    )


def test_compute_ntz_band_floor_interior_and_ceiling() -> None:
    """Verify cubic NTZ formula across delta_min floor, interior cubic, and delta_max ceiling."""
    config = EngineConfig()

    cases = [
        # Floor clipped at delta_min
        (0.0, 1e-4, 2.0, 0.02, config.delta_min),
        (1e-6, 1e-6, 2.0, 0.25, config.delta_min),
        # Interior cubic strictly inside (delta_min, delta_max)
        (0.0008, 1e-4, 2.0, 0.008, None),
        (0.0012, 2e-4, 2.0, 0.012, None),
        # Ceiling clipped at delta_max
        (0.0008, 0.01, 2.0, 0.0005, config.delta_max),
    ]

    for c_eff, sw2, gamma, sigma_t, forced_bound in cases:
        actual = compute_ntz_band(c_eff, sw2, gamma, sigma_t, config)
        eff_sw2 = max(sw2, config.sigma_w_sq_min)
        raw = ((3.0 * c_eff * eff_sw2) / (2.0 * gamma * (sigma_t * sigma_t))) ** (1.0 / 3.0)
        expected = min(config.delta_max, max(config.delta_min, raw))
        assert actual == pytest.approx(expected, rel=0.0, abs=1e-15)
        if forced_bound is not None:
            assert actual == forced_bound
        else:
            assert config.delta_min < actual < config.delta_max


def test_ntz_zero_order_invariant_holds_exact_prev_weights() -> None:
    """When |w_star - w_prev| <= delta_t, final_weights == prev_weights and HOLD_NTZ."""
    config = EngineConfig()
    v_hats = {"BTCUSDT": 0.001, "ETHUSDT": 0.0, "SOLUSDT": 0.0}
    ctx = _uniform_context(config, v_hats=v_hats)
    probe_decision, probe_sw2 = compute_portfolio_decision(1_700_000_000_000, *ctx, config=config)

    # Place prev_weights strictly within delta_min <= delta_t of target_weights.
    w_star_btc = probe_decision.target_weights["BTCUSDT"]
    prev_weights = {
        "BTCUSDT": w_star_btc - 0.5 * config.delta_min,
        "ETHUSDT": 0.0,
        "SOLUSDT": 0.0,
    }
    ctx_hold = _uniform_context(
        config,
        v_hats=v_hats,
        prev_weights=prev_weights,
        prev_target_weights=probe_decision.target_weights,
        prev_sigma_w_sq=probe_sw2,
    )
    decision, _ = compute_portfolio_decision(1_700_000_014_400, *ctx_hold, config=config)

    assert abs(decision.target_weights["BTCUSDT"] - prev_weights["BTCUSDT"]) <= (
        decision.ntz_deltas["BTCUSDT"]
    )
    assert decision.final_weights == prev_weights
    for sym in config.symbols:
        assert decision.actions[sym] == RebalanceAction.HOLD_NTZ


def test_ntz_partial_rebalance_to_nearest_band_edge() -> None:
    """Outside NTZ and passing friction gate, weights move strictly to nearest band edge."""
    config = EngineConfig()
    # High drift passes 3x friction gate easily: 0.003 * 25 = 0.075 >> 6 * 0.0008 = 0.0048.
    v_hats = {"BTCUSDT": 0.003, "ETHUSDT": -0.003, "SOLUSDT": 0.0}
    ctx = _uniform_context(
        config,
        v_hats=v_hats,
        sigma_curr=0.015,
        sigma_prev=0.015,
        prev_weights={"BTCUSDT": 0.0, "ETHUSDT": 0.0, "SOLUSDT": 0.0},
    )
    decision, _ = compute_portfolio_decision(1_700_000_000_000, *ctx, config=config)

    for sym in ("BTCUSDT", "ETHUSDT"):
        assert decision.actions[sym] == RebalanceAction.REBALANCE
        target_w = decision.target_weights[sym]
        delta_t = decision.ntz_deltas[sym]
        expected_edge = target_w - math.copysign(delta_t, target_w)
        assert decision.final_weights[sym] == pytest.approx(expected_edge, rel=0.0, abs=1e-12)

    assert decision.actions["SOLUSDT"] == RebalanceAction.HOLD_NTZ
    assert decision.final_weights["SOLUSDT"] == 0.0


def test_friction_gate_blocks_new_open_never_blocks_risk_reducing_exit() -> None:
    """Verify 3x round-trip friction gate on flat openings and direction flips."""
    config = EngineConfig()
    # Threshold per bar: (6 * c_eff) / h_eff = 0.0048 / 25 = 0.000192.
    # Choose |v_hat| = 0.00015 < 0.000192 (fails friction) with tiny p22 so target_w is large.
    sub_threshold = 0.00015
    assert abs(sub_threshold) * config.h_eff < 2.0 * config.friction_multiplier * config.c_eff

    # Case 1: prev_weight == 0.0 and sub-threshold drift -> BLOCKED_FRICTION_GATE, final == 0.0.
    ctx_open = _uniform_context(
        config,
        v_hats={"BTCUSDT": sub_threshold, "ETHUSDT": -sub_threshold, "SOLUSDT": 0.0},
        prev_weights={"BTCUSDT": 0.0, "ETHUSDT": 0.0, "SOLUSDT": 0.0},
    )
    dec_open, _ = compute_portfolio_decision(1_700_000_000_000, *ctx_open, config=config)
    assert abs(dec_open.target_weights["BTCUSDT"]) > dec_open.ntz_deltas["BTCUSDT"]
    assert abs(dec_open.target_weights["ETHUSDT"]) > dec_open.ntz_deltas["ETHUSDT"]
    assert dec_open.final_weights["BTCUSDT"] == 0.0
    assert dec_open.final_weights["ETHUSDT"] == 0.0
    assert dec_open.actions["BTCUSDT"] == RebalanceAction.BLOCKED_FRICTION_GATE
    assert dec_open.actions["ETHUSDT"] == RebalanceAction.BLOCKED_FRICTION_GATE

    # Case 2: prev_weight > 0.0 and target_weight < 0.0 while drift fails threshold ->
    # risk-reducing exit to 0.0 executes, opposite short opening is blocked.
    ctx_flip = _uniform_context(
        config,
        v_hats={"BTCUSDT": -sub_threshold, "ETHUSDT": 0.0, "SOLUSDT": 0.0},
        prev_weights={"BTCUSDT": 0.25, "ETHUSDT": 0.0, "SOLUSDT": 0.0},
    )
    dec_flip, _ = compute_portfolio_decision(1_700_000_014_400, *ctx_flip, config=config)
    assert dec_flip.target_weights["BTCUSDT"] < 0.0
    assert dec_flip.final_weights["BTCUSDT"] == 0.0
    assert dec_flip.actions["BTCUSDT"] == RebalanceAction.BLOCKED_FRICTION_GATE

    # Case 3: prev_weight > 0.0 and target_weight == 0.0 while drift fails threshold ->
    # risk-reducing exit toward 0.0 is never blocked.
    ctx_exit = _uniform_context(
        config,
        v_hats={"BTCUSDT": 0.0, "ETHUSDT": 0.0, "SOLUSDT": 0.0},
        prev_weights={"BTCUSDT": 0.25, "ETHUSDT": 0.0, "SOLUSDT": 0.0},
    )
    dec_exit, _ = compute_portfolio_decision(1_700_000_028_800, *ctx_exit, config=config)
    assert dec_exit.target_weights["BTCUSDT"] == 0.0
    assert dec_exit.actions["BTCUSDT"] == RebalanceAction.REBALANCE
    assert 0.0 < dec_exit.final_weights["BTCUSDT"] < 0.25


def test_covariance_and_leverage_caps_hold_under_correlation_and_post_ntz_clamp() -> None:
    """Verify w^T Sigma_ann w <= sigma_target^2 and sum(|w|) <= 1.0 including RISK_CLAMP."""
    config = EngineConfig()
    # Maximally correlated high-volatility covariance matrix (rho = 0.99, daily/bar sigma = 0.03).
    bar_var = 0.03 * 0.03
    cov_ij = 0.99 * bar_var
    corr_mat = (
        (bar_var, cov_ij, cov_ij),
        (cov_ij, bar_var, cov_ij),
        (cov_ij, cov_ij, bar_var),
    )
    high_corr_cov = CovarianceState(symbols=config.symbols, matrix=corr_mat, step_count=50)

    # Extreme raw weights clipped and scaled by enforce_risk_budget.
    sigma_ann_mat = np.asarray(corr_mat, dtype=np.float64) * float(config.bars_per_year)
    sigma_ann_mat = (
        (1.0 - config.cov_shrinkage) * sigma_ann_mat
        + config.cov_shrinkage * np.diag(np.diag(sigma_ann_mat))
    )
    capped = enforce_risk_budget(
        {"BTCUSDT": 5.0, "ETHUSDT": 5.0, "SOLUSDT": 5.0},
        sigma_ann_mat,
        config,
    )
    w_vec = np.array([capped[s] for s in config.symbols], dtype=np.float64)
    assert float(w_vec @ sigma_ann_mat @ w_vec) <= config.sigma_target**2 + 1e-9
    assert float(np.sum(np.abs(w_vec))) <= config.max_gross_leverage + 1e-9

    # Post-NTZ volatility spike: prev_weights are held inside NTZ near large targets,
    # or target_weights slightly lower, causing cand_weights to exceed risk budget until RISK_CLAMP.
    # Start with prev_weights = (0.40, 0.40, 0.20) while sigma spikes to 0.03 per bar.
    v_hats = {"BTCUSDT": 0.003, "ETHUSDT": 0.003, "SOLUSDT": 0.003}
    ctx_spike = _uniform_context(
        config,
        v_hats=v_hats,
        sigma_curr=0.03,
        sigma_prev=0.03,
        prev_weights={"BTCUSDT": 0.40, "ETHUSDT": 0.40, "SOLUSDT": 0.20},
        prev_target_weights={"BTCUSDT": 0.40, "ETHUSDT": 0.40, "SOLUSDT": 0.20},
        cov_state=high_corr_cov,
    )
    dec_spike, _ = compute_portfolio_decision(1_700_000_000_000, *ctx_spike, config=config)

    assert dec_spike.portfolio_ann_vol <= config.sigma_target + 1e-9
    assert dec_spike.portfolio_ann_vol**2 <= config.sigma_target**2 + 1e-9
    assert dec_spike.gross_leverage <= config.max_gross_leverage + 1e-9
    assert any(act == RebalanceAction.RISK_CLAMP for act in dec_spike.actions.values())


def test_catastrophe_hard_stop_and_zero_take_profit_field() -> None:
    """Verify exp(-/+ 4.5 * sigma_prev) hard stops and absence of take-profit on OrderIntent."""
    config = EngineConfig()
    close = 42_000.0
    sigma_prev = 0.02

    long_stop = compute_hard_stop_price(close, sigma_prev, 0.25, config)
    short_stop = compute_hard_stop_price(close, sigma_prev, -0.25, config)
    flat_stop = compute_hard_stop_price(close, sigma_prev, 0.0, config)

    assert long_stop == pytest.approx(close * math.exp(-4.5 * sigma_prev), rel=0.0, abs=1e-12)
    assert short_stop == pytest.approx(close * math.exp(4.5 * sigma_prev), rel=0.0, abs=1e-12)
    assert flat_stop is None

    intent = OrderIntent(
        symbol="BTCUSDT",
        side=OrderSide.BUY,
        qty=Decimal("0.01"),
        reference_price=Decimal("42000"),
        stop_loss_price=Decimal("38400"),
        reduce_only=False,
        reason="REBALANCE",
    )
    field_names = {f.name for f in dataclasses.fields(OrderIntent)}
    banned_field = "take_" + "profit"
    assert banned_field not in field_names
    assert not hasattr(intent, banned_field)
