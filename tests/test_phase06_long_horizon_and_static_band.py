"""Adversarial Phase 0.6 tests: Ledoit-Wolf HAC, static-band NTZ, coverage, and verdict rules."""

import math
from dataclasses import replace
from datetime import UTC, datetime

import numpy as np
import pytest
from scipy.stats import norm

from bocpd_kalman_ntz.app.backtest_walkforward import _compute_metrics_from_series
from bocpd_kalman_ntz.app.phase05_ablation import (
    AblationCellResult,
    precompute_ablation_inputs,
    run_ablation_cell,
)
from bocpd_kalman_ntz.app.phase06_long_horizon_audit import (
    Phase06CellId,
    Phase06CellResult,
    audit_data_coverage,
    compute_annual_breakdown,
    evaluate_phase06_verdict,
    run_static_band_continuous_oos,
)
from bocpd_kalman_ntz.domain import (
    CandleBar,
    EngineConfig,
    FundingRateRecord,
    NumericalInstabilityError,
    RebalanceAction,
    RiskGateViolationError,
    VolatilityStep,
)
from bocpd_kalman_ntz.engine.ablation_stats import (
    jobson_korkie_memmel_test,
    ledoit_wolf_sharpe_hac_test,
)
from bocpd_kalman_ntz.engine.portfolio_ntz import (
    apply_ntz_control,
    compute_hard_stop_price,
    compute_ntz_band,
    compute_portfolio_decision,
    initial_covariance_state,
    shrunk_annualized_covariance,
    update_covariance,
    update_funding_ewma,
)
from bocpd_kalman_ntz.math import (
    initial_bocpd_state,
    initial_kalman_state,
    initial_volatility_state,
    update_bocpd,
    update_kalman_trend,
    update_volatility,
)


def _auto_hac_lag(n_bars: int) -> int:
    auto_lag = math.floor(4.0 * ((float(n_bars) / 100.0) ** (2.0 / 9.0)))
    return min(n_bars - 1, max(0, int(auto_lag)))


def _make_synthetic_market_dataset(
    config: EngineConfig,
    num_bars: int = 620,
    seed: int = 20260606,
) -> tuple[
    list[int],
    dict[str, list[CandleBar]],
    dict[str, list[list[FundingRateRecord]]],
    dict[str, int],
]:
    """Generate a deterministic multi-asset 4H dataset crossing a calendar-year boundary."""
    rng = np.random.default_rng(seed)
    step_ms = config.interval_ms
    # Place bar 580 at 2025-01-01 00:00 UTC so OOS [540..619] splits evenly across 2024 and 2025.
    split_ms = int(datetime(2025, 1, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    t0_ms = split_ms - 580 * step_ms

    base_prices = {"BTCUSDT": 42_000.0, "ETHUSDT": 2_400.0, "SOLUSDT": 95.0}
    vols = {"BTCUSDT": 0.011, "ETHUSDT": 0.015, "SOLUSDT": 0.020}

    aligned_times = [t0_ms + idx * step_ms for idx in range(num_bars)]
    aligned_bars: dict[str, list[CandleBar]] = {sym: [] for sym in config.symbols}
    aligned_funding: dict[str, list[list[FundingRateRecord]]] = {sym: [] for sym in config.symbols}

    common_shocks = rng.normal(0.0, 1.0, size=num_bars)

    for sym_idx, sym in enumerate(config.symbols):
        price = base_prices[sym]
        for idx in range(num_bars):
            open_ms = aligned_times[idx]
            close_ms = open_ms + step_ms

            if idx < 180:
                drift = 0.0014
                vol_mult = 1.0
            elif idx < 340:
                drift = -0.0011 if sym_idx % 2 == 0 else 0.0004
                vol_mult = 1.3
            elif idx < 540:
                drift = 0.0010
                vol_mult = 0.9
            elif idx < 580:
                drift = 0.0018 if sym_idx != 1 else -0.0012
                vol_mult = 1.1
            elif idx < 600:
                drift = -0.0022 if sym_idx == 0 else 0.0015
                vol_mult = 2.0
            else:
                drift = 0.0016
                vol_mult = 1.0

            idio = float(rng.normal(0.0, 1.0))
            shock_mix = 0.65 * float(common_shocks[idx]) + 0.75 * idio
            log_ret = drift + vols[sym] * vol_mult * shock_mix
            next_close = price * math.exp(log_ret)

            wick_hi = abs(float(rng.normal(0.004, 0.002))) + 0.001
            wick_lo = abs(float(rng.normal(0.004, 0.002))) + 0.001
            high_p = max(price, next_close) * (1.0 + wick_hi)
            low_p = min(price, next_close) * max(0.5, 1.0 - wick_lo)

            aligned_bars[sym].append(
                CandleBar(
                    symbol=sym,
                    open_time_ms=open_ms,
                    close_time_ms=close_ms,
                    open=price,
                    high=high_p,
                    low=low_p,
                    close=next_close,
                    volume=1_200.0 + float(idx),
                    turnover=next_close * (1_200.0 + float(idx)),
                )
            )
            price = next_close

            if idx % 2 == 0:
                f_rate = 0.0001 * (1.0 + 0.4 * math.sin(float(idx) / 17.0 + float(sym_idx)))
                aligned_funding[sym].append(
                    [
                        FundingRateRecord(
                            symbol=sym,
                            funding_time_ms=close_ms,
                            funding_rate=f_rate,
                        )
                    ]
                )
            else:
                aligned_funding[sym].append([])

    funding_intervals = {sym: config.default_funding_interval_minutes for sym in config.symbols}
    return aligned_times, aligned_bars, aligned_funding, funding_intervals


def _wrap_phase06_cell(
    res: AblationCellResult,
    band_mode: str,
) -> Phase06CellResult:
    cell_id: Phase06CellId
    if res.cell == "A1":
        cell_id = "A1"
    elif res.cell == "B1":
        cell_id = "B1"
    elif res.cell == "BH":
        cell_id = "BH"
    else:
        raise AssertionError(f"Unexpected cell {res.cell!r} in test helper")

    resolved_mode = "cubic" if band_mode == "cubic" else "none"
    return Phase06CellResult(
        cell=cell_id,
        description=res.description,
        band_mode=resolved_mode,
        cost_scenario=res.cost_scenario,
        c_eff_bps=res.c_eff_bps,
        delta_max=res.delta_max,
        fixed_delta=None,
        oos_bars=res.oos_bars,
        total_return=res.total_return,
        cagr=res.cagr,
        sharpe=res.sharpe,
        sortino=res.sortino,
        max_drawdown=res.max_drawdown,
        calmar=res.calmar,
        annualized_turnover=res.annualized_turnover,
        cost_drag_bps_per_year=res.cost_drag_bps_per_year,
        net_funding_return_pct=res.net_funding_return_pct,
        total_rebalance_trades=res.total_rebalance_trades,
        hard_stop_count=res.hard_stop_count,
        ntz_hold_pct=res.ntz_hold_pct,
        friction_blocked_count=res.friction_blocked_count,
        oos_returns=res.oos_returns,
        ntz_deltas_overall=res.ntz_deltas_overall,
        ntz_deltas_by_symbol=res.ntz_deltas_by_symbol,
    )


def _passing_plateau_grid() -> dict[float, tuple[float, float]]:
    return {
        0.06: (0.85, 0.06),
        0.09: (0.90, 0.07),
        0.12: (0.95, 0.08),
        0.15: (1.05, 0.09),
        0.18: (0.92, 0.08),
        0.21: (0.82, 0.05),
    }


def _promote_baseline_kwargs() -> dict[str, object]:
    """Return strong-promotion keyword arguments for evaluate_phase06_verdict."""
    return {
        "plateau_metrics_base": _passing_plateau_grid(),
        "sharpe_a1_base": 1.15,
        "sharpe_a1_stress": 1.02,
        "sharpe_b1_base": 0.35,
        "sharpe_b1_stress": 0.28,
        "cagr_b1_stress": 0.02,
        "sharpe_a1_static_base": 1.02,
        "maxdd_a1_base": 0.065,
        "maxdd_a1_static_base": 0.088,
        "sharpe_a1_static_stress": 0.89,
        "maxdd_a1_stress": 0.069,
        "maxdd_a1_static_stress": 0.092,
        "z_jkm_base": 2.45,
        "p_jkm_base": 0.014,
        "z_lw_base": 2.15,
        "p_lw_base": 0.032,
        "z_jkm_stress": 2.25,
        "p_jkm_stress": 0.024,
        "z_lw_stress": 1.96,
        "p_lw_stress": 0.050,
    }


def _call_verdict(overrides: dict[str, object] | None = None) -> tuple[str, dict[str, object]]:
    kwargs = _promote_baseline_kwargs()
    if overrides is not None:
        kwargs.update(overrides)
    return evaluate_phase06_verdict(**kwargs)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 1. Ledoit-Wolf (2008) HAC Sharpe Equality Test
# ---------------------------------------------------------------------------


def test_ledoit_wolf_identical_constant_and_invalid_inputs() -> None:
    """Verify LW HAC identity/constant handling and input validation errors."""
    non_degenerate = [
        0.0012 * math.sin(idx / 3.0) + 0.0005 * ((-1) ** idx) + 0.0002 for idx in range(120)
    ]
    expected_auto_120 = _auto_hac_lag(120)

    assert ledoit_wolf_sharpe_hac_test(non_degenerate, list(non_degenerate)) == (
        0.0,
        0.0,
        1.0,
        expected_auto_120,
    )
    assert ledoit_wolf_sharpe_hac_test(non_degenerate, non_degenerate, max_lag=0) == (
        0.0,
        0.0,
        1.0,
        0,
    )
    assert ledoit_wolf_sharpe_hac_test(non_degenerate, non_degenerate, max_lag=6) == (
        0.0,
        0.0,
        1.0,
        6,
    )
    assert ledoit_wolf_sharpe_hac_test(non_degenerate, non_degenerate, max_lag=500) == (
        0.0,
        0.0,
        1.0,
        119,
    )

    expected_auto_60 = _auto_hac_lag(60)
    for const_val in (0.0, 0.002):
        const_series = [const_val] * 60
        assert ledoit_wolf_sharpe_hac_test(const_series, const_series) == (
            0.0,
            0.0,
            1.0,
            expected_auto_60,
        )
        assert ledoit_wolf_sharpe_hac_test(const_series, const_series, max_lag=5) == (
            0.0,
            0.0,
            1.0,
            5,
        )

    assert ledoit_wolf_sharpe_hac_test([0.0] * 60, [0.002] * 60, max_lag=4) == (
        0.0,
        0.0,
        1.0,
        4,
    )

    with pytest.raises(NumericalInstabilityError):
        ledoit_wolf_sharpe_hac_test([0.0] * 120, non_degenerate)
    with pytest.raises(NumericalInstabilityError):
        ledoit_wolf_sharpe_hac_test(non_degenerate, [0.002] * 120)

    bad_series_cases: list[tuple[object, object]] = [
        ([0.001, float("nan"), 0.002], [0.001, 0.002, 0.003]),
        ([0.001, 0.002, 0.003], [0.001, float("inf"), 0.003]),
        ([0.001, float("-inf"), 0.002], [0.001, 0.002, 0.003]),
        ([0.001, 0.002, 0.003], [0.001, 0.002]),
        ([], []),
        ([0.001], [0.002]),
        (np.zeros((2, 2)), np.zeros((2, 2))),
    ]
    for series_a, series_b in bad_series_cases:
        with pytest.raises(NumericalInstabilityError):
            ledoit_wolf_sharpe_hac_test(series_a, series_b)  # type: ignore[arg-type]

    for bad_lag in (-1, -5, True, False):
        with pytest.raises(RiskGateViolationError):
            ledoit_wolf_sharpe_hac_test(non_degenerate, non_degenerate, max_lag=bad_lag)

    for bad_eps in (0.0, -1e-12, float("nan"), float("inf")):
        with pytest.raises(RiskGateViolationError):
            ledoit_wolf_sharpe_hac_test(non_degenerate, non_degenerate, eps=bad_eps)

    for bad_bpy in (0, -2190, True):
        with pytest.raises(RiskGateViolationError):
            ledoit_wolf_sharpe_hac_test(non_degenerate, non_degenerate, bars_per_year=bad_bpy)


def test_ledoit_wolf_matches_manual_4moment_bartlett_hac_exact() -> None:
    """Verify exact 4-moment Bartlett HAC covariance, gradient, SE, z, p, and dSR_ann."""
    n_bars = 240
    bpy = 2190
    rng = np.random.default_rng(20260602)

    factor = np.zeros(n_bars, dtype=np.float64)
    for idx in range(1, n_bars):
        factor[idx] = 0.45 * factor[idx - 1] + float(rng.normal(0.0, 0.010))

    returns_a = (0.0014 + 0.95 * factor + rng.normal(0.0, 0.006, size=n_bars)).tolist()
    returns_b = (0.0002 + 0.75 * factor + rng.normal(0.0, 0.007, size=n_bars)).tolist()

    mu_a = sum(returns_a) / float(n_bars)
    mu_b = sum(returns_b) / float(n_bars)
    gamma_a = sum(val * val for val in returns_a) / float(n_bars)
    gamma_b = sum(val * val for val in returns_b) / float(n_bars)
    var_a = sum((val - mu_a) ** 2 for val in returns_a) / float(n_bars)
    var_b = sum((val - mu_b) ** 2 for val in returns_b) / float(n_bars)
    std_a = math.sqrt(var_a)
    std_b = math.sqrt(var_b)
    sr_a = mu_a / std_a
    sr_b = mu_b / std_b

    y_vecs = [
        np.array(
            [ra - mu_a, rb - mu_b, (ra * ra) - gamma_a, (rb * rb) - gamma_b],
            dtype=np.float64,
        )
        for ra, rb in zip(returns_a, returns_b, strict=True)
    ]

    gamma_0 = np.zeros((4, 4), dtype=np.float64)
    for y_t in y_vecs:
        gamma_0 = gamma_0 + np.outer(y_t, y_t)
    gamma_0 = gamma_0 / float(n_bars)

    grad = np.array(
        [
            gamma_a / (std_a**3),
            -gamma_b / (std_b**3),
            -mu_a / (2.0 * (std_a**3)),
            mu_b / (2.0 * (std_b**3)),
        ],
        dtype=np.float64,
    )

    for requested_lag in (None, 8):
        expected_lag = _auto_hac_lag(n_bars) if requested_lag is None else requested_lag
        dsr_ann, z_lw, p_lw, lag_used = ledoit_wolf_sharpe_hac_test(
            returns_a,
            returns_b,
            bars_per_year=bpy,
            max_lag=requested_lag,
        )
        assert lag_used == expected_lag

        psi_hat = gamma_0.copy()
        for k in range(1, expected_lag + 1):
            bartlett_w = 1.0 - (float(k) / float(expected_lag + 1))
            gamma_k = np.zeros((4, 4), dtype=np.float64)
            for t in range(k, n_bars):
                gamma_k = gamma_k + np.outer(y_vecs[t], y_vecs[t - k])
            gamma_k = gamma_k / float(n_bars)
            psi_hat = psi_hat + bartlett_w * (gamma_k + gamma_k.T)

        assert np.allclose(psi_hat, psi_hat.T, rtol=0.0, atol=1e-14)
        quad_var = float(grad @ psi_hat @ grad)
        assert quad_var > 0.0
        assert quad_var != pytest.approx(float(grad @ gamma_0 @ grad), rel=0.0, abs=1e-6)

        se_lw = math.sqrt(quad_var / float(n_bars))
        expected_z = (sr_a - sr_b) / se_lw
        expected_p = 2.0 * float(norm.sf(abs(expected_z)))
        expected_dsr_ann = (sr_a - sr_b) * math.sqrt(float(bpy))

        assert dsr_ann == pytest.approx(expected_dsr_ann, rel=0.0, abs=1e-12)
        assert z_lw == pytest.approx(expected_z, rel=0.0, abs=1e-12)
        assert p_lw == pytest.approx(expected_p, rel=0.0, abs=1e-12)


def test_ledoit_wolf_converges_to_jkm_on_iid_normal_returns() -> None:
    """Verify LW converges tightly to JKM on large-sample i.i.d. bivariate normal returns."""
    n_bars = 4000
    rng = np.random.default_rng(20260601)

    common = rng.normal(0.0, 0.012, size=n_bars)
    returns_a = 0.00055 + 0.85 * common + rng.normal(0.0, 0.007, size=n_bars)
    returns_b = 0.00010 + 0.85 * common + rng.normal(0.0, 0.007, size=n_bars)

    sr_diff_jkm, z_jkm, p_jkm = jobson_korkie_memmel_test(returns_a, returns_b)
    dsr_ann_0, z_lw_0, p_lw_0, lag_0 = ledoit_wolf_sharpe_hac_test(
        returns_a, returns_b, max_lag=0
    )
    dsr_ann_auto, z_lw_auto, p_lw_auto, lag_auto = ledoit_wolf_sharpe_hac_test(
        returns_a, returns_b
    )

    assert lag_0 == 0
    assert lag_auto == _auto_hac_lag(n_bars)
    assert lag_auto > 0

    assert abs(z_jkm) > 1.5
    assert abs(z_lw_0) > 1.5
    assert abs(z_lw_auto) > 1.5
    assert dsr_ann_0 == pytest.approx(dsr_ann_auto, rel=0.0, abs=1e-15)

    dsr_rel_diff = abs(dsr_ann_0 - sr_diff_jkm) / abs(sr_diff_jkm)
    z0_rel_diff = abs(z_lw_0 - z_jkm) / abs(z_jkm)
    zauto_rel_diff = abs(z_lw_auto - z_jkm) / abs(z_jkm)

    assert dsr_rel_diff < 0.001
    assert z0_rel_diff < 0.03
    assert zauto_rel_diff < 0.12
    assert p_jkm < 0.15
    assert p_lw_0 < 0.15
    assert p_lw_auto < 0.15


def test_ledoit_wolf_hac_inflates_se_under_ar1_autocorrelation() -> None:
    """Verify LW HAC properly inflates SE under strong positive AR(1) serial correlation."""
    n_bars = 4000
    phi_ar1 = 0.7
    rng = np.random.default_rng(20260604)

    common_eps = rng.normal(0.0, 0.007, size=n_bars)
    eps_a = 0.00024 + common_eps + rng.normal(0.0, 0.006, size=n_bars)
    eps_b = 0.00004 + common_eps + rng.normal(0.0, 0.006, size=n_bars)

    returns_a = np.zeros(n_bars, dtype=np.float64)
    returns_b = np.zeros(n_bars, dtype=np.float64)
    returns_a[0] = eps_a[0]
    returns_b[0] = eps_b[0]
    for idx in range(1, n_bars):
        returns_a[idx] = phi_ar1 * returns_a[idx - 1] + eps_a[idx]
        returns_b[idx] = phi_ar1 * returns_b[idx - 1] + eps_b[idx]

    sr_diff_jkm, z_jkm, p_jkm = jobson_korkie_memmel_test(returns_a, returns_b)
    dsr_ann_lw, z_lw, p_lw, lag_lw = ledoit_wolf_sharpe_hac_test(returns_a, returns_b)
    _dsr_0, z_lw_0, p_lw_0, lag_0 = ledoit_wolf_sharpe_hac_test(returns_a, returns_b, max_lag=0)

    assert lag_0 == 0
    assert lag_lw == _auto_hac_lag(n_bars)
    assert lag_lw > 0
    assert sr_diff_jkm > 0.0
    assert dsr_ann_lw > 0.0
    assert p_jkm > 0.0

    # Positive AR(1) serial correlation inflates HAC SE, reducing |z| and increasing p-value.
    assert abs(z_lw) < abs(z_jkm)
    assert p_lw > p_jkm
    assert abs(z_lw) < abs(z_lw_0)
    assert p_lw > p_lw_0


# ---------------------------------------------------------------------------
# 2. Static-Band apply_ntz_control Parity, Behavior, and Validation
# ---------------------------------------------------------------------------


def test_apply_ntz_control_fixed_delta_parity_behavior_and_validation() -> None:
    """Verify fixed_delta=None parity, fixed_delta behavior, friction gate, clamp, and errors."""
    config = EngineConfig()
    n_warmup = 120
    n_bars = 24

    vol_states = {sym: initial_volatility_state(config) for sym in config.symbols}
    bocpd_states = {sym: initial_bocpd_state(config) for sym in config.symbols}
    prices = {"BTCUSDT": 40_000.0, "ETHUSDT": 2_200.0, "SOLUSDT": 90.0}
    kalman_states = {sym: initial_kalman_state(prices[sym], config) for sym in config.symbols}
    cov_state = initial_covariance_state(config)
    funding_bars = {sym: 0.0 for sym in config.symbols}

    for w_idx in range(n_warmup):
        wins_warm: dict[str, float] = {}
        for s_idx, sym in enumerate(config.symbols):
            ret = 0.00015 + 0.0015 * ((-1) ** (w_idx + s_idx))
            prices[sym] = prices[sym] * math.exp(ret)
            v_step = update_volatility(vol_states[sym], prices[sym], config)
            vol_states[sym] = v_step.state
            wins_warm[sym] = v_step.winsorized_return
            bocpd_states[sym] = update_bocpd(bocpd_states[sym], v_step.z_score, config)
            kalman_states[sym] = update_kalman_trend(
                kalman_states[sym],
                prices[sym],
                v_step.sigma_prev,
                bocpd_states[sym].p_cp,
                config,
            )
        cov_state = update_covariance(cov_state, wins_warm, config)

    prev_weights = {sym: 0.0 for sym in config.symbols}
    prev_target_weights = {sym: 0.0 for sym in config.symbols}
    prev_sigma_w_sq = {sym: config.sigma_w_sq_init for sym in config.symbols}
    seen_actions: set[RebalanceAction] = set()
    t0_ms = 1_700_000_000_000

    for idx in range(n_bars):
        if idx < 4:
            rets = {"BTCUSDT": 0.00012, "ETHUSDT": -0.00012, "SOLUSDT": 0.00005}
        elif idx < 12:
            rets = {"BTCUSDT": 0.006, "ETHUSDT": 0.006, "SOLUSDT": 0.006}
        elif idx < 17:
            rets = {"BTCUSDT": 0.0005, "ETHUSDT": 0.0005, "SOLUSDT": 0.0005}
        else:
            shock = 0.045 if idx % 2 == 0 else 0.035
            rets = {"BTCUSDT": shock, "ETHUSDT": shock, "SOLUSDT": shock}

        vol_steps: dict[str, VolatilityStep] = {}
        winsorized: dict[str, float] = {}
        for sym in config.symbols:
            prices[sym] = prices[sym] * math.exp(rets[sym])
            v_step = update_volatility(vol_states[sym], prices[sym], config)
            vol_steps[sym] = v_step
            vol_states[sym] = v_step.state
            winsorized[sym] = v_step.winsorized_return

            bocpd_states[sym] = update_bocpd(bocpd_states[sym], v_step.z_score, config)
            kalman_states[sym] = update_kalman_trend(
                kalman_states[sym],
                prices[sym],
                v_step.sigma_prev,
                bocpd_states[sym].p_cp,
                config,
            )
            f_rate = 0.0001 * math.sin(idx / 4.0) if idx % 2 == 0 else None
            funding_bars[sym] = update_funding_ewma(
                funding_bars[sym],
                f_rate,
                config.default_funding_interval_minutes,
                config,
            )
        cov_state = update_covariance(cov_state, winsorized, config)

        decision, new_sw2 = compute_portfolio_decision(
            close_time_ms=t0_ms + (idx + 1) * config.interval_ms,
            close_prices=prices,
            vol_steps=vol_steps,
            bocpd_states=bocpd_states,
            kalman_states=kalman_states,
            cov_state=cov_state,
            funding_bars=funding_bars,
            prev_weights=prev_weights,
            prev_target_weights=prev_target_weights,
            prev_sigma_w_sq=prev_sigma_w_sq,
            config=config,
        )

        variances_fb = {sym: vol_steps[sym].sigma_curr ** 2 for sym in config.symbols}
        cov_ann = shrunk_annualized_covariance(cov_state, variances_fb, config)
        mu_net_map = {sym: decision.signals[sym].mu_net for sym in config.symbols}

        res_default = apply_ntz_control(
            symbols=config.symbols,
            target_weights=decision.target_weights,
            prev_weights=prev_weights,
            prev_target_weights=prev_target_weights,
            sigma_w_sq=prev_sigma_w_sq,
            sigma_curr={sym: vol_steps[sym].sigma_curr for sym in config.symbols},
            sigma_prev={sym: vol_steps[sym].sigma_prev for sym in config.symbols},
            close_prices=prices,
            cov_ann=cov_ann,
            config=config,
            mu_net_by_symbol=mu_net_map,
        )
        res_none = apply_ntz_control(
            symbols=config.symbols,
            target_weights=decision.target_weights,
            prev_weights=prev_weights,
            prev_target_weights=prev_target_weights,
            sigma_w_sq=prev_sigma_w_sq,
            sigma_curr={sym: vol_steps[sym].sigma_curr for sym in config.symbols},
            sigma_prev={sym: vol_steps[sym].sigma_prev for sym in config.symbols},
            close_prices=prices,
            cov_ann=cov_ann,
            config=config,
            mu_net_by_symbol=mu_net_map,
            fixed_delta=None,
        )

        assert res_none == res_default
        assert res_none.final_weights == decision.final_weights
        assert res_none.ntz_deltas == decision.ntz_deltas
        assert res_none.actions == decision.actions
        assert res_none.hard_stop_prices == decision.hard_stop_prices
        assert res_none.sigma_w_sq == new_sw2
        assert res_none.portfolio_ann_vol == decision.portfolio_ann_vol
        assert res_none.gross_leverage == decision.gross_leverage
        seen_actions.update(res_none.actions.values())

        prev_weights = dict(decision.final_weights)
        prev_target_weights = dict(decision.target_weights)
        prev_sigma_w_sq = dict(new_sw2)

    assert RebalanceAction.HOLD_NTZ in seen_actions
    assert RebalanceAction.REBALANCE in seen_actions
    assert RebalanceAction.BLOCKED_FRICTION_GATE in seen_actions
    assert RebalanceAction.RISK_CLAMP in seen_actions

    # Verify fixed_delta=0.15 overrides cubic bands whether cubic < 0.15 or cubic > 0.15.
    low_cost_cfg = replace(config, taker_fee_rate=0.0, slippage_rate=0.0, extra_cost_rate=0.0)
    high_cap_cfg = replace(config, delta_max=0.40)
    diag_cov_ann = np.eye(3, dtype=np.float64) * (0.01 * 0.01 * float(config.bars_per_year))
    base_prices = {"BTCUSDT": 50_000.0, "ETHUSDT": 3_000.0, "SOLUSDT": 120.0}
    zero_w = {sym: 0.0 for sym in config.symbols}
    init_sw2 = {sym: config.sigma_w_sq_init for sym in config.symbols}

    assert compute_ntz_band(low_cost_cfg.c_eff, 1e-4, 2.0, 0.03, low_cost_cfg) == 0.01
    assert compute_ntz_band(high_cap_cfg.c_eff, 0.01, 2.0, 0.002, high_cap_cfg) == 0.40

    res_over_low = apply_ntz_control(
        symbols=config.symbols,
        target_weights={"BTCUSDT": 0.10, "ETHUSDT": -0.10, "SOLUSDT": 0.0},
        prev_weights=zero_w,
        prev_target_weights=zero_w,
        sigma_w_sq=init_sw2,
        sigma_curr={sym: 0.03 for sym in config.symbols},
        sigma_prev={sym: 0.03 for sym in config.symbols},
        close_prices=base_prices,
        cov_ann=diag_cov_ann,
        config=low_cost_cfg,
        mu_net_by_symbol=None,
        fixed_delta=0.15,
    )
    assert all(res_over_low.ntz_deltas[s] == 0.15 for s in config.symbols)
    assert all(res_over_low.actions[s] == RebalanceAction.HOLD_NTZ for s in config.symbols)
    assert res_over_low.final_weights == zero_w

    res_over_high = apply_ntz_control(
        symbols=config.symbols,
        target_weights={"BTCUSDT": 0.30, "ETHUSDT": -0.25, "SOLUSDT": 0.0},
        prev_weights=zero_w,
        prev_target_weights=zero_w,
        sigma_w_sq={sym: 0.01 for sym in config.symbols},
        sigma_curr={sym: 0.002 for sym in config.symbols},
        sigma_prev={sym: 0.002 for sym in config.symbols},
        close_prices=base_prices,
        cov_ann=diag_cov_ann,
        config=high_cap_cfg,
        mu_net_by_symbol={"BTCUSDT": 0.004, "ETHUSDT": -0.004, "SOLUSDT": 0.0},
        fixed_delta=0.15,
    )
    assert all(res_over_high.ntz_deltas[s] == 0.15 for s in config.symbols)
    assert res_over_high.actions["BTCUSDT"] == RebalanceAction.REBALANCE
    assert res_over_high.actions["ETHUSDT"] == RebalanceAction.REBALANCE
    assert res_over_high.final_weights["BTCUSDT"] == pytest.approx(0.15, rel=0.0, abs=1e-12)
    assert res_over_high.final_weights["ETHUSDT"] == pytest.approx(-0.10, rel=0.0, abs=1e-12)

    # Verify HOLD_NTZ inside 0.15 and partial rebalance to edge outside 0.15.
    hold_prev = {"BTCUSDT": 0.25, "ETHUSDT": -0.15, "SOLUSDT": 0.02}
    hold_target = {"BTCUSDT": 0.39, "ETHUSDT": -0.30, "SOLUSDT": 0.02}
    res_hold = apply_ntz_control(
        symbols=config.symbols,
        target_weights=hold_target,
        prev_weights=hold_prev,
        prev_target_weights=hold_prev,
        sigma_w_sq=init_sw2,
        sigma_curr={sym: 0.01 for sym in config.symbols},
        sigma_prev={sym: 0.01 for sym in config.symbols},
        close_prices=base_prices,
        cov_ann=diag_cov_ann,
        config=config,
        mu_net_by_symbol={"BTCUSDT": 0.004, "ETHUSDT": -0.004, "SOLUSDT": 0.004},
        fixed_delta=0.15,
    )
    assert res_hold.final_weights == hold_prev
    assert all(res_hold.actions[s] == RebalanceAction.HOLD_NTZ for s in config.symbols)

    reb_prev = {"BTCUSDT": 0.05, "ETHUSDT": -0.05, "SOLUSDT": 0.0}
    reb_target = {"BTCUSDT": 0.42, "ETHUSDT": -0.38, "SOLUSDT": 0.0}
    res_reb = apply_ntz_control(
        symbols=config.symbols,
        target_weights=reb_target,
        prev_weights=reb_prev,
        prev_target_weights=reb_prev,
        sigma_w_sq=init_sw2,
        sigma_curr={sym: 0.01 for sym in config.symbols},
        sigma_prev={sym: 0.01 for sym in config.symbols},
        close_prices=base_prices,
        cov_ann=diag_cov_ann,
        config=config,
        mu_net_by_symbol={"BTCUSDT": 0.004, "ETHUSDT": -0.004, "SOLUSDT": 0.0},
        fixed_delta=0.15,
    )
    assert res_reb.actions["BTCUSDT"] == RebalanceAction.REBALANCE
    assert res_reb.actions["ETHUSDT"] == RebalanceAction.REBALANCE
    assert res_reb.actions["SOLUSDT"] == RebalanceAction.HOLD_NTZ
    assert res_reb.final_weights["BTCUSDT"] == pytest.approx(0.27, rel=0.0, abs=1e-12)
    assert res_reb.final_weights["ETHUSDT"] == pytest.approx(-0.23, rel=0.0, abs=1e-12)
    assert res_reb.hard_stop_prices["BTCUSDT"] == pytest.approx(
        compute_hard_stop_price(base_prices["BTCUSDT"], 0.01, 0.27, config),
        rel=0.0,
        abs=1e-12,
    )

    # Verify 3x friction gate applies when mu_net_by_symbol is passed and skips when None.
    weak_mu = {"BTCUSDT": 0.0001, "ETHUSDT": -0.0001, "SOLUSDT": 0.0}
    assert abs(weak_mu["BTCUSDT"]) * config.h_eff < 2.0 * config.friction_multiplier * config.c_eff
    res_gated = apply_ntz_control(
        symbols=config.symbols,
        target_weights={"BTCUSDT": 0.35, "ETHUSDT": -0.35, "SOLUSDT": 0.0},
        prev_weights=zero_w,
        prev_target_weights=zero_w,
        sigma_w_sq=init_sw2,
        sigma_curr={sym: 0.01 for sym in config.symbols},
        sigma_prev={sym: 0.01 for sym in config.symbols},
        close_prices=base_prices,
        cov_ann=diag_cov_ann,
        config=config,
        mu_net_by_symbol=weak_mu,
        fixed_delta=0.15,
    )
    assert res_gated.actions["BTCUSDT"] == RebalanceAction.BLOCKED_FRICTION_GATE
    assert res_gated.actions["ETHUSDT"] == RebalanceAction.BLOCKED_FRICTION_GATE
    assert res_gated.final_weights == zero_w

    res_ungated = apply_ntz_control(
        symbols=config.symbols,
        target_weights={"BTCUSDT": 0.35, "ETHUSDT": -0.35, "SOLUSDT": 0.0},
        prev_weights=zero_w,
        prev_target_weights=zero_w,
        sigma_w_sq=init_sw2,
        sigma_curr={sym: 0.01 for sym in config.symbols},
        sigma_prev={sym: 0.01 for sym in config.symbols},
        close_prices=base_prices,
        cov_ann=diag_cov_ann,
        config=config,
        mu_net_by_symbol=None,
        fixed_delta=0.15,
    )
    assert res_ungated.actions["BTCUSDT"] == RebalanceAction.REBALANCE
    assert res_ungated.actions["ETHUSDT"] == RebalanceAction.REBALANCE
    assert res_ungated.final_weights["BTCUSDT"] == pytest.approx(0.20, rel=0.0, abs=1e-12)
    assert res_ungated.final_weights["ETHUSDT"] == pytest.approx(-0.20, rel=0.0, abs=1e-12)

    # Verify post-NTZ RISK_CLAMP still triggers under high correlated covariance.
    bar_var = 0.03 * 0.03
    cov_ij = 0.98 * bar_var
    high_corr_ann = (
        np.array(
            [
                [bar_var, cov_ij, cov_ij],
                [cov_ij, bar_var, cov_ij],
                [cov_ij, cov_ij, bar_var],
            ],
            dtype=np.float64,
        )
        * float(config.bars_per_year)
    )
    res_clamp = apply_ntz_control(
        symbols=config.symbols,
        target_weights={"BTCUSDT": 0.45, "ETHUSDT": 0.45, "SOLUSDT": 0.10},
        prev_weights={"BTCUSDT": 0.40, "ETHUSDT": 0.40, "SOLUSDT": 0.10},
        prev_target_weights={"BTCUSDT": 0.40, "ETHUSDT": 0.40, "SOLUSDT": 0.10},
        sigma_w_sq=init_sw2,
        sigma_curr={sym: 0.03 for sym in config.symbols},
        sigma_prev={sym: 0.03 for sym in config.symbols},
        close_prices=base_prices,
        cov_ann=high_corr_ann,
        config=config,
        mu_net_by_symbol={"BTCUSDT": 0.005, "ETHUSDT": 0.005, "SOLUSDT": 0.005},
        fixed_delta=0.15,
    )
    assert all(res_clamp.ntz_deltas[s] == 0.15 for s in config.symbols)
    assert any(act == RebalanceAction.RISK_CLAMP for act in res_clamp.actions.values())
    assert res_clamp.portfolio_ann_vol <= config.sigma_target + 1e-9
    assert res_clamp.gross_leverage <= config.max_gross_leverage + 1e-9

    # Verify invalid fixed_delta validation.
    invalid_deltas: tuple[float | bool, ...] = (
        0.0,
        -0.15,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
    )
    for bad_delta in invalid_deltas:
        with pytest.raises(NumericalInstabilityError):
            apply_ntz_control(
                symbols=config.symbols,
                target_weights=zero_w,
                prev_weights=zero_w,
                prev_target_weights=zero_w,
                sigma_w_sq=init_sw2,
                sigma_curr={sym: 0.01 for sym in config.symbols},
                sigma_prev={sym: 0.01 for sym in config.symbols},
                close_prices=base_prices,
                cov_ann=diag_cov_ann,
                config=config,
                fixed_delta=bad_delta,  # type: ignore[arg-type]
            )


# ---------------------------------------------------------------------------
# 3. Static-Band Continuous OOS Parity, Coverage Audit & Annual Breakdown
# ---------------------------------------------------------------------------


def test_static_band_runner_matches_ablation_cell_when_bounds_collapsed() -> None:
    """Verify A1_STATIC(0.15) parity vs collapsed A1, coverage audit, and breakdown."""
    config = EngineConfig()
    aligned_times, aligned_bars, aligned_funding, funding_intervals = (
        _make_synthetic_market_dataset(
            config=config,
            num_bars=620,
        )
    )
    precomputed = precompute_ablation_inputs(
        aligned_bars=aligned_bars,
        aligned_funding=aligned_funding,
        funding_intervals=funding_intervals,
        config=config,
    )

    res_static = run_static_band_continuous_oos(
        cell="A1_STATIC",
        cost_scenario="base",
        aligned_bars=aligned_bars,
        aligned_funding=aligned_funding,
        config=config,
        precomputed=precomputed,
        fixed_delta=0.15,
        collect_ntz_deltas=True,
    )
    collapsed_cfg = replace(config, delta_min=0.15, delta_max=0.15)
    res_ablation = run_ablation_cell(
        cell="A1",
        eval_mode="continuous_oos",
        cost_scenario="base",
        aligned_bars=aligned_bars,
        aligned_funding=aligned_funding,
        config=collapsed_cfg,
        precomputed=precomputed,
        collect_ntz_deltas=True,
    )

    assert res_static.oos_bars == 80
    assert res_static.total_rebalance_trades > 0
    assert res_static.ntz_hold_pct > 0.0
    assert any(abs(ret_val) > 0.0 for ret_val in res_static.oos_returns)
    assert res_static.band_mode == "static"
    assert res_static.fixed_delta == 0.15
    assert res_static.oos_returns == res_ablation.oos_returns
    assert res_static.cagr == res_ablation.cagr
    assert res_static.sharpe == res_ablation.sharpe
    assert res_static.max_drawdown == res_ablation.max_drawdown
    assert res_static.total_rebalance_trades == res_ablation.total_rebalance_trades
    assert res_static.ntz_hold_pct == res_ablation.ntz_hold_pct
    assert res_static.hard_stop_count == res_ablation.hard_stop_count
    assert res_static.friction_blocked_count == res_ablation.friction_blocked_count
    assert res_static.ntz_deltas_overall == res_ablation.ntz_deltas_overall
    assert len(res_static.ntz_deltas_overall) == 80 * len(config.symbols)
    assert all(delta_val == 0.15 for delta_val in res_static.ntz_deltas_overall)

    # Also verify B1_STATIC(0.15) parity with collapsed B1.
    res_b1_static = run_static_band_continuous_oos(
        cell="B1_STATIC",
        cost_scenario="base",
        aligned_bars=aligned_bars,
        aligned_funding=aligned_funding,
        config=config,
        precomputed=precomputed,
        fixed_delta=0.15,
    )
    res_b1_ablation = run_ablation_cell(
        cell="B1",
        eval_mode="continuous_oos",
        cost_scenario="base",
        aligned_bars=aligned_bars,
        aligned_funding=aligned_funding,
        config=collapsed_cfg,
        precomputed=precomputed,
    )
    assert res_b1_static.oos_returns == res_b1_ablation.oos_returns
    assert res_b1_static.sharpe == res_b1_ablation.sharpe
    assert res_b1_static.total_rebalance_trades == res_b1_ablation.total_rebalance_trades

    # Verify audit_data_coverage on contiguous 620-bar dataset and with synthetic gap.
    cov = audit_data_coverage(aligned_times, aligned_bars, aligned_funding, config)
    assert cov.total_aligned_bars == 620
    assert cov.oos_bars == 80
    assert cov.oos_years == pytest.approx(80.0 / float(config.bars_per_year), rel=0.0, abs=1e-12)
    assert cov.aligned_start_ms == aligned_bars["BTCUSDT"][0].open_time_ms
    assert cov.aligned_end_ms == aligned_bars["BTCUSDT"][-1].close_time_ms
    assert cov.oos_start_ms == aligned_bars["BTCUSDT"][540].open_time_ms
    assert cov.oos_end_ms == aligned_bars["BTCUSDT"][-1].close_time_ms
    assert cov.gap_count == 0
    assert cov.total_missing_bars == 0
    assert cov.gaps == ()
    for sym in config.symbols:
        assert cov.aligned_funding_records_by_symbol[sym] == sum(
            len(recs) for recs in aligned_funding[sym]
        )
        assert cov.oos_funding_records_by_symbol[sym] == sum(
            len(recs) for recs in aligned_funding[sym][540:]
        )

    keep_indices = [idx for idx in range(620) if idx not in (600, 601)]
    gapped_times = [aligned_times[idx] for idx in keep_indices]
    gapped_bars = {sym: [aligned_bars[sym][idx] for idx in keep_indices] for sym in config.symbols}
    gapped_funding = {
        sym: [aligned_funding[sym][idx] for idx in keep_indices] for sym in config.symbols
    }
    gap_cov = audit_data_coverage(gapped_times, gapped_bars, gapped_funding, config)
    assert gap_cov.gap_count == 1
    assert gap_cov.total_missing_bars == 2
    assert gap_cov.gaps[0].missing_bars == 2
    assert gap_cov.gaps[0].delta_hours == pytest.approx(12.0, rel=0.0, abs=1e-12)

    # Verify compute_annual_breakdown across the 2024 / 2025 calendar boundary.
    a1_cubic = run_ablation_cell(
        cell="A1",
        eval_mode="continuous_oos",
        cost_scenario="base",
        aligned_bars=aligned_bars,
        aligned_funding=aligned_funding,
        config=config,
        precomputed=precomputed,
    )
    b1_cubic = run_ablation_cell(
        cell="B1",
        eval_mode="continuous_oos",
        cost_scenario="base",
        aligned_bars=aligned_bars,
        aligned_funding=aligned_funding,
        config=config,
        precomputed=precomputed,
    )
    bh_cell = run_ablation_cell(
        cell="BH",
        eval_mode="continuous_oos",
        cost_scenario="base",
        aligned_bars=aligned_bars,
        aligned_funding=aligned_funding,
        config=config,
        precomputed=precomputed,
    )
    cell_map: dict[Phase06CellId, Phase06CellResult] = {
        "A1": _wrap_phase06_cell(a1_cubic, "cubic"),
        "A1_STATIC": res_static,
        "B1": _wrap_phase06_cell(b1_cubic, "cubic"),
        "BH": _wrap_phase06_cell(bh_cell, "none"),
    }
    breakdowns = compute_annual_breakdown(aligned_bars, config, cell_map)
    assert len(breakdowns) == 2
    assert [yr.year for yr in breakdowns] == [2024, 2025]
    assert [yr.bars for yr in breakdowns] == [40, 40]
    assert sum(yr.bars for yr in breakdowns) == cov.oos_bars

    year_bounds = ((2024, 540, 579, 0, 40), (2025, 580, 619, 40, 80))
    for yr_item, (_yr_num, first_t, last_t, s_idx, e_idx) in zip(
        breakdowns, year_bounds, strict=True
    ):
        for sym in config.symbols:
            spot_ratio = aligned_bars[sym][last_t].close / aligned_bars[sym][first_t - 1].close
            expected_spot = spot_ratio - 1.0
            assert yr_item.asset_spot_returns[sym] == pytest.approx(
                expected_spot, rel=0.0, abs=1e-12
            )

        zeros = [0.0] * yr_item.bars
        for cell_key in ("A1", "A1_STATIC", "B1", "BH"):
            ret_slice = list(cell_map[cell_key].oos_returns[s_idx:e_idx])
            exp_tot, exp_cagr, exp_sr, _so, exp_dd, _ca, _tu, _co, _fu = (
                _compute_metrics_from_series(ret_slice, zeros, zeros, zeros, config.bars_per_year)
            )
            strat_metrics = yr_item.strategies[cell_key]
            assert strat_metrics["total_return"] == pytest.approx(exp_tot, rel=0.0, abs=1e-12)
            assert strat_metrics["cagr"] == pytest.approx(exp_cagr, rel=0.0, abs=1e-12)
            assert strat_metrics["sharpe"] == pytest.approx(exp_sr, rel=0.0, abs=1e-12)
            assert strat_metrics["max_drawdown"] == pytest.approx(exp_dd, rel=0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 4. Phase 0.6 Algorithmic Cold Verdict Rules (All 5 Branches & Priority)
# ---------------------------------------------------------------------------


def test_evaluate_phase06_verdict_all_five_branches_and_priority() -> None:
    """Verify all 5 Phase 0.6 verdict branches, knife-edge priority, and failed criteria."""
    # (a) FRAGILE_KNIFE_EDGE_DISCARD when < 4/6 grid points pass (Sharpe >= 0.75 and CAGR > 0).
    plateau_lt4 = {
        0.06: (0.74, 0.05),
        0.09: (0.80, 0.00),  # Fails CAGR > 0 despite Sharpe >= 0.75
        0.12: (0.90, 0.07),
        0.15: (1.05, 0.09),
        0.18: (0.88, 0.06),
        0.21: (0.70, -0.01),
    }
    verdict_a, crit_a = _call_verdict({"plateau_metrics_base": plateau_lt4})
    assert verdict_a == "FRAGILE_KNIFE_EDGE_DISCARD"
    assert crit_a["plateau_passing_count"] == 3
    assert crit_a["plateau_count_ok"] is False
    assert crit_a["plateau_passed"] is False

    # (b) FRAGILE_KNIFE_EDGE_DISCARD when >= 4/6 pass overall EXCEPT neighbor 0.12 or 0.18 < 0.75,
    # overriding even PROMOTE_BOCPD_KALMAN_NTZ and SIMPLIFY_TO_BASELINE_NTZ conditions.
    plateau_bad_012 = _passing_plateau_grid()
    plateau_bad_012[0.12] = (0.74, 0.04)
    verdict_b1, crit_b1 = _call_verdict({"plateau_metrics_base": plateau_bad_012})
    assert verdict_b1 == "FRAGILE_KNIFE_EDGE_DISCARD"
    assert crit_b1["plateau_passing_count"] == 5
    assert crit_b1["plateau_count_ok"] is True
    assert crit_b1["neighbor_012_ok"] is False
    assert crit_b1["neighbor_018_ok"] is True
    assert crit_b1["plateau_passed"] is False

    plateau_bad_018 = _passing_plateau_grid()
    plateau_bad_018[0.18] = (0.74, 0.04)
    verdict_b2, crit_b2 = _call_verdict(
        {
            "plateau_metrics_base": plateau_bad_018,
            # Also satisfy SIMPLIFY_TO_BASELINE_NTZ to confirm knife-edge priority overrides it.
            "sharpe_b1_base": 1.12,
            "sharpe_b1_stress": 0.99,
            "cagr_b1_stress": 0.06,
        }
    )
    assert verdict_b2 == "FRAGILE_KNIFE_EDGE_DISCARD"
    assert crit_b2["plateau_passing_count"] == 5
    assert crit_b2["plateau_count_ok"] is True
    assert crit_b2["neighbor_012_ok"] is True
    assert crit_b2["neighbor_018_ok"] is False
    assert crit_b2["baseline_simplify_ok"] is True

    # (c) SIMPLIFY_TO_BASELINE_NTZ when plateau passes and B1 clears parity + stress viability.
    # Confirm priority over SIMPLIFY_TO_STATIC_BAND even when static parity & sig both hold.
    verdict_c, crit_c = _call_verdict(
        {
            "sharpe_a1_base": 0.95,
            "sharpe_a1_stress": 0.85,
            "sharpe_b1_base": 0.87,
            "sharpe_b1_stress": 0.76,
            "cagr_b1_stress": 0.04,
            "sharpe_a1_static_base": 0.94,
            "maxdd_a1_static_base": 0.068,
            "sharpe_a1_static_stress": 0.84,
            "maxdd_a1_static_stress": 0.071,
        }
    )
    assert verdict_c == "SIMPLIFY_TO_BASELINE_NTZ"
    assert crit_c["plateau_passed"] is True
    assert crit_c["baseline_simplify_ok"] is True
    assert crit_c["static_parity_both"] is True

    # (d) SIMPLIFY_TO_STATIC_BAND when plateau passes, A1 beats B1 significantly on JKM & LW
    # in base & stress, and A1_STATIC achieves parity in base & stress.
    verdict_d, crit_d = _call_verdict(
        {
            "sharpe_a1_base": 1.10,
            "sharpe_a1_stress": 1.00,
            "sharpe_b1_base": 0.40,
            "sharpe_b1_stress": 0.35,
            "sharpe_a1_static_base": 1.06,
            "maxdd_a1_base": 0.065,
            "maxdd_a1_static_base": 0.073,
            "sharpe_a1_static_stress": 0.96,
            "maxdd_a1_stress": 0.069,
            "maxdd_a1_static_stress": 0.077,
        }
    )
    assert verdict_d == "SIMPLIFY_TO_STATIC_BAND"
    assert crit_d["plateau_passed"] is True
    assert crit_d["baseline_simplify_ok"] is False
    assert crit_d["a1_beats_b1_sig_both"] is True
    assert crit_d["static_parity_both"] is True

    # (e) PROMOTE_BOCPD_KALMAN_NTZ when plateau passes, A1 beats B1 by > 0.20 with JKM+LW
    # significance in base & stress, SR_base > 0.75, SR_stress > 0.65, and static fails parity.
    verdict_e, crit_e = _call_verdict()
    assert verdict_e == "PROMOTE_BOCPD_KALMAN_NTZ"
    assert crit_e["plateau_passed"] is True
    assert crit_e["a1_beats_b1_sig_both"] is True
    assert crit_e["static_parity_both"] is False
    assert crit_e["failed_criteria"] == []

    # Also verify PROMOTE triggers when static passes Sharpe parity but fails MaxDD parity.
    verdict_e_dd, crit_e_dd = _call_verdict(
        {
            "sharpe_a1_static_base": 1.13,
            "sharpe_a1_static_stress": 1.00,
            "maxdd_a1_base": 0.065,
            "maxdd_a1_static_base": 0.078,
        }
    )
    assert verdict_e_dd == "PROMOTE_BOCPD_KALMAN_NTZ"
    assert crit_e_dd["static_parity_sr_base"] is True
    assert crit_e_dd["static_parity_dd_base"] is False
    assert crit_e_dd["failed_criteria"] == []

    # (f) HOLD_INVESTIGATE when plateau passes and A1 leads without p_LW < 0.10 or another check.
    verdict_f1, crit_f1 = _call_verdict(
        {
            "p_lw_base": 0.14,
            "p_lw_stress": 0.19,
        }
    )
    assert verdict_f1 == "HOLD_INVESTIGATE"
    assert crit_f1["failed_criteria"] == ["a1_beats_b1_sig_base", "a1_beats_b1_sig_stress"]

    verdict_f2, crit_f2 = _call_verdict(
        {
            "p_lw_stress": 0.11,
        }
    )
    assert verdict_f2 == "HOLD_INVESTIGATE"
    assert crit_f2["failed_criteria"] == ["a1_beats_b1_sig_stress"]

    verdict_f3, crit_f3 = _call_verdict(
        {
            "sharpe_a1_stress": 0.62,
            "sharpe_b1_stress": 0.30,
        }
    )
    assert verdict_f3 == "HOLD_INVESTIGATE"
    assert crit_f3["failed_criteria"] == ["a1_viability_stress_ok"]

    # Invalid verdict inputs raise NumericalInstabilityError.
    with pytest.raises(NumericalInstabilityError):
        _call_verdict({"p_lw_base": 1.05})
    with pytest.raises(NumericalInstabilityError):
        _call_verdict({"sharpe_a1_base": float("nan")})
    incomplete_plateau = _passing_plateau_grid()
    del incomplete_plateau[0.15]
    with pytest.raises(NumericalInstabilityError):
        _call_verdict({"plateau_metrics_base": incomplete_plateau})
