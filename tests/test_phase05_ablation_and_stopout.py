"""Adversarial Phase 0.5 ablation statistics, NTZ parity, and stop-out verification tests."""

import json
import math
from decimal import Decimal
from pathlib import Path

import httpx
import numpy as np
import pytest
from scipy.stats import norm

from bocpd_kalman_ntz.app.runner import run_single_cycle
from bocpd_kalman_ntz.domain import (
    BaselineAssetState,
    BocpdState,
    CandleBar,
    CovarianceState,
    EngineConfig,
    EngineSnapshot,
    InstrumentSpec,
    KalmanState,
    NumericalInstabilityError,
    OrderIntent,
    OrderSide,
    RebalanceAction,
    RiskGateViolationError,
    VolatilityState,
    VolatilityStep,
)
from bocpd_kalman_ntz.engine import (
    apply_ntz_control,
    compute_baseline_weights,
    compute_ntz_saturation_stats,
    compute_portfolio_decision,
    initial_baseline_state,
    initial_covariance_state,
    jobson_korkie_memmel_test,
    newey_west_hac_ttest,
    shrunk_annualized_covariance,
    update_baseline_asset,
    update_covariance,
    update_funding_ewma,
)
from bocpd_kalman_ntz.infra import (
    BybitV5Client,
    SqliteStateStore,
    effective_min_notional_usdt,
)
from bocpd_kalman_ntz.math import (
    initial_bocpd_state,
    initial_kalman_state,
    initial_volatility_state,
    update_bocpd,
    update_kalman_trend,
    update_volatility,
)


def _json_response(payload: dict[str, object], status_code: int = 200) -> httpx.Response:
    return httpx.Response(status_code=status_code, json=payload)


def _spec_payload(spec: InstrumentSpec) -> dict[str, object]:
    return {
        "symbol": spec.symbol,
        "priceFilter": {"tickSize": str(spec.tick_size)},
        "lotSizeFilter": {
            "qtyStep": str(spec.qty_step),
            "minOrderQty": str(spec.min_order_qty),
            "maxOrderQty": str(spec.max_order_qty),
            "minNotionalValue": str(spec.min_notional_value),
        },
        "fundingInterval": spec.funding_interval_minutes,
    }


def _default_test_specs() -> dict[str, InstrumentSpec]:
    return {
        "BTCUSDT": InstrumentSpec(
            symbol="BTCUSDT",
            tick_size=Decimal("0.1"),
            qty_step=Decimal("0.001"),
            min_order_qty=Decimal("0.001"),
            max_order_qty=Decimal("100"),
            min_notional_value=Decimal("5"),
            funding_interval_minutes=480,
        ),
        "ETHUSDT": InstrumentSpec(
            symbol="ETHUSDT",
            tick_size=Decimal("0.01"),
            qty_step=Decimal("0.01"),
            min_order_qty=Decimal("0.01"),
            max_order_qty=Decimal("500"),
            min_notional_value=Decimal("5"),
            funding_interval_minutes=480,
        ),
        "SOLUSDT": InstrumentSpec(
            symbol="SOLUSDT",
            tick_size=Decimal("0.01"),
            qty_step=Decimal("0.1"),
            min_order_qty=Decimal("0.1"),
            max_order_qty=Decimal("2000"),
            min_notional_value=Decimal("5"),
            funding_interval_minutes=480,
        ),
    }


def _build_warmed_snapshot_and_bars(
    config: EngineConfig,
    t_snap_ms: int,
    target_closes: dict[str, float],
    btc_returns: list[float],
    current_weights: dict[str, float],
    target_weights: dict[str, float],
) -> tuple[EngineSnapshot, dict[str, list[CandleBar]]]:
    """Warm up states across len(btc_returns) bars ending at t_snap_ms."""
    n_warmup = len(btc_returns)
    step_ms = config.interval_ms
    first_open_ms = t_snap_ms - n_warmup * step_ms

    returns_by_sym: dict[str, list[float]] = {
        "BTCUSDT": list(btc_returns),
        "ETHUSDT": [0.0 for _ in range(n_warmup)],
        "SOLUSDT": [0.0 for _ in range(n_warmup)],
    }

    bars_by_sym: dict[str, list[CandleBar]] = {}
    for sym in config.symbols:
        rets = returns_by_sym[sym]
        total_log_ret = sum(rets[1:])
        price = target_closes[sym] / math.exp(total_log_ret)
        sym_bars: list[CandleBar] = []
        for idx in range(n_warmup):
            if idx > 0:
                price = price * math.exp(rets[idx])
            open_ms = first_open_ms + idx * step_ms
            close_ms = open_ms + step_ms
            sym_bars.append(
                CandleBar(
                    symbol=sym,
                    open_time_ms=open_ms,
                    close_time_ms=close_ms,
                    open=price,
                    high=price * 1.004,
                    low=price * 0.996,
                    close=price,
                    volume=1_000.0 + idx,
                    turnover=price * (1_000.0 + idx),
                )
            )
        bars_by_sym[sym] = sym_bars

    vol_states: dict[str, VolatilityState] = {
        sym: initial_volatility_state(config) for sym in config.symbols
    }
    bocpd_states: dict[str, BocpdState] = {
        sym: initial_bocpd_state(config) for sym in config.symbols
    }
    kalman_states: dict[str, KalmanState] = {}
    baseline_states: dict[str, BaselineAssetState] = {
        sym: initial_baseline_state(sym) for sym in config.symbols
    }
    cov_state: CovarianceState = initial_covariance_state(config)

    for idx in range(n_warmup):
        wins_rets: dict[str, float] = {}
        for sym in config.symbols:
            bar = bars_by_sym[sym][idx]
            v_step = update_volatility(vol_states[sym], bar.close, config)
            vol_states[sym] = v_step.state
            wins_rets[sym] = v_step.winsorized_return
            baseline_states[sym] = update_baseline_asset(
                baseline_states[sym],
                bar.high,
                bar.low,
                bar.close,
                config,
            )
            if idx == 0:
                kalman_states[sym] = initial_kalman_state(bar.close, config)
            else:
                bocpd_states[sym] = update_bocpd(bocpd_states[sym], v_step.z_score, config)
                kalman_states[sym] = update_kalman_trend(
                    kalman_states[sym],
                    bar.close,
                    v_step.sigma_prev,
                    bocpd_states[sym].p_cp,
                    config,
                )
        if idx > 0:
            cov_state = update_covariance(cov_state, wins_rets, config)

    snapshot = EngineSnapshot(
        timestamp_ms=t_snap_ms,
        volatility_states=vol_states,
        bocpd_states=bocpd_states,
        kalman_states=kalman_states,
        covariance_state=cov_state,
        funding_ewmas={sym: 0.0 for sym in config.symbols},
        current_weights=dict(current_weights),
        target_weights=dict(target_weights),
        sigma_w_sq={sym: config.sigma_w_sq_init for sym in config.symbols},
        baseline_states=baseline_states,
        baseline_weights={sym: 0.0 for sym in config.symbols},
    )
    return snapshot, bars_by_sym


def _make_mock_bybit_client(
    config: EngineConfig,
    server_now_ms: int,
    klines_by_sym: dict[str, list[CandleBar]],
    specs_by_sym: dict[str, InstrumentSpec],
    equity_str: str,
    positions_list: list[dict[str, object]],
    posted_orders: list[dict[str, object]],
) -> BybitV5Client:
    """Create BybitV5Client backed by deterministic MockTransports."""

    def public_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v5/market/time":
            return _json_response(
                {
                    "retCode": 0,
                    "retMsg": "OK",
                    "result": {"timeNano": str(server_now_ms * 1_000_000)},
                }
            )
        if path == "/v5/market/instruments-info":
            sym = request.url.params.get("symbol", "")
            spec = specs_by_sym[sym]
            return _json_response(
                {
                    "retCode": 0,
                    "retMsg": "OK",
                    "result": {"list": [_spec_payload(spec)]},
                }
            )
        if path == "/v5/market/kline":
            sym = request.url.params.get("symbol", "")
            start_ms = int(request.url.params["start"])
            end_ms = int(request.url.params["end"])
            rows = [
                [
                    str(b.open_time_ms),
                    str(b.open),
                    str(b.high),
                    str(b.low),
                    str(b.close),
                    str(b.volume),
                    str(b.turnover),
                ]
                for b in reversed(klines_by_sym[sym])
                if start_ms <= b.open_time_ms <= end_ms
            ]
            return _json_response(
                {
                    "retCode": 0,
                    "retMsg": "OK",
                    "result": {"list": rows},
                }
            )
        if path == "/v5/market/funding/history":
            return _json_response(
                {"retCode": 0, "retMsg": "OK", "result": {"list": []}}
            )
        return _json_response({"retCode": 1, "retMsg": f"unexpected {path}"}, status_code=404)

    def demo_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v5/account/wallet-balance":
            return _json_response(
                {
                    "retCode": 0,
                    "retMsg": "OK",
                    "result": {
                        "list": [
                            {
                                "coin": [
                                    {
                                        "coin": "USDT",
                                        "equity": equity_str,
                                        "walletBalance": equity_str,
                                        "availableToWithdraw": equity_str,
                                    }
                                ]
                            }
                        ]
                    },
                }
            )
        if path == "/v5/position/list":
            return _json_response(
                {
                    "retCode": 0,
                    "retMsg": "OK",
                    "result": {"list": positions_list, "nextPageCursor": ""},
                }
            )
        if path == "/v5/order/create":
            raw_body = json.loads(request.content.decode("utf-8"))
            posted_orders.append(raw_body)
            return _json_response(
                {
                    "retCode": 0,
                    "retMsg": "OK",
                    "result": {"orderId": f"demo-ord-{len(posted_orders)}"},
                }
            )
        return _json_response({"retCode": 1, "retMsg": f"unexpected {path}"}, status_code=404)

    return BybitV5Client(
        config,
        api_key="-".join(("demo", "key", "qa")),
        api_secret="-".join(("demo", "signing", "secret", "qa")),
        public_transport=httpx.MockTransport(public_handler),
        demo_transport=httpx.MockTransport(demo_handler),
    )


def _read_forensic_events(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


# ---------------------------------------------------------------------------
# 1. Statistical Tests (JKM, Newey-West HAC, NTZ Saturation)
# ---------------------------------------------------------------------------


def test_ablation_stats_identical_and_constant_series() -> None:
    """Verify exact identity and constant-series outputs for JKM and Newey-West HAC."""
    non_degenerate = [
        0.0012 * math.sin(idx / 3.0) + 0.0005 * ((-1) ** idx) + 0.0002 for idx in range(120)
    ]

    sr_diff_ann, z_stat, p_jkm = jobson_korkie_memmel_test(non_degenerate, list(non_degenerate))
    assert sr_diff_ann == 0.0
    assert z_stat == 0.0
    assert p_jkm == 1.0

    mean_diff_ann, t_stat, p_nw, lag_used = newey_west_hac_ttest(
        non_degenerate, list(non_degenerate)
    )
    expected_lag = min(119, max(0, math.floor(4.0 * ((120.0 / 100.0) ** (2.0 / 9.0)))))
    assert mean_diff_ann == 0.0
    assert t_stat == 0.0
    assert p_nw == 1.0
    assert lag_used == expected_lag

    for const_val in (0.0, 0.0015):
        const_series = [const_val] * 60
        assert jobson_korkie_memmel_test(const_series, const_series) == (0.0, 0.0, 1.0)

        auto_lag = min(59, max(0, math.floor(4.0 * ((60.0 / 100.0) ** (2.0 / 9.0)))))
        assert newey_west_hac_ttest(const_series, const_series) == (0.0, 0.0, 1.0, auto_lag)
        assert newey_west_hac_ttest(const_series, const_series, max_lag=5) == (
            0.0,
            0.0,
            1.0,
            5,
        )

    with pytest.raises(NumericalInstabilityError):
        jobson_korkie_memmel_test([0.0] * 120, non_degenerate)


def test_newey_west_hac_shifted_oscillating_differential_matches_manual() -> None:
    """Verify Newey-West Bartlett HAC variance, t_stat, p_value, and lag_used to 1e-12."""
    n = 240
    bpy = 2190
    returns_b = [0.004 * math.sin(0.37 * idx) - 0.002 * math.cos(0.19 * idx) for idx in range(n)]
    diff: list[float] = []
    prev_osc = 0.0
    for idx in range(n):
        osc = 0.72 * prev_osc + 0.0015 * math.cos(2.0 * math.pi * idx / 16.0)
        prev_osc = osc
        diff.append(0.00035 + osc)
    returns_a = [b + d for b, d in zip(returns_b, diff, strict=True)]

    for requested_lag in (None, 8):
        mean_diff_ann, t_stat, p_value, lag_used = newey_west_hac_ttest(
            returns_a,
            returns_b,
            max_lag=requested_lag,
            bars_per_year=bpy,
        )
        if requested_lag is None:
            expected_lag = min(n - 1, max(0, math.floor(4.0 * ((float(n) / 100.0) ** (2.0 / 9.0)))))
        else:
            expected_lag = min(n - 1, requested_lag)
        assert lag_used == expected_lag

        d_bar = sum(diff) / float(n)
        resid = [val - d_bar for val in diff]
        gamma_0 = sum(r * r for r in resid) / float(n)
        omega = gamma_0
        for k in range(1, expected_lag + 1):
            bartlett = 1.0 - (float(k) / float(expected_lag + 1))
            gamma_k = sum(resid[t] * resid[t - k] for t in range(k, n)) / float(n)
            omega += 2.0 * bartlett * gamma_k

        assert omega > gamma_0
        std_err = math.sqrt(omega / float(n))
        expected_t = d_bar / std_err
        expected_p = 2.0 * float(norm.sf(abs(expected_t)))
        expected_mean_diff_ann = d_bar * float(bpy)

        assert t_stat > 0.0
        assert mean_diff_ann == pytest.approx(expected_mean_diff_ann, rel=0.0, abs=1e-12)
        assert t_stat == pytest.approx(expected_t, rel=0.0, abs=1e-12)
        assert p_value == pytest.approx(expected_p, rel=0.0, abs=1e-12)


def test_jobson_korkie_memmel_uses_per_bar_sharpe_inside_theta() -> None:
    """Assert Memmel (2003) theta uses per-bar Sharpes sr_a, sr_b and not annualized Sharpes."""
    n = 500
    bpy = 2190
    rng = np.random.default_rng(314159)
    factor = rng.normal(0.0, 0.012, size=n)
    returns_b = (0.0002 + 0.85 * factor + rng.normal(0.0, 0.006, size=n)).tolist()
    returns_a = (0.0011 + 0.90 * factor + rng.normal(0.0, 0.005, size=n)).tolist()

    sr_diff_ann, z_stat, p_value = jobson_korkie_memmel_test(
        returns_a,
        returns_b,
        bars_per_year=bpy,
    )

    mean_a = sum(returns_a) / float(n)
    mean_b = sum(returns_b) / float(n)
    std_a = math.sqrt(sum((x - mean_a) ** 2 for x in returns_a) / float(n - 1))
    std_b = math.sqrt(sum((y - mean_b) ** 2 for y in returns_b) / float(n - 1))
    cov_ab = sum(
        (x - mean_a) * (y - mean_b) for x, y in zip(returns_a, returns_b, strict=True)
    ) / float(n - 1)
    rho = cov_ab / (std_a * std_b)

    sr_a = mean_a / std_a
    sr_b = mean_b / std_b
    theta_per_bar = (1.0 / float(n)) * (
        2.0 * (1.0 - rho) + 0.5 * (sr_a * sr_a + sr_b * sr_b - 2.0 * sr_a * sr_b * rho * rho)
    )
    expected_z = (sr_a - sr_b) / math.sqrt(theta_per_bar)
    expected_p = 2.0 * float(norm.sf(abs(expected_z)))
    expected_sr_diff_ann = (sr_a - sr_b) * math.sqrt(float(bpy))

    assert sr_diff_ann == pytest.approx(expected_sr_diff_ann, rel=0.0, abs=1e-12)
    assert z_stat == pytest.approx(expected_z, rel=0.0, abs=1e-12)
    assert p_value == pytest.approx(expected_p, rel=0.0, abs=1e-12)

    # Erroneous implementations using annualized Sharpes inside theta must differ substantially.
    sr_a_ann = sr_a * math.sqrt(float(bpy))
    sr_b_ann = sr_b * math.sqrt(float(bpy))
    theta_ann_bug = (1.0 / float(n)) * (
        2.0 * (1.0 - rho)
        + 0.5 * (sr_a_ann * sr_a_ann + sr_b_ann * sr_b_ann - 2.0 * sr_a_ann * sr_b_ann * rho * rho)
    )
    z_bug_unscaled_num = (sr_a - sr_b) / math.sqrt(theta_ann_bug)
    z_bug_scaled_num = (sr_a_ann - sr_b_ann) / math.sqrt(theta_ann_bug)

    assert abs(z_stat - z_bug_unscaled_num) > 0.5
    assert abs(z_stat - z_bug_scaled_num) > 10.0


def test_compute_ntz_saturation_stats_exact_and_tol_boundaries() -> None:
    """Verify min, median, mean, max, pct_at_floor, and pct_at_ceiling with tolerance."""
    delta_min = 0.01
    delta_max = 0.15
    tol = 1e-9
    deltas = [
        0.01,
        0.01 + 0.5e-9,
        0.01 + 2.0e-9,
        0.04,
        0.07,
        0.10,
        0.15 - 2.0e-9,
        0.15 - 0.5e-9,
        0.15,
        0.15,
    ]

    stats = compute_ntz_saturation_stats(deltas, delta_min=delta_min, delta_max=delta_max, tol=tol)
    assert stats["min"] == pytest.approx(0.01, rel=0.0, abs=1e-12)
    assert stats["median"] == pytest.approx(0.085, rel=0.0, abs=1e-12)
    assert stats["mean"] == pytest.approx(sum(deltas) / len(deltas), rel=0.0, abs=1e-12)
    assert stats["max"] == pytest.approx(0.15, rel=0.0, abs=1e-12)
    assert stats["pct_at_floor"] == pytest.approx(20.0, rel=0.0, abs=1e-12)
    assert stats["pct_at_ceiling"] == pytest.approx(30.0, rel=0.0, abs=1e-12)

    strict_stats = compute_ntz_saturation_stats(
        deltas, delta_min=delta_min, delta_max=delta_max, tol=0.0
    )
    assert strict_stats["pct_at_floor"] == pytest.approx(10.0, rel=0.0, abs=1e-12)
    assert strict_stats["pct_at_ceiling"] == pytest.approx(20.0, rel=0.0, abs=1e-12)

    with pytest.raises(RiskGateViolationError):
        compute_ntz_saturation_stats(deltas, delta_min=0.15, delta_max=0.01)
    with pytest.raises(RiskGateViolationError):
        compute_ntz_saturation_stats(deltas, delta_min=0.01, delta_max=0.15, tol=-1e-12)


# ---------------------------------------------------------------------------
# 2. Parity of apply_ntz_control & Baseline + NTZ
# ---------------------------------------------------------------------------


def test_apply_ntz_control_20bar_exact_parity_with_compute_portfolio_decision() -> None:
    """Verify zero difference between compute_portfolio_decision and apply_ntz_control."""
    config = EngineConfig()
    n_warmup = 120
    n_bars = 24
    t0_ms = 1_700_000_000_000

    vol_states = {sym: initial_volatility_state(config) for sym in config.symbols}
    bocpd_states = {sym: initial_bocpd_state(config) for sym in config.symbols}
    prices = {"BTCUSDT": 40_000.0, "ETHUSDT": 2_200.0, "SOLUSDT": 90.0}
    kalman_states = {sym: initial_kalman_state(prices[sym], config) for sym in config.symbols}
    cov_state = initial_covariance_state(config)
    funding_bars = {sym: 0.0 for sym in config.symbols}

    # Causal calm warmup so Kalman p22 and sigma settle into realistic low-vol ranges.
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

    for idx in range(n_bars):
        if idx < 4:
            # Tiny drift keeps target outside delta_t yet below 3x friction gate.
            rets = {"BTCUSDT": 0.00012, "ETHUSDT": -0.00012, "SOLUSDT": 0.00005}
        elif idx < 12:
            # Strong trending phase triggers REBALANCE and builds positions.
            rets = {"BTCUSDT": 0.006, "ETHUSDT": 0.006, "SOLUSDT": 0.006}
        elif idx < 17:
            # Steady low-innovation phase keeps targets inside NTZ -> HOLD_NTZ.
            rets = {"BTCUSDT": 0.0005, "ETHUSDT": 0.0005, "SOLUSDT": 0.0005}
        else:
            # Correlated volatility shock tests RISK_CLAMP and high-vol shrinkage parity.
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

        close_time_ms = t0_ms + (idx + 1) * config.interval_ms
        decision, new_sw2 = compute_portfolio_decision(
            close_time_ms=close_time_ms,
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

        variances_fallback = {
            sym: vol_steps[sym].sigma_curr * vol_steps[sym].sigma_curr for sym in config.symbols
        }
        cov_ann = shrunk_annualized_covariance(cov_state, variances_fallback, config)
        ntz_res = apply_ntz_control(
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
            mu_net_by_symbol={sym: decision.signals[sym].mu_net for sym in config.symbols},
        )

        for sym in config.symbols:
            assert ntz_res.final_weights[sym] == decision.final_weights[sym]
            assert ntz_res.ntz_deltas[sym] == decision.ntz_deltas[sym]
            assert ntz_res.actions[sym] == decision.actions[sym]
            assert ntz_res.hard_stop_prices[sym] == decision.hard_stop_prices[sym]
            assert ntz_res.sigma_w_sq[sym] == new_sw2[sym]
            seen_actions.add(decision.actions[sym])

        assert ntz_res.portfolio_ann_vol == decision.portfolio_ann_vol
        assert ntz_res.gross_leverage == decision.gross_leverage

        prev_weights = dict(decision.final_weights)
        prev_target_weights = dict(decision.target_weights)
        prev_sigma_w_sq = dict(new_sw2)

    assert RebalanceAction.HOLD_NTZ in seen_actions
    assert RebalanceAction.REBALANCE in seen_actions
    assert RebalanceAction.BLOCKED_FRICTION_GATE in seen_actions
    assert RebalanceAction.RISK_CLAMP in seen_actions


def test_baseline_plus_ntz_hold_rebalance_and_no_friction_gate() -> None:
    """Verify Baseline + NTZ holds inside band, rebalances to edge, and never friction-blocks."""
    config = EngineConfig()
    vol_states = {sym: initial_volatility_state(config) for sym in config.symbols}
    baseline_states = {sym: initial_baseline_state(sym) for sym in config.symbols}
    cov_state = initial_covariance_state(config)
    prices = {"BTCUSDT": 35_000.0, "ETHUSDT": 2_000.0, "SOLUSDT": 80.0}

    def step_baseline(rets: dict[str, float]) -> tuple[dict[str, float], dict[str, VolatilityStep]]:
        nonlocal cov_state
        v_steps: dict[str, VolatilityStep] = {}
        winsorized: dict[str, float] = {}
        for sym in config.symbols:
            prices[sym] = prices[sym] * math.exp(rets[sym])
            v_step = update_volatility(vol_states[sym], prices[sym], config)
            v_steps[sym] = v_step
            vol_states[sym] = v_step.state
            winsorized[sym] = v_step.winsorized_return
            baseline_states[sym] = update_baseline_asset(
                baseline_states[sym],
                prices[sym] * 1.003,
                prices[sym] * 0.997,
                prices[sym],
                config,
            )
        cov_state = update_covariance(cov_state, winsorized, config)
        b_weights = compute_baseline_weights(baseline_states, v_steps, cov_state, config)
        return b_weights, v_steps

    # Warm up past ema_slow_span (48) with clear BTC uptrend, ETH downtrend, flat SOL.
    for _ in range(60):
        baseline_weights, latest_vol_steps = step_baseline(
            {"BTCUSDT": 0.008, "ETHUSDT": -0.008, "SOLUSDT": 0.0}
        )

    assert baseline_weights["BTCUSDT"] > config.delta_max
    assert baseline_weights["ETHUSDT"] < -config.delta_max

    variances_fallback = {
        sym: latest_vol_steps[sym].sigma_curr * latest_vol_steps[sym].sigma_curr
        for sym in config.symbols
    }
    cov_ann = shrunk_annualized_covariance(cov_state, variances_fallback, config)
    sigma_curr = {sym: latest_vol_steps[sym].sigma_curr for sym in config.symbols}
    sigma_prev = {sym: latest_vol_steps[sym].sigma_prev for sym in config.symbols}

    # Case 1: |target - prev| <= delta_t -> HOLD_NTZ keeps exact prev_weights (zero turnover).
    hold_prev = {
        "BTCUSDT": baseline_weights["BTCUSDT"] - 0.5 * config.delta_min,
        "ETHUSDT": baseline_weights["ETHUSDT"] + 0.5 * config.delta_min,
        "SOLUSDT": 0.0,
    }
    res_hold = apply_ntz_control(
        symbols=config.symbols,
        target_weights=baseline_weights,
        prev_weights=hold_prev,
        prev_target_weights=baseline_weights,
        sigma_w_sq={sym: config.sigma_w_sq_min for sym in config.symbols},
        sigma_curr=sigma_curr,
        sigma_prev=sigma_prev,
        close_prices=prices,
        cov_ann=cov_ann,
        config=config,
        mu_net_by_symbol=None,
    )
    assert res_hold.final_weights == hold_prev
    assert sum(abs(res_hold.final_weights[s] - hold_prev[s]) for s in config.symbols) == 0.0
    for sym in config.symbols:
        assert res_hold.actions[sym] == RebalanceAction.HOLD_NTZ

    # Case 2: From flat, |target - prev| > delta_t -> partial rebalance to nearest band edge.
    flat_prev = {sym: 0.0 for sym in config.symbols}
    res_rebalance = apply_ntz_control(
        symbols=config.symbols,
        target_weights=baseline_weights,
        prev_weights=flat_prev,
        prev_target_weights=flat_prev,
        sigma_w_sq={sym: config.sigma_w_sq_init for sym in config.symbols},
        sigma_curr=sigma_curr,
        sigma_prev=sigma_prev,
        close_prices=prices,
        cov_ann=cov_ann,
        config=config,
        mu_net_by_symbol=None,
    )
    assert RebalanceAction.BLOCKED_FRICTION_GATE not in res_rebalance.actions.values()
    for sym in ("BTCUSDT", "ETHUSDT"):
        assert res_rebalance.actions[sym] == RebalanceAction.REBALANCE
        edge = baseline_weights[sym] - math.copysign(
            res_rebalance.ntz_deltas[sym],
            baseline_weights[sym],
        )
        assert res_rebalance.final_weights[sym] == pytest.approx(edge, rel=0.0, abs=1e-12)

    # Case 3: Multi-bar trend reversals must NEVER emit BLOCKED_FRICTION_GATE with mu_net=None.
    cur_prev = dict(res_rebalance.final_weights)
    cur_prev_target = dict(baseline_weights)
    cur_sw2 = dict(res_rebalance.sigma_w_sq)
    for bar_idx in range(30):
        b_weights, v_steps = step_baseline(
            {"BTCUSDT": -0.012, "ETHUSDT": 0.012, "SOLUSDT": 0.004 * ((-1) ** bar_idx)}
        )
        v_fb = {sym: v_steps[sym].sigma_curr ** 2 for sym in config.symbols}
        c_ann = shrunk_annualized_covariance(cov_state, v_fb, config)
        res_step = apply_ntz_control(
            symbols=config.symbols,
            target_weights=b_weights,
            prev_weights=cur_prev,
            prev_target_weights=cur_prev_target,
            sigma_w_sq=cur_sw2,
            sigma_curr={sym: v_steps[sym].sigma_curr for sym in config.symbols},
            sigma_prev={sym: v_steps[sym].sigma_prev for sym in config.symbols},
            close_prices=prices,
            cov_ann=c_ann,
            config=config,
            mu_net_by_symbol=None,
        )
        assert RebalanceAction.BLOCKED_FRICTION_GATE not in res_step.actions.values()
        for sym in config.symbols:
            if res_step.actions[sym] == RebalanceAction.REBALANCE:
                diff = b_weights[sym] - cur_prev[sym]
                expected_edge = b_weights[sym] - math.copysign(res_step.ntz_deltas[sym], diff)
                assert res_step.final_weights[sym] == pytest.approx(
                    expected_edge, rel=0.0, abs=1e-12
                )
        cur_prev = dict(res_step.final_weights)
        cur_prev_target = dict(b_weights)
        cur_sw2 = dict(res_step.sigma_w_sq)


# ---------------------------------------------------------------------------
# 3. Adversarial Intrabar Stop-Out Reconciliation Test (app/runner.py)
# ---------------------------------------------------------------------------


def test_intrabar_stopout_reconciles_live_flat_and_avoids_stale_rebalance(tmp_path: Path) -> None:
    """Seeded +0.30 BTC snapshot vs live flat position logs stop-out and emits zero orders."""
    config = EngineConfig()
    step_ms = config.interval_ms
    t_snap_ms = 1_700_000_000_000

    # Realistic noisy positive warmup gives 0 < target_w["BTCUSDT"] <= delta_t on bar t.
    warmup_btc_rets = [
        0.001 + 0.015 * ((-1) ** idx) * math.cos(idx * 0.7) for idx in range(60)
    ]
    target_closes = {"BTCUSDT": 60_000.0, "ETHUSDT": 3_000.0, "SOLUSDT": 150.0}
    snapshot, warmup_bars = _build_warmed_snapshot_and_bars(
        config=config,
        t_snap_ms=t_snap_ms,
        target_closes=target_closes,
        btc_returns=warmup_btc_rets,
        current_weights={"BTCUSDT": 0.30, "ETHUSDT": 0.0, "SOLUSDT": 0.0},
        target_weights={"BTCUSDT": 0.30, "ETHUSDT": 0.0, "SOLUSDT": 0.0},
    )

    # Append one new closed bar t where BTC maintains slight positive drift inside delta_t.
    new_close_ms = t_snap_ms + step_ms
    server_now_ms = new_close_ms + 15_000
    all_bars: dict[str, list[CandleBar]] = {}
    for sym in config.symbols:
        last_bar = warmup_bars[sym][-1]
        next_close = last_bar.close * math.exp(0.001) if sym == "BTCUSDT" else last_bar.close
        new_bar = CandleBar(
            symbol=sym,
            open_time_ms=t_snap_ms,
            close_time_ms=new_close_ms,
            open=last_bar.close,
            high=next_close * 1.003,
            low=last_bar.close * 0.997,
            close=next_close,
            volume=1_500.0,
            turnover=next_close * 1_500.0,
        )
        all_bars[sym] = [*warmup_bars[sym], new_bar]

    db_path = tmp_path / "runner_stopout.sqlite"
    forensic_path = tmp_path / "runner_stopout.jsonl"
    store = SqliteStateStore(db_path, forensic_path)
    store.save_snapshot(snapshot)

    posted_orders: list[dict[str, object]] = []
    specs = _default_test_specs()
    client = _make_mock_bybit_client(
        config=config,
        server_now_ms=server_now_ms,
        klines_by_sym=all_bars,
        specs_by_sym=specs,
        equity_str="30000",
        positions_list=[],
        posted_orders=posted_orders,
    )

    decision = run_single_cycle(
        market_client=client,
        execution_client=client,
        store=store,
        config=config,
        confirm_demo_orders=True,
    )

    assert 0.0 < decision.target_weights["BTCUSDT"] <= decision.ntz_deltas["BTCUSDT"]
    assert decision.prev_weights["BTCUSDT"] == 0.0
    assert decision.final_weights["BTCUSDT"] == 0.0
    assert decision.actions["BTCUSDT"] == RebalanceAction.HOLD_NTZ
    assert len(posted_orders) == 0

    events = _read_forensic_events(forensic_path)
    stopout_events = [evt for evt in events if evt.get("event") == "INTRABAR_STOPOUT_DETECTED"]
    assert len(stopout_events) == 1
    stop_evt = stopout_events[0]
    assert stop_evt["symbol"] == "BTCUSDT"
    assert stop_evt["snapshot_weight"] == pytest.approx(0.30, rel=0.0, abs=1e-12)
    assert stop_evt["live_weight"] == 0.0
    assert stop_evt["close_time_ms"] == decision.close_time_ms

    reloaded_snapshot = store.load_latest_snapshot()
    assert reloaded_snapshot is not None
    assert reloaded_snapshot.current_weights["BTCUSDT"] == 0.0


# ---------------------------------------------------------------------------
# 4. slTriggerBy="MarkPrice", effective_min_notional_usdt, & CAPITAL_QUANTIZATION_WARNING
# ---------------------------------------------------------------------------


def test_config_rejects_invalid_sl_trigger_by_and_non_positive_warning_equity() -> None:
    """Verify EngineConfig rejects invalid sl_trigger_by and <= 0 warning equity threshold."""
    with pytest.raises(RiskGateViolationError):
        EngineConfig(sl_trigger_by="Invalid")

    with pytest.raises(RiskGateViolationError):
        EngineConfig(min_demo_equity_warning_usdt=0.0)

    with pytest.raises(RiskGateViolationError):
        EngineConfig(min_demo_equity_warning_usdt=-100.0)


def test_submit_order_includes_sl_trigger_by_mark_price_only_when_stop_loss_set() -> None:
    """Verify slTriggerBy='MarkPrice' is sent iff stop_loss_price is not None."""
    config = EngineConfig()
    assert config.sl_trigger_by == "MarkPrice"
    posted_bodies: list[dict[str, object]] = []

    def demo_handler(request: httpx.Request) -> httpx.Response:
        posted_bodies.append(json.loads(request.content.decode("utf-8")))
        return _json_response(
            {"retCode": 0, "retMsg": "OK", "result": {"orderId": f"ord-{len(posted_bodies)}"}}
        )

    client = BybitV5Client(
        config,
        api_key="-".join(("demo", "key", "sl")),
        api_secret="-".join(("demo", "secret", "sl")),
        demo_transport=httpx.MockTransport(demo_handler),
    )

    intent_with_sl = OrderIntent(
        symbol="BTCUSDT",
        side=OrderSide.BUY,
        qty=Decimal("0.015"),
        reference_price=Decimal("60000"),
        stop_loss_price=Decimal("57500.0"),
        reduce_only=False,
        reason="REBALANCE",
    )
    client.submit_order(intent_with_sl, dry_run=False)

    intent_without_sl = OrderIntent(
        symbol="BTCUSDT",
        side=OrderSide.SELL,
        qty=Decimal("0.015"),
        reference_price=Decimal("60000"),
        stop_loss_price=None,
        reduce_only=True,
        reason="REBALANCE",
    )
    client.submit_order(intent_without_sl, dry_run=False)

    assert len(posted_bodies) == 2
    body_sl = posted_bodies[0]
    assert body_sl["slTriggerBy"] == "MarkPrice"
    assert body_sl["stopLoss"] == "57500.0"
    assert ("take" + "Profit") not in body_sl
    assert ("take_" + "profit") not in body_sl

    body_no_sl = posted_bodies[1]
    assert "slTriggerBy" not in body_no_sl
    assert "stopLoss" not in body_no_sl


def test_effective_min_notional_usdt_and_capital_quantization_warning(tmp_path: Path) -> None:
    """Verify effective_min_notional_usdt and CAPITAL_QUANTIZATION_WARNING thresholds."""
    specs = _default_test_specs()
    btc_spec = specs["BTCUSDT"]
    eff_min = effective_min_notional_usdt(btc_spec, Decimal("60000"))
    assert eff_min == Decimal("60.000")
    assert str(eff_min) == "60.000"
    assert eff_min > Decimal("5")

    config = EngineConfig()
    step_ms = config.interval_ms
    t_snap_ms = 1_700_000_000_000
    warmup_btc_rets = [0.0 for _ in range(60)]

    cases = [
        ("10000", 60_000.0, True, Decimal("60"), Decimal("100")),
        ("30000", 60_000.0, False, Decimal("60"), Decimal("300")),
        # Even above min_demo_equity_warning_usdt ($25k), 1% equity < 2 * eff_min triggers warning.
        ("26000", 150_000.0, True, Decimal("150"), Decimal("260")),
    ]

    for case_idx, (equity_str, btc_close, expect_warning, exp_btc_min, exp_one_pct) in enumerate(
        cases
    ):
        target_closes = {"BTCUSDT": btc_close, "ETHUSDT": 3_000.0, "SOLUSDT": 150.0}
        case_dir = tmp_path / f"eq_{case_idx}_{equity_str}"
        snapshot, warmup_bars = _build_warmed_snapshot_and_bars(
            config=config,
            t_snap_ms=t_snap_ms,
            target_closes=target_closes,
            btc_returns=warmup_btc_rets,
            current_weights={sym: 0.0 for sym in config.symbols},
            target_weights={sym: 0.0 for sym in config.symbols},
        )
        new_close_ms = t_snap_ms + step_ms
        server_now_ms = new_close_ms + 15_000
        all_bars = {
            sym: [
                *warmup_bars[sym],
                CandleBar(
                    symbol=sym,
                    open_time_ms=t_snap_ms,
                    close_time_ms=new_close_ms,
                    open=target_closes[sym],
                    high=target_closes[sym] * 1.002,
                    low=target_closes[sym] * 0.998,
                    close=target_closes[sym],
                    volume=1_200.0,
                    turnover=target_closes[sym] * 1_200.0,
                ),
            ]
            for sym in config.symbols
        }

        store = SqliteStateStore(case_dir / "state.sqlite", case_dir / "forensic.jsonl")
        store.save_snapshot(snapshot)
        posted_orders: list[dict[str, object]] = []
        client = _make_mock_bybit_client(
            config=config,
            server_now_ms=server_now_ms,
            klines_by_sym=all_bars,
            specs_by_sym=specs,
            equity_str=equity_str,
            positions_list=[],
            posted_orders=posted_orders,
        )

        run_single_cycle(
            market_client=client,
            execution_client=client,
            store=store,
            config=config,
            confirm_demo_orders=True,
        )

        events = _read_forensic_events(case_dir / "forensic.jsonl")
        warnings = [evt for evt in events if evt.get("event") == "CAPITAL_QUANTIZATION_WARNING"]
        if expect_warning:
            assert len(warnings) == 1
            evt = warnings[0]
            assert Decimal(str(evt["btc_effective_min_notional_usdt"])) == exp_btc_min
            one_pct = Decimal(str(evt["one_pct_equity_usdt"]))
            assert one_pct == exp_one_pct
            assert one_pct < Decimal("2") * exp_btc_min
        else:
            assert warnings == []


# ---------------------------------------------------------------------------
# 5. portfolio_ann_vol Preservation on CYCLE_NOOP_CURRENT
# ---------------------------------------------------------------------------


def test_cycle_noop_current_preserves_nonzero_portfolio_ann_vol(tmp_path: Path) -> None:
    """Verify CYCLE_NOOP_CURRENT preserves exact shrunk covariance portfolio_ann_vol."""
    config = EngineConfig()
    step_ms = config.interval_ms
    t_snap_ms = 1_700_000_000_000
    server_now_ms = t_snap_ms + 5_000

    # Non-zero correlated returns produce non-diagonal covariance_state with step_count > 1.
    btc_rets = [0.006 * math.sin(idx / 5.0) + 0.001 for idx in range(60)]
    active_weights = {"BTCUSDT": 0.30, "ETHUSDT": -0.15, "SOLUSDT": 0.0}
    snapshot, warmup_bars = _build_warmed_snapshot_and_bars(
        config=config,
        t_snap_ms=t_snap_ms,
        target_closes={"BTCUSDT": 60_000.0, "ETHUSDT": 3_000.0, "SOLUSDT": 150.0},
        btc_returns=btc_rets,
        current_weights=active_weights,
        target_weights=active_weights,
    )
    cov_with_offdiag = CovarianceState(
        symbols=config.symbols,
        matrix=(
            (0.00025, 0.00012, 0.00008),
            (0.00012, 0.00035, 0.00010),
            (0.00008, 0.00010, 0.00045),
        ),
        step_count=20,
    )
    snapshot = EngineSnapshot(
        timestamp_ms=snapshot.timestamp_ms,
        volatility_states=snapshot.volatility_states,
        bocpd_states=snapshot.bocpd_states,
        kalman_states=snapshot.kalman_states,
        covariance_state=cov_with_offdiag,
        funding_ewmas=snapshot.funding_ewmas,
        current_weights=active_weights,
        target_weights=active_weights,
        sigma_w_sq=snapshot.sigma_w_sq,
        baseline_states=snapshot.baseline_states,
        baseline_weights=snapshot.baseline_weights,
    )

    # Append an unclosed bar after t_snap_ms so only bars up to t_snap_ms are closed.
    bars_with_unclosed: dict[str, list[CandleBar]] = {}
    for sym in config.symbols:
        last_closed = warmup_bars[sym][-1]
        unclosed_bar = CandleBar(
            symbol=sym,
            open_time_ms=t_snap_ms,
            close_time_ms=t_snap_ms + step_ms,
            open=last_closed.close,
            high=last_closed.close * 1.01,
            low=last_closed.close * 0.99,
            close=last_closed.close * 1.005,
            volume=500.0,
            turnover=last_closed.close * 500.0,
        )
        bars_with_unclosed[sym] = [*warmup_bars[sym], unclosed_bar]

    db_path = tmp_path / "noop.sqlite"
    forensic_path = tmp_path / "noop.jsonl"
    store = SqliteStateStore(db_path, forensic_path)
    store.save_snapshot(snapshot)

    posted_orders: list[dict[str, object]] = []
    client = _make_mock_bybit_client(
        config=config,
        server_now_ms=server_now_ms,
        klines_by_sym=bars_with_unclosed,
        specs_by_sym=_default_test_specs(),
        equity_str="30000",
        positions_list=[],
        posted_orders=posted_orders,
    )

    decision = run_single_cycle(
        market_client=client,
        execution_client=client,
        store=store,
        config=config,
        confirm_demo_orders=True,
    )

    variances_fallback = {
        sym: snapshot.volatility_states[sym].sigma ** 2 for sym in config.symbols
    }
    cov_ann = shrunk_annualized_covariance(snapshot.covariance_state, variances_fallback, config)
    w_vec = np.array([active_weights[sym] for sym in config.symbols], dtype=np.float64)
    expected_ann_vol = math.sqrt(float(w_vec @ cov_ann @ w_vec))

    assert decision.portfolio_ann_vol > 0.0
    assert decision.portfolio_ann_vol == pytest.approx(expected_ann_vol, rel=0.0, abs=1e-12)
    assert decision.final_weights == active_weights
    assert decision.gross_leverage == pytest.approx(0.45, rel=0.0, abs=1e-12)
    assert posted_orders == []

    events = _read_forensic_events(forensic_path)
    noop_events = [evt for evt in events if evt.get("event") == "CYCLE_NOOP_CURRENT"]
    assert len(noop_events) == 1
    assert noop_events[0]["portfolio_ann_vol"] == pytest.approx(
        expected_ann_vol, rel=0.0, abs=1e-12
    )
