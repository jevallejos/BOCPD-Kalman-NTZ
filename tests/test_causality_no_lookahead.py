"""Causality and zero look-ahead verification across full math and engine pipeline."""

import math
from dataclasses import dataclass

import numpy as np

from bocpd_kalman_ntz.domain import (
    CandleBar,
    EngineConfig,
    FundingRateRecord,
    PortfolioDecision,
)
from bocpd_kalman_ntz.engine import (
    compute_baseline_weights,
    compute_portfolio_decision,
    initial_baseline_state,
    initial_covariance_state,
    update_baseline_asset,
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


@dataclass(frozen=True, slots=True)
class BarOutput:
    """Captured per-bar outputs across math, portfolio decision, and baseline shadow."""

    sigma_prev: dict[str, float]
    sigma_curr: dict[str, float]
    z_score: dict[str, float]
    p_cp: dict[str, float]
    x_hat: dict[str, float]
    v_hat: dict[str, float]
    p22: dict[str, float]
    decision: PortfolioDecision
    baseline_weights: dict[str, float]


def _build_synthetic_dataset(
    config: EngineConfig,
    n_bars: int = 200,
) -> tuple[dict[str, list[CandleBar]], dict[str, dict[int, FundingRateRecord]]]:
    rng = np.random.default_rng(12345)
    t0_ms = 1_700_000_000_000
    base_prices = {"BTCUSDT": 35_000.0, "ETHUSDT": 2_000.0, "SOLUSDT": 60.0}
    drifts = {"BTCUSDT": 0.0012, "ETHUSDT": -0.0005, "SOLUSDT": 0.0018}
    vols = {"BTCUSDT": 0.012, "ETHUSDT": 0.016, "SOLUSDT": 0.024}

    bars: dict[str, list[CandleBar]] = {sym: [] for sym in config.symbols}
    fundings: dict[str, dict[int, FundingRateRecord]] = {sym: {} for sym in config.symbols}

    for sym in config.symbols:
        prev_close = base_prices[sym]
        for idx in range(n_bars):
            open_ms = t0_ms + idx * config.interval_ms
            close_ms = open_ms + config.interval_ms
            regime_mult = 2.2 if 70 <= idx < 110 else 1.0
            drift_mult = -1.5 if 120 <= idx < 160 else 1.0
            ret = drift_mult * drifts[sym] + float(rng.normal(0.0, vols[sym] * regime_mult))
            close_p = prev_close * math.exp(ret)
            spread_hi = abs(float(rng.normal(0.004, 0.002))) + 0.001
            spread_lo = abs(float(rng.normal(0.004, 0.002))) + 0.001
            high_p = max(prev_close, close_p) * (1.0 + spread_hi)
            low_p = min(prev_close, close_p) * max(0.5, 1.0 - spread_lo)
            bars[sym].append(
                CandleBar(
                    symbol=sym,
                    open_time_ms=open_ms,
                    close_time_ms=close_ms,
                    open=prev_close,
                    high=high_p,
                    low=low_p,
                    close=close_p,
                    volume=1_000.0 + idx,
                    turnover=close_p * (1_000.0 + idx),
                )
            )
            prev_close = close_p

            # Settled every 8H (every 2 bars of 4H).
            if idx % 2 == 0:
                f_rate = float(0.0001 + 0.00015 * math.sin(idx / 11.0))
                fundings[sym][close_ms] = FundingRateRecord(
                    symbol=sym,
                    funding_time_ms=close_ms,
                    funding_rate=f_rate,
                )

    return bars, fundings


def _run_causal_pipeline(
    bars: dict[str, list[CandleBar]],
    fundings: dict[str, dict[int, FundingRateRecord]],
    config: EngineConfig,
) -> list[BarOutput]:
    n_bars = len(bars[config.symbols[0]])
    vol_states = {sym: initial_volatility_state(config) for sym in config.symbols}
    bocpd_states = {sym: initial_bocpd_state(config) for sym in config.symbols}
    kalman_states = {
        sym: initial_kalman_state(bars[sym][0].close, config) for sym in config.symbols
    }
    cov_state = initial_covariance_state(config)
    funding_bars = {sym: 0.0 for sym in config.symbols}
    prev_weights = {sym: 0.0 for sym in config.symbols}
    prev_target_weights = {sym: 0.0 for sym in config.symbols}
    prev_sigma_w_sq = {sym: config.sigma_w_sq_init for sym in config.symbols}
    baseline_states = {sym: initial_baseline_state(sym) for sym in config.symbols}

    outputs: list[BarOutput] = []

    for idx in range(n_bars):
        close_time_ms = bars[config.symbols[0]][idx].close_time_ms
        close_prices: dict[str, float] = {}
        vol_steps = {}
        winsorized_returns: dict[str, float] = {}

        for sym in config.symbols:
            bar = bars[sym][idx]
            close_prices[sym] = bar.close
            v_step = update_volatility(vol_states[sym], bar.close, config)
            vol_steps[sym] = v_step
            vol_states[sym] = v_step.state
            winsorized_returns[sym] = v_step.winsorized_return

            bocpd_states[sym] = update_bocpd(bocpd_states[sym], v_step.z_score, config)
            kalman_states[sym] = update_kalman_trend(
                kalman_states[sym],
                bar.close,
                v_step.sigma_prev,
                bocpd_states[sym].p_cp,
                config,
            )

            settled = fundings[sym].get(close_time_ms)
            new_rate = settled.funding_rate if settled is not None else None
            funding_bars[sym] = update_funding_ewma(
                funding_bars[sym],
                new_rate,
                config.default_funding_interval_minutes,
                config,
            )

            baseline_states[sym] = update_baseline_asset(
                baseline_states[sym],
                bar.high,
                bar.low,
                bar.close,
                config,
            )

        cov_state = update_covariance(cov_state, winsorized_returns, config)
        decision, prev_sigma_w_sq = compute_portfolio_decision(
            close_time_ms=close_time_ms,
            close_prices=close_prices,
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
        baseline_weights = compute_baseline_weights(baseline_states, vol_steps, cov_state, config)

        prev_weights = dict(decision.final_weights)
        prev_target_weights = dict(decision.target_weights)

        outputs.append(
            BarOutput(
                sigma_prev={sym: vol_steps[sym].sigma_prev for sym in config.symbols},
                sigma_curr={sym: vol_steps[sym].sigma_curr for sym in config.symbols},
                z_score={sym: vol_steps[sym].z_score for sym in config.symbols},
                p_cp={sym: bocpd_states[sym].p_cp for sym in config.symbols},
                x_hat={sym: kalman_states[sym].x_hat for sym in config.symbols},
                v_hat={sym: kalman_states[sym].v_hat for sym in config.symbols},
                p22={sym: kalman_states[sym].p22 for sym in config.symbols},
                decision=decision,
                baseline_weights=baseline_weights,
            )
        )

    return outputs


def _corrupt_future_bars(
    bars: dict[str, list[CandleBar]],
    fundings: dict[str, dict[int, FundingRateRecord]],
    cutoff: int,
    config: EngineConfig,
) -> tuple[dict[str, list[CandleBar]], dict[str, dict[int, FundingRateRecord]]]:
    corrupted_bars: dict[str, list[CandleBar]] = {}
    corrupted_fundings: dict[str, dict[int, FundingRateRecord]] = {}
    cutoff_close_ms = bars[config.symbols[0]][cutoff].close_time_ms

    for sym_idx, sym in enumerate(config.symbols):
        sym_list: list[CandleBar] = []
        for idx, bar in enumerate(bars[sym]):
            if idx <= cutoff:
                sym_list.append(bar)
            else:
                mult = 10.0 if (idx + sym_idx) % 2 == 0 else 0.01
                bad_close = bar.close * mult
                sym_list.append(
                    CandleBar(
                        symbol=bar.symbol,
                        open_time_ms=bar.open_time_ms,
                        close_time_ms=bar.close_time_ms,
                        open=bar.open * mult,
                        high=bad_close * 1.5,
                        low=bad_close * 0.5,
                        close=bad_close,
                        volume=bar.volume * 50.0,
                        turnover=bar.turnover * 50.0,
                    )
                )
        corrupted_bars[sym] = sym_list

        sym_fundings: dict[int, FundingRateRecord] = {}
        for ts_ms, rec in fundings[sym].items():
            if ts_ms <= cutoff_close_ms:
                sym_fundings[ts_ms] = rec
            else:
                sym_fundings[ts_ms] = FundingRateRecord(
                    symbol=rec.symbol,
                    funding_time_ms=rec.funding_time_ms,
                    funding_rate=-0.5 if rec.funding_rate >= 0.0 else 0.5,
                )
        corrupted_fundings[sym] = sym_fundings

    return corrupted_bars, corrupted_fundings


def test_full_pipeline_zero_lookahead_under_future_corruption() -> None:
    """Assert exact prefix bitwise equality across 200 bars under severe future corruption."""
    config = EngineConfig()
    bars, fundings = _build_synthetic_dataset(config, n_bars=200)
    baseline_outputs = _run_causal_pipeline(bars, fundings, config)

    for cutoff in (35, 95, 160):
        bad_bars, bad_fundings = _corrupt_future_bars(bars, fundings, cutoff, config)
        corrupted_outputs = _run_causal_pipeline(bad_bars, bad_fundings, config)

        for bar_idx in range(cutoff + 1):
            ref = baseline_outputs[bar_idx]
            got = corrupted_outputs[bar_idx]

            assert got.sigma_prev == ref.sigma_prev
            assert got.sigma_curr == ref.sigma_curr
            assert got.z_score == ref.z_score
            assert got.p_cp == ref.p_cp
            assert got.x_hat == ref.x_hat
            assert got.v_hat == ref.v_hat
            assert got.p22 == ref.p22
            assert got.decision.target_weights == ref.decision.target_weights
            assert got.decision.final_weights == ref.decision.final_weights
            assert got.decision.ntz_deltas == ref.decision.ntz_deltas
            assert got.decision.actions == ref.decision.actions
            assert got.decision.hard_stop_prices == ref.decision.hard_stop_prices
            assert got.decision.portfolio_ann_vol == ref.decision.portfolio_ann_vol
            assert got.decision.gross_leverage == ref.decision.gross_leverage
            assert got.baseline_weights == ref.baseline_weights


def test_z_score_uses_prior_sigma_not_current_sigma() -> None:
    """Explicitly assert z_t == r_t / sigma_{t-1} and z_t != r_t / sigma_t when r_t != 0."""
    config = EngineConfig()
    state = update_volatility(initial_volatility_state(config), 100.0, config).state
    sigma_prev = state.sigma

    step = update_volatility(state, 108.0, config)
    assert step.log_return != 0.0
    assert step.sigma_prev == sigma_prev
    assert step.sigma_curr != step.sigma_prev
    assert step.z_score == step.log_return / step.sigma_prev
    assert step.z_score != step.log_return / step.sigma_curr
