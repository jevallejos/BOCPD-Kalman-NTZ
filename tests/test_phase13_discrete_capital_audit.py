"""Adversarial & invariant tests for Phase 1.3 discrete capital and DCA audit."""

import math
from dataclasses import replace
from datetime import UTC, datetime
from decimal import ROUND_DOWN, Decimal

import numpy as np
import pytest

from bocpd_kalman_ntz.app.discrete_capital_audit import (
    BYBIT_LIVE_INSTRUMENT_SPECS,
    CapitalSweepPoint,
    ScenarioAuditMetrics,
    compute_xirr,
    evaluate_phase13_verdict,
    simulate_continuous_control,
    simulate_discrete_engine,
    simulate_risk_free_baseline,
    simulate_spot_dca_ew_baseline,
)
from bocpd_kalman_ntz.app.phase05_ablation import precompute_ablation_inputs
from bocpd_kalman_ntz.domain import (
    CandleBar,
    EngineConfig,
    FundingRateRecord,
    NumericalInstabilityError,
    OrderSide,
)
from bocpd_kalman_ntz.engine.portfolio_ntz import compute_hard_stop_price
from bocpd_kalman_ntz.infra.bybit_v5_client import quantize_decimal

_MS_PER_YEAR = 365.0 * 86_400_000.0


def _make_flat_dataset(
    config: EngineConfig,
    *,
    num_bars: int = 860,
    start_dt: datetime | None = None,
    prices: dict[str, float] | None = None,
) -> tuple[
    dict[str, list[CandleBar]],
    dict[str, list[list[FundingRateRecord]]],
    dict[str, int],
]:
    t0_dt = start_dt or datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
    t0_ms = int(t0_dt.timestamp() * 1000)
    step_ms = config.interval_ms
    base_prices = prices or {"BTCUSDT": 60_000.0, "ETHUSDT": 3_000.0, "SOLUSDT": 150.0}

    bars: dict[str, list[CandleBar]] = {sym: [] for sym in config.symbols}
    funding: dict[str, list[list[FundingRateRecord]]] = {sym: [] for sym in config.symbols}
    intervals = {sym: config.default_funding_interval_minutes for sym in config.symbols}

    for idx in range(num_bars):
        open_ms = t0_ms + idx * step_ms
        close_ms = open_ms + step_ms
        for sym in config.symbols:
            p = base_prices[sym]
            bars[sym].append(
                CandleBar(
                    symbol=sym,
                    open_time_ms=open_ms,
                    close_time_ms=close_ms,
                    open=p,
                    high=p,
                    low=p,
                    close=p,
                    volume=100.0,
                    turnover=100.0 * p,
                )
            )
            funding[sym].append([])
    return bars, funding, intervals


def _make_trending_multi_month_dataset(
    config: EngineConfig,
    *,
    num_bars: int = 720,
    seed: int = 20261301,
    base_prices: dict[str, float] | None = None,
    include_funding: bool = True,
) -> tuple[
    dict[str, list[CandleBar]],
    dict[str, list[list[FundingRateRecord]]],
    dict[str, int],
]:
    rng = np.random.default_rng(seed)
    t0_ms = int(datetime(2024, 1, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    step_ms = config.interval_ms
    starts = base_prices or {"BTCUSDT": 45_000.0, "ETHUSDT": 2_500.0, "SOLUSDT": 100.0}
    vols = {"BTCUSDT": 0.011, "ETHUSDT": 0.015, "SOLUSDT": 0.019}

    bars: dict[str, list[CandleBar]] = {sym: [] for sym in config.symbols}
    funding: dict[str, list[list[FundingRateRecord]]] = {sym: [] for sym in config.symbols}
    intervals = {sym: config.default_funding_interval_minutes for sym in config.symbols}
    common = rng.normal(0.0, 1.0, size=num_bars)

    for sym_idx, sym in enumerate(config.symbols):
        price = starts[sym]
        sig = vols.get(sym, 0.015)
        for idx in range(num_bars):
            open_ms = t0_ms + idx * step_ms
            close_ms = open_ms + step_ms
            if idx < 180:
                drift = 0.0018
            elif idx < 360:
                drift = -0.0015 if sym_idx % 2 == 0 else 0.0008
            elif idx < 540:
                drift = 0.0016
            else:
                drift = -0.0010 if sym_idx == 1 else 0.0012

            shock = 0.6 * float(common[idx]) + 0.8 * float(rng.normal(0.0, 1.0))
            next_close = price * math.exp(drift + sig * shock)
            wick_hi = abs(float(rng.normal(0.003, 0.0015))) + 0.0005
            wick_lo = abs(float(rng.normal(0.003, 0.0015))) + 0.0005
            high_p = max(price, next_close) * (1.0 + wick_hi)
            low_p = min(price, next_close) * (1.0 - wick_lo)

            bars[sym].append(
                CandleBar(
                    symbol=sym,
                    open_time_ms=open_ms,
                    close_time_ms=close_ms,
                    open=price,
                    high=high_p,
                    low=low_p,
                    close=next_close,
                    volume=500.0,
                    turnover=500.0 * next_close,
                )
            )
            f_recs: list[FundingRateRecord] = []
            if include_funding and idx % 2 == 1:
                f_recs.append(
                    FundingRateRecord(
                        symbol=sym,
                        funding_time_ms=close_ms,
                        funding_rate=0.0001 if drift >= 0.0 else -0.00005,
                    )
                )
            funding[sym].append(f_recs)
            price = next_close

    return bars, funding, intervals


def _dummy_metrics(
    scenario_id: str,
    *,
    twr_sharpe: float,
    twr_max_drawdown: float,
    net_pnl_usdt: float,
) -> ScenarioAuditMetrics:
    return ScenarioAuditMetrics(
        scenario_id=scenario_id,
        description=scenario_id,
        symbols=("BTCUSDT", "ETHUSDT", "SOLUSDT"),
        discrete=True,
        initial_capital_usdt=2000.0,
        monthly_dca_usdt=100.0,
        oos_bars=1000,
        oos_years=1000.0 / 2190.0,
        num_dca_deposits=5,
        twr_total_return=0.20,
        twr_cagr=0.10,
        twr_sharpe=twr_sharpe,
        twr_sortino=twr_sharpe * 1.5,
        twr_max_drawdown=twr_max_drawdown,
        twr_ann_vol=0.10,
        twr_calmar=1.0,
        final_nav=1.20,
        mwr_xirr=0.10,
        total_contributed_usdt=2500.0,
        final_equity_usdt=2500.0 + net_pnl_usdt,
        net_pnl_usdt=net_pnl_usdt,
        total_fees_usdt=10.0,
        total_funding_usdt=2.0,
        orders_executed=10,
        rebalance_orders_executed=10,
        hard_stop_count=0,
        skipped_below_min_count=0,
        skipped_below_min_rate=0.0,
        ntz_hold_pct=85.0,
        friction_blocked_count=0,
        orders_executed_by_symbol={},
        skipped_below_min_by_symbol={},
        skipped_below_min_rate_by_symbol={},
    )


def test_twr_neutrality_under_monthly_dca_zero_return() -> None:
    """Injecting $100/mo into a 0%-return series yields zero TWR CAGR, Sharpe, DD, PnL, and XIRR."""
    cfg = EngineConfig(wf_warmup_bars=60)
    bars, funding, intervals = _make_flat_dataset(cfg, num_bars=900)
    pre = precompute_ablation_inputs(bars, funding, intervals, cfg)
    specs = {sym: BYBIT_LIVE_INSTRUMENT_SPECS[sym] for sym in cfg.symbols}

    disc_out = simulate_discrete_engine(
        scenario_id="ZERO_RET_DISCRETE",
        description="Flat zero-return discrete DCA check",
        aligned_bars=bars,
        aligned_funding=funding,
        config=cfg,
        precomputed=pre,
        specs=specs,
        initial_capital_usdt=2000.0,
        monthly_dca_usdt=100.0,
    )
    b1_zero = simulate_risk_free_baseline(
        scenario_id="ZERO_RF",
        aligned_bars=bars,
        config=cfg,
        initial_capital_usdt=2000.0,
        monthly_dca_usdt=100.0,
        annual_rate=0.0,
    )
    b2_zero = simulate_spot_dca_ew_baseline(
        scenario_id="ZERO_SPOT",
        aligned_bars=bars,
        config=cfg,
        initial_capital_usdt=2000.0,
        monthly_dca_usdt=100.0,
        spot_fee_rate=0.0,
    )

    for res in (disc_out.metrics, b1_zero.metrics, b2_zero.metrics):
        assert res.num_dca_deposits >= 4
        assert res.total_contributed_usdt == pytest.approx(2000.0 + 100.0 * res.num_dca_deposits)
        assert res.final_equity_usdt == pytest.approx(res.total_contributed_usdt, abs=1e-9)
        assert res.net_pnl_usdt == pytest.approx(0.0, abs=1e-9)
        assert res.twr_cagr == pytest.approx(0.0, abs=1e-12)
        assert res.twr_sharpe == pytest.approx(0.0, abs=1e-12)
        assert res.twr_sortino == pytest.approx(0.0, abs=1e-12)
        assert res.twr_max_drawdown == pytest.approx(0.0, abs=1e-12)
        assert res.twr_ann_vol == pytest.approx(0.0, abs=1e-12)
        assert res.mwr_xirr == pytest.approx(0.0, abs=1e-10)

    # Also verify S0_CONTINUOUS TWR invariance on a trending series with vs without DCA.
    trend_bars, trend_funding, trend_intervals = _make_trending_multi_month_dataset(cfg)
    trend_pre = precompute_ablation_inputs(trend_bars, trend_funding, trend_intervals, cfg)
    s0_nodca = simulate_continuous_control(
        aligned_bars=trend_bars,
        aligned_funding=trend_funding,
        config=cfg,
        precomputed=trend_pre,
        initial_capital_usdt=2000.0,
        monthly_dca_usdt=0.0,
    )
    s0_dca = simulate_continuous_control(
        aligned_bars=trend_bars,
        aligned_funding=trend_funding,
        config=cfg,
        precomputed=trend_pre,
        initial_capital_usdt=2000.0,
        monthly_dca_usdt=100.0,
    )
    assert s0_dca.metrics.num_dca_deposits >= 3
    assert s0_dca.metrics.twr_cagr == pytest.approx(s0_nodca.metrics.twr_cagr, abs=1e-12)
    assert s0_dca.metrics.twr_sharpe == pytest.approx(s0_nodca.metrics.twr_sharpe, abs=1e-12)
    assert s0_dca.metrics.twr_sortino == pytest.approx(s0_nodca.metrics.twr_sortino, abs=1e-12)
    assert s0_dca.metrics.twr_max_drawdown == pytest.approx(
        s0_nodca.metrics.twr_max_drawdown, abs=1e-12
    )
    assert s0_dca.metrics.twr_ann_vol == pytest.approx(s0_nodca.metrics.twr_ann_vol, abs=1e-12)


def test_xirr_accuracy_known_compounding_rates_and_validation() -> None:
    """XIRR recovers exact compounding rate on monthly cashflows and matches B1 4.5% baseline."""
    t0_ms = int(datetime(2022, 1, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    month_ms = int((365.0 / 12.0) * 86_400_000.0)
    t_end_ms = t0_ms + 36 * month_ms

    for true_rate in (0.10, -0.25, 0.045):
        flows: list[tuple[int, float]] = [(t0_ms, -2000.0)]
        for k in range(1, 36):
            flows.append((t0_ms + k * month_ms, -100.0))
        terminal_equity = sum(
            (-amt) * ((1.0 + true_rate) ** (float(t_end_ms - ts) / _MS_PER_YEAR))
            for ts, amt in flows
        )
        flows.append((t_end_ms, terminal_equity))
        solved = compute_xirr(flows)
        assert solved == pytest.approx(true_rate, abs=1e-9)

    cfg = EngineConfig(wf_warmup_bars=60)
    bars, _, _ = _make_flat_dataset(cfg, num_bars=860)
    b1 = simulate_risk_free_baseline(
        aligned_bars=bars,
        config=cfg,
        initial_capital_usdt=2000.0,
        monthly_dca_usdt=100.0,
        annual_rate=0.045,
    )
    assert b1.metrics.num_dca_deposits >= 4
    assert b1.metrics.twr_cagr == pytest.approx(0.045, abs=1e-9)
    assert b1.metrics.mwr_xirr == pytest.approx(0.045, abs=1e-9)
    assert b1.metrics.twr_sharpe == 0.0
    assert b1.metrics.twr_ann_vol == 0.0
    assert b1.metrics.net_pnl_usdt > 0.0

    # Wipeout returns -1.0; invalid cashflows raise NumericalInstabilityError.
    assert compute_xirr([(t0_ms, -2000.0), (t_end_ms, 0.0)]) == -1.0
    with pytest.raises(NumericalInstabilityError):
        compute_xirr([(t0_ms, -2000.0)])
    with pytest.raises(NumericalInstabilityError):
        compute_xirr([(t0_ms, -2000.0), (t0_ms, 2100.0)])
    with pytest.raises(NumericalInstabilityError):
        compute_xirr([(t0_ms, 100.0), (t_end_ms, 200.0)])


def test_discrete_quantization_blocks_subminimum_btc_orders() -> None:
    """With $100 equity on BTCUSDT (~$65k), min qty 0.001 ($65) blocks sub-minimum orders."""
    cfg = replace(EngineConfig(wf_warmup_bars=60), symbols=("BTCUSDT",))
    t0_ms = int(datetime(2024, 1, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    step_ms = cfg.interval_ms
    num_bars = 160

    bars_btc: list[CandleBar] = []
    funding_btc: list[list[FundingRateRecord]] = []
    price = 65_000.0
    for idx in range(num_bars):
        open_ms = t0_ms + idx * step_ms
        close_ms = open_ms + step_ms
        next_close = price * math.exp(0.0035 if idx >= 45 else 0.0005)
        bars_btc.append(
            CandleBar(
                symbol="BTCUSDT",
                open_time_ms=open_ms,
                close_time_ms=close_ms,
                open=price,
                high=max(price, next_close) * 1.001,
                low=min(price, next_close) * 0.999,
                close=next_close,
                volume=100.0,
                turnover=100.0 * next_close,
            )
        )
        funding_btc.append([])
        price = next_close

    aligned_bars = {"BTCUSDT": bars_btc}
    aligned_funding = {"BTCUSDT": funding_btc}
    intervals = {"BTCUSDT": cfg.default_funding_interval_minutes}
    pre = precompute_ablation_inputs(aligned_bars, aligned_funding, intervals, cfg)

    out = simulate_discrete_engine(
        scenario_id="TINY_BTC_100",
        description="Sub-minimum $100 BTCUSDT quantization test",
        aligned_bars=aligned_bars,
        aligned_funding=aligned_funding,
        config=cfg,
        precomputed=pre,
        specs={"BTCUSDT": BYBIT_LIVE_INSTRUMENT_SPECS["BTCUSDT"]},
        initial_capital_usdt=100.0,
        monthly_dca_usdt=0.0,
    )
    assert out.metrics.orders_executed == 0
    assert out.metrics.rebalance_orders_executed == 0
    assert out.metrics.skipped_below_min_count > 0
    assert out.metrics.skipped_below_min_rate == pytest.approx(1.0)
    assert out.metrics.skipped_below_min_by_symbol["BTCUSDT"] == out.metrics.skipped_below_min_count
    assert out.metrics.total_fees_usdt == 0.0
    assert out.metrics.final_equity_usdt == pytest.approx(100.0)


def test_asymptotic_parity_large_equity_matches_continuous_control() -> None:
    """At $10M initial equity without DCA, discrete execution converges tightly to S0_CONTINUOUS."""
    cfg = EngineConfig(wf_warmup_bars=60)
    bars, funding, intervals = _make_trending_multi_month_dataset(cfg, num_bars=320, seed=9942)
    pre = precompute_ablation_inputs(bars, funding, intervals, cfg)
    specs = {sym: BYBIT_LIVE_INSTRUMENT_SPECS[sym] for sym in cfg.symbols}

    s0 = simulate_continuous_control(
        aligned_bars=bars,
        aligned_funding=funding,
        config=cfg,
        precomputed=pre,
        initial_capital_usdt=10_000_000.0,
        monthly_dca_usdt=0.0,
    )
    disc_10m = simulate_discrete_engine(
        scenario_id="DISC_10M",
        description="$10M asymptotic discrete parity",
        aligned_bars=bars,
        aligned_funding=funding,
        config=cfg,
        precomputed=pre,
        specs=specs,
        initial_capital_usdt=10_000_000.0,
        monthly_dca_usdt=0.0,
    )

    assert disc_10m.metrics.orders_executed > 0
    assert disc_10m.metrics.skipped_below_min_count == 0
    assert disc_10m.metrics.skipped_below_min_rate == 0.0
    assert disc_10m.metrics.final_nav == pytest.approx(s0.metrics.final_nav, abs=2e-3)
    assert disc_10m.metrics.twr_cagr == pytest.approx(s0.metrics.twr_cagr, abs=3e-3)
    assert disc_10m.metrics.twr_max_drawdown == pytest.approx(
        s0.metrics.twr_max_drawdown, abs=2e-3
    )
    assert disc_10m.metrics.twr_sharpe == pytest.approx(s0.metrics.twr_sharpe, abs=3e-2)


def test_verdict_evaluator_all_branches_and_sweep_breakeven() -> None:
    """All verdict branches (GO_3PAIRS, GO_ETH_SOL_ONLY, NO_GO_UNDERCAPITALIZED) resolve exactly."""
    s0 = _dummy_metrics("S0", twr_sharpe=1.13, twr_max_drawdown=0.08, net_pnl_usdt=1400.0)
    b1 = _dummy_metrics("B1", twr_sharpe=0.0, twr_max_drawdown=0.0, net_pnl_usdt=800.0)

    # Branch 1: GO_3PAIRS (S1 satisfies all 4 gates: SR>=0.75, SR>=0.70*1.13=0.791, DD<=0.15, >B1)
    s1_pass = _dummy_metrics("S1", twr_sharpe=0.92, twr_max_drawdown=0.09, net_pnl_usdt=1150.0)
    s3_any = _dummy_metrics("S3", twr_sharpe=0.95, twr_max_drawdown=0.09, net_pnl_usdt=1200.0)
    verdict_1, crit_1 = evaluate_phase13_verdict(s0, s1_pass, s3_any, b1)
    assert verdict_1 == "GO_3PAIRS"
    assert crit_1["s1_passes"] is True

    # Branch 2: GO_ETH_SOL_ONLY (S1 fails Sharpe, S3 passes all 4 gates AND beats S1 on SR & PnL)
    s1_fail = _dummy_metrics("S1", twr_sharpe=0.65, twr_max_drawdown=0.10, net_pnl_usdt=850.0)
    s3_pass = _dummy_metrics("S3", twr_sharpe=0.88, twr_max_drawdown=0.11, net_pnl_usdt=1050.0)
    verdict_2, crit_2 = evaluate_phase13_verdict(s0, s1_fail, s3_pass, b1)
    assert verdict_2 == "GO_ETH_SOL_ONLY"
    assert crit_2["s1_passes"] is False
    assert crit_2["s3_passes"] is True
    assert crit_2["s3_beats_s1"] is True

    # Branch 3a: NO_GO_UNDERCAPITALIZED when S3 passes 4 gates but fails to beat S1 in PnL
    s1_higher_pnl = _dummy_metrics(
        "S1", twr_sharpe=0.70, twr_max_drawdown=0.10, net_pnl_usdt=1100.0
    )
    verdict_3a, crit_3a = evaluate_phase13_verdict(s0, s1_higher_pnl, s3_pass, b1)
    assert verdict_3a == "NO_GO_UNDERCAPITALIZED"
    assert crit_3a["s3_beats_s1"] is False

    # Branch 3b: NO_GO_UNDERCAPITALIZED with capital sweep break-even ($4,000 DCA, None NoDCA)
    s3_fail = _dummy_metrics("S3", twr_sharpe=0.60, twr_max_drawdown=0.16, net_pnl_usdt=500.0)
    sweep_dca = [
        CapitalSweepPoint(
            initial_capital_usdt=2000.0,
            monthly_dca_usdt=100.0,
            metrics=s1_fail,
            b1_net_pnl_usdt=800.0,
            passes_viability=False,
            checks={},
        ),
        CapitalSweepPoint(
            initial_capital_usdt=4000.0,
            monthly_dca_usdt=100.0,
            metrics=s1_pass,
            b1_net_pnl_usdt=1050.0,
            passes_viability=True,
            checks={},
        ),
        CapitalSweepPoint(
            initial_capital_usdt=6000.0,
            monthly_dca_usdt=100.0,
            metrics=s1_pass,
            b1_net_pnl_usdt=1300.0,
            passes_viability=True,
            checks={},
        ),
    ]
    sweep_nodca = [
        CapitalSweepPoint(
            initial_capital_usdt=cap,
            monthly_dca_usdt=0.0,
            metrics=s1_fail,
            b1_net_pnl_usdt=cap * 0.2,
            passes_viability=False,
            checks={},
        )
        for cap in (2000.0, 4000.0, 6000.0)
    ]
    verdict_3b, crit_3b = evaluate_phase13_verdict(
        s0, s1_fail, s3_fail, b1, sweep_dca100=sweep_dca, sweep_nodca=sweep_nodca
    )
    assert verdict_3b == "NO_GO_UNDERCAPITALIZED"
    assert crit_3b["min_viable_capital_dca100_usdt"] == 4000.0
    assert crit_3b["min_viable_capital_nodca_usdt"] is None


def test_discrete_intrabar_hard_stop_tick_quantization_and_funding_exclusion() -> None:
    """Discrete intrabar hard stop exits at quantized tick price and skips close-bar funding."""
    cfg = replace(EngineConfig(wf_warmup_bars=60), symbols=("BTCUSDT",))
    t0_ms = int(datetime(2024, 1, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    step_ms = cfg.interval_ms
    num_bars = 65

    bars_btc: list[CandleBar] = []
    funding_btc: list[list[FundingRateRecord]] = []
    price = 50_000.0
    for idx in range(num_bars):
        open_ms = t0_ms + idx * step_ms
        close_ms = open_ms + step_ms
        if idx < 60:
            next_close = price * (1.003 if idx >= 45 else 1.0005)
            high_p = max(price, next_close) * 1.002
            low_p = min(price, next_close) * 0.998
        elif idx == 60:
            next_close = price * 1.004
            high_p = next_close * 1.001
            low_p = price * 0.999
        elif idx == 61:
            # Crash intrabar below the 4.5*sigma hard stop while keeping open high enough.
            next_close = price * 0.92
            high_p = price * 1.001
            low_p = price * 0.85
        else:
            next_close = price
            high_p = price * 1.001
            low_p = price * 0.999

        bars_btc.append(
            CandleBar(
                symbol="BTCUSDT",
                open_time_ms=open_ms,
                close_time_ms=close_ms,
                open=price,
                high=high_p,
                low=low_p,
                close=next_close,
                volume=500.0,
                turnover=500.0 * next_close,
            )
        )
        # Massive funding at bar 61 close_time_ms that MUST be skipped when stopped intrabar.
        recs = (
            [FundingRateRecord(symbol="BTCUSDT", funding_time_ms=close_ms, funding_rate=0.50)]
            if idx == 61
            else []
        )
        funding_btc.append(recs)
        price = next_close

    aligned_bars = {"BTCUSDT": bars_btc}
    aligned_funding = {"BTCUSDT": funding_btc}
    intervals = {"BTCUSDT": cfg.default_funding_interval_minutes}
    pre = precompute_ablation_inputs(aligned_bars, aligned_funding, intervals, cfg)
    specs = {"BTCUSDT": BYBIT_LIVE_INSTRUMENT_SPECS["BTCUSDT"]}

    out = simulate_discrete_engine(
        scenario_id="STOPOUT_TICK_TEST",
        description="Verify quantized tick stop-out and funding exclusion",
        aligned_bars=aligned_bars,
        aligned_funding=aligned_funding,
        config=cfg,
        precomputed=pre,
        specs=specs,
        initial_capital_usdt=100_000.0,
        monthly_dca_usdt=0.0,
    )

    assert out.metrics.hard_stop_count >= 1
    assert out.metrics.total_funding_usdt == pytest.approx(0.0, abs=1e-9)

    # Cross-check exact tick-quantized stop-out price math on bar 60 -> 61.
    raw_stop = compute_hard_stop_price(
        bars_btc[60].close,
        pre.vol_steps[60]["BTCUSDT"].sigma_prev,
        1.0,
        cfg,
    )
    assert raw_stop is not None
    q_stop = quantize_decimal(
        Decimal(str(raw_stop)),
        specs["BTCUSDT"].tick_size,
        ROUND_DOWN,
    )
    assert (q_stop % Decimal("0.1")) == Decimal("0")
    assert OrderSide.BUY.value == "Buy"
