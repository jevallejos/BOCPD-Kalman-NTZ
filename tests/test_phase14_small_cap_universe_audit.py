"""Adversarial & invariant offline tests for Phase 1.4 small-cap & altcoin universe audit."""

import json
import math
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from bocpd_kalman_ntz.app.discrete_capital_audit import (
    BYBIT_LIVE_INSTRUMENT_SPECS,
    ScenarioAuditMetrics,
    simulate_continuous_control,
    simulate_discrete_engine,
)
from bocpd_kalman_ntz.app.phase05_ablation import precompute_ablation_inputs
from bocpd_kalman_ntz.app.small_cap_universe_audit import (
    CANDIDATE_POOL,
    FrictionCellDiagnostics,
    audit_candidates_and_resolve_universes,
    compute_symbol_microstructure,
    evaluate_phase14_cell_verdict,
    holm_bonferroni_adjust,
    run_phase14_small_cap_audit,
    sync_alt_universe_cache,
    write_phase14_report_json,
)
from bocpd_kalman_ntz.domain import (
    CandleBar,
    EngineConfig,
    FundingRateRecord,
    InstrumentSpec,
    NumericalInstabilityError,
    RiskGateViolationError,
)


def _sample_specs() -> dict[str, InstrumentSpec]:
    specs = dict(BYBIT_LIVE_INSTRUMENT_SPECS)
    specs.update(
        {
            "XRPUSDT": InstrumentSpec(
                symbol="XRPUSDT",
                tick_size=Decimal("0.0001"),
                qty_step=Decimal("0.1"),
                min_order_qty=Decimal("0.1"),
                max_order_qty=Decimal("1000000.0"),
                min_notional_value=Decimal("5"),
                funding_interval_minutes=480,
            ),
            "LINKUSDT": InstrumentSpec(
                symbol="LINKUSDT",
                tick_size=Decimal("0.001"),
                qty_step=Decimal("0.1"),
                min_order_qty=Decimal("0.1"),
                max_order_qty=Decimal("100000.0"),
                min_notional_value=Decimal("5"),
                funding_interval_minutes=480,
            ),
            "LTCUSDT": InstrumentSpec(
                symbol="LTCUSDT",
                tick_size=Decimal("0.01"),
                qty_step=Decimal("0.1"),
                min_order_qty=Decimal("0.1"),
                max_order_qty=Decimal("50000.0"),
                min_notional_value=Decimal("5"),
                funding_interval_minutes=480,
            ),
            "ADAUSDT": InstrumentSpec(
                symbol="ADAUSDT",
                tick_size=Decimal("0.0001"),
                qty_step=Decimal("1"),
                min_order_qty=Decimal("1"),
                max_order_qty=Decimal("2000000"),
                min_notional_value=Decimal("5"),
                funding_interval_minutes=480,
            ),
            "DOGEUSDT": InstrumentSpec(
                symbol="DOGEUSDT",
                tick_size=Decimal("0.00001"),
                qty_step=Decimal("1"),
                min_order_qty=Decimal("1"),
                max_order_qty=Decimal("5000000"),
                min_notional_value=Decimal("5"),
                funding_interval_minutes=480,
            ),
            "AVAXUSDT": InstrumentSpec(
                symbol="AVAXUSDT",
                tick_size=Decimal("0.001"),
                qty_step=Decimal("0.1"),
                min_order_qty=Decimal("0.1"),
                max_order_qty=Decimal("100000.0"),
                min_notional_value=Decimal("5"),
                funding_interval_minutes=480,
            ),
        }
    )
    return specs


def _make_synthetic_pool(
    config: EngineConfig,
    *,
    symbols: tuple[str, ...] = CANDIDATE_POOL,
    num_bars: int = 320,
    seed: int = 20261401,
) -> tuple[
    dict[str, list[CandleBar]],
    dict[str, list[FundingRateRecord]],
    dict[str, InstrumentSpec],
]:
    rng = np.random.default_rng(seed)
    t0_ms = int(datetime(2024, 1, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    step_ms = config.interval_ms
    starts = {
        "BTCUSDT": 50_000.0,
        "ETHUSDT": 1_800.0,
        "SOLUSDT": 70.0,
        "XRPUSDT": 0.85,
        "LINKUSDT": 8.5,
        "LTCUSDT": 40.0,
        "ADAUSDT": 0.14,
        "DOGEUSDT": 0.06,
        "AVAXUSDT": 6.5,
    }
    specs = _sample_specs()
    klines: dict[str, list[CandleBar]] = {}
    funding: dict[str, list[FundingRateRecord]] = {}
    common = rng.normal(0.0, 1.0, size=num_bars)

    for s_idx, sym in enumerate(symbols):
        p = starts.get(sym, 10.0)
        sig = 0.012 if sym == "BTCUSDT" else (0.015 if sym == "ETHUSDT" else 0.019)
        bars_sym: list[CandleBar] = []
        fund_sym: list[FundingRateRecord] = []
        for idx in range(num_bars):
            open_ms = t0_ms + idx * step_ms
            close_ms = open_ms + step_ms
            drift = 0.0022 if (idx // 60 + s_idx) % 2 == 0 else -0.0014
            shock = 0.55 * float(common[idx]) + 0.85 * float(rng.normal(0.0, 1.0))
            next_p = p * math.exp(drift + sig * shock)
            bars_sym.append(
                CandleBar(
                    symbol=sym,
                    open_time_ms=open_ms,
                    close_time_ms=close_ms,
                    open=p,
                    high=max(p, next_p) * 1.004,
                    low=min(p, next_p) * 0.996,
                    close=next_p,
                    volume=1_000.0,
                    turnover=1_000.0 * next_p,
                )
            )
            if idx % 2 == 1:
                fund_sym.append(
                    FundingRateRecord(
                        symbol=sym,
                        funding_time_ms=close_ms,
                        funding_rate=0.0001 if drift > 0.0 else -0.00005,
                    )
                )
            p = next_p
        klines[sym] = bars_sym
        funding[sym] = fund_sym
    return klines, funding, {s: specs[s] for s in symbols}


def _dummy_metrics(
    sid: str,
    *,
    sharpe: float,
    max_dd: float,
    net_pnl: float,
    skip_rate: float,
) -> ScenarioAuditMetrics:
    return ScenarioAuditMetrics(
        scenario_id=sid,
        description=sid,
        symbols=("SOLUSDT", "XRPUSDT", "LINKUSDT"),
        discrete=True,
        initial_capital_usdt=500.0,
        monthly_dca_usdt=0.0,
        oos_bars=1000,
        oos_years=1000.0 / 2190.0,
        num_dca_deposits=0,
        twr_total_return=0.20,
        twr_cagr=0.10,
        twr_sharpe=sharpe,
        twr_sortino=sharpe * 1.4,
        twr_max_drawdown=max_dd,
        twr_ann_vol=0.08,
        twr_calmar=1.0,
        final_nav=1.20,
        mwr_xirr=0.10,
        total_contributed_usdt=500.0,
        final_equity_usdt=500.0 + net_pnl,
        net_pnl_usdt=net_pnl,
        total_fees_usdt=8.0,
        total_funding_usdt=1.0,
        orders_executed=40,
        rebalance_orders_executed=39,
        hard_stop_count=1,
        skipped_below_min_count=round(skip_rate * 50.0),
        skipped_below_min_rate=skip_rate,
        ntz_hold_pct=86.0,
        friction_blocked_count=0,
        orders_executed_by_symbol={},
        skipped_below_min_by_symbol={},
        skipped_below_min_rate_by_symbol={},
        mean_gross_leverage=0.45,
    )


def _dummy_diag(
    profile: str,
    *,
    sharpe: float,
    cont_sharpe: float,
    max_dd: float,
    net_pnl: float,
    b1_pnl: float,
    skip_rate: float,
) -> FrictionCellDiagnostics:
    retention = sharpe / cont_sharpe if cont_sharpe > 0.0 else 0.0
    checks = {
        "sharpe_ge_0_85": sharpe >= 0.85,
        "beats_b1_pnl": net_pnl > b1_pnl,
        "max_dd_le_0_15": max_dd <= 0.15,
        "skip_rate_le_0_35": skip_rate <= 0.35,
        "retention_ge_0_75": retention >= 0.75,
    }
    return FrictionCellDiagnostics(
        universe_id="U1_FLOOR5_3P",
        symbols=("SOLUSDT", "XRPUSDT", "LINKUSDT"),
        initial_capital_usdt=500.0,
        dca_regime="NODCA",
        monthly_dca_usdt=0.0,
        friction_profile="base" if profile == "base" else "alt_stress",
        slippage_multiplier=1.0 if profile == "base" else 2.5,
        effective_cost_bps_per_side=8.0 if profile == "base" else 11.75,
        metrics=_dummy_metrics(
            f"TEST_{profile}",
            sharpe=sharpe,
            max_dd=max_dd,
            net_pnl=net_pnl,
            skip_rate=skip_rate,
        ),
        continuous_twr_sharpe=cont_sharpe,
        continuous_twr_cagr=0.11,
        continuous_twr_max_drawdown=0.07,
        b1_net_pnl_usdt=b1_pnl,
        b2_net_pnl_usdt=50.0,
        b2_twr_sharpe=0.25,
        b2_twr_cagr=0.01,
        b2_twr_max_drawdown=0.60,
        b2_mwr_xirr=0.02,
        excess_pnl_vs_b1_usdt=net_pnl - b1_pnl,
        hold_ntz_rate=0.86,
        avg_pairwise_corr=0.62,
        sharpe_retention_ratio=retention,
        checks=checks,
    )


def test_microstructure_n_min_alpha_and_rho_exact_for_majors_and_floor5_alts() -> None:
    """Exact N_min, alpha_i, and rho_i math for BTC, ETH, SOL, and $5-floor altcoins."""
    specs = _sample_specs()

    # BTCUSDT @ $50,000: 0.001 * 50,000 = $50 > $5 min_notional
    n_btc, a_btc, r_btc = compute_symbol_microstructure(
        specs["BTCUSDT"], 50_000.0, capitals=(250.0, 500.0, 1000.0), delta_max=0.15
    )
    assert n_btc == Decimal("50.000")
    assert a_btc["250"] == pytest.approx(0.20, abs=1e-12)
    assert a_btc["500"] == pytest.approx(0.10, abs=1e-12)
    assert a_btc["1000"] == pytest.approx(0.05, abs=1e-12)
    assert r_btc["250"] == pytest.approx(0.20 / 0.15, abs=1e-12)
    assert r_btc["500"] == pytest.approx(0.10 / 0.15, abs=1e-12)

    # ETHUSDT @ $1,600: 0.01 * 1,600 = $16 > $5 min_notional
    n_eth, a_eth, r_eth = compute_symbol_microstructure(
        specs["ETHUSDT"], 1_600.0, capitals=(250.0, 500.0, 1000.0), delta_max=0.15
    )
    assert n_eth == Decimal("16.00")
    assert a_eth["250"] == pytest.approx(16.0 / 250.0, abs=1e-12)
    assert a_eth["500"] == pytest.approx(16.0 / 500.0, abs=1e-12)
    assert r_eth["250"] == pytest.approx((16.0 / 250.0) / 0.15, abs=1e-12)

    # SOLUSDT @ $65: 0.1 * 65 = $6.5 > $5 min_notional
    n_sol, a_sol, r_sol = compute_symbol_microstructure(
        specs["SOLUSDT"], 65.0, capitals=(250.0, 500.0, 1000.0), delta_max=0.15
    )
    assert n_sol == Decimal("6.5")
    assert a_sol["500"] == pytest.approx(6.5 / 500.0, abs=1e-12)
    assert r_sol["1000"] == pytest.approx((6.5 / 1000.0) / 0.15, abs=1e-12)

    # Floor-$5 alts (XRPUSDT @ $0.85 -> 0.1*0.85=$0.085 < $5 -> N_min=$5; LINKUSDT @ $8.40)
    for alt_sym, alt_p in (
        ("XRPUSDT", 0.85),
        ("LINKUSDT", 8.40),
        ("LTCUSDT", 40.0),
        ("ADAUSDT", 0.14),
    ):
        n_alt, a_alt, r_alt = compute_symbol_microstructure(
            specs[alt_sym], alt_p, capitals=(250.0, 500.0, 1000.0), delta_max=0.15
        )
        assert n_alt == Decimal("5")
        assert a_alt["250"] == pytest.approx(0.02, abs=1e-12)
        assert a_alt["500"] == pytest.approx(0.01, abs=1e-12)
        assert a_alt["1000"] == pytest.approx(0.005, abs=1e-12)
        assert r_alt["250"] == pytest.approx(0.02 / 0.15, abs=1e-12)

    # Edge case: min_order_qty > qty_step dominates N_min
    large_min_qty_spec = replace(specs["XRPUSDT"], min_order_qty=Decimal("20.0"))
    n_big, _, _ = compute_symbol_microstructure(large_min_qty_spec, 0.85, capitals=(500.0,))
    assert n_big == Decimal("17.000")

    with pytest.raises(RiskGateViolationError):
        compute_symbol_microstructure(specs["BTCUSDT"], -10.0)


def test_holm_bonferroni_adjust_manual_five_values_monotonicity_and_bounds() -> None:
    """Manual 5-hypothesis Holm-Bonferroni parity, monotonicity, [0, 1] cap, and validation."""
    raw = [0.04, 0.008, 0.03, 0.20, 0.012]
    # Sorted: 0.008 (x5=0.040), 0.012 (x4=0.048), 0.030 (x3=0.090), 0.040 (x2=0.080->max=0.090),
    # 0.200 (x1=0.200). Mapped back to input order:
    expected = (0.090, 0.040, 0.090, 0.200, 0.048)
    adj = holm_bonferroni_adjust(raw, m_total=5)
    assert len(adj) == 5
    for got, exp in zip(adj, expected, strict=True):
        assert got == pytest.approx(exp, abs=1e-12)

    # Order monotonicity & cap at 1.0 when raw p-values exceed 1/M.
    raw_large = [0.45, 0.15, 0.30, 0.80, 0.05]
    adj_large = holm_bonferroni_adjust(raw_large, m_total=5)
    assert adj_large[4] == pytest.approx(0.25, abs=1e-12)
    assert all(0.0 <= val <= 1.0 for val in adj_large)
    pairs = sorted(zip(raw_large, adj_large, strict=True), key=lambda item: item[0])
    for idx in range(1, len(pairs)):
        assert pairs[idx][1] >= pairs[idx - 1][1]

    with pytest.raises(RiskGateViolationError):
        holm_bonferroni_adjust([], m_total=5)
    with pytest.raises(RiskGateViolationError):
        holm_bonferroni_adjust(raw, m_total=4)
    with pytest.raises(NumericalInstabilityError):
        holm_bonferroni_adjust([0.1, -0.01, 0.2, 0.3, 0.4], m_total=5)


def test_strict_missing_bars_rejection_and_deterministic_fallback_selection(
    tmp_path: Path,
) -> None:
    """Missing bars force strict rejection and deterministic ADA -> DOGE -> AVAX fallback."""
    cfg = EngineConfig(wf_warmup_bars=60)
    klines, funding, specs = _make_synthetic_pool(cfg, num_bars=200)

    # Drop 3 bars inside ADAUSDT so U3_FLOOR5_4P must discard ADAUSDT -> DOGEUSDT.
    klines_ada_gap = dict(klines)
    klines_ada_gap["ADAUSDT"] = [
        b for idx, b in enumerate(klines["ADAUSDT"]) if idx not in (50, 51, 52)
    ]

    grid, audits, resolutions = audit_candidates_and_resolve_universes(
        klines_by_symbol=klines_ada_gap,
        funding_by_symbol=funding,
        specs_by_symbol=specs,
        config=cfg,
        min_oos_bars=120,
    )
    assert len(grid) == 200
    audit_map = {a.symbol: a for a in audits}
    assert audit_map["ADAUSDT"].missing_bars_count == 3
    assert audit_map["ADAUSDT"].eligible is False
    assert audit_map["DOGEUSDT"].eligible is True

    res_map = {r.universe_id: r for r in resolutions}
    assert res_map["U3_FLOOR5_4P"].resolved_symbols == (
        "SOLUSDT",
        "XRPUSDT",
        "LINKUSDT",
        "DOGEUSDT",
    )
    assert len(res_map["U3_FLOOR5_4P"].substitutions) == 1
    assert res_map["U3_FLOOR5_4P"].substitutions[0]["discarded_symbol"] == "ADAUSDT"
    assert res_map["U3_FLOOR5_4P"].substitutions[0]["replacement_symbol"] == "DOGEUSDT"

    # Drop ADAUSDT and shorten DOGEUSDT history -> U3 must pick AVAXUSDT, no duplicates!
    klines_two_bad = dict(klines_ada_gap)
    klines_two_bad["DOGEUSDT"] = klines["DOGEUSDT"][25:]
    _, audits_2, res_2 = audit_candidates_and_resolve_universes(
        klines_by_symbol=klines_two_bad,
        funding_by_symbol=funding,
        specs_by_symbol=specs,
        config=cfg,
        min_oos_bars=120,
    )
    audit_map_2 = {a.symbol: a for a in audits_2}
    assert audit_map_2["DOGEUSDT"].missing_bars_count == 25
    assert audit_map_2["DOGEUSDT"].eligible is False
    res_map_2 = {r.universe_id: r for r in res_2}
    assert res_map_2["U3_FLOOR5_4P"].resolved_symbols == (
        "SOLUSDT",
        "XRPUSDT",
        "LINKUSDT",
        "AVAXUSDT",
    )

    # Also test LTCUSDT gap in U2 + fallback exhaustion when all fallbacks fail.
    klines_all_fb_bad = dict(klines_two_bad)
    klines_all_fb_bad["AVAXUSDT"] = klines["AVAXUSDT"][10:]
    klines_all_fb_bad["LTCUSDT"] = klines["LTCUSDT"][10:]
    with pytest.raises(RiskGateViolationError, match="fallback pool exhausted"):
        audit_candidates_and_resolve_universes(
            klines_by_symbol=klines_all_fb_bad,
            funding_by_symbol=funding,
            specs_by_symbol=specs,
            config=cfg,
            min_oos_bars=120,
        )

    # Guard against touching protected base caches.
    with pytest.raises(RiskGateViolationError, match="protected base cache"):
        sync_alt_universe_cache(tmp_path / "market_cache_5y.sqlite", cfg)
    with pytest.raises(RiskGateViolationError, match="protected base cache"):
        sync_alt_universe_cache(tmp_path / "market_cache.sqlite", cfg)


def test_friction_monotonicity_alt_stress_net_pnl_le_base_with_identical_ex_ante_signals() -> None:
    """alt_stress (2.5x slippage) reduces Net_PnL <= base with identical ex-ante NTZ signals."""
    cfg = replace(EngineConfig(wf_warmup_bars=60), symbols=("SOLUSDT", "XRPUSDT", "LINKUSDT"))
    klines, funding, specs = _make_synthetic_pool(cfg, symbols=cfg.symbols, num_bars=260, seed=4242)
    aligned_funding: dict[str, list[list[FundingRateRecord]]] = {}
    for sym in cfg.symbols:
        rec_map = {r.funding_time_ms: r for r in funding[sym]}
        aligned_funding[sym] = [
            [rec_map[b.close_time_ms]] if b.close_time_ms in rec_map else []
            for b in klines[sym]
        ]
    intervals = {sym: specs[sym].funding_interval_minutes for sym in cfg.symbols}
    pre = precompute_ablation_inputs(klines, aligned_funding, intervals, cfg)

    # Prefix invariance: corrupting bars >= 180 leaves precomputed signals < 180 bitwise equal.
    klines_corrupt = {sym: list(klines[sym]) for sym in cfg.symbols}
    for sym in cfg.symbols:
        for idx in range(180, len(klines_corrupt[sym])):
            orig = klines_corrupt[sym][idx]
            klines_corrupt[sym][idx] = replace(
                orig,
                open=orig.open * 3.0,
                high=orig.high * 4.0,
                low=orig.low * 0.2,
                close=orig.close * 3.5,
            )
    pre_corrupt = precompute_ablation_inputs(klines_corrupt, aligned_funding, intervals, cfg)
    assert pre.bocpd_target_weights[:180] == pre_corrupt.bocpd_target_weights[:180]

    # Continuous control: same ex-ante trades/NTZ holds, higher fees & lower PnL under stress.
    cont_base = simulate_continuous_control(
        aligned_bars=klines,
        aligned_funding=aligned_funding,
        config=cfg,
        precomputed=pre,
        initial_capital_usdt=1000.0,
        monthly_dca_usdt=0.0,
        slippage_multiplier=1.0,
    )
    cont_stress = simulate_continuous_control(
        aligned_bars=klines,
        aligned_funding=aligned_funding,
        config=cfg,
        precomputed=pre,
        initial_capital_usdt=1000.0,
        monthly_dca_usdt=0.0,
        slippage_multiplier=2.5,
    )
    assert cont_base.metrics.orders_executed > 0
    assert cont_stress.metrics.orders_executed == cont_base.metrics.orders_executed
    assert cont_stress.metrics.ntz_hold_pct == pytest.approx(
        cont_base.metrics.ntz_hold_pct, abs=1e-12
    )
    assert cont_stress.metrics.total_fees_usdt > cont_base.metrics.total_fees_usdt
    assert cont_stress.metrics.net_pnl_usdt <= cont_base.metrics.net_pnl_usdt

    # Discrete engine across $250 and $1,000: alt_stress Net_PnL <= base Net_PnL.
    for cap in (250.0, 1000.0):
        disc_base = simulate_discrete_engine(
            scenario_id=f"BASE_{int(cap)}",
            description="base",
            aligned_bars=klines,
            aligned_funding=aligned_funding,
            config=cfg,
            precomputed=pre,
            specs=specs,
            initial_capital_usdt=cap,
            monthly_dca_usdt=0.0,
            slippage_multiplier=1.0,
        )
        disc_stress = simulate_discrete_engine(
            scenario_id=f"STRESS_{int(cap)}",
            description="stress",
            aligned_bars=klines,
            aligned_funding=aligned_funding,
            config=cfg,
            precomputed=pre,
            specs=specs,
            initial_capital_usdt=cap,
            monthly_dca_usdt=0.0,
            slippage_multiplier=2.5,
        )
        assert disc_base.metrics.orders_executed > 0
        assert disc_stress.metrics.total_fees_usdt > disc_base.metrics.total_fees_usdt
        assert disc_stress.metrics.net_pnl_usdt <= disc_base.metrics.net_pnl_usdt


def test_phase14_cell_verdict_all_branches() -> None:
    """Verdict evaluator resolves GO_SMALL_CAP, CONDITIONAL_MICROSTRUCTURE_ONLY, and NO_GO."""
    b1_pnl = 110.0

    # Branch 1: GO_SMALL_CAP (passes all 5 gates in BOTH base & alt_stress).
    base_go = _dummy_diag(
        "base",
        sharpe=1.10,
        cont_sharpe=1.20,
        max_dd=0.08,
        net_pnl=210.0,
        b1_pnl=b1_pnl,
        skip_rate=0.10,
    )
    stress_go = _dummy_diag(
        "alt_stress",
        sharpe=0.98,
        cont_sharpe=1.12,
        max_dd=0.09,
        net_pnl=180.0,
        b1_pnl=b1_pnl,
        skip_rate=0.12,
    )
    v_go, crit_go = evaluate_phase14_cell_verdict(base_go, stress_go, b1_pnl)
    assert v_go == "GO_SMALL_CAP"
    assert crit_go["base_all_ok"] is True
    assert crit_go["stress_all_ok"] is True

    # Branch 2a: CONDITIONAL_MICROSTRUCTURE_ONLY (base passes all, alt_stress Sharpe < 0.85).
    stress_fail_sr = _dummy_diag(
        "alt_stress",
        sharpe=0.80,
        cont_sharpe=1.12,
        max_dd=0.09,
        net_pnl=150.0,
        b1_pnl=b1_pnl,
        skip_rate=0.12,
    )
    v_cond_a, _ = evaluate_phase14_cell_verdict(base_go, stress_fail_sr, b1_pnl)
    assert v_cond_a == "CONDITIONAL_MICROSTRUCTURE_ONLY"

    # Branch 2b: CONDITIONAL_MICROSTRUCTURE_ONLY (base core passes, but base skip_rate > 35%).
    base_high_skip = _dummy_diag(
        "base",
        sharpe=1.05,
        cont_sharpe=1.20,
        max_dd=0.08,
        net_pnl=200.0,
        b1_pnl=b1_pnl,
        skip_rate=0.45,
    )
    v_cond_b, _ = evaluate_phase14_cell_verdict(base_high_skip, stress_go, b1_pnl)
    assert v_cond_b == "CONDITIONAL_MICROSTRUCTURE_ONLY"

    # Branch 3a: NO_GO (base Sharpe < 0.85).
    base_low_sr = _dummy_diag(
        "base",
        sharpe=0.78,
        cont_sharpe=1.20,
        max_dd=0.08,
        net_pnl=160.0,
        b1_pnl=b1_pnl,
        skip_rate=0.10,
    )
    v_nogo_sr, _ = evaluate_phase14_cell_verdict(base_low_sr, stress_go, b1_pnl)
    assert v_nogo_sr == "NO_GO"

    # Branch 3b: NO_GO (base Net_PnL <= B1).
    base_low_pnl = _dummy_diag(
        "base",
        sharpe=0.95,
        cont_sharpe=1.20,
        max_dd=0.08,
        net_pnl=105.0,
        b1_pnl=b1_pnl,
        skip_rate=0.10,
    )
    v_nogo_pnl, _ = evaluate_phase14_cell_verdict(base_low_pnl, stress_go, b1_pnl)
    assert v_nogo_pnl == "NO_GO"

    # Branch 3c: NO_GO (base MaxDD > 15% or retention < 75%).
    base_high_dd = _dummy_diag(
        "base",
        sharpe=1.00,
        cont_sharpe=1.20,
        max_dd=0.16,
        net_pnl=200.0,
        b1_pnl=b1_pnl,
        skip_rate=0.10,
    )
    v_nogo_dd, _ = evaluate_phase14_cell_verdict(base_high_dd, stress_go, b1_pnl)
    assert v_nogo_dd == "NO_GO"


def test_phase14_end_to_end_offline_mini_audit_and_json_serialization(tmp_path: Path) -> None:
    """Mini 5-universe x 2-capital x 2-DCA offline audit yields valid metrics & LF JSON."""
    cfg = EngineConfig(wf_warmup_bars=60)
    klines, funding, specs = _make_synthetic_pool(cfg, num_bars=280, seed=7788)

    report = run_phase14_small_cap_audit(
        klines_by_symbol=klines,
        funding_by_symbol=funding,
        specs_by_symbol=specs,
        base_config=cfg,
        cache_db=tmp_path / "mini_alts.sqlite",
        capitals=(250.0, 500.0),
        dca_regimes=(("NODCA", 0.0), ("DCA100", 100.0)),
        min_oos_bars=200,
    )

    assert len(report.candidate_audits) == 9
    assert len(report.universes) == 5
    # 5 universes * 2 capitals * 2 dca = 20 combined cells
    assert len(report.cells) == 20
    # 2 capitals * 2 dca * 2 frictions * 5 universes = 40 Holm-Bonferroni entries per family
    assert len(report.comparisons_vs_b2) == 40
    assert len(report.comparisons_vs_u0) == 40
    assert all(comp.m_hypotheses == 5 for comp in report.comparisons_vs_b2)
    assert all(0.0 <= comp.p_holm_bonferroni <= 1.0 for comp in report.comparisons_vs_b2)
    assert all(c.base.metrics.mean_gross_leverage >= 0.0 for c in report.cells)
    assert all(-1.0 <= u.avg_pairwise_corr <= 1.0 for u in report.universes)

    out_json = tmp_path / "phase14_mini.json"
    write_phase14_report_json(report, out_json)
    raw_bytes = out_json.read_bytes()
    assert b"\r" not in raw_bytes
    assert not raw_bytes.startswith(b"\xef\xbb\xbf")

    parsed = json.loads(raw_bytes.decode("utf-8"))
    assert parsed["m_universes"] == 5
    assert len(parsed["cells"]) == 20
    assert "250" in parsed["verdict_by_capital"]
    assert "500" in parsed["verdict_by_capital"]
