"""CLI runner for Phase 1.3 5-year OOS discrete small-capital ($2,000 + $100/mo) audit."""

import argparse
import sys
from pathlib import Path

_DEFAULT_CACHE_DB = Path("data/market_cache_5y.sqlite")
_DEFAULT_OUTPUT_JSON = Path("DOCS/artifacts/phase13_discrete_2000_results.json")
_DEFAULT_INITIAL_CAPITAL = 2000.0
_DEFAULT_MONTHLY_DCA = 100.0
_PCT = 100.0


def _format_primary_table(scenarios: tuple[object, ...]) -> str:
    from bocpd_kalman_ntz.app.discrete_capital_audit import ScenarioAuditMetrics

    header = (
        f"{'Scenario':<25} | {'Contrib':>9} | {'FinalEq':>9} | {'NetPnL':>9} | "
        f"{'TWR_CAGR':>8} | {'TWR_SR':>6} | {'TWR_So':>6} | {'TWR_DD':>7} | "
        f"{'AnnVol':>7} | {'XIRR':>8} | {'Fees':>7} | {'Fund':>7} | "
        f"{'Exec':>5} | {'Skip':>5} | {'Skip%':>6}"
    )
    sep = "-" * len(header)
    lines = ["=== Primary 6-Scenario 5Y OOS Matrix ===", header, sep]
    for item in scenarios:
        if not isinstance(item, ScenarioAuditMetrics):
            continue
        lines.append(
            f"{item.scenario_id:<25} | "
            f"${item.total_contributed_usdt:>8,.0f} | "
            f"${item.final_equity_usdt:>8,.2f} | "
            f"${item.net_pnl_usdt:>8,.2f} | "
            f"{item.twr_cagr * _PCT:>7.2f}% | "
            f"{item.twr_sharpe:>6.2f} | "
            f"{item.twr_sortino:>6.2f} | "
            f"{item.twr_max_drawdown * _PCT:>6.2f}% | "
            f"{item.twr_ann_vol * _PCT:>6.2f}% | "
            f"{item.mwr_xirr * _PCT:>7.2f}% | "
            f"${item.total_fees_usdt:>6,.2f} | "
            f"${item.total_funding_usdt:>6,.2f} | "
            f"{item.orders_executed:>5d} | "
            f"{item.skipped_below_min_count:>5d} | "
            f"{item.skipped_below_min_rate * _PCT:>5.1f}%"
        )
    return "\n".join(lines)


def _format_sweep_table(title: str, points: tuple[object, ...]) -> str:
    from bocpd_kalman_ntz.app.discrete_capital_audit import CapitalSweepPoint

    header = (
        f"{'InitCap':>8} | {'DCA/mo':>7} | {'Contrib':>9} | {'FinalEq':>9} | "
        f"{'NetPnL':>9} | {'B1_PnL':>8} | {'TWR_CAGR':>8} | {'TWR_SR':>6} | "
        f"{'TWR_DD':>7} | {'XIRR':>8} | {'Exec':>5} | {'Skip':>5} | {'Skip%':>6} | {'Pass':<5}"
    )
    sep = "-" * len(header)
    lines = [title, header, sep]
    for pt in points:
        if not isinstance(pt, CapitalSweepPoint):
            continue
        m = pt.metrics
        lines.append(
            f"${pt.initial_capital_usdt:>7,.0f} | "
            f"${pt.monthly_dca_usdt:>6,.0f} | "
            f"${m.total_contributed_usdt:>8,.0f} | "
            f"${m.final_equity_usdt:>8,.2f} | "
            f"${m.net_pnl_usdt:>8,.2f} | "
            f"${pt.b1_net_pnl_usdt:>7,.2f} | "
            f"{m.twr_cagr * _PCT:>7.2f}% | "
            f"{m.twr_sharpe:>6.2f} | "
            f"{m.twr_max_drawdown * _PCT:>6.2f}% | "
            f"{m.mwr_xirr * _PCT:>7.2f}% | "
            f"{m.orders_executed:>5d} | "
            f"{m.skipped_below_min_count:>5d} | "
            f"{m.skipped_below_min_rate * _PCT:>5.1f}% | "
            f"{'PASS' if pt.passes_viability else 'FAIL':<5}"
        )
    return "\n".join(lines)


def _format_symbol_breakdown(scenarios: tuple[object, ...]) -> str:
    from bocpd_kalman_ntz.app.discrete_capital_audit import ScenarioAuditMetrics

    lines = ["=== Per-Symbol Execution & Below-Min Skip Diagnostics ==="]
    for item in scenarios:
        if not isinstance(item, ScenarioAuditMetrics) or not item.discrete:
            continue
        parts = [
            (
                f"{sym}(exec={item.orders_executed_by_symbol[sym]}, "
                f"skip={item.skipped_below_min_by_symbol[sym]}, "
                f"skip%={item.skipped_below_min_rate_by_symbol[sym] * _PCT:.1f}%)"
            )
            for sym in item.symbols
        ]
        lines.append(f"  {item.scenario_id:<25}: " + " | ".join(parts))
    return "\n".join(lines)


def _format_annual_table(rows: tuple[object, ...]) -> str:
    from bocpd_kalman_ntz.app.discrete_capital_audit import AnnualDcaBreakdownRow

    lines = ["=== Annual Breakdown (S1 vs B1 & B2, with S0 & S3 reference) ==="]
    focus_ids = (
        "S1_2000_DCA100_3PAIRS",
        "B1_RISK_FREE_4_5",
        "B2_SPOT_DCA_EW",
        "S0_CONTINUOUS",
        "S3_2000_DCA100_ETH_SOL",
    )
    for row in rows:
        if not isinstance(row, AnnualDcaBreakdownRow):
            continue
        parts = []
        for sid in focus_ids:
            stats = row.scenarios[sid]
            parts.append(
                f"{sid.split('_')[0]}(TWR={stats['twr_return'] * _PCT:+.2f}%, "
                f"SR={stats['twr_sharpe']:.2f}, DD={stats['twr_max_drawdown'] * _PCT:.2f}%, "
                f"PnL=${stats['pnl_usdt']:+,.2f}, End=${stats['end_equity_usdt']:,.2f})"
            )
        lines.append(
            f"  {row.year} ({row.bars:>4d} bars, {row.start_utc} -> {row.end_utc}): "
            + " | ".join(parts)
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Run offline 5Y OOS discrete capital audit and emit compact JSON + console tables."""
    repo_root = Path(__file__).resolve().parents[1]
    src_dir = str(repo_root / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    from bocpd_kalman_ntz.app.discrete_capital_audit import (
        run_phase13_discrete_audit,
        write_phase13_report_json,
    )
    from bocpd_kalman_ntz.app.phase05_ablation import load_aligned_market_data
    from bocpd_kalman_ntz.domain.config import EngineConfig

    parser = argparse.ArgumentParser(
        description="Run Phase 1.3 5Y OOS discrete small-capital + monthly DCA audit."
    )
    parser.add_argument("--cache-db", type=Path, default=_DEFAULT_CACHE_DB)
    parser.add_argument("--output-json", type=Path, default=_DEFAULT_OUTPUT_JSON)
    parser.add_argument("--initial-capital", type=float, default=_DEFAULT_INITIAL_CAPITAL)
    parser.add_argument("--monthly-dca", type=float, default=_DEFAULT_MONTHLY_DCA)
    args = parser.parse_args(argv)

    config = EngineConfig()
    aligned_times, aligned_bars, aligned_funding, funding_intervals = load_aligned_market_data(
        cache_db=args.cache_db,
        config=config,
        offline_cache_only=True,
    )
    report = run_phase13_discrete_audit(
        aligned_times=aligned_times,
        aligned_bars=aligned_bars,
        aligned_funding=aligned_funding,
        funding_intervals=funding_intervals,
        base_config=config,
        cache_db=args.cache_db,
        initial_capital_usdt=args.initial_capital,
        monthly_dca_usdt=args.monthly_dca,
    )
    write_phase13_report_json(report, args.output_json)

    cov = report.coverage
    print(
        f"5Y OOS Window: {cov.oos_start_utc} -> {cov.oos_end_utc} "
        f"({cov.oos_bars} bars, {cov.oos_years:.3f} yrs, gaps={cov.gap_count})"
    )
    print(_format_primary_table(report.scenarios))
    print()
    print(_format_symbol_breakdown(report.scenarios))
    print()
    print(
        _format_sweep_table(
            "=== Capital Sweep: 3PAIRS + $100/mo DCA ===",
            report.capital_sweep_dca100_3pairs,
        )
    )
    print()
    print(
        _format_sweep_table(
            "=== Capital Sweep: 3PAIRS + $0/mo (NODCA) ===",
            report.capital_sweep_nodca_3pairs,
        )
    )
    print()
    print(_format_annual_table(report.annual_breakdown))
    print()
    print(f"PHASE 1.3 COLD VERDICT: {report.verdict}")
    print(f"Criteria: {report.verdict_criteria}")
    print(f"Saved JSON artifact: {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
