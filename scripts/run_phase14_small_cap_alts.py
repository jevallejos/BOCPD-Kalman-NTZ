"""CLI runner for Phase 1.4 small-capital ($250/$500/$1,000) & altcoin universe 5Y audit."""

import argparse
import sys
from pathlib import Path

_DEFAULT_CACHE_DB = Path("data/market_cache_5y_alts.sqlite")
_DEFAULT_OUTPUT_JSON = Path("DOCS/artifacts/phase14_small_cap_alts_results.json")
_DEFAULT_YEARS = 5.0
_PCT = 100.0


def _format_specs_table(audits: tuple[object, ...]) -> str:
    from bocpd_kalman_ntz.app.small_cap_universe_audit import SymbolMicrostructureAudit

    header = (
        f"{'Symbol':<9} | {'Step':>6} | {'Tick':>7} | {'MinNot':>6} | "
        f"{'LastP':>10} | {'EffMin':>8} | {'a($250)':>7} | {'a($500)':>7} | "
        f"{'a($1k)':>7} | {'AnnVol':>6} | {'Miss':>4} | {'Elig':<4}"
    )
    sep = "-" * len(header)
    lines = ["=== Live Bybit Specs, Microstructure Alpha & 5Y Eligibility ===", header, sep]
    for item in audits:
        if not isinstance(item, SymbolMicrostructureAudit):
            continue
        a250 = item.alpha_by_capital.get("250", 0.0) * _PCT
        a500 = item.alpha_by_capital.get("500", 0.0) * _PCT
        a1k = item.alpha_by_capital.get("1000", 0.0) * _PCT
        lines.append(
            f"{item.symbol:<9} | {item.qty_step:>6} | {item.tick_size:>7} | "
            f"{item.min_notional_value:>6} | ${item.last_close_price:>9,.4f} | "
            f"${item.effective_min_notional_usdt:>7.2f} | "
            f"{a250:>6.2f}% | {a500:>6.2f}% | {a1k:>6.2f}% | "
            f"{item.vol_annualized_5y * _PCT:>5.1f}% | "
            f"{item.missing_bars_count:>4d} | {'YES' if item.eligible else 'NO':<4}"
        )
    return "\n".join(lines)


def _format_universes_table(universes: tuple[object, ...]) -> str:
    from bocpd_kalman_ntz.app.small_cap_universe_audit import UniverseResolution

    lines = ["=== Resolved Pre-Registered Universes (M=5) ==="]
    for item in universes:
        if not isinstance(item, UniverseResolution):
            continue
        subs = ", ".join(
            f"{s['discarded_symbol']}->{s['replacement_symbol']}({s['reason']})"
            for s in item.substitutions
        )
        lines.append(
            f"  {item.universe_id:<17}: {', '.join(item.resolved_symbols):<38} | "
            f"AvgPairCorr={item.avg_pairwise_corr:.3f} | "
            f"Subs={subs if subs else 'NONE'}"
        )
    return "\n".join(lines)


def _format_matrix_slice(
    cells: tuple[object, ...],
    cap_usdt: float,
    dca_id: str,
) -> str:
    from bocpd_kalman_ntz.app.small_cap_universe_audit import Phase14CellSummary

    header = (
        f"{'Universe':<17} | {'Prof':<10} | {'CAGR':>7} | {'SR':>5} | {'So':>5} | "
        f"{'MaxDD':>6} | {'XIRR':>7} | {'NetPnL':>9} | {'ExB1':>9} | {'Skip%':>6} | "
        f"{'Hold%':>6} | {'Ret':>5} | {'Lev':>5} | {'Verdict':<16}"
    )
    sep = "-" * len(header)
    lines = [f"=== Matrix: ${cap_usdt:,.0f} | {dca_id} ===", header, sep]
    matched = [
        c
        for c in cells
        if isinstance(c, Phase14CellSummary)
        and abs(c.initial_capital_usdt - cap_usdt) < 1e-9
        and c.dca_regime == dca_id
    ]
    for c in matched:
        for prof_name, diag in (("base", c.base), ("alt_stress", c.alt_stress)):
            m = diag.metrics
            verdict_str = c.verdict if prof_name == "base" else "-"
            lines.append(
                f"{c.universe_id:<17} | {prof_name:<10} | "
                f"{m.twr_cagr * _PCT:>6.2f}% | {m.twr_sharpe:>5.2f} | "
                f"{m.twr_sortino:>5.2f} | {m.twr_max_drawdown * _PCT:>5.2f}% | "
                f"{m.mwr_xirr * _PCT:>6.2f}% | ${m.net_pnl_usdt:>8,.2f} | "
                f"${diag.excess_pnl_vs_b1_usdt:>+8,.2f} | "
                f"{m.skipped_below_min_rate * _PCT:>5.1f}% | "
                f"{m.ntz_hold_pct:>5.1f}% | {diag.sharpe_retention_ratio:>5.2f} | "
                f"{m.mean_gross_leverage:>5.2f} | {verdict_str:<16}"
            )
    return "\n".join(lines)


def _format_holm_table(
    comps: tuple[object, ...],
    cap_usdt: float,
    dca_id: str,
    title: str,
) -> str:
    from bocpd_kalman_ntz.app.small_cap_universe_audit import HolmBonferroniComparison

    header = (
        f"{'Universe':<17} | {'Prof':<10} | {'Bench':<14} | {'dSR_LW':>7} | "
        f"{'z_LW':>6} | {'p_raw':>7} | {'p_Holm5':>7} | {'Sig10':<5}"
    )
    sep = "-" * len(header)
    lines = [f"=== {title}: ${cap_usdt:,.0f} | {dca_id} ===", header, sep]
    for item in comps:
        if not isinstance(item, HolmBonferroniComparison):
            continue
        if abs(item.initial_capital_usdt - cap_usdt) >= 1e-9 or item.dca_regime != dca_id:
            continue
        lines.append(
            f"{item.universe_id:<17} | {item.friction_profile:<10} | "
            f"{item.benchmark_id:<14} | {item.sr_diff_ann_lw:>+7.3f} | "
            f"{item.z_lw:>+6.2f} | {item.p_raw_lw:>7.4f} | "
            f"{item.p_holm_bonferroni:>7.4f} | "
            f"{'YES' if item.significant_at_0_10 else 'NO':<5}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Sync/load 5Y Bybit altcoin cache and run Phase 1.4 small-capital multi-universe audit."""
    repo_root = Path(__file__).resolve().parents[1]
    src_dir = str(repo_root / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    from bocpd_kalman_ntz.app.small_cap_universe_audit import (
        load_candidate_pool_from_cache,
        run_phase14_small_cap_audit,
        sync_alt_universe_cache,
        write_phase14_report_json,
    )
    from bocpd_kalman_ntz.domain.config import EngineConfig

    parser = argparse.ArgumentParser(
        description="Run Phase 1.4 5Y OOS small-capital & altcoin universe audit."
    )
    parser.add_argument("--cache-db", type=Path, default=_DEFAULT_CACHE_DB)
    parser.add_argument("--output-json", type=Path, default=_DEFAULT_OUTPUT_JSON)
    parser.add_argument("--years", type=float, default=_DEFAULT_YEARS)
    parser.add_argument("--offline-cache-only", action="store_true")
    args = parser.parse_args(argv)

    cfg = EngineConfig()
    if not args.offline_cache_only:
        sync_alt_universe_cache(
            cache_db=args.cache_db,
            config=cfg,
            years=args.years,
            progress=True,
        )

    klines_by_sym, funding_by_sym, specs_by_sym = load_candidate_pool_from_cache(
        cache_db=args.cache_db,
        config=cfg,
    )
    report = run_phase14_small_cap_audit(
        klines_by_symbol=klines_by_sym,
        funding_by_symbol=funding_by_sym,
        specs_by_symbol=specs_by_sym,
        base_config=cfg,
        cache_db=args.cache_db,
    )
    write_phase14_report_json(report, args.output_json)

    cov = report.coverage
    print()
    print(
        f"5Y Aligned Window: {cov.aligned_start_utc} -> {cov.aligned_end_utc} "
        f"(total={cov.total_aligned_bars}, oos={cov.oos_bars}, "
        f"years={cov.oos_years:.3f}, gaps={cov.gap_count})"
    )
    print(_format_specs_table(report.candidate_audits))
    print()
    print(_format_universes_table(report.universes))
    print()
    for cap in (250.0, 500.0, 1000.0, 2000.0):
        for dca_id in ("NODCA", "DCA100"):
            print(_format_matrix_slice(report.cells, cap, dca_id))
            print()
    for cap in (250.0, 500.0, 1000.0):
        print(
            _format_holm_table(
                report.comparisons_vs_b2, cap, "NODCA", "Ledoit-Wolf vs B2 Spot (Holm M=5)"
            )
        )
        print(
            _format_holm_table(
                report.comparisons_vs_u0, cap, "NODCA", "Ledoit-Wolf vs U0 Majors (Holm M=5)"
            )
        )
        print()
    print(f"Best Alt Universe: {report.best_alt_universe_id}")
    print(f"Best Overall Universe: {report.best_overall_universe_id}")
    print(f"Verdicts by Capital: {report.verdict_by_capital}")
    print(f"Saved JSON artifact: {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
