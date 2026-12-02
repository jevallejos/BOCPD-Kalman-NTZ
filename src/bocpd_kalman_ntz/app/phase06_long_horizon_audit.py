"""Phase 0.6 5-year multi-regime audit, fine plateau, static-band control, and LW HAC tests."""

import argparse
import json
import math
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from bocpd_kalman_ntz.app.backtest_walkforward import _compute_metrics_from_series
from bocpd_kalman_ntz.app.phase05_ablation import (
    AblationCellId,
    AblationCellResult,
    CostScenario,
    PrecomputedAblationInputs,
    load_aligned_market_data,
    precompute_ablation_inputs,
    run_ablation_cell,
)
from bocpd_kalman_ntz.domain.config import EngineConfig
from bocpd_kalman_ntz.domain.errors import NumericalInstabilityError, RiskGateViolationError
from bocpd_kalman_ntz.domain.types import CandleBar, FundingRateRecord, RebalanceAction
from bocpd_kalman_ntz.engine.ablation_stats import (
    compute_ntz_saturation_stats,
    jobson_korkie_memmel_test,
    ledoit_wolf_sharpe_hac_test,
    newey_west_hac_ttest,
)
from bocpd_kalman_ntz.engine.portfolio_ntz import NtzControlResult, apply_ntz_control

Phase06CellId = Literal["A1", "A1_STATIC", "A2", "B1", "B1_STATIC", "B0", "BH"]
Phase06VerdictCode = Literal[
    "PROMOTE_BOCPD_KALMAN_NTZ",
    "SIMPLIFY_TO_STATIC_BAND",
    "SIMPLIFY_TO_BASELINE_NTZ",
    "FRAGILE_KNIFE_EDGE_DISCARD",
    "HOLD_INVESTIGATE",
]

_DEFAULT_YEARS = 5.0
_DEFAULT_STRESS_BPS = 3.0
_DEFAULT_STATIC_DELTA = 0.15
_FINE_DELTA_GRID: tuple[float, ...] = (0.06, 0.09, 0.12, 0.15, 0.18, 0.21)
_DEFAULT_CACHE_DB = Path("data/market_cache_5y.sqlite")
_DEFAULT_OUTPUT_JSON = Path("data/phase06_long_horizon_report.json")

_BPS_DIVISOR = 10_000.0
_PCT_MULTIPLIER = 100.0
_MS_PER_HOUR = 3_600_000.0
_UTC_FORMAT = "%Y-%m-%d %H:%M UTC"

_PLATEAU_MIN_PASSING = 4
_PLATEAU_MIN_SHARPE = 0.75
_NEIGHBOR_DELTAS: tuple[float, float] = (0.12, 0.18)
_ALPHA_STAT_SIGNIFICANCE = 0.10
_STATIC_PARITY_SHARPE_TOL = 0.05
_STATIC_PARITY_MAXDD_TOL = 0.01
_BASELINE_SIMPLIFY_SHARPE_TOL = 0.10
_MIN_BASELINE_STRESS_SHARPE = 0.50
_MIN_A1_VIABLE_BASE_SHARPE = 0.75
_MIN_A1_VIABLE_STRESS_SHARPE = 0.65
_A1_PROMOTE_SHARPE_MARGIN = 0.20

_CELL_ORDER: tuple[Phase06CellId, ...] = (
    "A1",
    "A1_STATIC",
    "A2",
    "B1",
    "B1_STATIC",
    "B0",
    "BH",
)
_CELL_DESCRIPTIONS: dict[Phase06CellId, str] = {
    "A1": "BOCPD-Kalman + NTZ + HardStop",
    "A1_STATIC": "BOCPD-Kalman + StaticNTZ + HardStop",
    "A2": "BOCPD-Kalman + No-NTZ + HardStop",
    "B1": "Baseline + NTZ + HardStop",
    "B1_STATIC": "Baseline + StaticNTZ + HardStop",
    "B0": "Baseline + No-NTZ + No-HardStop",
    "BH": "Buy & Hold Equal-Weight",
}
_ANNUAL_BREAKDOWN_CELLS: tuple[Phase06CellId, ...] = ("A1", "A1_STATIC", "B1", "BH")
_COMPARISON_PAIRS: tuple[tuple[Phase06CellId, Phase06CellId], ...] = (
    ("A1", "B1"),
    ("A1", "A1_STATIC"),
    ("A1_STATIC", "B1_STATIC"),
    ("A1", "A2"),
)


@dataclass(frozen=True, slots=True)
class GapRecord:
    """Discontinuity record in aligned historical bar timestamps."""

    prev_open_ms: int
    next_open_ms: int
    prev_open_utc: str
    next_open_utc: str
    missing_bars: int
    delta_hours: float


@dataclass(frozen=True, slots=True)
class DataCoverageReport:
    """Timestamp bounds, gap inventory, and funding coverage for aligned bars."""

    aligned_start_ms: int
    aligned_end_ms: int
    aligned_start_utc: str
    aligned_end_utc: str
    oos_start_ms: int
    oos_end_ms: int
    oos_start_utc: str
    oos_end_utc: str
    total_aligned_bars: int
    oos_bars: int
    oos_years: float
    gap_count: int
    total_missing_bars: int
    gaps: tuple[GapRecord, ...]
    aligned_funding_records_by_symbol: dict[str, int]
    oos_funding_records_by_symbol: dict[str, int]


@dataclass(frozen=True, slots=True)
class Phase06CellResult:
    """Continuous OOS simulation metrics, returns, and optional NTZ deltas for one cell."""

    cell: Phase06CellId
    description: str
    band_mode: Literal["cubic", "static", "none"]
    cost_scenario: CostScenario
    c_eff_bps: float
    delta_max: float
    fixed_delta: float | None
    oos_bars: int
    total_return: float
    cagr: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    annualized_turnover: float
    cost_drag_bps_per_year: float
    net_funding_return_pct: float
    total_rebalance_trades: int
    hard_stop_count: int
    ntz_hold_pct: float
    friction_blocked_count: int
    oos_returns: tuple[float, ...]
    ntz_deltas_overall: tuple[float, ...]
    ntz_deltas_by_symbol: dict[str, tuple[float, ...]]


@dataclass(frozen=True, slots=True)
class Phase06StatisticalComparison:
    """Paired JKM, Ledoit-Wolf HAC, and Newey-West HAC comparison results."""

    name: str
    cost_scenario: CostScenario
    cell_a: Phase06CellId
    cell_b: Phase06CellId
    n_bars: int
    sr_diff_ann_jkm: float
    z_jkm: float
    p_jkm: float
    sr_diff_ann_lw: float
    z_lw: float
    p_lw: float
    lag_lw: int
    mean_diff_ann: float
    t_nw: float
    p_nw: float
    lag_nw: int


@dataclass(frozen=True, slots=True)
class FinePlateauPoint:
    """Continuous OOS performance and saturation summary at one fine-grid delta value."""

    cell: Literal["A1", "A1_STATIC"]
    cost_scenario: CostScenario
    delta_value: float
    cagr: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    annualized_turnover: float
    cost_drag_bps_per_year: float
    total_rebalance_trades: int
    hard_stop_count: int
    ntz_hold_pct: float
    pct_at_ceiling: float
    saturation_overall: dict[str, float]


@dataclass(frozen=True, slots=True)
class AnnualRegimeBreakdown:
    """Calendar-year OOS performance breakdown and asset spot returns."""

    year: int
    bars: int
    start_utc: str
    end_utc: str
    strategies: dict[str, dict[str, float]]
    asset_spot_returns: dict[str, float]


@dataclass(frozen=True, slots=True)
class Phase06AuditReport:
    """Complete Phase 0.6 5-year OOS audit, fine plateau, annual breakdown, and verdict."""

    years: float
    cache_db: str
    symbols: tuple[str, ...]
    interval: str
    wf_warmup_bars: int
    coverage: DataCoverageReport
    continuous_oos_results: tuple[Phase06CellResult, ...]
    comparisons: tuple[Phase06StatisticalComparison, ...]
    fine_plateau_results: tuple[FinePlateauPoint, ...]
    annual_breakdown: tuple[AnnualRegimeBreakdown, ...]
    verdict: Phase06VerdictCode
    verdict_criteria: dict[str, object]


def _format_utc(timestamp_ms: int) -> str:
    return datetime.fromtimestamp(timestamp_ms / 1000.0, tz=UTC).strftime(_UTC_FORMAT)


def _validate_aligned_market_inputs(
    aligned_bars: dict[str, list[CandleBar]],
    aligned_funding: dict[str, list[list[FundingRateRecord]]],
    config: EngineConfig,
) -> int:
    symbols = config.symbols
    if set(aligned_bars.keys()) != set(symbols) or set(aligned_funding.keys()) != set(symbols):
        raise RiskGateViolationError(
            "aligned_bars and aligned_funding keys must match config.symbols."
        )
    num_bars = len(aligned_bars[symbols[0]])
    if num_bars < 2:
        raise RiskGateViolationError(f"At least 2 aligned bars required, got {num_bars}.")
    for sym in symbols:
        if len(aligned_bars[sym]) != num_bars or len(aligned_funding[sym]) != num_bars:
            raise RiskGateViolationError(
                f"Misaligned bar/funding length for {sym}: expected {num_bars}."
            )
    if config.wf_warmup_bars < 1 or config.wf_warmup_bars >= num_bars:
        raise RiskGateViolationError(
            f"Continuous OOS warmup ({config.wf_warmup_bars}) invalid for {num_bars} bars."
        )
    return num_bars


def audit_data_coverage(
    aligned_times: list[int],
    aligned_bars: dict[str, list[CandleBar]],
    aligned_funding: dict[str, list[list[FundingRateRecord]]],
    config: EngineConfig,
) -> DataCoverageReport:
    """Audit timestamp range, bar-interval gaps, and funding coverage on aligned data."""
    num_bars = _validate_aligned_market_inputs(aligned_bars, aligned_funding, config)
    if len(aligned_times) != num_bars:
        raise RiskGateViolationError(
            f"aligned_times length ({len(aligned_times)}) must match bar count ({num_bars})."
        )

    symbols = config.symbols
    ref_bars = aligned_bars[symbols[0]]
    aligned_start_ms = ref_bars[0].open_time_ms
    aligned_end_ms = ref_bars[-1].close_time_ms
    oos_start_ms = ref_bars[config.wf_warmup_bars].open_time_ms
    oos_end_ms = aligned_end_ms
    oos_bars = num_bars - config.wf_warmup_bars
    oos_years = float(oos_bars) / float(config.bars_per_year)

    gaps: list[GapRecord] = []
    total_missing_bars = 0
    for idx in range(1, num_bars):
        prev_ms = aligned_times[idx - 1]
        next_ms = aligned_times[idx]
        delta_ms = next_ms - prev_ms
        if delta_ms <= 0:
            raise RiskGateViolationError(
                f"aligned_times must be strictly increasing at index {idx}: "
                f"{prev_ms} -> {next_ms}."
            )
        if delta_ms != config.interval_ms:
            missing_bars = max(0, (delta_ms // config.interval_ms) - 1)
            gaps.append(
                GapRecord(
                    prev_open_ms=prev_ms,
                    next_open_ms=next_ms,
                    prev_open_utc=_format_utc(prev_ms),
                    next_open_utc=_format_utc(next_ms),
                    missing_bars=missing_bars,
                    delta_hours=float(delta_ms) / _MS_PER_HOUR,
                )
            )
            total_missing_bars += missing_bars

    aligned_funding_counts = {
        sym: sum(len(aligned_funding[sym][t]) for t in range(num_bars))
        for sym in symbols
    }
    oos_funding_counts = {
        sym: sum(len(aligned_funding[sym][t]) for t in range(config.wf_warmup_bars, num_bars))
        for sym in symbols
    }

    return DataCoverageReport(
        aligned_start_ms=aligned_start_ms,
        aligned_end_ms=aligned_end_ms,
        aligned_start_utc=_format_utc(aligned_start_ms),
        aligned_end_utc=_format_utc(aligned_end_ms),
        oos_start_ms=oos_start_ms,
        oos_end_ms=oos_end_ms,
        oos_start_utc=_format_utc(oos_start_ms),
        oos_end_utc=_format_utc(oos_end_ms),
        total_aligned_bars=num_bars,
        oos_bars=oos_bars,
        oos_years=oos_years,
        gap_count=len(gaps),
        total_missing_bars=total_missing_bars,
        gaps=tuple(gaps),
        aligned_funding_records_by_symbol=aligned_funding_counts,
        oos_funding_records_by_symbol=oos_funding_counts,
    )


_ABLATION_TO_PHASE06_CELL: dict[AblationCellId, Phase06CellId] = {
    "A1": "A1",
    "A2": "A2",
    "B1": "B1",
    "B0": "B0",
    "BH": "BH",
}
_PHASE06_TO_ABLATION_CELL: dict[Phase06CellId, AblationCellId] = {
    "A1": "A1",
    "A2": "A2",
    "B1": "B1",
    "B0": "B0",
    "BH": "BH",
}


def _as_phase06_cell_id(cell: AblationCellId) -> Phase06CellId:
    mapped = _ABLATION_TO_PHASE06_CELL.get(cell)
    if mapped is None:
        raise RiskGateViolationError(f"Unsupported Phase 0.5 cell for Phase 0.6 audit: {cell!r}.")
    return mapped


def _as_ablation_cell_id(cell: Phase06CellId) -> AblationCellId:
    mapped = _PHASE06_TO_ABLATION_CELL.get(cell)
    if mapped is None:
        raise RiskGateViolationError(
            f"Static cell {cell!r} cannot be delegated to Phase 0.5 run_ablation_cell."
        )
    return mapped


def _wrap_ablation_cell(
    res: AblationCellResult,
    band_mode: Literal["cubic", "none"],
) -> Phase06CellResult:
    """Convert an AblationCellResult from Phase 0.5 into a Phase06CellResult."""
    return Phase06CellResult(
        cell=_as_phase06_cell_id(res.cell),
        description=res.description,
        band_mode=band_mode,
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


def _simulate_bar_pnl_and_drift(
    t: int,
    in_oos: bool,
    symbols: tuple[str, ...],
    prev_weights: dict[str, float],
    prev_stops: dict[str, float | None],
    aligned_bars: dict[str, list[CandleBar]],
    aligned_funding: dict[str, list[list[FundingRateRecord]]],
    config: EngineConfig,
) -> tuple[float, float, float, dict[str, float], int]:
    gross_price_ret = 0.0
    bar_funding_ret = 0.0
    stop_turnover = 0.0
    hard_stop_hits = 0
    asset_rets: dict[str, float] = {sym: 0.0 for sym in symbols}
    stopped_flags: dict[str, bool] = {sym: False for sym in symbols}

    if t > 0 and in_oos:
        for sym in symbols:
            w_prev = prev_weights[sym]
            curr_bar = aligned_bars[sym][t]
            prev_bar = aligned_bars[sym][t - 1]
            stop_p = prev_stops[sym]

            if abs(w_prev) > config.flat_weight_eps:
                if w_prev > 0.0 and stop_p is not None and curr_bar.low <= stop_p:
                    stopped_flags[sym] = True
                    exit_p = min(curr_bar.open, stop_p)
                    asset_ret = (exit_p / prev_bar.close) - 1.0
                elif w_prev < 0.0 and stop_p is not None and curr_bar.high >= stop_p:
                    stopped_flags[sym] = True
                    exit_p = max(curr_bar.open, stop_p)
                    asset_ret = (exit_p / prev_bar.close) - 1.0
                else:
                    asset_ret = (curr_bar.close / prev_bar.close) - 1.0

                asset_rets[sym] = asset_ret
                gross_price_ret += w_prev * asset_ret
                if stopped_flags[sym]:
                    stop_turnover += abs(w_prev)
                    hard_stop_hits += 1

                for rec in aligned_funding[sym][t]:
                    if stopped_flags[sym] and rec.funding_time_ms == curr_bar.close_time_ms:
                        continue
                    bar_funding_ret += -w_prev * rec.funding_rate

    denom = 1.0 + gross_price_ret + bar_funding_ret
    w_drifted: dict[str, float] = {}
    for sym in symbols:
        if (
            stopped_flags[sym]
            or not in_oos
            or abs(prev_weights[sym]) <= config.flat_weight_eps
        ):
            w_drifted[sym] = 0.0
        elif denom > config.eps:
            w_drifted[sym] = (prev_weights[sym] * (1.0 + asset_rets[sym])) / denom
        else:
            w_drifted[sym] = 0.0

    return gross_price_ret, bar_funding_ret, stop_turnover, w_drifted, hard_stop_hits


def run_static_band_continuous_oos(
    cell: Literal["A1_STATIC", "B1_STATIC"],
    cost_scenario: CostScenario,
    aligned_bars: dict[str, list[CandleBar]],
    aligned_funding: dict[str, list[list[FundingRateRecord]]],
    config: EngineConfig,
    precomputed: PrecomputedAblationInputs,
    *,
    fixed_delta: float,
    collect_ntz_deltas: bool = False,
) -> Phase06CellResult:
    """Simulate a static-band NTZ cell continuously across OOS without fold liquidation."""
    if cell not in ("A1_STATIC", "B1_STATIC"):
        raise RiskGateViolationError(f"Unsupported static cell {cell!r}.")
    if isinstance(fixed_delta, bool) or not math.isfinite(fixed_delta) or fixed_delta <= 0.0:
        raise NumericalInstabilityError(
            f"fixed_delta must be finite and strictly positive, got {fixed_delta!r}."
        )
    symbols = config.symbols
    if symbols != precomputed.symbols:
        raise RiskGateViolationError(
            f"Config symbols {symbols} do not match precomputed {precomputed.symbols}."
        )
    num_bars = _validate_aligned_market_inputs(aligned_bars, aligned_funding, config)
    if num_bars != precomputed.num_bars:
        raise RiskGateViolationError(
            f"Aligned bar count ({num_bars}) does not match precomputed ({precomputed.num_bars})."
        )

    fixed_delta_val = float(fixed_delta)
    prev_weights: dict[str, float] = {sym: 0.0 for sym in symbols}
    prev_stops: dict[str, float | None] = {sym: None for sym in symbols}
    prev_target_weights: dict[str, float] = {sym: 0.0 for sym in symbols}
    sigma_w_sq: dict[str, float] = {sym: config.sigma_w_sq_init for sym in symbols}

    oos_returns: list[float] = []
    oos_turnovers: list[float] = []
    oos_costs: list[float] = []
    oos_funding: list[float] = []
    total_rebalance_trades = 0
    total_hard_stops = 0
    total_ntz_holds = 0
    total_symbol_bars = 0
    total_friction_blocked = 0

    deltas_overall: list[float] = []
    deltas_by_symbol: dict[str, list[float]] = {sym: [] for sym in symbols}

    for t in range(num_bars):
        in_oos = t >= config.wf_warmup_bars
        is_fold_start = t == config.wf_warmup_bars
        if is_fold_start:
            prev_weights = {sym: 0.0 for sym in symbols}
            prev_stops = {sym: None for sym in symbols}

        gross_price_ret, bar_funding_ret, stop_turnover, w_drifted, stop_hits = (
            _simulate_bar_pnl_and_drift(
                t=t,
                in_oos=in_oos,
                symbols=symbols,
                prev_weights=prev_weights,
                prev_stops=prev_stops,
                aligned_bars=aligned_bars,
                aligned_funding=aligned_funding,
                config=config,
            )
        )
        total_hard_stops += stop_hits
        total_rebalance_trades += stop_hits

        target_w_t = (
            precomputed.bocpd_target_weights[t]
            if cell == "A1_STATIC"
            else precomputed.baseline_target_weights[t]
        )
        mu_net_t = precomputed.bocpd_mu_net[t] if cell == "A1_STATIC" else None
        decision_prev_weights = w_drifted if in_oos else {sym: 0.0 for sym in symbols}
        vol_steps_t = precomputed.vol_steps[t]
        ntz_res: NtzControlResult = apply_ntz_control(
            symbols=symbols,
            target_weights=target_w_t,
            prev_weights=decision_prev_weights,
            prev_target_weights=prev_target_weights,
            sigma_w_sq=sigma_w_sq,
            sigma_curr={sym: vol_steps_t[sym].sigma_curr for sym in symbols},
            sigma_prev={sym: vol_steps_t[sym].sigma_prev for sym in symbols},
            close_prices=precomputed.close_prices[t],
            cov_ann=precomputed.cov_ann[t],
            config=config,
            mu_net_by_symbol=mu_net_t,
            fixed_delta=fixed_delta_val,
        )
        sigma_w_sq = ntz_res.sigma_w_sq
        prev_target_weights = target_w_t

        if not in_oos:
            prev_weights = {sym: 0.0 for sym in symbols}
            prev_stops = {sym: None for sym in symbols}
            continue

        w_next = ntz_res.final_weights
        stops_next = ntz_res.hard_stop_prices

        for sym in symbols:
            total_symbol_bars += 1
            act = ntz_res.actions[sym]
            if act == RebalanceAction.HOLD_NTZ:
                total_ntz_holds += 1
            elif act == RebalanceAction.BLOCKED_FRICTION_GATE:
                total_friction_blocked += 1
            if collect_ntz_deltas:
                delta_val = ntz_res.ntz_deltas[sym]
                deltas_overall.append(delta_val)
                deltas_by_symbol[sym].append(delta_val)

        rebalance_turnover = 0.0
        for sym in symbols:
            dw_exec = abs(w_next[sym] - w_drifted[sym])
            rebalance_turnover += dw_exec
            if dw_exec > config.flat_weight_eps:
                total_rebalance_trades += 1

        total_bar_turnover = stop_turnover + rebalance_turnover
        total_bar_cost = config.c_eff * total_bar_turnover
        net_bar_ret = gross_price_ret + bar_funding_ret - total_bar_cost

        oos_returns.append(net_bar_ret)
        oos_turnovers.append(total_bar_turnover)
        oos_costs.append(total_bar_cost)
        oos_funding.append(bar_funding_ret)

        prev_weights = w_next
        prev_stops = stops_next

    (
        tot_ret,
        cagr,
        sharpe,
        sortino,
        max_dd,
        calmar,
        ann_turn,
        cost_bps,
        funding_pct,
    ) = _compute_metrics_from_series(
        oos_returns,
        oos_turnovers,
        oos_costs,
        oos_funding,
        config.bars_per_year,
    )
    ntz_hold_pct = (
        (_PCT_MULTIPLIER * float(total_ntz_holds) / float(total_symbol_bars))
        if total_symbol_bars > 0
        else 0.0
    )

    return Phase06CellResult(
        cell=cell,
        description=_CELL_DESCRIPTIONS[cell],
        band_mode="static",
        cost_scenario=cost_scenario,
        c_eff_bps=config.c_eff * _BPS_DIVISOR,
        delta_max=config.delta_max,
        fixed_delta=fixed_delta_val,
        oos_bars=len(oos_returns),
        total_return=tot_ret,
        cagr=cagr,
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown=max_dd,
        calmar=calmar,
        annualized_turnover=ann_turn,
        cost_drag_bps_per_year=cost_bps,
        net_funding_return_pct=funding_pct,
        total_rebalance_trades=total_rebalance_trades,
        hard_stop_count=total_hard_stops,
        ntz_hold_pct=ntz_hold_pct,
        friction_blocked_count=total_friction_blocked,
        oos_returns=tuple(oos_returns),
        ntz_deltas_overall=tuple(deltas_overall),
        ntz_deltas_by_symbol={sym: tuple(deltas_by_symbol[sym]) for sym in symbols},
    )


def _compare_phase06_cells(
    name: str,
    res_a: Phase06CellResult,
    res_b: Phase06CellResult,
    config: EngineConfig,
) -> Phase06StatisticalComparison:
    sr_diff_ann_jkm, z_jkm, p_jkm = jobson_korkie_memmel_test(
        res_a.oos_returns,
        res_b.oos_returns,
        eps=config.eps,
        bars_per_year=config.bars_per_year,
    )
    sr_diff_ann_lw, z_lw, p_lw, lag_lw = ledoit_wolf_sharpe_hac_test(
        res_a.oos_returns,
        res_b.oos_returns,
        bars_per_year=config.bars_per_year,
        eps=config.eps,
    )
    mean_diff_ann, t_nw, p_nw, lag_nw = newey_west_hac_ttest(
        res_a.oos_returns,
        res_b.oos_returns,
        eps=config.eps,
        bars_per_year=config.bars_per_year,
    )
    return Phase06StatisticalComparison(
        name=name,
        cost_scenario=res_a.cost_scenario,
        cell_a=res_a.cell,
        cell_b=res_b.cell,
        n_bars=len(res_a.oos_returns),
        sr_diff_ann_jkm=sr_diff_ann_jkm,
        z_jkm=z_jkm,
        p_jkm=p_jkm,
        sr_diff_ann_lw=sr_diff_ann_lw,
        z_lw=z_lw,
        p_lw=p_lw,
        lag_lw=lag_lw,
        mean_diff_ann=mean_diff_ann,
        t_nw=t_nw,
        p_nw=p_nw,
        lag_nw=lag_nw,
    )


def _validate_verdict_inputs(
    scalar_values: tuple[tuple[str, float], ...],
    p_values: tuple[tuple[str, float], ...],
    plateau_metrics_base: dict[float, tuple[float, float]],
) -> None:
    for label, val in scalar_values:
        if isinstance(val, bool) or not math.isfinite(val):
            raise NumericalInstabilityError(f"{label} must be finite, got {val!r}.")
    for label, p_val in p_values:
        if isinstance(p_val, bool) or not math.isfinite(p_val) or not (0.0 <= p_val <= 1.0):
            raise NumericalInstabilityError(
                f"{label} must be finite and lie in [0, 1], got {p_val!r}."
            )
    for delta_key in _FINE_DELTA_GRID:
        if delta_key not in plateau_metrics_base:
            raise NumericalInstabilityError(
                f"plateau_metrics_base missing required grid key {delta_key}."
            )
        pair = plateau_metrics_base[delta_key]
        if len(pair) != 2:
            raise NumericalInstabilityError(
                f"plateau_metrics_base[{delta_key}] must be (sharpe, cagr), got {pair!r}."
            )
        sharpe_val, cagr_val = pair
        if (
            isinstance(sharpe_val, bool)
            or isinstance(cagr_val, bool)
            or not math.isfinite(sharpe_val)
            or not math.isfinite(cagr_val)
        ):
            raise NumericalInstabilityError(
                f"plateau_metrics_base[{delta_key}] must contain finite floats, got {pair!r}."
            )


def evaluate_phase06_verdict(
    *,
    plateau_metrics_base: dict[float, tuple[float, float]],
    sharpe_a1_base: float,
    sharpe_a1_stress: float,
    sharpe_b1_base: float,
    sharpe_b1_stress: float,
    cagr_b1_stress: float,
    sharpe_a1_static_base: float,
    maxdd_a1_base: float,
    maxdd_a1_static_base: float,
    sharpe_a1_static_stress: float,
    maxdd_a1_stress: float,
    maxdd_a1_static_stress: float,
    z_jkm_base: float,
    p_jkm_base: float,
    z_lw_base: float,
    p_lw_base: float,
    z_jkm_stress: float,
    p_jkm_stress: float,
    z_lw_stress: float,
    p_lw_stress: float,
) -> tuple[Phase06VerdictCode, dict[str, object]]:
    """Evaluate frozen Phase 0.6 algorithmic cold verdict rules from Section 6.4."""
    _validate_verdict_inputs(
        scalar_values=(
            ("sharpe_a1_base", sharpe_a1_base),
            ("sharpe_a1_stress", sharpe_a1_stress),
            ("sharpe_b1_base", sharpe_b1_base),
            ("sharpe_b1_stress", sharpe_b1_stress),
            ("cagr_b1_stress", cagr_b1_stress),
            ("sharpe_a1_static_base", sharpe_a1_static_base),
            ("maxdd_a1_base", maxdd_a1_base),
            ("maxdd_a1_static_base", maxdd_a1_static_base),
            ("sharpe_a1_static_stress", sharpe_a1_static_stress),
            ("maxdd_a1_stress", maxdd_a1_stress),
            ("maxdd_a1_static_stress", maxdd_a1_static_stress),
            ("z_jkm_base", z_jkm_base),
            ("z_lw_base", z_lw_base),
            ("z_jkm_stress", z_jkm_stress),
            ("z_lw_stress", z_lw_stress),
        ),
        p_values=(
            ("p_jkm_base", p_jkm_base),
            ("p_lw_base", p_lw_base),
            ("p_jkm_stress", p_jkm_stress),
            ("p_lw_stress", p_lw_stress),
        ),
        plateau_metrics_base=plateau_metrics_base,
    )

    plateau_passing_count = sum(
        1
        for d in _FINE_DELTA_GRID
        if plateau_metrics_base[d][0] >= _PLATEAU_MIN_SHARPE and plateau_metrics_base[d][1] > 0.0
    )
    plateau_count_ok = plateau_passing_count >= _PLATEAU_MIN_PASSING
    neighbor_012_ok = plateau_metrics_base[_NEIGHBOR_DELTAS[0]][0] >= _PLATEAU_MIN_SHARPE
    neighbor_018_ok = plateau_metrics_base[_NEIGHBOR_DELTAS[1]][0] >= _PLATEAU_MIN_SHARPE
    plateau_passed = plateau_count_ok and neighbor_012_ok and neighbor_018_ok

    a1_beats_b1_sig_base = (
        z_lw_base > 0.0
        and p_lw_base < _ALPHA_STAT_SIGNIFICANCE
        and z_jkm_base > 0.0
        and p_jkm_base < _ALPHA_STAT_SIGNIFICANCE
    )
    a1_beats_b1_sig_stress = (
        z_lw_stress > 0.0
        and p_lw_stress < _ALPHA_STAT_SIGNIFICANCE
        and z_jkm_stress > 0.0
        and p_jkm_stress < _ALPHA_STAT_SIGNIFICANCE
    )
    a1_beats_b1_sig_both = a1_beats_b1_sig_base and a1_beats_b1_sig_stress

    static_parity_sr_base = sharpe_a1_static_base >= sharpe_a1_base - _STATIC_PARITY_SHARPE_TOL
    static_parity_dd_base = maxdd_a1_static_base <= maxdd_a1_base + _STATIC_PARITY_MAXDD_TOL
    static_parity_sr_stress = (
        sharpe_a1_static_stress >= sharpe_a1_stress - _STATIC_PARITY_SHARPE_TOL
    )
    static_parity_dd_stress = maxdd_a1_static_stress <= maxdd_a1_stress + _STATIC_PARITY_MAXDD_TOL
    static_parity_both = (
        static_parity_sr_base
        and static_parity_dd_base
        and static_parity_sr_stress
        and static_parity_dd_stress
    )

    baseline_simplify_ok = (
        sharpe_b1_base >= sharpe_a1_base - _BASELINE_SIMPLIFY_SHARPE_TOL
        and sharpe_b1_stress >= sharpe_a1_stress - _BASELINE_SIMPLIFY_SHARPE_TOL
        and sharpe_b1_stress > _MIN_BASELINE_STRESS_SHARPE
        and cagr_b1_stress > 0.0
    )

    a1_viability_base_ok = sharpe_a1_base > _MIN_A1_VIABLE_BASE_SHARPE
    a1_viability_stress_ok = sharpe_a1_stress > _MIN_A1_VIABLE_STRESS_SHARPE
    a1_margin_base_ok = sharpe_a1_base > sharpe_b1_base + _A1_PROMOTE_SHARPE_MARGIN
    a1_margin_stress_ok = sharpe_a1_stress > sharpe_b1_stress + _A1_PROMOTE_SHARPE_MARGIN

    if not plateau_passed:
        verdict: Phase06VerdictCode = "FRAGILE_KNIFE_EDGE_DISCARD"
    elif baseline_simplify_ok:
        verdict = "SIMPLIFY_TO_BASELINE_NTZ"
    elif a1_beats_b1_sig_both and static_parity_both:
        verdict = "SIMPLIFY_TO_STATIC_BAND"
    elif (
        a1_viability_base_ok
        and a1_viability_stress_ok
        and a1_margin_base_ok
        and a1_margin_stress_ok
        and a1_beats_b1_sig_both
        and (not static_parity_both)
    ):
        verdict = "PROMOTE_BOCPD_KALMAN_NTZ"
    else:
        verdict = "HOLD_INVESTIGATE"

    promotion_checks: tuple[tuple[str, bool], ...] = (
        ("plateau_count_ok", plateau_count_ok),
        ("neighbor_012_ok", neighbor_012_ok),
        ("neighbor_018_ok", neighbor_018_ok),
        ("a1_viability_base_ok", a1_viability_base_ok),
        ("a1_viability_stress_ok", a1_viability_stress_ok),
        ("a1_margin_base_ok", a1_margin_base_ok),
        ("a1_margin_stress_ok", a1_margin_stress_ok),
        ("a1_beats_b1_sig_base", a1_beats_b1_sig_base),
        ("a1_beats_b1_sig_stress", a1_beats_b1_sig_stress),
        ("not_static_parity_both", not static_parity_both),
    )
    failed_criteria = [label for label, passed in promotion_checks if not passed]

    criteria: dict[str, object] = {
        "plateau_passing_count": plateau_passing_count,
        "plateau_count_ok": plateau_count_ok,
        "neighbor_012_ok": neighbor_012_ok,
        "neighbor_018_ok": neighbor_018_ok,
        "plateau_passed": plateau_passed,
        "a1_beats_b1_sig_base": a1_beats_b1_sig_base,
        "a1_beats_b1_sig_stress": a1_beats_b1_sig_stress,
        "a1_beats_b1_sig_both": a1_beats_b1_sig_both,
        "static_parity_sr_base": static_parity_sr_base,
        "static_parity_dd_base": static_parity_dd_base,
        "static_parity_sr_stress": static_parity_sr_stress,
        "static_parity_dd_stress": static_parity_dd_stress,
        "static_parity_both": static_parity_both,
        "baseline_simplify_ok": baseline_simplify_ok,
        "a1_viability_base_ok": a1_viability_base_ok,
        "a1_viability_stress_ok": a1_viability_stress_ok,
        "a1_margin_base_ok": a1_margin_base_ok,
        "a1_margin_stress_ok": a1_margin_stress_ok,
        "failed_criteria": failed_criteria,
        "metrics": {
            "plateau_metrics_base": {
                str(d): {
                    "sharpe": plateau_metrics_base[d][0],
                    "cagr": plateau_metrics_base[d][1],
                }
                for d in _FINE_DELTA_GRID
            },
            "sharpe_a1_base": sharpe_a1_base,
            "sharpe_a1_stress": sharpe_a1_stress,
            "sharpe_b1_base": sharpe_b1_base,
            "sharpe_b1_stress": sharpe_b1_stress,
            "cagr_b1_stress": cagr_b1_stress,
            "sharpe_a1_static_base": sharpe_a1_static_base,
            "maxdd_a1_base": maxdd_a1_base,
            "maxdd_a1_static_base": maxdd_a1_static_base,
            "sharpe_a1_static_stress": sharpe_a1_static_stress,
            "maxdd_a1_stress": maxdd_a1_stress,
            "maxdd_a1_static_stress": maxdd_a1_static_stress,
            "z_jkm_base": z_jkm_base,
            "p_jkm_base": p_jkm_base,
            "z_lw_base": z_lw_base,
            "p_lw_base": p_lw_base,
            "z_jkm_stress": z_jkm_stress,
            "p_jkm_stress": p_jkm_stress,
            "z_lw_stress": z_lw_stress,
            "p_lw_stress": p_lw_stress,
        },
    }
    return verdict, criteria


def compute_annual_breakdown(
    aligned_bars: dict[str, list[CandleBar]],
    config: EngineConfig,
    cell_results_base: dict[Phase06CellId, Phase06CellResult],
) -> tuple[AnnualRegimeBreakdown, ...]:
    """Compute calendar-year OOS strategy metrics and spot returns across OOS bars."""
    symbols = config.symbols
    if set(aligned_bars.keys()) != set(symbols):
        raise RiskGateViolationError("aligned_bars keys must match config.symbols.")
    num_bars = len(aligned_bars[symbols[0]])
    if num_bars < 2:
        raise RiskGateViolationError(f"At least 2 aligned bars required, got {num_bars}.")
    for sym in symbols:
        if len(aligned_bars[sym]) != num_bars:
            raise RiskGateViolationError(f"Misaligned bar length for {sym}: expected {num_bars}.")
    if config.wf_warmup_bars < 1 or config.wf_warmup_bars >= num_bars:
        raise RiskGateViolationError(
            f"Continuous OOS warmup ({config.wf_warmup_bars}) invalid for {num_bars} bars."
        )

    expected_oos_bars = num_bars - config.wf_warmup_bars
    for cell in _ANNUAL_BREAKDOWN_CELLS:
        if cell not in cell_results_base:
            raise RiskGateViolationError(
                f"cell_results_base missing required cell {cell!r} for annual breakdown."
            )
        if len(cell_results_base[cell].oos_returns) != expected_oos_bars:
            raise RiskGateViolationError(
                f"Cell {cell!r} oos_returns length ({len(cell_results_base[cell].oos_returns)}) "
                f"does not match expected OOS bars ({expected_oos_bars})."
            )

    ref_bars = aligned_bars[symbols[0]]
    year_ranges: list[tuple[int, int, int]] = []
    cur_year: int | None = None
    cur_first_t = config.wf_warmup_bars
    for t in range(config.wf_warmup_bars, num_bars):
        bar_year = datetime.fromtimestamp(ref_bars[t].open_time_ms / 1000.0, tz=UTC).year
        if cur_year is None:
            cur_year = bar_year
            cur_first_t = t
        elif bar_year != cur_year:
            year_ranges.append((cur_year, cur_first_t, t - 1))
            cur_year = bar_year
            cur_first_t = t
    if cur_year is not None:
        year_ranges.append((cur_year, cur_first_t, num_bars - 1))

    breakdowns: list[AnnualRegimeBreakdown] = []
    for year, first_t, last_t in year_ranges:
        idx_start = first_t - config.wf_warmup_bars
        idx_end = last_t - config.wf_warmup_bars + 1
        n_year_bars = idx_end - idx_start
        zeros = [0.0] * n_year_bars

        strategies: dict[str, dict[str, float]] = {}
        for cell in _ANNUAL_BREAKDOWN_CELLS:
            ret_slice = list(cell_results_base[cell].oos_returns[idx_start:idx_end])
            tot_ret, cagr, sharpe, _sortino, max_dd, _calmar, _turn, _cost, _fund = (
                _compute_metrics_from_series(
                    ret_slice,
                    zeros,
                    zeros,
                    zeros,
                    config.bars_per_year,
                )
            )
            strategies[cell] = {
                "total_return": tot_ret,
                "cagr": cagr,
                "sharpe": sharpe,
                "max_drawdown": max_dd,
            }

        asset_spot_returns: dict[str, float] = {}
        for sym in symbols:
            base_close = aligned_bars[sym][first_t - 1].close
            end_close = aligned_bars[sym][last_t].close
            if not math.isfinite(base_close) or not math.isfinite(end_close) or base_close <= 0.0:
                raise NumericalInstabilityError(
                    f"Invalid close price computing spot return for {sym} in {year}."
                )
            asset_spot_returns[sym] = (end_close / base_close) - 1.0

        breakdowns.append(
            AnnualRegimeBreakdown(
                year=year,
                bars=n_year_bars,
                start_utc=_format_utc(ref_bars[first_t].open_time_ms),
                end_utc=_format_utc(ref_bars[last_t].close_time_ms),
                strategies=strategies,
                asset_spot_returns=asset_spot_returns,
            )
        )

    return tuple(breakdowns)


def _build_fine_plateau_point(
    cell: Literal["A1", "A1_STATIC"],
    cost_scenario: CostScenario,
    delta_value: float,
    res: AblationCellResult | Phase06CellResult,
    delta_min: float,
    delta_max: float,
) -> FinePlateauPoint:
    sat_overall = compute_ntz_saturation_stats(
        res.ntz_deltas_overall,
        delta_min,
        delta_max,
    )
    return FinePlateauPoint(
        cell=cell,
        cost_scenario=cost_scenario,
        delta_value=delta_value,
        cagr=res.cagr,
        sharpe=res.sharpe,
        sortino=res.sortino,
        max_drawdown=res.max_drawdown,
        calmar=res.calmar,
        annualized_turnover=res.annualized_turnover,
        cost_drag_bps_per_year=res.cost_drag_bps_per_year,
        total_rebalance_trades=res.total_rebalance_trades,
        hard_stop_count=res.hard_stop_count,
        ntz_hold_pct=res.ntz_hold_pct,
        pct_at_ceiling=sat_overall["pct_at_ceiling"],
        saturation_overall=sat_overall,
    )


def run_phase06_audit(
    aligned_times: list[int],
    aligned_bars: dict[str, list[CandleBar]],
    aligned_funding: dict[str, list[list[FundingRateRecord]]],
    funding_intervals: dict[str, int],
    *,
    base_config: EngineConfig | None = None,
    stress_bps: float = _DEFAULT_STRESS_BPS,
    static_delta: float = _DEFAULT_STATIC_DELTA,
    fine_delta_grid: tuple[float, ...] = _FINE_DELTA_GRID,
    years: float = _DEFAULT_YEARS,
    cache_db: Path | str = _DEFAULT_CACHE_DB,
) -> Phase06AuditReport:
    """Execute full Phase 0.6 5-year OOS audit, fine plateau, stats, and verdict."""
    if isinstance(stress_bps, bool) or not math.isfinite(stress_bps) or stress_bps < 0.0:
        raise RiskGateViolationError(
            f"stress_bps must be finite and non-negative, got {stress_bps!r}."
        )
    if isinstance(static_delta, bool) or not math.isfinite(static_delta) or static_delta <= 0.0:
        raise NumericalInstabilityError(
            f"static_delta must be finite and positive, got {static_delta!r}."
        )
    if isinstance(years, bool) or not math.isfinite(years) or years <= 0.0:
        raise RiskGateViolationError(f"years must be finite and positive, got {years!r}.")
    if not fine_delta_grid:
        raise RiskGateViolationError("fine_delta_grid must be non-empty.")

    config = base_config if base_config is not None else EngineConfig()
    for d_val in fine_delta_grid:
        if isinstance(d_val, bool) or not math.isfinite(d_val) or d_val < config.delta_min:
            raise RiskGateViolationError(
                f"fine_delta_grid values must be finite and >= delta_min ({config.delta_min}), "
                f"got {d_val!r}."
            )

    coverage = audit_data_coverage(aligned_times, aligned_bars, aligned_funding, config)
    precomputed = precompute_ablation_inputs(
        aligned_bars=aligned_bars,
        aligned_funding=aligned_funding,
        funding_intervals=funding_intervals,
        config=config,
    )

    stress_cfg = replace(
        config,
        extra_cost_rate=config.extra_cost_rate + (stress_bps / _BPS_DIVISOR),
    )
    cost_configs: tuple[tuple[CostScenario, EngineConfig], ...] = (
        ("base", config),
        ("stress", stress_cfg),
    )

    continuous_results: list[Phase06CellResult] = []
    continuous_map: dict[tuple[Phase06CellId, CostScenario], Phase06CellResult] = {}

    for scenario, cfg in cost_configs:
        for cell in _CELL_ORDER:
            collect_deltas = scenario == "base" and cell in (
                "A1",
                "A1_STATIC",
                "B1",
                "B1_STATIC",
            )
            if cell in ("A1_STATIC", "B1_STATIC"):
                static_cell: Literal["A1_STATIC", "B1_STATIC"] = (
                    "A1_STATIC" if cell == "A1_STATIC" else "B1_STATIC"
                )
                cell_res = run_static_band_continuous_oos(
                    cell=static_cell,
                    cost_scenario=scenario,
                    aligned_bars=aligned_bars,
                    aligned_funding=aligned_funding,
                    config=cfg,
                    precomputed=precomputed,
                    fixed_delta=static_delta,
                    collect_ntz_deltas=collect_deltas,
                )
            else:
                ab_cell = _as_ablation_cell_id(cell)
                band_mode: Literal["cubic", "none"] = (
                    "cubic" if ab_cell in ("A1", "B1") else "none"
                )
                ab_res = run_ablation_cell(
                    cell=ab_cell,
                    eval_mode="continuous_oos",
                    cost_scenario=scenario,
                    aligned_bars=aligned_bars,
                    aligned_funding=aligned_funding,
                    config=cfg,
                    precomputed=precomputed,
                    collect_ntz_deltas=collect_deltas,
                )
                cell_res = _wrap_ablation_cell(ab_res, band_mode=band_mode)
            continuous_results.append(cell_res)
            continuous_map[(cell, scenario)] = cell_res

    comparisons: list[Phase06StatisticalComparison] = []
    comparison_map: dict[
        tuple[Phase06CellId, Phase06CellId, CostScenario],
        Phase06StatisticalComparison,
    ] = {}
    for cell_a, cell_b in _COMPARISON_PAIRS:
        for scenario, cfg in cost_configs:
            comp = _compare_phase06_cells(
                name=f"{cell_a} vs {cell_b} (continuous_oos, {scenario})",
                res_a=continuous_map[(cell_a, scenario)],
                res_b=continuous_map[(cell_b, scenario)],
                config=cfg,
            )
            comparisons.append(comp)
            comparison_map[(cell_a, cell_b, scenario)] = comp

    fine_plateau_results: list[FinePlateauPoint] = []
    for scenario, cfg in cost_configs:
        for delta_val in fine_delta_grid:
            d_float = float(delta_val)
            d_cfg = replace(cfg, delta_max=d_float)
            a1_res = run_ablation_cell(
                cell="A1",
                eval_mode="continuous_oos",
                cost_scenario=scenario,
                aligned_bars=aligned_bars,
                aligned_funding=aligned_funding,
                config=d_cfg,
                precomputed=precomputed,
                collect_ntz_deltas=True,
            )
            fine_plateau_results.append(
                _build_fine_plateau_point(
                    cell="A1",
                    cost_scenario=scenario,
                    delta_value=d_float,
                    res=a1_res,
                    delta_min=d_cfg.delta_min,
                    delta_max=d_cfg.delta_max,
                )
            )

            st_res = run_static_band_continuous_oos(
                cell="A1_STATIC",
                cost_scenario=scenario,
                aligned_bars=aligned_bars,
                aligned_funding=aligned_funding,
                config=cfg,
                precomputed=precomputed,
                fixed_delta=d_float,
                collect_ntz_deltas=True,
            )
            fine_plateau_results.append(
                _build_fine_plateau_point(
                    cell="A1_STATIC",
                    cost_scenario=scenario,
                    delta_value=d_float,
                    res=st_res,
                    delta_min=cfg.delta_min,
                    delta_max=d_float,
                )
            )

    base_cell_map: dict[Phase06CellId, Phase06CellResult] = {
        cell: continuous_map[(cell, "base")] for cell in _ANNUAL_BREAKDOWN_CELLS
    }
    annual_breakdown = compute_annual_breakdown(aligned_bars, config, base_cell_map)

    plateau_metrics_base: dict[float, tuple[float, float]] = {
        pt.delta_value: (pt.sharpe, pt.cagr)
        for pt in fine_plateau_results
        if pt.cell == "A1" and pt.cost_scenario == "base"
    }
    a1_base = continuous_map[("A1", "base")]
    a1_stress = continuous_map[("A1", "stress")]
    b1_base = continuous_map[("B1", "base")]
    b1_stress = continuous_map[("B1", "stress")]
    a1_st_base = continuous_map[("A1_STATIC", "base")]
    a1_st_stress = continuous_map[("A1_STATIC", "stress")]
    comp_a1_b1_base = comparison_map[("A1", "B1", "base")]
    comp_a1_b1_stress = comparison_map[("A1", "B1", "stress")]

    verdict, verdict_criteria = evaluate_phase06_verdict(
        plateau_metrics_base=plateau_metrics_base,
        sharpe_a1_base=a1_base.sharpe,
        sharpe_a1_stress=a1_stress.sharpe,
        sharpe_b1_base=b1_base.sharpe,
        sharpe_b1_stress=b1_stress.sharpe,
        cagr_b1_stress=b1_stress.cagr,
        sharpe_a1_static_base=a1_st_base.sharpe,
        maxdd_a1_base=a1_base.max_drawdown,
        maxdd_a1_static_base=a1_st_base.max_drawdown,
        sharpe_a1_static_stress=a1_st_stress.sharpe,
        maxdd_a1_stress=a1_stress.max_drawdown,
        maxdd_a1_static_stress=a1_st_stress.max_drawdown,
        z_jkm_base=comp_a1_b1_base.z_jkm,
        p_jkm_base=comp_a1_b1_base.p_jkm,
        z_lw_base=comp_a1_b1_base.z_lw,
        p_lw_base=comp_a1_b1_base.p_lw,
        z_jkm_stress=comp_a1_b1_stress.z_jkm,
        p_jkm_stress=comp_a1_b1_stress.p_jkm,
        z_lw_stress=comp_a1_b1_stress.z_lw,
        p_lw_stress=comp_a1_b1_stress.p_lw,
    )

    return Phase06AuditReport(
        years=years,
        cache_db=str(cache_db),
        symbols=config.symbols,
        interval=config.interval,
        wf_warmup_bars=config.wf_warmup_bars,
        coverage=coverage,
        continuous_oos_results=tuple(continuous_results),
        comparisons=tuple(comparisons),
        fine_plateau_results=tuple(fine_plateau_results),
        annual_breakdown=annual_breakdown,
        verdict=verdict,
        verdict_criteria=verdict_criteria,
    )


def _gap_to_dict(gap: GapRecord) -> dict[str, object]:
    return {
        "prev_open_ms": gap.prev_open_ms,
        "next_open_ms": gap.next_open_ms,
        "prev_open_utc": gap.prev_open_utc,
        "next_open_utc": gap.next_open_utc,
        "missing_bars": gap.missing_bars,
        "delta_hours": gap.delta_hours,
    }


def _coverage_to_dict(cov: DataCoverageReport) -> dict[str, object]:
    return {
        "aligned_start_ms": cov.aligned_start_ms,
        "aligned_end_ms": cov.aligned_end_ms,
        "aligned_start_utc": cov.aligned_start_utc,
        "aligned_end_utc": cov.aligned_end_utc,
        "oos_start_ms": cov.oos_start_ms,
        "oos_end_ms": cov.oos_end_ms,
        "oos_start_utc": cov.oos_start_utc,
        "oos_end_utc": cov.oos_end_utc,
        "total_aligned_bars": cov.total_aligned_bars,
        "oos_bars": cov.oos_bars,
        "oos_years": cov.oos_years,
        "gap_count": cov.gap_count,
        "total_missing_bars": cov.total_missing_bars,
        "gaps": [_gap_to_dict(g) for g in cov.gaps],
        "aligned_funding_records_by_symbol": dict(cov.aligned_funding_records_by_symbol),
        "oos_funding_records_by_symbol": dict(cov.oos_funding_records_by_symbol),
    }


def _cell_result_to_dict(res: Phase06CellResult) -> dict[str, object]:
    return {
        "cell": res.cell,
        "description": res.description,
        "band_mode": res.band_mode,
        "cost_scenario": res.cost_scenario,
        "c_eff_bps": res.c_eff_bps,
        "delta_max": res.delta_max,
        "fixed_delta": res.fixed_delta,
        "oos_bars": res.oos_bars,
        "total_return": res.total_return,
        "cagr": res.cagr,
        "sharpe": res.sharpe,
        "sortino": res.sortino,
        "max_drawdown": res.max_drawdown,
        "calmar": res.calmar,
        "annualized_turnover": res.annualized_turnover,
        "cost_drag_bps_per_year": res.cost_drag_bps_per_year,
        "net_funding_return_pct": res.net_funding_return_pct,
        "total_rebalance_trades": res.total_rebalance_trades,
        "hard_stop_count": res.hard_stop_count,
        "ntz_hold_pct": res.ntz_hold_pct,
        "friction_blocked_count": res.friction_blocked_count,
    }


def _comparison_to_dict(comp: Phase06StatisticalComparison) -> dict[str, object]:
    return {
        "name": comp.name,
        "cost_scenario": comp.cost_scenario,
        "cell_a": comp.cell_a,
        "cell_b": comp.cell_b,
        "n_bars": comp.n_bars,
        "sr_diff_ann_jkm": comp.sr_diff_ann_jkm,
        "z_jkm": comp.z_jkm,
        "p_jkm": comp.p_jkm,
        "sr_diff_ann_lw": comp.sr_diff_ann_lw,
        "z_lw": comp.z_lw,
        "p_lw": comp.p_lw,
        "lag_lw": comp.lag_lw,
        "mean_diff_ann": comp.mean_diff_ann,
        "t_nw": comp.t_nw,
        "p_nw": comp.p_nw,
        "lag_nw": comp.lag_nw,
    }


def _fine_plateau_to_dict(pt: FinePlateauPoint) -> dict[str, object]:
    return {
        "cell": pt.cell,
        "cost_scenario": pt.cost_scenario,
        "delta_value": pt.delta_value,
        "cagr": pt.cagr,
        "sharpe": pt.sharpe,
        "sortino": pt.sortino,
        "max_drawdown": pt.max_drawdown,
        "calmar": pt.calmar,
        "annualized_turnover": pt.annualized_turnover,
        "cost_drag_bps_per_year": pt.cost_drag_bps_per_year,
        "total_rebalance_trades": pt.total_rebalance_trades,
        "hard_stop_count": pt.hard_stop_count,
        "ntz_hold_pct": pt.ntz_hold_pct,
        "pct_at_ceiling": pt.pct_at_ceiling,
        "saturation_overall": dict(pt.saturation_overall),
    }


def _annual_to_dict(item: AnnualRegimeBreakdown) -> dict[str, object]:
    return {
        "year": item.year,
        "bars": item.bars,
        "start_utc": item.start_utc,
        "end_utc": item.end_utc,
        "strategies": item.strategies,
        "asset_spot_returns": item.asset_spot_returns,
    }


def report_to_dict(report: Phase06AuditReport) -> dict[str, object]:
    """Serialize Phase 0.6 long-horizon audit report into a JSON-compatible dictionary."""
    return {
        "years": report.years,
        "cache_db": report.cache_db,
        "symbols": list(report.symbols),
        "interval": report.interval,
        "wf_warmup_bars": report.wf_warmup_bars,
        "coverage": _coverage_to_dict(report.coverage),
        "continuous_oos": [_cell_result_to_dict(r) for r in report.continuous_oos_results],
        "comparisons": [_comparison_to_dict(c) for c in report.comparisons],
        "fine_plateau": [_fine_plateau_to_dict(p) for p in report.fine_plateau_results],
        "annual_breakdown": [_annual_to_dict(a) for a in report.annual_breakdown],
        "verdict": report.verdict,
        "verdict_criteria": report.verdict_criteria,
    }


def _format_coverage_section(report: Phase06AuditReport) -> str:
    cov = report.coverage
    lines = [
        f"Phase 0.6 Long-Horizon Audit (years={report.years:.2f}, cache={report.cache_db})",
        f"Aligned Window: {cov.aligned_start_utc} -> {cov.aligned_end_utc} "
        f"({cov.total_aligned_bars} bars)",
        f"OOS Window:     {cov.oos_start_utc} -> {cov.oos_end_utc} "
        f"({cov.oos_bars} bars, {cov.oos_years:.2f} yrs)",
        f"Gaps:           count={cov.gap_count}, total_missing_bars={cov.total_missing_bars}",
        "Aligned Funding Counts: "
        + ", ".join(
            f"{sym}={cov.aligned_funding_records_by_symbol[sym]}" for sym in report.symbols
        ),
        "OOS Funding Counts:     "
        + ", ".join(f"{sym}={cov.oos_funding_records_by_symbol[sym]}" for sym in report.symbols),
    ]
    if cov.gaps:
        lines.append("Gap Inventory:")
        for gap in cov.gaps:
            lines.append(
                f"  {gap.prev_open_utc} -> {gap.next_open_utc} | "
                f"missing={gap.missing_bars} | delta_hours={gap.delta_hours:.2f}"
            )
    return "\n".join(lines)


def _format_cell_table(results: tuple[Phase06CellResult, ...]) -> str:
    header = (
        f"{'Cell':<9} | {'Band':<6} | {'Cost':<6} | {'Bars':>5} | "
        f"{'CAGR':>7} | {'Sharpe':>6} | {'Sortino':>7} | {'MaxDD':>7} | "
        f"{'Calmar':>6} | {'Turn/yr':>7} | {'CostBps':>7} | {'Fund%':>6} | "
        f"{'Trades':>6} | {'Stops':>5} | {'NTZ%':>6}"
    )
    sep = "-" * len(header)
    lines = ["Continuous OOS Results (bar 540 -> end, liquidate_fold_end=False)", header, sep]
    for r in results:
        lines.append(
            f"{r.cell:<9} | {r.band_mode:<6} | {r.cost_scenario:<6} | {r.oos_bars:>5d} | "
            f"{r.cagr * _PCT_MULTIPLIER:>6.2f}% | {r.sharpe:>6.2f} | {r.sortino:>7.2f} | "
            f"{r.max_drawdown * _PCT_MULTIPLIER:>6.2f}% | {r.calmar:>6.2f} | "
            f"{r.annualized_turnover:>7.2f} | {r.cost_drag_bps_per_year:>7.1f} | "
            f"{r.net_funding_return_pct:>5.2f}% | {r.total_rebalance_trades:>6d} | "
            f"{r.hard_stop_count:>5d} | {r.ntz_hold_pct:>5.1f}%"
        )
    return "\n".join(lines)


def _format_comparisons_table(comparisons: tuple[Phase06StatisticalComparison, ...]) -> str:
    header = (
        f"{'Comparison':<48} | {'N':>5} | {'dSR_JKM':>8} | {'z_JKM':>7} | "
        f"{'p_JKM':>7} | {'dSR_LW':>8} | {'z_LW':>7} | {'p_LW':>7} | {'L_LW':>4} | "
        f"{'dMean':>7} | {'t_NW':>7} | {'p_NW':>7}"
    )
    sep = "-" * len(header)
    lines = ["Statistical Significance Tests (JKM, Ledoit-Wolf HAC, Newey-West HAC)", header, sep]
    for c in comparisons:
        lines.append(
            f"{c.name:<48} | {c.n_bars:>5d} | {c.sr_diff_ann_jkm:>8.4f} | {c.z_jkm:>7.3f} | "
            f"{c.p_jkm:>7.4f} | {c.sr_diff_ann_lw:>8.4f} | {c.z_lw:>7.3f} | "
            f"{c.p_lw:>7.4f} | {c.lag_lw:>4d} | {c.mean_diff_ann * _PCT_MULTIPLIER:>6.2f}% | "
            f"{c.t_nw:>7.3f} | {c.p_nw:>7.4f}"
        )
    return "\n".join(lines)


def _format_fine_plateau_table(points: tuple[FinePlateauPoint, ...]) -> str:
    header = (
        f"{'Cell':<9} | {'Cost':<6} | {'Delta':>6} | {'CAGR':>7} | {'Sharpe':>6} | "
        f"{'Sortino':>7} | {'MaxDD':>7} | {'Calmar':>6} | {'Turn/yr':>7} | "
        f"{'Trades':>6} | {'NTZ%':>6} | {'Ceil%':>6}"
    )
    sep = "-" * len(header)
    lines = ["Fine Delta Plateau (continuous_oos)", header, sep]
    for pt in points:
        lines.append(
            f"{pt.cell:<9} | {pt.cost_scenario:<6} | {pt.delta_value:>6.2f} | "
            f"{pt.cagr * _PCT_MULTIPLIER:>6.2f}% | {pt.sharpe:>6.2f} | {pt.sortino:>7.2f} | "
            f"{pt.max_drawdown * _PCT_MULTIPLIER:>6.2f}% | {pt.calmar:>6.2f} | "
            f"{pt.annualized_turnover:>7.2f} | {pt.total_rebalance_trades:>6d} | "
            f"{pt.ntz_hold_pct:>5.1f}% | {pt.pct_at_ceiling:>5.1f}%"
        )
    return "\n".join(lines)


def _format_annual_breakdown_table(
    breakdowns: tuple[AnnualRegimeBreakdown, ...],
    symbols: tuple[str, ...],
) -> str:
    lines = ["Annual Regime Breakdown (base continuous_oos)"]
    for yr in breakdowns:
        strat_parts = [
            (
                f"{cell}(Ret={yr.strategies[cell]['total_return'] * _PCT_MULTIPLIER:.1f}%, "
                f"SR={yr.strategies[cell]['sharpe']:.2f}, "
                f"DD={yr.strategies[cell]['max_drawdown'] * _PCT_MULTIPLIER:.1f}%)"
            )
            for cell in _ANNUAL_BREAKDOWN_CELLS
        ]
        spot_parts = [
            f"{sym}={yr.asset_spot_returns[sym] * _PCT_MULTIPLIER:.1f}%"
            for sym in symbols
        ]
        lines.append(
            f"  {yr.year} ({yr.bars:>4d} bars, {yr.start_utc} -> {yr.end_utc}): "
            + " | ".join(strat_parts)
            + " || Spot: "
            + ", ".join(spot_parts)
        )
    return "\n".join(lines)


def format_phase06_report(report: Phase06AuditReport) -> str:
    """Format full Phase 0.6 long-horizon audit tables and verdict as plain ASCII text."""
    failed = report.verdict_criteria.get("failed_criteria")
    verdict_line = f"PHASE 0.6 COLD VERDICT: {report.verdict}"
    if isinstance(failed, list) and failed:
        verdict_line = f"{verdict_line} (failed: {', '.join(str(x) for x in failed)})"

    sections = [
        _format_coverage_section(report),
        "",
        _format_cell_table(report.continuous_oos_results),
        "",
        _format_comparisons_table(report.comparisons),
        "",
        _format_fine_plateau_table(report.fine_plateau_results),
        "",
        _format_annual_breakdown_table(report.annual_breakdown, report.symbols),
        "",
        verdict_line,
    ]
    return "\n".join(sections)


def main(argv: list[str] | None = None) -> int:
    """Run Phase 0.6 5-year OOS audit CLI and persist UTF-8 LF JSON report."""
    parser = argparse.ArgumentParser(
        description="Run Phase 0.6 5-year OOS audit, fine plateau, and statistical tests."
    )
    parser.add_argument("--years", type=float, default=_DEFAULT_YEARS)
    parser.add_argument("--cache-db", type=Path, default=_DEFAULT_CACHE_DB)
    parser.add_argument("--offline-cache-only", action="store_true", default=False)
    parser.add_argument("--output-json", type=Path, default=_DEFAULT_OUTPUT_JSON)
    args = parser.parse_args(argv)

    config = EngineConfig()
    aligned_times, aligned_bars, aligned_funding, funding_intervals = load_aligned_market_data(
        cache_db=args.cache_db,
        config=config,
        offline_cache_only=args.offline_cache_only,
        years=args.years,
    )
    report = run_phase06_audit(
        aligned_times=aligned_times,
        aligned_bars=aligned_bars,
        aligned_funding=aligned_funding,
        funding_intervals=funding_intervals,
        base_config=config,
        years=args.years,
        cache_db=args.cache_db,
    )
    print(format_phase06_report(report))

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = report_to_dict(report)
        args.output_json.write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
