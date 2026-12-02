"""Phase 0.5 2x2 factorial ablation, continuous OOS, NTZ saturation, and significance harness."""

import argparse
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from bocpd_kalman_ntz.app.backtest_walkforward import (
    FoldMetrics,
    MarketDataCache,
    _compute_metrics_from_series,
    align_market_data,
    build_purged_folds,
    sync_historical_data,
)
from bocpd_kalman_ntz.domain.config import EngineConfig
from bocpd_kalman_ntz.domain.errors import (
    NumericalInstabilityError,
    RiskGateViolationError,
    StateCorruptionError,
)
from bocpd_kalman_ntz.domain.types import (
    BaselineAssetState,
    BocpdState,
    CandleBar,
    CovarianceState,
    FundingRateRecord,
    KalmanState,
    RebalanceAction,
    VolatilityState,
    VolatilityStep,
)
from bocpd_kalman_ntz.engine.ablation_stats import (
    compute_ntz_saturation_stats,
    jobson_korkie_memmel_test,
    newey_west_hac_ttest,
)
from bocpd_kalman_ntz.engine.baseline_shadow import (
    compute_baseline_weights,
    initial_baseline_state,
    update_baseline_asset,
)
from bocpd_kalman_ntz.engine.portfolio_ntz import (
    NtzControlResult,
    apply_ntz_control,
    compute_hard_stop_price,
    compute_portfolio_decision,
    initial_covariance_state,
    shrunk_annualized_covariance,
    update_covariance,
    update_funding_ewma,
)
from bocpd_kalman_ntz.infra.bybit_v5_client import BybitV5Client
from bocpd_kalman_ntz.math import (
    initial_bocpd_state,
    initial_kalman_state,
    initial_volatility_state,
    update_bocpd,
    update_kalman_trend,
    update_volatility,
)

AblationCellId = Literal["A1", "A2", "B1", "B2", "B0", "BH"]
EvalMode = Literal["purged_7fold", "continuous_oos"]
CostScenario = Literal["base", "stress"]
ColdVerdictCode = Literal[
    "PROMOTE_BOCPD_KALMAN_NTZ",
    "SIMPLIFY_TO_BASELINE_NTZ",
    "HOLD_INVESTIGATE",
]

_CELL_ORDER: tuple[AblationCellId, ...] = ("A1", "A2", "B1", "B2", "B0", "BH")
_CELL_DESCRIPTIONS: dict[AblationCellId, str] = {
    "A1": "BOCPD-Kalman + NTZ + HardStop",
    "A2": "BOCPD-Kalman + No-NTZ + HardStop",
    "B1": "Baseline + NTZ + HardStop",
    "B2": "Baseline + No-NTZ + HardStop",
    "B0": "Baseline + No-NTZ + No-HardStop",
    "BH": "Buy & Hold Equal-Weight",
}

_DEFAULT_YEARS = 3.0
_DEFAULT_STRESS_BPS = 3.0
_DEFAULT_DELTA_MAX_GRID: tuple[float, ...] = (0.15, 0.25, 0.40)
_DEFAULT_CACHE_DB = Path("data/market_cache.sqlite")
_DEFAULT_OUTPUT_JSON = Path("data/phase05_ablation_report.json")
_BPS_DIVISOR = 10_000.0
_PCT_MULTIPLIER = 100.0
_LIVE_SYNC_PAUSE_SECONDS = 0.05

_SHARPE_PROMOTE_MARGIN = 0.20
_SHARPE_SIMPLIFY_MARGIN = 0.10
_MIN_VIABLE_STRESS_SHARPE = 0.50
_ALPHA_STAT_SIGNIFICANCE = 0.10


@dataclass(frozen=True, slots=True)
class PrecomputedAblationInputs:
    """Causal bar-by-bar precomputed signals, target weights, and covariances."""

    num_bars: int
    symbols: tuple[str, ...]
    close_time_ms: tuple[int, ...]
    close_prices: tuple[dict[str, float], ...]
    vol_steps: tuple[dict[str, VolatilityStep], ...]
    bocpd_target_weights: tuple[dict[str, float], ...]
    bocpd_mu_net: tuple[dict[str, float], ...]
    baseline_target_weights: tuple[dict[str, float], ...]
    cov_ann: tuple[NDArray[np.float64], ...]


@dataclass(frozen=True, slots=True)
class AblationCellResult:
    """Simulation metrics, OOS returns, and optional NTZ deltas for one ablation cell."""

    cell: AblationCellId
    description: str
    eval_mode: EvalMode
    cost_scenario: CostScenario
    c_eff_bps: float
    delta_max: float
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
    folds: tuple[FoldMetrics, ...]


@dataclass(frozen=True, slots=True)
class StatisticalComparisonResult:
    """Paired Jobson-Korkie-Memmel and Newey-West HAC test results."""

    name: str
    eval_mode: EvalMode
    cost_scenario: CostScenario
    cell_a: AblationCellId
    cell_b: AblationCellId
    n_bars: int
    sr_diff_ann: float
    z_jkm: float
    p_jkm: float
    mean_diff_ann: float
    t_nw: float
    p_nw: float
    lag_nw: int


@dataclass(frozen=True, slots=True)
class NtzSensitivityPoint:
    """Continuous OOS performance and saturation stats at a given delta_max cap."""

    cell: AblationCellId
    delta_max: float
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
    saturation_overall: dict[str, float]
    saturation_by_symbol: dict[str, dict[str, float]]


@dataclass(frozen=True, slots=True)
class Phase05AblationReport:
    """Complete Phase 0.5 ablation, sensitivity, significance, and verdict bundle."""

    years: float
    num_aligned_bars: int
    symbols: tuple[str, ...]
    interval: str
    wf_warmup_bars: int
    wf_purge_bars: int
    wf_fold_bars: int
    purged_7fold_results: tuple[AblationCellResult, ...]
    continuous_oos_results: tuple[AblationCellResult, ...]
    comparisons: tuple[StatisticalComparisonResult, ...]
    ntz_diagnostics: dict[str, object]
    delta_max_sensitivity: tuple[NtzSensitivityPoint, ...]
    verdict: ColdVerdictCode
    verdict_criteria: dict[str, object]


def load_aligned_market_data(
    cache_db: Path,
    config: EngineConfig,
    *,
    offline_cache_only: bool = True,
    years: float = _DEFAULT_YEARS,
) -> tuple[
    list[int],
    dict[str, list[CandleBar]],
    dict[str, list[list[FundingRateRecord]]],
    dict[str, int],
]:
    """Load historical klines and funding rates from SQLite cache (or sync live) and align."""
    if not math.isfinite(years) or years <= 0.0:
        raise RiskGateViolationError(f"years must be finite and positive, got {years!r}.")

    klines_by_symbol: dict[str, list[CandleBar]] = {}
    funding_by_symbol: dict[str, list[FundingRateRecord]] = {}
    funding_intervals: dict[str, int] = {}

    if offline_cache_only:
        if not cache_db.is_file():
            raise StateCorruptionError(
                f"Offline cache database does not exist: {cache_db}."
            )
        cache = MarketDataCache(cache_db)
        for sym in config.symbols:
            bars = cache.load_klines(sym, config.interval)
            if not bars:
                raise StateCorruptionError(
                    f"Offline cache missing klines for {sym} in {cache_db}."
                )
            klines_by_symbol[sym] = bars
            funding_by_symbol[sym] = cache.load_funding_rates(sym)
            spec = cache.load_instrument_spec(sym)
            funding_intervals[sym] = (
                spec.funding_interval_minutes
                if spec is not None
                else config.default_funding_interval_minutes
            )
    else:
        cache = MarketDataCache(cache_db)
        with BybitV5Client(config, request_pause_seconds=_LIVE_SYNC_PAUSE_SECONDS) as client:
            start_ms, end_ms, funding_intervals = sync_historical_data(
                client,
                config,
                years,
                cache,
            )
        for sym in config.symbols:
            klines_by_symbol[sym] = cache.load_klines(
                sym,
                config.interval,
                start_ms=start_ms,
                end_ms=end_ms,
            )
            funding_by_symbol[sym] = cache.load_funding_rates(
                sym,
                start_ms=start_ms,
                end_ms=end_ms,
            )

    aligned_times, aligned_bars, aligned_funding = align_market_data(
        klines_by_symbol,
        funding_by_symbol,
        config,
    )
    return aligned_times, aligned_bars, aligned_funding, funding_intervals


def precompute_ablation_inputs(
    aligned_bars: dict[str, list[CandleBar]],
    aligned_funding: dict[str, list[list[FundingRateRecord]]],
    funding_intervals: dict[str, int],
    config: EngineConfig,
) -> PrecomputedAblationInputs:
    """Precompute strictly causal per-bar signals, target weights, and shrunk covariances."""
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

    vol_states: dict[str, VolatilityState] = {
        sym: initial_volatility_state(config) for sym in symbols
    }
    bocpd_states: dict[str, BocpdState] = {
        sym: initial_bocpd_state(config) for sym in symbols
    }
    kalman_states: dict[str, KalmanState] = {}
    baseline_states: dict[str, BaselineAssetState] = {
        sym: initial_baseline_state(sym) for sym in symbols
    }
    cov_state: CovarianceState = initial_covariance_state(config)
    funding_ewmas: dict[str, float] = {sym: 0.0 for sym in symbols}

    zero_weights: dict[str, float] = {sym: 0.0 for sym in symbols}
    init_sigma_w_sq: dict[str, float] = {sym: config.sigma_w_sq_init for sym in symbols}

    close_time_list: list[int] = []
    close_prices_list: list[dict[str, float]] = []
    vol_steps_list: list[dict[str, VolatilityStep]] = []
    bocpd_targets_list: list[dict[str, float]] = []
    bocpd_mu_net_list: list[dict[str, float]] = []
    baseline_targets_list: list[dict[str, float]] = []
    cov_ann_list: list[NDArray[np.float64]] = []

    for t in range(num_bars):
        vol_steps: dict[str, VolatilityStep] = {}
        close_prices: dict[str, float] = {}
        variances_fallback: dict[str, float] = {}

        for sym in symbols:
            bar = aligned_bars[sym][t]
            close_prices[sym] = bar.close
            v_step = update_volatility(vol_states[sym], bar.close, config)
            vol_steps[sym] = v_step
            vol_states[sym] = v_step.state
            variances_fallback[sym] = v_step.sigma_curr * v_step.sigma_curr

            baseline_states[sym] = update_baseline_asset(
                baseline_states[sym],
                bar.high,
                bar.low,
                bar.close,
                config,
            )

            f_interval = funding_intervals.get(sym, config.default_funding_interval_minutes)
            for rec in aligned_funding[sym][t]:
                funding_ewmas[sym] = update_funding_ewma(
                    funding_ewmas[sym],
                    rec.funding_rate,
                    f_interval,
                    config,
                )

            if t == 0:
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

        if t > 0:
            cov_state = update_covariance(
                cov_state,
                {sym: vol_steps[sym].winsorized_return for sym in symbols},
                config,
            )

        close_time_ms = aligned_bars[symbols[0]][t].close_time_ms
        cov_ann = shrunk_annualized_covariance(cov_state, variances_fallback, config)
        decision, _ = compute_portfolio_decision(
            close_time_ms=close_time_ms,
            close_prices=close_prices,
            vol_steps=vol_steps,
            bocpd_states=bocpd_states,
            kalman_states=kalman_states,
            cov_state=cov_state,
            funding_bars=funding_ewmas,
            prev_weights=zero_weights,
            prev_target_weights=zero_weights,
            prev_sigma_w_sq=init_sigma_w_sq,
            config=config,
        )
        baseline_weights = compute_baseline_weights(
            baseline_states,
            vol_steps,
            cov_state,
            config,
        )

        close_time_list.append(close_time_ms)
        close_prices_list.append(close_prices)
        vol_steps_list.append(vol_steps)
        bocpd_targets_list.append(decision.target_weights)
        bocpd_mu_net_list.append({sym: decision.signals[sym].mu_net for sym in symbols})
        baseline_targets_list.append(baseline_weights)
        cov_ann_list.append(cov_ann)

    return PrecomputedAblationInputs(
        num_bars=num_bars,
        symbols=symbols,
        close_time_ms=tuple(close_time_list),
        close_prices=tuple(close_prices_list),
        vol_steps=tuple(vol_steps_list),
        bocpd_target_weights=tuple(bocpd_targets_list),
        bocpd_mu_net=tuple(bocpd_mu_net_list),
        baseline_target_weights=tuple(baseline_targets_list),
        cov_ann=tuple(cov_ann_list),
    )


def _resolve_folds_for_mode(
    num_bars: int,
    eval_mode: EvalMode,
    config: EngineConfig,
) -> tuple[list[tuple[int, int]], bool]:
    if eval_mode == "purged_7fold":
        return build_purged_folds(num_bars, config), True
    if config.wf_warmup_bars < 1 or config.wf_warmup_bars >= num_bars:
        raise RiskGateViolationError(
            f"Continuous OOS warmup ({config.wf_warmup_bars}) invalid for {num_bars} bars."
        )
    return [(config.wf_warmup_bars, num_bars)], False


def _select_cell_weights_and_stops(
    cell: AblationCellId,
    t: int,
    is_fold_start: bool,
    is_fold_end: bool,
    w_drifted: dict[str, float],
    ntz_res: NtzControlResult | None,
    precomputed: PrecomputedAblationInputs,
    config: EngineConfig,
) -> tuple[dict[str, float], dict[str, float | None]]:
    symbols = precomputed.symbols
    if is_fold_end:
        return {sym: 0.0 for sym in symbols}, {sym: None for sym in symbols}

    if cell in ("A1", "B1"):
        if ntz_res is None:
            raise NumericalInstabilityError(f"Missing NtzControlResult for cell {cell} at bar {t}.")
        return ntz_res.final_weights, ntz_res.hard_stop_prices

    if cell in ("A2", "B2"):
        target_map = (
            precomputed.bocpd_target_weights[t]
            if cell == "A2"
            else precomputed.baseline_target_weights[t]
        )
        w_next = dict(target_map)
        close_t = precomputed.close_prices[t]
        vol_t = precomputed.vol_steps[t]
        stops_next = {
            sym: compute_hard_stop_price(
                close_t[sym],
                vol_t[sym].sigma_prev,
                w_next[sym],
                config,
            )
            for sym in symbols
        }
        return w_next, stops_next

    if cell == "B0":
        return dict(precomputed.baseline_target_weights[t]), {sym: None for sym in symbols}

    equal_w = 1.0 / float(len(symbols))
    w_bh = {sym: equal_w for sym in symbols} if is_fold_start else dict(w_drifted)
    return w_bh, {sym: None for sym in symbols}


def run_ablation_cell(
    cell: AblationCellId,
    eval_mode: EvalMode,
    cost_scenario: CostScenario,
    aligned_bars: dict[str, list[CandleBar]],
    aligned_funding: dict[str, list[list[FundingRateRecord]]],
    config: EngineConfig,
    precomputed: PrecomputedAblationInputs,
    *,
    collect_ntz_deltas: bool = False,
) -> AblationCellResult:
    """Simulate a single ablation cell across either purged_7fold or continuous_oos."""
    symbols = config.symbols
    if symbols != precomputed.symbols:
        raise RiskGateViolationError(
            f"Config symbols {symbols} do not match precomputed {precomputed.symbols}."
        )
    num_bars = precomputed.num_bars
    resolved_folds, liquidate_fold_end = _resolve_folds_for_mode(num_bars, eval_mode, config)

    fold_lookup: dict[int, int] = {}
    fold_bounds: dict[int, tuple[int, int]] = {}
    for fold_idx, (f_start, f_end) in enumerate(resolved_folds):
        if f_start < 1 or f_end > num_bars or f_start >= f_end:
            raise RiskGateViolationError(
                f"Invalid fold bounds ({f_start}, {f_end}) for {num_bars} bars."
            )
        fold_bounds[fold_idx] = (f_start, f_end)
        for bar_idx in range(f_start, f_end):
            fold_lookup[bar_idx] = fold_idx

    prev_weights: dict[str, float] = {sym: 0.0 for sym in symbols}
    prev_stops: dict[str, float | None] = {sym: None for sym in symbols}
    prev_target_weights: dict[str, float] = {sym: 0.0 for sym in symbols}
    sigma_w_sq: dict[str, float] = {sym: config.sigma_w_sq_init for sym in symbols}
    uses_ntz = cell in ("A1", "B1")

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

    fold_returns: dict[int, list[float]] = {idx: [] for idx in fold_bounds}
    fold_turnovers: dict[int, list[float]] = {idx: [] for idx in fold_bounds}
    fold_costs: dict[int, list[float]] = {idx: [] for idx in fold_bounds}
    fold_funding: dict[int, list[float]] = {idx: [] for idx in fold_bounds}
    fold_trades: dict[int, int] = dict.fromkeys(fold_bounds, 0)
    fold_stops: dict[int, int] = dict.fromkeys(fold_bounds, 0)
    fold_ntz_holds: dict[int, int] = dict.fromkeys(fold_bounds, 0)
    fold_sym_bars: dict[int, int] = dict.fromkeys(fold_bounds, 0)
    fold_friction_blocked: dict[int, int] = dict.fromkeys(fold_bounds, 0)

    for t in range(num_bars):
        active_fold = fold_lookup.get(t)
        in_oos = active_fold is not None
        is_fold_start = active_fold is not None and t == fold_bounds[active_fold][0]
        is_fold_end = (
            liquidate_fold_end
            and active_fold is not None
            and t == (fold_bounds[active_fold][1] - 1)
        )

        if is_fold_start:
            prev_weights = {sym: 0.0 for sym in symbols}
            prev_stops = {sym: None for sym in symbols}

        gross_price_ret = 0.0
        bar_funding_ret = 0.0
        stop_turnover = 0.0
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
                        total_hard_stops += 1
                        total_rebalance_trades += 1
                        if active_fold is not None:
                            fold_stops[active_fold] += 1
                            fold_trades[active_fold] += 1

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

        ntz_res: NtzControlResult | None = None
        if uses_ntz:
            target_w_t = (
                precomputed.bocpd_target_weights[t]
                if cell == "A1"
                else precomputed.baseline_target_weights[t]
            )
            mu_net_t = precomputed.bocpd_mu_net[t] if cell == "A1" else None
            decision_prev_weights = w_drifted if in_oos else {sym: 0.0 for sym in symbols}
            vol_steps_t = precomputed.vol_steps[t]
            ntz_res = apply_ntz_control(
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
            )
            sigma_w_sq = ntz_res.sigma_w_sq
            prev_target_weights = target_w_t

        if not in_oos:
            prev_weights = {sym: 0.0 for sym in symbols}
            prev_stops = {sym: None for sym in symbols}
            continue

        w_next, stops_next = _select_cell_weights_and_stops(
            cell=cell,
            t=t,
            is_fold_start=is_fold_start,
            is_fold_end=is_fold_end,
            w_drifted=w_drifted,
            ntz_res=ntz_res,
            precomputed=precomputed,
            config=config,
        )

        if not is_fold_end and uses_ntz and ntz_res is not None:
            for sym in symbols:
                total_symbol_bars += 1
                if active_fold is not None:
                    fold_sym_bars[active_fold] += 1
                act = ntz_res.actions[sym]
                if act == RebalanceAction.HOLD_NTZ:
                    total_ntz_holds += 1
                    if active_fold is not None:
                        fold_ntz_holds[active_fold] += 1
                elif act == RebalanceAction.BLOCKED_FRICTION_GATE:
                    total_friction_blocked += 1
                    if active_fold is not None:
                        fold_friction_blocked[active_fold] += 1
                if collect_ntz_deltas:
                    delta_val = ntz_res.ntz_deltas[sym]
                    deltas_overall.append(delta_val)
                    deltas_by_symbol[sym].append(delta_val)

        rebalance_turnover = 0.0
        for sym in symbols:
            dw_exec = abs(w_next[sym] - w_drifted[sym])
            rebalance_turnover += dw_exec
            if dw_exec > config.flat_weight_eps and not is_fold_end:
                total_rebalance_trades += 1
                if active_fold is not None:
                    fold_trades[active_fold] += 1

        total_bar_turnover = stop_turnover + rebalance_turnover
        total_bar_cost = config.c_eff * total_bar_turnover
        net_bar_ret = gross_price_ret + bar_funding_ret - total_bar_cost

        oos_returns.append(net_bar_ret)
        oos_turnovers.append(total_bar_turnover)
        oos_costs.append(total_bar_cost)
        oos_funding.append(bar_funding_ret)

        if active_fold is not None:
            fold_returns[active_fold].append(net_bar_ret)
            fold_turnovers[active_fold].append(total_bar_turnover)
            fold_costs[active_fold].append(total_bar_cost)
            fold_funding[active_fold].append(bar_funding_ret)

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

    fold_metrics: list[FoldMetrics] = []
    for f_idx, (f_start, f_end) in fold_bounds.items():
        (
            f_tot,
            f_cagr,
            f_sharpe,
            f_sortino,
            f_dd,
            f_calmar,
            f_turn,
            f_cost,
            f_fund,
        ) = _compute_metrics_from_series(
            fold_returns[f_idx],
            fold_turnovers[f_idx],
            fold_costs[f_idx],
            fold_funding[f_idx],
            config.bars_per_year,
        )
        f_sym_b = fold_sym_bars[f_idx]
        f_ntz_pct = (
            (_PCT_MULTIPLIER * float(fold_ntz_holds[f_idx]) / float(f_sym_b))
            if f_sym_b > 0
            else 0.0
        )
        fold_metrics.append(
            FoldMetrics(
                fold_index=f_idx + 1,
                start_time_ms=aligned_bars[symbols[0]][f_start].open_time_ms,
                end_time_ms=aligned_bars[symbols[0]][f_end - 1].close_time_ms,
                num_bars=len(fold_returns[f_idx]),
                total_return=f_tot,
                cagr=f_cagr,
                sharpe=f_sharpe,
                sortino=f_sortino,
                max_drawdown=f_dd,
                calmar=f_calmar,
                annualized_turnover=f_turn,
                cost_drag_bps_per_year=f_cost,
                net_funding_return_pct=f_fund,
                total_rebalance_trades=fold_trades[f_idx],
                hard_stop_count=fold_stops[f_idx],
                ntz_hold_pct=f_ntz_pct,
                friction_blocked_count=fold_friction_blocked[f_idx],
            )
        )

    return AblationCellResult(
        cell=cell,
        description=_CELL_DESCRIPTIONS[cell],
        eval_mode=eval_mode,
        cost_scenario=cost_scenario,
        c_eff_bps=config.c_eff * _BPS_DIVISOR,
        delta_max=config.delta_max,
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
        folds=tuple(fold_metrics),
    )


def _compare_cells(
    name: str,
    res_a: AblationCellResult,
    res_b: AblationCellResult,
    config: EngineConfig,
) -> StatisticalComparisonResult:
    sr_diff_ann, z_jkm, p_jkm = jobson_korkie_memmel_test(
        res_a.oos_returns,
        res_b.oos_returns,
        eps=config.eps,
        bars_per_year=config.bars_per_year,
    )
    mean_diff_ann, t_nw, p_nw, lag_nw = newey_west_hac_ttest(
        res_a.oos_returns,
        res_b.oos_returns,
        eps=config.eps,
        bars_per_year=config.bars_per_year,
    )
    return StatisticalComparisonResult(
        name=name,
        eval_mode=res_a.eval_mode,
        cost_scenario=res_a.cost_scenario,
        cell_a=res_a.cell,
        cell_b=res_b.cell,
        n_bars=len(res_a.oos_returns),
        sr_diff_ann=sr_diff_ann,
        z_jkm=z_jkm,
        p_jkm=p_jkm,
        mean_diff_ann=mean_diff_ann,
        t_nw=t_nw,
        p_nw=p_nw,
        lag_nw=lag_nw,
    )


def _validate_verdict_inputs(
    values: tuple[tuple[str, float], ...],
    p_jkm_base: float,
    p_nw_base: float,
) -> None:
    for label, val in values:
        if not math.isfinite(val):
            raise NumericalInstabilityError(f"{label} must be finite, got {val!r}.")
    if not (0.0 <= p_jkm_base <= 1.0):
        raise NumericalInstabilityError(
            f"p_jkm_base must lie in [0, 1], got {p_jkm_base!r}."
        )
    if not (0.0 <= p_nw_base <= 1.0):
        raise NumericalInstabilityError(
            f"p_nw_base must lie in [0, 1], got {p_nw_base!r}."
        )


def evaluate_cold_verdict(
    sharpe_a1_base: float,
    sharpe_b1_base: float,
    sharpe_a1_stress: float,
    sharpe_b1_stress: float,
    calmar_a1_base: float,
    calmar_b1_base: float,
    cagr_a1_stress: float,
    cagr_b1_stress: float,
    z_jkm_base: float,
    p_jkm_base: float,
    t_nw_base: float,
    p_nw_base: float,
) -> ColdVerdictCode:
    """Evaluate frozen Phase 0.5 cold verdict rules (H1-H4) from Section 5.6."""
    _validate_verdict_inputs(
        (
            ("sharpe_a1_base", sharpe_a1_base),
            ("sharpe_b1_base", sharpe_b1_base),
            ("sharpe_a1_stress", sharpe_a1_stress),
            ("sharpe_b1_stress", sharpe_b1_stress),
            ("calmar_a1_base", calmar_a1_base),
            ("calmar_b1_base", calmar_b1_base),
            ("cagr_a1_stress", cagr_a1_stress),
            ("cagr_b1_stress", cagr_b1_stress),
            ("z_jkm_base", z_jkm_base),
            ("p_jkm_base", p_jkm_base),
            ("t_nw_base", t_nw_base),
            ("p_nw_base", p_nw_base),
        ),
        p_jkm_base,
        p_nw_base,
    )

    stat_support = (
        (z_jkm_base > 0.0 and p_jkm_base < _ALPHA_STAT_SIGNIFICANCE)
        or (t_nw_base > 0.0 and p_nw_base < _ALPHA_STAT_SIGNIFICANCE)
    )
    promote_ok = (
        sharpe_a1_base > sharpe_b1_base + _SHARPE_PROMOTE_MARGIN
        and sharpe_a1_stress > sharpe_b1_stress + _SHARPE_PROMOTE_MARGIN
        and calmar_a1_base > calmar_b1_base
        and sharpe_a1_stress > _MIN_VIABLE_STRESS_SHARPE
        and cagr_a1_stress > 0.0
        and stat_support
    )
    if promote_ok:
        return "PROMOTE_BOCPD_KALMAN_NTZ"

    simplify_ok = (
        sharpe_b1_base >= sharpe_a1_base - _SHARPE_SIMPLIFY_MARGIN
        and sharpe_b1_stress >= sharpe_a1_stress - _SHARPE_SIMPLIFY_MARGIN
        and sharpe_b1_stress > _MIN_VIABLE_STRESS_SHARPE
        and cagr_b1_stress > 0.0
    )
    if simplify_ok:
        return "SIMPLIFY_TO_BASELINE_NTZ"

    return "HOLD_INVESTIGATE"


def evaluate_cold_verdict_details(
    sharpe_a1_base: float,
    sharpe_b1_base: float,
    sharpe_a1_stress: float,
    sharpe_b1_stress: float,
    calmar_a1_base: float,
    calmar_b1_base: float,
    cagr_a1_stress: float,
    cagr_b1_stress: float,
    z_jkm_base: float,
    p_jkm_base: float,
    t_nw_base: float,
    p_nw_base: float,
) -> tuple[ColdVerdictCode, dict[str, object]]:
    """Return frozen cold verdict together with all boolean criteria diagnostics."""
    verdict = evaluate_cold_verdict(
        sharpe_a1_base=sharpe_a1_base,
        sharpe_b1_base=sharpe_b1_base,
        sharpe_a1_stress=sharpe_a1_stress,
        sharpe_b1_stress=sharpe_b1_stress,
        calmar_a1_base=calmar_a1_base,
        calmar_b1_base=calmar_b1_base,
        cagr_a1_stress=cagr_a1_stress,
        cagr_b1_stress=cagr_b1_stress,
        z_jkm_base=z_jkm_base,
        p_jkm_base=p_jkm_base,
        t_nw_base=t_nw_base,
        p_nw_base=p_nw_base,
    )
    criteria: dict[str, object] = {
        "promote_sharpe_base_margin": sharpe_a1_base > sharpe_b1_base + _SHARPE_PROMOTE_MARGIN,
        "promote_sharpe_stress_margin": (
            sharpe_a1_stress > sharpe_b1_stress + _SHARPE_PROMOTE_MARGIN
        ),
        "promote_calmar_base": calmar_a1_base > calmar_b1_base,
        "promote_sharpe_stress_min": sharpe_a1_stress > _MIN_VIABLE_STRESS_SHARPE,
        "promote_cagr_stress_pos": cagr_a1_stress > 0.0,
        "promote_jkm_sig": z_jkm_base > 0.0 and p_jkm_base < _ALPHA_STAT_SIGNIFICANCE,
        "promote_nw_sig": t_nw_base > 0.0 and p_nw_base < _ALPHA_STAT_SIGNIFICANCE,
        "simplify_sharpe_base_parity": sharpe_b1_base >= sharpe_a1_base - _SHARPE_SIMPLIFY_MARGIN,
        "simplify_sharpe_stress_parity": (
            sharpe_b1_stress >= sharpe_a1_stress - _SHARPE_SIMPLIFY_MARGIN
        ),
        "simplify_sharpe_stress_min": sharpe_b1_stress > _MIN_VIABLE_STRESS_SHARPE,
        "simplify_cagr_stress_pos": cagr_b1_stress > 0.0,
        "metrics": {
            "sharpe_a1_base": sharpe_a1_base,
            "sharpe_b1_base": sharpe_b1_base,
            "sharpe_a1_stress": sharpe_a1_stress,
            "sharpe_b1_stress": sharpe_b1_stress,
            "calmar_a1_base": calmar_a1_base,
            "calmar_b1_base": calmar_b1_base,
            "cagr_a1_stress": cagr_a1_stress,
            "cagr_b1_stress": cagr_b1_stress,
            "z_jkm_base": z_jkm_base,
            "p_jkm_base": p_jkm_base,
            "t_nw_base": t_nw_base,
            "p_nw_base": p_nw_base,
        },
    }
    return verdict, criteria


def run_phase05_ablation(
    aligned_bars: dict[str, list[CandleBar]],
    aligned_funding: dict[str, list[list[FundingRateRecord]]],
    funding_intervals: dict[str, int],
    *,
    base_config: EngineConfig | None = None,
    stress_bps: float = _DEFAULT_STRESS_BPS,
    delta_max_grid: tuple[float, ...] = _DEFAULT_DELTA_MAX_GRID,
    years: float = _DEFAULT_YEARS,
) -> Phase05AblationReport:
    """Execute the full Phase 0.5 2x2 ablation, sensitivity, significance, and verdict suite."""
    if not math.isfinite(stress_bps) or stress_bps < 0.0:
        raise RiskGateViolationError(
            f"stress_bps must be finite and non-negative, got {stress_bps!r}."
        )
    if not delta_max_grid:
        raise RiskGateViolationError("delta_max_grid must be non-empty.")

    config = base_config if base_config is not None else EngineConfig()
    stress_cfg = replace(
        config,
        extra_cost_rate=config.extra_cost_rate + (stress_bps / _BPS_DIVISOR),
    )

    precomputed = precompute_ablation_inputs(
        aligned_bars=aligned_bars,
        aligned_funding=aligned_funding,
        funding_intervals=funding_intervals,
        config=config,
    )

    cost_configs: tuple[tuple[CostScenario, EngineConfig], ...] = (
        ("base", config),
        ("stress", stress_cfg),
    )

    purged_results: list[AblationCellResult] = []
    continuous_results: list[AblationCellResult] = []
    purged_map: dict[tuple[AblationCellId, CostScenario], AblationCellResult] = {}
    continuous_map: dict[tuple[AblationCellId, CostScenario], AblationCellResult] = {}

    for scenario, cfg in cost_configs:
        for cell in _CELL_ORDER:
            res_purged = run_ablation_cell(
                cell=cell,
                eval_mode="purged_7fold",
                cost_scenario=scenario,
                aligned_bars=aligned_bars,
                aligned_funding=aligned_funding,
                config=cfg,
                precomputed=precomputed,
                collect_ntz_deltas=False,
            )
            purged_results.append(res_purged)
            purged_map[(cell, scenario)] = res_purged

            collect_deltas = scenario == "base" and cell in ("A1", "B1")
            res_cont = run_ablation_cell(
                cell=cell,
                eval_mode="continuous_oos",
                cost_scenario=scenario,
                aligned_bars=aligned_bars,
                aligned_funding=aligned_funding,
                config=cfg,
                precomputed=precomputed,
                collect_ntz_deltas=collect_deltas,
            )
            continuous_results.append(res_cont)
            continuous_map[(cell, scenario)] = res_cont

    ntz_diagnostics: dict[str, object] = {}
    for cell in ("A1", "B1"):
        cell_res = continuous_map[(cell, "base")]
        ntz_diagnostics[cell] = {
            "oos_bars": cell_res.oos_bars,
            "total_delta_observations": len(cell_res.ntz_deltas_overall),
            "delta_min": config.delta_min,
            "delta_max": config.delta_max,
            "overall": compute_ntz_saturation_stats(
                cell_res.ntz_deltas_overall,
                config.delta_min,
                config.delta_max,
            ),
            "by_symbol": {
                sym: compute_ntz_saturation_stats(
                    cell_res.ntz_deltas_by_symbol[sym],
                    config.delta_min,
                    config.delta_max,
                )
                for sym in config.symbols
            },
        }

    sensitivity_points: list[NtzSensitivityPoint] = []
    for dmax in delta_max_grid:
        dmax_cfg = replace(config, delta_max=float(dmax))
        for cell in ("A1", "B1"):
            sens_res = run_ablation_cell(
                cell=cell,
                eval_mode="continuous_oos",
                cost_scenario="base",
                aligned_bars=aligned_bars,
                aligned_funding=aligned_funding,
                config=dmax_cfg,
                precomputed=precomputed,
                collect_ntz_deltas=True,
            )
            sat_overall = compute_ntz_saturation_stats(
                sens_res.ntz_deltas_overall,
                dmax_cfg.delta_min,
                dmax_cfg.delta_max,
            )
            sat_by_sym = {
                sym: compute_ntz_saturation_stats(
                    sens_res.ntz_deltas_by_symbol[sym],
                    dmax_cfg.delta_min,
                    dmax_cfg.delta_max,
                )
                for sym in dmax_cfg.symbols
            }
            sensitivity_points.append(
                NtzSensitivityPoint(
                    cell=cell,
                    delta_max=dmax_cfg.delta_max,
                    cagr=sens_res.cagr,
                    sharpe=sens_res.sharpe,
                    sortino=sens_res.sortino,
                    max_drawdown=sens_res.max_drawdown,
                    calmar=sens_res.calmar,
                    annualized_turnover=sens_res.annualized_turnover,
                    cost_drag_bps_per_year=sens_res.cost_drag_bps_per_year,
                    total_rebalance_trades=sens_res.total_rebalance_trades,
                    hard_stop_count=sens_res.hard_stop_count,
                    ntz_hold_pct=sens_res.ntz_hold_pct,
                    saturation_overall=sat_overall,
                    saturation_by_symbol=sat_by_sym,
                )
            )

    comparisons: list[StatisticalComparisonResult] = [
        _compare_cells(
            "A1 vs B1 (continuous_oos, base)",
            continuous_map[("A1", "base")],
            continuous_map[("B1", "base")],
            config,
        ),
        _compare_cells(
            "A1 vs B1 (continuous_oos, stress)",
            continuous_map[("A1", "stress")],
            continuous_map[("B1", "stress")],
            stress_cfg,
        ),
        _compare_cells(
            "A1 vs B1 (purged_7fold, base)",
            purged_map[("A1", "base")],
            purged_map[("B1", "base")],
            config,
        ),
        _compare_cells(
            "A1 vs B1 (purged_7fold, stress)",
            purged_map[("A1", "stress")],
            purged_map[("B1", "stress")],
            stress_cfg,
        ),
        _compare_cells(
            "A1 vs A2 (continuous_oos, base)",
            continuous_map[("A1", "base")],
            continuous_map[("A2", "base")],
            config,
        ),
        _compare_cells(
            "A1 vs A2 (continuous_oos, stress)",
            continuous_map[("A1", "stress")],
            continuous_map[("A2", "stress")],
            stress_cfg,
        ),
        _compare_cells(
            "B1 vs B2 (continuous_oos, base)",
            continuous_map[("B1", "base")],
            continuous_map[("B2", "base")],
            config,
        ),
        _compare_cells(
            "B1 vs B2 (continuous_oos, stress)",
            continuous_map[("B1", "stress")],
            continuous_map[("B2", "stress")],
            stress_cfg,
        ),
    ]

    a1_b1_cont_base = comparisons[0]
    a1_cont_base = continuous_map[("A1", "base")]
    b1_cont_base = continuous_map[("B1", "base")]
    a1_cont_stress = continuous_map[("A1", "stress")]
    b1_cont_stress = continuous_map[("B1", "stress")]

    verdict, verdict_criteria = evaluate_cold_verdict_details(
        sharpe_a1_base=a1_cont_base.sharpe,
        sharpe_b1_base=b1_cont_base.sharpe,
        sharpe_a1_stress=a1_cont_stress.sharpe,
        sharpe_b1_stress=b1_cont_stress.sharpe,
        calmar_a1_base=a1_cont_base.calmar,
        calmar_b1_base=b1_cont_base.calmar,
        cagr_a1_stress=a1_cont_stress.cagr,
        cagr_b1_stress=b1_cont_stress.cagr,
        z_jkm_base=a1_b1_cont_base.z_jkm,
        p_jkm_base=a1_b1_cont_base.p_jkm,
        t_nw_base=a1_b1_cont_base.t_nw,
        p_nw_base=a1_b1_cont_base.p_nw,
    )

    return Phase05AblationReport(
        years=years,
        num_aligned_bars=precomputed.num_bars,
        symbols=config.symbols,
        interval=config.interval,
        wf_warmup_bars=config.wf_warmup_bars,
        wf_purge_bars=config.wf_purge_bars,
        wf_fold_bars=config.wf_fold_bars,
        purged_7fold_results=tuple(purged_results),
        continuous_oos_results=tuple(continuous_results),
        comparisons=tuple(comparisons),
        ntz_diagnostics=ntz_diagnostics,
        delta_max_sensitivity=tuple(sensitivity_points),
        verdict=verdict,
        verdict_criteria=verdict_criteria,
    )


def _fold_to_dict(fold: FoldMetrics) -> dict[str, object]:
    return {
        "fold_index": fold.fold_index,
        "start_time_ms": fold.start_time_ms,
        "end_time_ms": fold.end_time_ms,
        "num_bars": fold.num_bars,
        "total_return": fold.total_return,
        "cagr": fold.cagr,
        "sharpe": fold.sharpe,
        "sortino": fold.sortino,
        "max_drawdown": fold.max_drawdown,
        "calmar": fold.calmar,
        "annualized_turnover": fold.annualized_turnover,
        "cost_drag_bps_per_year": fold.cost_drag_bps_per_year,
        "net_funding_return_pct": fold.net_funding_return_pct,
        "total_rebalance_trades": fold.total_rebalance_trades,
        "hard_stop_count": fold.hard_stop_count,
        "ntz_hold_pct": fold.ntz_hold_pct,
        "friction_blocked_count": fold.friction_blocked_count,
    }


def _cell_result_to_dict(res: AblationCellResult) -> dict[str, object]:
    return {
        "cell": res.cell,
        "description": res.description,
        "eval_mode": res.eval_mode,
        "cost_scenario": res.cost_scenario,
        "c_eff_bps": res.c_eff_bps,
        "delta_max": res.delta_max,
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
        "folds": [_fold_to_dict(f) for f in res.folds],
    }


def _comparison_to_dict(comp: StatisticalComparisonResult) -> dict[str, object]:
    return {
        "name": comp.name,
        "eval_mode": comp.eval_mode,
        "cost_scenario": comp.cost_scenario,
        "cell_a": comp.cell_a,
        "cell_b": comp.cell_b,
        "n_bars": comp.n_bars,
        "sr_diff_ann": comp.sr_diff_ann,
        "z_jkm": comp.z_jkm,
        "p_jkm": comp.p_jkm,
        "mean_diff_ann": comp.mean_diff_ann,
        "t_nw": comp.t_nw,
        "p_nw": comp.p_nw,
        "lag_nw": comp.lag_nw,
    }


def _sensitivity_to_dict(pt: NtzSensitivityPoint) -> dict[str, object]:
    return {
        "cell": pt.cell,
        "delta_max": pt.delta_max,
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
        "saturation_overall": pt.saturation_overall,
        "saturation_by_symbol": pt.saturation_by_symbol,
    }


def report_to_dict(report: Phase05AblationReport) -> dict[str, object]:
    """Serialize Phase 0.5 ablation report into a JSON-compatible dictionary."""
    return {
        "years": report.years,
        "num_aligned_bars": report.num_aligned_bars,
        "symbols": list(report.symbols),
        "interval": report.interval,
        "wf_warmup_bars": report.wf_warmup_bars,
        "wf_purge_bars": report.wf_purge_bars,
        "wf_fold_bars": report.wf_fold_bars,
        "purged_7fold": [_cell_result_to_dict(r) for r in report.purged_7fold_results],
        "continuous_oos": [_cell_result_to_dict(r) for r in report.continuous_oos_results],
        "comparisons": [_comparison_to_dict(c) for c in report.comparisons],
        "ntz_diagnostics": report.ntz_diagnostics,
        "delta_max_sensitivity": [_sensitivity_to_dict(p) for p in report.delta_max_sensitivity],
        "verdict": report.verdict,
        "verdict_criteria": report.verdict_criteria,
    }


def _format_cell_table(title: str, results: tuple[AblationCellResult, ...]) -> str:
    header = (
        f"{'Cell':<4} | {'Cost':<6} | {'Description':<32} | {'Bars':>5} | "
        f"{'CAGR':>7} | {'Sharpe':>6} | {'Sortino':>7} | {'MaxDD':>7} | "
        f"{'Calmar':>6} | {'Turn/yr':>7} | {'CostBps':>7} | {'Fund%':>6} | "
        f"{'Trades':>6} | {'Stops':>5} | {'NTZ%':>6}"
    )
    sep = "-" * len(header)
    lines = [title, header, sep]
    for r in results:
        lines.append(
            f"{r.cell:<4} | {r.cost_scenario:<6} | {r.description:<32} | {r.oos_bars:>5d} | "
            f"{r.cagr * _PCT_MULTIPLIER:>6.2f}% | {r.sharpe:>6.2f} | {r.sortino:>7.2f} | "
            f"{r.max_drawdown * _PCT_MULTIPLIER:>6.2f}% | {r.calmar:>6.2f} | "
            f"{r.annualized_turnover:>7.2f} | {r.cost_drag_bps_per_year:>7.1f} | "
            f"{r.net_funding_return_pct:>5.2f}% | {r.total_rebalance_trades:>6d} | "
            f"{r.hard_stop_count:>5d} | {r.ntz_hold_pct:>5.1f}%"
        )
    return "\n".join(lines)


def _format_comparisons_table(comparisons: tuple[StatisticalComparisonResult, ...]) -> str:
    header = (
        f"{'Comparison':<36} | {'N':>5} | {'dSR_ann':>8} | {'z_JKM':>7} | "
        f"{'p_JKM':>8} | {'dMean_ann':>9} | {'t_NW':>7} | {'p_NW':>8} | {'Lag':>3}"
    )
    sep = "-" * len(header)
    lines = ["Statistical Significance Tests (JKM & Newey-West HAC)", header, sep]
    for c in comparisons:
        lines.append(
            f"{c.name:<36} | {c.n_bars:>5d} | {c.sr_diff_ann:>8.4f} | {c.z_jkm:>7.3f} | "
            f"{c.p_jkm:>8.4f} | {c.mean_diff_ann * _PCT_MULTIPLIER:>8.2f}% | "
            f"{c.t_nw:>7.3f} | {c.p_nw:>8.4f} | {c.lag_nw:>3d}"
        )
    return "\n".join(lines)


def _format_sensitivity_table(points: tuple[NtzSensitivityPoint, ...]) -> str:
    header = (
        f"{'Cell':<4} | {'delta_max':>9} | {'CAGR':>7} | {'Sharpe':>6} | "
        f"{'MaxDD':>7} | {'Calmar':>6} | {'Turn/yr':>7} | {'NTZ%':>6} | "
        f"{'Median':>8} | {'Floor%':>6} | {'Ceil%':>6}"
    )
    sep = "-" * len(header)
    lines = ["NTZ delta_max Sensitivity (continuous_oos, base)", header, sep]
    for pt in points:
        sat = pt.saturation_overall
        lines.append(
            f"{pt.cell:<4} | {pt.delta_max:>9.2f} | {pt.cagr * _PCT_MULTIPLIER:>6.2f}% | "
            f"{pt.sharpe:>6.2f} | {pt.max_drawdown * _PCT_MULTIPLIER:>6.2f}% | "
            f"{pt.calmar:>6.2f} | {pt.annualized_turnover:>7.2f} | "
            f"{pt.ntz_hold_pct:>5.1f}% | {sat['median']:>8.5f} | "
            f"{sat['pct_at_floor']:>5.1f}% | {sat['pct_at_ceiling']:>5.1f}%"
        )
    return "\n".join(lines)


def format_ablation_report(report: Phase05AblationReport) -> str:
    """Format full Phase 0.5 ablation report tables and verdict as plain ASCII text."""
    sections = [
        _format_cell_table(
            "Purged 7-Fold Walk-Forward (liquidate_fold_end=True)",
            report.purged_7fold_results,
        ),
        "",
        _format_cell_table(
            "Continuous OOS (bar 540 -> end, liquidate_fold_end=False)",
            report.continuous_oos_results,
        ),
        "",
        _format_comparisons_table(report.comparisons),
        "",
        _format_sensitivity_table(report.delta_max_sensitivity),
        "",
        f"COLD VERDICT: {report.verdict}",
    ]
    return "\n".join(sections)


def main(argv: list[str] | None = None) -> int:
    """Run Phase 0.5 2x2 ablation CLI and persist UTF-8 LF JSON report."""
    parser = argparse.ArgumentParser(
        description="Run Phase 0.5 2x2 factorial ablation and statistical significance tests."
    )
    parser.add_argument("--offline-cache-only", action="store_true", default=False)
    parser.add_argument("--cache-db", type=Path, default=_DEFAULT_CACHE_DB)
    parser.add_argument("--output-json", type=Path, default=_DEFAULT_OUTPUT_JSON)
    parser.add_argument("--years", type=float, default=_DEFAULT_YEARS)
    args = parser.parse_args(argv)

    config = EngineConfig()
    _times, aligned_bars, aligned_funding, funding_intervals = load_aligned_market_data(
        cache_db=args.cache_db,
        config=config,
        offline_cache_only=args.offline_cache_only,
        years=args.years,
    )
    report = run_phase05_ablation(
        aligned_bars=aligned_bars,
        aligned_funding=aligned_funding,
        funding_intervals=funding_intervals,
        base_config=config,
        years=args.years,
    )
    print(format_ablation_report(report))

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = report_to_dict(report)
        args.output_json.write_text(
            json.dumps(payload, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
