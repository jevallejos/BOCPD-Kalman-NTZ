"""Purged multi-fold walk-forward backtester and SQLite historical market data cache."""

import argparse
import json
import math
import sqlite3
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path
from typing import Literal

import numpy as np

from bocpd_kalman_ntz.domain.config import EngineConfig
from bocpd_kalman_ntz.domain.errors import (
    BocpdKalmanNtzError,
    RiskGateViolationError,
    StateCorruptionError,
)
from bocpd_kalman_ntz.domain.ports import MarketDataPort
from bocpd_kalman_ntz.domain.types import (
    BaselineAssetState,
    BocpdState,
    CandleBar,
    CovarianceState,
    FundingRateRecord,
    InstrumentSpec,
    KalmanState,
    RebalanceAction,
    VolatilityState,
    VolatilityStep,
)
from bocpd_kalman_ntz.engine.baseline_shadow import (
    compute_baseline_weights,
    initial_baseline_state,
    update_baseline_asset,
)
from bocpd_kalman_ntz.engine.portfolio_ntz import (
    compute_portfolio_decision,
    initial_covariance_state,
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

StrategyMode = Literal["bocpd_ntz", "baseline", "buy_and_hold"]

_DEFAULT_YEARS = 3.0
_DEFAULT_STRESS_BPS = 3.0
_PLATEAU_LAMBDAS: tuple[float, ...] = (40.0, 90.0)
_BPS_DIVISOR = 10_000.0
_PCT_MULTIPLIER = 100.0
_DEFAULT_CACHE_DB = Path("data/market_cache.sqlite")
_LIVE_SYNC_PAUSE_SECONDS = 0.05


@dataclass(frozen=True, slots=True)
class FoldMetrics:
    """Out-of-sample evaluation metrics for a single purged walk-forward fold."""

    fold_index: int
    start_time_ms: int
    end_time_ms: int
    num_bars: int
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


@dataclass(frozen=True, slots=True)
class StrategySimulationResult:
    """Aggregated purged walk-forward OOS metrics and per-fold breakdown."""

    label: str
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
    oos_bars: int
    folds: tuple[FoldMetrics, ...]


class MarketDataCache:
    """SQLite WAL cache for historical closed klines, funding rates, and instrument specs."""

    def __init__(self, cache_db_path: str | Path) -> None:
        self._db_path = Path(cache_db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=FULL;")
        return conn

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS klines (
                        symbol TEXT NOT NULL,
                        interval TEXT NOT NULL,
                        open_time_ms INTEGER NOT NULL,
                        close_time_ms INTEGER NOT NULL,
                        open REAL NOT NULL,
                        high REAL NOT NULL,
                        low REAL NOT NULL,
                        close REAL NOT NULL,
                        volume REAL NOT NULL,
                        turnover REAL NOT NULL,
                        PRIMARY KEY (symbol, interval, open_time_ms)
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS funding_rates (
                        symbol TEXT NOT NULL,
                        funding_time_ms INTEGER NOT NULL,
                        funding_rate REAL NOT NULL,
                        PRIMARY KEY (symbol, funding_time_ms)
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS instrument_specs (
                        symbol TEXT PRIMARY KEY,
                        tick_size TEXT NOT NULL,
                        qty_step TEXT NOT NULL,
                        min_order_qty TEXT NOT NULL,
                        max_order_qty TEXT NOT NULL,
                        min_notional_value TEXT NOT NULL,
                        funding_interval_minutes INTEGER NOT NULL
                    )
                    """
                )
        finally:
            conn.close()

    def upsert_klines(self, bars: list[CandleBar], interval: str) -> None:
        """Persist closed kline bars idempotently."""
        if not bars:
            return
        rows = [
            (
                b.symbol,
                interval,
                b.open_time_ms,
                b.close_time_ms,
                b.open,
                b.high,
                b.low,
                b.close,
                b.volume,
                b.turnover,
            )
            for b in bars
        ]
        conn = self._connect()
        try:
            with conn:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO klines (
                        symbol, interval, open_time_ms, close_time_ms,
                        open, high, low, close, volume, turnover
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
        finally:
            conn.close()

    def load_klines(
        self,
        symbol: str,
        interval: str,
        start_ms: int | None = None,
        end_ms: int | None = None,
    ) -> list[CandleBar]:
        """Load cached klines sorted ascending by open_time_ms."""
        sql = (
            "SELECT symbol, open_time_ms, close_time_ms, open, high, low, close, volume, turnover "
            "FROM klines WHERE symbol = ? AND interval = ? "
            "AND (? IS NULL OR open_time_ms >= ?) "
            "AND (? IS NULL OR open_time_ms <= ?) "
            "ORDER BY open_time_ms ASC"
        )
        conn = self._connect()
        try:
            rows = conn.execute(
                sql,
                (symbol, interval, start_ms, start_ms, end_ms, end_ms),
            ).fetchall()
        finally:
            conn.close()
        return [
            CandleBar(
                symbol=str(r[0]),
                open_time_ms=int(r[1]),
                close_time_ms=int(r[2]),
                open=float(r[3]),
                high=float(r[4]),
                low=float(r[5]),
                close=float(r[6]),
                volume=float(r[7]),
                turnover=float(r[8]),
            )
            for r in rows
        ]

    def get_kline_bounds(self, symbol: str, interval: str) -> tuple[int, int] | None:
        """Return (min_open_time_ms, max_open_time_ms) if cached klines exist."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT MIN(open_time_ms), MAX(open_time_ms) FROM klines "
                "WHERE symbol = ? AND interval = ?",
                (symbol, interval),
            ).fetchone()
        finally:
            conn.close()
        if row is None or row[0] is None or row[1] is None:
            return None
        return (int(row[0]), int(row[1]))

    def upsert_funding_rates(self, records: list[FundingRateRecord]) -> None:
        """Persist settled funding rate records idempotently."""
        if not records:
            return
        rows = [(r.symbol, r.funding_time_ms, r.funding_rate) for r in records]
        conn = self._connect()
        try:
            with conn:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO funding_rates (
                        symbol, funding_time_ms, funding_rate
                    ) VALUES (?, ?, ?)
                    """,
                    rows,
                )
        finally:
            conn.close()

    def load_funding_rates(
        self,
        symbol: str,
        start_ms: int | None = None,
        end_ms: int | None = None,
    ) -> list[FundingRateRecord]:
        """Load cached funding records sorted ascending by funding_time_ms."""
        sql = (
            "SELECT symbol, funding_time_ms, funding_rate "
            "FROM funding_rates WHERE symbol = ? "
            "AND (? IS NULL OR funding_time_ms >= ?) "
            "AND (? IS NULL OR funding_time_ms <= ?) "
            "ORDER BY funding_time_ms ASC"
        )
        conn = self._connect()
        try:
            rows = conn.execute(
                sql,
                (symbol, start_ms, start_ms, end_ms, end_ms),
            ).fetchall()
        finally:
            conn.close()
        return [
            FundingRateRecord(
                symbol=str(r[0]),
                funding_time_ms=int(r[1]),
                funding_rate=float(r[2]),
            )
            for r in rows
        ]

    def get_funding_bounds(self, symbol: str) -> tuple[int, int] | None:
        """Return (min_funding_time_ms, max_funding_time_ms) if cached funding exists."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT MIN(funding_time_ms), MAX(funding_time_ms) "
                "FROM funding_rates WHERE symbol = ?",
                (symbol,),
            ).fetchone()
        finally:
            conn.close()
        if row is None or row[0] is None or row[1] is None:
            return None
        return (int(row[0]), int(row[1]))

    def upsert_instrument_spec(self, spec: InstrumentSpec) -> None:
        """Persist exchange contract quantization and funding interval metadata."""
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO instrument_specs (
                        symbol, tick_size, qty_step, min_order_qty,
                        max_order_qty, min_notional_value, funding_interval_minutes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        spec.symbol,
                        str(spec.tick_size),
                        str(spec.qty_step),
                        str(spec.min_order_qty),
                        str(spec.max_order_qty),
                        str(spec.min_notional_value),
                        spec.funding_interval_minutes,
                    ),
                )
        finally:
            conn.close()

    def load_instrument_spec(self, symbol: str) -> InstrumentSpec | None:
        """Load cached contract metadata for a symbol, or None."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT symbol, tick_size, qty_step, min_order_qty, max_order_qty, "
                "min_notional_value, funding_interval_minutes "
                "FROM instrument_specs WHERE symbol = ?",
                (symbol,),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        return InstrumentSpec(
            symbol=str(row[0]),
            tick_size=Decimal(str(row[1])),
            qty_step=Decimal(str(row[2])),
            min_order_qty=Decimal(str(row[3])),
            max_order_qty=Decimal(str(row[4])),
            min_notional_value=Decimal(str(row[5])),
            funding_interval_minutes=int(row[6]),
        )


def sync_historical_data(
    client: MarketDataPort,
    config: EngineConfig,
    years: float,
    cache: MarketDataCache,
) -> tuple[int, int, dict[str, int]]:
    """Sync multi-year closed klines and settled funding rates into SQLite cache."""
    if not math.isfinite(years) or years <= 0.0:
        raise RiskGateViolationError(f"years must be finite and positive, got {years!r}.")

    end_ms = client.get_server_time_ms()
    total_bars = max(1, round(years * float(config.bars_per_year)))
    start_ms = max(0, end_ms - total_bars * config.interval_ms)
    funding_intervals: dict[str, int] = {}

    for sym in config.symbols:
        spec = client.get_instrument_spec(sym)
        cache.upsert_instrument_spec(spec)
        funding_intervals[sym] = spec.funding_interval_minutes

        k_bounds = cache.get_kline_bounds(sym, config.interval)
        if k_bounds is None:
            bars = client.get_closed_klines(
                sym,
                config.interval,
                start_ms,
                end_ms,
                now_ms=end_ms,
            )
            cache.upsert_klines(bars, config.interval)
        else:
            min_cached, max_cached = k_bounds
            if min_cached > start_ms + config.interval_ms:
                prefix_bars = client.get_closed_klines(
                    sym,
                    config.interval,
                    start_ms,
                    min_cached - 1,
                    now_ms=end_ms,
                )
                cache.upsert_klines(prefix_bars, config.interval)
            if max_cached + config.interval_ms < end_ms:
                suffix_bars = client.get_closed_klines(
                    sym,
                    config.interval,
                    max_cached + 1,
                    end_ms,
                    now_ms=end_ms,
                )
                cache.upsert_klines(suffix_bars, config.interval)

        f_bounds = cache.get_funding_bounds(sym)
        if f_bounds is None:
            funding = client.get_funding_history(sym, start_ms, end_ms)
            cache.upsert_funding_rates(funding)
        else:
            f_min, f_max = f_bounds
            f_interval_ms = spec.funding_interval_minutes * 60_000
            if f_min > start_ms + f_interval_ms:
                prefix_funding = client.get_funding_history(sym, start_ms, f_min - 1)
                cache.upsert_funding_rates(prefix_funding)
            if f_max + f_interval_ms < end_ms:
                suffix_funding = client.get_funding_history(sym, f_max + 1, end_ms)
                cache.upsert_funding_rates(suffix_funding)

    return start_ms, end_ms, funding_intervals


def align_market_data(
    klines_by_symbol: dict[str, list[CandleBar]],
    funding_by_symbol: dict[str, list[FundingRateRecord]],
    config: EngineConfig,
    *,
    min_bars: int = 2,
) -> tuple[list[int], dict[str, list[CandleBar]], dict[str, list[list[FundingRateRecord]]]]:
    """Intersect 4H timestamps across symbols and align settled funding to each bar."""
    if set(klines_by_symbol.keys()) != set(config.symbols):
        raise RiskGateViolationError("klines_by_symbol keys must match config.symbols.")

    bar_maps: dict[str, dict[int, CandleBar]] = {}
    common_times: set[int] | None = None

    for sym in config.symbols:
        sym_map = {b.open_time_ms: b for b in klines_by_symbol[sym]}
        bar_maps[sym] = sym_map
        sym_times = set(sym_map.keys())
        common_times = sym_times if common_times is None else (common_times & sym_times)

    if not common_times or len(common_times) < min_bars:
        raise BocpdKalmanNtzError(
            "Insufficient aligned closed bars across symbols to run simulation."
        )

    aligned_times = sorted(common_times)
    aligned_bars: dict[str, list[CandleBar]] = {
        sym: [bar_maps[sym][ts] for ts in aligned_times] for sym in config.symbols
    }

    aligned_funding: dict[str, list[list[FundingRateRecord]]] = {}
    for sym in config.symbols:
        records = sorted(
            funding_by_symbol.get(sym, []),
            key=lambda r: r.funding_time_ms,
        )
        per_bar: list[list[FundingRateRecord]] = []
        rec_idx = 0
        num_recs = len(records)
        for bar in aligned_bars[sym]:
            while rec_idx < num_recs and records[rec_idx].funding_time_ms <= bar.open_time_ms:
                rec_idx += 1
            bar_recs: list[FundingRateRecord] = []
            while rec_idx < num_recs and records[rec_idx].funding_time_ms <= bar.close_time_ms:
                bar_recs.append(records[rec_idx])
                rec_idx += 1
            per_bar.append(bar_recs)
        aligned_funding[sym] = per_bar

    return aligned_times, aligned_bars, aligned_funding


def build_purged_folds(num_bars: int, config: EngineConfig) -> list[tuple[int, int]]:
    """Build non-overlapping purged walk-forward OOS folds [fold_start, fold_end)."""
    folds: list[tuple[int, int]] = []
    cursor = config.wf_warmup_bars
    while cursor + config.wf_purge_bars + 1 < num_bars:
        fold_start = cursor + config.wf_purge_bars
        fold_end = min(num_bars, fold_start + config.wf_fold_bars)
        folds.append((fold_start, fold_end))
        cursor = fold_end
    if not folds:
        raise RiskGateViolationError(
            f"Dataset length {num_bars} too short for warmup ({config.wf_warmup_bars}) "
            f"+ purge ({config.wf_purge_bars})."
        )
    return folds


def _compute_metrics_from_series(
    returns: list[float],
    turnovers: list[float],
    costs: list[float],
    funding_rets: list[float],
    bars_per_year: int,
) -> tuple[float, float, float, float, float, float, float, float, float]:
    n = len(returns)
    if n == 0:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    ret_arr = np.asarray(returns, dtype=np.float64)
    equity_curve = np.cumprod(1.0 + ret_arr)
    final_equity = float(equity_curve[-1])
    total_return = final_equity - 1.0
    years_oos = float(n) / float(bars_per_year)

    cagr = (
        (final_equity ** (1.0 / years_oos) - 1.0)
        if (years_oos > 0.0 and final_equity > 0.0)
        else -1.0
    )

    mean_r = float(np.mean(ret_arr))
    std_r = float(np.std(ret_arr, ddof=1)) if n > 1 else 0.0
    ann_scale = math.sqrt(float(bars_per_year))
    sharpe = (mean_r / std_r) * ann_scale if std_r > 0.0 else 0.0

    downside = np.minimum(ret_arr, 0.0)
    down_dev = math.sqrt(float(np.mean(downside * downside)))
    sortino = (mean_r / down_dev) * ann_scale if down_dev > 0.0 else 0.0

    with_initial = np.concatenate(([1.0], equity_curve))
    running_peak = np.maximum.accumulate(with_initial)
    drawdowns = (with_initial / running_peak) - 1.0
    max_drawdown = abs(float(np.min(drawdowns)))
    calmar = (cagr / max_drawdown) if max_drawdown > 0.0 else 0.0

    total_turnover = float(sum(turnovers))
    total_cost = float(sum(costs))
    total_funding = float(sum(funding_rets))
    annualized_turnover = total_turnover / years_oos if years_oos > 0.0 else 0.0
    cost_drag_bps_per_year = (
        (total_cost / years_oos) * _BPS_DIVISOR if years_oos > 0.0 else 0.0
    )
    net_funding_return_pct = total_funding * _PCT_MULTIPLIER

    return (
        total_return,
        cagr,
        sharpe,
        sortino,
        max_drawdown,
        calmar,
        annualized_turnover,
        cost_drag_bps_per_year,
        net_funding_return_pct,
    )


def run_strategy_simulation(
    label: str,
    strategy_mode: StrategyMode,
    aligned_bars: dict[str, list[CandleBar]],
    aligned_funding: dict[str, list[list[FundingRateRecord]]],
    funding_intervals: dict[str, int],
    config: EngineConfig,
    folds: list[tuple[int, int]] | None = None,
) -> StrategySimulationResult:
    """Simulate a strategy causally across purged OOS walk-forward folds."""
    symbols = config.symbols
    num_bars = len(aligned_bars[symbols[0]])
    resolved_folds = build_purged_folds(num_bars, config) if folds is None else folds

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
        is_fold_end = active_fold is not None and t == (fold_bounds[active_fold][1] - 1)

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

        vol_steps: dict[str, VolatilityStep] = {}
        close_prices: dict[str, float] = {}
        for sym in symbols:
            bar = aligned_bars[sym][t]
            close_prices[sym] = bar.close
            v_step = update_volatility(vol_states[sym], bar.close, config)
            vol_steps[sym] = v_step
            vol_states[sym] = v_step.state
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

        decision_prev_weights = w_drifted if in_oos else {sym: 0.0 for sym in symbols}
        close_time_ms = aligned_bars[symbols[0]][t].close_time_ms
        decision, sigma_w_sq = compute_portfolio_decision(
            close_time_ms=close_time_ms,
            close_prices=close_prices,
            vol_steps=vol_steps,
            bocpd_states=bocpd_states,
            kalman_states=kalman_states,
            cov_state=cov_state,
            funding_bars=funding_ewmas,
            prev_weights=decision_prev_weights,
            prev_target_weights=prev_target_weights,
            prev_sigma_w_sq=sigma_w_sq,
            config=config,
        )
        prev_target_weights = decision.target_weights

        if not in_oos:
            prev_weights = {sym: 0.0 for sym in symbols}
            prev_stops = {sym: None for sym in symbols}
            continue

        if is_fold_end:
            w_next = {sym: 0.0 for sym in symbols}
            stops_next: dict[str, float | None] = {sym: None for sym in symbols}
        elif strategy_mode == "bocpd_ntz":
            w_next = decision.final_weights
            stops_next = decision.hard_stop_prices
            for sym in symbols:
                total_symbol_bars += 1
                if active_fold is not None:
                    fold_sym_bars[active_fold] += 1
                act = decision.actions[sym]
                if act == RebalanceAction.HOLD_NTZ:
                    total_ntz_holds += 1
                    if active_fold is not None:
                        fold_ntz_holds[active_fold] += 1
                elif act == RebalanceAction.BLOCKED_FRICTION_GATE:
                    total_friction_blocked += 1
                    if active_fold is not None:
                        fold_friction_blocked[active_fold] += 1
        elif strategy_mode == "baseline":
            w_next = compute_baseline_weights(baseline_states, vol_steps, cov_state, config)
            stops_next = {sym: None for sym in symbols}
        else:
            equal_w = 1.0 / float(len(symbols))
            w_next = (
                {sym: equal_w for sym in symbols}
                if is_fold_start
                else dict(w_drifted)
            )
            stops_next = {sym: None for sym in symbols}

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
        _tot_ret,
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

    return StrategySimulationResult(
        label=label,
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
        oos_bars=len(oos_returns),
        folds=tuple(fold_metrics),
    )


def run_phase0_walkforward(
    klines_by_symbol: dict[str, list[CandleBar]],
    funding_by_symbol: dict[str, list[FundingRateRecord]],
    funding_intervals: dict[str, int],
    base_config: EngineConfig | None = None,
    stress_bps: float = _DEFAULT_STRESS_BPS,
    plateau_lambdas: tuple[float, ...] = _PLATEAU_LAMBDAS,
) -> list[StrategySimulationResult]:
    """Run all Phase 0 purged walk-forward configurations and benchmarks."""
    config = base_config if base_config is not None else EngineConfig()
    _times, aligned_bars, aligned_funding = align_market_data(
        klines_by_symbol,
        funding_by_symbol,
        config,
    )
    stress_rate = stress_bps / _BPS_DIVISOR

    results: list[StrategySimulationResult] = [
        run_strategy_simulation(
            f"BOCPD-Kalman-NTZ (lambda={int(config.lambda_haz)}, base)",
            "bocpd_ntz",
            aligned_bars,
            aligned_funding,
            funding_intervals,
            config,
        )
    ]

    for lam in plateau_lambdas:
        lam_cfg = replace(config, lambda_haz=lam)
        results.append(
            run_strategy_simulation(
                f"BOCPD-Kalman-NTZ (lambda={int(lam)}, plateau)",
                "bocpd_ntz",
                aligned_bars,
                aligned_funding,
                funding_intervals,
                lam_cfg,
            )
        )

    stress_cfg = replace(config, extra_cost_rate=config.extra_cost_rate + stress_rate)
    stress_label = (
        f"BOCPD-Kalman-NTZ (lambda={int(config.lambda_haz)}, "
        f"+{int(stress_bps)} bps/side stress)"
    )
    results.extend(
        [
            run_strategy_simulation(
                stress_label,
                "bocpd_ntz",
                aligned_bars,
                aligned_funding,
                funding_intervals,
                stress_cfg,
            ),
            run_strategy_simulation(
                "Baseline Shadow (Donchian 20/10 + Dual-EMA 12/48, base)",
                "baseline",
                aligned_bars,
                aligned_funding,
                funding_intervals,
                config,
            ),
            run_strategy_simulation(
                f"Baseline Shadow (+{int(stress_bps)} bps/side stress)",
                "baseline",
                aligned_bars,
                aligned_funding,
                funding_intervals,
                stress_cfg,
            ),
            run_strategy_simulation(
                "Buy & Hold (Equal-Weight BTC/ETH/SOL)",
                "buy_and_hold",
                aligned_bars,
                aligned_funding,
                funding_intervals,
                config,
            ),
        ]
    )
    return results


def _result_to_dict(res: StrategySimulationResult) -> dict[str, object]:
    return {
        "label": res.label,
        "oos_bars": res.oos_bars,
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
        "folds": [
            {
                "fold_index": f.fold_index,
                "start_time_ms": f.start_time_ms,
                "end_time_ms": f.end_time_ms,
                "num_bars": f.num_bars,
                "total_return": f.total_return,
                "cagr": f.cagr,
                "sharpe": f.sharpe,
                "sortino": f.sortino,
                "max_drawdown": f.max_drawdown,
                "calmar": f.calmar,
                "annualized_turnover": f.annualized_turnover,
                "cost_drag_bps_per_year": f.cost_drag_bps_per_year,
                "net_funding_return_pct": f.net_funding_return_pct,
                "total_rebalance_trades": f.total_rebalance_trades,
                "hard_stop_count": f.hard_stop_count,
                "ntz_hold_pct": f.ntz_hold_pct,
                "friction_blocked_count": f.friction_blocked_count,
            }
            for f in res.folds
        ],
    }


def _format_summary_table(results: list[StrategySimulationResult]) -> str:
    header = (
        f"{'Strategy':<56} | {'CAGR':>7} | {'Sharpe':>6} | {'Sortino':>7} | "
        f"{'MaxDD':>7} | {'Calmar':>6} | {'Turn/yr':>7} | {'CostBps':>7} | "
        f"{'Fund%':>6} | {'Trades':>6} | {'Stops':>5} | {'NTZ%':>6}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in results:
        lines.append(
            f"{r.label:<56} | {r.cagr * _PCT_MULTIPLIER:>6.2f}% | {r.sharpe:>6.2f} | "
            f"{r.sortino:>7.2f} | {r.max_drawdown * _PCT_MULTIPLIER:>6.2f}% | "
            f"{r.calmar:>6.2f} | {r.annualized_turnover:>7.2f} | "
            f"{r.cost_drag_bps_per_year:>7.1f} | {r.net_funding_return_pct:>5.2f}% | "
            f"{r.total_rebalance_trades:>6d} | {r.hard_stop_count:>5d} | "
            f"{r.ntz_hold_pct:>5.1f}%"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Run Phase 0 purged walk-forward validation CLI."""
    parser = argparse.ArgumentParser(
        description="Run Phase 0 purged walk-forward backtest on Bybit 4H perpetual data."
    )
    parser.add_argument("--years", type=float, default=_DEFAULT_YEARS)
    parser.add_argument("--cache-db", type=Path, default=_DEFAULT_CACHE_DB)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--offline-cache-only", action="store_true", default=False)
    args = parser.parse_args(argv)

    config = EngineConfig()
    cache = MarketDataCache(args.cache_db)

    klines_by_symbol: dict[str, list[CandleBar]] = {}
    funding_by_symbol: dict[str, list[FundingRateRecord]] = {}
    funding_intervals: dict[str, int] = {}

    if args.offline_cache_only:
        for sym in config.symbols:
            bars = cache.load_klines(sym, config.interval)
            if not bars:
                raise StateCorruptionError(
                    f"Offline cache missing klines for {sym} in {args.cache_db}."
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
        with BybitV5Client(config, request_pause_seconds=_LIVE_SYNC_PAUSE_SECONDS) as client:
            start_ms, end_ms, funding_intervals = sync_historical_data(
                client,
                config,
                args.years,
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

    results = run_phase0_walkforward(
        klines_by_symbol=klines_by_symbol,
        funding_by_symbol=funding_by_symbol,
        funding_intervals=funding_intervals,
        base_config=config,
    )
    print(_format_summary_table(results))

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "years": args.years,
            "symbols": list(config.symbols),
            "interval": config.interval,
            "wf_warmup_bars": config.wf_warmup_bars,
            "wf_purge_bars": config.wf_purge_bars,
            "wf_fold_bars": config.wf_fold_bars,
            "results": [_result_to_dict(r) for r in results],
        }
        args.output_json.write_text(
            json.dumps(payload, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
