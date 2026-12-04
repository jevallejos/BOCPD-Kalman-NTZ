"""Phase 1.4 small-capital ($250/$500/$1,000) & floor-$5 altcoin universes 5Y OOS audit."""

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from bocpd_kalman_ntz.app.backtest_walkforward import MarketDataCache, align_market_data
from bocpd_kalman_ntz.app.discrete_capital_audit import (
    AnnualDcaBreakdownRow,
    ScenarioAuditMetrics,
    ScenarioSimulationOutput,
    compute_annual_dca_breakdown,
    simulate_continuous_control,
    simulate_discrete_engine,
    simulate_risk_free_baseline,
    simulate_spot_dca_ew_baseline,
)
from bocpd_kalman_ntz.app.phase05_ablation import (
    PrecomputedAblationInputs,
    precompute_ablation_inputs,
)
from bocpd_kalman_ntz.app.phase06_long_horizon_audit import (
    DataCoverageReport,
    audit_data_coverage,
)
from bocpd_kalman_ntz.domain.config import EngineConfig
from bocpd_kalman_ntz.domain.errors import (
    NumericalInstabilityError,
    RiskGateViolationError,
    StateCorruptionError,
)
from bocpd_kalman_ntz.domain.types import CandleBar, FundingRateRecord, InstrumentSpec
from bocpd_kalman_ntz.engine.ablation_stats import ledoit_wolf_sharpe_hac_test
from bocpd_kalman_ntz.infra.bybit_v5_client import (
    BybitV5Client,
    effective_min_notional_usdt,
)

UniverseId = Literal[
    "U0_MAJORS",
    "U1_FLOOR5_3P",
    "U2_BTC_PROXY_3P",
    "U3_FLOOR5_4P",
    "U4_ETH_ANCHOR_3P",
]
DcaRegimeId = Literal["NODCA", "DCA50", "DCA100"]
FrictionProfileId = Literal["base", "alt_stress"]
Phase14CellVerdict = Literal["GO_SMALL_CAP", "CONDITIONAL_MICROSTRUCTURE_ONLY", "NO_GO"]

CANDIDATE_POOL: tuple[str, ...] = (
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "LINKUSDT",
    "LTCUSDT",
    "ADAUSDT",
    "DOGEUSDT",
    "AVAXUSDT",
)
FALLBACK_PRIORITY: tuple[str, ...] = ("ADAUSDT", "DOGEUSDT", "AVAXUSDT")
PRE_REGISTERED_UNIVERSES: dict[UniverseId, tuple[str, ...]] = {
    "U0_MAJORS": ("BTCUSDT", "ETHUSDT", "SOLUSDT"),
    "U1_FLOOR5_3P": ("SOLUSDT", "XRPUSDT", "LINKUSDT"),
    "U2_BTC_PROXY_3P": ("LTCUSDT", "SOLUSDT", "XRPUSDT"),
    "U3_FLOOR5_4P": ("SOLUSDT", "XRPUSDT", "LINKUSDT", "ADAUSDT"),
    "U4_ETH_ANCHOR_3P": ("ETHUSDT", "SOLUSDT", "XRPUSDT"),
}
UNIVERSE_ORDER: tuple[UniverseId, ...] = (
    "U0_MAJORS",
    "U1_FLOOR5_3P",
    "U2_BTC_PROXY_3P",
    "U3_FLOOR5_4P",
    "U4_ETH_ANCHOR_3P",
)
ALT_UNIVERSE_IDS: tuple[UniverseId, ...] = (
    "U1_FLOOR5_3P",
    "U2_BTC_PROXY_3P",
    "U3_FLOOR5_4P",
    "U4_ETH_ANCHOR_3P",
)

DEFAULT_CAPITALS_USDT: tuple[float, ...] = (250.0, 500.0, 1000.0, 2000.0)
SMALL_CAP_TIERS_USDT: tuple[float, ...] = (250.0, 500.0, 1000.0)
MICROSTRUCTURE_CAPITALS_USDT: tuple[float, ...] = (250.0, 500.0, 1000.0, 2000.0)
DEFAULT_DCA_REGIMES: tuple[tuple[DcaRegimeId, float], ...] = (
    ("NODCA", 0.0),
    ("DCA50", 50.0),
    ("DCA100", 100.0),
)
FRICTION_PROFILES: dict[FrictionProfileId, float] = {
    "base": 1.0,
    "alt_stress": 2.5,
}
DEFAULT_ALT_CACHE_DB = Path("data/market_cache_5y_alts.sqlite")
DEFAULT_PHASE14_OUTPUT_JSON = Path("DOCS/artifacts/phase14_small_cap_alts_results.json")
PROTECTED_CACHE_FILENAMES: frozenset[str] = frozenset(
    {"market_cache.sqlite", "market_cache_5y.sqlite"}
)

DEFAULT_YEARS = 5.0
DEFAULT_MIN_OOS_BARS = 10_000
_MIN_VIABLE_SHARPE = 0.85
_MAX_VIABLE_MAXDD = 0.15
_MAX_VIABLE_SKIP_RATE = 0.35
_MIN_SHARPE_RETENTION = 0.75
_UTC_FORMAT = "%Y-%m-%d %H:%M UTC"
_EPS = 1e-12


@dataclass(frozen=True, slots=True)
class SymbolMicrostructureAudit:
    """Bybit exchange specifications, 5Y coverage, and small-capital weight quantum audit."""

    symbol: str
    qty_step: str
    min_order_qty: str
    max_order_qty: str
    tick_size: str
    min_notional_value: str
    funding_interval_minutes: int
    last_close_price: float
    effective_min_notional_usdt: float
    effective_min_notional_usdt_str: str
    alpha_by_capital: dict[str, float]
    rho_by_capital: dict[str, float]
    vol_annualized_5y: float
    first_bar_utc: str
    last_bar_utc: str
    total_bars_cached: int
    missing_bars_count: int
    funding_records_count: int
    eligible: bool


@dataclass(frozen=True, slots=True)
class UniverseResolution:
    """Resolved pre-registered universe with explicit fallback substitutions and mean corr."""

    universe_id: UniverseId
    pre_registered_symbols: tuple[str, ...]
    resolved_symbols: tuple[str, ...]
    substitutions: tuple[dict[str, str], ...]
    avg_pairwise_corr: float


@dataclass(frozen=True, slots=True)
class FrictionCellDiagnostics:
    """Full Phase 1.4 diagnostics for one (universe, capital, dca, friction) simulation."""

    universe_id: UniverseId
    symbols: tuple[str, ...]
    initial_capital_usdt: float
    dca_regime: DcaRegimeId
    monthly_dca_usdt: float
    friction_profile: FrictionProfileId
    slippage_multiplier: float
    effective_cost_bps_per_side: float
    metrics: ScenarioAuditMetrics
    continuous_twr_sharpe: float
    continuous_twr_cagr: float
    continuous_twr_max_drawdown: float
    b1_net_pnl_usdt: float
    b2_net_pnl_usdt: float
    b2_twr_sharpe: float
    b2_twr_cagr: float
    b2_twr_max_drawdown: float
    b2_mwr_xirr: float
    excess_pnl_vs_b1_usdt: float
    hold_ntz_rate: float
    avg_pairwise_corr: float
    sharpe_retention_ratio: float
    checks: dict[str, bool]


@dataclass(frozen=True, slots=True)
class HolmBonferroniComparison:
    """Ledoit-Wolf HAC Sharpe equality test with Holm-Bonferroni M=5 adjustment."""

    comparison_family: Literal["vs_b2_spot", "vs_u0_majors"]
    universe_id: UniverseId
    benchmark_id: str
    initial_capital_usdt: float
    dca_regime: DcaRegimeId
    friction_profile: FrictionProfileId
    n_bars: int
    sr_diff_ann_lw: float
    z_lw: float
    p_raw_lw: float
    p_holm_bonferroni: float
    lag_lw: int
    m_hypotheses: int
    significant_at_0_10: bool
    degenerate_zero_var: bool


@dataclass(frozen=True, slots=True)
class Phase14CellSummary:
    """Combined base + alt_stress evaluation and deterministic verdict per cell."""

    universe_id: UniverseId
    symbols: tuple[str, ...]
    initial_capital_usdt: float
    dca_regime: DcaRegimeId
    monthly_dca_usdt: float
    base: FrictionCellDiagnostics
    alt_stress: FrictionCellDiagnostics
    verdict: Phase14CellVerdict
    verdict_criteria: dict[str, object]


@dataclass(frozen=True, slots=True)
class Phase14AuditReport:
    """Complete Phase 1.4 multi-universe small-capital 5Y OOS audit report."""

    cache_db: str
    interval: str
    wf_warmup_bars: int
    delta_max: float
    coverage: DataCoverageReport
    candidate_audits: tuple[SymbolMicrostructureAudit, ...]
    universes: tuple[UniverseResolution, ...]
    cells: tuple[Phase14CellSummary, ...]
    comparisons_vs_b2: tuple[HolmBonferroniComparison, ...]
    comparisons_vs_u0: tuple[HolmBonferroniComparison, ...]
    best_alt_universe_id: UniverseId
    best_overall_universe_id: UniverseId
    annual_breakdown_500_nodca_base: tuple[AnnualDcaBreakdownRow, ...]
    annual_breakdown_500_dca100_base: tuple[AnnualDcaBreakdownRow, ...]
    verdict_by_capital: dict[str, dict[str, object]]


def _format_utc(timestamp_ms: int) -> str:
    return datetime.fromtimestamp(timestamp_ms / 1000.0, tz=UTC).strftime(_UTC_FORMAT)


def _validate_positive_float(name: str, value: float, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not math.isfinite(value):
        raise RiskGateViolationError(f"{name} must be finite, got {value!r}.")
    if allow_zero:
        if value < 0.0:
            raise RiskGateViolationError(f"{name} must be >= 0, got {value!r}.")
    elif value <= 0.0:
        raise RiskGateViolationError(f"{name} must be > 0, got {value!r}.")
    return float(value)


def _validate_cache_path_isolated(cache_db: Path) -> None:
    if cache_db.name in PROTECTED_CACHE_FILENAMES:
        raise RiskGateViolationError(
            f"Refusing to modify protected base cache {cache_db.name!r}; "
            "use isolated altcoin cache data/market_cache_5y_alts.sqlite."
        )


def compute_symbol_microstructure(
    spec: InstrumentSpec,
    last_close_price: float,
    *,
    capitals: Sequence[float] = MICROSTRUCTURE_CAPITALS_USDT,
    delta_max: float = 0.15,
) -> tuple[Decimal, dict[str, float], dict[str, float]]:
    """Compute effective min notional N_min, weight quantum alpha_i(E), and rho_i(E)."""
    price = _validate_positive_float("last_close_price", last_close_price)
    d_max = _validate_positive_float("delta_max", delta_max)
    if not capitals:
        raise RiskGateViolationError("capitals must be non-empty.")

    eff_notional = effective_min_notional_usdt(spec, price)
    min_qty_notional = spec.min_order_qty * Decimal(str(price))
    n_min = max(eff_notional, min_qty_notional)
    n_min_float = float(n_min)

    alpha_by_cap: dict[str, float] = {}
    rho_by_cap: dict[str, float] = {}
    for cap in capitals:
        cap_f = _validate_positive_float("capital", cap)
        key = str(int(cap_f)) if cap_f.is_integer() else f"{cap_f:g}"
        alpha_val = n_min_float / cap_f
        alpha_by_cap[key] = alpha_val
        rho_by_cap[key] = alpha_val / d_max

    return n_min, alpha_by_cap, rho_by_cap


def holm_bonferroni_adjust(
    p_values: Sequence[float],
    *,
    m_total: int | None = None,
) -> tuple[float, ...]:
    """Adjust raw p-values using Holm-Bonferroni step-down multiplicity correction."""
    n = len(p_values)
    if n == 0:
        raise RiskGateViolationError("p_values must be non-empty for Holm-Bonferroni adjustment.")
    m = n if m_total is None else m_total
    if isinstance(m, bool) or m < n:
        raise RiskGateViolationError(
            f"m_total ({m!r}) must be an integer >= len(p_values) ({n})."
        )

    cleaned: list[float] = []
    for idx, p in enumerate(p_values):
        if isinstance(p, bool) or not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise NumericalInstabilityError(
                f"p_values[{idx}] must be finite in [0.0, 1.0], got {p!r}."
            )
        cleaned.append(float(p))

    order = sorted(range(n), key=lambda i: (cleaned[i], i))
    adjusted_sorted = [0.0] * n
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        mult = float(m - rank)
        candidate = min(1.0, mult * cleaned[orig_idx])
        running_max = max(running_max, candidate)
        adjusted_sorted[rank] = running_max

    adjusted_out = [0.0] * n
    for rank, orig_idx in enumerate(order):
        adjusted_out[orig_idx] = min(1.0, max(0.0, adjusted_sorted[rank]))
    return tuple(adjusted_out)


def compute_annualized_volatility(
    bars: Sequence[CandleBar],
    bars_per_year: int = 2190,
) -> float:
    """Compute sample annualized log-return volatility across sequential CandleBars."""
    if isinstance(bars_per_year, bool) or bars_per_year <= 0:
        raise RiskGateViolationError(f"bars_per_year must be positive, got {bars_per_year!r}.")
    if len(bars) < 2:
        return 0.0
    closes = np.asarray([b.close for b in bars], dtype=np.float64)
    if not bool(np.all(np.isfinite(closes))) or not bool(np.all(closes > 0.0)):
        raise NumericalInstabilityError("Close prices must be finite and positive.")
    log_rets = np.diff(np.log(closes))
    if log_rets.size < 2:
        return 0.0
    vol_bar = float(np.std(log_rets, ddof=1))
    return vol_bar * math.sqrt(float(bars_per_year))


def compute_avg_pairwise_correlation(
    aligned_bars: dict[str, list[CandleBar]],
    symbols: tuple[str, ...],
    start_index: int = 0,
) -> float:
    """Compute mean off-diagonal Pearson correlation of OOS 4H log returns in a universe."""
    if len(symbols) < 2:
        return 1.0
    if start_index < 0:
        raise RiskGateViolationError(f"start_index must be >= 0, got {start_index}.")

    ret_rows: list[NDArray[np.float64]] = []
    for sym in symbols:
        sym_bars = aligned_bars[sym]
        if start_index >= len(sym_bars) - 1:
            raise RiskGateViolationError(
                f"Insufficient bars for pairwise correlation on {sym}: "
                f"len={len(sym_bars)}, start_index={start_index}."
            )
        closes = np.asarray([b.close for b in sym_bars[start_index:]], dtype=np.float64)
        if not bool(np.all(np.isfinite(closes))) or not bool(np.all(closes > 0.0)):
            raise NumericalInstabilityError(f"Non-positive close prices in {sym}.")
        ret_rows.append(np.diff(np.log(closes)))

    matrix = np.vstack(ret_rows)
    stds = np.std(matrix, axis=1, ddof=1)
    if bool(np.any(stds <= _EPS)):
        return 0.0
    corr = np.asarray(np.corrcoef(matrix), dtype=np.float64)
    n_syms = len(symbols)
    off_diag_vals: list[float] = []
    for i in range(n_syms):
        for j in range(i + 1, n_syms):
            val = float(corr[i, j])
            if math.isfinite(val):
                off_diag_vals.append(float(np.clip(val, -1.0, 1.0)))
    if not off_diag_vals:
        return 0.0
    return float(sum(off_diag_vals) / float(len(off_diag_vals)))


def _safe_ledoit_wolf_compare(
    returns_a: Sequence[float],
    returns_b: Sequence[float],
    *,
    bars_per_year: int,
) -> tuple[float, float, float, int, bool]:
    arr_a = np.asarray(returns_a, dtype=np.float64)
    arr_b = np.asarray(returns_b, dtype=np.float64)
    n_bars = int(arr_a.size)
    if n_bars < 2 or n_bars != int(arr_b.size):
        raise NumericalInstabilityError(
            f"Invalid return lengths for Ledoit-Wolf comparison: {arr_a.size} vs {arr_b.size}."
        )
    auto_lag = min(
        n_bars - 1,
        max(0, math.floor(4.0 * ((float(n_bars) / 100.0) ** (2.0 / 9.0)))),
    )
    std_a = float(np.std(arr_a))
    std_b = float(np.std(arr_b))
    if std_a <= _EPS or std_b <= _EPS:
        sr_a_ann = (
            (float(np.mean(arr_a)) / std_a) * math.sqrt(float(bars_per_year))
            if std_a > _EPS
            else 0.0
        )
        sr_b_ann = (
            (float(np.mean(arr_b)) / std_b) * math.sqrt(float(bars_per_year))
            if std_b > _EPS
            else 0.0
        )
        return (sr_a_ann - sr_b_ann, 0.0, 1.0, auto_lag, True)
    sr_diff, z_lw, p_lw, lag_lw = ledoit_wolf_sharpe_hac_test(
        arr_a,
        arr_b,
        bars_per_year=bars_per_year,
        eps=_EPS,
    )
    return (sr_diff, z_lw, p_lw, lag_lw, False)


def _sync_symbol_klines_and_gaps(
    client: BybitV5Client,
    cache: MarketDataCache,
    symbol: str,
    interval: str,
    interval_ms: int,
    start_ms: int,
    latest_closed_open_ms: int,
    end_close_ms: int,
    now_ms: int,
) -> None:
    k_bounds = cache.get_kline_bounds(symbol, interval)
    if k_bounds is None:
        bars = client.get_closed_klines(
            symbol, interval, start_ms, end_close_ms, now_ms=now_ms
        )
        cache.upsert_klines(bars, interval)
    else:
        min_cached, max_cached = k_bounds
        if min_cached > start_ms:
            prefix_bars = client.get_closed_klines(
                symbol, interval, start_ms, min_cached - 1, now_ms=now_ms
            )
            cache.upsert_klines(prefix_bars, interval)
        if max_cached < latest_closed_open_ms:
            suffix_bars = client.get_closed_klines(
                symbol, interval, max_cached + 1, end_close_ms, now_ms=now_ms
            )
            cache.upsert_klines(suffix_bars, interval)

    cached = cache.load_klines(symbol, interval, start_ms=start_ms, end_ms=latest_closed_open_ms)
    for idx in range(1, len(cached)):
        prev_ts = cached[idx - 1].open_time_ms
        curr_ts = cached[idx].open_time_ms
        if curr_ts - prev_ts > interval_ms:
            gap_bars = client.get_closed_klines(
                symbol, interval, prev_ts + 1, curr_ts - 1, now_ms=now_ms
            )
            cache.upsert_klines(gap_bars, interval)


def sync_alt_universe_cache(
    cache_db: Path = DEFAULT_ALT_CACHE_DB,
    config: EngineConfig | None = None,
    *,
    symbols: tuple[str, ...] = CANDIDATE_POOL,
    years: float = DEFAULT_YEARS,
    request_pause_seconds: float = 0.08,
    max_get_retries: int = 5,
    retry_base_delay_sec: float = 1.0,
    progress: bool = True,
) -> tuple[int, int]:
    """Incrementally download 5Y closed klines, funding history, and specs to alt SQLite cache."""
    _validate_cache_path_isolated(cache_db)
    cfg = config if config is not None else EngineConfig()
    _validate_positive_float("years", years)
    cache = MarketDataCache(cache_db)

    with BybitV5Client(
        cfg,
        request_pause_seconds=request_pause_seconds,
        max_get_retries=max_get_retries,
        retry_base_delay_sec=retry_base_delay_sec,
    ) as client:
        now_ms = client.get_server_time_ms()
        latest_closed_open_ms = ((now_ms // cfg.interval_ms) - 1) * cfg.interval_ms
        end_close_ms = latest_closed_open_ms + cfg.interval_ms
        total_bars = max(1, round(years * float(cfg.bars_per_year)))
        start_ms = max(0, latest_closed_open_ms - (total_bars - 1) * cfg.interval_ms)

        for idx, sym in enumerate(symbols, start=1):
            spec = client.get_instrument_spec(sym)
            cache.upsert_instrument_spec(spec)
            _sync_symbol_klines_and_gaps(
                client=client,
                cache=cache,
                symbol=sym,
                interval=cfg.interval,
                interval_ms=cfg.interval_ms,
                start_ms=start_ms,
                latest_closed_open_ms=latest_closed_open_ms,
                end_close_ms=end_close_ms,
                now_ms=now_ms,
            )

            f_bounds = cache.get_funding_bounds(sym)
            f_interval_ms = spec.funding_interval_minutes * 60_000
            if f_bounds is None:
                funding = client.get_funding_history(sym, start_ms, end_close_ms)
                cache.upsert_funding_rates(funding)
            else:
                f_min, f_max = f_bounds
                if f_min > start_ms + f_interval_ms:
                    prefix_funding = client.get_funding_history(sym, start_ms, f_min - 1)
                    cache.upsert_funding_rates(prefix_funding)
                if f_max + f_interval_ms < end_close_ms:
                    suffix_funding = client.get_funding_history(sym, f_max + 1, end_close_ms)
                    cache.upsert_funding_rates(suffix_funding)

            if progress:
                n_bars = len(cache.load_klines(sym, cfg.interval, start_ms, latest_closed_open_ms))
                n_fund = len(cache.load_funding_rates(sym, start_ms, end_close_ms))
                print(
                    f"[Sync {idx}/{len(symbols)}] {sym:<9s}: "
                    f"klines={n_bars}, funding={n_fund}, "
                    f"qty_step={spec.qty_step}, min_notional={spec.min_notional_value}",
                    flush=True,
                )

    return start_ms, end_close_ms


def load_candidate_pool_from_cache(
    cache_db: Path,
    config: EngineConfig,
    *,
    symbols: tuple[str, ...] = CANDIDATE_POOL,
) -> tuple[
    dict[str, list[CandleBar]],
    dict[str, list[FundingRateRecord]],
    dict[str, InstrumentSpec],
]:
    """Load cached klines, funding records, and InstrumentSpecs offline for candidate pool."""
    if not cache_db.is_file():
        raise StateCorruptionError(f"Altcoin cache database does not exist: {cache_db}.")
    cache = MarketDataCache(cache_db)
    klines_by_symbol: dict[str, list[CandleBar]] = {}
    funding_by_symbol: dict[str, list[FundingRateRecord]] = {}
    specs_by_symbol: dict[str, InstrumentSpec] = {}
    for sym in symbols:
        klines_by_symbol[sym] = cache.load_klines(sym, config.interval)
        funding_by_symbol[sym] = cache.load_funding_rates(sym)
        spec = cache.load_instrument_spec(sym)
        if spec is not None:
            specs_by_symbol[sym] = spec
    return klines_by_symbol, funding_by_symbol, specs_by_symbol


def _build_reference_grid(
    klines_by_symbol: dict[str, list[CandleBar]],
    config: EngineConfig,
    *,
    min_oos_bars: int,
) -> list[int]:
    control_symbols = PRE_REGISTERED_UNIVERSES["U0_MAJORS"]
    first_opens: list[int] = []
    last_opens: list[int] = []
    for sym in control_symbols:
        bars = klines_by_symbol.get(sym, [])
        if len(bars) < 2:
            raise RiskGateViolationError(
                f"Control universe symbol {sym!r} missing sufficient kline bars."
            )
        first_opens.append(bars[0].open_time_ms)
        last_opens.append(bars[-1].open_time_ms)

    min_ts = max(first_opens)
    max_ts = min(last_opens)
    if max_ts <= min_ts or ((max_ts - min_ts) % config.interval_ms) != 0:
        raise RiskGateViolationError(
            f"Control universe timestamp span {min_ts}..{max_ts} is incompatible with "
            f"interval_ms={config.interval_ms}."
        )
    grid = list(range(min_ts, max_ts + 1, config.interval_ms))
    oos_count = len(grid) - config.wf_warmup_bars
    if oos_count < min_oos_bars:
        raise RiskGateViolationError(
            f"Aligned common window has only {oos_count} OOS bars (< {min_oos_bars})."
        )
    return grid


def _audit_single_candidate(
    sym: str,
    bars: list[CandleBar],
    funding: list[FundingRateRecord],
    spec: InstrumentSpec | None,
    expected_grid: list[int],
    config: EngineConfig,
) -> SymbolMicrostructureAudit:
    expected_set = set(expected_grid)
    bar_by_ts = {b.open_time_ms: b for b in bars}
    missing_count = sum(1 for ts in expected_grid if ts not in bar_by_ts)

    window_bars = [bar_by_ts[ts] for ts in expected_grid if ts in bar_by_ts]
    if not window_bars:
        window_bars = list(bars)

    last_close = float(window_bars[-1].close) if window_bars else 0.0
    first_utc = _format_utc(window_bars[0].open_time_ms) if window_bars else "N/A"
    last_utc = _format_utc(window_bars[-1].close_time_ms) if window_bars else "N/A"
    vol_ann = compute_annualized_volatility(window_bars, config.bars_per_year)

    grid_start = expected_grid[0]
    grid_end_close = expected_grid[-1] + config.interval_ms
    funding_in_window = sum(
        1 for rec in funding if grid_start <= rec.funding_time_ms <= grid_end_close
    )

    if spec is not None and last_close > 0.0:
        n_min, alpha_map, rho_map = compute_symbol_microstructure(
            spec,
            last_close,
            capitals=MICROSTRUCTURE_CAPITALS_USDT,
            delta_max=config.delta_max,
        )
        eligible = (missing_count == 0) and (len(bar_by_ts) > 0) and all(
            ts in bar_by_ts for ts in expected_set
        )
        return SymbolMicrostructureAudit(
            symbol=sym,
            qty_step=format(spec.qty_step, "f"),
            min_order_qty=format(spec.min_order_qty, "f"),
            max_order_qty=format(spec.max_order_qty, "f"),
            tick_size=format(spec.tick_size, "f"),
            min_notional_value=format(spec.min_notional_value, "f"),
            funding_interval_minutes=spec.funding_interval_minutes,
            last_close_price=last_close,
            effective_min_notional_usdt=float(n_min),
            effective_min_notional_usdt_str=format(n_min, "f"),
            alpha_by_capital=alpha_map,
            rho_by_capital=rho_map,
            vol_annualized_5y=vol_ann,
            first_bar_utc=first_utc,
            last_bar_utc=last_utc,
            total_bars_cached=len(bars),
            missing_bars_count=missing_count,
            funding_records_count=funding_in_window,
            eligible=eligible,
        )

    return SymbolMicrostructureAudit(
        symbol=sym,
        qty_step="MISSING",
        min_order_qty="MISSING",
        max_order_qty="MISSING",
        tick_size="MISSING",
        min_notional_value="MISSING",
        funding_interval_minutes=config.default_funding_interval_minutes,
        last_close_price=last_close,
        effective_min_notional_usdt=0.0,
        effective_min_notional_usdt_str="0",
        alpha_by_capital={},
        rho_by_capital={},
        vol_annualized_5y=vol_ann,
        first_bar_utc=first_utc,
        last_bar_utc=last_utc,
        total_bars_cached=len(bars),
        missing_bars_count=missing_count,
        funding_records_count=funding_in_window,
        eligible=False,
    )


def audit_candidates_and_resolve_universes(
    *,
    klines_by_symbol: dict[str, list[CandleBar]],
    funding_by_symbol: dict[str, list[FundingRateRecord]],
    specs_by_symbol: dict[str, InstrumentSpec],
    config: EngineConfig,
    candidate_pool: tuple[str, ...] = CANDIDATE_POOL,
    min_oos_bars: int = DEFAULT_MIN_OOS_BARS,
) -> tuple[
    list[int],
    tuple[SymbolMicrostructureAudit, ...],
    tuple[UniverseResolution, ...],
]:
    """Audit live specs & 5Y zero-gap eligibility and resolve U0..U4 deterministically."""
    expected_grid = _build_reference_grid(
        klines_by_symbol,
        config,
        min_oos_bars=min_oos_bars,
    )
    audits: list[SymbolMicrostructureAudit] = []
    audit_by_sym: dict[str, SymbolMicrostructureAudit] = {}
    for sym in candidate_pool:
        audit = _audit_single_candidate(
            sym=sym,
            bars=klines_by_symbol.get(sym, []),
            funding=funding_by_symbol.get(sym, []),
            spec=specs_by_symbol.get(sym),
            expected_grid=expected_grid,
            config=config,
        )
        audits.append(audit)
        audit_by_sym[sym] = audit

    for ctrl_sym in PRE_REGISTERED_UNIVERSES["U0_MAJORS"]:
        ctrl_audit = audit_by_sym[ctrl_sym]
        if not ctrl_audit.eligible:
            raise RiskGateViolationError(
                f"Control symbol {ctrl_sym!r} failed strict 5Y coverage: "
                f"missing_bars_count={ctrl_audit.missing_bars_count}."
            )

    eligible_set = {sym for sym, a in audit_by_sym.items() if a.eligible}
    grid_set = set(expected_grid)
    resolutions: list[UniverseResolution] = []

    for uid in UNIVERSE_ORDER:
        pre_syms = PRE_REGISTERED_UNIVERSES[uid]
        resolved: list[str] = []
        substitutions: list[dict[str, str]] = []
        used: set[str] = {s for s in pre_syms if s in eligible_set}

        for sym in pre_syms:
            if sym in eligible_set and sym not in resolved:
                resolved.append(sym)
                continue
            reason = (
                f"missing_bars_count={audit_by_sym[sym].missing_bars_count}"
                if sym in audit_by_sym
                else "not_in_candidate_pool"
            )
            replacement: str | None = None
            for fb in FALLBACK_PRIORITY:
                if fb in eligible_set and fb not in used and fb not in resolved:
                    replacement = fb
                    used.add(fb)
                    break
            if replacement is None:
                raise RiskGateViolationError(
                    f"Cannot resolve universe {uid}: {sym} ineligible ({reason}) "
                    "and fallback pool exhausted."
                )
            resolved.append(replacement)
            substitutions.append(
                {
                    "universe_id": uid,
                    "discarded_symbol": sym,
                    "replacement_symbol": replacement,
                    "reason": reason,
                }
            )

        resolved_tuple = tuple(resolved)
        universe_bars = {
            sym: [b for b in klines_by_symbol[sym] if b.open_time_ms in grid_set]
            for sym in resolved_tuple
        }
        avg_corr = compute_avg_pairwise_correlation(
            universe_bars,
            resolved_tuple,
            start_index=config.wf_warmup_bars,
        )
        resolutions.append(
            UniverseResolution(
                universe_id=uid,
                pre_registered_symbols=pre_syms,
                resolved_symbols=resolved_tuple,
                substitutions=tuple(substitutions),
                avg_pairwise_corr=avg_corr,
            )
        )

    return expected_grid, tuple(audits), tuple(resolutions)


def evaluate_phase14_cell_verdict(
    base: FrictionCellDiagnostics,
    alt_stress: FrictionCellDiagnostics,
    b1_net_pnl_usdt: float,
) -> tuple[Phase14CellVerdict, dict[str, object]]:
    """Apply frozen Phase 1.4 deterministic verdict rules across base & alt_stress."""
    base_core_ok = (
        base.checks["sharpe_ge_0_85"]
        and base.checks["beats_b1_pnl"]
        and base.checks["max_dd_le_0_15"]
        and base.checks["retention_ge_0_75"]
    )
    base_all_ok = base_core_ok and base.checks["skip_rate_le_0_35"]
    stress_all_ok = all(alt_stress.checks.values())

    if base_all_ok and stress_all_ok:
        verdict: Phase14CellVerdict = "GO_SMALL_CAP"
    elif base_core_ok:
        verdict = "CONDITIONAL_MICROSTRUCTURE_ONLY"
    else:
        verdict = "NO_GO"

    criteria: dict[str, object] = {
        "base_core_ok": base_core_ok,
        "base_all_ok": base_all_ok,
        "stress_all_ok": stress_all_ok,
        "base_checks": dict(base.checks),
        "alt_stress_checks": dict(alt_stress.checks),
        "thresholds": {
            "min_twr_sharpe": _MIN_VIABLE_SHARPE,
            "max_twr_max_drawdown": _MAX_VIABLE_MAXDD,
            "max_skipped_below_min_rate": _MAX_VIABLE_SKIP_RATE,
            "min_sharpe_retention_ratio": _MIN_SHARPE_RETENTION,
            "b1_net_pnl_usdt": b1_net_pnl_usdt,
        },
    }
    return verdict, criteria


def _build_friction_diagnostics(
    *,
    universe_id: UniverseId,
    avg_pairwise_corr: float,
    dca_regime: DcaRegimeId,
    friction_profile: FrictionProfileId,
    slippage_multiplier: float,
    config: EngineConfig,
    disc_out: ScenarioSimulationOutput,
    cont_out: ScenarioSimulationOutput,
    b1_out: ScenarioSimulationOutput,
    b2_out: ScenarioSimulationOutput,
) -> FrictionCellDiagnostics:
    m = disc_out.metrics
    c = cont_out.metrics
    b1 = b1_out.metrics
    b2 = b2_out.metrics

    retention = (m.twr_sharpe / c.twr_sharpe) if c.twr_sharpe > _EPS else 0.0
    eff_cost_bps = (
        config.taker_fee_rate
        + (config.slippage_rate * slippage_multiplier)
        + config.extra_cost_rate
    ) * 10_000.0
    checks = {
        "sharpe_ge_0_85": m.twr_sharpe >= _MIN_VIABLE_SHARPE,
        "beats_b1_pnl": m.net_pnl_usdt > b1.net_pnl_usdt,
        "max_dd_le_0_15": m.twr_max_drawdown <= _MAX_VIABLE_MAXDD,
        "skip_rate_le_0_35": m.skipped_below_min_rate <= _MAX_VIABLE_SKIP_RATE,
        "retention_ge_0_75": retention >= _MIN_SHARPE_RETENTION,
    }
    return FrictionCellDiagnostics(
        universe_id=universe_id,
        symbols=m.symbols,
        initial_capital_usdt=m.initial_capital_usdt,
        dca_regime=dca_regime,
        monthly_dca_usdt=m.monthly_dca_usdt,
        friction_profile=friction_profile,
        slippage_multiplier=slippage_multiplier,
        effective_cost_bps_per_side=eff_cost_bps,
        metrics=m,
        continuous_twr_sharpe=c.twr_sharpe,
        continuous_twr_cagr=c.twr_cagr,
        continuous_twr_max_drawdown=c.twr_max_drawdown,
        b1_net_pnl_usdt=b1.net_pnl_usdt,
        b2_net_pnl_usdt=b2.net_pnl_usdt,
        b2_twr_sharpe=b2.twr_sharpe,
        b2_twr_cagr=b2.twr_cagr,
        b2_twr_max_drawdown=b2.twr_max_drawdown,
        b2_mwr_xirr=b2.mwr_xirr,
        excess_pnl_vs_b1_usdt=m.net_pnl_usdt - b1.net_pnl_usdt,
        hold_ntz_rate=m.ntz_hold_pct / 100.0,
        avg_pairwise_corr=avg_pairwise_corr,
        sharpe_retention_ratio=retention,
        checks=checks,
    )


def _compute_slice_holm_comparisons(
    *,
    cap: float,
    dca_id: DcaRegimeId,
    fric_id: FrictionProfileId,
    bars_per_year: int,
    disc_outputs: dict[UniverseId, ScenarioSimulationOutput],
    b2_outputs: dict[UniverseId, ScenarioSimulationOutput],
) -> tuple[list[HolmBonferroniComparison], list[HolmBonferroniComparison]]:
    m_hyp = len(UNIVERSE_ORDER)
    raw_vs_b2: list[tuple[UniverseId, float, float, float, int, bool, int]] = []
    raw_vs_u0: list[tuple[UniverseId, float, float, float, int, bool, int]] = []

    u0_ret = disc_outputs["U0_MAJORS"].twr_returns
    for uid in UNIVERSE_ORDER:
        u_ret = disc_outputs[uid].twr_returns
        b2_ret = b2_outputs[uid].twr_returns

        sr_b2, z_b2, p_b2, lag_b2, deg_b2 = _safe_ledoit_wolf_compare(
            u_ret, b2_ret, bars_per_year=bars_per_year
        )
        raw_vs_b2.append((uid, sr_b2, z_b2, p_b2, lag_b2, deg_b2, len(u_ret)))

        if uid == "U0_MAJORS":
            auto_lag = min(
                len(u_ret) - 1,
                max(0, math.floor(4.0 * ((float(len(u_ret)) / 100.0) ** (2.0 / 9.0)))),
            )
            raw_vs_u0.append((uid, 0.0, 0.0, 1.0, auto_lag, False, len(u_ret)))
        else:
            sr_u0, z_u0, p_u0, lag_u0, deg_u0 = _safe_ledoit_wolf_compare(
                u_ret, u0_ret, bars_per_year=bars_per_year
            )
            raw_vs_u0.append((uid, sr_u0, z_u0, p_u0, lag_u0, deg_u0, len(u_ret)))

    adj_vs_b2 = holm_bonferroni_adjust([item[3] for item in raw_vs_b2], m_total=m_hyp)
    adj_vs_u0 = holm_bonferroni_adjust([item[3] for item in raw_vs_u0], m_total=m_hyp)

    comps_b2: list[HolmBonferroniComparison] = []
    comps_u0: list[HolmBonferroniComparison] = []
    for idx, uid in enumerate(UNIVERSE_ORDER):
        _, sr_b2, z_b2, p_b2, lag_b2, deg_b2, n_b2 = raw_vs_b2[idx]
        p_adj_b2 = adj_vs_b2[idx]
        comps_b2.append(
            HolmBonferroniComparison(
                comparison_family="vs_b2_spot",
                universe_id=uid,
                benchmark_id="B2_SPOT_DCA_EW",
                initial_capital_usdt=cap,
                dca_regime=dca_id,
                friction_profile=fric_id,
                n_bars=n_b2,
                sr_diff_ann_lw=sr_b2,
                z_lw=z_b2,
                p_raw_lw=p_b2,
                p_holm_bonferroni=p_adj_b2,
                lag_lw=lag_b2,
                m_hypotheses=m_hyp,
                significant_at_0_10=(p_adj_b2 < 0.10 and not deg_b2),
                degenerate_zero_var=deg_b2,
            )
        )

        _, sr_u0, z_u0, p_u0, lag_u0, deg_u0, n_u0 = raw_vs_u0[idx]
        p_adj_u0 = adj_vs_u0[idx]
        comps_u0.append(
            HolmBonferroniComparison(
                comparison_family="vs_u0_majors",
                universe_id=uid,
                benchmark_id="U0_MAJORS",
                initial_capital_usdt=cap,
                dca_regime=dca_id,
                friction_profile=fric_id,
                n_bars=n_u0,
                sr_diff_ann_lw=sr_u0,
                z_lw=z_u0,
                p_raw_lw=p_u0,
                p_holm_bonferroni=p_adj_u0,
                lag_lw=lag_u0,
                m_hypotheses=m_hyp,
                significant_at_0_10=(p_adj_u0 < 0.10 and not deg_u0 and uid != "U0_MAJORS"),
                degenerate_zero_var=deg_u0,
            )
        )
    return comps_b2, comps_u0


def _rank_universe_candidates(
    candidates: tuple[UniverseId, ...],
    cells: Sequence[Phase14CellSummary],
) -> UniverseId:
    small_caps = set(SMALL_CAP_TIERS_USDT)

    def score(uid: UniverseId) -> tuple[int, int, float, float]:
        sub = [
            c
            for c in cells
            if c.universe_id == uid and c.initial_capital_usdt in small_caps
        ]
        go_count = sum(1 for c in sub if c.verdict == "GO_SMALL_CAP")
        cond_count = sum(1 for c in sub if c.verdict == "CONDITIONAL_MICROSTRUCTURE_ONLY")
        mean_stress_sr = (
            sum(c.alt_stress.metrics.twr_sharpe for c in sub) / float(len(sub)) if sub else -999.0
        )
        mean_stress_pnl = (
            sum(c.alt_stress.metrics.net_pnl_usdt for c in sub) / float(len(sub))
            if sub
            else -999.0
        )
        return (go_count, cond_count, mean_stress_sr, mean_stress_pnl)

    return max(candidates, key=score)


def _summarize_verdicts_by_capital(
    cells: Sequence[Phase14CellSummary],
    capitals: Sequence[float],
    dca_regimes: Sequence[tuple[DcaRegimeId, float]],
) -> dict[str, dict[str, object]]:
    summary: dict[str, dict[str, object]] = {}
    for cap in capitals:
        cap_key = str(int(cap)) if float(cap).is_integer() else f"{cap:g}"
        cap_cells = [c for c in cells if math.isclose(c.initial_capital_usdt, cap, rel_tol=1e-12)]
        go_cells = [c for c in cap_cells if c.verdict == "GO_SMALL_CAP"]
        cond_cells = [c for c in cap_cells if c.verdict == "CONDITIONAL_MICROSTRUCTURE_ONLY"]

        if go_cells:
            tier_verdict: Phase14CellVerdict = "GO_SMALL_CAP"
        elif cond_cells:
            tier_verdict = "CONDITIONAL_MICROSTRUCTURE_ONLY"
        else:
            tier_verdict = "NO_GO"

        best_cell = max(
            cap_cells,
            key=lambda c: (
                2 if c.verdict == "GO_SMALL_CAP" else (1 if c.verdict != "NO_GO" else 0),
                c.alt_stress.metrics.twr_sharpe,
                c.alt_stress.metrics.net_pnl_usdt,
            ),
        )
        by_dca: dict[str, dict[str, str]] = {}
        for dca_id, _ in dca_regimes:
            by_dca[dca_id] = {
                c.universe_id: c.verdict
                for c in cap_cells
                if c.dca_regime == dca_id
            }

        summary[cap_key] = {
            "capital_usdt": cap,
            "tier_verdict": tier_verdict,
            "go_count": len(go_cells),
            "conditional_count": len(cond_cells),
            "total_cells": len(cap_cells),
            "best_universe_id": best_cell.universe_id,
            "best_dca_regime": best_cell.dca_regime,
            "best_alt_stress_sharpe": best_cell.alt_stress.metrics.twr_sharpe,
            "best_alt_stress_net_pnl_usdt": best_cell.alt_stress.metrics.net_pnl_usdt,
            "best_base_skip_rate": best_cell.base.metrics.skipped_below_min_rate,
            "verdicts_by_dca": by_dca,
        }
    return summary


def run_phase14_small_cap_audit(
    *,
    klines_by_symbol: dict[str, list[CandleBar]],
    funding_by_symbol: dict[str, list[FundingRateRecord]],
    specs_by_symbol: dict[str, InstrumentSpec],
    base_config: EngineConfig | None = None,
    cache_db: Path | str = DEFAULT_ALT_CACHE_DB,
    capitals: tuple[float, ...] = DEFAULT_CAPITALS_USDT,
    dca_regimes: tuple[tuple[DcaRegimeId, float], ...] = DEFAULT_DCA_REGIMES,
    min_oos_bars: int = DEFAULT_MIN_OOS_BARS,
) -> Phase14AuditReport:
    """Execute complete Phase 1.4 5-universe x 4-capital x 3-DCA x 2-friction 5Y OOS audit."""
    cfg_base = base_config if base_config is not None else EngineConfig()
    expected_grid, candidate_audits, resolutions = audit_candidates_and_resolve_universes(
        klines_by_symbol=klines_by_symbol,
        funding_by_symbol=funding_by_symbol,
        specs_by_symbol=specs_by_symbol,
        config=cfg_base,
        min_oos_bars=min_oos_bars,
    )
    resolution_map: dict[UniverseId, UniverseResolution] = {
        r.universe_id: r for r in resolutions
    }

    union_symbols = tuple(
        dict.fromkeys(sym for r in resolutions for sym in r.resolved_symbols)
    )
    grid_start = expected_grid[0]
    grid_end = expected_grid[-1]
    union_cfg = replace(cfg_base, symbols=union_symbols)
    union_klines = {
        sym: [b for b in klines_by_symbol[sym] if grid_start <= b.open_time_ms <= grid_end]
        for sym in union_symbols
    }
    union_funding = {sym: funding_by_symbol.get(sym, []) for sym in union_symbols}
    aligned_times, aligned_bars_union, aligned_funding_union = align_market_data(
        union_klines,
        union_funding,
        union_cfg,
        min_bars=len(expected_grid),
    )
    coverage = audit_data_coverage(
        aligned_times,
        aligned_bars_union,
        aligned_funding_union,
        union_cfg,
    )
    if coverage.gap_count != 0 or coverage.oos_bars < min_oos_bars:
        raise RiskGateViolationError(
            f"Resolved union coverage failed strict zero-gap / length check: "
            f"gaps={coverage.gap_count}, oos_bars={coverage.oos_bars}."
        )

    configs_by_u: dict[UniverseId, EngineConfig] = {}
    bars_by_u: dict[UniverseId, dict[str, list[CandleBar]]] = {}
    funding_by_u: dict[UniverseId, dict[str, list[list[FundingRateRecord]]]] = {}
    specs_by_u: dict[UniverseId, dict[str, InstrumentSpec]] = {}
    precomputed_by_u: dict[UniverseId, PrecomputedAblationInputs] = {}
    continuous_by_u_fric: dict[tuple[UniverseId, FrictionProfileId], ScenarioSimulationOutput] = {}

    for uid in UNIVERSE_ORDER:
        u_syms = resolution_map[uid].resolved_symbols
        u_cfg = replace(cfg_base, symbols=u_syms)
        u_bars = {sym: aligned_bars_union[sym] for sym in u_syms}
        u_funding = {sym: aligned_funding_union[sym] for sym in u_syms}
        u_specs = {sym: specs_by_symbol[sym] for sym in u_syms}
        u_intervals = {sym: u_specs[sym].funding_interval_minutes for sym in u_syms}
        u_pre = precompute_ablation_inputs(
            aligned_bars=u_bars,
            aligned_funding=u_funding,
            funding_intervals=u_intervals,
            config=u_cfg,
        )
        configs_by_u[uid] = u_cfg
        bars_by_u[uid] = u_bars
        funding_by_u[uid] = u_funding
        specs_by_u[uid] = u_specs
        precomputed_by_u[uid] = u_pre

        for fric_id, slip_mult in FRICTION_PROFILES.items():
            continuous_by_u_fric[(uid, fric_id)] = simulate_continuous_control(
                scenario_id=f"S0_CONT_{uid}_{fric_id.upper()}",
                description=f"Continuous control {uid} ({fric_id})",
                aligned_bars=u_bars,
                aligned_funding=u_funding,
                config=u_cfg,
                precomputed=u_pre,
                initial_capital_usdt=1000.0,
                monthly_dca_usdt=0.0,
                slippage_multiplier=slip_mult,
            )

    b1_cache: dict[tuple[float, DcaRegimeId], ScenarioSimulationOutput] = {}
    b2_cache: dict[tuple[UniverseId, float, DcaRegimeId], ScenarioSimulationOutput] = {}
    disc_cache: dict[
        tuple[UniverseId, float, DcaRegimeId, FrictionProfileId], ScenarioSimulationOutput
    ] = {}

    for cap in capitals:
        cap_f = _validate_positive_float("capital", cap)
        for dca_id, dca_amt in dca_regimes:
            b1_cache[(cap_f, dca_id)] = simulate_risk_free_baseline(
                scenario_id=f"B1_{int(cap_f)}_{dca_id}",
                aligned_bars=bars_by_u["U0_MAJORS"],
                config=configs_by_u["U0_MAJORS"],
                initial_capital_usdt=cap_f,
                monthly_dca_usdt=dca_amt,
            )
            for uid in UNIVERSE_ORDER:
                b2_cache[(uid, cap_f, dca_id)] = simulate_spot_dca_ew_baseline(
                    scenario_id=f"B2_{uid}_{int(cap_f)}_{dca_id}",
                    description=f"Equal-weight Spot DCA ({uid})",
                    aligned_bars=bars_by_u[uid],
                    config=configs_by_u[uid],
                    initial_capital_usdt=cap_f,
                    monthly_dca_usdt=dca_amt,
                )
                for fric_id, slip_mult in FRICTION_PROFILES.items():
                    disc_cache[(uid, cap_f, dca_id, fric_id)] = simulate_discrete_engine(
                        scenario_id=f"{uid}_{int(cap_f)}_{dca_id}_{fric_id.upper()}",
                        description=f"{uid} ${int(cap_f)} {dca_id} ({fric_id})",
                        aligned_bars=bars_by_u[uid],
                        aligned_funding=funding_by_u[uid],
                        config=configs_by_u[uid],
                        precomputed=precomputed_by_u[uid],
                        specs=specs_by_u[uid],
                        initial_capital_usdt=cap_f,
                        monthly_dca_usdt=dca_amt,
                        slippage_multiplier=slip_mult,
                    )

    cells: list[Phase14CellSummary] = []
    comparisons_b2: list[HolmBonferroniComparison] = []
    comparisons_u0: list[HolmBonferroniComparison] = []

    for cap in capitals:
        cap_f = float(cap)
        for dca_id, dca_amt in dca_regimes:
            b1_out = b1_cache[(cap_f, dca_id)]
            b2_slice = {uid: b2_cache[(uid, cap_f, dca_id)] for uid in UNIVERSE_ORDER}

            for fric_id in ("base", "alt_stress"):
                fric_lit: FrictionProfileId = fric_id
                disc_slice = {
                    uid: disc_cache[(uid, cap_f, dca_id, fric_lit)] for uid in UNIVERSE_ORDER
                }
                c_b2, c_u0 = _compute_slice_holm_comparisons(
                    cap=cap_f,
                    dca_id=dca_id,
                    fric_id=fric_lit,
                    bars_per_year=cfg_base.bars_per_year,
                    disc_outputs=disc_slice,
                    b2_outputs=b2_slice,
                )
                comparisons_b2.extend(c_b2)
                comparisons_u0.extend(c_u0)

            for uid in UNIVERSE_ORDER:
                avg_corr = resolution_map[uid].avg_pairwise_corr
                b2_out = b2_slice[uid]
                base_diag = _build_friction_diagnostics(
                    universe_id=uid,
                    avg_pairwise_corr=avg_corr,
                    dca_regime=dca_id,
                    friction_profile="base",
                    slippage_multiplier=FRICTION_PROFILES["base"],
                    config=configs_by_u[uid],
                    disc_out=disc_cache[(uid, cap_f, dca_id, "base")],
                    cont_out=continuous_by_u_fric[(uid, "base")],
                    b1_out=b1_out,
                    b2_out=b2_out,
                )
                stress_diag = _build_friction_diagnostics(
                    universe_id=uid,
                    avg_pairwise_corr=avg_corr,
                    dca_regime=dca_id,
                    friction_profile="alt_stress",
                    slippage_multiplier=FRICTION_PROFILES["alt_stress"],
                    config=configs_by_u[uid],
                    disc_out=disc_cache[(uid, cap_f, dca_id, "alt_stress")],
                    cont_out=continuous_by_u_fric[(uid, "alt_stress")],
                    b1_out=b1_out,
                    b2_out=b2_out,
                )
                verdict, criteria = evaluate_phase14_cell_verdict(
                    base_diag,
                    stress_diag,
                    b1_out.metrics.net_pnl_usdt,
                )
                cells.append(
                    Phase14CellSummary(
                        universe_id=uid,
                        symbols=resolution_map[uid].resolved_symbols,
                        initial_capital_usdt=cap_f,
                        dca_regime=dca_id,
                        monthly_dca_usdt=dca_amt,
                        base=base_diag,
                        alt_stress=stress_diag,
                        verdict=verdict,
                        verdict_criteria=criteria,
                    )
                )

    best_alt_uid = _rank_universe_candidates(ALT_UNIVERSE_IDS, cells)
    best_overall_uid = _rank_universe_candidates(UNIVERSE_ORDER, cells)
    verdict_by_capital = _summarize_verdicts_by_capital(cells, capitals, dca_regimes)

    annual_ref_cap = 500.0 if 500.0 in capitals else capitals[0]

    def _annual_bundle(dca_id: DcaRegimeId) -> tuple[AnnualDcaBreakdownRow, ...]:
        outputs: list[ScenarioSimulationOutput] = [
            disc_cache[(best_alt_uid, annual_ref_cap, dca_id, "base")],
            disc_cache[(best_alt_uid, annual_ref_cap, dca_id, "alt_stress")],
            disc_cache[("U0_MAJORS", annual_ref_cap, dca_id, "base")],
            b1_cache[(annual_ref_cap, dca_id)],
            b2_cache[(best_alt_uid, annual_ref_cap, dca_id)],
            b2_cache[("U0_MAJORS", annual_ref_cap, dca_id)],
        ]
        if best_overall_uid not in (best_alt_uid, "U0_MAJORS"):
            outputs.append(disc_cache[(best_overall_uid, annual_ref_cap, dca_id, "base")])
        return compute_annual_dca_breakdown(
            aligned_bars=bars_by_u["U0_MAJORS"],
            config=configs_by_u["U0_MAJORS"],
            scenario_outputs=outputs,
        )

    return Phase14AuditReport(
        cache_db=str(cache_db),
        interval=cfg_base.interval,
        wf_warmup_bars=cfg_base.wf_warmup_bars,
        delta_max=cfg_base.delta_max,
        coverage=coverage,
        candidate_audits=candidate_audits,
        universes=resolutions,
        cells=tuple(cells),
        comparisons_vs_b2=tuple(comparisons_b2),
        comparisons_vs_u0=tuple(comparisons_u0),
        best_alt_universe_id=best_alt_uid,
        best_overall_universe_id=best_overall_uid,
        annual_breakdown_500_nodca_base=_annual_bundle("NODCA"),
        annual_breakdown_500_dca100_base=_annual_bundle("DCA100"),
        verdict_by_capital=verdict_by_capital,
    )


def _friction_diag_to_dict(d: FrictionCellDiagnostics) -> dict[str, object]:
    m = d.metrics
    return {
        "universe_id": d.universe_id,
        "symbols": list(d.symbols),
        "initial_capital_usdt": d.initial_capital_usdt,
        "dca_regime": d.dca_regime,
        "monthly_dca_usdt": d.monthly_dca_usdt,
        "friction_profile": d.friction_profile,
        "slippage_multiplier": d.slippage_multiplier,
        "effective_cost_bps_per_side": d.effective_cost_bps_per_side,
        "twr_cagr": m.twr_cagr,
        "twr_sharpe": m.twr_sharpe,
        "twr_sortino": m.twr_sortino,
        "twr_max_drawdown": m.twr_max_drawdown,
        "twr_ann_vol": m.twr_ann_vol,
        "twr_calmar": m.twr_calmar,
        "mwr_xirr": m.mwr_xirr,
        "total_contributed_usdt": m.total_contributed_usdt,
        "final_equity_usdt": m.final_equity_usdt,
        "net_pnl_usdt": m.net_pnl_usdt,
        "excess_pnl_vs_b1_usdt": d.excess_pnl_vs_b1_usdt,
        "total_fees_usdt": m.total_fees_usdt,
        "total_funding_usdt": m.total_funding_usdt,
        "orders_executed": m.orders_executed,
        "rebalance_orders_executed": m.rebalance_orders_executed,
        "skipped_below_min_count": m.skipped_below_min_count,
        "skipped_below_min_rate": m.skipped_below_min_rate,
        "hard_stops_count": m.hard_stop_count,
        "hold_ntz_rate": d.hold_ntz_rate,
        "ntz_hold_pct": m.ntz_hold_pct,
        "mean_gross_leverage": m.mean_gross_leverage,
        "avg_pairwise_corr": d.avg_pairwise_corr,
        "continuous_twr_sharpe": d.continuous_twr_sharpe,
        "continuous_twr_cagr": d.continuous_twr_cagr,
        "continuous_twr_max_drawdown": d.continuous_twr_max_drawdown,
        "sharpe_retention_ratio": d.sharpe_retention_ratio,
        "b1_net_pnl_usdt": d.b1_net_pnl_usdt,
        "b2_net_pnl_usdt": d.b2_net_pnl_usdt,
        "b2_twr_sharpe": d.b2_twr_sharpe,
        "b2_twr_cagr": d.b2_twr_cagr,
        "b2_twr_max_drawdown": d.b2_twr_max_drawdown,
        "b2_mwr_xirr": d.b2_mwr_xirr,
        "orders_executed_by_symbol": dict(m.orders_executed_by_symbol),
        "skipped_below_min_by_symbol": dict(m.skipped_below_min_by_symbol),
        "skipped_below_min_rate_by_symbol": dict(m.skipped_below_min_rate_by_symbol),
        "checks": dict(d.checks),
    }


def _holm_comp_to_dict(c: HolmBonferroniComparison) -> dict[str, object]:
    return {
        "comparison_family": c.comparison_family,
        "universe_id": c.universe_id,
        "benchmark_id": c.benchmark_id,
        "initial_capital_usdt": c.initial_capital_usdt,
        "dca_regime": c.dca_regime,
        "friction_profile": c.friction_profile,
        "n_bars": c.n_bars,
        "sr_diff_ann_lw": c.sr_diff_ann_lw,
        "z_lw": c.z_lw,
        "p_raw_lw": c.p_raw_lw,
        "p_holm_bonferroni": c.p_holm_bonferroni,
        "lag_lw": c.lag_lw,
        "m_hypotheses": c.m_hypotheses,
        "significant_at_0_10": c.significant_at_0_10,
        "degenerate_zero_var": c.degenerate_zero_var,
    }


def serialize_phase14_report(report: Phase14AuditReport) -> dict[str, object]:
    """Serialize Phase14AuditReport into a compact JSON-compatible dictionary."""
    cov = report.coverage
    return {
        "cache_db": report.cache_db,
        "interval": report.interval,
        "wf_warmup_bars": report.wf_warmup_bars,
        "delta_max": report.delta_max,
        "m_universes": len(UNIVERSE_ORDER),
        "coverage": {
            "aligned_start_utc": cov.aligned_start_utc,
            "aligned_end_utc": cov.aligned_end_utc,
            "oos_start_utc": cov.oos_start_utc,
            "oos_end_utc": cov.oos_end_utc,
            "total_aligned_bars": cov.total_aligned_bars,
            "oos_bars": cov.oos_bars,
            "oos_years": cov.oos_years,
            "gap_count": cov.gap_count,
            "total_missing_bars": cov.total_missing_bars,
        },
        "candidate_audits": [
            {
                "symbol": a.symbol,
                "qty_step": a.qty_step,
                "min_order_qty": a.min_order_qty,
                "max_order_qty": a.max_order_qty,
                "tick_size": a.tick_size,
                "min_notional_value": a.min_notional_value,
                "funding_interval_minutes": a.funding_interval_minutes,
                "last_close_price": a.last_close_price,
                "effective_min_notional_usdt": a.effective_min_notional_usdt,
                "effective_min_notional_usdt_str": a.effective_min_notional_usdt_str,
                "alpha_by_capital": dict(a.alpha_by_capital),
                "rho_by_capital": dict(a.rho_by_capital),
                "vol_annualized_5y": a.vol_annualized_5y,
                "first_bar_utc": a.first_bar_utc,
                "last_bar_utc": a.last_bar_utc,
                "total_bars_cached": a.total_bars_cached,
                "missing_bars_count": a.missing_bars_count,
                "funding_records_count": a.funding_records_count,
                "eligible": a.eligible,
            }
            for a in report.candidate_audits
        ],
        "universes": [
            {
                "universe_id": u.universe_id,
                "pre_registered_symbols": list(u.pre_registered_symbols),
                "resolved_symbols": list(u.resolved_symbols),
                "substitutions": [dict(s) for s in u.substitutions],
                "avg_pairwise_corr": u.avg_pairwise_corr,
            }
            for u in report.universes
        ],
        "cells": [
            {
                "universe_id": c.universe_id,
                "symbols": list(c.symbols),
                "initial_capital_usdt": c.initial_capital_usdt,
                "dca_regime": c.dca_regime,
                "monthly_dca_usdt": c.monthly_dca_usdt,
                "verdict": c.verdict,
                "verdict_criteria": c.verdict_criteria,
                "base": _friction_diag_to_dict(c.base),
                "alt_stress": _friction_diag_to_dict(c.alt_stress),
            }
            for c in report.cells
        ],
        "comparisons_vs_b2": [_holm_comp_to_dict(c) for c in report.comparisons_vs_b2],
        "comparisons_vs_u0": [_holm_comp_to_dict(c) for c in report.comparisons_vs_u0],
        "best_alt_universe_id": report.best_alt_universe_id,
        "best_overall_universe_id": report.best_overall_universe_id,
        "annual_breakdown_500_nodca_base": [
            {
                "year": row.year,
                "bars": row.bars,
                "start_utc": row.start_utc,
                "end_utc": row.end_utc,
                "scenarios": row.scenarios,
            }
            for row in report.annual_breakdown_500_nodca_base
        ],
        "annual_breakdown_500_dca100_base": [
            {
                "year": row.year,
                "bars": row.bars,
                "start_utc": row.start_utc,
                "end_utc": row.end_utc,
                "scenarios": row.scenarios,
            }
            for row in report.annual_breakdown_500_dca100_base
        ],
        "verdict_by_capital": report.verdict_by_capital,
    }


def write_phase14_report_json(
    report: Phase14AuditReport,
    output_path: Path = DEFAULT_PHASE14_OUTPUT_JSON,
) -> None:
    """Persist serialized Phase 1.4 report using UTF-8 without BOM and LF-only endings."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = serialize_phase14_report(report)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
