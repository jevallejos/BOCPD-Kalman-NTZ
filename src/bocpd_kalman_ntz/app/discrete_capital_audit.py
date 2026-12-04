"""Phase 1.3 5-year OOS discrete small-capital ($2,000 + $100/mo DCA) & Bybit lot audit."""

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from decimal import ROUND_DOWN, ROUND_UP, Decimal
from pathlib import Path
from typing import Literal

import numpy as np

from bocpd_kalman_ntz.app.backtest_walkforward import MarketDataCache
from bocpd_kalman_ntz.app.phase05_ablation import (
    PrecomputedAblationInputs,
    precompute_ablation_inputs,
)
from bocpd_kalman_ntz.app.phase06_long_horizon_audit import (
    DataCoverageReport,
    audit_data_coverage,
)
from bocpd_kalman_ntz.domain.config import EngineConfig
from bocpd_kalman_ntz.domain.errors import NumericalInstabilityError, RiskGateViolationError
from bocpd_kalman_ntz.domain.types import (
    CandleBar,
    FundingRateRecord,
    InstrumentSpec,
    OrderSide,
    RebalanceAction,
)
from bocpd_kalman_ntz.engine.portfolio_ntz import apply_ntz_control, compute_hard_stop_price
from bocpd_kalman_ntz.infra.bybit_v5_client import quantize_decimal

Phase13VerdictCode = Literal["GO_3PAIRS", "GO_ETH_SOL_ONLY", "NO_GO_UNDERCAPITALIZED"]

_DEFAULT_CACHE_DB = Path("data/market_cache_5y.sqlite")
_DEFAULT_OUTPUT_JSON = Path("DOCS/artifacts/phase13_discrete_2000_results.json")
_DEFAULT_INITIAL_CAPITAL_USDT = 2000.0
_DEFAULT_MONTHLY_DCA_USDT = 100.0
_DEFAULT_RISK_FREE_ANNUAL_RATE = 0.045
_DEFAULT_SPOT_FEE_RATE = 0.0010
_CAPITAL_SWEEP_GRID: tuple[float, ...] = (500.0, 1000.0, 2000.0, 4000.0, 6000.0)
_TWO_PAIR_SYMBOLS: tuple[str, str] = ("ETHUSDT", "SOLUSDT")

_MS_PER_YEAR = 365.0 * 86_400_000.0
_BPS_DIVISOR = 10_000.0
_PCT_MULTIPLIER = 100.0
_UTC_FORMAT = "%Y-%m-%d %H:%M UTC"
_MIN_VIABLE_TWR_SHARPE = 0.75
_MAX_VIABLE_TWR_MAXDD = 0.15
_MIN_SHARPE_RETENTION_RATIO = 0.70

_XIRR_MAX_EXP_ARG = 680.0
_XIRR_PROBES: tuple[float, ...] = (
    0.0,
    0.05,
    -0.05,
    0.10,
    -0.10,
    0.25,
    -0.25,
    0.50,
    -0.50,
    1.0,
    -0.75,
    2.0,
    -0.90,
    5.0,
    -0.95,
    10.0,
    -0.99,
    50.0,
    -0.999,
    100.0,
    -0.9999,
    1000.0,
    -0.99999,
    10_000.0,
    -0.999999,
    100_000.0,
)

BYBIT_LIVE_INSTRUMENT_SPECS: dict[str, InstrumentSpec] = {
    "BTCUSDT": InstrumentSpec(
        symbol="BTCUSDT",
        tick_size=Decimal("0.10"),
        qty_step=Decimal("0.001"),
        min_order_qty=Decimal("0.001"),
        max_order_qty=Decimal("1500.000"),
        min_notional_value=Decimal("5"),
        funding_interval_minutes=480,
    ),
    "ETHUSDT": InstrumentSpec(
        symbol="ETHUSDT",
        tick_size=Decimal("0.01"),
        qty_step=Decimal("0.01"),
        min_order_qty=Decimal("0.01"),
        max_order_qty=Decimal("10000.00"),
        min_notional_value=Decimal("5"),
        funding_interval_minutes=480,
    ),
    "SOLUSDT": InstrumentSpec(
        symbol="SOLUSDT",
        tick_size=Decimal("0.010"),
        qty_step=Decimal("0.1"),
        min_order_qty=Decimal("0.1"),
        max_order_qty=Decimal("96000.0"),
        min_notional_value=Decimal("5"),
        funding_interval_minutes=480,
    ),
}


@dataclass(frozen=True, slots=True)
class ScenarioAuditMetrics:
    """Deposit-separated TWR, MWR/XIRR, USDT accounting, and execution statistics."""

    scenario_id: str
    description: str
    symbols: tuple[str, ...]
    discrete: bool
    initial_capital_usdt: float
    monthly_dca_usdt: float
    oos_bars: int
    oos_years: float
    num_dca_deposits: int
    twr_total_return: float
    twr_cagr: float
    twr_sharpe: float
    twr_sortino: float
    twr_max_drawdown: float
    twr_ann_vol: float
    twr_calmar: float
    final_nav: float
    mwr_xirr: float
    total_contributed_usdt: float
    final_equity_usdt: float
    net_pnl_usdt: float
    total_fees_usdt: float
    total_funding_usdt: float
    orders_executed: int
    rebalance_orders_executed: int
    hard_stop_count: int
    skipped_below_min_count: int
    skipped_below_min_rate: float
    ntz_hold_pct: float
    friction_blocked_count: int
    orders_executed_by_symbol: dict[str, int]
    skipped_below_min_by_symbol: dict[str, int]
    skipped_below_min_rate_by_symbol: dict[str, float]
    mean_gross_leverage: float = 0.0


@dataclass(frozen=True, slots=True)
class ScenarioSimulationOutput:
    """Full time-series output and summary metrics for one audited scenario."""

    metrics: ScenarioAuditMetrics
    twr_returns: tuple[float, ...]
    bar_equities: tuple[float, ...]
    bar_deposits: tuple[float, ...]
    cashflows: tuple[tuple[int, float], ...]


@dataclass(frozen=True, slots=True)
class CapitalSweepPoint:
    """Initial capital sweep evaluation point against matched risk-free and continuous gates."""

    initial_capital_usdt: float
    monthly_dca_usdt: float
    metrics: ScenarioAuditMetrics
    b1_net_pnl_usdt: float
    passes_viability: bool
    checks: dict[str, bool]


@dataclass(frozen=True, slots=True)
class AnnualDcaBreakdownRow:
    """Calendar-year OOS performance breakdown with telescoping USDT PnL separation."""

    year: int
    bars: int
    start_utc: str
    end_utc: str
    scenarios: dict[str, dict[str, float]]


@dataclass(frozen=True, slots=True)
class Phase13AuditReport:
    """Complete Phase 1.3 5-year discrete small-capital audit bundle and verdict."""

    cache_db: str
    symbols_3p: tuple[str, ...]
    symbols_2p: tuple[str, ...]
    interval: str
    wf_warmup_bars: int
    coverage: DataCoverageReport
    instrument_specs: dict[str, dict[str, str | int]]
    scenarios: tuple[ScenarioAuditMetrics, ...]
    capital_sweep_dca100_3pairs: tuple[CapitalSweepPoint, ...]
    capital_sweep_nodca_3pairs: tuple[CapitalSweepPoint, ...]
    annual_breakdown: tuple[AnnualDcaBreakdownRow, ...]
    verdict: Phase13VerdictCode
    verdict_criteria: dict[str, object]


def _format_utc(timestamp_ms: int) -> str:
    return datetime.fromtimestamp(timestamp_ms / 1000.0, tz=UTC).strftime(_UTC_FORMAT)


def _utc_year_month(timestamp_ms: int) -> tuple[int, int]:
    dt = datetime.fromtimestamp(timestamp_ms / 1000.0, tz=UTC)
    return (dt.year, dt.month)


def _validate_positive_finite(name: str, value: float, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not math.isfinite(value):
        raise RiskGateViolationError(f"{name} must be finite, got {value!r}.")
    if allow_zero:
        if value < 0.0:
            raise RiskGateViolationError(f"{name} must be >= 0, got {value!r}.")
    elif value <= 0.0:
        raise RiskGateViolationError(f"{name} must be > 0, got {value!r}.")
    return float(value)


def _validate_aligned_inputs(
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
            f"OOS warmup ({config.wf_warmup_bars}) invalid for {num_bars} bars."
        )
    return num_bars


def load_specs_for_symbols(
    cache_db: Path | None,
    symbols: tuple[str, ...],
) -> dict[str, InstrumentSpec]:
    """Load Bybit InstrumentSpec from cache if available, defaulting to verified live specs."""
    specs: dict[str, InstrumentSpec] = {}
    cache = MarketDataCache(cache_db) if (cache_db is not None and cache_db.is_file()) else None
    for sym in symbols:
        loaded = cache.load_instrument_spec(sym) if cache is not None else None
        if loaded is not None:
            specs[sym] = loaded
        elif sym in BYBIT_LIVE_INSTRUMENT_SPECS:
            specs[sym] = BYBIT_LIVE_INSTRUMENT_SPECS[sym]
        else:
            raise RiskGateViolationError(
                f"Missing verified Bybit InstrumentSpec for symbol {sym!r}."
            )
    return specs


def compute_twr_metrics(
    twr_returns: Sequence[float],
    bars_per_year: int,
    *,
    eps: float = 1e-12,
) -> tuple[float, float, float, float, float, float, float, float]:
    """Compute (tot_ret, cagr, sharpe, sortino, max_dd, ann_vol, calmar, final_nav) from TWR."""
    if isinstance(bars_per_year, bool) or bars_per_year <= 0:
        raise RiskGateViolationError(f"bars_per_year must be positive, got {bars_per_year!r}.")
    n = len(twr_returns)
    if n == 0:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)

    ret_arr = np.asarray(twr_returns, dtype=np.float64)
    if not bool(np.all(np.isfinite(ret_arr))):
        raise NumericalInstabilityError("TWR return series contains non-finite values.")

    nav_curve = np.cumprod(1.0 + ret_arr)
    final_nav = float(nav_curve[-1])
    total_return = final_nav - 1.0
    years_oos = float(n) / float(bars_per_year)

    cagr = (
        (final_nav ** (1.0 / years_oos) - 1.0)
        if (years_oos > 0.0 and final_nav > 0.0)
        else -1.0
    )

    ann_scale = math.sqrt(float(bars_per_year))
    mean_r = float(np.mean(ret_arr))
    std_r = float(np.std(ret_arr, ddof=1)) if n > 1 else 0.0
    if std_r <= eps:
        ann_vol = 0.0
        sharpe = 0.0
    else:
        ann_vol = std_r * ann_scale
        sharpe = (mean_r / std_r) * ann_scale

    downside = np.minimum(ret_arr, 0.0)
    down_dev = math.sqrt(float(np.mean(downside * downside)))
    sortino = (mean_r / down_dev) * ann_scale if down_dev > eps else 0.0

    with_initial = np.concatenate(([1.0], nav_curve))
    running_peak = np.maximum.accumulate(with_initial)
    drawdowns = (with_initial / running_peak) - 1.0
    max_drawdown = abs(float(np.min(drawdowns)))
    calmar = (cagr / max_drawdown) if max_drawdown > eps else 0.0

    return (
        total_return,
        cagr,
        sharpe,
        sortino,
        max_drawdown,
        ann_vol,
        calmar,
        final_nav,
    )


def _xirr_eval(
    exps: tuple[float, ...],
    amounts: tuple[float, ...],
    rate: float,
) -> tuple[float, float] | None:
    if rate <= -1.0:
        return None
    log1p_r = math.log1p(rate)
    inv_one_plus_r = 1.0 / (1.0 + rate)
    val = 0.0
    deriv = 0.0
    for exp_k, cf_k in zip(exps, amounts, strict=True):
        if exp_k == 0.0:
            val += cf_k
            continue
        arg = exp_k * log1p_r
        if arg > _XIRR_MAX_EXP_ARG or arg < -_XIRR_MAX_EXP_ARG:
            return None
        factor = math.exp(arg)
        term = cf_k * factor
        val += term
        deriv += term * exp_k * inv_one_plus_r
    if not (math.isfinite(val) and math.isfinite(deriv)):
        return None
    return val, deriv


def compute_xirr(
    cashflows: Sequence[tuple[int, float]],
    *,
    tol: float = 1e-10,
    max_iter: int = 200,
) -> float:
    """Compute annualized MWR/XIRR via safeguarded Newton-Bisection with strict convergence."""
    if len(cashflows) < 2:
        raise NumericalInstabilityError(
            f"At least 2 cashflows required for XIRR, got {len(cashflows)}."
        )
    clean_flows: list[tuple[int, float]] = []
    for ts_ms, amount in cashflows:
        if isinstance(ts_ms, bool) or not isinstance(ts_ms, int):
            raise NumericalInstabilityError(f"Invalid cashflow timestamp {ts_ms!r}.")
        if isinstance(amount, bool) or not math.isfinite(amount):
            raise NumericalInstabilityError(f"Non-finite cashflow amount {amount!r}.")
        clean_flows.append((ts_ms, float(amount)))

    t_min = min(ts for ts, _ in clean_flows)
    t_max = max(ts for ts, _ in clean_flows)
    if t_max <= t_min:
        raise NumericalInstabilityError(
            f"Cashflows must span a strictly positive time window ({t_min} -> {t_max})."
        )

    non_zero = [amt for _, amt in clean_flows if abs(amt) > 0.0]
    if not non_zero:
        raise NumericalInstabilityError("All cashflows are zero; XIRR is undefined.")
    has_neg = any(amt < 0.0 for amt in non_zero)
    has_pos = any(amt > 0.0 for amt in non_zero)
    if not has_pos and has_neg:
        return -1.0
    if not (has_neg and has_pos):
        raise NumericalInstabilityError(
            "Cashflows must contain at least one negative and one positive flow for XIRR."
        )

    scale = max(1.0, sum(abs(amt) for amt in non_zero))
    if abs(sum(non_zero)) <= tol * scale:
        return 0.0

    exps = tuple(float(t_max - ts) / _MS_PER_YEAR for ts, _ in clean_flows)
    amounts = tuple(amt for _, amt in clean_flows)

    evaluated_probes: list[tuple[float, float]] = []
    for rate_cand in _XIRR_PROBES:
        res = _xirr_eval(exps, amounts, rate_cand)
        if res is None:
            continue
        val, _ = res
        if abs(val) <= tol * scale:
            return float(rate_cand)
        evaluated_probes.append((rate_cand, val))

    evaluated_probes.sort(key=lambda item: item[0])
    brackets: list[tuple[float, float, float, float]] = []
    for idx in range(len(evaluated_probes) - 1):
        r_a, f_a = evaluated_probes[idx]
        r_b, f_b = evaluated_probes[idx + 1]
        if (f_a < 0.0 < f_b) or (f_a > 0.0 > f_b):
            brackets.append((r_a, r_b, f_a, f_b))

    if not brackets:
        raise NumericalInstabilityError("Failed to bracket XIRR root across (-1, 1e5].")

    lo, hi, f_lo, _f_hi = min(brackets, key=lambda b: abs(0.5 * (b[0] + b[1])))
    r = 0.0 if (lo < 0.0 < hi) else 0.5 * (lo + hi)

    for _ in range(max_iter):
        eval_res = _xirr_eval(exps, amounts, r)
        if eval_res is None:
            r = 0.5 * (lo + hi)
            eval_res = _xirr_eval(exps, amounts, r)
            if eval_res is None:
                raise NumericalInstabilityError(f"XIRR evaluation failed inside [{lo}, {hi}].")

        f_val, df_val = eval_res
        if abs(f_val) <= tol * scale or abs(hi - lo) <= tol * max(1.0, abs(r)):
            return float(r)

        if (f_val > 0.0) == (f_lo > 0.0):
            lo, f_lo = r, f_val
        else:
            hi = r

        if abs(df_val) > 1e-18:
            r_newton = r - (f_val / df_val)
            r_next = (
                r_newton
                if (lo < r_newton < hi and math.isfinite(r_newton))
                else 0.5 * (lo + hi)
            )
        else:
            r_next = 0.5 * (lo + hi)

        if abs(r_next - r) <= tol * max(1.0, abs(r_next)) and abs(f_val) <= 1e-6 * scale:
            return float(r_next)
        r = r_next

    raise NumericalInstabilityError(
        f"XIRR failed to converge within {max_iter} iterations (bracket=[{lo}, {hi}])."
    )


def _build_discrete_legs(
    curr_signed_qty: Decimal,
    target_signed_qty: Decimal,
    flat_qty_eps: Decimal,
) -> list[tuple[OrderSide, Decimal]]:
    delta_qty = target_signed_qty - curr_signed_qty
    if abs(delta_qty) <= flat_qty_eps:
        return []

    is_target_flat = abs(target_signed_qty) <= flat_qty_eps
    if is_target_flat and abs(curr_signed_qty) > flat_qty_eps:
        close_side = OrderSide.SELL if curr_signed_qty > Decimal("0") else OrderSide.BUY
        return [(close_side, abs(curr_signed_qty))]

    if curr_signed_qty * target_signed_qty < Decimal("0"):
        close_side = OrderSide.SELL if curr_signed_qty > Decimal("0") else OrderSide.BUY
        open_side = OrderSide.BUY if target_signed_qty > Decimal("0") else OrderSide.SELL
        return [
            (close_side, abs(curr_signed_qty)),
            (open_side, abs(target_signed_qty)),
        ]

    side = OrderSide.BUY if delta_qty > Decimal("0") else OrderSide.SELL
    return [(side, abs(delta_qty))]


def _quantize_order_leg(
    raw_qty: Decimal,
    close_price: Decimal,
    spec: InstrumentSpec,
) -> Decimal | None:
    if raw_qty <= Decimal("0"):
        return None
    capped_qty = min(raw_qty, spec.max_order_qty)
    q_qty = quantize_decimal(capped_qty, spec.qty_step, ROUND_DOWN)
    if q_qty < spec.min_order_qty:
        return None
    if q_qty * close_price < spec.min_notional_value:
        return None
    return q_qty


def _finalize_scenario_output(
    *,
    scenario_id: str,
    description: str,
    symbols: tuple[str, ...],
    discrete: bool,
    initial_capital_usdt: float,
    monthly_dca_usdt: float,
    bars_per_year: int,
    num_dca_deposits: int,
    total_contributed_usdt: float,
    final_equity_usdt: float,
    total_fees_usdt: float,
    total_funding_usdt: float,
    rebalance_orders_executed: int,
    hard_stop_count: int,
    skipped_below_min_count: int,
    total_ntz_holds: int,
    total_symbol_bars: int,
    total_friction_blocked: int,
    orders_executed_by_symbol: dict[str, int],
    rebalance_orders_by_symbol: dict[str, int],
    skipped_below_min_by_symbol: dict[str, int],
    twr_returns: list[float],
    bar_equities: list[float],
    bar_deposits: list[float],
    cashflows: list[tuple[int, float]],
    mean_gross_leverage: float = 0.0,
) -> ScenarioSimulationOutput:
    oos_bars = len(twr_returns)
    oos_years = float(oos_bars) / float(bars_per_year)
    (
        twr_total_return,
        twr_cagr,
        twr_sharpe,
        twr_sortino,
        twr_max_drawdown,
        twr_ann_vol,
        twr_calmar,
        final_nav,
    ) = compute_twr_metrics(twr_returns, bars_per_year)
    mwr_xirr = compute_xirr(cashflows)

    total_attempts = rebalance_orders_executed + skipped_below_min_count
    skipped_rate = (
        float(skipped_below_min_count) / float(total_attempts)
        if total_attempts > 0
        else 0.0
    )
    orders_executed = rebalance_orders_executed + hard_stop_count
    ntz_hold_pct = (
        (_PCT_MULTIPLIER * float(total_ntz_holds) / float(total_symbol_bars))
        if total_symbol_bars > 0
        else 0.0
    )

    skip_rate_by_symbol: dict[str, float] = {}
    for sym in symbols:
        sym_exec = rebalance_orders_by_symbol[sym]
        sym_skip = skipped_below_min_by_symbol[sym]
        sym_den = sym_exec + sym_skip
        skip_rate_by_symbol[sym] = float(sym_skip) / float(sym_den) if sym_den > 0 else 0.0

    metrics = ScenarioAuditMetrics(
        scenario_id=scenario_id,
        description=description,
        symbols=symbols,
        discrete=discrete,
        initial_capital_usdt=initial_capital_usdt,
        monthly_dca_usdt=monthly_dca_usdt,
        oos_bars=oos_bars,
        oos_years=oos_years,
        num_dca_deposits=num_dca_deposits,
        twr_total_return=twr_total_return,
        twr_cagr=twr_cagr,
        twr_sharpe=twr_sharpe,
        twr_sortino=twr_sortino,
        twr_max_drawdown=twr_max_drawdown,
        twr_ann_vol=twr_ann_vol,
        twr_calmar=twr_calmar,
        final_nav=final_nav,
        mwr_xirr=mwr_xirr,
        total_contributed_usdt=total_contributed_usdt,
        final_equity_usdt=final_equity_usdt,
        net_pnl_usdt=final_equity_usdt - total_contributed_usdt,
        total_fees_usdt=total_fees_usdt,
        total_funding_usdt=total_funding_usdt,
        orders_executed=orders_executed,
        rebalance_orders_executed=rebalance_orders_executed,
        hard_stop_count=hard_stop_count,
        skipped_below_min_count=skipped_below_min_count,
        skipped_below_min_rate=skipped_rate,
        ntz_hold_pct=ntz_hold_pct,
        friction_blocked_count=total_friction_blocked,
        orders_executed_by_symbol=dict(orders_executed_by_symbol),
        skipped_below_min_by_symbol=dict(skipped_below_min_by_symbol),
        skipped_below_min_rate_by_symbol=skip_rate_by_symbol,
        mean_gross_leverage=mean_gross_leverage,
    )
    return ScenarioSimulationOutput(
        metrics=metrics,
        twr_returns=tuple(twr_returns),
        bar_equities=tuple(bar_equities),
        bar_deposits=tuple(bar_deposits),
        cashflows=tuple(cashflows),
    )


def simulate_continuous_control(
    *,
    scenario_id: str = "S0_CONTINUOUS",
    description: str = "Continuous BOCPD-Kalman-NTZ control (no lot restrictions)",
    aligned_bars: dict[str, list[CandleBar]],
    aligned_funding: dict[str, list[list[FundingRateRecord]]],
    config: EngineConfig,
    precomputed: PrecomputedAblationInputs,
    initial_capital_usdt: float = _DEFAULT_INITIAL_CAPITAL_USDT,
    monthly_dca_usdt: float = _DEFAULT_MONTHLY_DCA_USDT,
    slippage_multiplier: float = 1.0,
) -> ScenarioSimulationOutput:
    """Simulate continuous Phase 0.6 A1 engine with NAV-share monthly DCA accounting."""
    _validate_positive_finite("initial_capital_usdt", initial_capital_usdt)
    _validate_positive_finite("monthly_dca_usdt", monthly_dca_usdt, allow_zero=True)
    slip_mult = _validate_positive_finite(
        "slippage_multiplier", slippage_multiplier, allow_zero=True
    )
    exec_cost_rate = (
        config.taker_fee_rate + (config.slippage_rate * slip_mult) + config.extra_cost_rate
    )
    symbols = config.symbols
    if symbols != precomputed.symbols:
        raise RiskGateViolationError(
            f"Config symbols {symbols} do not match precomputed {precomputed.symbols}."
        )
    num_bars = _validate_aligned_inputs(aligned_bars, aligned_funding, config)
    if num_bars != precomputed.num_bars:
        raise RiskGateViolationError(
            f"Aligned bar count ({num_bars}) does not match precomputed ({precomputed.num_bars})."
        )

    prev_weights: dict[str, float] = {sym: 0.0 for sym in symbols}
    prev_stops: dict[str, float | None] = {sym: None for sym in symbols}
    prev_target_weights: dict[str, float] = {sym: 0.0 for sym in symbols}
    sigma_w_sq: dict[str, float] = {sym: config.sigma_w_sq_init for sym in symbols}

    equity = float(initial_capital_usdt)
    shares = float(initial_capital_usdt)
    prev_nav = 1.0
    total_contributed = float(initial_capital_usdt)
    num_dca_deposits = 0
    total_fees_usdt = 0.0
    total_funding_usdt = 0.0
    rebalance_orders_executed = 0
    hard_stop_count = 0
    total_ntz_holds = 0
    total_symbol_bars = 0
    total_friction_blocked = 0
    total_gross_leverage = 0.0
    orders_by_sym: dict[str, int] = dict.fromkeys(symbols, 0)
    rebal_by_sym: dict[str, int] = dict.fromkeys(symbols, 0)
    skipped_by_sym: dict[str, int] = dict.fromkeys(symbols, 0)

    twr_returns: list[float] = []
    bar_equities: list[float] = []
    bar_deposits: list[float] = []
    oos_start_open_ms = aligned_bars[symbols[0]][config.wf_warmup_bars].open_time_ms
    cashflows: list[tuple[int, float]] = [(oos_start_open_ms, -float(initial_capital_usdt))]
    prev_close_ym: tuple[int, int] | None = None

    for t in range(num_bars):
        in_oos = t >= config.wf_warmup_bars
        is_fold_start = t == config.wf_warmup_bars
        if is_fold_start:
            prev_weights = {sym: 0.0 for sym in symbols}
            prev_stops = {sym: None for sym in symbols}

        gross_price_ret = 0.0
        bar_funding_ret = 0.0
        stop_turnover = 0.0
        asset_rets: dict[str, float] = dict.fromkeys(symbols, 0.0)
        stopped_flags: dict[str, bool] = dict.fromkeys(symbols, False)

        if t > config.wf_warmup_bars:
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
                        hard_stop_count += 1
                        orders_by_sym[sym] += 1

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

        target_w_t = precomputed.bocpd_target_weights[t]
        vol_steps_t = precomputed.vol_steps[t]
        ntz_res = apply_ntz_control(
            symbols=symbols,
            target_weights=target_w_t,
            prev_weights=w_drifted if in_oos else dict.fromkeys(symbols, 0.0),
            prev_target_weights=prev_target_weights,
            sigma_w_sq=sigma_w_sq,
            sigma_curr={sym: vol_steps_t[sym].sigma_curr for sym in symbols},
            sigma_prev={sym: vol_steps_t[sym].sigma_prev for sym in symbols},
            close_prices=precomputed.close_prices[t],
            cov_ann=precomputed.cov_ann[t],
            config=config,
            mu_net_by_symbol=precomputed.bocpd_mu_net[t],
        )
        sigma_w_sq = ntz_res.sigma_w_sq
        prev_target_weights = target_w_t

        if not in_oos:
            prev_weights = dict.fromkeys(symbols, 0.0)
            prev_stops = dict.fromkeys(symbols, None)
            continue

        w_next = ntz_res.final_weights
        stops_next = ntz_res.hard_stop_prices

        rebalance_turnover = 0.0
        for sym in symbols:
            total_symbol_bars += 1
            act = ntz_res.actions[sym]
            if act == RebalanceAction.HOLD_NTZ:
                total_ntz_holds += 1
            elif act == RebalanceAction.BLOCKED_FRICTION_GATE:
                total_friction_blocked += 1

            dw_exec = abs(w_next[sym] - w_drifted[sym])
            rebalance_turnover += dw_exec
            if dw_exec > config.flat_weight_eps:
                rebalance_orders_executed += 1
                rebal_by_sym[sym] += 1
                orders_by_sym[sym] += 1

        total_bar_turnover = stop_turnover + rebalance_turnover
        total_bar_cost = exec_cost_rate * total_bar_turnover
        net_bar_ret = gross_price_ret + bar_funding_ret - total_bar_cost
        total_gross_leverage += sum(abs(w_next[sym]) for sym in symbols)

        total_fees_usdt += equity * total_bar_cost
        total_funding_usdt += equity * bar_funding_ret
        equity_after_bar = max(0.0, equity * (1.0 + net_bar_ret))
        nav_after_bar = equity_after_bar / shares if shares > 0.0 else 0.0

        bar_close_ms = aligned_bars[symbols[0]][t].close_time_ms
        curr_close_ym = _utc_year_month(bar_close_ms)
        deposit_t = 0.0
        if (
            prev_close_ym is not None
            and curr_close_ym != prev_close_ym
            and monthly_dca_usdt > 0.0
        ):
            deposit_t = float(monthly_dca_usdt)
            if nav_after_bar > 0.0:
                shares += deposit_t / nav_after_bar
            else:
                shares += deposit_t
                nav_after_bar = 1.0
            equity_after_bar += deposit_t
            total_contributed += deposit_t
            num_dca_deposits += 1
            cashflows.append((bar_close_ms, -deposit_t))
        prev_close_ym = curr_close_ym

        twr_ret = ((nav_after_bar / prev_nav) - 1.0) if prev_nav > 0.0 else 0.0
        prev_nav = nav_after_bar
        equity = equity_after_bar
        twr_returns.append(twr_ret)
        bar_equities.append(equity_after_bar)
        bar_deposits.append(deposit_t)

        prev_weights = w_next
        prev_stops = stops_next

    cashflows.append((aligned_bars[symbols[0]][-1].close_time_ms, equity))
    return _finalize_scenario_output(
        scenario_id=scenario_id,
        description=description,
        symbols=symbols,
        discrete=False,
        initial_capital_usdt=float(initial_capital_usdt),
        monthly_dca_usdt=float(monthly_dca_usdt),
        bars_per_year=config.bars_per_year,
        num_dca_deposits=num_dca_deposits,
        total_contributed_usdt=total_contributed,
        final_equity_usdt=equity,
        total_fees_usdt=total_fees_usdt,
        total_funding_usdt=total_funding_usdt,
        rebalance_orders_executed=rebalance_orders_executed,
        hard_stop_count=hard_stop_count,
        skipped_below_min_count=0,
        total_ntz_holds=total_ntz_holds,
        total_symbol_bars=total_symbol_bars,
        total_friction_blocked=total_friction_blocked,
        orders_executed_by_symbol=orders_by_sym,
        rebalance_orders_by_symbol=rebal_by_sym,
        skipped_below_min_by_symbol=skipped_by_sym,
        twr_returns=twr_returns,
        bar_equities=bar_equities,
        bar_deposits=bar_deposits,
        cashflows=cashflows,
        mean_gross_leverage=(
            (total_gross_leverage / float(len(twr_returns))) if twr_returns else 0.0
        ),
    )


def simulate_discrete_engine(
    *,
    scenario_id: str,
    description: str,
    aligned_bars: dict[str, list[CandleBar]],
    aligned_funding: dict[str, list[list[FundingRateRecord]]],
    config: EngineConfig,
    precomputed: PrecomputedAblationInputs,
    specs: dict[str, InstrumentSpec],
    initial_capital_usdt: float,
    monthly_dca_usdt: float,
    slippage_multiplier: float = 1.0,
) -> ScenarioSimulationOutput:
    """Simulate discrete Bybit lot-quantized execution with NAV-share DCA & tick-quantized SL."""
    _validate_positive_finite("initial_capital_usdt", initial_capital_usdt)
    _validate_positive_finite("monthly_dca_usdt", monthly_dca_usdt, allow_zero=True)
    slip_mult = _validate_positive_finite(
        "slippage_multiplier", slippage_multiplier, allow_zero=True
    )
    exec_cost_rate = (
        config.taker_fee_rate + (config.slippage_rate * slip_mult) + config.extra_cost_rate
    )
    symbols = config.symbols
    if symbols != precomputed.symbols:
        raise RiskGateViolationError(
            f"Config symbols {symbols} do not match precomputed {precomputed.symbols}."
        )
    if set(specs.keys()) != set(symbols):
        raise RiskGateViolationError(
            f"InstrumentSpec keys {sorted(specs.keys())} do not match symbols {list(symbols)}."
        )
    for sym in symbols:
        if specs[sym].symbol != sym:
            raise RiskGateViolationError(
                f"InstrumentSpec mismatch for {sym!r}: got {specs[sym].symbol!r}."
            )
    num_bars = _validate_aligned_inputs(aligned_bars, aligned_funding, config)
    if num_bars != precomputed.num_bars:
        raise RiskGateViolationError(
            f"Aligned bar count ({num_bars}) does not match precomputed ({precomputed.num_bars})."
        )

    prev_target_weights: dict[str, float] = dict.fromkeys(symbols, 0.0)
    sigma_w_sq: dict[str, float] = dict.fromkeys(symbols, config.sigma_w_sq_init)
    qty: dict[str, Decimal] = dict.fromkeys(symbols, Decimal("0"))
    prev_stops: dict[str, float | None] = dict.fromkeys(symbols, None)

    equity = float(initial_capital_usdt)
    shares = float(initial_capital_usdt)
    prev_nav = 1.0
    total_contributed = float(initial_capital_usdt)
    num_dca_deposits = 0
    total_fees_usdt = 0.0
    total_funding_usdt = 0.0
    rebalance_orders_executed = 0
    hard_stop_count = 0
    skipped_below_min_count = 0
    total_ntz_holds = 0
    total_symbol_bars = 0
    total_friction_blocked = 0
    total_gross_leverage = 0.0
    orders_by_sym: dict[str, int] = dict.fromkeys(symbols, 0)
    rebal_by_sym: dict[str, int] = dict.fromkeys(symbols, 0)
    skipped_by_sym: dict[str, int] = dict.fromkeys(symbols, 0)

    flat_qty_eps = Decimal(str(config.flat_weight_eps))
    twr_returns: list[float] = []
    bar_equities: list[float] = []
    bar_deposits: list[float] = []
    oos_start_open_ms = aligned_bars[symbols[0]][config.wf_warmup_bars].open_time_ms
    cashflows: list[tuple[int, float]] = [(oos_start_open_ms, -float(initial_capital_usdt))]
    prev_close_ym: tuple[int, int] | None = None

    for t in range(num_bars):
        vol_steps_t = precomputed.vol_steps[t]
        target_w_t = precomputed.bocpd_target_weights[t]
        close_prices_t = precomputed.close_prices[t]

        if t < config.wf_warmup_bars:
            ntz_warmup = apply_ntz_control(
                symbols=symbols,
                target_weights=target_w_t,
                prev_weights=dict.fromkeys(symbols, 0.0),
                prev_target_weights=prev_target_weights,
                sigma_w_sq=sigma_w_sq,
                sigma_curr={sym: vol_steps_t[sym].sigma_curr for sym in symbols},
                sigma_prev={sym: vol_steps_t[sym].sigma_prev for sym in symbols},
                close_prices=close_prices_t,
                cov_ann=precomputed.cov_ann[t],
                config=config,
                mu_net_by_symbol=precomputed.bocpd_mu_net[t],
            )
            sigma_w_sq = ntz_warmup.sigma_w_sq
            prev_target_weights = target_w_t
            continue

        bar_price_pnl = 0.0
        bar_funding_pnl = 0.0
        bar_stop_fee = 0.0
        stopped_flags: dict[str, bool] = dict.fromkeys(symbols, False)

        if t > config.wf_warmup_bars:
            for sym in symbols:
                q_dec = qty[sym]
                if q_dec == Decimal("0"):
                    continue
                q_float = float(q_dec)
                curr_bar = aligned_bars[sym][t]
                prev_bar = aligned_bars[sym][t - 1]
                stop_p = prev_stops[sym]

                if q_float > 0.0 and stop_p is not None and curr_bar.low <= stop_p:
                    stopped_flags[sym] = True
                    exit_p = min(curr_bar.open, stop_p)
                    bar_price_pnl += q_float * (exit_p - prev_bar.close)
                    bar_stop_fee += abs(q_float) * exit_p * exec_cost_rate
                    qty[sym] = Decimal("0")
                    hard_stop_count += 1
                    orders_by_sym[sym] += 1
                elif q_float < 0.0 and stop_p is not None and curr_bar.high >= stop_p:
                    stopped_flags[sym] = True
                    exit_p = max(curr_bar.open, stop_p)
                    bar_price_pnl += q_float * (exit_p - prev_bar.close)
                    bar_stop_fee += abs(q_float) * exit_p * exec_cost_rate
                    qty[sym] = Decimal("0")
                    hard_stop_count += 1
                    orders_by_sym[sym] += 1
                else:
                    bar_price_pnl += q_float * (curr_bar.close - prev_bar.close)

                for rec in aligned_funding[sym][t]:
                    if stopped_flags[sym] and rec.funding_time_ms == curr_bar.close_time_ms:
                        continue
                    bar_funding_pnl += -(q_float * prev_bar.close) * rec.funding_rate

        equity_pre_dep = equity + bar_price_pnl + bar_funding_pnl - bar_stop_fee
        if equity_pre_dep <= 0.0:
            equity_pre_dep = 0.0
            qty = dict.fromkeys(symbols, Decimal("0"))
            prev_stops = dict.fromkeys(symbols, None)

        bar_close_ms = aligned_bars[symbols[0]][t].close_time_ms
        curr_close_ym = _utc_year_month(bar_close_ms)
        deposit_t = 0.0
        equity_after_dep = equity_pre_dep
        if (
            prev_close_ym is not None
            and curr_close_ym != prev_close_ym
            and monthly_dca_usdt > 0.0
        ):
            deposit_t = float(monthly_dca_usdt)
            nav_pre_dep = equity_pre_dep / shares if shares > 0.0 else 1.0
            if nav_pre_dep > 0.0:
                shares += deposit_t / nav_pre_dep
            else:
                shares += deposit_t
            equity_after_dep = equity_pre_dep + deposit_t
            total_contributed += deposit_t
            num_dca_deposits += 1
            cashflows.append((bar_close_ms, -deposit_t))
        prev_close_ym = curr_close_ym

        live_weights = (
            {
                sym: (float(qty[sym]) * close_prices_t[sym]) / equity_after_dep
                for sym in symbols
            }
            if equity_after_dep > config.eps
            else dict.fromkeys(symbols, 0.0)
        )

        ntz_res = apply_ntz_control(
            symbols=symbols,
            target_weights=target_w_t,
            prev_weights=live_weights,
            prev_target_weights=prev_target_weights,
            sigma_w_sq=sigma_w_sq,
            sigma_curr={sym: vol_steps_t[sym].sigma_curr for sym in symbols},
            sigma_prev={sym: vol_steps_t[sym].sigma_prev for sym in symbols},
            close_prices=close_prices_t,
            cov_ann=precomputed.cov_ann[t],
            config=config,
            mu_net_by_symbol=precomputed.bocpd_mu_net[t],
        )
        sigma_w_sq = ntz_res.sigma_w_sq
        prev_target_weights = target_w_t

        bar_rebal_fee = 0.0
        for sym in symbols:
            total_symbol_bars += 1
            act = ntz_res.actions[sym]
            if act == RebalanceAction.HOLD_NTZ:
                total_ntz_holds += 1
                continue
            if act == RebalanceAction.BLOCKED_FRICTION_GATE:
                total_friction_blocked += 1

            close_dec = Decimal(str(close_prices_t[sym]))
            final_w = ntz_res.final_weights[sym]
            if abs(final_w) <= config.flat_weight_eps or equity_after_dep <= config.eps:
                target_signed_qty = Decimal("0")
            else:
                target_signed_qty = (
                    Decimal(str(equity_after_dep)) * Decimal(str(final_w))
                ) / close_dec

            legs = _build_discrete_legs(qty[sym], target_signed_qty, flat_qty_eps)
            for leg_side, raw_qty in legs:
                q_qty = _quantize_order_leg(raw_qty, close_dec, specs[sym])
                if q_qty is None:
                    skipped_below_min_count += 1
                    skipped_by_sym[sym] += 1
                    continue

                if leg_side == OrderSide.BUY:
                    qty[sym] += q_qty
                else:
                    qty[sym] -= q_qty

                bar_rebal_fee += float(q_qty) * close_prices_t[sym] * exec_cost_rate
                rebalance_orders_executed += 1
                rebal_by_sym[sym] += 1
                orders_by_sym[sym] += 1

        equity_end = max(0.0, equity_after_dep - bar_rebal_fee)
        total_fees_usdt += bar_stop_fee + bar_rebal_fee
        total_funding_usdt += bar_funding_pnl

        if equity_end <= 0.0:
            qty = dict.fromkeys(symbols, Decimal("0"))
            prev_stops = dict.fromkeys(symbols, None)
        else:
            for sym in symbols:
                q_float = float(qty[sym])
                if abs(q_float) <= config.flat_weight_eps:
                    prev_stops[sym] = None
                    continue
                raw_stop = compute_hard_stop_price(
                    close_prices_t[sym],
                    vol_steps_t[sym].sigma_prev,
                    1.0 if q_float > 0.0 else -1.0,
                    config,
                )
                if raw_stop is None:
                    prev_stops[sym] = None
                else:
                    side = OrderSide.BUY if q_float > 0.0 else OrderSide.SELL
                    q_sl = quantize_decimal(
                        Decimal(str(raw_stop)),
                        specs[sym].tick_size,
                        ROUND_DOWN if side == OrderSide.BUY else ROUND_UP,
                    )
                    prev_stops[sym] = float(q_sl)

        nav_end = equity_end / shares if shares > 0.0 else 0.0
        bar_twr_ret = ((nav_end / prev_nav) - 1.0) if prev_nav > 0.0 else 0.0
        prev_nav = nav_end
        equity = equity_end
        if equity_end > config.eps:
            total_gross_leverage += (
                sum(abs(float(qty[sym])) * close_prices_t[sym] for sym in symbols) / equity_end
            )
        twr_returns.append(bar_twr_ret)
        bar_equities.append(equity_end)
        bar_deposits.append(deposit_t)

    cashflows.append((aligned_bars[symbols[0]][-1].close_time_ms, equity))
    return _finalize_scenario_output(
        scenario_id=scenario_id,
        description=description,
        symbols=symbols,
        discrete=True,
        initial_capital_usdt=float(initial_capital_usdt),
        monthly_dca_usdt=float(monthly_dca_usdt),
        bars_per_year=config.bars_per_year,
        num_dca_deposits=num_dca_deposits,
        total_contributed_usdt=total_contributed,
        final_equity_usdt=equity,
        total_fees_usdt=total_fees_usdt,
        total_funding_usdt=total_funding_usdt,
        rebalance_orders_executed=rebalance_orders_executed,
        hard_stop_count=hard_stop_count,
        skipped_below_min_count=skipped_below_min_count,
        total_ntz_holds=total_ntz_holds,
        total_symbol_bars=total_symbol_bars,
        total_friction_blocked=total_friction_blocked,
        orders_executed_by_symbol=orders_by_sym,
        rebalance_orders_by_symbol=rebal_by_sym,
        skipped_below_min_by_symbol=skipped_by_sym,
        twr_returns=twr_returns,
        bar_equities=bar_equities,
        bar_deposits=bar_deposits,
        cashflows=cashflows,
        mean_gross_leverage=(
            (total_gross_leverage / float(len(twr_returns))) if twr_returns else 0.0
        ),
    )


def simulate_risk_free_baseline(
    *,
    scenario_id: str = "B1_RISK_FREE_4_5",
    description: str = "Risk-free 4.5% annualized benchmark with monthly DCA",
    aligned_bars: dict[str, list[CandleBar]],
    config: EngineConfig,
    initial_capital_usdt: float = _DEFAULT_INITIAL_CAPITAL_USDT,
    monthly_dca_usdt: float = _DEFAULT_MONTHLY_DCA_USDT,
    annual_rate: float = _DEFAULT_RISK_FREE_ANNUAL_RATE,
) -> ScenarioSimulationOutput:
    """Simulate constant-rate annualized risk-free benchmark with exact DCA cashflows."""
    _validate_positive_finite("initial_capital_usdt", initial_capital_usdt)
    _validate_positive_finite("monthly_dca_usdt", monthly_dca_usdt, allow_zero=True)
    if isinstance(annual_rate, bool) or not math.isfinite(annual_rate) or annual_rate <= -1.0:
        raise RiskGateViolationError(
            f"annual_rate must be finite and > -1.0, got {annual_rate!r}."
        )
    ref_symbol = config.symbols[0]
    ref_bars = aligned_bars[ref_symbol]
    num_bars = len(ref_bars)
    if config.wf_warmup_bars < 1 or config.wf_warmup_bars >= num_bars:
        raise RiskGateViolationError(
            f"OOS warmup ({config.wf_warmup_bars}) invalid for {num_bars} bars."
        )

    bar_rate = (1.0 + float(annual_rate)) ** (1.0 / float(config.bars_per_year)) - 1.0
    equity = float(initial_capital_usdt)
    shares = float(initial_capital_usdt)
    prev_nav = 1.0
    total_contributed = float(initial_capital_usdt)
    num_dca_deposits = 0

    twr_returns: list[float] = []
    bar_equities: list[float] = []
    bar_deposits: list[float] = []
    cashflows: list[tuple[int, float]] = [
        (ref_bars[config.wf_warmup_bars].open_time_ms, -float(initial_capital_usdt))
    ]
    prev_close_ym: tuple[int, int] | None = None

    for t in range(config.wf_warmup_bars, num_bars):
        equity_pre_dep = equity * (1.0 + bar_rate)
        nav_pre_dep = equity_pre_dep / shares if shares > 0.0 else 1.0

        bar_close_ms = ref_bars[t].close_time_ms
        curr_close_ym = _utc_year_month(bar_close_ms)
        deposit_t = 0.0
        equity_after_dep = equity_pre_dep
        if (
            prev_close_ym is not None
            and curr_close_ym != prev_close_ym
            and monthly_dca_usdt > 0.0
        ):
            deposit_t = float(monthly_dca_usdt)
            shares += deposit_t / nav_pre_dep
            equity_after_dep = equity_pre_dep + deposit_t
            total_contributed += deposit_t
            num_dca_deposits += 1
            cashflows.append((bar_close_ms, -deposit_t))
        prev_close_ym = curr_close_ym

        twr_ret = (nav_pre_dep / prev_nav) - 1.0
        prev_nav = nav_pre_dep
        equity = equity_after_dep
        twr_returns.append(twr_ret)
        bar_equities.append(equity_after_dep)
        bar_deposits.append(deposit_t)

    cashflows.append((ref_bars[-1].close_time_ms, equity))
    return _finalize_scenario_output(
        scenario_id=scenario_id,
        description=description,
        symbols=(),
        discrete=False,
        initial_capital_usdt=float(initial_capital_usdt),
        monthly_dca_usdt=float(monthly_dca_usdt),
        bars_per_year=config.bars_per_year,
        num_dca_deposits=num_dca_deposits,
        total_contributed_usdt=total_contributed,
        final_equity_usdt=equity,
        total_fees_usdt=0.0,
        total_funding_usdt=0.0,
        rebalance_orders_executed=0,
        hard_stop_count=0,
        skipped_below_min_count=0,
        total_ntz_holds=0,
        total_symbol_bars=0,
        total_friction_blocked=0,
        orders_executed_by_symbol={},
        rebalance_orders_by_symbol={},
        skipped_below_min_by_symbol={},
        twr_returns=twr_returns,
        bar_equities=bar_equities,
        bar_deposits=bar_deposits,
        cashflows=cashflows,
    )


def simulate_spot_dca_ew_baseline(
    *,
    scenario_id: str = "B2_SPOT_DCA_EW",
    description: str = "Passive Equal-Weight Spot DCA (1/3 BTC/ETH/SOL, 0.10% fee, no leverage)",
    aligned_bars: dict[str, list[CandleBar]],
    config: EngineConfig,
    initial_capital_usdt: float = _DEFAULT_INITIAL_CAPITAL_USDT,
    monthly_dca_usdt: float = _DEFAULT_MONTHLY_DCA_USDT,
    spot_fee_rate: float = _DEFAULT_SPOT_FEE_RATE,
) -> ScenarioSimulationOutput:
    """Simulate passive equal-weight unleveraged Spot DCA benchmark with NAV share accounting."""
    _validate_positive_finite("initial_capital_usdt", initial_capital_usdt)
    _validate_positive_finite("monthly_dca_usdt", monthly_dca_usdt, allow_zero=True)
    _validate_positive_finite("spot_fee_rate", spot_fee_rate, allow_zero=True)

    symbols = config.symbols
    num_bars = len(aligned_bars[symbols[0]])
    for sym in symbols:
        if len(aligned_bars[sym]) != num_bars:
            raise RiskGateViolationError(
                f"Misaligned bar length for {sym}: expected {num_bars}."
            )
    if config.wf_warmup_bars < 1 or config.wf_warmup_bars >= num_bars:
        raise RiskGateViolationError(
            f"OOS warmup ({config.wf_warmup_bars}) invalid for {num_bars} bars."
        )

    n_assets = float(len(symbols))
    units: dict[str, float] = dict.fromkeys(symbols, 0.0)
    shares = float(initial_capital_usdt)
    prev_nav = 1.0
    total_contributed = float(initial_capital_usdt)
    num_dca_deposits = 0
    total_fees_usdt = 0.0
    rebalance_orders_executed = 0
    total_gross_leverage = 0.0
    orders_by_sym: dict[str, int] = dict.fromkeys(symbols, 0)
    rebal_by_sym: dict[str, int] = dict.fromkeys(symbols, 0)
    skipped_by_sym: dict[str, int] = dict.fromkeys(symbols, 0)

    twr_returns: list[float] = []
    bar_equities: list[float] = []
    bar_deposits: list[float] = []
    ref_bars = aligned_bars[symbols[0]]
    cashflows: list[tuple[int, float]] = [
        (ref_bars[config.wf_warmup_bars].open_time_ms, -float(initial_capital_usdt))
    ]
    prev_close_ym: tuple[int, int] | None = None
    equity = float(initial_capital_usdt)

    for t in range(config.wf_warmup_bars, num_bars):
        bar_close_ms = ref_bars[t].close_time_ms
        curr_close_ym = _utc_year_month(bar_close_ms)
        deposit_t = 0.0

        if t == config.wf_warmup_bars:
            alloc = float(initial_capital_usdt) / n_assets
            notional_each = alloc / (1.0 + float(spot_fee_rate))
            fee_each = alloc - notional_each
            for sym in symbols:
                close_p = aligned_bars[sym][t].close
                units[sym] += notional_each / close_p
                total_fees_usdt += fee_each
                rebalance_orders_executed += 1
                rebal_by_sym[sym] += 1
                orders_by_sym[sym] += 1
            equity_end = sum(units[sym] * aligned_bars[sym][t].close for sym in symbols)
        else:
            equity_pre_dep = sum(units[sym] * aligned_bars[sym][t].close for sym in symbols)
            nav_pre_dep = equity_pre_dep / shares if shares > 0.0 else 1.0
            if (
                prev_close_ym is not None
                and curr_close_ym != prev_close_ym
                and monthly_dca_usdt > 0.0
            ):
                deposit_t = float(monthly_dca_usdt)
                shares += deposit_t / nav_pre_dep
                total_contributed += deposit_t
                num_dca_deposits += 1
                cashflows.append((bar_close_ms, -deposit_t))

                alloc = deposit_t / n_assets
                notional_each = alloc / (1.0 + float(spot_fee_rate))
                fee_each = alloc - notional_each
                for sym in symbols:
                    close_p = aligned_bars[sym][t].close
                    units[sym] += notional_each / close_p
                    total_fees_usdt += fee_each
                    rebalance_orders_executed += 1
                    rebal_by_sym[sym] += 1
                    orders_by_sym[sym] += 1
            equity_end = sum(units[sym] * aligned_bars[sym][t].close for sym in symbols)

        prev_close_ym = curr_close_ym
        nav_end = equity_end / shares if shares > 0.0 else 0.0
        bar_twr_ret = ((nav_end / prev_nav) - 1.0) if prev_nav > 0.0 else 0.0
        prev_nav = nav_end
        equity = equity_end
        if equity_end > config.eps:
            total_gross_leverage += 1.0
        twr_returns.append(bar_twr_ret)
        bar_equities.append(equity_end)
        bar_deposits.append(deposit_t)

    cashflows.append((ref_bars[-1].close_time_ms, equity))
    return _finalize_scenario_output(
        scenario_id=scenario_id,
        description=description,
        symbols=symbols,
        discrete=False,
        initial_capital_usdt=float(initial_capital_usdt),
        monthly_dca_usdt=float(monthly_dca_usdt),
        bars_per_year=config.bars_per_year,
        num_dca_deposits=num_dca_deposits,
        total_contributed_usdt=total_contributed,
        final_equity_usdt=equity,
        total_fees_usdt=total_fees_usdt,
        total_funding_usdt=0.0,
        rebalance_orders_executed=rebalance_orders_executed,
        hard_stop_count=0,
        skipped_below_min_count=0,
        total_ntz_holds=0,
        total_symbol_bars=0,
        total_friction_blocked=0,
        orders_executed_by_symbol=orders_by_sym,
        rebalance_orders_by_symbol=rebal_by_sym,
        skipped_below_min_by_symbol=skipped_by_sym,
        twr_returns=twr_returns,
        bar_equities=bar_equities,
        bar_deposits=bar_deposits,
        cashflows=cashflows,
        mean_gross_leverage=(
            (total_gross_leverage / float(len(twr_returns))) if twr_returns else 0.0
        ),
    )


def _check_viability(
    candidate: ScenarioAuditMetrics,
    s0: ScenarioAuditMetrics,
    b1: ScenarioAuditMetrics,
) -> tuple[bool, dict[str, bool]]:
    checks = {
        "sharpe_min_0_75": candidate.twr_sharpe >= _MIN_VIABLE_TWR_SHARPE,
        "beats_risk_free_pnl": candidate.net_pnl_usdt > b1.net_pnl_usdt,
        "max_dd_le_15pct": candidate.twr_max_drawdown <= _MAX_VIABLE_TWR_MAXDD,
        "sharpe_retains_70pct_s0": (
            candidate.twr_sharpe >= _MIN_SHARPE_RETENTION_RATIO * s0.twr_sharpe
        ),
    }
    return all(checks.values()), checks


def evaluate_phase13_verdict(
    s0: ScenarioAuditMetrics,
    s1: ScenarioAuditMetrics,
    s3: ScenarioAuditMetrics,
    b1: ScenarioAuditMetrics,
    sweep_dca100: Sequence[CapitalSweepPoint] = (),
    sweep_nodca: Sequence[CapitalSweepPoint] = (),
) -> tuple[Phase13VerdictCode, dict[str, object]]:
    """Evaluate formal Phase 1.3 Demo small-capital deployment verdict and break-even cap."""
    s1_passes, s1_checks = _check_viability(s1, s0, b1)
    s3_passes, s3_checks = _check_viability(s3, s0, b1)
    s3_beats_s1 = (s3.twr_sharpe > s1.twr_sharpe) and (s3.net_pnl_usdt > s1.net_pnl_usdt)

    if s1_passes:
        verdict: Phase13VerdictCode = "GO_3PAIRS"
    elif s3_passes and s3_beats_s1:
        verdict = "GO_ETH_SOL_ONLY"
    else:
        verdict = "NO_GO_UNDERCAPITALIZED"

    dca_passing = sorted(
        pt.initial_capital_usdt for pt in sweep_dca100 if pt.passes_viability
    )
    nodca_passing = sorted(
        pt.initial_capital_usdt for pt in sweep_nodca if pt.passes_viability
    )

    criteria: dict[str, object] = {
        "s1_passes": s1_passes,
        "s1_checks": s1_checks,
        "s3_passes": s3_passes,
        "s3_checks": s3_checks,
        "s3_beats_s1": s3_beats_s1,
        "s3_beats_s1_sharpe": s3.twr_sharpe > s1.twr_sharpe,
        "s3_beats_s1_pnl": s3.net_pnl_usdt > s1.net_pnl_usdt,
        "min_viable_capital_dca100_usdt": dca_passing[0] if dca_passing else None,
        "min_viable_capital_nodca_usdt": nodca_passing[0] if nodca_passing else None,
        "thresholds": {
            "min_twr_sharpe": _MIN_VIABLE_TWR_SHARPE,
            "max_twr_max_drawdown": _MAX_VIABLE_TWR_MAXDD,
            "min_sharpe_retention_vs_s0": _MIN_SHARPE_RETENTION_RATIO,
            "s0_twr_sharpe": s0.twr_sharpe,
            "s0_70pct_sharpe_gate": _MIN_SHARPE_RETENTION_RATIO * s0.twr_sharpe,
            "b1_net_pnl_usdt": b1.net_pnl_usdt,
        },
    }
    return verdict, criteria


def compute_annual_dca_breakdown(
    aligned_bars: dict[str, list[CandleBar]],
    config: EngineConfig,
    scenario_outputs: Sequence[ScenarioSimulationOutput],
) -> tuple[AnnualDcaBreakdownRow, ...]:
    """Compute per-calendar-year TWR metrics and telescoping USDT PnL across OOS bars."""
    ref_bars = aligned_bars[config.symbols[0]]
    num_bars = len(ref_bars)
    expected_oos_bars = num_bars - config.wf_warmup_bars
    for out in scenario_outputs:
        if len(out.twr_returns) != expected_oos_bars:
            raise RiskGateViolationError(
                f"Scenario {out.metrics.scenario_id!r} OOS length ({len(out.twr_returns)}) "
                f"mismatches expected ({expected_oos_bars})."
            )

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

    rows: list[AnnualDcaBreakdownRow] = []
    for yr_idx, (year, first_t, last_t) in enumerate(year_ranges):
        idx_start = first_t - config.wf_warmup_bars
        idx_end = last_t - config.wf_warmup_bars + 1
        n_year_bars = idx_end - idx_start

        per_scen: dict[str, dict[str, float]] = {}
        for out in scenario_outputs:
            sid = out.metrics.scenario_id
            ret_slice = out.twr_returns[idx_start:idx_end]
            twr_ret, _cagr, twr_sr, _so, twr_dd, _vol, _cal, _nav = compute_twr_metrics(
                ret_slice,
                config.bars_per_year,
            )
            start_eq = (
                out.metrics.initial_capital_usdt
                if yr_idx == 0
                else out.bar_equities[idx_start - 1]
            )
            end_eq = out.bar_equities[idx_end - 1]
            deps_in_year = sum(out.bar_deposits[idx_start:idx_end])
            contributed_in_year = (
                out.metrics.initial_capital_usdt + deps_in_year
                if yr_idx == 0
                else deps_in_year
            )
            pnl_in_year = (
                (end_eq - contributed_in_year)
                if yr_idx == 0
                else (end_eq - start_eq - deps_in_year)
            )
            per_scen[sid] = {
                "twr_return": twr_ret,
                "twr_sharpe": twr_sr,
                "twr_max_drawdown": twr_dd,
                "contributed_usdt": contributed_in_year,
                "end_equity_usdt": end_eq,
                "pnl_usdt": pnl_in_year,
            }

        rows.append(
            AnnualDcaBreakdownRow(
                year=year,
                bars=n_year_bars,
                start_utc=_format_utc(ref_bars[first_t].open_time_ms),
                end_utc=_format_utc(ref_bars[last_t].close_time_ms),
                scenarios=per_scen,
            )
        )
    return tuple(rows)


def run_phase13_discrete_audit(
    *,
    aligned_times: list[int],
    aligned_bars: dict[str, list[CandleBar]],
    aligned_funding: dict[str, list[list[FundingRateRecord]]],
    funding_intervals: dict[str, int],
    base_config: EngineConfig | None = None,
    specs: dict[str, InstrumentSpec] | None = None,
    cache_db: Path | str = _DEFAULT_CACHE_DB,
    initial_capital_usdt: float = _DEFAULT_INITIAL_CAPITAL_USDT,
    monthly_dca_usdt: float = _DEFAULT_MONTHLY_DCA_USDT,
    capital_sweep_grid: tuple[float, ...] = _CAPITAL_SWEEP_GRID,
) -> Phase13AuditReport:
    """Execute complete Phase 1.3 6-scenario audit + capital sweep on 5Y OOS data."""
    _validate_positive_finite("initial_capital_usdt", initial_capital_usdt)
    _validate_positive_finite("monthly_dca_usdt", monthly_dca_usdt, allow_zero=True)
    if not capital_sweep_grid:
        raise RiskGateViolationError("capital_sweep_grid must be non-empty.")
    for cap in capital_sweep_grid:
        _validate_positive_finite("capital_sweep_grid item", cap)

    config_3p = base_config if base_config is not None else EngineConfig()
    if set(_TWO_PAIR_SYMBOLS).issubset(set(config_3p.symbols)):
        symbols_2p: tuple[str, ...] = _TWO_PAIR_SYMBOLS
    elif len(config_3p.symbols) >= 2:
        symbols_2p = config_3p.symbols[1:]
    else:
        raise RiskGateViolationError("At least 2 symbols required for 2-pair ablation S3.")

    coverage = audit_data_coverage(aligned_times, aligned_bars, aligned_funding, config_3p)
    cache_path = Path(cache_db) if isinstance(cache_db, str) else cache_db
    resolved_specs = (
        dict(specs)
        if specs is not None
        else load_specs_for_symbols(cache_path, config_3p.symbols)
    )

    precomputed_3p = precompute_ablation_inputs(
        aligned_bars=aligned_bars,
        aligned_funding=aligned_funding,
        funding_intervals=funding_intervals,
        config=config_3p,
    )

    config_2p = replace(config_3p, symbols=symbols_2p)
    bars_2p = {sym: aligned_bars[sym] for sym in symbols_2p}
    funding_2p = {sym: aligned_funding[sym] for sym in symbols_2p}
    intervals_2p = {
        sym: funding_intervals.get(sym, config_2p.default_funding_interval_minutes)
        for sym in symbols_2p
    }
    specs_2p = {sym: resolved_specs[sym] for sym in symbols_2p}
    precomputed_2p = precompute_ablation_inputs(
        aligned_bars=bars_2p,
        aligned_funding=funding_2p,
        funding_intervals=intervals_2p,
        config=config_2p,
    )

    s0_out = simulate_continuous_control(
        aligned_bars=aligned_bars,
        aligned_funding=aligned_funding,
        config=config_3p,
        precomputed=precomputed_3p,
        initial_capital_usdt=initial_capital_usdt,
        monthly_dca_usdt=monthly_dca_usdt,
    )
    s1_out = simulate_discrete_engine(
        scenario_id="S1_2000_DCA100_3PAIRS",
        description="Discrete Bybit lots ($2,000 + $100/mo DCA, BTC/ETH/SOL)",
        aligned_bars=aligned_bars,
        aligned_funding=aligned_funding,
        config=config_3p,
        precomputed=precomputed_3p,
        specs=resolved_specs,
        initial_capital_usdt=initial_capital_usdt,
        monthly_dca_usdt=monthly_dca_usdt,
    )
    s2_out = simulate_discrete_engine(
        scenario_id="S2_2000_NODCA_3PAIRS",
        description="Discrete Bybit lots ($2,000 + $0/mo, BTC/ETH/SOL worst-case)",
        aligned_bars=aligned_bars,
        aligned_funding=aligned_funding,
        config=config_3p,
        precomputed=precomputed_3p,
        specs=resolved_specs,
        initial_capital_usdt=initial_capital_usdt,
        monthly_dca_usdt=0.0,
    )
    s3_out = simulate_discrete_engine(
        scenario_id="S3_2000_DCA100_ETH_SOL",
        description="Discrete Bybit lots ($2,000 + $100/mo DCA, ETH/SOL only)",
        aligned_bars=bars_2p,
        aligned_funding=funding_2p,
        config=config_2p,
        precomputed=precomputed_2p,
        specs=specs_2p,
        initial_capital_usdt=initial_capital_usdt,
        monthly_dca_usdt=monthly_dca_usdt,
    )
    b1_out = simulate_risk_free_baseline(
        aligned_bars=aligned_bars,
        config=config_3p,
        initial_capital_usdt=initial_capital_usdt,
        monthly_dca_usdt=monthly_dca_usdt,
    )
    b2_out = simulate_spot_dca_ew_baseline(
        aligned_bars=aligned_bars,
        config=config_3p,
        initial_capital_usdt=initial_capital_usdt,
        monthly_dca_usdt=monthly_dca_usdt,
    )

    sweep_dca: list[CapitalSweepPoint] = []
    sweep_nodca: list[CapitalSweepPoint] = []
    for cap in capital_sweep_grid:
        cap_f = float(cap)
        if math.isclose(cap_f, initial_capital_usdt, rel_tol=1e-12, abs_tol=1e-12):
            m_dca = s1_out.metrics
            b1_dca_pnl = b1_out.metrics.net_pnl_usdt
        else:
            m_dca = simulate_discrete_engine(
                scenario_id=f"SWEEP_{int(cap_f)}_DCA100_3PAIRS",
                description=f"Sweep discrete 3-pair (${cap_f:,.0f} + ${monthly_dca_usdt:,.0f}/mo)",
                aligned_bars=aligned_bars,
                aligned_funding=aligned_funding,
                config=config_3p,
                precomputed=precomputed_3p,
                specs=resolved_specs,
                initial_capital_usdt=cap_f,
                monthly_dca_usdt=monthly_dca_usdt,
            ).metrics
            b1_dca_pnl = simulate_risk_free_baseline(
                aligned_bars=aligned_bars,
                config=config_3p,
                initial_capital_usdt=cap_f,
                monthly_dca_usdt=monthly_dca_usdt,
            ).metrics.net_pnl_usdt

        b1_dca_ref = replace(b1_out.metrics, net_pnl_usdt=b1_dca_pnl)
        pass_dca, checks_dca = _check_viability(m_dca, s0_out.metrics, b1_dca_ref)
        sweep_dca.append(
            CapitalSweepPoint(
                initial_capital_usdt=cap_f,
                monthly_dca_usdt=float(monthly_dca_usdt),
                metrics=m_dca,
                b1_net_pnl_usdt=b1_dca_pnl,
                passes_viability=pass_dca,
                checks=checks_dca,
            )
        )

        if math.isclose(cap_f, initial_capital_usdt, rel_tol=1e-12, abs_tol=1e-12):
            m_nodca = s2_out.metrics
        else:
            m_nodca = simulate_discrete_engine(
                scenario_id=f"SWEEP_{int(cap_f)}_NODCA_3PAIRS",
                description=f"Sweep discrete 3-pair (${cap_f:,.0f} + $0/mo)",
                aligned_bars=aligned_bars,
                aligned_funding=aligned_funding,
                config=config_3p,
                precomputed=precomputed_3p,
                specs=resolved_specs,
                initial_capital_usdt=cap_f,
                monthly_dca_usdt=0.0,
            ).metrics
        b1_nodca_pnl = simulate_risk_free_baseline(
            aligned_bars=aligned_bars,
            config=config_3p,
            initial_capital_usdt=cap_f,
            monthly_dca_usdt=0.0,
        ).metrics.net_pnl_usdt
        b1_nodca_ref = replace(b1_out.metrics, net_pnl_usdt=b1_nodca_pnl)
        pass_nodca, checks_nodca = _check_viability(m_nodca, s0_out.metrics, b1_nodca_ref)
        sweep_nodca.append(
            CapitalSweepPoint(
                initial_capital_usdt=cap_f,
                monthly_dca_usdt=0.0,
                metrics=m_nodca,
                b1_net_pnl_usdt=b1_nodca_pnl,
                passes_viability=pass_nodca,
                checks=checks_nodca,
            )
        )

    verdict, verdict_criteria = evaluate_phase13_verdict(
        s0=s0_out.metrics,
        s1=s1_out.metrics,
        s3=s3_out.metrics,
        b1=b1_out.metrics,
        sweep_dca100=sweep_dca,
        sweep_nodca=sweep_nodca,
    )

    primary_outputs = (s0_out, s1_out, s2_out, s3_out, b1_out, b2_out)
    annual_breakdown = compute_annual_dca_breakdown(
        aligned_bars=aligned_bars,
        config=config_3p,
        scenario_outputs=primary_outputs,
    )

    specs_summary: dict[str, dict[str, str | int]] = {
        sym: {
            "tick_size": format(spec.tick_size, "f"),
            "qty_step": format(spec.qty_step, "f"),
            "min_order_qty": format(spec.min_order_qty, "f"),
            "max_order_qty": format(spec.max_order_qty, "f"),
            "min_notional_value": format(spec.min_notional_value, "f"),
            "funding_interval_minutes": spec.funding_interval_minutes,
        }
        for sym, spec in resolved_specs.items()
    }

    return Phase13AuditReport(
        cache_db=str(cache_db),
        symbols_3p=config_3p.symbols,
        symbols_2p=symbols_2p,
        interval=config_3p.interval,
        wf_warmup_bars=config_3p.wf_warmup_bars,
        coverage=coverage,
        instrument_specs=specs_summary,
        scenarios=tuple(out.metrics for out in primary_outputs),
        capital_sweep_dca100_3pairs=tuple(sweep_dca),
        capital_sweep_nodca_3pairs=tuple(sweep_nodca),
        annual_breakdown=annual_breakdown,
        verdict=verdict,
        verdict_criteria=verdict_criteria,
    )


def _metrics_to_dict(m: ScenarioAuditMetrics) -> dict[str, object]:
    return {
        "scenario_id": m.scenario_id,
        "description": m.description,
        "symbols": list(m.symbols),
        "discrete": m.discrete,
        "initial_capital_usdt": m.initial_capital_usdt,
        "monthly_dca_usdt": m.monthly_dca_usdt,
        "oos_bars": m.oos_bars,
        "oos_years": m.oos_years,
        "num_dca_deposits": m.num_dca_deposits,
        "twr_total_return": m.twr_total_return,
        "twr_cagr": m.twr_cagr,
        "twr_sharpe": m.twr_sharpe,
        "twr_sortino": m.twr_sortino,
        "twr_max_drawdown": m.twr_max_drawdown,
        "twr_ann_vol": m.twr_ann_vol,
        "twr_calmar": m.twr_calmar,
        "final_nav": m.final_nav,
        "mwr_xirr": m.mwr_xirr,
        "total_contributed_usdt": m.total_contributed_usdt,
        "final_equity_usdt": m.final_equity_usdt,
        "net_pnl_usdt": m.net_pnl_usdt,
        "total_fees_usdt": m.total_fees_usdt,
        "total_funding_usdt": m.total_funding_usdt,
        "orders_executed": m.orders_executed,
        "rebalance_orders_executed": m.rebalance_orders_executed,
        "hard_stop_count": m.hard_stop_count,
        "skipped_below_min_count": m.skipped_below_min_count,
        "skipped_below_min_rate": m.skipped_below_min_rate,
        "ntz_hold_pct": m.ntz_hold_pct,
        "friction_blocked_count": m.friction_blocked_count,
        "orders_executed_by_symbol": dict(m.orders_executed_by_symbol),
        "skipped_below_min_by_symbol": dict(m.skipped_below_min_by_symbol),
        "skipped_below_min_rate_by_symbol": dict(m.skipped_below_min_rate_by_symbol),
        "mean_gross_leverage": m.mean_gross_leverage,
    }


def _sweep_point_to_dict(pt: CapitalSweepPoint) -> dict[str, object]:
    return {
        "initial_capital_usdt": pt.initial_capital_usdt,
        "monthly_dca_usdt": pt.monthly_dca_usdt,
        "b1_net_pnl_usdt": pt.b1_net_pnl_usdt,
        "passes_viability": pt.passes_viability,
        "checks": dict(pt.checks),
        "metrics": _metrics_to_dict(pt.metrics),
    }


def serialize_phase13_report(report: Phase13AuditReport) -> dict[str, object]:
    """Serialize Phase13AuditReport into a compact JSON-compatible dictionary."""
    cov = report.coverage
    return {
        "cache_db": report.cache_db,
        "symbols_3p": list(report.symbols_3p),
        "symbols_2p": list(report.symbols_2p),
        "interval": report.interval,
        "wf_warmup_bars": report.wf_warmup_bars,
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
        "instrument_specs": report.instrument_specs,
        "scenarios": [_metrics_to_dict(m) for m in report.scenarios],
        "capital_sweep_dca100_3pairs": [
            _sweep_point_to_dict(pt) for pt in report.capital_sweep_dca100_3pairs
        ],
        "capital_sweep_nodca_3pairs": [
            _sweep_point_to_dict(pt) for pt in report.capital_sweep_nodca_3pairs
        ],
        "annual_breakdown": [
            {
                "year": row.year,
                "bars": row.bars,
                "start_utc": row.start_utc,
                "end_utc": row.end_utc,
                "scenarios": row.scenarios,
            }
            for row in report.annual_breakdown
        ],
        "verdict": report.verdict,
        "verdict_criteria": report.verdict_criteria,
    }


def write_phase13_report_json(
    report: Phase13AuditReport,
    output_path: Path = _DEFAULT_OUTPUT_JSON,
) -> None:
    """Persist serialized Phase 1.3 report using UTF-8 without BOM and LF-only endings."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = serialize_phase13_report(report)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
