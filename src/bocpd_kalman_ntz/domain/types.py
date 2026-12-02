"""Pure stdlib immutable domain data structures for BOCPD-Kalman-NTZ."""

from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum

from bocpd_kalman_ntz.domain.errors import RiskGateViolationError


class OrderSide(StrEnum):
    """Bybit V5 directional order side."""

    BUY = "Buy"
    SELL = "Sell"


class RebalanceAction(StrEnum):
    """Categorical action emitted by the cubic No-Trade Zone and risk engine."""

    HOLD_NTZ = "HOLD_NTZ"
    BLOCKED_FRICTION_GATE = "BLOCKED_FRICTION_GATE"
    REBALANCE = "REBALANCE"
    RISK_CLAMP = "RISK_CLAMP"
    HARD_STOP = "HARD_STOP"


@dataclass(frozen=True, slots=True)
class CandleBar:
    """Closed 4H OHLCV perpetual bar strictly validated for causality."""

    symbol: str
    open_time_ms: int
    close_time_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    turnover: float


@dataclass(frozen=True, slots=True)
class FundingRateRecord:
    """Settled perpetual funding rate record."""

    symbol: str
    funding_time_ms: int
    funding_rate: float


@dataclass(frozen=True, slots=True)
class InstrumentSpec:
    """Exchange-published linear perpetual contract quantization rules."""

    symbol: str
    tick_size: Decimal
    qty_step: Decimal
    min_order_qty: Decimal
    max_order_qty: Decimal
    min_notional_value: Decimal
    funding_interval_minutes: int


@dataclass(frozen=True, slots=True)
class VolatilityState:
    """Persistent state for causal winsorized EWMA volatility."""

    sigma: float
    last_close: float | None
    step_count: int


@dataclass(frozen=True, slots=True)
class VolatilityStep:
    """Single causal volatility update output."""

    state: VolatilityState
    sigma_prev: float
    sigma_curr: float
    log_return: float
    winsorized_return: float
    z_score: float


@dataclass(frozen=True, slots=True)
class BocpdState:
    """Persistent conjugate Normal-Inverse-Gamma run-length posterior state."""

    log_run_probs: tuple[float, ...]
    run_probs: tuple[float, ...]
    mu: tuple[float, ...]
    kappa: tuple[float, ...]
    alpha: tuple[float, ...]
    beta: tuple[float, ...]
    p_cp: float
    step_count: int


@dataclass(frozen=True, slots=True)
class KalmanState:
    """Persistent 2D local-trend Kalman filter state on log-price."""

    x_hat: float
    v_hat: float
    cov: tuple[tuple[float, float], tuple[float, float]]
    step_count: int

    @property
    def p11(self) -> float:
        """Level posterior variance."""
        return self.cov[0][0]

    @property
    def p12(self) -> float:
        """Level-slope posterior covariance."""
        return self.cov[0][1]

    @property
    def p21(self) -> float:
        """Slope-level posterior covariance."""
        return self.cov[1][0]

    @property
    def p22(self) -> float:
        """Slope posterior variance."""
        return self.cov[1][1]


@dataclass(frozen=True, slots=True)
class AssetSignal:
    """Per-asset causal inference snapshot at bar close t."""

    symbol: str
    close_time_ms: int
    close_price: float
    log_return: float
    z_score: float
    sigma_prev: float
    sigma_curr: float
    sigma_ann: float
    p_cp: float
    x_hat: float
    v_hat: float
    p22: float
    funding_bar: float
    mu_net: float
    t_stat: float
    psi: float


@dataclass(frozen=True, slots=True)
class PortfolioDecision:
    """Multi-asset portfolio decision after volatility targeting, NTZ, and risk gates."""

    close_time_ms: int
    signals: dict[str, AssetSignal]
    target_weights: dict[str, float]
    prev_weights: dict[str, float]
    final_weights: dict[str, float]
    ntz_deltas: dict[str, float]
    actions: dict[str, RebalanceAction]
    hard_stop_prices: dict[str, float | None]
    portfolio_ann_vol: float
    gross_leverage: float


@dataclass(frozen=True, slots=True)
class OrderIntent:
    """Order submission intent with mandatory catastrophe stop-loss and zero take-profit."""

    symbol: str
    side: OrderSide
    qty: Decimal
    reference_price: Decimal
    stop_loss_price: Decimal | None
    reduce_only: bool
    reason: str


@dataclass(frozen=True, slots=True)
class OrderResult:
    """Execution outcome returned by the Bybit V5 execution adapter."""

    symbol: str
    order_id: str | None
    side: OrderSide
    qty: Decimal
    stop_loss_price: Decimal | None
    dry_run: bool
    status: str
    raw_response: dict[str, object]


@dataclass(frozen=True, slots=True)
class TradingStopSyncResult:
    """Outcome of a Bybit V5 position trading-stop synchronization call."""

    symbol: str
    side: OrderSide
    prev_stop_loss: Decimal | None
    target_stop_loss: Decimal
    rel_diff: float | None
    status: str
    dry_run: bool
    raw_response: dict[str, object]


@dataclass(frozen=True, slots=True)
class PositionSnapshot:
    """Reconciled live or demo perpetual position snapshot."""

    symbol: str
    side: str
    size: Decimal
    entry_price: Decimal
    mark_price: Decimal | None = None
    stop_loss: Decimal | None = None
    unrealized_pnl: Decimal = Decimal("0")
    stop_loss_price: Decimal | None = None
    leverage: Decimal | None = None
    position_idx: int = 0

    def __post_init__(self) -> None:
        if self.stop_loss is None and self.stop_loss_price is not None:
            object.__setattr__(self, "stop_loss", self.stop_loss_price)
        elif self.stop_loss_price is None and self.stop_loss is not None:
            object.__setattr__(self, "stop_loss_price", self.stop_loss)
        elif (
            self.stop_loss is not None
            and self.stop_loss_price is not None
            and self.stop_loss != self.stop_loss_price
        ):
            raise RiskGateViolationError(
                f"Conflicting stop_loss ({self.stop_loss}) and "
                f"stop_loss_price ({self.stop_loss_price}) for {self.symbol!r}."
            )


@dataclass(frozen=True, slots=True)
class AccountBalance:
    """Reconciled Unified Trading Account balance snapshot."""

    coin: str
    equity: Decimal
    wallet_balance: Decimal
    available_balance: Decimal


@dataclass(frozen=True, slots=True)
class CovarianceState:
    """Causal EWMA multi-asset per-bar return covariance state."""

    symbols: tuple[str, ...]
    matrix: tuple[tuple[float, ...], ...]
    step_count: int


@dataclass(frozen=True, slots=True)
class BaselineAssetState:
    """Causal state for Baseline Shadow (Donchian 20/10 + Dual-EMA 12/48)."""

    symbol: str
    prior_highs: tuple[float, ...]
    prior_lows: tuple[float, ...]
    ema_fast: float
    ema_slow: float
    donchian_pos: float
    step_count: int


@dataclass(frozen=True, slots=True)
class EngineSnapshot:
    """Complete atomic checkpoint of the engine and baseline shadow state."""

    timestamp_ms: int
    volatility_states: dict[str, VolatilityState]
    bocpd_states: dict[str, BocpdState]
    kalman_states: dict[str, KalmanState]
    covariance_state: CovarianceState
    funding_ewmas: dict[str, float]
    current_weights: dict[str, float]
    target_weights: dict[str, float]
    sigma_w_sq: dict[str, float]
    baseline_states: dict[str, BaselineAssetState]
    baseline_weights: dict[str, float]
