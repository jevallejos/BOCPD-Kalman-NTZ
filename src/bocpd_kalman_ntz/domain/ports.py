"""Hexagonal boundary ports (Protocols) separating domain from infrastructure."""

from typing import Protocol

from bocpd_kalman_ntz.domain.types import (
    AccountBalance,
    CandleBar,
    EngineSnapshot,
    FundingRateRecord,
    InstrumentSpec,
    OrderIntent,
    OrderResult,
    PositionSnapshot,
)


class MarketDataPort(Protocol):
    """Port for retrieving closed historical/live market data and contract specs."""

    def get_server_time_ms(self) -> int:
        """Fetch authoritative exchange server UTC timestamp in milliseconds."""
        ...

    def get_closed_klines(
        self,
        symbol: str,
        interval: str,
        start_ms: int,
        end_ms: int,
        now_ms: int | None = None,
    ) -> list[CandleBar]:
        """Return strictly closed klines sorted ascending by open_time_ms."""
        ...

    def get_funding_history(
        self,
        symbol: str,
        start_ms: int,
        end_ms: int,
    ) -> list[FundingRateRecord]:
        """Return settled historical funding rates sorted ascending by funding_time_ms."""
        ...

    def get_instrument_spec(self, symbol: str) -> InstrumentSpec:
        """Fetch contract tickSize, qtyStep, minOrderQty, minNotionalValue, and funding interval."""
        ...


class ExecutionPort(Protocol):
    """Port for reconciling account/positions and submitting demo orders."""

    def get_wallet_balance(self, coin: str = "USDT") -> AccountBalance:
        """Reconcile account equity and available USDT margin."""
        ...

    def get_positions(self, symbols: tuple[str, ...]) -> dict[str, PositionSnapshot]:
        """Reconcile open linear perpetual positions keyed by symbol."""
        ...

    def quantize_order_intent(
        self,
        intent: OrderIntent,
        spec: InstrumentSpec,
    ) -> OrderIntent | None:
        """Round qty/stopLoss to exchange step sizes; return None if below minimum thresholds."""
        ...

    def submit_order(
        self,
        intent: OrderIntent,
        dry_run: bool = True,
    ) -> OrderResult:
        """Submit order with server-side catastrophe stopLoss (or simulate when dry_run=True)."""
        ...


class StateStorePort(Protocol):
    """Port for atomic state snapshots and append-only forensic ledger events."""

    def save_snapshot(self, snapshot: EngineSnapshot) -> None:
        """Atomically persist full engine snapshot with integrity checksum."""
        ...

    def load_latest_snapshot(self) -> EngineSnapshot | None:
        """Load and verify latest persisted engine snapshot, or None if uninitialized."""
        ...

    def append_forensic_event(self, event: dict[str, object]) -> None:
        """Append a JSON forensic event record to durable storage."""
        ...
