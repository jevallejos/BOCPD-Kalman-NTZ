"""Explicit domain exception hierarchy for BOCPD-Kalman-NTZ."""


class BocpdKalmanNtzError(Exception):
    """Base exception for all BOCPD-Kalman-NTZ domain and protocol errors."""


class NumericalInstabilityError(BocpdKalmanNtzError):
    """Raised on NaN, Inf, non-positive prices/variances, PSD loss, or probability drift."""


class ExchangeProtocolError(BocpdKalmanNtzError):
    """Raised when the exchange HTTP or V5 API contract fails or returns an error."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        ret_code: int | None = None,
        endpoint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.ret_code = ret_code
        self.endpoint = endpoint


class StateCorruptionError(BocpdKalmanNtzError):
    """Raised when persisted state fails checksum, schema, or invariant verification."""


class RiskGateViolationError(BocpdKalmanNtzError):
    """Raised when risk limits, leverage bounds, or demo-execution guards are violated."""
