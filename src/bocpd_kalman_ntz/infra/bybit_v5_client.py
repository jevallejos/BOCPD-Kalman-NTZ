"""Bybit V5 market data and demo-only execution adapter."""

import hashlib
import hmac
import json
import math
import time
from collections.abc import Callable
from decimal import ROUND_DOWN, ROUND_UP, Decimal, InvalidOperation
from typing import cast
from urllib.parse import urlencode

import httpx

from bocpd_kalman_ntz.domain.config import EngineConfig
from bocpd_kalman_ntz.domain.errors import (
    ExchangeProtocolError,
    NumericalInstabilityError,
    RiskGateViolationError,
)
from bocpd_kalman_ntz.domain.types import (
    AccountBalance,
    CandleBar,
    FundingRateRecord,
    InstrumentSpec,
    OrderIntent,
    OrderResult,
    OrderSide,
    PositionSnapshot,
    TradingStopSyncResult,
)

_BYBIT_KLINE_LIMIT = 1000
_BYBIT_FUNDING_LIMIT = 200
_BYBIT_POSITION_LIMIT = 200
_MS_PER_SECOND = 1000
_NS_PER_MS = 1_000_000
_MINUTES_PER_DAY = 1440
_MS_PER_MINUTE = 60_000
_OK_RET_CODES: frozenset[int] = frozenset({0})
_BYBIT_RETCODE_NOT_MODIFIED = 34040
_BYBIT_RETCODE_RATE_LIMIT = 10006
_HTTP_TOO_MANY_REQUESTS = 429
_HTTP_SERVER_ERROR_MIN = 500
_HTTP_SERVER_ERROR_MAX = 600
_TRADING_STOP_ALLOWED_RET_CODES: frozenset[int] = frozenset({0, _BYBIT_RETCODE_NOT_MODIFIED})


def sign_bybit_v5_request(
    api_key: str,
    api_secret: str,
    timestamp_ms: int,
    recv_window_ms: int,
    payload: str,
) -> dict[str, str]:
    """Build Bybit V5 HMAC-SHA256 authentication headers for GET query or POST JSON."""
    if not api_key or not api_secret:
        raise ExchangeProtocolError(
            "api_key and api_secret must be non-empty for Bybit V5 request signing."
        )
    prehash = f"{timestamp_ms}{api_key}{recv_window_ms}{payload}"
    signature = hmac.new(
        api_secret.encode("utf-8"),
        prehash.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return {
        "X-BAPI-API-KEY": api_key,
        "X-BAPI-TIMESTAMP": str(timestamp_ms),
        "X-BAPI-SIGN": signature,
        "X-BAPI-RECV-WINDOW": str(recv_window_ms),
        "X-BAPI-SIGN-TYPE": "2",
        "Content-Type": "application/json",
    }


def quantize_decimal(value: Decimal, step: Decimal, rounding: str) -> Decimal:
    """Quantize a finite Decimal value to exact multiples of step using explicit rounding."""
    if not value.is_finite():
        raise NumericalInstabilityError(f"Decimal value must be finite, got {value!r}.")
    if not step.is_finite() or step <= Decimal("0"):
        raise NumericalInstabilityError(
            f"Quantization step must be finite and > 0, got {step!r}."
        )
    try:
        norm_step = step.normalize()
        step_exp = norm_step.as_tuple().exponent
        if isinstance(step_exp, int) and step_exp > 0:
            norm_step = norm_step.quantize(Decimal("1"))

        if value >= Decimal("0") and rounding in (ROUND_DOWN, ROUND_UP):
            units = value // norm_step
            rem = value - units * norm_step
            if rounding == ROUND_UP and rem > Decimal("0"):
                units += Decimal("1")
            quantized = units * norm_step
        else:
            units = (value / norm_step).to_integral_value(rounding=rounding)
            quantized = units * norm_step

        res_exp = quantized.as_tuple().exponent
        if isinstance(res_exp, int) and res_exp > 0:
            quantized = quantized.quantize(Decimal("1"))
    except InvalidOperation as exc:
        raise NumericalInstabilityError(
            f"Failed to quantize {value!r} by step {step!r} with rounding {rounding!r}."
        ) from exc
    if not quantized.is_finite():
        raise NumericalInstabilityError(f"Quantized value is non-finite: {quantized!r}.")
    return quantized


def effective_min_notional_usdt(spec: InstrumentSpec, price: Decimal | float) -> Decimal:
    """Return exact Decimal effective minimum notional max(minNotionalValue, qtyStep * price)."""
    if isinstance(price, bool):
        raise NumericalInstabilityError(f"price must be Decimal or float, got {price!r}.")
    if isinstance(price, Decimal):
        price_dec = price
    else:
        try:
            price_dec = Decimal(str(price))
        except InvalidOperation as exc:
            raise NumericalInstabilityError(
                f"Invalid price for effective min notional: {price!r}."
            ) from exc

    if not price_dec.is_finite() or price_dec <= Decimal("0"):
        raise NumericalInstabilityError(f"price must be finite and > 0, got {price_dec!r}.")
    if not spec.qty_step.is_finite() or spec.qty_step <= Decimal("0"):
        raise NumericalInstabilityError(
            f"spec.qty_step must be finite and > 0, got {spec.qty_step!r}."
        )
    if not spec.min_notional_value.is_finite() or spec.min_notional_value < Decimal("0"):
        raise NumericalInstabilityError(
            f"spec.min_notional_value must be finite and >= 0, got {spec.min_notional_value!r}."
        )

    return max(spec.min_notional_value, spec.qty_step * price_dec)


def _parse_decimal(raw: object, field_name: str, endpoint: str) -> Decimal:
    if raw is None or isinstance(raw, bool):
        raise ExchangeProtocolError(
            f"Missing or invalid Decimal field '{field_name}' on {endpoint}: {raw!r}.",
            endpoint=endpoint,
        )
    text = str(raw).strip()
    if not text:
        raise ExchangeProtocolError(
            f"Empty Decimal field '{field_name}' on {endpoint}.",
            endpoint=endpoint,
        )
    try:
        dec = Decimal(text)
    except InvalidOperation as exc:
        raise ExchangeProtocolError(
            f"Malformed Decimal field '{field_name}' on {endpoint}: {raw!r}.",
            endpoint=endpoint,
        ) from exc
    if not dec.is_finite():
        raise NumericalInstabilityError(
            f"Non-finite Decimal field '{field_name}' on {endpoint}: {raw!r}."
        )
    return dec


def _parse_optional_positive_decimal(
    raw: object,
    field_name: str,
    endpoint: str,
) -> Decimal | None:
    if raw is None or raw == "":
        return None
    parsed = _parse_decimal(raw, field_name, endpoint)
    if parsed <= Decimal("0"):
        return None
    return parsed


def _quantize_stop_loss(
    stop_loss_price: Decimal,
    side: OrderSide,
    tick_size: Decimal,
    label: str,
) -> Decimal:
    if not stop_loss_price.is_finite() or stop_loss_price <= Decimal("0"):
        raise NumericalInstabilityError(
            f"{label} must be finite and > 0, got {stop_loss_price!r}."
        )
    sl_rounding = ROUND_DOWN if side == OrderSide.BUY else ROUND_UP
    q_sl = quantize_decimal(stop_loss_price, tick_size, sl_rounding)
    if q_sl <= Decimal("0"):
        raise NumericalInstabilityError(
            f"Quantized {label} must remain > 0, got {q_sl!r}."
        )
    return q_sl


def _parse_int(raw: object, field_name: str, endpoint: str) -> int:
    if raw is None or isinstance(raw, bool):
        raise ExchangeProtocolError(
            f"Missing or invalid int field '{field_name}' on {endpoint}: {raw!r}.",
            endpoint=endpoint,
        )
    try:
        return int(str(raw).strip())
    except ValueError as exc:
        raise ExchangeProtocolError(
            f"Malformed int field '{field_name}' on {endpoint}: {raw!r}.",
            endpoint=endpoint,
        ) from exc


def _parse_float(raw: object, field_name: str, endpoint: str) -> float:
    if raw is None or isinstance(raw, bool):
        raise ExchangeProtocolError(
            f"Missing or invalid float field '{field_name}' on {endpoint}: {raw!r}.",
            endpoint=endpoint,
        )
    try:
        val = float(str(raw).strip())
    except ValueError as exc:
        raise ExchangeProtocolError(
            f"Malformed float field '{field_name}' on {endpoint}: {raw!r}.",
            endpoint=endpoint,
        ) from exc
    if not math.isfinite(val):
        raise NumericalInstabilityError(
            f"Non-finite float field '{field_name}' on {endpoint}: {raw!r}."
        )
    return val


def _interval_to_ms(interval: str, config: EngineConfig) -> int:
    if interval == config.interval:
        return config.interval_ms
    if interval.isdigit() and int(interval) > 0:
        return int(interval) * _MS_PER_MINUTE
    if interval == "D":
        return _MINUTES_PER_DAY * _MS_PER_MINUTE
    raise ExchangeProtocolError(
        f"Unsupported Bybit kline interval {interval!r}.",
        endpoint="/v5/market/kline",
    )


def _as_dict(raw: object, context: str, endpoint: str) -> dict[str, object]:
    if not isinstance(raw, dict):
        raise ExchangeProtocolError(
            f"Expected JSON object for {context} on {endpoint}.",
            endpoint=endpoint,
        )
    return cast(dict[str, object], raw)


def _as_list(raw: object, context: str, endpoint: str) -> list[object]:
    if not isinstance(raw, list):
        raise ExchangeProtocolError(
            f"Expected JSON list for {context} on {endpoint}.",
            endpoint=endpoint,
        )
    return cast(list[object], raw)


class BybitV5Client:
    """Bybit V5 market data adapter and strictly demo-gated execution adapter."""

    def __init__(
        self,
        config: EngineConfig,
        api_key: str | None = None,
        api_secret: str | None = None,
        public_transport: httpx.BaseTransport | None = None,
        demo_transport: httpx.BaseTransport | None = None,
        request_pause_seconds: float = 0.0,
        trading_base_url: str | None = None,
        max_get_retries: int = 3,
        retry_base_delay_sec: float = 1.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._config = config
        self._api_key = (api_key or "").strip()
        self._api_secret = (api_secret or "").strip()

        if not math.isfinite(request_pause_seconds) or request_pause_seconds < 0.0:
            raise RiskGateViolationError(
                f"request_pause_seconds must be finite and >= 0, got {request_pause_seconds!r}."
            )
        self._request_pause_seconds = float(request_pause_seconds)

        if isinstance(max_get_retries, bool) or max_get_retries < 0:
            raise RiskGateViolationError(
                f"max_get_retries must be an integer >= 0, got {max_get_retries!r}."
            )
        if (
            isinstance(retry_base_delay_sec, bool)
            or not math.isfinite(retry_base_delay_sec)
            or retry_base_delay_sec < 0.0
        ):
            raise RiskGateViolationError(
                f"retry_base_delay_sec must be finite and >= 0, got {retry_base_delay_sec!r}."
            )
        self._max_get_retries = max_get_retries
        self._retry_base_delay_sec = float(retry_base_delay_sec)
        self._sleep_fn = sleep_fn

        expected_demo_url = config.bybit_demo_url.rstrip("/")
        resolved_trading_url = (
            expected_demo_url if trading_base_url is None else trading_base_url.rstrip("/")
        )
        if resolved_trading_url != expected_demo_url:
            raise RiskGateViolationError(
                f"Execution trading_base_url must be Bybit Demo '{expected_demo_url}', "
                f"got '{resolved_trading_url}'."
            )
        self._trading_base_url = resolved_trading_url
        self._public_base_url = config.bybit_mainnet_url.rstrip("/")

        self._public_client = httpx.Client(
            base_url=self._public_base_url,
            timeout=config.http_timeout_seconds,
            transport=public_transport,
        )
        self._demo_client = httpx.Client(
            base_url=self._trading_base_url,
            timeout=config.http_timeout_seconds,
            transport=demo_transport,
        )

    @property
    def has_credentials(self) -> bool:
        """Whether non-empty Demo API credentials are configured."""
        return bool(self._api_key and self._api_secret)

    def __enter__(self) -> "BybitV5Client":
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def close(self) -> None:
        """Close underlying HTTP client pools."""
        self._public_client.close()
        self._demo_client.close()

    def _ensure_demo_trading_url(self) -> None:
        expected_demo_url = self._config.bybit_demo_url.rstrip("/")
        if self._trading_base_url != expected_demo_url:
            raise RiskGateViolationError(
                f"Refusing execution outside Bybit Demo endpoint '{expected_demo_url}'."
            )

    def _request_json(
        self,
        client: httpx.Client,
        method: str,
        endpoint: str,
        *,
        params: dict[str, str] | None = None,
        body_str: str | None = None,
        signed: bool = False,
        allowed_ret_codes: frozenset[int] = _OK_RET_CODES,
    ) -> dict[str, object]:
        if self._request_pause_seconds > 0.0:
            self._sleep_fn(self._request_pause_seconds)

        method_upper = method.upper()
        is_get = method_upper == "GET"
        max_attempts = 1 + self._max_get_retries if is_get else 1

        query_str = urlencode(sorted(params.items())) if params else ""
        target_path = f"{endpoint}?{query_str}" if query_str else endpoint
        content_bytes = body_str.encode("utf-8") if body_str is not None else None

        if signed and not self.has_credentials:
            raise ExchangeProtocolError(
                "Bybit Demo API credentials are required for signed requests.",
                endpoint=endpoint,
            )

        for attempt in range(max_attempts):
            headers: dict[str, str] = {}
            if signed:
                payload = (body_str or "") if method_upper == "POST" else query_str
                ts_ms = int(time.time() * _MS_PER_SECOND)
                headers = sign_bybit_v5_request(
                    self._api_key,
                    self._api_secret,
                    ts_ms,
                    self._config.bybit_recv_window_ms,
                    payload,
                )

            has_retry_remaining = is_get and attempt < max_attempts - 1
            attempts_done = attempt + 1

            try:
                response = client.request(
                    method_upper,
                    target_path,
                    headers=headers,
                    content=content_bytes,
                )
            except httpx.TransportError as exc:
                if has_retry_remaining:
                    self._sleep_fn(self._retry_base_delay_sec * (2**attempt))
                    continue
                raise ExchangeProtocolError(
                    f"HTTP transport error on {method_upper} {endpoint} "
                    f"after {attempts_done} attempt(s): {exc}",
                    endpoint=endpoint,
                ) from exc
            except httpx.HTTPError as exc:
                raise ExchangeProtocolError(
                    f"HTTP error on {method_upper} {endpoint} "
                    f"after {attempts_done} attempt(s): {exc}",
                    endpoint=endpoint,
                ) from exc

            status_code = response.status_code
            if status_code != httpx.codes.OK:
                is_retryable_status = (
                    status_code == _HTTP_TOO_MANY_REQUESTS
                    or _HTTP_SERVER_ERROR_MIN <= status_code < _HTTP_SERVER_ERROR_MAX
                )
                if has_retry_remaining and is_retryable_status:
                    self._sleep_fn(self._retry_base_delay_sec * (2**attempt))
                    continue
                raise ExchangeProtocolError(
                    f"Non-200 HTTP status {status_code} on {method_upper} {endpoint} "
                    f"after {attempts_done} attempt(s).",
                    status_code=status_code,
                    endpoint=endpoint,
                )

            try:
                raw_json: object = response.json()
            except ValueError as exc:
                raise ExchangeProtocolError(
                    f"Malformed JSON response on {method_upper} {endpoint} "
                    f"after {attempts_done} attempt(s): {exc}",
                    status_code=status_code,
                    endpoint=endpoint,
                ) from exc

            data = _as_dict(raw_json, "response root", endpoint)
            ret_code_raw = data.get("retCode")
            if (
                not isinstance(ret_code_raw, int)
                or isinstance(ret_code_raw, bool)
                or ret_code_raw not in allowed_ret_codes
            ):
                ret_code_val = (
                    ret_code_raw
                    if isinstance(ret_code_raw, int) and not isinstance(ret_code_raw, bool)
                    else None
                )
                if has_retry_remaining and ret_code_val == _BYBIT_RETCODE_RATE_LIMIT:
                    self._sleep_fn(self._retry_base_delay_sec * (2**attempt))
                    continue
                ret_msg = str(data.get("retMsg", ""))
                raise ExchangeProtocolError(
                    f"Bybit V5 error on {endpoint} after {attempts_done} attempt(s): "
                    f"retCode={ret_code_raw}, retMsg={ret_msg}",
                    status_code=status_code,
                    ret_code=ret_code_val,
                    endpoint=endpoint,
                )

            return data

        raise ExchangeProtocolError(
            f"Exhausted {max_attempts} attempt(s) on {method_upper} {endpoint}.",
            endpoint=endpoint,
        )

    def get_server_time_ms(self) -> int:
        """Fetch authoritative exchange server UTC timestamp in milliseconds."""
        endpoint = "/v5/market/time"
        data = self._request_json(self._public_client, "GET", endpoint)
        result = data.get("result")
        if isinstance(result, dict):
            result_dict = cast(dict[str, object], result)
            time_nano = result_dict.get("timeNano")
            if time_nano is not None:
                nano_val = _parse_int(time_nano, "result.timeNano", endpoint)
                if nano_val > 0:
                    return nano_val // _NS_PER_MS
            time_sec = result_dict.get("timeSecond")
            if time_sec is not None:
                sec_val = _parse_int(time_sec, "result.timeSecond", endpoint)
                if sec_val > 0:
                    return sec_val * _MS_PER_SECOND

        top_time = data.get("time")
        if top_time is not None:
            ms_val = _parse_int(top_time, "time", endpoint)
            if ms_val > 0:
                return ms_val

        raise ExchangeProtocolError(
            "Unable to extract server timestamp from /v5/market/time response.",
            endpoint=endpoint,
        )

    def get_closed_klines(
        self,
        symbol: str,
        interval: str,
        start_ms: int,
        end_ms: int,
        now_ms: int | None = None,
    ) -> list[CandleBar]:
        """Return strictly closed klines in [start_ms, end_ms] sorted ascending."""
        if start_ms > end_ms:
            return []

        endpoint = "/v5/market/kline"
        bar_ms = _interval_to_ms(interval, self._config)
        ref_now = now_ms if now_ms is not None else self.get_server_time_ms()

        candles_by_open: dict[int, CandleBar] = {}
        cursor_end = end_ms

        while cursor_end >= start_ms:
            data = self._request_json(
                self._public_client,
                "GET",
                endpoint,
                params={
                    "category": self._config.category,
                    "symbol": symbol,
                    "interval": interval,
                    "start": str(start_ms),
                    "end": str(cursor_end),
                    "limit": str(_BYBIT_KLINE_LIMIT),
                },
            )
            result = _as_dict(data.get("result"), "result", endpoint)
            raw_list = _as_list(result.get("list"), "result.list", endpoint)
            if not raw_list:
                break

            earliest_in_page: int | None = None
            for row_obj in raw_list:
                if not isinstance(row_obj, (list, tuple)) or len(row_obj) < 7:
                    raise ExchangeProtocolError(
                        f"Malformed kline row on {endpoint}: {row_obj!r}.",
                        endpoint=endpoint,
                    )
                row = cast(list[object] | tuple[object, ...], row_obj)
                open_time_ms = _parse_int(row[0], "kline[0]", endpoint)
                if earliest_in_page is None or open_time_ms < earliest_in_page:
                    earliest_in_page = open_time_ms

                close_time_ms = open_time_ms + bar_ms
                if open_time_ms < start_ms or open_time_ms > end_ms or close_time_ms > ref_now:
                    continue

                open_p = _parse_float(row[1], "open", endpoint)
                high_p = _parse_float(row[2], "high", endpoint)
                low_p = _parse_float(row[3], "low", endpoint)
                close_p = _parse_float(row[4], "close", endpoint)
                volume = _parse_float(row[5], "volume", endpoint)
                turnover = _parse_float(row[6], "turnover", endpoint)

                if open_p <= 0.0 or high_p <= 0.0 or low_p <= 0.0 or close_p <= 0.0:
                    raise NumericalInstabilityError(
                        f"Non-positive OHLC price for {symbol} at {open_time_ms}."
                    )
                if not (high_p >= max(open_p, close_p) >= min(open_p, close_p) >= low_p):
                    raise NumericalInstabilityError(
                        f"OHLC ordering invariant violated for {symbol} at {open_time_ms}: "
                        f"O={open_p}, H={high_p}, L={low_p}, C={close_p}."
                    )
                if volume < 0.0 or turnover < 0.0:
                    raise NumericalInstabilityError(
                        f"Negative volume/turnover for {symbol} at {open_time_ms}."
                    )

                candles_by_open[open_time_ms] = CandleBar(
                    symbol=symbol,
                    open_time_ms=open_time_ms,
                    close_time_ms=close_time_ms,
                    open=open_p,
                    high=high_p,
                    low=low_p,
                    close=close_p,
                    volume=volume,
                    turnover=turnover,
                )

            if earliest_in_page is None or earliest_in_page <= start_ms:
                break
            next_cursor = earliest_in_page - 1
            if next_cursor >= cursor_end:
                break
            cursor_end = next_cursor

        return [candles_by_open[ts] for ts in sorted(candles_by_open)]

    def get_funding_history(
        self,
        symbol: str,
        start_ms: int,
        end_ms: int,
    ) -> list[FundingRateRecord]:
        """Return settled historical funding rates in [start_ms, end_ms] sorted ascending."""
        if start_ms > end_ms:
            return []

        endpoint = "/v5/market/funding/history"
        records_by_ts: dict[int, FundingRateRecord] = {}
        cursor_end = end_ms

        while cursor_end >= start_ms:
            data = self._request_json(
                self._public_client,
                "GET",
                endpoint,
                params={
                    "category": self._config.category,
                    "symbol": symbol,
                    "startTime": str(start_ms),
                    "endTime": str(cursor_end),
                    "limit": str(_BYBIT_FUNDING_LIMIT),
                },
            )
            result = _as_dict(data.get("result"), "result", endpoint)
            raw_list = _as_list(result.get("list"), "result.list", endpoint)
            if not raw_list:
                break

            earliest_in_page: int | None = None
            for item_obj in raw_list:
                item = _as_dict(item_obj, "funding item", endpoint)
                funding_ts = _parse_int(
                    item.get("fundingRateTimestamp"),
                    "fundingRateTimestamp",
                    endpoint,
                )
                if earliest_in_page is None or funding_ts < earliest_in_page:
                    earliest_in_page = funding_ts

                if funding_ts < start_ms or funding_ts > end_ms:
                    continue

                rate = _parse_float(item.get("fundingRate"), "fundingRate", endpoint)
                records_by_ts[funding_ts] = FundingRateRecord(
                    symbol=symbol,
                    funding_time_ms=funding_ts,
                    funding_rate=rate,
                )

            if earliest_in_page is None or earliest_in_page <= start_ms:
                break
            next_cursor = earliest_in_page - 1
            if next_cursor >= cursor_end:
                break
            cursor_end = next_cursor

        return [records_by_ts[ts] for ts in sorted(records_by_ts)]

    def get_instrument_spec(self, symbol: str) -> InstrumentSpec:
        """Fetch contract tickSize, qtyStep, minOrderQty, minNotionalValue, and funding interval."""
        endpoint = "/v5/market/instruments-info"
        data = self._request_json(
            self._public_client,
            "GET",
            endpoint,
            params={
                "category": self._config.category,
                "symbol": symbol,
            },
        )
        result = _as_dict(data.get("result"), "result", endpoint)
        raw_list = _as_list(result.get("list"), "result.list", endpoint)
        if not raw_list:
            raise ExchangeProtocolError(
                f"Instrument spec not found for {symbol!r}.",
                endpoint=endpoint,
            )

        selected: dict[str, object] | None = None
        for entry_obj in raw_list:
            entry = _as_dict(entry_obj, "instrument entry", endpoint)
            if entry.get("symbol") == symbol:
                selected = entry
                break
        if selected is None:
            selected = _as_dict(raw_list[0], "instrument entry", endpoint)

        price_filter = _as_dict(selected.get("priceFilter"), "priceFilter", endpoint)
        lot_filter = _as_dict(selected.get("lotSizeFilter"), "lotSizeFilter", endpoint)

        tick_size = _parse_decimal(price_filter.get("tickSize"), "tickSize", endpoint)
        qty_step = _parse_decimal(lot_filter.get("qtyStep"), "qtyStep", endpoint)
        min_order_qty = _parse_decimal(lot_filter.get("minOrderQty"), "minOrderQty", endpoint)
        max_order_qty = _parse_decimal(lot_filter.get("maxOrderQty"), "maxOrderQty", endpoint)
        min_notional_value = _parse_decimal(
            lot_filter.get("minNotionalValue"),
            "minNotionalValue",
            endpoint,
        )

        funding_raw = selected.get("fundingInterval")
        if funding_raw is None:
            funding_interval_minutes = self._config.default_funding_interval_minutes
        else:
            funding_interval_minutes = _parse_int(funding_raw, "fundingInterval", endpoint)

        if (
            tick_size <= Decimal("0")
            or qty_step <= Decimal("0")
            or min_order_qty <= Decimal("0")
            or max_order_qty < min_order_qty
            or min_notional_value < Decimal("0")
            or funding_interval_minutes <= 0
        ):
            raise ExchangeProtocolError(
                f"Invalid contract quantization bounds for {symbol!r}.",
                endpoint=endpoint,
            )

        return InstrumentSpec(
            symbol=symbol,
            tick_size=tick_size,
            qty_step=qty_step,
            min_order_qty=min_order_qty,
            max_order_qty=max_order_qty,
            min_notional_value=min_notional_value,
            funding_interval_minutes=funding_interval_minutes,
        )

    def get_wallet_balance(self, coin: str = "USDT") -> AccountBalance:
        """Reconcile Demo Unified Trading Account equity and available balance."""
        endpoint = "/v5/account/wallet-balance"
        data = self._request_json(
            self._demo_client,
            "GET",
            endpoint,
            params={"accountType": "UNIFIED", "coin": coin},
            signed=True,
        )
        result = _as_dict(data.get("result"), "result", endpoint)
        raw_list = _as_list(result.get("list"), "result.list", endpoint)
        if not raw_list:
            raise ExchangeProtocolError(
                f"Empty wallet-balance list returned for coin {coin!r}.",
                endpoint=endpoint,
            )

        account_obj = _as_dict(raw_list[0], "wallet account", endpoint)
        coin_list = _as_list(account_obj.get("coin"), "account.coin", endpoint)

        coin_obj: dict[str, object] | None = None
        for entry_obj in coin_list:
            entry = _as_dict(entry_obj, "coin entry", endpoint)
            if entry.get("coin") == coin:
                coin_obj = entry
                break
        if coin_obj is None:
            raise ExchangeProtocolError(
                f"Coin {coin!r} missing from Unified Trading Account response.",
                endpoint=endpoint,
            )

        equity = _parse_decimal(coin_obj.get("equity"), "equity", endpoint)
        wallet_balance = _parse_decimal(
            coin_obj.get("walletBalance"),
            "walletBalance",
            endpoint,
        )
        avail_raw = (
            coin_obj.get("availableToWithdraw")
            or coin_obj.get("availableBalance")
            or account_obj.get("totalAvailableBalance")
        )
        available_balance = _parse_decimal(avail_raw, "availableBalance", endpoint)

        return AccountBalance(
            coin=coin,
            equity=equity,
            wallet_balance=wallet_balance,
            available_balance=available_balance,
        )

    def get_positions(self, symbols: tuple[str, ...]) -> dict[str, PositionSnapshot]:
        """Reconcile open Demo linear perpetual positions keyed by symbol."""
        endpoint = "/v5/position/list"
        symbols_set = set(symbols)
        positions: dict[str, PositionSnapshot] = {}
        cursor = ""

        while True:
            params: dict[str, str] = {
                "category": self._config.category,
                "settleCoin": "USDT",
                "limit": str(_BYBIT_POSITION_LIMIT),
            }
            if cursor:
                params["cursor"] = cursor

            data = self._request_json(
                self._demo_client,
                "GET",
                endpoint,
                params=params,
                signed=True,
            )
            result = _as_dict(data.get("result"), "result", endpoint)
            raw_list = _as_list(result.get("list"), "result.list", endpoint)

            for item_obj in raw_list:
                item = _as_dict(item_obj, "position item", endpoint)
                sym = str(item.get("symbol", ""))
                if sym not in symbols_set:
                    continue

                size = _parse_decimal(item.get("size"), "size", endpoint)
                if size < Decimal("0"):
                    raise ExchangeProtocolError(
                        f"Negative position size for {sym!r}: {size}.",
                        endpoint=endpoint,
                    )
                if size == Decimal("0"):
                    continue

                side = str(item.get("side", ""))
                if side not in (OrderSide.BUY.value, OrderSide.SELL.value):
                    raise ExchangeProtocolError(
                        f"Invalid position side for non-zero {sym!r}: {side!r}.",
                        endpoint=endpoint,
                    )

                entry_raw = item.get("avgPrice")
                if entry_raw in (None, ""):
                    entry_raw = item.get("entryPrice")
                entry_price = _parse_decimal(entry_raw, "avgPrice", endpoint)
                mark_price = _parse_optional_positive_decimal(
                    item.get("markPrice"), "markPrice", endpoint
                )
                stop_loss = _parse_optional_positive_decimal(
                    item.get("stopLoss"), "stopLoss", endpoint
                )
                leverage = _parse_optional_positive_decimal(
                    item.get("leverage"), "leverage", endpoint
                )

                pos_idx_raw = item.get("positionIdx")
                if pos_idx_raw is None or pos_idx_raw == "":
                    position_idx = 0
                else:
                    position_idx = _parse_int(pos_idx_raw, "positionIdx", endpoint)
                    if position_idx < 0:
                        raise ExchangeProtocolError(
                            f"Negative positionIdx for {sym!r}: {position_idx}.",
                            endpoint=endpoint,
                        )

                pnl_raw = item.get("unrealisedPnl")
                if pnl_raw in (None, ""):
                    pnl_raw = item.get("unrealizedPnl", "0")
                unrealized_pnl = _parse_decimal(pnl_raw, "unrealisedPnl", endpoint)

                positions[sym] = PositionSnapshot(
                    symbol=sym,
                    side=side,
                    size=size,
                    entry_price=entry_price,
                    mark_price=mark_price,
                    stop_loss=stop_loss,
                    unrealized_pnl=unrealized_pnl,
                    stop_loss_price=stop_loss,
                    leverage=leverage,
                    position_idx=position_idx,
                )

            next_cursor = str(result.get("nextPageCursor") or "")
            if not next_cursor or next_cursor == cursor:
                break
            cursor = next_cursor

        return positions

    def quantize_order_intent(
        self,
        intent: OrderIntent,
        spec: InstrumentSpec,
    ) -> OrderIntent | None:
        """Round qty and catastrophe stopLoss to contract steps; return None below minimums."""
        if intent.symbol != spec.symbol:
            raise ExchangeProtocolError(
                f"OrderIntent symbol {intent.symbol!r} mismatches InstrumentSpec {spec.symbol!r}."
            )
        if not intent.qty.is_finite() or intent.qty <= Decimal("0"):
            raise NumericalInstabilityError(
                f"OrderIntent qty must be finite and > 0, got {intent.qty!r}."
            )
        if not intent.reference_price.is_finite() or intent.reference_price <= Decimal("0"):
            raise NumericalInstabilityError(
                f"OrderIntent reference_price must be finite and > 0, "
                f"got {intent.reference_price!r}."
            )

        capped_qty = min(intent.qty, spec.max_order_qty)
        q_qty = quantize_decimal(capped_qty, spec.qty_step, ROUND_DOWN)
        if q_qty < spec.min_order_qty:
            return None
        if q_qty * intent.reference_price < spec.min_notional_value:
            return None

        q_sl: Decimal | None = None
        if intent.stop_loss_price is not None:
            q_sl = _quantize_stop_loss(
                intent.stop_loss_price,
                intent.side,
                spec.tick_size,
                "OrderIntent stop_loss_price",
            )

        return OrderIntent(
            symbol=intent.symbol,
            side=intent.side,
            qty=q_qty,
            reference_price=intent.reference_price,
            stop_loss_price=q_sl,
            reduce_only=intent.reduce_only,
            reason=intent.reason,
        )

    def submit_order(
        self,
        intent: OrderIntent,
        dry_run: bool = True,
    ) -> OrderResult:
        """Simulate order when dry_run=True or transmit strictly to Bybit Demo when unlocked."""
        self._ensure_demo_trading_url()
        if not intent.qty.is_finite() or intent.qty <= Decimal("0"):
            raise NumericalInstabilityError(
                f"OrderIntent qty must be finite and > 0, got {intent.qty!r}."
            )
        if not intent.reference_price.is_finite() or intent.reference_price <= Decimal("0"):
            raise NumericalInstabilityError(
                f"OrderIntent reference_price must be finite and > 0, "
                f"got {intent.reference_price!r}."
            )
        if intent.stop_loss_price is not None and (
            not intent.stop_loss_price.is_finite() or intent.stop_loss_price <= Decimal("0")
        ):
            raise NumericalInstabilityError(
                f"OrderIntent stop_loss_price must be finite and > 0, "
                f"got {intent.stop_loss_price!r}."
            )

        if dry_run:
            return OrderResult(
                symbol=intent.symbol,
                order_id=None,
                side=intent.side,
                qty=intent.qty,
                stop_loss_price=intent.stop_loss_price,
                dry_run=True,
                status="DRY_RUN_SIMULATED",
                raw_response={
                    "dry_run": True,
                    "symbol": intent.symbol,
                    "side": intent.side.value,
                    "qty": format(intent.qty, "f"),
                    "reduceOnly": intent.reduce_only,
                    "stopLoss": (
                        format(intent.stop_loss_price, "f")
                        if intent.stop_loss_price is not None
                        else None
                    ),
                    "slTriggerBy": (
                        self._config.sl_trigger_by
                        if intent.stop_loss_price is not None
                        else None
                    ),
                    "reason": intent.reason,
                },
            )

        endpoint = "/v5/order/create"
        if not self.has_credentials:
            raise ExchangeProtocolError(
                "Cannot submit Demo order without Bybit Demo API credentials.",
                endpoint=endpoint,
            )

        payload_dict: dict[str, object] = {
            "category": self._config.category,
            "symbol": intent.symbol,
            "side": intent.side.value,
            "orderType": "Market",
            "qty": format(intent.qty, "f"),
            "reduceOnly": intent.reduce_only,
        }
        if intent.stop_loss_price is not None:
            payload_dict["stopLoss"] = format(intent.stop_loss_price, "f")
            payload_dict["slTriggerBy"] = self._config.sl_trigger_by

        body_str = json.dumps(payload_dict, separators=(",", ":"))
        data = self._request_json(
            self._demo_client,
            "POST",
            endpoint,
            body_str=body_str,
            signed=True,
        )
        result = _as_dict(data.get("result"), "result", endpoint)
        order_id_raw = result.get("orderId")
        order_id = str(order_id_raw) if order_id_raw not in (None, "") else None

        return OrderResult(
            symbol=intent.symbol,
            order_id=order_id,
            side=intent.side,
            qty=intent.qty,
            stop_loss_price=intent.stop_loss_price,
            dry_run=False,
            status="SUBMITTED",
            raw_response=data,
        )

    def set_trading_stop(
        self,
        symbol: str,
        side: OrderSide,
        stop_loss_price: Decimal,
        spec: InstrumentSpec,
        prev_stop_loss: Decimal | None = None,
        mark_price: Decimal | None = None,
        position_idx: int = 0,
        dry_run: bool = True,
    ) -> TradingStopSyncResult:
        """Synchronize position-level stopLoss (or simulate when dry_run=True)."""
        self._ensure_demo_trading_url()
        endpoint = "/v5/position/trading-stop"

        if symbol != spec.symbol:
            raise ExchangeProtocolError(
                f"Trading-stop symbol {symbol!r} mismatches InstrumentSpec {spec.symbol!r}.",
                endpoint=endpoint,
            )
        if prev_stop_loss is not None and not prev_stop_loss.is_finite():
            raise NumericalInstabilityError(
                f"prev_stop_loss must be finite when provided, got {prev_stop_loss!r}."
            )
        if mark_price is not None and not mark_price.is_finite():
            raise NumericalInstabilityError(
                f"mark_price must be finite when provided, got {mark_price!r}."
            )
        if isinstance(position_idx, bool) or position_idx < 0:
            raise ExchangeProtocolError(
                f"position_idx must be a non-negative integer, got {position_idx!r}.",
                endpoint=endpoint,
            )

        q_sl = _quantize_stop_loss(stop_loss_price, side, spec.tick_size, "stop_loss_price")
        rel_diff: float | None = (
            abs(float(q_sl - prev_stop_loss) / float(prev_stop_loss))
            if prev_stop_loss is not None and prev_stop_loss > Decimal("0")
            else None
        )

        if (
            mark_price is not None
            and mark_price > Decimal("0")
            and (
                (side == OrderSide.BUY and q_sl >= mark_price)
                or (side == OrderSide.SELL and q_sl <= mark_price)
            )
        ):
            return TradingStopSyncResult(
                symbol=symbol,
                side=side,
                prev_stop_loss=prev_stop_loss,
                target_stop_loss=q_sl,
                rel_diff=rel_diff,
                status="GEOMETRY_BREACH",
                dry_run=dry_run,
                raw_response={
                    "mark_price": format(mark_price, "f"),
                    "target_stop_loss": format(q_sl, "f"),
                    "side": side.value,
                    "positionIdx": position_idx,
                },
            )

        payload_dict: dict[str, object] = {
            "category": self._config.category,
            "symbol": symbol,
            "stopLoss": format(q_sl, "f"),
            "slTriggerBy": self._config.sl_trigger_by,
            "tpslMode": "Full",
            "positionIdx": position_idx,
        }

        if dry_run:
            return TradingStopSyncResult(
                symbol=symbol,
                side=side,
                prev_stop_loss=prev_stop_loss,
                target_stop_loss=q_sl,
                rel_diff=rel_diff,
                status="DRY_RUN_SIMULATED",
                dry_run=True,
                raw_response={"dry_run": True, **payload_dict},
            )

        if not self.has_credentials:
            raise ExchangeProtocolError(
                "Cannot synchronize trading stop without Bybit Demo API credentials.",
                endpoint=endpoint,
            )

        body_str = json.dumps(payload_dict, separators=(",", ":"))
        data = self._request_json(
            self._demo_client,
            "POST",
            endpoint,
            body_str=body_str,
            signed=True,
            allowed_ret_codes=_TRADING_STOP_ALLOWED_RET_CODES,
        )
        status = (
            "UNCHANGED_34040"
            if data.get("retCode") == _BYBIT_RETCODE_NOT_MODIFIED
            else "UPDATED"
        )
        return TradingStopSyncResult(
            symbol=symbol,
            side=side,
            prev_stop_loss=prev_stop_loss,
            target_stop_loss=q_sl,
            rel_diff=rel_diff,
            status=status,
            dry_run=False,
            raw_response=data,
        )
