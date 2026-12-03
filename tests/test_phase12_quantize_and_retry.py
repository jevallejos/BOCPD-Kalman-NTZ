"""Adversarial Phase 1.2 tests for step-multiple quantization and GET-only retry backoff."""

import hashlib
import hmac
import json
from decimal import ROUND_DOWN, ROUND_HALF_UP, ROUND_UP, Decimal

import httpx
import pytest

from bocpd_kalman_ntz.domain import (
    EngineConfig,
    ExchangeProtocolError,
    InstrumentSpec,
    NumericalInstabilityError,
    OrderIntent,
    OrderSide,
    RiskGateViolationError,
)
from bocpd_kalman_ntz.infra import BybitV5Client, quantize_decimal


def _json_response(payload: dict[str, object], status_code: int = 200) -> httpx.Response:
    return httpx.Response(status_code=status_code, json=payload)


def _btc_spec(tick_size: str = "0.10") -> InstrumentSpec:
    return InstrumentSpec(
        symbol="BTCUSDT",
        tick_size=Decimal(tick_size),
        qty_step=Decimal("0.001"),
        min_order_qty=Decimal("0.001"),
        max_order_qty=Decimal("100"),
        min_notional_value=Decimal("5"),
        funding_interval_minutes=480,
    )


def _demo_creds() -> tuple[str, str]:
    return (
        "-".join(("demo", "key", "p12")),
        "-".join(("demo", "cred", "material", "p12")),
    )


def test_quantize_decimal_bybit_multiples_and_normalization() -> None:
    """Verify step-multiple quantization across Bybit tick sizes and scientific exponents."""
    q_up_btc = quantize_decimal(Decimal("62141.68"), Decimal("0.10"), ROUND_UP)
    q_dn_btc = quantize_decimal(Decimal("62141.68"), Decimal("0.10"), ROUND_DOWN)
    assert q_up_btc == Decimal("62141.7")
    assert format(q_up_btc, "f") == "62141.7"
    assert q_dn_btc == Decimal("62141.6")
    assert format(q_dn_btc, "f") == "62141.6"

    # Exact multiple must not advance by an extra tick on ROUND_UP.
    q_exact = quantize_decimal(Decimal("62141.60"), Decimal("0.10"), ROUND_UP)
    assert q_exact == Decimal("62141.6")
    assert format(q_exact, "f") == "62141.6"

    # Trailing zeros in step such as 0.010.
    assert quantize_decimal(Decimal("150.123"), Decimal("0.010"), ROUND_UP) == Decimal("150.13")
    assert quantize_decimal(Decimal("150.123"), Decimal("0.010"), ROUND_DOWN) == Decimal("150.12")

    # Non-power-of-10 step size (0.05).
    q_005_up = quantize_decimal(Decimal("100.01"), Decimal("0.05"), ROUND_UP)
    q_005_dn = quantize_decimal(Decimal("100.04"), Decimal("0.05"), ROUND_DOWN)
    assert q_005_up == Decimal("100.05")
    assert format(q_005_up, "f") == "100.05"
    assert q_005_dn == Decimal("100.00")
    assert format(q_005_dn, "f") == "100.00"

    # Integer / positive-exponent step normalization (never emits 1.2E+2).
    q_120 = quantize_decimal(Decimal("123.4"), Decimal("10"), ROUND_DOWN)
    assert q_120 == Decimal("120")
    assert format(q_120, "f") == "120"
    assert str(q_120) == "120"

    q_130 = quantize_decimal(Decimal("123.4"), Decimal("10.0"), ROUND_UP)
    assert q_130 == Decimal("130")
    assert format(q_130, "f") == "130"
    assert str(q_130) == "130"

    q_1000 = quantize_decimal(Decimal("1E+3"), Decimal("10"), ROUND_HALF_UP)
    assert q_1000 == Decimal("1000")
    assert format(q_1000, "f") == "1000"
    assert str(q_1000) == "1000"

    # Negative inputs via general integral division branch.
    assert quantize_decimal(Decimal("-1.23"), Decimal("0.05"), ROUND_DOWN) == Decimal("-1.20")
    assert quantize_decimal(Decimal("-1.23"), Decimal("0.05"), ROUND_UP) == Decimal("-1.25")

    # Invalid / non-finite / non-positive inputs raise NumericalInstabilityError.
    for bad_val, bad_step in (
        (Decimal("NaN"), Decimal("0.1")),
        (Decimal("Infinity"), Decimal("0.1")),
        (Decimal("100"), Decimal("0")),
        (Decimal("100"), Decimal("-0.1")),
        (Decimal("100"), Decimal("NaN")),
    ):
        with pytest.raises(NumericalInstabilityError):
            quantize_decimal(bad_val, bad_step, ROUND_DOWN)


def test_set_trading_stop_btcusdt_tick_size_010_sends_exact_stop_loss() -> None:
    """Verify set_trading_stop on BTCUSDT (tickSize=0.10, Sell) sends stopLoss='56075.4'."""
    config = EngineConfig()
    api_key, api_secret = _demo_creds()
    spec = _btc_spec("0.10")
    posted_bodies: list[dict[str, object]] = []

    def demo_handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/v5/position/trading-stop"
        posted_bodies.append(json.loads(request.content.decode("utf-8")))
        return _json_response({"retCode": 0, "retMsg": "OK", "result": {}})

    with BybitV5Client(
        config,
        api_key=api_key,
        api_secret=api_secret,
        demo_transport=httpx.MockTransport(demo_handler),
    ) as client:
        result = client.set_trading_stop(
            symbol="BTCUSDT",
            side=OrderSide.SELL,
            stop_loss_price=Decimal("56075.3239"),
            spec=spec,
            mark_price=Decimal("54000.0"),
            dry_run=False,
        )

    assert len(posted_bodies) == 1
    assert posted_bodies[0]["stopLoss"] == "56075.4"
    assert result.target_stop_loss == Decimal("56075.4")
    assert result.status == "UPDATED"


def test_get_retries_retcode_10006_recovers_and_exhausts() -> None:
    """Verify GET /v5/market/kline retries retCode=10006 with 1s/2s/4s backoff and exhausts."""
    config = EngineConfig()
    t0 = 1_796_184_000_000
    step = config.interval_ms
    now_ms = t0 + step

    attempts_ok = 0
    sleeps_ok: list[float] = []

    def recover_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts_ok
        assert request.method == "GET"
        assert request.url.path == "/v5/market/kline"
        attempts_ok += 1
        if attempts_ok <= 2:
            return _json_response({"retCode": 10006, "retMsg": "Too many visits", "result": {}})
        return _json_response(
            {
                "retCode": 0,
                "retMsg": "OK",
                "result": {
                    "list": [
                        [str(t0), "62000", "62200", "61900", "62100", "12.5", "776250"],
                    ]
                },
            }
        )

    with BybitV5Client(
        config,
        public_transport=httpx.MockTransport(recover_handler),
        sleep_fn=sleeps_ok.append,
    ) as client_ok:
        bars = client_ok.get_closed_klines("BTCUSDT", config.interval, t0, t0, now_ms=now_ms)

    assert attempts_ok == 3
    assert sleeps_ok == [1.0, 2.0]
    assert len(bars) == 1
    assert bars[0].open_time_ms == t0
    assert bars[0].close == 62100.0

    attempts_fail = 0
    sleeps_fail: list[float] = []

    def exhaust_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts_fail
        assert request.method == "GET"
        attempts_fail += 1
        return _json_response({"retCode": 10006, "retMsg": "Too many visits", "result": {}})

    with (
        BybitV5Client(
            config,
            public_transport=httpx.MockTransport(exhaust_handler),
            sleep_fn=sleeps_fail.append,
        ) as client_fail,
        pytest.raises(ExchangeProtocolError) as exc_info,
    ):
        client_fail.get_closed_klines("BTCUSDT", config.interval, t0, t0, now_ms=now_ms)

    assert attempts_fail == 4
    assert sleeps_fail == [1.0, 2.0, 4.0]
    assert exc_info.value.ret_code == 10006
    assert exc_info.value.status_code == 200
    assert exc_info.value.endpoint == "/v5/market/kline"
    assert "4 attempt(s)" in str(exc_info.value)


@pytest.mark.parametrize("failure_kind", ["http_429", "http_503", "read_timeout"])
def test_get_retries_http_429_503_and_read_timeout_recover(failure_kind: str) -> None:
    """Verify GET retries on HTTP 429, HTTP 503, and ReadTimeout and recovers on attempt 2."""
    config = EngineConfig()
    attempts = 0
    sleeps: list[float] = []
    expected_ms = 1_796_198_400_000

    def public_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            if failure_kind == "http_429":
                return _json_response({"error": "rate limit"}, status_code=429)
            if failure_kind == "http_503":
                return _json_response({"error": "unavailable"}, status_code=503)
            raise httpx.ReadTimeout("simulated socket timeout", request=request)
        return _json_response(
            {
                "retCode": 0,
                "retMsg": "OK",
                "result": {"timeNano": str(expected_ms * 1_000_000)},
            }
        )

    with BybitV5Client(
        config,
        public_transport=httpx.MockTransport(public_handler),
        sleep_fn=sleeps.append,
    ) as client:
        server_ms = client.get_server_time_ms()

    assert server_ms == expected_ms
    assert attempts == 2
    assert sleeps == [1.0]


def test_get_exhausts_http_503_and_read_timeout() -> None:
    """Verify persistent HTTP 503 and ReadTimeout exhaust 4 attempts with [1.0, 2.0, 4.0]."""
    config = EngineConfig()

    attempts_503 = 0
    sleeps_503: list[float] = []

    def handler_503(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts_503
        attempts_503 += 1
        return _json_response({"error": "service unavailable"}, status_code=503)

    with (
        BybitV5Client(
            config,
            public_transport=httpx.MockTransport(handler_503),
            sleep_fn=sleeps_503.append,
        ) as client_503,
        pytest.raises(ExchangeProtocolError) as exc_503,
    ):
        client_503.get_server_time_ms()

    assert attempts_503 == 4
    assert sleeps_503 == [1.0, 2.0, 4.0]
    assert exc_503.value.status_code == 503
    assert "4 attempt(s)" in str(exc_503.value)

    attempts_to = 0
    sleeps_to: list[float] = []

    def handler_timeout(request: httpx.Request) -> httpx.Response:
        nonlocal attempts_to
        attempts_to += 1
        raise httpx.ReadTimeout("timed out", request=request)

    with (
        BybitV5Client(
            config,
            public_transport=httpx.MockTransport(handler_timeout),
            sleep_fn=sleeps_to.append,
        ) as client_to,
        pytest.raises(ExchangeProtocolError) as exc_to,
    ):
        client_to.get_server_time_ms()

    assert attempts_to == 4
    assert sleeps_to == [1.0, 2.0, 4.0]
    assert exc_to.value.status_code is None
    assert "4 attempt(s)" in str(exc_to.value)


def test_signed_get_resigns_hmac_between_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify signed GET retries regenerate X-BAPI-TIMESTAMP and X-BAPI-SIGN each attempt."""
    config = EngineConfig()
    api_key, api_secret = _demo_creds()
    clock = [1_700_000_000.0]
    sleeps: list[float] = []
    captured: list[tuple[str, dict[str, str]]] = []

    monkeypatch.setattr(
        "bocpd_kalman_ntz.infra.bybit_v5_client.time.time",
        lambda: clock[0],
    )

    def advance_sleep(delay: float) -> None:
        sleeps.append(delay)
        clock[0] += delay + 5.0

    def demo_handler(request: httpx.Request) -> httpx.Response:
        query_text = request.url.query.decode("utf-8")
        hdrs = {k.lower(): v for k, v in request.headers.items()}
        captured.append((query_text, hdrs))
        if len(captured) == 1:
            return _json_response({"retCode": 10006, "retMsg": "Too many visits", "result": {}})
        return _json_response(
            {
                "retCode": 0,
                "retMsg": "OK",
                "result": {
                    "list": [
                        {
                            "symbol": "BTCUSDT",
                            "side": "Buy",
                            "size": "0.025",
                            "avgPrice": "62000",
                            "markPrice": "62100",
                            "stopLoss": "60500.0",
                            "unrealisedPnl": "2.5",
                            "leverage": "2",
                            "positionIdx": 0,
                        }
                    ],
                    "nextPageCursor": "",
                },
            }
        )

    with BybitV5Client(
        config,
        api_key=api_key,
        api_secret=api_secret,
        demo_transport=httpx.MockTransport(demo_handler),
        sleep_fn=advance_sleep,
    ) as client:
        positions = client.get_positions(("BTCUSDT",))

    assert sleeps == [1.0]
    assert len(captured) == 2
    assert "BTCUSDT" in positions
    assert positions["BTCUSDT"].size == Decimal("0.025")

    q1, h1 = captured[0]
    q2, h2 = captured[1]
    assert q1 == q2
    ts1 = int(h1["x-bapi-timestamp"])
    ts2 = int(h2["x-bapi-timestamp"])
    assert ts2 - ts1 == 6000
    assert h1["x-bapi-sign"] != h2["x-bapi-sign"]

    for query_text, hdrs in captured:
        prehash = (
            f"{hdrs['x-bapi-timestamp']}{api_key}"
            f"{hdrs['x-bapi-recv-window']}{query_text}"
        )
        expected_sig = hmac.new(
            api_secret.encode("utf-8"),
            prehash.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        assert hdrs["x-bapi-sign"] == expected_sig


@pytest.mark.parametrize("operation", ["submit_order", "set_trading_stop"])
@pytest.mark.parametrize("failure_kind", ["retcode_10006", "http_503", "read_timeout"])
def test_post_never_retries_on_transient_errors(
    operation: str,
    failure_kind: str,
) -> None:
    """Verify POST execution endpoints strictly execute 1 attempt and 0 sleeps on errors."""
    config = EngineConfig()
    api_key, api_secret = _demo_creds()
    spec = _btc_spec("0.10")
    attempts = 0
    sleeps: list[float] = []

    def demo_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        assert request.method == "POST"
        attempts += 1
        if failure_kind == "retcode_10006":
            return _json_response({"retCode": 10006, "retMsg": "Too many visits", "result": {}})
        if failure_kind == "http_503":
            return _json_response({"error": "upstream unavailable"}, status_code=503)
        raise httpx.ReadTimeout("simulated post timeout", request=request)

    with (
        BybitV5Client(
            config,
            api_key=api_key,
            api_secret=api_secret,
            demo_transport=httpx.MockTransport(demo_handler),
            max_get_retries=3,
            retry_base_delay_sec=1.0,
            sleep_fn=sleeps.append,
        ) as client,
        pytest.raises(ExchangeProtocolError) as exc_info,
    ):
        if operation == "submit_order":
            intent = OrderIntent(
                symbol="BTCUSDT",
                side=OrderSide.BUY,
                qty=Decimal("0.010"),
                reference_price=Decimal("62000"),
                stop_loss_price=Decimal("60000.0"),
                reduce_only=False,
                reason="REBALANCE",
            )
            client.submit_order(intent, dry_run=False)
        else:
            client.set_trading_stop(
                symbol="BTCUSDT",
                side=OrderSide.SELL,
                stop_loss_price=Decimal("56075.3239"),
                spec=spec,
                mark_price=Decimal("54000.0"),
                dry_run=False,
            )

    assert attempts == 1
    assert sleeps == []
    assert "1 attempt(s)" in str(exc_info.value)


def test_get_never_retries_non_transient_errors_and_validates_params() -> None:
    """Verify GET fails immediately on non-transient errors, max_get_retries=0, and bad args."""
    config = EngineConfig()

    non_transient_cases: list[httpx.Response] = [
        _json_response({"retCode": 10001, "retMsg": "params error", "result": {}}),
        _json_response({"retCode": 10003, "retMsg": "invalid api key", "result": {}}),
        _json_response({"retCode": 10004, "retMsg": "error sign", "result": {}}),
        _json_response({"error": "bad request"}, status_code=400),
        _json_response({"error": "unauthorized"}, status_code=401),
        _json_response({"error": "forbidden"}, status_code=403),
    ]

    for response in non_transient_cases:
        attempts = 0
        sleeps: list[float] = []

        def single_handler(
            _request: httpx.Request,
            resp: httpx.Response = response,
        ) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            return resp

        with (
            BybitV5Client(
                config,
                public_transport=httpx.MockTransport(single_handler),
                sleep_fn=sleeps.append,
            ) as client,
            pytest.raises(ExchangeProtocolError) as exc_info,
        ):
            client.get_instrument_spec("BTCUSDT")

        assert attempts == 1
        assert sleeps == []
        assert "1 attempt(s)" in str(exc_info.value)

    # max_get_retries=0 disables retries even for retCode=10006.
    zero_retry_attempts = 0
    zero_retry_sleeps: list[float] = []

    def rate_limit_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal zero_retry_attempts
        zero_retry_attempts += 1
        return _json_response({"retCode": 10006, "retMsg": "Too many visits", "result": {}})

    with (
        BybitV5Client(
            config,
            public_transport=httpx.MockTransport(rate_limit_handler),
            max_get_retries=0,
            sleep_fn=zero_retry_sleeps.append,
        ) as client_zero,
        pytest.raises(ExchangeProtocolError) as exc_zero,
    ):
        client_zero.get_instrument_spec("BTCUSDT")

    assert zero_retry_attempts == 1
    assert zero_retry_sleeps == []
    assert exc_zero.value.ret_code == 10006

    # Constructor validation for max_get_retries and retry_base_delay_sec.
    for bad_retries in (-1, True):
        with pytest.raises(RiskGateViolationError):
            BybitV5Client(config, max_get_retries=bad_retries)

    for bad_delay in (-0.5, float("nan"), float("inf"), True):
        with pytest.raises(RiskGateViolationError):
            BybitV5Client(config, retry_base_delay_sec=bad_delay)
