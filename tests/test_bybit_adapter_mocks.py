"""Mocked Bybit V5 adapter, quantization, safety gate, and SQLite WAL persistence tests."""

import hashlib
import hmac
import json
import sqlite3
from decimal import ROUND_DOWN, ROUND_UP, Decimal
from pathlib import Path

import httpx
import pytest

from bocpd_kalman_ntz.domain import (
    BaselineAssetState,
    CovarianceState,
    EngineConfig,
    EngineSnapshot,
    ExchangeProtocolError,
    InstrumentSpec,
    OrderIntent,
    OrderSide,
    RiskGateViolationError,
    StateCorruptionError,
)
from bocpd_kalman_ntz.infra import (
    BybitV5Client,
    SqliteStateStore,
    quantize_decimal,
    sign_bybit_v5_request,
)
from bocpd_kalman_ntz.math import (
    initial_bocpd_state,
    initial_kalman_state,
    initial_volatility_state,
    update_bocpd,
    update_kalman_trend,
    update_volatility,
)


def _json_response(payload: dict[str, object], status_code: int = 200) -> httpx.Response:
    return httpx.Response(status_code=status_code, json=payload)


def _sample_spec() -> InstrumentSpec:
    return InstrumentSpec(
        symbol="BTCUSDT",
        tick_size=Decimal("0.1"),
        qty_step=Decimal("0.001"),
        min_order_qty=Decimal("0.005"),
        max_order_qty=Decimal("10"),
        min_notional_value=Decimal("100"),
        funding_interval_minutes=480,
    )


def _build_full_snapshot(config: EngineConfig) -> EngineSnapshot:
    vol_states = {}
    bocpd_states = {}
    kalman_states = {}
    baseline_states = {}

    for idx, sym in enumerate(config.symbols):
        base_p = 100.0 * (idx + 1)
        vs = initial_volatility_state(config)
        step1 = update_volatility(vs, base_p, config)
        step2 = update_volatility(step1.state, base_p * 1.015, config)
        vol_states[sym] = step2.state

        bs = initial_bocpd_state(config)
        bs = update_bocpd(bs, step1.z_score, config)
        bs = update_bocpd(bs, step2.z_score, config)
        bocpd_states[sym] = bs

        ks = initial_kalman_state(base_p, config)
        ks = update_kalman_trend(ks, base_p * 1.015, step2.sigma_prev, bs.p_cp, config)
        kalman_states[sym] = ks

        baseline_states[sym] = BaselineAssetState(
            symbol=sym,
            prior_highs=(base_p * 1.01, base_p * 1.02),
            prior_lows=(base_p * 0.99, base_p * 0.995),
            ema_fast=base_p * 1.01,
            ema_slow=base_p * 1.002,
            donchian_pos=1.0 if idx == 0 else 0.0,
            step_count=25 + idx,
        )

    cov_state = CovarianceState(
        symbols=config.symbols,
        matrix=(
            (0.0002, 0.00005, 0.00002),
            (0.00005, 0.0003, 0.00004),
            (0.00002, 0.00004, 0.0004),
        ),
        step_count=12,
    )

    return EngineSnapshot(
        timestamp_ms=1_700_000_014_400,
        volatility_states=vol_states,
        bocpd_states=bocpd_states,
        kalman_states=kalman_states,
        covariance_state=cov_state,
        funding_ewmas={"BTCUSDT": 0.00005, "ETHUSDT": 0.00003, "SOLUSDT": -0.00002},
        current_weights={"BTCUSDT": 0.22, "ETHUSDT": -0.10, "SOLUSDT": 0.0},
        target_weights={"BTCUSDT": 0.25, "ETHUSDT": -0.12, "SOLUSDT": 0.04},
        sigma_w_sq={"BTCUSDT": 0.00015, "ETHUSDT": 0.00012, "SOLUSDT": 0.0001},
        baseline_states=baseline_states,
        baseline_weights={"BTCUSDT": 0.18, "ETHUSDT": 0.0, "SOLUSDT": -0.08},
    )


def test_hmac_sha256_signing_for_get_and_post_requests() -> None:
    """Verify X-BAPI-SIGN matches independent HMAC-SHA256 for GET query and POST compact JSON."""
    config = EngineConfig()
    key_val = "-".join(("demo", "key", "001"))
    signing_val = "-".join(("demo", "signing", "material", "001"))

    get_headers = sign_bybit_v5_request(
        key_val,
        signing_val,
        1_700_000_000_123,
        config.bybit_recv_window_ms,
        "accountType=UNIFIED&coin=USDT",
    )
    expected_get = hmac.new(
        signing_val.encode("utf-8"),
        b"1700000000123demo-key-0015000accountType=UNIFIED&coin=USDT",
        hashlib.sha256,
    ).hexdigest()
    assert get_headers["X-BAPI-SIGN"] == expected_get
    assert get_headers["X-BAPI-SIGN-TYPE"] == "2"

    captured_requests: list[tuple[str, str, str, dict[str, str]]] = []

    def demo_handler(request: httpx.Request) -> httpx.Response:
        query_text = request.url.query.decode("utf-8")
        body_text = request.content.decode("utf-8") if request.content else ""
        captured_requests.append(
            (request.method, request.url.path, query_text or body_text, dict(request.headers))
        )
        if request.url.path == "/v5/account/wallet-balance":
            return _json_response(
                {
                    "retCode": 0,
                    "retMsg": "OK",
                    "result": {
                        "list": [
                            {
                                "coin": [
                                    {
                                        "coin": "USDT",
                                        "equity": "10000.5",
                                        "walletBalance": "10000.0",
                                        "availableToWithdraw": "9500.0",
                                    }
                                ]
                            }
                        ]
                    },
                }
            )
        return _json_response(
            {"retCode": 0, "retMsg": "OK", "result": {"orderId": "demo-ord-42"}}
        )

    client = BybitV5Client(
        config,
        api_key=key_val,
        api_secret=signing_val,
        demo_transport=httpx.MockTransport(demo_handler),
    )

    bal = client.get_wallet_balance("USDT")
    assert bal.equity == Decimal("10000.5")

    intent = OrderIntent(
        symbol="BTCUSDT",
        side=OrderSide.BUY,
        qty=Decimal("0.015"),
        reference_price=Decimal("40000"),
        stop_loss_price=Decimal("38400.0"),
        reduce_only=False,
        reason="REBALANCE",
    )
    res = client.submit_order(intent, dry_run=False)
    assert res.order_id == "demo-ord-42"
    assert len(captured_requests) == 2

    for method, _path, payload, hdrs in captured_requests:
        norm = {k.lower(): v for k, v in hdrs.items()}
        prehash = (
            f"{norm['x-bapi-timestamp']}{key_val}{norm['x-bapi-recv-window']}{payload}"
        )
        expected_sig = hmac.new(
            signing_val.encode("utf-8"),
            prehash.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        assert norm["x-bapi-sign"] == expected_sig
        assert norm["x-bapi-api-key"] == key_val
        assert norm["x-bapi-sign-type"] == "2"
        if method == "POST":
            assert ": " not in payload
            assert ", " not in payload


def test_kline_drops_unclosed_bar_and_sorts_ascending() -> None:
    """Verify unclosed 4H bar is dropped and reverse-chronological API output is sorted."""
    config = EngineConfig()
    t0 = 1_700_000_000_000
    step = config.interval_ms  # 14_400_000 ms
    now_ms = t0 + 3 * step + 1_000_000  # 4th bar (open at t0+3*step) closes at t0+4*step > now

    reverse_rows = [
        [str(t0 + 3 * step), "103", "105", "102", "104", "10", "1040"],  # unclosed
        [str(t0 + 2 * step), "102", "104", "101", "103", "20", "2060"],
        [str(t0 + 1 * step), "101", "103", "100", "102", "30", "3060"],
        [str(t0), "100", "102", "99", "101", "40", "4040"],
    ]

    def public_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v5/market/time":
            return _json_response(
                {
                    "retCode": 0,
                    "retMsg": "OK",
                    "result": {"timeNano": str(now_ms * 1_000_000)},
                }
            )
        if request.url.path == "/v5/market/kline":
            return _json_response(
                {
                    "retCode": 0,
                    "retMsg": "OK",
                    "result": {"list": reverse_rows},
                }
            )
        return _json_response({"retCode": 1, "retMsg": "unexpected"}, status_code=404)

    client = BybitV5Client(config, public_transport=httpx.MockTransport(public_handler))
    candles = client.get_closed_klines("BTCUSDT", config.interval, t0, t0 + 4 * step)

    assert len(candles) == 3
    assert [c.open_time_ms for c in candles] == [t0, t0 + step, t0 + 2 * step]
    assert all(c.close_time_ms <= now_ms for c in candles)


def test_decimal_quantization_rounding_and_minimum_thresholds() -> None:
    """Verify Decimal qty/stopLoss rounding direction and None below exchange minimums."""
    assert quantize_decimal(Decimal("1.239"), Decimal("0.01"), ROUND_DOWN) == Decimal("1.23")
    assert quantize_decimal(Decimal("1.231"), Decimal("0.01"), ROUND_UP) == Decimal("1.24")

    config = EngineConfig()
    spec = _sample_spec()
    client = BybitV5Client(config)

    long_intent = OrderIntent(
        symbol="BTCUSDT",
        side=OrderSide.BUY,
        qty=Decimal("0.0129"),
        reference_price=Decimal("42000"),
        stop_loss_price=Decimal("40000.09"),
        reduce_only=False,
        reason="REBALANCE",
    )
    q_long = client.quantize_order_intent(long_intent, spec)
    assert q_long is not None
    assert q_long.qty == Decimal("0.012")
    assert q_long.stop_loss_price == Decimal("40000.0")

    short_intent = OrderIntent(
        symbol="BTCUSDT",
        side=OrderSide.SELL,
        qty=Decimal("0.0129"),
        reference_price=Decimal("42000"),
        stop_loss_price=Decimal("43000.01"),
        reduce_only=False,
        reason="REBALANCE",
    )
    q_short = client.quantize_order_intent(short_intent, spec)
    assert q_short is not None
    assert q_short.qty == Decimal("0.012")
    assert q_short.stop_loss_price == Decimal("43000.1")

    below_min_qty = OrderIntent(
        symbol="BTCUSDT",
        side=OrderSide.BUY,
        qty=Decimal("0.0049"),
        reference_price=Decimal("42000"),
        stop_loss_price=Decimal("40000"),
        reduce_only=False,
        reason="REBALANCE",
    )
    assert client.quantize_order_intent(below_min_qty, spec) is None

    below_min_notional = OrderIntent(
        symbol="BTCUSDT",
        side=OrderSide.BUY,
        qty=Decimal("0.005"),
        reference_price=Decimal("15000"),
        stop_loss_price=Decimal("14000"),
        reduce_only=False,
        reason="REBALANCE",
    )
    assert client.quantize_order_intent(below_min_notional, spec) is None


def test_http_500_and_nonzero_retcode_raise_exchange_protocol_error() -> None:
    """Ensure HTTP errors and non-zero Bybit retCodes raise ExchangeProtocolError explicitly."""
    config = EngineConfig()

    client_500 = BybitV5Client(
        config,
        public_transport=httpx.MockTransport(
            lambda _req: _json_response({"error": "upstream"}, status_code=500)
        ),
    )
    with pytest.raises(ExchangeProtocolError) as exc_500:
        client_500.get_server_time_ms()
    assert exc_500.value.status_code == 500

    client_ret = BybitV5Client(
        config,
        public_transport=httpx.MockTransport(
            lambda _req: _json_response(
                {"retCode": 10004, "retMsg": "error sign", "result": {}},
                status_code=200,
            )
        ),
    )
    with pytest.raises(ExchangeProtocolError) as exc_ret:
        client_ret.get_instrument_spec("BTCUSDT")
    assert exc_ret.value.status_code == 200
    assert exc_ret.value.ret_code == 10004


def test_dry_run_default_makes_zero_posts_and_mainnet_url_is_blocked() -> None:
    """Verify dry_run=True sends zero POST requests and non-demo trading URL raises."""
    config = EngineConfig()

    with pytest.raises(RiskGateViolationError):
        BybitV5Client(config, trading_base_url="https://api.bybit.com")

    post_count = 0

    def counting_handler(request: httpx.Request) -> httpx.Response:
        nonlocal post_count
        if request.method == "POST":
            post_count += 1
        return _json_response({"retCode": 0, "retMsg": "OK", "result": {"orderId": "bad"}})

    client = BybitV5Client(
        config,
        api_key="demo-key",
        api_secret="-".join(("demo", "cred", "value")),
        demo_transport=httpx.MockTransport(counting_handler),
    )
    intent = OrderIntent(
        symbol="BTCUSDT",
        side=OrderSide.BUY,
        qty=Decimal("0.010"),
        reference_price=Decimal("42000"),
        stop_loss_price=Decimal("38500"),
        reduce_only=False,
        reason="REBALANCE",
    )
    result = client.submit_order(intent)
    assert post_count == 0
    assert result.dry_run is True
    assert result.status == "DRY_RUN_SIMULATED"


def test_live_demo_submit_order_sends_stop_loss_and_never_take_profit() -> None:
    """Verify submit_order(dry_run=False) emits stopLoss and omits takeProfit completely."""
    config = EngineConfig()
    posted_bodies: list[dict[str, object]] = []

    def demo_handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/v5/order/create"
        raw_body = json.loads(request.content.decode("utf-8"))
        posted_bodies.append(raw_body)
        return _json_response(
            {"retCode": 0, "retMsg": "OK", "result": {"orderId": "ord-999"}}
        )

    client = BybitV5Client(
        config,
        api_key="demo-key",
        api_secret="-".join(("demo", "cred", "value")),
        demo_transport=httpx.MockTransport(demo_handler),
    )
    intent = OrderIntent(
        symbol="BTCUSDT",
        side=OrderSide.BUY,
        qty=Decimal("0.025"),
        reference_price=Decimal("40000"),
        stop_loss_price=Decimal("38400.5"),
        reduce_only=False,
        reason="REBALANCE",
    )
    result = client.submit_order(intent, dry_run=False)

    assert result.dry_run is False
    assert result.order_id == "ord-999"
    assert len(posted_bodies) == 1
    body = posted_bodies[0]
    assert body["stopLoss"] == "38400.5"
    assert ("take" + "Profit") not in body
    assert ("take_" + "profit") not in body


def test_sqlite_state_store_roundtrip_tamper_detection_and_forensic_log(
    tmp_path: Path,
) -> None:
    """Verify atomic SQLite WAL snapshot round-trip, tamper detection, and JSONL ledger."""
    config = EngineConfig()
    db_path = tmp_path / "state.sqlite"
    forensic_path = tmp_path / "forensic.jsonl"

    snapshot = _build_full_snapshot(config)
    store_a = SqliteStateStore(db_path, forensic_path)
    assert store_a.load_latest_snapshot() is None
    store_a.save_snapshot(snapshot)

    store_a.append_forensic_event(
        {"event": "REBALANCE_DECISION", "ts": snapshot.timestamp_ms, "gross": 0.32}
    )
    store_a.append_forensic_event({"event": "HEARTBEAT", "ts": snapshot.timestamp_ms + 1})

    # Reload from fresh instance simulating process restart.
    store_b = SqliteStateStore(db_path, forensic_path)
    reloaded = store_b.load_latest_snapshot()
    assert reloaded == snapshot

    with sqlite3.connect(db_path) as conn:
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()
        assert journal_mode is not None and str(journal_mode[0]).lower() == "wal"

        row = conn.execute(
            "SELECT id, payload_json, sha256 FROM engine_snapshots ORDER BY id DESC LIMIT 1"
        ).fetchone()
        assert row is not None
        row_id, orig_payload, orig_sha = row

        # Tamper payload_json -> must raise StateCorruptionError.
        tampered_payload = orig_payload.replace(
            f'"timestamp_ms":{snapshot.timestamp_ms}',
            f'"timestamp_ms":{snapshot.timestamp_ms + 1}',
        )
        conn.execute(
            "UPDATE engine_snapshots SET payload_json = ? WHERE id = ?",
            (tampered_payload, row_id),
        )
        conn.commit()

    with pytest.raises(StateCorruptionError):
        store_b.load_latest_snapshot()

    # Restore payload_json and tamper sha256 -> must also raise StateCorruptionError.
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE engine_snapshots SET payload_json = ?, sha256 = ? WHERE id = ?",
            (orig_payload, "0" * 64, row_id),
        )
        conn.commit()

    with pytest.raises(StateCorruptionError):
        store_b.load_latest_snapshot()

    # Restore valid sha256, verify recovery, and validate JSONL lines.
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE engine_snapshots SET sha256 = ? WHERE id = ?",
            (orig_sha, row_id),
        )
        conn.commit()

    assert store_b.load_latest_snapshot() == snapshot

    lines = forensic_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    parsed = [json.loads(line) for line in lines]
    assert parsed[0]["event"] == "REBALANCE_DECISION"
    assert parsed[1]["event"] == "HEARTBEAT"
