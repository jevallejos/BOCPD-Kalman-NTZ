"""Adversarial Phase 1.1 Bybit V5 trading-stop synchronization & safety tests."""

import hashlib
import hmac
import json
import math
from collections.abc import Callable
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import cast

import httpx
import pytest

from bocpd_kalman_ntz.app.runner import run_single_cycle
from bocpd_kalman_ntz.domain import (
    BaselineAssetState,
    BocpdState,
    CandleBar,
    CovarianceState,
    EngineConfig,
    EngineSnapshot,
    ExchangeProtocolError,
    InstrumentSpec,
    KalmanState,
    OrderSide,
    PortfolioDecision,
    PositionSnapshot,
    RebalanceAction,
    RiskGateViolationError,
    TradingStopSyncResult,
    VolatilityState,
    VolatilityStep,
)
from bocpd_kalman_ntz.engine import (
    compute_ntz_band,
    compute_portfolio_decision,
    initial_baseline_state,
)
from bocpd_kalman_ntz.infra import BybitV5Client, SqliteStateStore
from bocpd_kalman_ntz.math import (
    initial_bocpd_state,
    update_bocpd,
    update_kalman_trend,
    update_volatility,
)

# 2023-11-15T08:00:00Z — exact UTC 08:00 4H boundary close timestamp.
_UTC_0800_CLOSE_MS = 1_700_035_200_000
_DEMO_API_KEY = "-".join(("demo", "key", "phase11"))
_DEMO_API_SECRET = "-".join(("demo", "signing", "secret", "phase11"))

CapturedPost = tuple[str, dict[str, object], dict[str, str]]
StopResponseFn = Callable[[dict[str, object]], httpx.Response]


def _json_response(payload: dict[str, object], status_code: int = 200) -> httpx.Response:
    return httpx.Response(status_code=status_code, json=payload)


def _default_specs(eth_override: InstrumentSpec | None = None) -> dict[str, InstrumentSpec]:
    eth_spec = eth_override or InstrumentSpec(
        symbol="ETHUSDT",
        tick_size=Decimal("0.01"),
        qty_step=Decimal("0.01"),
        min_order_qty=Decimal("0.01"),
        max_order_qty=Decimal("500"),
        min_notional_value=Decimal("5"),
        funding_interval_minutes=480,
    )
    return {
        "BTCUSDT": InstrumentSpec(
            symbol="BTCUSDT",
            tick_size=Decimal("0.1"),
            qty_step=Decimal("0.001"),
            min_order_qty=Decimal("0.001"),
            max_order_qty=Decimal("100"),
            min_notional_value=Decimal("5"),
            funding_interval_minutes=480,
        ),
        "ETHUSDT": eth_spec,
        "SOLUSDT": InstrumentSpec(
            symbol="SOLUSDT",
            tick_size=Decimal("0.01"),
            qty_step=Decimal("0.1"),
            min_order_qty=Decimal("0.1"),
            max_order_qty=Decimal("2000"),
            min_notional_value=Decimal("5"),
            funding_interval_minutes=480,
        ),
    }


def _spec_payload(spec: InstrumentSpec) -> dict[str, object]:
    return {
        "symbol": spec.symbol,
        "priceFilter": {"tickSize": str(spec.tick_size)},
        "lotSizeFilter": {
            "qtyStep": str(spec.qty_step),
            "minOrderQty": str(spec.min_order_qty),
            "maxOrderQty": str(spec.max_order_qty),
            "minNotionalValue": str(spec.min_notional_value),
        },
        "fundingInterval": spec.funding_interval_minutes,
    }


def _build_eth_snapshot_and_bars(
    config: EngineConfig,
    close_time_ms: int,
    eth_close: float,
    eth_sigma_prev: float,
    eth_v_prev: float,
    eth_p22_prev: float,
    eth_prev_weight: float,
    eth_prev_target_weight: float,
    eth_sigma_w_sq: float | None = None,
) -> tuple[EngineSnapshot, dict[str, list[CandleBar]]]:
    """Create a deterministic snapshot and 3 closed bars ending at close_time_ms."""
    step_ms = config.interval_ms
    t_snap_ms = close_time_ms - step_ms
    closes = {"BTCUSDT": 60_000.0, "ETHUSDT": eth_close, "SOLUSDT": 150.0}

    bars_by_sym: dict[str, list[CandleBar]] = {}
    for sym in config.symbols:
        px = closes[sym]
        sym_bars: list[CandleBar] = []
        for offset in (-2, -1, 0):
            open_ms = t_snap_ms + offset * step_ms
            sym_bars.append(
                CandleBar(
                    symbol=sym,
                    open_time_ms=open_ms,
                    close_time_ms=open_ms + step_ms,
                    open=px,
                    high=px * 1.002,
                    low=px * 0.998,
                    close=px,
                    volume=1_000.0,
                    turnover=px * 1_000.0,
                )
            )
        bars_by_sym[sym] = sym_bars

    vol_states: dict[str, VolatilityState] = {
        "BTCUSDT": VolatilityState(sigma=0.015, last_close=closes["BTCUSDT"], step_count=60),
        "ETHUSDT": VolatilityState(sigma=eth_sigma_prev, last_close=eth_close, step_count=60),
        "SOLUSDT": VolatilityState(sigma=0.015, last_close=closes["SOLUSDT"], step_count=60),
    }
    bocpd_states: dict[str, BocpdState] = {
        sym: initial_bocpd_state(config) for sym in config.symbols
    }
    kalman_states: dict[str, KalmanState] = {
        "BTCUSDT": KalmanState(
            x_hat=math.log(closes["BTCUSDT"]),
            v_hat=0.0,
            cov=((1e-4, 0.0), (0.0, 1e-4)),
            step_count=60,
        ),
        "ETHUSDT": KalmanState(
            x_hat=math.log(eth_close) - eth_v_prev,
            v_hat=eth_v_prev,
            cov=((1e-4, 0.0), (0.0, eth_p22_prev)),
            step_count=60,
        ),
        "SOLUSDT": KalmanState(
            x_hat=math.log(closes["SOLUSDT"]),
            v_hat=0.0,
            cov=((1e-4, 0.0), (0.0, 1e-4)),
            step_count=60,
        ),
    }
    cov_state = CovarianceState(
        symbols=config.symbols,
        matrix=(
            (0.015 * 0.015, 0.0, 0.0),
            (0.0, eth_sigma_prev * eth_sigma_prev, 0.0),
            (0.0, 0.0, 0.015 * 0.015),
        ),
        step_count=60,
    )
    baseline_states: dict[str, BaselineAssetState] = {
        sym: initial_baseline_state(sym) for sym in config.symbols
    }
    sw2_eth = config.sigma_w_sq_init if eth_sigma_w_sq is None else eth_sigma_w_sq

    snapshot = EngineSnapshot(
        timestamp_ms=t_snap_ms,
        volatility_states=vol_states,
        bocpd_states=bocpd_states,
        kalman_states=kalman_states,
        covariance_state=cov_state,
        funding_ewmas={sym: 0.0 for sym in config.symbols},
        current_weights={"BTCUSDT": 0.0, "ETHUSDT": eth_prev_weight, "SOLUSDT": 0.0},
        target_weights={"BTCUSDT": 0.0, "ETHUSDT": eth_prev_target_weight, "SOLUSDT": 0.0},
        sigma_w_sq={
            "BTCUSDT": config.sigma_w_sq_init,
            "ETHUSDT": sw2_eth,
            "SOLUSDT": config.sigma_w_sq_init,
        },
        baseline_states=baseline_states,
        baseline_weights={sym: 0.0 for sym in config.symbols},
    )
    return snapshot, bars_by_sym


def _calibrate_p22_for_target_weight(
    config: EngineConfig,
    eth_close: float,
    eth_sigma_prev: float,
    eth_v_prev: float,
    desired_target_weight: float,
) -> tuple[float, float]:
    """Find p22_prev via monotonic bisection so 1-step w_raw matches desired_target_weight."""
    v_step = update_volatility(
        VolatilityState(sigma=eth_sigma_prev, last_close=eth_close, step_count=60),
        eth_close,
        config,
    )
    bocpd_st = update_bocpd(initial_bocpd_state(config), v_step.z_score, config)
    delta_t = compute_ntz_band(
        config.c_eff,
        config.sigma_w_sq_min,
        config.risk_aversion_gamma,
        v_step.sigma_curr,
        config,
    )
    sigma_ann = v_step.sigma_curr * math.sqrt(float(config.bars_per_year))

    def eval_w(p22_candidate: float) -> float:
        ks = KalmanState(
            x_hat=math.log(eth_close) - eth_v_prev,
            v_hat=eth_v_prev,
            cov=((1e-4, 0.0), (0.0, p22_candidate)),
            step_count=60,
        )
        ks_post = update_kalman_trend(ks, eth_close, v_step.sigma_prev, bocpd_st.p_cp, config)
        t_stat = ks_post.v_hat / math.sqrt(max(ks_post.p22, config.eps))
        psi = math.tanh(t_stat / config.tau_z)
        return psi * (config.sigma_target / sigma_ann)

    lo = 1e-8
    hi = 1e-2
    w_lo = eval_w(lo)
    w_hi = eval_w(hi)
    if not (min(w_lo, w_hi) <= desired_target_weight <= max(w_lo, w_hi)):
        raise AssertionError(
            f"Target weight {desired_target_weight} outside bracket [{w_lo}, {w_hi}]."
        )

    for _ in range(80):
        mid = 0.5 * (lo + hi)
        w_mid = eval_w(mid)
        if (w_mid < desired_target_weight) == (w_lo < w_hi):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi), delta_t


def _make_mock_bybit_client(
    config: EngineConfig,
    server_now_ms: int,
    klines_by_sym: dict[str, list[CandleBar]],
    specs_by_sym: dict[str, InstrumentSpec],
    equity_str: str,
    positions_list: list[dict[str, object]],
    stop_response_fn: StopResponseFn | None = None,
    with_credentials: bool = True,
) -> tuple[BybitV5Client, list[CapturedPost], list[CapturedPost]]:
    """Build BybitV5Client backed by deterministic MockTransports capturing all POSTs."""
    posted_stops: list[CapturedPost] = []
    posted_orders: list[CapturedPost] = []

    def public_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v5/market/time":
            return _json_response(
                {
                    "retCode": 0,
                    "retMsg": "OK",
                    "result": {"timeNano": str(server_now_ms * 1_000_000)},
                }
            )
        if path == "/v5/market/instruments-info":
            sym = request.url.params.get("symbol", "")
            return _json_response(
                {
                    "retCode": 0,
                    "retMsg": "OK",
                    "result": {"list": [_spec_payload(specs_by_sym[sym])]},
                }
            )
        if path == "/v5/market/kline":
            sym = request.url.params.get("symbol", "")
            start_ms = int(request.url.params["start"])
            end_ms = int(request.url.params["end"])
            rows = [
                [
                    str(b.open_time_ms),
                    str(b.open),
                    str(b.high),
                    str(b.low),
                    str(b.close),
                    str(b.volume),
                    str(b.turnover),
                ]
                for b in reversed(klines_by_sym[sym])
                if start_ms <= b.open_time_ms <= end_ms
            ]
            return _json_response({"retCode": 0, "retMsg": "OK", "result": {"list": rows}})
        if path == "/v5/market/funding/history":
            return _json_response({"retCode": 0, "retMsg": "OK", "result": {"list": []}})
        return _json_response({"retCode": 1, "retMsg": f"unexpected {path}"}, status_code=404)

    def demo_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v5/account/wallet-balance":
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
                                        "equity": equity_str,
                                        "walletBalance": equity_str,
                                        "availableToWithdraw": equity_str,
                                    }
                                ]
                            }
                        ]
                    },
                }
            )
        if path == "/v5/position/list":
            return _json_response(
                {
                    "retCode": 0,
                    "retMsg": "OK",
                    "result": {"list": positions_list, "nextPageCursor": ""},
                }
            )
        if path == "/v5/order/create":
            raw_text = request.content.decode("utf-8")
            parsed = cast(dict[str, object], json.loads(raw_text))
            posted_orders.append((raw_text, parsed, dict(request.headers)))
            return _json_response(
                {
                    "retCode": 0,
                    "retMsg": "OK",
                    "result": {"orderId": f"demo-ord-{len(posted_orders)}"},
                }
            )
        if path == "/v5/position/trading-stop":
            raw_text = request.content.decode("utf-8")
            parsed = cast(dict[str, object], json.loads(raw_text))
            posted_stops.append((raw_text, parsed, dict(request.headers)))
            if stop_response_fn is not None:
                return stop_response_fn(parsed)
            return _json_response({"retCode": 0, "retMsg": "OK", "result": {}})
        return _json_response({"retCode": 1, "retMsg": f"unexpected {path}"}, status_code=404)

    client = BybitV5Client(
        config,
        api_key=_DEMO_API_KEY if with_credentials else None,
        api_secret=_DEMO_API_SECRET if with_credentials else None,
        public_transport=httpx.MockTransport(public_handler),
        demo_transport=httpx.MockTransport(demo_handler),
    )
    return client, posted_stops, posted_orders


def _verify_hmac_sha256_headers(
    headers: dict[str, str],
    api_key: str,
    api_secret: str,
    raw_body: str,
) -> None:
    norm = {k.lower(): v for k, v in headers.items()}
    prehash = f"{norm['x-bapi-timestamp']}{api_key}{norm['x-bapi-recv-window']}{raw_body}"
    expected_sig = hmac.new(
        api_secret.encode("utf-8"),
        prehash.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    assert norm["x-bapi-sign"] == expected_sig
    assert norm["x-bapi-api-key"] == api_key
    assert norm["x-bapi-sign-type"] == "2"


def _read_forensic_events(path: Path) -> list[dict[str, object]]:
    return [
        cast(dict[str, object], json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def _eth_short_0800_live_weight(equity_str: str = "150000") -> float:
    return float((Decimal("-0.59") * Decimal("1664.64")) / Decimal(equity_str))


def _eth_short_position_dict(
    stop_loss: str = "1755.11",
    mark_price: str = "1664.64",
    side: str = "Sell",
    size: str = "0.59",
    leverage: str = "1",
    position_idx: int = 0,
) -> dict[str, object]:
    return {
        "symbol": "ETHUSDT",
        "side": side,
        "size": size,
        "avgPrice": "1660.00",
        "markPrice": mark_price,
        "stopLoss": stop_loss,
        "unrealisedPnl": "-2.7376",
        "leverage": leverage,
        "positionIdx": position_idx,
    }


# ---------------------------------------------------------------------------
# 1. HOLD_NTZ Sync Above 25 bps Dead-Band
# ---------------------------------------------------------------------------


def test_hold_ntz_syncs_trading_stop_above_deadband(tmp_path: Path) -> None:
    """Replicate 08:00 UTC ETHUSDT short scenario and verify signed trading-stop sync."""
    config = EngineConfig()
    eth_close = 1664.64
    sigma_prev = math.log(1765.8835 / eth_close) / 4.5
    live_w_eth = _eth_short_0800_live_weight("150000")

    snapshot, bars_by_sym = _build_eth_snapshot_and_bars(
        config=config,
        close_time_ms=_UTC_0800_CLOSE_MS,
        eth_close=eth_close,
        eth_sigma_prev=sigma_prev,
        eth_v_prev=-0.0002 / config.phi,
        eth_p22_prev=1e-4,
        eth_prev_weight=live_w_eth,
        eth_prev_target_weight=live_w_eth,
    )

    db_path = tmp_path / "sync_above.sqlite"
    forensic_path = tmp_path / "sync_above.jsonl"
    store = SqliteStateStore(db_path, forensic_path)
    store.save_snapshot(snapshot)

    client, posted_stops, posted_orders = _make_mock_bybit_client(
        config=config,
        server_now_ms=_UTC_0800_CLOSE_MS + 15_000,
        klines_by_sym=bars_by_sym,
        specs_by_sym=_default_specs(),
        equity_str="150000",
        positions_list=[_eth_short_position_dict(stop_loss="1755.11", mark_price="1664.64")],
    )

    decision = run_single_cycle(
        market_client=client,
        execution_client=client,
        store=store,
        config=config,
        confirm_demo_orders=True,
    )

    assert decision.actions["ETHUSDT"] == RebalanceAction.HOLD_NTZ
    assert decision.hard_stop_prices["ETHUSDT"] == pytest.approx(1765.8835, rel=0.0, abs=1e-9)
    assert len(posted_orders) == 0
    assert len(posted_stops) == 1

    raw_body, body, hdrs = posted_stops[0]
    assert ": " not in raw_body
    assert ", " not in raw_body
    assert body == {
        "category": "linear",
        "symbol": "ETHUSDT",
        "stopLoss": "1765.89",
        "slTriggerBy": "MarkPrice",
        "tpslMode": "Full",
        "positionIdx": 0,
    }
    assert ("take" + "Profit") not in body
    assert ("take_" + "profit") not in body
    _verify_hmac_sha256_headers(hdrs, _DEMO_API_KEY, _DEMO_API_SECRET, raw_body)

    events = _read_forensic_events(forensic_path)
    sync_events = [evt for evt in events if evt.get("event") == "TRADING_STOP_SYNCED"]
    assert len(sync_events) == 1
    sync_evt = sync_events[0]
    expected_rel_diff = (1765.89 - 1755.11) / 1755.11
    assert sync_evt["symbol"] == "ETHUSDT"
    assert sync_evt["status"] == "UPDATED"
    assert sync_evt["prev_stop_loss"] == "1755.11"
    assert sync_evt["new_stop_loss"] == "1765.89"
    assert sync_evt["rel_diff"] == pytest.approx(expected_rel_diff, rel=0.0, abs=1e-12)

    cycle_events = [evt for evt in events if evt.get("event") == "CYCLE_EXECUTED"]
    assert len(cycle_events) == 1
    stop_syncs = cast(list[dict[str, object]], cycle_events[0]["stop_syncs"])
    assert len(stop_syncs) == 1
    assert stop_syncs[0]["symbol"] == "ETHUSDT"
    assert stop_syncs[0]["status"] == "UPDATED"
    assert stop_syncs[0]["prev_stop_loss"] == "1755.11"
    assert (
        stop_syncs[0].get("target_stop_loss") or stop_syncs[0].get("new_stop_loss")
    ) == "1765.89"
    assert stop_syncs[0]["rel_diff"] == pytest.approx(expected_rel_diff, rel=0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 2. Dead-Band Suppression Below 25 bps
# ---------------------------------------------------------------------------


def test_deadband_suppresses_trading_stop_update_below_25bps(tmp_path: Path) -> None:
    """Suppress trading-stop POST when stop divergence (19.1 bps) is below 25 bps dead-band."""
    config = EngineConfig()
    eth_close = 1664.64
    sigma_prev = math.log(1769.2639 / eth_close) / 4.5
    live_w_eth = _eth_short_0800_live_weight("150000")

    snapshot, bars_by_sym = _build_eth_snapshot_and_bars(
        config=config,
        close_time_ms=_UTC_0800_CLOSE_MS,
        eth_close=eth_close,
        eth_sigma_prev=sigma_prev,
        eth_v_prev=-0.0002 / config.phi,
        eth_p22_prev=1e-4,
        eth_prev_weight=live_w_eth,
        eth_prev_target_weight=live_w_eth,
    )

    forensic_path = tmp_path / "deadband.jsonl"
    store = SqliteStateStore(tmp_path / "deadband.sqlite", forensic_path)
    store.save_snapshot(snapshot)

    client, posted_stops, posted_orders = _make_mock_bybit_client(
        config=config,
        server_now_ms=_UTC_0800_CLOSE_MS + 15_000,
        klines_by_sym=bars_by_sym,
        specs_by_sym=_default_specs(),
        equity_str="150000",
        positions_list=[_eth_short_position_dict(stop_loss="1765.89", mark_price="1664.64")],
    )

    decision = run_single_cycle(
        market_client=client,
        execution_client=client,
        store=store,
        config=config,
        confirm_demo_orders=True,
    )

    assert decision.actions["ETHUSDT"] == RebalanceAction.HOLD_NTZ
    assert decision.hard_stop_prices["ETHUSDT"] == pytest.approx(1769.2639, rel=0.0, abs=1e-9)
    assert len(posted_stops) == 0
    assert len(posted_orders) == 0

    events = _read_forensic_events(forensic_path)
    assert [evt for evt in events if evt.get("event") == "TRADING_STOP_SYNCED"] == []
    cycle_events = [evt for evt in events if evt.get("event") == "CYCLE_EXECUTED"]
    assert len(cycle_events) == 1
    assert cycle_events[0]["stop_syncs"] == []


# ---------------------------------------------------------------------------
# 3. Missing Stop-Loss Parsing & Dead-Band Bypass
# ---------------------------------------------------------------------------


def test_missing_stop_loss_bypasses_deadband_and_syncs(tmp_path: Path) -> None:
    """Verify get_positions parses '', '0', '0.00' as None and missing stop bypasses dead-band."""
    config = EngineConfig()
    eth_close = 1664.64
    sigma_prev = math.log(1765.8835 / eth_close) / 4.5
    live_w_eth = _eth_short_0800_live_weight("150000")

    parse_positions_payload = [
        {
            "symbol": "BTCUSDT",
            "side": "Buy",
            "size": "0.02",
            "avgPrice": "60000.0",
            "markPrice": "60100.5",
            "stopLoss": "",
            "unrealisedPnl": "2.01",
            "leverage": "2",
            "positionIdx": 0,
        },
        {
            "symbol": "ETHUSDT",
            "side": "Sell",
            "size": "0.59",
            "avgPrice": "1660.0",
            "markPrice": "1664.64",
            "stopLoss": "0",
            "unrealisedPnl": "-2.74",
            "leverage": "1",
            "positionIdx": 1,
        },
        {
            "symbol": "SOLUSDT",
            "side": "Buy",
            "size": "1.5",
            "avgPrice": "150.0",
            "markPrice": "151.25",
            "stopLoss": "0.00",
            "unrealisedPnl": "1.88",
            "leverage": "3",
            "positionIdx": 2,
        },
    ]

    snapshot, bars_by_sym = _build_eth_snapshot_and_bars(
        config=config,
        close_time_ms=_UTC_0800_CLOSE_MS,
        eth_close=eth_close,
        eth_sigma_prev=sigma_prev,
        eth_v_prev=-0.0002 / config.phi,
        eth_p22_prev=1e-4,
        eth_prev_weight=live_w_eth,
        eth_prev_target_weight=live_w_eth,
    )

    parse_client, _, _ = _make_mock_bybit_client(
        config=config,
        server_now_ms=_UTC_0800_CLOSE_MS + 15_000,
        klines_by_sym=bars_by_sym,
        specs_by_sym=_default_specs(),
        equity_str="150000",
        positions_list=parse_positions_payload,
    )
    parsed_positions = parse_client.get_positions(config.symbols)
    assert parsed_positions["BTCUSDT"].stop_loss is None
    assert parsed_positions["BTCUSDT"].stop_loss_price is None
    assert parsed_positions["BTCUSDT"].mark_price == Decimal("60100.5")
    assert parsed_positions["BTCUSDT"].leverage == Decimal("2")
    assert parsed_positions["BTCUSDT"].position_idx == 0

    assert parsed_positions["ETHUSDT"].stop_loss is None
    assert parsed_positions["ETHUSDT"].stop_loss_price is None
    assert parsed_positions["ETHUSDT"].mark_price == Decimal("1664.64")
    assert parsed_positions["ETHUSDT"].leverage == Decimal("1")
    assert parsed_positions["ETHUSDT"].position_idx == 1

    assert parsed_positions["SOLUSDT"].stop_loss is None
    assert parsed_positions["SOLUSDT"].stop_loss_price is None
    assert parsed_positions["SOLUSDT"].mark_price == Decimal("151.25")
    assert parsed_positions["SOLUSDT"].leverage == Decimal("3")
    assert parsed_positions["SOLUSDT"].position_idx == 2

    forensic_path = tmp_path / "missing_sl.jsonl"
    store = SqliteStateStore(tmp_path / "missing_sl.sqlite", forensic_path)
    store.save_snapshot(snapshot)

    client, posted_stops, posted_orders = _make_mock_bybit_client(
        config=config,
        server_now_ms=_UTC_0800_CLOSE_MS + 15_000,
        klines_by_sym=bars_by_sym,
        specs_by_sym=_default_specs(),
        equity_str="150000",
        positions_list=[_eth_short_position_dict(stop_loss="", mark_price="1664.64")],
    )

    decision = run_single_cycle(
        market_client=client,
        execution_client=client,
        store=store,
        config=config,
        confirm_demo_orders=True,
    )

    assert decision.actions["ETHUSDT"] == RebalanceAction.HOLD_NTZ
    assert len(posted_orders) == 0
    assert len(posted_stops) == 1
    assert posted_stops[0][1]["stopLoss"] == "1765.89"

    events = _read_forensic_events(forensic_path)
    sync_events = [evt for evt in events if evt.get("event") == "TRADING_STOP_SYNCED"]
    assert len(sync_events) == 1
    assert sync_events[0]["status"] == "UPDATED"
    assert sync_events[0]["prev_stop_loss"] is None
    assert sync_events[0]["new_stop_loss"] == "1765.89"
    assert sync_events[0]["rel_diff"] is None

    cycle_events = [evt for evt in events if evt.get("event") == "CYCLE_EXECUTED"]
    assert len(cycle_events) == 1
    stop_syncs = cast(list[dict[str, object]], cycle_events[0]["stop_syncs"])
    assert len(stop_syncs) == 1
    assert stop_syncs[0]["prev_stop_loss"] is None
    assert stop_syncs[0]["rel_diff"] is None


# ---------------------------------------------------------------------------
# 4. Bybit retCode 34040 vs 10001 and HTTP 500
# ---------------------------------------------------------------------------


def test_trading_stop_retcode_34040_vs_10001_and_http_500(tmp_path: Path) -> None:
    """Verify retCode 34040 returns UNCHANGED_34040 while 10001 and HTTP 500 raise."""
    config = EngineConfig()
    specs = _default_specs()
    eth_spec = specs["ETHUSDT"]

    def make_direct_client(handler: StopResponseFn) -> BybitV5Client:
        def demo_handler(request: httpx.Request) -> httpx.Response:
            assert request.method == "POST"
            assert request.url.path == "/v5/position/trading-stop"
            body = cast(dict[str, object], json.loads(request.content.decode("utf-8")))
            return handler(body)

        return BybitV5Client(
            config,
            api_key=_DEMO_API_KEY,
            api_secret=_DEMO_API_SECRET,
            demo_transport=httpx.MockTransport(demo_handler),
        )

    client_34040 = make_direct_client(
        lambda _body: _json_response({"retCode": 34040, "retMsg": "not modified", "result": {}})
    )
    res_34040 = client_34040.set_trading_stop(
        symbol="ETHUSDT",
        side=OrderSide.SELL,
        stop_loss_price=Decimal("1765.8835"),
        spec=eth_spec,
        prev_stop_loss=Decimal("1755.11"),
        mark_price=Decimal("1664.64"),
        position_idx=0,
        dry_run=False,
    )
    assert isinstance(res_34040, TradingStopSyncResult)
    assert res_34040.symbol == "ETHUSDT"
    assert res_34040.side == OrderSide.SELL
    assert res_34040.prev_stop_loss == Decimal("1755.11")
    assert res_34040.target_stop_loss == Decimal("1765.89")
    assert res_34040.rel_diff == pytest.approx(
        (1765.89 - 1755.11) / 1755.11, rel=0.0, abs=1e-12
    )
    assert res_34040.status == "UNCHANGED_34040"
    assert res_34040.dry_run is False

    client_10001 = make_direct_client(
        lambda _body: _json_response({"retCode": 10001, "retMsg": "params error", "result": {}})
    )
    with pytest.raises(ExchangeProtocolError) as exc_10001:
        client_10001.set_trading_stop(
            symbol="ETHUSDT",
            side=OrderSide.SELL,
            stop_loss_price=Decimal("1765.8835"),
            spec=eth_spec,
            prev_stop_loss=Decimal("1755.11"),
            mark_price=Decimal("1664.64"),
            dry_run=False,
        )
    assert exc_10001.value.ret_code == 10001
    assert exc_10001.value.status_code == 200
    assert exc_10001.value.endpoint == "/v5/position/trading-stop"

    client_500 = make_direct_client(
        lambda _body: _json_response({"error": "upstream"}, status_code=500)
    )
    with pytest.raises(ExchangeProtocolError) as exc_500:
        client_500.set_trading_stop(
            symbol="ETHUSDT",
            side=OrderSide.SELL,
            stop_loss_price=Decimal("1765.8835"),
            spec=eth_spec,
            prev_stop_loss=Decimal("1755.11"),
            mark_price=Decimal("1664.64"),
            dry_run=False,
        )
    assert exc_500.value.status_code == 500
    assert exc_500.value.endpoint == "/v5/position/trading-stop"

    # End-to-end verification via run_single_cycle with retCode=34040.
    eth_close = 1664.64
    sigma_prev = math.log(1765.8835 / eth_close) / 4.5
    live_w_eth = _eth_short_0800_live_weight("150000")
    snapshot, bars_by_sym = _build_eth_snapshot_and_bars(
        config=config,
        close_time_ms=_UTC_0800_CLOSE_MS,
        eth_close=eth_close,
        eth_sigma_prev=sigma_prev,
        eth_v_prev=-0.0002 / config.phi,
        eth_p22_prev=1e-4,
        eth_prev_weight=live_w_eth,
        eth_prev_target_weight=live_w_eth,
    )
    forensic_path = tmp_path / "ret34040.jsonl"
    store = SqliteStateStore(tmp_path / "ret34040.sqlite", forensic_path)
    store.save_snapshot(snapshot)

    runner_client, posted_stops, posted_orders = _make_mock_bybit_client(
        config=config,
        server_now_ms=_UTC_0800_CLOSE_MS + 15_000,
        klines_by_sym=bars_by_sym,
        specs_by_sym=specs,
        equity_str="150000",
        positions_list=[_eth_short_position_dict(stop_loss="1755.11", mark_price="1664.64")],
        stop_response_fn=lambda _body: _json_response(
            {"retCode": 34040, "retMsg": "not modified", "result": {}}
        ),
    )

    decision = run_single_cycle(
        market_client=runner_client,
        execution_client=runner_client,
        store=store,
        config=config,
        confirm_demo_orders=True,
    )

    assert decision.actions["ETHUSDT"] == RebalanceAction.HOLD_NTZ
    assert len(posted_stops) == 1
    assert len(posted_orders) == 0

    events = _read_forensic_events(forensic_path)
    sync_events = [evt for evt in events if evt.get("event") == "TRADING_STOP_SYNCED"]
    assert len(sync_events) == 1
    assert sync_events[0]["status"] == "UNCHANGED_34040"
    cycle_events = [evt for evt in events if evt.get("event") == "CYCLE_EXECUTED"]
    assert len(cycle_events) == 1
    stop_syncs = cast(list[dict[str, object]], cycle_events[0]["stop_syncs"])
    assert len(stop_syncs) == 1
    assert stop_syncs[0]["status"] == "UNCHANGED_34040"


# ---------------------------------------------------------------------------
# 5. MarkPrice Geometry Guard & Emergency Reduce-Only Close
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    (
        "pos_side",
        "eth_close",
        "raw_stop",
        "expected_q_sl",
        "mark_price_str",
        "live_sl_str",
        "expected_close_side",
    ),
    [
        # Buy: target_sl > mark_price (1600.00 > 1595.00), live_sl within 25 bps deadband.
        (OrderSide.BUY, 1700.0, 1600.004, "1600.00", "1595.00", "1599.00", "Sell"),
        # Buy: exact boundary target_sl == mark_price (1600.00 == 1600.00).
        (OrderSide.BUY, 1700.0, 1600.004, "1600.00", "1600.00", "1599.00", "Sell"),
        # Sell: target_sl < mark_price (1700.00 < 1705.00), live_sl within 25 bps deadband.
        (OrderSide.SELL, 1600.0, 1699.996, "1700.00", "1705.00", "1701.00", "Buy"),
        # Sell: exact boundary target_sl == mark_price (1700.00 == 1700.00).
        (OrderSide.SELL, 1600.0, 1699.996, "1700.00", "1700.00", "1701.00", "Buy"),
    ],
)
def test_mark_price_geometry_guard_triggers_emergency_reduce_only_close(
    tmp_path: Path,
    pos_side: OrderSide,
    eth_close: float,
    raw_stop: float,
    expected_q_sl: str,
    mark_price_str: str,
    live_sl_str: str,
    expected_close_side: str,
) -> None:
    """Breaching MarkPrice geometry emits 0 stop POSTs and emergency reduce-only close."""
    config = EngineConfig()
    specs = _default_specs()
    sign = 1.0 if pos_side == OrderSide.BUY else -1.0
    sigma_prev = (
        math.log(eth_close / raw_stop) / 4.5
        if pos_side == OrderSide.BUY
        else math.log(raw_stop / eth_close) / 4.5
    )
    live_w_eth = sign * float((Decimal("0.59") * Decimal(str(eth_close))) / Decimal("150000"))

    snapshot, bars_by_sym = _build_eth_snapshot_and_bars(
        config=config,
        close_time_ms=_UTC_0800_CLOSE_MS,
        eth_close=eth_close,
        eth_sigma_prev=sigma_prev,
        eth_v_prev=sign * (0.0002 / config.phi),
        eth_p22_prev=1e-4,
        eth_prev_weight=live_w_eth,
        eth_prev_target_weight=live_w_eth,
    )

    forensic_path = tmp_path / "geometry.jsonl"
    store = SqliteStateStore(tmp_path / "geometry.sqlite", forensic_path)
    store.save_snapshot(snapshot)

    client, posted_stops, posted_orders = _make_mock_bybit_client(
        config=config,
        server_now_ms=_UTC_0800_CLOSE_MS + 15_000,
        klines_by_sym=bars_by_sym,
        specs_by_sym=specs,
        equity_str="150000",
        positions_list=[
            _eth_short_position_dict(
                stop_loss=live_sl_str,
                mark_price=mark_price_str,
                side=pos_side.value,
                size="0.59",
            )
        ],
    )

    # Verify direct set_trading_stop returns GEOMETRY_BREACH with 0 POSTs.
    direct_res = client.set_trading_stop(
        symbol="ETHUSDT",
        side=pos_side,
        stop_loss_price=Decimal(str(raw_stop)),
        spec=specs["ETHUSDT"],
        prev_stop_loss=Decimal(live_sl_str),
        mark_price=Decimal(mark_price_str),
        dry_run=False,
    )
    assert direct_res.status == "GEOMETRY_BREACH"
    assert direct_res.target_stop_loss == Decimal(expected_q_sl)
    assert len(posted_stops) == 0

    decision = run_single_cycle(
        market_client=client,
        execution_client=client,
        store=store,
        config=config,
        confirm_demo_orders=True,
    )

    assert len(posted_stops) == 0
    assert len(posted_orders) == 1

    _raw_ord, ord_body, _ord_hdrs = posted_orders[0]
    assert ord_body["symbol"] == "ETHUSDT"
    assert ord_body["side"] == expected_close_side
    assert Decimal(str(ord_body["qty"])) == Decimal("0.59")
    assert ord_body["reduceOnly"] is True
    assert "stopLoss" not in ord_body
    assert ("take" + "Profit") not in ord_body
    assert ("take_" + "profit") not in ord_body

    assert decision.final_weights["ETHUSDT"] == 0.0
    reloaded = store.load_latest_snapshot()
    assert reloaded is not None
    assert reloaded.current_weights["ETHUSDT"] == 0.0

    events = _read_forensic_events(forensic_path)
    breach_events = [
        evt for evt in events if evt.get("event") == "TRADING_STOP_GEOMETRY_BREACH"
    ]
    assert len(breach_events) == 1
    breach = breach_events[0]
    assert breach["symbol"] == "ETHUSDT"
    assert breach["side"] == pos_side.value
    assert breach["confirm_demo_orders"] is True
    assert breach["dry_run"] is False
    assert Decimal(str(breach["mark_price"])) == Decimal(mark_price_str)
    assert Decimal(str(breach["target_stop_loss"])) == Decimal(expected_q_sl)
    assert breach["close_time_ms"] == decision.close_time_ms

    cycle_events = [evt for evt in events if evt.get("event") == "CYCLE_EXECUTED"]
    assert len(cycle_events) == 1
    assert cast(dict[str, object], cycle_events[0]["final_weights"])["ETHUSDT"] == 0.0


# ---------------------------------------------------------------------------
# 6. Interaction With REBALANCE (Submitted vs Skipped) & BLOCKED_FRICTION_GATE
# ---------------------------------------------------------------------------


def test_rebalance_submitted_skips_redundant_sync_while_below_min_syncs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify submitted REBALANCE skips trading-stop sync, while skipped/blocked paths sync."""
    config = EngineConfig()
    eth_close = 1664.64
    sigma_prev = math.log(1765.8835 / eth_close) / 4.5
    live_w_eth = _eth_short_0800_live_weight("150000")

    # Case A: REBALANCE with live order SUBMITTED -> 1 order POST, 0 trading-stop POSTs.
    snap_a, bars_a = _build_eth_snapshot_and_bars(
        config=config,
        close_time_ms=_UTC_0800_CLOSE_MS,
        eth_close=eth_close,
        eth_sigma_prev=sigma_prev,
        eth_v_prev=-0.01 / config.phi,
        eth_p22_prev=1e-6,
        eth_prev_weight=live_w_eth,
        eth_prev_target_weight=live_w_eth,
    )
    forensic_a = tmp_path / "case_a.jsonl"
    store_a = SqliteStateStore(tmp_path / "case_a.sqlite", forensic_a)
    store_a.save_snapshot(snap_a)

    client_a, stops_a, orders_a = _make_mock_bybit_client(
        config=config,
        server_now_ms=_UTC_0800_CLOSE_MS + 15_000,
        klines_by_sym=bars_a,
        specs_by_sym=_default_specs(),
        equity_str="150000",
        positions_list=[_eth_short_position_dict(stop_loss="1755.11", mark_price="1664.64")],
    )
    dec_a = run_single_cycle(
        market_client=client_a,
        execution_client=client_a,
        store=store_a,
        config=config,
        confirm_demo_orders=True,
    )
    assert dec_a.actions["ETHUSDT"] == RebalanceAction.REBALANCE
    assert len(orders_a) == 1
    assert orders_a[0][1]["stopLoss"] == "1765.89"
    assert len(stops_a) == 0
    events_a = _read_forensic_events(forensic_a)
    assert [evt for evt in events_a if evt.get("event") == "TRADING_STOP_SYNCED"] == []
    cycle_a = next(evt for evt in events_a if evt.get("event") == "CYCLE_EXECUTED")
    assert cycle_a["stop_syncs"] == []

    # Case B: REBALANCE skipped below min_order_qty (B1) and below min_notional_value (B2).
    v_prev_b = -0.0012 / config.phi
    v_step_probe = update_volatility(
        VolatilityState(sigma=sigma_prev, last_close=eth_close, step_count=60),
        eth_close,
        config,
    )
    delta_t_min = compute_ntz_band(
        config.c_eff,
        config.sigma_w_sq_min,
        config.risk_aversion_gamma,
        v_step_probe.sigma_curr,
        config,
    )
    desired_target_w = live_w_eth - delta_t_min - 0.00005
    p22_b, _ = _calibrate_p22_for_target_weight(
        config=config,
        eth_close=eth_close,
        eth_sigma_prev=sigma_prev,
        eth_v_prev=v_prev_b,
        desired_target_weight=desired_target_w,
    )

    spec_min_qty = InstrumentSpec(
        symbol="ETHUSDT",
        tick_size=Decimal("0.01"),
        qty_step=Decimal("0.01"),
        min_order_qty=Decimal("0.01"),
        max_order_qty=Decimal("500"),
        min_notional_value=Decimal("5"),
        funding_interval_minutes=480,
    )
    spec_min_notional = InstrumentSpec(
        symbol="ETHUSDT",
        tick_size=Decimal("0.01"),
        qty_step=Decimal("0.001"),
        min_order_qty=Decimal("0.001"),
        max_order_qty=Decimal("500"),
        min_notional_value=Decimal("25"),
        funding_interval_minutes=480,
    )
    for label, eth_spec in (("min_qty", spec_min_qty), ("min_notional", spec_min_notional)):
        snap_b, bars_b = _build_eth_snapshot_and_bars(
            config=config,
            close_time_ms=_UTC_0800_CLOSE_MS,
            eth_close=eth_close,
            eth_sigma_prev=sigma_prev,
            eth_v_prev=v_prev_b,
            eth_p22_prev=p22_b,
            eth_prev_weight=live_w_eth,
            eth_prev_target_weight=desired_target_w,
            eth_sigma_w_sq=config.sigma_w_sq_min,
        )
        forensic_b = tmp_path / f"case_b_{label}.jsonl"
        store_b = SqliteStateStore(tmp_path / f"case_b_{label}.sqlite", forensic_b)
        store_b.save_snapshot(snap_b)

        client_b, stops_b, orders_b = _make_mock_bybit_client(
            config=config,
            server_now_ms=_UTC_0800_CLOSE_MS + 15_000,
            klines_by_sym=bars_b,
            specs_by_sym=_default_specs(eth_override=eth_spec),
            equity_str="150000",
            positions_list=[
                _eth_short_position_dict(stop_loss="1755.11", mark_price="1664.64")
            ],
        )
        dec_b = run_single_cycle(
            market_client=client_b,
            execution_client=client_b,
            store=store_b,
            config=config,
            confirm_demo_orders=True,
        )
        assert dec_b.actions["ETHUSDT"] == RebalanceAction.REBALANCE
        assert len(orders_b) == 0
        assert len(stops_b) == 1
        assert stops_b[0][1]["stopLoss"] == "1765.89"

        events_b = _read_forensic_events(forensic_b)
        sync_b = [evt for evt in events_b if evt.get("event") == "TRADING_STOP_SYNCED"]
        assert len(sync_b) == 1
        assert sync_b[0]["status"] == "UPDATED"
        assert sync_b[0]["new_stop_loss"] == "1765.89"
        cycle_b = next(evt for evt in events_b if evt.get("event") == "CYCLE_EXECUTED")
        assert len(cast(list[object], cycle_b["stop_syncs"])) == 1

    # Case C: BLOCKED_FRICTION_GATE on open position (no submitted order) -> 1 trading-stop POST.
    snap_c, bars_c = _build_eth_snapshot_and_bars(
        config=config,
        close_time_ms=_UTC_0800_CLOSE_MS,
        eth_close=eth_close,
        eth_sigma_prev=sigma_prev,
        eth_v_prev=-0.0002 / config.phi,
        eth_p22_prev=1e-4,
        eth_prev_weight=live_w_eth,
        eth_prev_target_weight=live_w_eth,
    )
    forensic_c = tmp_path / "case_c.jsonl"
    store_c = SqliteStateStore(tmp_path / "case_c.sqlite", forensic_c)
    store_c.save_snapshot(snap_c)

    def _blocked_friction_decision(
        close_time_ms: int,
        close_prices: dict[str, float],
        vol_steps: dict[str, VolatilityStep],
        bocpd_states: dict[str, BocpdState],
        kalman_states: dict[str, KalmanState],
        cov_state: CovarianceState,
        funding_bars: dict[str, float],
        prev_weights: dict[str, float],
        prev_target_weights: dict[str, float],
        prev_sigma_w_sq: dict[str, float],
        config: EngineConfig,
    ) -> tuple[PortfolioDecision, dict[str, float]]:
        real_dec, new_sw2 = compute_portfolio_decision(
            close_time_ms=close_time_ms,
            close_prices=close_prices,
            vol_steps=vol_steps,
            bocpd_states=bocpd_states,
            kalman_states=kalman_states,
            cov_state=cov_state,
            funding_bars=funding_bars,
            prev_weights=prev_weights,
            prev_target_weights=prev_target_weights,
            prev_sigma_w_sq=prev_sigma_w_sq,
            config=config,
        )
        patched_actions = dict(real_dec.actions)
        patched_actions["ETHUSDT"] = RebalanceAction.BLOCKED_FRICTION_GATE
        return replace(real_dec, actions=patched_actions), new_sw2

    monkeypatch.setattr(
        "bocpd_kalman_ntz.app.runner.compute_portfolio_decision",
        _blocked_friction_decision,
    )

    client_c, stops_c, orders_c = _make_mock_bybit_client(
        config=config,
        server_now_ms=_UTC_0800_CLOSE_MS + 15_000,
        klines_by_sym=bars_c,
        specs_by_sym=_default_specs(),
        equity_str="150000",
        positions_list=[_eth_short_position_dict(stop_loss="1755.11", mark_price="1664.64")],
    )
    dec_c = run_single_cycle(
        market_client=client_c,
        execution_client=client_c,
        store=store_c,
        config=config,
        confirm_demo_orders=True,
    )
    assert dec_c.actions["ETHUSDT"] == RebalanceAction.BLOCKED_FRICTION_GATE
    assert len(orders_c) == 0
    assert len(stops_c) == 1
    assert stops_c[0][1]["stopLoss"] == "1765.89"

    events_c = _read_forensic_events(forensic_c)
    sync_c = [evt for evt in events_c if evt.get("event") == "TRADING_STOP_SYNCED"]
    assert len(sync_c) == 1
    assert sync_c[0]["status"] == "UPDATED"
    assert sync_c[0]["prev_stop_loss"] == "1755.11"
    assert sync_c[0]["new_stop_loss"] == "1765.89"


# ---------------------------------------------------------------------------
# 7. Dry-Run Invariant, Config Validation, URL Guard & PositionSnapshot Check
# ---------------------------------------------------------------------------


def test_dry_run_never_posts_and_config_validates_stop_sync_min_rel_diff(
    tmp_path: Path,
) -> None:
    """Verify dry_run sends 0 POSTs, config validates bounds, and URL/snapshot guards hold."""
    # Config validation for stop_sync_min_rel_diff.
    assert EngineConfig().stop_sync_min_rel_diff == 0.0025
    assert EngineConfig(stop_sync_min_rel_diff=0.0).stop_sync_min_rel_diff == 0.0

    for invalid_diff in (
        -1e-6,
        0.50,
        0.75,
        float("nan"),
        float("inf"),
        float("-inf"),
        cast(float, True),
    ):
        with pytest.raises(RiskGateViolationError):
            EngineConfig(stop_sync_min_rel_diff=invalid_diff)

    config = EngineConfig()
    specs = _default_specs()

    # PositionSnapshot bidirectional sync and conflict check.
    pos_from_sl = PositionSnapshot(
        symbol="ETHUSDT",
        side="Sell",
        size=Decimal("0.59"),
        entry_price=Decimal("1660.00"),
        stop_loss=Decimal("1755.11"),
    )
    assert pos_from_sl.stop_loss_price == Decimal("1755.11")

    pos_from_price = PositionSnapshot(
        symbol="ETHUSDT",
        side="Sell",
        size=Decimal("0.59"),
        entry_price=Decimal("1660.00"),
        stop_loss_price=Decimal("1755.11"),
    )
    assert pos_from_price.stop_loss == Decimal("1755.11")

    with pytest.raises(RiskGateViolationError):
        PositionSnapshot(
            symbol="ETHUSDT",
            side="Sell",
            size=Decimal("0.59"),
            entry_price=Decimal("1660.00"),
            stop_loss=Decimal("1755.11"),
            stop_loss_price=Decimal("1760.00"),
        )

    # Non-demo trading URL guard via constructor and tampered attribute on set_trading_stop.
    with pytest.raises(RiskGateViolationError):
        BybitV5Client(config, trading_base_url=config.bybit_mainnet_url)

    eth_close = 1664.64
    sigma_prev = math.log(1765.8835 / eth_close) / 4.5
    live_w_eth = _eth_short_0800_live_weight("150000")
    snapshot, bars_by_sym = _build_eth_snapshot_and_bars(
        config=config,
        close_time_ms=_UTC_0800_CLOSE_MS,
        eth_close=eth_close,
        eth_sigma_prev=sigma_prev,
        eth_v_prev=-0.0002 / config.phi,
        eth_p22_prev=1e-4,
        eth_prev_weight=live_w_eth,
        eth_prev_target_weight=live_w_eth,
    )

    tampered_client, tampered_stops, tampered_orders = _make_mock_bybit_client(
        config=config,
        server_now_ms=_UTC_0800_CLOSE_MS + 15_000,
        klines_by_sym=bars_by_sym,
        specs_by_sym=specs,
        equity_str="150000",
        positions_list=[],
    )
    tampered_client._trading_base_url = config.bybit_mainnet_url
    with pytest.raises(RiskGateViolationError):
        tampered_client.set_trading_stop(
            symbol="ETHUSDT",
            side=OrderSide.SELL,
            stop_loss_price=Decimal("1765.8835"),
            spec=specs["ETHUSDT"],
            prev_stop_loss=Decimal("1755.11"),
            mark_price=Decimal("1664.64"),
            dry_run=True,
        )
    assert tampered_stops == []
    assert tampered_orders == []

    # Direct set_trading_stop(..., dry_run=True) sends 0 POSTs and returns projected payload.
    dry_forensic = tmp_path / "dry_run.jsonl"
    dry_store = SqliteStateStore(tmp_path / "dry_run.sqlite", dry_forensic)
    dry_store.save_snapshot(snapshot)

    dry_client, dry_stops, dry_orders = _make_mock_bybit_client(
        config=config,
        server_now_ms=_UTC_0800_CLOSE_MS + 15_000,
        klines_by_sym=bars_by_sym,
        specs_by_sym=specs,
        equity_str="150000",
        positions_list=[_eth_short_position_dict(stop_loss="1755.11", mark_price="1664.64")],
        with_credentials=True,
    )
    direct_dry = dry_client.set_trading_stop(
        symbol="ETHUSDT",
        side=OrderSide.SELL,
        stop_loss_price=Decimal("1765.8835"),
        spec=specs["ETHUSDT"],
        prev_stop_loss=Decimal("1755.11"),
        mark_price=Decimal("1664.64"),
        dry_run=True,
    )
    assert direct_dry.status == "DRY_RUN_SIMULATED"
    assert direct_dry.dry_run is True
    assert direct_dry.target_stop_loss == Decimal("1765.89")
    assert direct_dry.raw_response.get("stopLoss") == "1765.89"
    assert ("take" + "Profit") not in direct_dry.raw_response
    assert len(dry_stops) == 0

    # run_single_cycle with confirm_demo_orders=False and credentials sends 0 POSTs.
    dry_dec = run_single_cycle(
        market_client=dry_client,
        execution_client=dry_client,
        store=dry_store,
        config=config,
        confirm_demo_orders=False,
    )
    assert dry_dec.actions["ETHUSDT"] == RebalanceAction.HOLD_NTZ
    assert len(dry_stops) == 0
    assert len(dry_orders) == 0

    dry_events = _read_forensic_events(dry_forensic)
    dry_sync_events = [evt for evt in dry_events if evt.get("event") == "TRADING_STOP_SYNCED"]
    assert len(dry_sync_events) == 1
    assert dry_sync_events[0]["status"] == "DRY_RUN_SIMULATED"
    dry_cycle = next(evt for evt in dry_events if evt.get("event") == "CYCLE_EXECUTED")
    assert dry_cycle["dry_run"] is True
    dry_stop_syncs = cast(list[dict[str, object]], dry_cycle["stop_syncs"])
    assert len(dry_stop_syncs) == 1
    assert dry_stop_syncs[0]["status"] == "DRY_RUN_SIMULATED"
    assert dry_stop_syncs[0]["dry_run"] is True

    # GEOMETRY_BREACH with confirm_demo_orders=False logs event, sends 0 POSTs, keeps weight.
    buy_close = 1700.0
    buy_sigma_prev = math.log(buy_close / 1600.004) / 4.5
    buy_live_w = float((Decimal("0.59") * Decimal("1700.0")) / Decimal("150000"))
    breach_snap, breach_bars = _build_eth_snapshot_and_bars(
        config=config,
        close_time_ms=_UTC_0800_CLOSE_MS,
        eth_close=buy_close,
        eth_sigma_prev=buy_sigma_prev,
        eth_v_prev=0.0002 / config.phi,
        eth_p22_prev=1e-4,
        eth_prev_weight=buy_live_w,
        eth_prev_target_weight=buy_live_w,
    )
    breach_forensic = tmp_path / "dry_breach.jsonl"
    breach_store = SqliteStateStore(tmp_path / "dry_breach.sqlite", breach_forensic)
    breach_store.save_snapshot(breach_snap)

    breach_client, breach_stops, breach_orders = _make_mock_bybit_client(
        config=config,
        server_now_ms=_UTC_0800_CLOSE_MS + 15_000,
        klines_by_sym=breach_bars,
        specs_by_sym=specs,
        equity_str="150000",
        positions_list=[
            _eth_short_position_dict(
                stop_loss="1599.00",
                mark_price="1595.00",
                side="Buy",
                size="0.59",
            )
        ],
        with_credentials=True,
    )
    breach_dec = run_single_cycle(
        market_client=breach_client,
        execution_client=breach_client,
        store=breach_store,
        config=config,
        confirm_demo_orders=False,
    )
    assert len(breach_stops) == 0
    assert len(breach_orders) == 0
    assert breach_dec.final_weights["ETHUSDT"] == pytest.approx(buy_live_w, rel=0.0, abs=1e-12)

    reloaded_breach = breach_store.load_latest_snapshot()
    assert reloaded_breach is not None
    assert reloaded_breach.current_weights["ETHUSDT"] == pytest.approx(
        buy_live_w, rel=0.0, abs=1e-12
    )

    breach_events = [
        evt
        for evt in _read_forensic_events(breach_forensic)
        if evt.get("event") == "TRADING_STOP_GEOMETRY_BREACH"
    ]
    assert len(breach_events) == 1
    assert breach_events[0]["confirm_demo_orders"] is False
    assert breach_events[0]["dry_run"] is True
    assert breach_events[0]["symbol"] == "ETHUSDT"
