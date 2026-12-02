"""Live/Demo 4H bar-close runner with state persistence and order reconciliation."""

import argparse
import math
import os
import time
from decimal import ROUND_DOWN, ROUND_UP, Decimal
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from bocpd_kalman_ntz.app.backtest_walkforward import align_market_data
from bocpd_kalman_ntz.domain.config import EngineConfig
from bocpd_kalman_ntz.domain.errors import ExchangeProtocolError, RiskGateViolationError
from bocpd_kalman_ntz.domain.ports import ExecutionPort, MarketDataPort, StateStorePort
from bocpd_kalman_ntz.domain.types import (
    AccountBalance,
    AssetSignal,
    BaselineAssetState,
    BocpdState,
    CovarianceState,
    EngineSnapshot,
    InstrumentSpec,
    KalmanState,
    OrderIntent,
    OrderResult,
    OrderSide,
    PortfolioDecision,
    PositionSnapshot,
    RebalanceAction,
    TradingStopSyncResult,
    VolatilityState,
    VolatilityStep,
)
from bocpd_kalman_ntz.engine.baseline_shadow import (
    compute_baseline_weights,
    initial_baseline_state,
    update_baseline_asset,
)
from bocpd_kalman_ntz.engine.portfolio_ntz import (
    compute_hard_stop_price,
    compute_portfolio_decision,
    initial_covariance_state,
    shrunk_annualized_covariance,
    update_covariance,
    update_funding_ewma,
)
from bocpd_kalman_ntz.infra.bybit_v5_client import (
    BybitV5Client,
    effective_min_notional_usdt,
    quantize_decimal,
)
from bocpd_kalman_ntz.infra.sqlite_store import SqliteStateStore
from bocpd_kalman_ntz.math import (
    initial_bocpd_state,
    initial_kalman_state,
    initial_volatility_state,
    update_bocpd,
    update_kalman_trend,
    update_volatility,
)

_MS_PER_SECOND = 1000
_BOOTSTRAP_EXTRA_BARS = 4
_DEFAULT_DRY_RUN_EQUITY = Decimal("10000")
_DEFAULT_DB_PATH = "data/bocpd_kalman_ntz.sqlite"
_DEFAULT_FORENSIC_LOG_PATH = "data/forensic_ledger.jsonl"
_PLACEHOLDER_PREFIX = "REPLACE_WITH_"
_MIN_SLEEP_SECONDS = 1.0
_RUNNER_REQUEST_PAUSE_SECONDS = 0.05
_STOPOUT_DIVERGENCE_ABS_TOL = 0.05
_STOPOUT_DIVERGENCE_REL_TOL = 0.50
_ONE_PCT_DECIMAL = Decimal("0.01")
_MIN_NOTIONAL_SAFETY_MULT = Decimal("2")


def next_4h_close_utc_ms(now_ms: int, config: EngineConfig) -> int:
    """Return the next UTC 4H boundary plus configured close grace period in ms."""
    interval_ms = config.interval_ms
    grace_ms = config.candle_close_grace_seconds * _MS_PER_SECOND
    next_boundary = ((now_ms // interval_ms) + 1) * interval_ms
    return next_boundary + grace_ms


def _clean_env_secret(raw: str | None) -> str | None:
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped or stripped.startswith(_PLACEHOLDER_PREFIX):
        return None
    return stripped


def _signed_position_qty(pos: PositionSnapshot | None) -> Decimal:
    if pos is None or pos.size <= Decimal("0"):
        return Decimal("0")
    if pos.side == OrderSide.BUY.value:
        return pos.size
    if pos.side == OrderSide.SELL.value:
        return -pos.size
    return Decimal("0")


def _build_rebalance_intents(
    symbol: str,
    curr_signed_qty: Decimal,
    target_signed_qty: Decimal,
    close_price: Decimal,
    stop_loss_price: Decimal | None,
    reason: str,
    flat_qty_eps: Decimal,
) -> list[OrderIntent]:
    delta_qty = target_signed_qty - curr_signed_qty
    if abs(delta_qty) <= flat_qty_eps:
        return []

    is_target_flat = abs(target_signed_qty) <= flat_qty_eps
    if is_target_flat and abs(curr_signed_qty) > flat_qty_eps:
        side = OrderSide.SELL if curr_signed_qty > Decimal("0") else OrderSide.BUY
        return [
            OrderIntent(
                symbol=symbol,
                side=side,
                qty=abs(curr_signed_qty),
                reference_price=close_price,
                stop_loss_price=None,
                reduce_only=True,
                reason=reason,
            )
        ]

    if curr_signed_qty * target_signed_qty < Decimal("0"):
        close_side = OrderSide.SELL if curr_signed_qty > Decimal("0") else OrderSide.BUY
        open_side = OrderSide.BUY if target_signed_qty > Decimal("0") else OrderSide.SELL
        return [
            OrderIntent(
                symbol=symbol,
                side=close_side,
                qty=abs(curr_signed_qty),
                reference_price=close_price,
                stop_loss_price=None,
                reduce_only=True,
                reason=f"{reason}_CLOSE_FLIP",
            ),
            OrderIntent(
                symbol=symbol,
                side=open_side,
                qty=abs(target_signed_qty),
                reference_price=close_price,
                stop_loss_price=stop_loss_price,
                reduce_only=False,
                reason=f"{reason}_OPEN_FLIP",
            ),
        ]

    same_side_reduce = (
        curr_signed_qty * target_signed_qty > Decimal("0")
        and abs(target_signed_qty) < abs(curr_signed_qty)
    )
    side = OrderSide.BUY if delta_qty > Decimal("0") else OrderSide.SELL
    return [
        OrderIntent(
            symbol=symbol,
            side=side,
            qty=abs(delta_qty),
            reference_price=close_price,
            stop_loss_price=stop_loss_price,
            reduce_only=same_side_reduce,
            reason=reason,
        )
    ]


def _compute_portfolio_ann_vol(
    weights: dict[str, float],
    cov_state: CovarianceState,
    variances_fallback: dict[str, float],
    config: EngineConfig,
) -> float:
    cov_ann = shrunk_annualized_covariance(
        cov_state,
        variances_fallback,
        config,
    )
    w_vec = np.array(
        [weights[sym] for sym in config.symbols],
        dtype=np.float64,
    )
    return math.sqrt(max(0.0, float(w_vec @ cov_ann @ w_vec)))


def _build_idempotent_hold_decision(
    snapshot: EngineSnapshot,
    close_prices: dict[str, float],
    config: EngineConfig,
) -> PortfolioDecision:
    bars_per_year_sqrt = math.sqrt(float(config.bars_per_year))
    signals: dict[str, AssetSignal] = {}
    hard_stops: dict[str, float | None] = {}
    actions: dict[str, RebalanceAction] = {}
    ntz_deltas: dict[str, float] = {}

    for sym in config.symbols:
        vol_st = snapshot.volatility_states[sym]
        bocpd_st = snapshot.bocpd_states[sym]
        kalman_st = snapshot.kalman_states[sym]
        funding_bar = snapshot.funding_ewmas[sym]
        mu_net = kalman_st.v_hat - funding_bar
        t_stat = mu_net / math.sqrt(max(kalman_st.p22, config.eps))
        psi = math.tanh(t_stat / config.tau_z)
        sigma_ann = vol_st.sigma * bars_per_year_sqrt
        close_p = close_prices[sym]
        weight = snapshot.current_weights[sym]

        signals[sym] = AssetSignal(
            symbol=sym,
            close_time_ms=snapshot.timestamp_ms,
            close_price=close_p,
            log_return=0.0,
            z_score=0.0,
            sigma_prev=vol_st.sigma,
            sigma_curr=vol_st.sigma,
            sigma_ann=sigma_ann,
            p_cp=bocpd_st.p_cp,
            x_hat=kalman_st.x_hat,
            v_hat=kalman_st.v_hat,
            p22=kalman_st.p22,
            funding_bar=funding_bar,
            mu_net=mu_net,
            t_stat=t_stat,
            psi=psi,
        )
        hard_stops[sym] = compute_hard_stop_price(close_p, vol_st.sigma, weight, config)
        actions[sym] = RebalanceAction.HOLD_NTZ
        ntz_deltas[sym] = config.delta_min

    variances_fallback = {
        sym: snapshot.volatility_states[sym].sigma ** 2 for sym in config.symbols
    }
    portfolio_ann_vol = _compute_portfolio_ann_vol(
        snapshot.current_weights,
        snapshot.covariance_state,
        variances_fallback,
        config,
    )
    gross_lev = sum(abs(snapshot.current_weights[s]) for s in config.symbols)
    return PortfolioDecision(
        close_time_ms=snapshot.timestamp_ms,
        signals=signals,
        target_weights=dict(snapshot.target_weights),
        prev_weights=dict(snapshot.current_weights),
        final_weights=dict(snapshot.current_weights),
        ntz_deltas=ntz_deltas,
        actions=actions,
        hard_stop_prices=hard_stops,
        portfolio_ann_vol=portfolio_ann_vol,
        gross_leverage=gross_lev,
    )


def run_single_cycle(
    market_client: MarketDataPort,
    execution_client: ExecutionPort,
    store: StateStorePort,
    config: EngineConfig,
    confirm_demo_orders: bool = False,
    dry_run_equity: Decimal = _DEFAULT_DRY_RUN_EQUITY,
) -> PortfolioDecision:
    """Execute one strictly causal 4H inference, reconciliation, and order cycle."""
    symbols = config.symbols
    snapshot = store.load_latest_snapshot()
    server_now_ms = market_client.get_server_time_ms()
    specs: dict[str, InstrumentSpec] = {
        sym: market_client.get_instrument_spec(sym) for sym in symbols
    }

    if snapshot is None:
        lookback_bars = config.wf_warmup_bars + _BOOTSTRAP_EXTRA_BARS
        start_ms = max(0, server_now_ms - lookback_bars * config.interval_ms)
    else:
        start_ms = max(0, snapshot.timestamp_ms - 2 * config.interval_ms)

    klines_by_symbol = {
        sym: market_client.get_closed_klines(
            sym,
            config.interval,
            start_ms,
            server_now_ms,
            now_ms=server_now_ms,
        )
        for sym in symbols
    }
    funding_by_symbol = {
        sym: market_client.get_funding_history(sym, start_ms, server_now_ms)
        for sym in symbols
    }

    _times, aligned_bars, aligned_funding = align_market_data(
        klines_by_symbol,
        funding_by_symbol,
        config,
        min_bars=1,
    )
    num_aligned = len(aligned_bars[symbols[0]])
    if num_aligned == 0:
        raise ExchangeProtocolError("No aligned closed kline bars available.")

    latest_closes = {sym: aligned_bars[sym][-1].close for sym in symbols}

    if snapshot is None:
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
        prev_target_weights: dict[str, float] = {sym: 0.0 for sym in symbols}
        sigma_w_sq: dict[str, float] = {sym: config.sigma_w_sq_init for sym in symbols}
        bar_indices = list(range(num_aligned))
    else:
        vol_states = dict(snapshot.volatility_states)
        bocpd_states = dict(snapshot.bocpd_states)
        kalman_states = dict(snapshot.kalman_states)
        baseline_states = dict(snapshot.baseline_states)
        cov_state = snapshot.covariance_state
        funding_ewmas = dict(snapshot.funding_ewmas)
        prev_target_weights = dict(snapshot.target_weights)
        sigma_w_sq = dict(snapshot.sigma_w_sq)
        bar_indices = [
            idx
            for idx in range(num_aligned)
            if aligned_bars[symbols[0]][idx].close_time_ms > snapshot.timestamp_ms
        ]

    if not bar_indices:
        assert_snap = snapshot
        if assert_snap is None:
            raise ExchangeProtocolError("No closed bars available for initialization.")
        hold_decision = _build_idempotent_hold_decision(assert_snap, latest_closes, config)
        store.append_forensic_event(
            {
                "event": "CYCLE_NOOP_CURRENT",
                "timestamp_ms": assert_snap.timestamp_ms,
                "server_now_ms": server_now_ms,
                "confirm_demo_orders": confirm_demo_orders,
                "portfolio_ann_vol": hold_decision.portfolio_ann_vol,
            }
        )
        return hold_decision

    final_idx = bar_indices[-1]
    latest_vol_steps: dict[str, VolatilityStep] = {}
    for idx in bar_indices:
        vol_steps: dict[str, VolatilityStep] = {}
        close_prices_t: dict[str, float] = {}
        for sym in symbols:
            bar = aligned_bars[sym][idx]
            close_prices_t[sym] = bar.close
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
            for rec in aligned_funding[sym][idx]:
                funding_ewmas[sym] = update_funding_ewma(
                    funding_ewmas[sym],
                    rec.funding_rate,
                    specs[sym].funding_interval_minutes,
                    config,
                )

            if sym not in kalman_states or (snapshot is None and idx == 0):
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

        if not (snapshot is None and idx == 0):
            cov_state = update_covariance(
                cov_state,
                {sym: vol_steps[sym].winsorized_return for sym in symbols},
                config,
            )

        if idx < final_idx:
            intermediate_decision, sigma_w_sq = compute_portfolio_decision(
                close_time_ms=aligned_bars[symbols[0]][idx].close_time_ms,
                close_prices=close_prices_t,
                vol_steps=vol_steps,
                bocpd_states=bocpd_states,
                kalman_states=kalman_states,
                cov_state=cov_state,
                funding_bars=funding_ewmas,
                prev_weights={sym: 0.0 for sym in symbols},
                prev_target_weights=prev_target_weights,
                prev_sigma_w_sq=sigma_w_sq,
                config=config,
            )
            prev_target_weights = intermediate_decision.target_weights
        else:
            latest_vol_steps = vol_steps

    latest_close_time_ms = aligned_bars[symbols[0]][final_idx].close_time_ms
    can_reconcile = confirm_demo_orders or not (
        isinstance(execution_client, BybitV5Client) and not execution_client.has_credentials
    )

    balance: AccountBalance
    positions: dict[str, PositionSnapshot]
    if can_reconcile:
        balance = execution_client.get_wallet_balance("USDT")
        positions = execution_client.get_positions(symbols)
        equity = balance.equity
        if equity <= Decimal("0"):
            raise RiskGateViolationError(f"Reconciled equity must be > 0, got {equity}.")
        live_weights = {
            sym: float(
                (_signed_position_qty(positions.get(sym)) * Decimal(str(latest_closes[sym])))
                / equity
            )
            for sym in symbols
        }
        if snapshot is not None:
            for sym in symbols:
                snapshot_w = snapshot.current_weights[sym]
                live_w = live_weights[sym]
                divergence_tol = max(
                    _STOPOUT_DIVERGENCE_ABS_TOL,
                    _STOPOUT_DIVERGENCE_REL_TOL * abs(snapshot_w),
                )
                if abs(snapshot_w) > config.flat_weight_eps and (
                    abs(live_w) <= config.flat_weight_eps
                    or snapshot_w * live_w < 0.0
                    or abs(live_w - snapshot_w) > divergence_tol
                ):
                    store.append_forensic_event(
                        {
                            "event": "INTRABAR_STOPOUT_DETECTED",
                            "symbol": sym,
                            "snapshot_weight": snapshot_w,
                            "live_weight": live_w,
                            "close_time_ms": latest_close_time_ms,
                        }
                    )
        prev_weights_for_decision = live_weights
    else:
        if dry_run_equity <= Decimal("0"):
            raise RiskGateViolationError(
                f"dry_run_equity must be > 0, got {dry_run_equity}."
            )
        balance = AccountBalance(
            coin="USDT",
            equity=dry_run_equity,
            wallet_balance=dry_run_equity,
            available_balance=dry_run_equity,
        )
        equity = dry_run_equity
        positions = {}
        prev_weights_for_decision = (
            dict(snapshot.current_weights)
            if snapshot is not None
            else {sym: 0.0 for sym in symbols}
        )

    effective_mins = {
        sym: effective_min_notional_usdt(specs[sym], Decimal(str(latest_closes[sym])))
        for sym in symbols
    }
    one_pct_equity = _ONE_PCT_DECIMAL * equity
    if equity < Decimal(str(config.min_demo_equity_warning_usdt)) or any(
        one_pct_equity < _MIN_NOTIONAL_SAFETY_MULT * effective_mins[sym]
        for sym in symbols
    ):
        store.append_forensic_event(
            {
                "event": "CAPITAL_QUANTIZATION_WARNING",
                "close_time_ms": latest_close_time_ms,
                "equity_usdt": str(equity),
                "min_demo_equity_warning_usdt": config.min_demo_equity_warning_usdt,
                "effective_min_notional_usdt": {
                    sym: str(effective_mins[sym]) for sym in symbols
                },
                "btc_effective_min_notional_usdt": (
                    str(effective_mins["BTCUSDT"]) if "BTCUSDT" in effective_mins else None
                ),
                "one_pct_equity_usdt": str(one_pct_equity),
                "reconciled": can_reconcile,
            }
        )

    decision, new_sigma_w_sq = compute_portfolio_decision(
        close_time_ms=latest_close_time_ms,
        close_prices=latest_closes,
        vol_steps=latest_vol_steps,
        bocpd_states=bocpd_states,
        kalman_states=kalman_states,
        cov_state=cov_state,
        funding_bars=funding_ewmas,
        prev_weights=prev_weights_for_decision,
        prev_target_weights=prev_target_weights,
        prev_sigma_w_sq=sigma_w_sq,
        config=config,
    )
    baseline_weights = compute_baseline_weights(
        baseline_states,
        latest_vol_steps,
        cov_state,
        config,
    )

    dry_run = not confirm_demo_orders
    flat_qty_eps = Decimal(str(config.flat_weight_eps))
    order_results: list[OrderResult] = []

    for sym in symbols:
        if decision.actions[sym] == RebalanceAction.HOLD_NTZ:
            continue

        close_price_dec = Decimal(str(latest_closes[sym]))
        target_weight_dec = Decimal(str(decision.final_weights[sym]))
        target_signed_qty = (equity * target_weight_dec) / close_price_dec

        if can_reconcile:
            curr_signed_qty = _signed_position_qty(positions.get(sym))
        else:
            prev_w_dec = Decimal(str(prev_weights_for_decision[sym]))
            curr_signed_qty = (equity * prev_w_dec) / close_price_dec

        stop_val = decision.hard_stop_prices[sym]
        stop_dec = Decimal(str(stop_val)) if stop_val is not None else None
        raw_intents = _build_rebalance_intents(
            symbol=sym,
            curr_signed_qty=curr_signed_qty,
            target_signed_qty=target_signed_qty,
            close_price=close_price_dec,
            stop_loss_price=stop_dec,
            reason=decision.actions[sym].value,
            flat_qty_eps=flat_qty_eps,
        )
        for raw_intent in raw_intents:
            quantized = execution_client.quantize_order_intent(raw_intent, specs[sym])
            if quantized is not None:
                result = execution_client.submit_order(quantized, dry_run=dry_run)
                order_results.append(result)

    stop_sync_results: list[TradingStopSyncResult] = []
    persisted_weights = dict(decision.final_weights)

    if can_reconcile:
        submitted_symbols = {r.symbol for r in order_results if r.status == "SUBMITTED"}
        for sym in symbols:
            if sym in submitted_symbols:
                continue
            final_w = decision.final_weights[sym]
            stop_val = decision.hard_stop_prices[sym]
            if abs(final_w) <= config.flat_weight_eps or stop_val is None:
                continue

            live_pos = positions.get(sym)
            if live_pos is None or live_pos.size <= Decimal("0"):
                continue

            expected_side = OrderSide.BUY if final_w > 0.0 else OrderSide.SELL
            if live_pos.side != expected_side.value:
                continue

            target_sl = quantize_decimal(
                Decimal(str(stop_val)),
                specs[sym].tick_size,
                ROUND_DOWN if expected_side == OrderSide.BUY else ROUND_UP,
            )
            live_sl = live_pos.stop_loss_price
            geometry_breached = (
                live_pos.mark_price is not None
                and live_pos.mark_price > Decimal("0")
                and (
                    (expected_side == OrderSide.BUY and target_sl >= live_pos.mark_price)
                    or (expected_side == OrderSide.SELL and target_sl <= live_pos.mark_price)
                )
            )
            needs_sync = (
                live_sl is None
                or live_sl <= Decimal("0")
                or geometry_breached
                or abs(float(target_sl - live_sl) / float(live_sl))
                >= config.stop_sync_min_rel_diff
            )
            if not needs_sync:
                continue

            sync_res = execution_client.set_trading_stop(
                symbol=sym,
                side=expected_side,
                stop_loss_price=Decimal(str(stop_val)),
                spec=specs[sym],
                prev_stop_loss=live_sl,
                mark_price=live_pos.mark_price,
                position_idx=live_pos.position_idx,
                dry_run=dry_run,
            )
            stop_sync_results.append(sync_res)

            if sync_res.status == "GEOMETRY_BREACH":
                store.append_forensic_event(
                    {
                        "event": "TRADING_STOP_GEOMETRY_BREACH",
                        "confirm_demo_orders": confirm_demo_orders,
                        "dry_run": dry_run,
                        "symbol": sym,
                        "side": expected_side.value,
                        "mark_price": (
                            str(live_pos.mark_price)
                            if live_pos.mark_price is not None
                            else None
                        ),
                        "target_stop_loss": str(sync_res.target_stop_loss),
                        "close_time_ms": latest_close_time_ms,
                    }
                )
                emg_side = OrderSide.SELL if expected_side == OrderSide.BUY else OrderSide.BUY
                emg_ref_price = (
                    live_pos.mark_price
                    if (live_pos.mark_price is not None and live_pos.mark_price > Decimal("0"))
                    else Decimal(str(latest_closes[sym]))
                )
                emergency_intent = OrderIntent(
                    symbol=sym,
                    side=emg_side,
                    qty=live_pos.size,
                    reference_price=emg_ref_price,
                    stop_loss_price=None,
                    reduce_only=True,
                    reason="TRADING_STOP_GEOMETRY_BREACH",
                )
                emg_to_submit = execution_client.quantize_order_intent(
                    emergency_intent,
                    specs[sym],
                )
                if emg_to_submit is None:
                    q_qty = quantize_decimal(
                        min(live_pos.size, specs[sym].max_order_qty),
                        specs[sym].qty_step,
                        ROUND_DOWN,
                    )
                    if q_qty > Decimal("0"):
                        emg_to_submit = OrderIntent(
                            symbol=sym,
                            side=emg_side,
                            qty=q_qty,
                            reference_price=emg_ref_price,
                            stop_loss_price=None,
                            reduce_only=True,
                            reason="TRADING_STOP_GEOMETRY_BREACH",
                        )
                if emg_to_submit is not None:
                    emg_result = execution_client.submit_order(emg_to_submit, dry_run=dry_run)
                    order_results.append(emg_result)
                    if emg_result.status == "SUBMITTED":
                        persisted_weights[sym] = 0.0
            else:
                store.append_forensic_event(
                    {
                        "event": "TRADING_STOP_SYNCED",
                        "confirm_demo_orders": confirm_demo_orders,
                        "dry_run": dry_run,
                        "symbol": sym,
                        "side": expected_side.value,
                        "prev_stop_loss": (
                            str(sync_res.prev_stop_loss)
                            if sync_res.prev_stop_loss is not None
                            else None
                        ),
                        "new_stop_loss": str(sync_res.target_stop_loss),
                        "rel_diff": sync_res.rel_diff,
                        "status": sync_res.status,
                        "close_time_ms": latest_close_time_ms,
                    }
                )

    if persisted_weights != decision.final_weights:
        updated_hard_stops = {
            s: (
                None
                if abs(persisted_weights[s]) <= config.flat_weight_eps
                else decision.hard_stop_prices[s]
            )
            for s in symbols
        }
        updated_ann_vol = _compute_portfolio_ann_vol(
            persisted_weights,
            cov_state,
            {s: latest_vol_steps[s].sigma_curr ** 2 for s in symbols},
            config,
        )
        updated_gross_lev = sum(abs(persisted_weights[s]) for s in symbols)
        decision = PortfolioDecision(
            close_time_ms=decision.close_time_ms,
            signals=decision.signals,
            target_weights=decision.target_weights,
            prev_weights=decision.prev_weights,
            final_weights=persisted_weights,
            ntz_deltas=decision.ntz_deltas,
            actions=decision.actions,
            hard_stop_prices=updated_hard_stops,
            portfolio_ann_vol=updated_ann_vol,
            gross_leverage=updated_gross_lev,
        )

    new_snapshot = EngineSnapshot(
        timestamp_ms=latest_close_time_ms,
        volatility_states=vol_states,
        bocpd_states=bocpd_states,
        kalman_states=kalman_states,
        covariance_state=cov_state,
        funding_ewmas=funding_ewmas,
        current_weights=persisted_weights,
        target_weights=decision.target_weights,
        sigma_w_sq=new_sigma_w_sq,
        baseline_states=baseline_states,
        baseline_weights=baseline_weights,
    )
    store.save_snapshot(new_snapshot)
    store.append_forensic_event(
        {
            "event": "CYCLE_EXECUTED",
            "close_time_ms": latest_close_time_ms,
            "server_now_ms": server_now_ms,
            "confirm_demo_orders": confirm_demo_orders,
            "dry_run": dry_run,
            "reconciled": can_reconcile,
            "equity": str(balance.equity),
            "target_weights": decision.target_weights,
            "final_weights": persisted_weights,
            "baseline_weights": baseline_weights,
            "actions": {sym: decision.actions[sym].value for sym in symbols},
            "hard_stop_prices": decision.hard_stop_prices,
            "portfolio_ann_vol": decision.portfolio_ann_vol,
            "gross_leverage": decision.gross_leverage,
            "orders": [
                {
                    "symbol": r.symbol,
                    "order_id": r.order_id,
                    "side": r.side.value,
                    "qty": str(r.qty),
                    "stop_loss_price": (
                        str(r.stop_loss_price) if r.stop_loss_price is not None else None
                    ),
                    "dry_run": r.dry_run,
                    "status": r.status,
                }
                for r in order_results
            ],
            "stop_syncs": [
                {
                    "symbol": s.symbol,
                    "side": s.side.value,
                    "prev_stop_loss": (
                        str(s.prev_stop_loss) if s.prev_stop_loss is not None else None
                    ),
                    "target_stop_loss": str(s.target_stop_loss),
                    "rel_diff": s.rel_diff,
                    "dry_run": s.dry_run,
                    "status": s.status,
                }
                for s in stop_sync_results
            ],
        }
    )
    return decision


def main(argv: list[str] | None = None) -> int:
    """Run live/demo 4H BOCPD-Kalman-NTZ execution loop or single cycle."""
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Run BOCPD-Kalman-NTZ 4H Bybit Demo runner (dry-run by default)."
    )
    parser.add_argument(
        "--confirm-demo-orders",
        action="store_true",
        default=False,
        help="Explicitly unlock live Bybit Demo order submission (https://api-demo.bybit.com).",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        default=False,
        help="Execute a single 4H inference/reconciliation cycle and exit.",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=Path(os.getenv("SQLITE_DB_PATH", _DEFAULT_DB_PATH)),
    )
    parser.add_argument(
        "--forensic-log-path",
        type=Path,
        default=Path(os.getenv("FORENSIC_LOG_PATH", _DEFAULT_FORENSIC_LOG_PATH)),
    )
    args = parser.parse_args(argv)

    config = EngineConfig()
    api_key = _clean_env_secret(os.getenv("BYBIT_DEMO_API_KEY"))
    api_secret = _clean_env_secret(os.getenv("BYBIT_DEMO_API_SECRET"))
    store = SqliteStateStore(args.db_path, args.forensic_log_path)

    with BybitV5Client(
        config,
        api_key=api_key,
        api_secret=api_secret,
        request_pause_seconds=_RUNNER_REQUEST_PAUSE_SECONDS,
    ) as client:
        if args.once:
            decision = run_single_cycle(
                market_client=client,
                execution_client=client,
                store=store,
                config=config,
                confirm_demo_orders=args.confirm_demo_orders,
            )
            print(
                f"Cycle complete close_time_ms={decision.close_time_ms} "
                f"weights={decision.final_weights} "
                f"ann_vol={decision.portfolio_ann_vol:.4f} "
                f"gross_lev={decision.gross_leverage:.4f}"
            )
            return 0

        try:
            while True:
                decision = run_single_cycle(
                    market_client=client,
                    execution_client=client,
                    store=store,
                    config=config,
                    confirm_demo_orders=args.confirm_demo_orders,
                )
                now_ms = client.get_server_time_ms()
                wake_ms = next_4h_close_utc_ms(now_ms, config)
                sleep_seconds = max(
                    _MIN_SLEEP_SECONDS,
                    float(wake_ms - now_ms) / float(_MS_PER_SECOND),
                )
                print(
                    f"Cycle complete close_time_ms={decision.close_time_ms} "
                    f"next_wake_ms={wake_ms} sleeping={sleep_seconds:.1f}s"
                )
                time.sleep(sleep_seconds)
        except KeyboardInterrupt:
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
