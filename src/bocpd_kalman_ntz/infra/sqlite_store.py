"""Atomic SQLite WAL snapshot persistence with SHA-256 verification and JSONL ledger."""

import hashlib
import hmac
import json
import math
import os
import sqlite3
import time
from pathlib import Path
from typing import cast

from bocpd_kalman_ntz.domain.errors import StateCorruptionError
from bocpd_kalman_ntz.domain.types import (
    BaselineAssetState,
    BocpdState,
    CovarianceState,
    EngineSnapshot,
    KalmanState,
    VolatilityState,
)

_MS_PER_SECOND = 1000
_PROB_SUM_TOL = 1e-9
_SYMMETRY_TOL = 1e-9


def _require_dict(raw: object, label: str) -> dict[str, object]:
    if not isinstance(raw, dict):
        raise StateCorruptionError(f"Expected JSON object for {label}.")
    return cast(dict[str, object], raw)


def _require_int(raw: object, label: str, *, min_value: int = 0) -> int:
    if not isinstance(raw, int) or isinstance(raw, bool):
        raise StateCorruptionError(f"Expected integer for {label}, got {raw!r}.")
    if raw < min_value:
        raise StateCorruptionError(f"Integer {label} must be >= {min_value}, got {raw}.")
    return raw


def _require_finite_float(raw: object, label: str) -> float:
    if not isinstance(raw, (int, float)) or isinstance(raw, bool):
        raise StateCorruptionError(f"Expected float for {label}, got {raw!r}.")
    val = float(raw)
    if not math.isfinite(val):
        raise StateCorruptionError(f"Non-finite float for {label}: {raw!r}.")
    return val


def _require_float_tuple(
    raw: object,
    label: str,
    *,
    non_empty: bool = False,
    strictly_positive: bool = False,
    non_negative: bool = False,
) -> tuple[float, ...]:
    if not isinstance(raw, list):
        raise StateCorruptionError(f"Expected list of floats for {label}.")
    raw_list = cast(list[object], raw)
    if non_empty and not raw_list:
        raise StateCorruptionError(f"Float tuple {label} must not be empty.")
    values: list[float] = []
    for idx, item in enumerate(raw_list):
        val = _require_finite_float(item, f"{label}[{idx}]")
        if strictly_positive and val <= 0.0:
            raise StateCorruptionError(f"{label}[{idx}] must be > 0, got {val}.")
        if non_negative and val < 0.0:
            raise StateCorruptionError(f"{label}[{idx}] must be >= 0, got {val}.")
        values.append(val)
    return tuple(values)


def _serialize_snapshot(snapshot: EngineSnapshot) -> str:
    payload: dict[str, object] = {
        "timestamp_ms": snapshot.timestamp_ms,
        "volatility_states": {
            sym: {
                "sigma": st.sigma,
                "last_close": st.last_close,
                "step_count": st.step_count,
            }
            for sym, st in snapshot.volatility_states.items()
        },
        "bocpd_states": {
            sym: {
                "log_run_probs": list(st.log_run_probs),
                "run_probs": list(st.run_probs),
                "mu": list(st.mu),
                "kappa": list(st.kappa),
                "alpha": list(st.alpha),
                "beta": list(st.beta),
                "p_cp": st.p_cp,
                "step_count": st.step_count,
            }
            for sym, st in snapshot.bocpd_states.items()
        },
        "kalman_states": {
            sym: {
                "x_hat": st.x_hat,
                "v_hat": st.v_hat,
                "cov": [list(st.cov[0]), list(st.cov[1])],
                "step_count": st.step_count,
            }
            for sym, st in snapshot.kalman_states.items()
        },
        "covariance_state": {
            "symbols": list(snapshot.covariance_state.symbols),
            "matrix": [list(row) for row in snapshot.covariance_state.matrix],
            "step_count": snapshot.covariance_state.step_count,
        },
        "funding_ewmas": dict(snapshot.funding_ewmas),
        "current_weights": dict(snapshot.current_weights),
        "target_weights": dict(snapshot.target_weights),
        "sigma_w_sq": dict(snapshot.sigma_w_sq),
        "baseline_states": {
            sym: {
                "symbol": st.symbol,
                "prior_highs": list(st.prior_highs),
                "prior_lows": list(st.prior_lows),
                "ema_fast": st.ema_fast,
                "ema_slow": st.ema_slow,
                "donchian_pos": st.donchian_pos,
                "step_count": st.step_count,
            }
            for sym, st in snapshot.baseline_states.items()
        },
        "baseline_weights": dict(snapshot.baseline_weights),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _deserialize_snapshot(payload_json: str) -> EngineSnapshot:
    try:
        raw_obj: object = json.loads(payload_json)
    except ValueError as exc:
        raise StateCorruptionError(f"Snapshot JSON decode error: {exc}") from exc

    root = _require_dict(raw_obj, "snapshot")
    timestamp_ms = _require_int(root.get("timestamp_ms"), "timestamp_ms", min_value=0)

    cov_dict = _require_dict(root.get("covariance_state"), "covariance_state")
    raw_symbols = cov_dict.get("symbols")
    if not isinstance(raw_symbols, list) or not raw_symbols:
        raise StateCorruptionError("covariance_state.symbols must be a non-empty list.")
    symbols_list: list[str] = []
    for idx, sym_obj in enumerate(cast(list[object], raw_symbols)):
        if not isinstance(sym_obj, str) or not sym_obj:
            raise StateCorruptionError(f"Invalid symbol entry at index {idx}.")
        symbols_list.append(sym_obj)
    if len(set(symbols_list)) != len(symbols_list):
        raise StateCorruptionError("covariance_state.symbols contains duplicate entries.")
    symbols = tuple(symbols_list)
    n_sym = len(symbols)

    raw_mat = cov_dict.get("matrix")
    if not isinstance(raw_mat, list) or len(raw_mat) != n_sym:
        raise StateCorruptionError("covariance_state.matrix dimension mismatch.")
    cov_rows: list[tuple[float, ...]] = []
    for i, row_obj in enumerate(cast(list[object], raw_mat)):
        row_tuple = _require_float_tuple(row_obj, f"covariance_state.matrix[{i}]")
        if len(row_tuple) != n_sym:
            raise StateCorruptionError(f"covariance_state.matrix[{i}] length mismatch.")
        if row_tuple[i] <= 0.0:
            raise StateCorruptionError(
                f"covariance_state.matrix[{i}][{i}] must be > 0, got {row_tuple[i]}."
            )
        cov_rows.append(row_tuple)
    for i in range(n_sym):
        for j in range(i + 1, n_sym):
            if abs(cov_rows[i][j] - cov_rows[j][i]) > _SYMMETRY_TOL:
                raise StateCorruptionError("covariance_state.matrix is not symmetric.")
    cov_step = _require_int(cov_dict.get("step_count"), "covariance_state.step_count")
    cov_state = CovarianceState(symbols=symbols, matrix=tuple(cov_rows), step_count=cov_step)

    symbol_set = set(symbols)

    vol_raw = _require_dict(root.get("volatility_states"), "volatility_states")
    if set(vol_raw.keys()) != symbol_set:
        raise StateCorruptionError("volatility_states keys do not match symbols.")
    vol_states: dict[str, VolatilityState] = {}
    for sym in symbols:
        item = _require_dict(vol_raw[sym], f"volatility_states[{sym}]")
        sigma = _require_finite_float(item.get("sigma"), f"volatility_states[{sym}].sigma")
        if sigma <= 0.0:
            raise StateCorruptionError(f"volatility_states[{sym}].sigma must be > 0.")
        last_close_obj = item.get("last_close")
        last_close: float | None
        if last_close_obj is None:
            last_close = None
        else:
            last_close = _require_finite_float(
                last_close_obj,
                f"volatility_states[{sym}].last_close",
            )
            if last_close <= 0.0:
                raise StateCorruptionError(
                    f"volatility_states[{sym}].last_close must be > 0."
                )
        step_count = _require_int(
            item.get("step_count"),
            f"volatility_states[{sym}].step_count",
        )
        vol_states[sym] = VolatilityState(
            sigma=sigma,
            last_close=last_close,
            step_count=step_count,
        )

    bocpd_raw = _require_dict(root.get("bocpd_states"), "bocpd_states")
    if set(bocpd_raw.keys()) != symbol_set:
        raise StateCorruptionError("bocpd_states keys do not match symbols.")
    bocpd_states: dict[str, BocpdState] = {}
    for sym in symbols:
        item = _require_dict(bocpd_raw[sym], f"bocpd_states[{sym}]")
        log_run_probs = _require_float_tuple(
            item.get("log_run_probs"),
            f"bocpd_states[{sym}].log_run_probs",
            non_empty=True,
        )
        run_probs = _require_float_tuple(
            item.get("run_probs"),
            f"bocpd_states[{sym}].run_probs",
            non_empty=True,
            non_negative=True,
        )
        mu = _require_float_tuple(
            item.get("mu"),
            f"bocpd_states[{sym}].mu",
            non_empty=True,
        )
        kappa = _require_float_tuple(
            item.get("kappa"),
            f"bocpd_states[{sym}].kappa",
            non_empty=True,
            strictly_positive=True,
        )
        alpha = _require_float_tuple(
            item.get("alpha"),
            f"bocpd_states[{sym}].alpha",
            non_empty=True,
            strictly_positive=True,
        )
        beta = _require_float_tuple(
            item.get("beta"),
            f"bocpd_states[{sym}].beta",
            non_empty=True,
            strictly_positive=True,
        )
        length = len(log_run_probs)
        if not (
            len(run_probs) == len(mu) == len(kappa) == len(alpha) == len(beta) == length
        ):
            raise StateCorruptionError(f"bocpd_states[{sym}] array lengths mismatch.")
        if abs(sum(run_probs) - 1.0) > _PROB_SUM_TOL:
            raise StateCorruptionError(
                f"bocpd_states[{sym}].run_probs does not sum to 1.0."
            )
        p_cp = _require_finite_float(item.get("p_cp"), f"bocpd_states[{sym}].p_cp")
        if not (0.0 <= p_cp <= 1.0):
            raise StateCorruptionError(f"bocpd_states[{sym}].p_cp out of [0, 1].")
        step_count = _require_int(
            item.get("step_count"),
            f"bocpd_states[{sym}].step_count",
        )
        bocpd_states[sym] = BocpdState(
            log_run_probs=log_run_probs,
            run_probs=run_probs,
            mu=mu,
            kappa=kappa,
            alpha=alpha,
            beta=beta,
            p_cp=p_cp,
            step_count=step_count,
        )

    kalman_raw = _require_dict(root.get("kalman_states"), "kalman_states")
    if set(kalman_raw.keys()) != symbol_set:
        raise StateCorruptionError("kalman_states keys do not match symbols.")
    kalman_states: dict[str, KalmanState] = {}
    for sym in symbols:
        item = _require_dict(kalman_raw[sym], f"kalman_states[{sym}]")
        x_hat = _require_finite_float(item.get("x_hat"), f"kalman_states[{sym}].x_hat")
        v_hat = _require_finite_float(item.get("v_hat"), f"kalman_states[{sym}].v_hat")
        cov_raw = item.get("cov")
        if not isinstance(cov_raw, list) or len(cov_raw) != 2:
            raise StateCorruptionError(f"kalman_states[{sym}].cov must be 2x2.")
        r0 = _require_float_tuple(cov_raw[0], f"kalman_states[{sym}].cov[0]")
        r1 = _require_float_tuple(cov_raw[1], f"kalman_states[{sym}].cov[1]")
        if len(r0) != 2 or len(r1) != 2:
            raise StateCorruptionError(f"kalman_states[{sym}].cov must be 2x2.")
        if r0[0] <= 0.0 or r1[1] <= 0.0 or abs(r0[1] - r1[0]) > _SYMMETRY_TOL:
            raise StateCorruptionError(f"kalman_states[{sym}].cov invalid or asymmetric.")
        step_count = _require_int(
            item.get("step_count"),
            f"kalman_states[{sym}].step_count",
        )
        kalman_states[sym] = KalmanState(
            x_hat=x_hat,
            v_hat=v_hat,
            cov=((r0[0], r0[1]), (r1[0], r1[1])),
            step_count=step_count,
        )

    def _parse_float_map(field: str, *, strictly_positive: bool = False) -> dict[str, float]:
        raw_map = _require_dict(root.get(field), field)
        if set(raw_map.keys()) != symbol_set:
            raise StateCorruptionError(f"{field} keys do not match symbols.")
        parsed: dict[str, float] = {}
        for sym in symbols:
            val = _require_finite_float(raw_map[sym], f"{field}[{sym}]")
            if strictly_positive and val <= 0.0:
                raise StateCorruptionError(f"{field}[{sym}] must be > 0, got {val}.")
            parsed[sym] = val
        return parsed

    funding_ewmas = _parse_float_map("funding_ewmas")
    current_weights = _parse_float_map("current_weights")
    target_weights = _parse_float_map("target_weights")
    sigma_w_sq = _parse_float_map("sigma_w_sq", strictly_positive=True)
    baseline_weights = _parse_float_map("baseline_weights")

    base_raw = _require_dict(root.get("baseline_states"), "baseline_states")
    if set(base_raw.keys()) != symbol_set:
        raise StateCorruptionError("baseline_states keys do not match symbols.")
    baseline_states: dict[str, BaselineAssetState] = {}
    for sym in symbols:
        item = _require_dict(base_raw[sym], f"baseline_states[{sym}]")
        item_sym = item.get("symbol")
        if item_sym != sym:
            raise StateCorruptionError(
                f"baseline_states[{sym}].symbol mismatch: {item_sym!r}."
            )
        prior_highs = _require_float_tuple(
            item.get("prior_highs"),
            f"baseline_states[{sym}].prior_highs",
            strictly_positive=True,
        )
        prior_lows = _require_float_tuple(
            item.get("prior_lows"),
            f"baseline_states[{sym}].prior_lows",
            strictly_positive=True,
        )
        if len(prior_highs) != len(prior_lows):
            raise StateCorruptionError(
                f"baseline_states[{sym}] prior_highs/prior_lows length mismatch."
            )
        ema_fast = _require_finite_float(
            item.get("ema_fast"),
            f"baseline_states[{sym}].ema_fast",
        )
        ema_slow = _require_finite_float(
            item.get("ema_slow"),
            f"baseline_states[{sym}].ema_slow",
        )
        if ema_fast < 0.0 or ema_slow < 0.0:
            raise StateCorruptionError(f"baseline_states[{sym}] negative EMA.")
        donchian_pos = _require_finite_float(
            item.get("donchian_pos"),
            f"baseline_states[{sym}].donchian_pos",
        )
        if not (-1.0 <= donchian_pos <= 1.0):
            raise StateCorruptionError(
                f"baseline_states[{sym}].donchian_pos out of [-1, 1]."
            )
        step_count = _require_int(
            item.get("step_count"),
            f"baseline_states[{sym}].step_count",
        )
        baseline_states[sym] = BaselineAssetState(
            symbol=sym,
            prior_highs=prior_highs,
            prior_lows=prior_lows,
            ema_fast=ema_fast,
            ema_slow=ema_slow,
            donchian_pos=donchian_pos,
            step_count=step_count,
        )

    return EngineSnapshot(
        timestamp_ms=timestamp_ms,
        volatility_states=vol_states,
        bocpd_states=bocpd_states,
        kalman_states=kalman_states,
        covariance_state=cov_state,
        funding_ewmas=funding_ewmas,
        current_weights=current_weights,
        target_weights=target_weights,
        sigma_w_sq=sigma_w_sq,
        baseline_states=baseline_states,
        baseline_weights=baseline_weights,
    )


class SqliteStateStore:
    """Durable SQLite WAL state store with SHA-256 checksums and forensic JSONL log."""

    def __init__(self, db_path: str | Path, forensic_log_path: str | Path) -> None:
        self._db_target = str(db_path)
        self._is_memory = self._db_target == ":memory:"
        self._db_path = Path(db_path)
        self._forensic_log_path = Path(forensic_log_path)

        if not self._is_memory:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._forensic_log_path.parent.mkdir(parents=True, exist_ok=True)

        self._memory_conn: sqlite3.Connection | None = None
        if self._is_memory:
            self._memory_conn = self._open_connection()
        self._init_schema()

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_target)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=FULL;")
        return conn

    def _init_schema(self) -> None:
        ddl = """
            CREATE TABLE IF NOT EXISTS engine_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_ms INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                created_at_ms INTEGER NOT NULL
            )
        """
        if self._memory_conn is not None:
            with self._memory_conn:
                self._memory_conn.execute(ddl)
            return

        conn = self._open_connection()
        try:
            with conn:
                conn.execute(ddl)
        finally:
            conn.close()

    def save_snapshot(self, snapshot: EngineSnapshot) -> None:
        """Atomically persist full EngineSnapshot with SHA-256 integrity digest."""
        payload_json = _serialize_snapshot(snapshot)
        digest = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
        created_at_ms = int(time.time() * _MS_PER_SECOND)
        sql = (
            "INSERT INTO engine_snapshots (timestamp_ms, payload_json, sha256, created_at_ms) "
            "VALUES (?, ?, ?, ?)"
        )
        params = (snapshot.timestamp_ms, payload_json, digest, created_at_ms)

        if self._memory_conn is not None:
            with self._memory_conn:
                self._memory_conn.execute(sql, params)
            return

        conn = self._open_connection()
        try:
            with conn:
                conn.execute(sql, params)
        finally:
            conn.close()

    def load_latest_snapshot(self) -> EngineSnapshot | None:
        """Load and verify latest snapshot checksum and invariants, or None if empty."""
        sql = "SELECT payload_json, sha256 FROM engine_snapshots ORDER BY id DESC LIMIT 1"

        if self._memory_conn is not None:
            row = self._memory_conn.execute(sql).fetchone()
        else:
            conn = self._open_connection()
            try:
                row = conn.execute(sql).fetchone()
            finally:
                conn.close()

        if row is None:
            return None
        if not isinstance(row[0], str) or not isinstance(row[1], str):
            raise StateCorruptionError("Snapshot database row has invalid column types.")

        payload_json, expected_sha = row[0], row[1]
        actual_sha = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
        if not hmac.compare_digest(actual_sha, expected_sha):
            raise StateCorruptionError(
                f"Snapshot SHA-256 mismatch: expected={expected_sha}, actual={actual_sha}."
            )
        return _deserialize_snapshot(payload_json)

    def append_forensic_event(self, event: dict[str, object]) -> None:
        """Append a single-line JSON forensic record and fsync to durable storage."""
        line = json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n"
        with self._forensic_log_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
