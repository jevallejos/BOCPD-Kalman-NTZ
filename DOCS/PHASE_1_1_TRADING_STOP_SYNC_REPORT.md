# BOCPD-Kalman-NTZ — Reporte Forense Fase 1.1 (`trading-stop` Synchronization en Vivo)

**Versión del Motor:** `0.1.0`  
**Rama Activa:** `feat/phase1.1-trading-stop-sync`  
**Universo Objetivo:** Perpetuos Lineales Bybit (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`), horizonte `240` (4H)  
**Fecha de Implementación:** `2026-12-02`  
**Estado Fase 1.1:** **COMPLETADA** (`52/52` tests aprobados — `42` Fase 0/0.5/0.6 + `10` items Fase 1.1; `5/5` compuertas en verde con código de salida `0`; invariante matemática 0-desviación preservada)

---

## 1. Diagnóstico Forense de la Divergencia Observada en Vivo (`08:00` y `12:00 UTC`)

### 1.1 Origen de la Divergencia en Producción (`data/forensic_ledger.jsonl`)

En el ledger forense en vivo ([forensic_ledger.jsonl:1](../data/forensic_ledger.jsonl#L1)), la apertura inicial en el cierre de las `04:00 UTC` (`close_time_ms = 1796184000000`) ejecutó un rebalanceo corto en `ETHUSDT`:

- **Acción:** `REBALANCE` (`final_weights["ETHUSDT"] = -0.006649986815841447`, `equity = "150000"` USDT).
- **Orden enviada (`/v5/order/create`):** `Sell 0.59 ETHUSDT`, `order_id = "e49bd041-65c8-490e-8644-15ae8f08c7c5"`, `status = "SUBMITTED"`.
- **Stop catastrófico inicial (`4.5 * sigma_{t-1}`):** `hard_stop_prices["ETHUSDT"] = 1755.1044766339292`, cuantizado al alza (`ROUND_UP`, `tick_size = 0.01`) como `stopLoss = "1755.11"`.

Antes de la Fase 1.1, [runner.py](../src/bocpd_kalman_ntz/app/runner.py) únicamente transmitía `stopLoss` embebido dentro de `POST /v5/order/create` (`submit_order`) y omitía la rama `HOLD_NTZ` (`continue`). Como consecuencia, **toda posición abierta cuyo símbolo no generaba una orden `SUBMITTED` en la vela actual** —ya fuese por `HOLD_NTZ`, `BLOCKED_FRICTION_GATE` o por un `REBALANCE` cuyo delta quedaba por debajo de `min_order_qty` / `min_notional_value` (`SKIPPED_BELOW_MIN`)— mantenía congelado en el exchange el `stopLoss` de apertura mientras el modelo recalculaba un nuevo `hard_stop_price` en cada cierre 4H.

### 1.2 Secuencia Exacta de Deriva Observada (`08:00 UTC` vs. `12:00 UTC`)

| Ciclo UTC | Posición / Acción Modelo | `MarkPrice` | `stopLoss` en Exchange | Stop Objetivo Modelo (`ROUND_UP`) | Deriva Relativa (`bps`) | Comportamiento Pre-1.1 | Comportamiento Fase 1.1 (`25 bps` dead-band) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `04:00 UTC` | `REBALANCE` (`Sell 0.59 ETHUSDT`) | — | *(apertura)* | `1755.1045` $\to$ **`1755.11`** | — | Enviado en `/v5/order/create` | Enviado en `/v5/order/create`; `stop_syncs = []` (ya cubierto por `SUBMITTED`) |
| `08:00 UTC` | `HOLD_NTZ` (`Sell 0.59 ETHUSDT`) | `1664.64` | `1755.11` | `1765.8835` $\to$ **`1765.89`** | **`+61.42 bps`** (`0.006142 >= 0.0025`) | **Sin actualización** (`stopLoss` estancado en `1755.11`) | Dispara `POST /v5/position/trading-stop` $\to$ `stopLoss = "1765.89"` (`UPDATED`) |
| `12:00 UTC` | `HOLD_NTZ` (`Sell 0.59 ETHUSDT`) | `1664.64` | `1765.89` | `1769.2639` $\to$ **`1769.27`** | **`+19.14 bps`** (`0.001914 < 0.0025`) | Sin actualización | **Suprimido por banda muerta (`< 25 bps`)**: `0` POSTs, `stop_syncs = []` |

---

## 2. Especificación Técnica Fase 1.1 (`domain`, `infra/bybit_v5_client.py`, `app/runner.py`)

### 2.1 Reglas Invariantes y Contratos de Dominio

1. **Cero Desviación Matemática:** Ningún parámetro matemático congelado en [domain/config.py](../src/bocpd_kalman_ntz/domain/config.py) (`lambda_haz = 60.0`, `phi = 0.96`, `delta_max = 0.15`, `sigma_target = 0.20`, `hard_stop_sigma_mult = 4.5`, etc.) ni ningún módulo en `math/` o `engine/` fue modificado.
2. **Nuevo Parámetro en `EngineConfig` (`domain/config.py:97,142,219-226`):**
   - `stop_sync_min_rel_diff: float = 0.0025` (`25 bps`).
   - Validado en `EngineConfig.__post_init__`: debe ser no-`bool`, finito (`_require_finite`) y satisfacer `0.0 <= stop_sync_min_rel_diff < 0.50`; en caso contrario lanza `RiskGateViolationError`.
3. **Extensión Retrocompatible de `PositionSnapshot` (`domain/types.py:209-236`):**
   - Conserva los 7 campos posicionales históricos `(symbol, side, size, entry_price, mark_price, stop_loss, unrealized_pnl)` con valores por defecto en `(mark_price, stop_loss, unrealized_pnl)` y añade `stop_loss_price: Decimal | None = None`, `leverage: Decimal | None = None`, `position_idx: int = 0`.
   - `__post_init__` sincroniza bidireccionalmente `stop_loss` y `stop_loss_price`; valores distintos no-`None` lanzan `RiskGateViolationError`.
4. **`TradingStopSyncResult` y `ExecutionPort.set_trading_stop` (`domain/types.py:195-205`, `domain/ports.py:79-91`, `domain/__init__.py:29,60`):**
   - Dataclass congelada `TradingStopSyncResult(symbol, side, prev_stop_loss, target_stop_loss, rel_diff, status, dry_run, raw_response: dict[str, object])`.
   - Método en protocolo `ExecutionPort`:
     `set_trading_stop(symbol, side, stop_loss_price, spec, prev_stop_loss=None, mark_price=None, position_idx=0, dry_run=True) -> TradingStopSyncResult`.

### 2.2 Adaptador `BybitV5Client` (`infra/bybit_v5_client.py`)

- **Reconciliación enriquecida en `get_positions` (`L709-L805`):** Parsea `markPrice`, `stopLoss` (`None` si `None`, `""` o `<= 0`, mediante `_parse_optional_positive_decimal`), `leverage` (`None` si `None`, `""` o `<= 0`) y `positionIdx` (por defecto `0`, `ExchangeProtocolError` si `< 0`).
- **Cuantización y firma sin duplicación (`L39-L41,L158-L174,L305-L396,L948-L1063`):**
  - Reutiliza `_quantize_stop_loss` $\to$ `quantize_decimal` (`ROUND_DOWN` para `Buy`, `ROUND_UP` para `Sell`), `sign_bybit_v5_request` (HMAC-SHA256) y `_request_json(..., allowed_ret_codes=...)`.
  - `_ensure_demo_trading_url()` (`L305-L310`) compartido por `submit_order` y `set_trading_stop`, garantizando rechazo con `RiskGateViolationError` fuera de `https://api-demo.bybit.com`.
- **Guardia Geométrica `MarkPrice` (evaluada antes de `dry_run` y de cualquier POST, `L989-L1011`):**
  - Si `mark_price is not None and mark_price > 0`, verifica estrictamente `q_sl < mark_price` para `OrderSide.BUY` y `q_sl > mark_price` para `OrderSide.SELL`.
  - Ante violación (`(BUY and q_sl >= mark_price)` o `(SELL and q_sl <= mark_price)`), realiza **cero POSTs** y retorna `TradingStopSyncResult(..., target_stop_loss=q_sl, status="GEOMETRY_BREACH", dry_run=dry_run, raw_response={"mark_price": ..., "target_stop_loss": ..., "side": ..., "positionIdx": ...})`.
- **Modo `dry_run=True` (`L1022-L1032`):** Realiza **cero POSTs** y retorna `status="DRY_RUN_SIMULATED"` con el payload proyectado en `raw_response`.
- **Payload estricto y manejo de códigos Bybit V5 (`L1013-L1063`):**
  - Payload compacto JSON (`separators=(",", ":")`) a `POST /v5/position/trading-stop`:
    `{"category": self._config.category, "symbol": symbol, "stopLoss": format(q_sl, "f"), "slTriggerBy": self._config.sl_trigger_by, "tpslMode": "Full", "positionIdx": position_idx}` (cero claves de take-profit).
  - `_TRADING_STOP_ALLOWED_RET_CODES = frozenset({0, 34040})`: `retCode == 0` retorna `status="UPDATED"`, `retCode == 34040` retorna `status="UNCHANGED_34040"` sin excepción; cualquier otro `retCode` o error HTTP lanza `ExchangeProtocolError`.

### 2.3 Sincronización y Cierre de Emergencia en `run_single_cycle` (`app/runner.py:564-L785`)

Cuando `can_reconcile == True`, tras ejecutar el bucle de órdenes de rebalanceo (`L533-L562`):

1. Identifica `submitted_symbols = {r.symbol for r in order_results if r.status == "SUBMITTED"}`.
2. Para cada `sym` en `config.symbols`:
   - Omite si `sym in submitted_symbols`, si `abs(final_weights[sym]) <= config.flat_weight_eps`, si `hard_stop_prices[sym] is None`, si `live_pos is None` o `live_pos.size <= 0`, o si `live_pos.side` no coincide con el signo de `final_weights[sym]`.
   - Cuantiza `target_sl` mediante `quantize_decimal` (`ROUND_DOWN` para `Buy`, `ROUND_UP` para `Sell`) con `specs[sym].tick_size`.
   - Evalúa `needs_sync`:
     - **Bypass por stop faltante:** `live_sl is None or live_sl <= 0`, OR
     - **Brecha geométrica previa:** `(expected_side == BUY and target_sl >= mark_price)` o `(expected_side == SELL and target_sl <= mark_price)`, OR
     - **Banda muerta:** `abs(float(target_sl - live_sl) / float(live_sl)) >= config.stop_sync_min_rel_diff` (`0.0025`).
3. Si `needs_sync`: invoca `execution_client.set_trading_stop(...)` y registra el resultado en `stop_sync_results`.
4. **Ante `status == "GEOMETRY_BREACH"` (`L621-L677`):**
   - Emite evento forense `TRADING_STOP_GEOMETRY_BREACH` (`confirm_demo_orders`, `dry_run`, `symbol`, `side`, `mark_price`, `target_stop_loss`, `close_time_ms`).
   - Construye y envía orden de cierre de emergencia en lado opuesto con `qty = live_pos.size`, `reduce_only = True`, `stop_loss_price = None`, `reason = "TRADING_STOP_GEOMETRY_BREACH"` (con fallback de cuantización por `qty_step` si la nocional cayera por debajo del mínimo durante un crash), respetando `dry_run`.
   - Si `emg_result.status == "SUBMITTED"` (en vivo), actualiza `persisted_weights[sym] = 0.0`, recomputa `PortfolioDecision` (`portfolio_ann_vol`, `gross_leverage`, `hard_stop_prices`) y persiste `current_weights` actualizado en `SqliteStateStore` y `CYCLE_EXECUTED`.
5. **Ante éxito / simulación (`UPDATED`, `UNCHANGED_34040`, `DRY_RUN_SIMULATED`, `L678-L696`):**
   - Emite evento forense `TRADING_STOP_SYNCED` (`confirm_demo_orders`, `dry_run`, `symbol`, `side`, `prev_stop_loss`, `new_stop_loss`, `rel_diff`, `status`, `close_time_ms`).
6. Adjunta la lista resumen `"stop_syncs"` al evento `CYCLE_EXECUTED` (`L771-L784`).

### 2.4 Tabla `archivo:línea` Verificada en Disco (Fase 1.1)

| Archivo | Líneas | Bytes | Símbolos / Contratos Fase 1.1 y Rango Verificado |
| :--- | ---: | ---: | :--- |
| [implementation_plan.md](../implementation_plan.md#L328-L385) | `385` | `34,981` | Sección 7 (`L328-L385`): Addendum de contrato Phase 1.1 y matriz de propiedad disjunta |
| [domain/config.py](../src/bocpd_kalman_ntz/domain/config.py#L97-L226) | `256` | `10,977` | `EngineConfig.stop_sync_min_rel_diff = 0.0025` (`L97`), `float_fields` (`L142`), validación `[0.0, 0.50)` en `__post_init__` (`L219-L226`) |
| [domain/types.py](../src/bocpd_kalman_ntz/domain/types.py#L195-L236) | `285` | `7,230` | `TradingStopSyncResult` (`L195-L205`), `PositionSnapshot` retrocompatible (`L209-L236`) y `__post_init__` (`L223-L236`) |
| [domain/ports.py](../src/bocpd_kalman_ntz/domain/ports.py#L79-L91) | `107` | `3,266` | `ExecutionPort.set_trading_stop` (`L79-L91`) |
| [domain/__init__.py](../src/bocpd_kalman_ntz/domain/__init__.py#L29-L60) | `63` | `1,447` | Exportación pública de `TradingStopSyncResult` (`L29`, `L60`) |
| [infra/bybit_v5_client.py](../src/bocpd_kalman_ntz/infra/bybit_v5_client.py#L39-L1063) | `1,063` | `39,751` | Constantes `retCode` (`L39-L41`), `_parse_optional_positive_decimal` (`L145-L155`), `_quantize_stop_loss` (`L158-L174`), `_ensure_demo_trading_url` (`L305-L310`), `_request_json` (`L312-L396`), `get_positions` (`L709-L805`), `submit_order` (`L853-L946`), `set_trading_stop` (`L948-L1063`) |
| [app/runner.py](../src/bocpd_kalman_ntz/app/runner.py#L175-L785) | `873` | `32,223` | `_compute_portfolio_ann_vol` (`L175-L190`), `run_single_cycle` (`L262-L787`), sincronización `trading-stop` y cierre de emergencia `GEOMETRY_BREACH` (`L564-L725`), `CYCLE_EXECUTED["stop_syncs"]` (`L771-L784`) |
| [tests/test_phase11_trading_stop_sync.py](../tests/test_phase11_trading_stop_sync.py#L434-L1401) | `1,401` | `51,247` | `7` funciones / `10` ítems pytest: `HOLD_NTZ` (`L434-L515`), banda muerta (`L523-L571`), bypass stop vacío (`L579-L699`), `34040`/`10001`/`500` (`L707-L834`), guardia `MarkPrice` x4 (`L863-L970`), `REBALANCE` vs `SKIPPED_BELOW_MIN` vs `BLOCKED_FRICTION_GATE` (`L978-L1189`), `dry_run`/config/URL/snapshot (`L1197-L1401`) |

---

## 3. Resultado Verificado de las 5 Compuertas (`.\scripts\verify_gates.ps1`)

### 3.1 Resumen de Compuertas Aprobadas (Exit Code `0`)

| Compuerta | Comando / Alcance | Resultado Verificado |
| :--- | :--- | :--- |
| **Gate 1** | Byte-level UTF-8 (sin BOM) & LF-only (`\n`) | **PASSED** (`36` archivos de código/config/docs pre-reporte verificados; `DOCS/PHASE_1_1_TRADING_STOP_SYNC_REPORT.md` y `DOCS/INDEX.md` validados byte a byte sin BOM ni `\r`) |
| **Gate 2** | Python AST hygiene & frontera hexagonal (`app -> engine/infra -> math -> domain`) | **PASSED** (`29` archivos Python escaneados; `0` violaciones AST, `0` tokens prohibidos) |
| **Gate 3** | `ruff check .` (`src` y `tests`) | **PASSED** (`All checks passed!`) |
| **Gate 4** | `mypy --strict src` | **PASSED** (`Success: no issues found in 22 source files`) |
| **Gate 5** | `pytest -v` | **PASSED** (`52 passed` — `42` tests Fase 0/0.5/0.6 + `10` ítems Fase 1.1; `26.46s` en ejecución directa PowerShell / `35.91s` en captura de bitácora) |

### 3.2 Salida Íntegra Capturada de las 5 Compuertas (`52/52 passed`)

```text
=== Gate 1: Byte-level UTF-8 (no BOM) & LF-only check ===
Gate 1 passed (36 files checked).
=== Gate 2: Python AST hygiene & hexagonal boundary check ===
Gate 2 passed (29 Python files scanned).
=== Gate 3: ruff check . ===
All checks passed!
=== Gate 4: mypy --strict src ===
Success: no issues found in 22 source files
=== Gate 5: pytest -v ===
============================= test session starts =============================
platform win32 -- Python 3.12.10, pytest-9.2.0, pluggy-1.7.0 -- D:\Desarrollo\BOCPD-Kalman-NTZ\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: D:\Desarrollo\BOCPD-Kalman-NTZ
configfile: pyproject.toml
testpaths: tests
plugins: anyio-4.16.0
collecting ... collected 52 items

tests/test_bybit_adapter_mocks.py::test_hmac_sha256_signing_for_get_and_post_requests PASSED [  1%]
tests/test_bybit_adapter_mocks.py::test_kline_drops_unclosed_bar_and_sorts_ascending PASSED [  3%]
tests/test_bybit_adapter_mocks.py::test_decimal_quantization_rounding_and_minimum_thresholds PASSED [  5%]
tests/test_bybit_adapter_mocks.py::test_http_500_and_nonzero_retcode_raise_exchange_protocol_error PASSED [  7%]
tests/test_bybit_adapter_mocks.py::test_dry_run_default_makes_zero_posts_and_mainnet_url_is_blocked PASSED [  9%]
tests/test_bybit_adapter_mocks.py::test_live_demo_submit_order_sends_stop_loss_and_never_take_profit PASSED [ 11%]
tests/test_bybit_adapter_mocks.py::test_sqlite_state_store_roundtrip_tamper_detection_and_forensic_log PASSED [ 13%]
tests/test_causality_no_lookahead.py::test_full_pipeline_zero_lookahead_under_future_corruption PASSED [ 15%]
tests/test_causality_no_lookahead.py::test_z_score_uses_prior_sigma_not_current_sigma PASSED [ 17%]
tests/test_math_invariants.py::test_student_t_log_predictive_matches_scipy_exact PASSED [ 19%]
tests/test_math_invariants.py::test_bocpd_and_volatility_10k_step_stress_with_flats_and_shocks PASSED [ 21%]
tests/test_math_invariants.py::test_bocpd_detects_positive_and_negative_25_sigma_jumps PASSED [ 23%]
tests/test_math_invariants.py::test_kalman_joseph_form_invariants_and_huber_clipping PASSED [ 25%]
tests/test_math_invariants.py::test_non_finite_and_non_positive_inputs_raise_numerical_instability[nan] PASSED [ 26%]
tests/test_math_invariants.py::test_non_finite_and_non_positive_inputs_raise_numerical_instability[inf] PASSED [ 28%]
tests/test_math_invariants.py::test_non_finite_and_non_positive_inputs_raise_numerical_instability[-inf] PASSED [ 30%]
tests/test_math_invariants.py::test_non_finite_and_non_positive_inputs_raise_numerical_instability[0.0] PASSED [ 32%]
tests/test_math_invariants.py::test_non_finite_and_non_positive_inputs_raise_numerical_instability[-10.0] PASSED [ 34%]
tests/test_ntz_friction_guard.py::test_compute_ntz_band_floor_interior_and_ceiling PASSED [ 36%]
tests/test_ntz_friction_guard.py::test_ntz_zero_order_invariant_holds_exact_prev_weights PASSED [ 38%]
tests/test_ntz_friction_guard.py::test_ntz_partial_rebalance_to_nearest_band_edge PASSED [ 40%]
tests/test_ntz_friction_guard.py::test_friction_gate_blocks_new_open_never_blocks_risk_reducing_exit PASSED [ 42%]
tests/test_ntz_friction_guard.py::test_covariance_and_leverage_caps_hold_under_correlation_and_post_ntz_clamp PASSED [ 44%]
tests/test_ntz_friction_guard.py::test_catastrophe_hard_stop_and_zero_take_profit_field PASSED [ 46%]
tests/test_phase05_ablation_and_stopout.py::test_ablation_stats_identical_and_constant_series PASSED [ 48%]
tests/test_phase05_ablation_and_stopout.py::test_newey_west_hac_shifted_oscillating_differential_matches_manual PASSED [ 50%]
tests/test_phase05_ablation_and_stopout.py::test_jobson_korkie_memmel_uses_per_bar_sharpe_inside_theta PASSED [ 51%]
tests/test_phase05_ablation_and_stopout.py::test_compute_ntz_saturation_stats_exact_and_tol_boundaries PASSED [ 53%]
tests/test_phase05_ablation_and_stopout.py::test_apply_ntz_control_20bar_exact_parity_with_compute_portfolio_decision PASSED [ 55%]
tests/test_phase05_ablation_and_stopout.py::test_baseline_plus_ntz_hold_rebalance_and_no_friction_gate PASSED [ 57%]
tests/test_phase05_ablation_and_stopout.py::test_intrabar_stopout_reconciles_live_flat_and_avoids_stale_rebalance PASSED [ 59%]
tests/test_phase05_ablation_and_stopout.py::test_config_rejects_invalid_sl_trigger_by_and_non_positive_warning_equity PASSED [ 61%]
tests/test_phase05_ablation_and_stopout.py::test_submit_order_includes_sl_trigger_by_mark_price_only_when_stop_loss_set PASSED [ 63%]
tests/test_phase05_ablation_and_stopout.py::test_effective_min_notional_usdt_and_capital_quantization_warning PASSED [ 65%]
tests/test_phase05_ablation_and_stopout.py::test_cycle_noop_current_preserves_nonzero_portfolio_ann_vol PASSED [ 67%]
tests/test_phase06_long_horizon_and_static_band.py::test_ledoit_wolf_identical_constant_and_invalid_inputs PASSED [ 69%]
tests/test_phase06_long_horizon_and_static_band.py::test_ledoit_wolf_matches_manual_4moment_bartlett_hac_exact PASSED [ 71%]
tests/test_phase06_long_horizon_and_static_band.py::test_ledoit_wolf_converges_to_jkm_on_iid_normal_returns PASSED [ 73%]
tests/test_phase06_long_horizon_and_static_band.py::test_ledoit_wolf_hac_inflates_se_under_ar1_autocorrelation PASSED [ 75%]
tests/test_phase06_long_horizon_and_static_band.py::test_apply_ntz_control_fixed_delta_parity_behavior_and_validation PASSED [ 76%]
tests/test_phase06_long_horizon_and_static_band.py::test_static_band_runner_matches_ablation_cell_when_bounds_collapsed PASSED [ 78%]
tests/test_phase06_long_horizon_and_static_band.py::test_evaluate_phase06_verdict_all_five_branches_and_priority PASSED [ 80%]
tests/test_phase11_trading_stop_sync.py::test_hold_ntz_syncs_trading_stop_above_deadband PASSED [ 82%]
tests/test_phase11_trading_stop_sync.py::test_deadband_suppresses_trading_stop_update_below_25bps PASSED [ 84%]
tests/test_phase11_trading_stop_sync.py::test_missing_stop_loss_bypasses_deadband_and_syncs PASSED [ 86%]
tests/test_phase11_trading_stop_sync.py::test_trading_stop_retcode_34040_vs_10001_and_http_500 PASSED [ 88%]
tests/test_phase11_trading_stop_sync.py::test_mark_price_geometry_guard_triggers_emergency_reduce_only_close[Buy-1700.0-1600.004-1600.00-1595.00-1599.00-Sell] PASSED [ 90%]
tests/test_phase11_trading_stop_sync.py::test_mark_price_geometry_guard_triggers_emergency_reduce_only_close[Buy-1700.0-1600.004-1600.00-1600.00-1599.00-Sell] PASSED [ 92%]
tests/test_phase11_trading_stop_sync.py::test_mark_price_geometry_guard_triggers_emergency_reduce_only_close[Sell-1600.0-1699.996-1700.00-1705.00-1701.00-Buy] PASSED [ 94%]
tests/test_phase11_trading_stop_sync.py::test_mark_price_geometry_guard_triggers_emergency_reduce_only_close[Sell-1600.0-1699.996-1700.00-1700.00-1701.00-Buy] PASSED [ 96%]
tests/test_phase11_trading_stop_sync.py::test_rebalance_submitted_skips_redundant_sync_while_below_min_syncs PASSED [ 98%]
tests/test_phase11_trading_stop_sync.py::test_dry_run_never_posts_and_config_validates_stop_sync_min_rel_diff PASSED [100%]

============================= 52 passed in 35.91s =============================
ALL VERIFICATION GATES PASSED.
```
