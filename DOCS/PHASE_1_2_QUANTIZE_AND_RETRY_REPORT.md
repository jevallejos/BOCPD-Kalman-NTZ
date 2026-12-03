# BOCPD-Kalman-NTZ — Reporte Forense Fase 1.2 (`quantize_decimal` Exacto + Backoff Exponencial Solo-`GET`)

**Versión del Motor:** `0.1.0`  
**Rama Activa:** `feat/phase1.2-rate-limit-and-tick-quant`  
**Universo Objetivo:** Perpetuos Lineales Bybit (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`), horizonte `240` (4H)  
**Fecha de Implementación:** `2026-12-03`  
**Estado Fase 1.2:** **COMPLETADA** (`67/67` tests aprobados across `8` suites — `52` previos + `15` items Fase 1.2; `5/5` compuertas en verde con código de salida `0`; invariante matemática 0-desviación preservada)

---

## 1. Autopsia Forense (`08:00 UTC` `retCode=10006` + Bug `tickSize="0.10"` en `quantize_decimal`)

### 1.1 Autopsia del Fallo `08:00 UTC` (`retCode=10006` / Ráfagas `GET` al Cierre 4H)

Durante el cierre 4H de las `08:00 UTC`, la secuencia de reconciliación y descarga síncrona de [runner.py](../src/bocpd_kalman_ntz/app/runner.py) dispara múltiples peticiones `GET` consecutivas contra Bybit V5 (`get_server_time_ms`, `get_instrument_spec` por símbolo, `get_closed_klines`, `get_funding_history`, `get_wallet_balance` y `get_positions`).

Antes de la Fase 1.2, `BybitV5Client._request_json` ([bybit_v5_client.py](../src/bocpd_kalman_ntz/infra/bybit_v5_client.py#L353-L475)) ejecutaba un único intento rígido (`max_attempts = 1`):

1. **Vulnerabilidad ante `retCode=10006` / HTTP `429` / `5xx` / timeouts de red:** Una respuesta transitoria `retCode=10006` (`"Too many visits"`) en cualquiera de las lecturas `GET` abortaba inmediatamente el ciclo completo con `ExchangeProtocolError`, impidiendo alcanzar la evaluación de riesgo o la sincronización de stops.
2. **Riesgo de expiración de `recv_window = 5000 ms` si se reintentara sin refirmar:** Si una petición `GET` privada (`/v5/account/wallet-balance`, `/v5/position/list`) reutilizara los encabezados originales tras esperas exponenciales (`1s + 2s + 4s = 7s > 5000 ms`), Bybit rechazaría el reintento por ventana de firma vencida (`retCode=10002`). Por ello, Fase 1.2 regenera `X-BAPI-TIMESTAMP` y `X-BAPI-SIGN` dentro del bucle de reintentos en cada intento `GET` firmado.
3. **Invariante crítica de cero reintentos en `POST`:** Los endpoints mutables de ejecución (`POST /v5/order/create` y `POST /v5/position/trading-stop`) **nunca** pueden reintentarse automáticamente ante un `ReadTimeout`, HTTP `503` o `retCode=10006`, porque un timeout tras recepción en el motor de emparejamiento de Bybit provocaría doble ejecución o reversión accidental de posición. Por diseño estructural, `method_upper != "GET"` fija `max_attempts = 1` y `has_retry_remaining = False`.

### 1.2 Prueba Matemática del Bug `tickSize="0.10"` en `quantize_decimal`

En Python, `Decimal.quantize(step)` **únicamente toma el exponente decimal de `step` e ignora su mantisa y ceros a la derecha**:

- `Decimal("0.10").as_tuple().exponent == -2`, por lo que `value.quantize(Decimal("0.10"))` redondea a **centésimas (`0.01`)** en lugar de **décimas (`0.1`)**.
- `Decimal("0.05").as_tuple().exponent == -2`, por lo que redondeaba a `0.01` en vez de múltiplos de `0.05`.
- `Decimal("10").as_tuple().exponent == 0`, por lo que redondeaba a múltiplos de `1` en vez de múltiplos de `10`.

| Entrada (`value`) | Paso (`step`) | Modo (`rounding`) | Pre-1.2 (`value.quantize(step)`) | Post-1.2 (Múltiplos de `step`) | Estado Bybit V5 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `62141.68` | `0.10` | `ROUND_UP` | `62141.68` *(inválido para `tickSize=0.10`)* | **`62141.7`** | Múltiplo exacto (`ROUND_UP`) |
| `62141.68` | `0.10` | `ROUND_DOWN` | `62141.68` *(inválido para `tickSize=0.10`)* | **`62141.6`** | Múltiplo exacto (`ROUND_DOWN`) |
| `62141.60` | `0.10` | `ROUND_UP` | `62141.60` | **`62141.6`** | Exacto sin salto extra |
| `56075.3239` | `0.10` | `ROUND_UP` | `56075.33` *(rechazado por tick `0.10`)* | **`56075.4`** | Aceptado por `/v5/position/trading-stop` |
| `150.123` | `0.010` | `ROUND_UP` | `150.123` *(3 decimales)* | **`150.13`** | Múltiplo exacto de `0.01` |
| `100.01` | `0.05` | `ROUND_UP` | `100.01` *(no múltiplo de `0.05`)* | **`100.05`** | Múltiplo exacto de `0.05` |
| `100.04` | `0.05` | `ROUND_DOWN` | `100.04` *(no múltiplo de `0.05`)* | **`100.00`** | Múltiplo exacto de `0.05` |
| `123.4` | `10` | `ROUND_DOWN` | `123` *(no múltiplo de `10`)* | **`120`** (`format(..., "f") == "120"`) | Sin notación científica `1.2E+2` |

---

## 2. Especificación Técnica Fase 1.2 (`infra/bybit_v5_client.py`)

### 2.1 Reglas Invariantes y Alcance Mínimo

1. **Cero Desviación Matemática:** No se modificó ningún archivo en `math/`, `engine/`, `domain/`, ni `app/runner.py`. Los `52` tests previos de Fases 0, 0.5, 0.6 y 1.1 permanecen intactos y en verde.
2. **Cuantización por Múltiplos Exactos (`bybit_v5_client.py:77-110`):**
   - Valida finitud de `value` y `step > 0` finito (`NumericalInstabilityError` en caso contrario).
   - Normaliza el paso: `norm_step = step.normalize()`; si `norm_step.as_tuple().exponent` es entero `> 0`, aplica `.quantize(Decimal("1"))` para eliminar notación científica (`1E+1` $\to$ `10`).
   - Si `value >= 0` y `rounding in (ROUND_DOWN, ROUND_UP)`: calcula división entera exacta `units = value // norm_step`, `rem = value - units * norm_step`, incrementa `units += 1` si `rounding == ROUND_UP and rem > 0`, y retorna `units * norm_step`.
   - Para valores negativos u otros modos de redondeo: `units = (value / norm_step).to_integral_value(rounding=rounding)` y retorna `units * norm_step`.
   - Si el resultado tiene exponente entero `> 0`, normaliza mediante `.quantize(Decimal("1"))` para garantizar representación decimal llana (`"120"`, `"1000"`).
3. **Backoff Exponencial Acotado Solo-`GET` (`bybit_v5_client.py:42-45,268-305,353-475`):**
   - Constructor retrocompatible de `BybitV5Client` añade `max_get_retries: int = 3`, `retry_base_delay_sec: float = 1.0` y `sleep_fn: Callable[[float], None] = time.sleep`, validando no-`bool` / `>= 0` y finitud con `RiskGateViolationError`.
   - `_request_json`: aplica `max_attempts = 1 + max_get_retries` exclusivamente cuando `method.upper() == "GET"`, y `max_attempts = 1` en cualquier otro método (`POST`).
   - Condiciones reintentables solo en `GET`: `httpx.TransportError` (incluyendo `httpx.TimeoutException` / `ReadTimeout`), HTTP `429` o `500 <= status_code < 600`, y JSON `retCode == 10006`.
   - Espera exponencial `retry_base_delay_sec * (2 ** attempt)` (`1.0s`, `2.0s`, `4.0s` por defecto) y refirma HMAC-SHA256 (`timestamp_ms` fresco vía `time.time()`) en cada intento `GET` con `signed=True`.
   - Errores no transitorios (`400`, `401`, `403`, JSON malformado, `retCode` $\in \{10001, 10003, 10004\}$) fallan en `1` intento con `0` sleeps lanzando `ExchangeProtocolError` con detalle y conteo de intentos (`after {attempts_done} attempt(s)`).

### 2.2 Tabla `archivo:línea` Verificada en Disco (Fase 1.2)

| Archivo | Líneas | Bytes | Símbolos / Contratos Fase 1.2 y Rango Verificado |
| :--- | ---: | ---: | :--- |
| [implementation_plan.md](../implementation_plan.md#L389-L429) | `429` | `39,932` | Sección 8 (`L389-L429`): Contrato Phase 1.2 (`8.1` invariante, `8.2` `quantize_decimal`, `8.3` backoff solo-`GET` + refirma HMAC, `8.4` propiedad disjunta) |
| [infra/bybit_v5_client.py](../src/bocpd_kalman_ntz/infra/bybit_v5_client.py#L40-L475) | `1,142` | `43,400` | Constantes retry (`L40-L46`), `quantize_decimal` por múltiplos exactos (`L77-L110`), `BybitV5Client.__init__` (`L268-L328`, params/validación `L277-L305`), `_request_json` solo-`GET` backoff + refirma HMAC (`L353-L475`) |
| [tests/test_phase12_quantize_and_retry.py](../tests/test_phase12_quantize_and_retry.py#L46-L507) | `507` | `17,942` | `8` funciones / `15` ítems pytest: `quantize_decimal` múltiplos/exponente (`L46-L101`), `set_trading_stop` `BTCUSDT` `0.10` (`L104-L135`), `GET` `10006` recobra/agota (`L138-L204`), `GET` `429`/`503`/`ReadTimeout` (`L208-L292`), refirma HMAC `GET` firmado (`L295-L373`), invariante 0-reintentos `POST` x6 (`L378-L434`), no-transitorios/validación (`L437-L507`) |

---

## 3. Resultado Verificado de las 5 Compuertas (`.\scripts\verify_gates.ps1`)

### 3.1 Resumen de Compuertas Aprobadas (Exit Code `0`)

| Compuerta | Comando / Alcance | Resultado Verificado |
| :--- | :--- | :--- |
| **Gate 1** | Byte-level UTF-8 (sin BOM) & LF-only (`\n`) | **PASSED** (`38` archivos de código/config/docs pre-reporte verificados; `DOCS/PHASE_1_2_QUANTIZE_AND_RETRY_REPORT.md` y `DOCS/INDEX.md` verificados sin BOM ni `\r`) |
| **Gate 2** | Python AST hygiene & frontera hexagonal (`app -> engine/infra -> math -> domain`) | **PASSED** (`30` archivos Python escaneados; `0` violaciones AST, `0` tokens prohibidos) |
| **Gate 3** | `ruff check .` (`src` y `tests`) | **PASSED** (`All checks passed!`) |
| **Gate 4** | `mypy --strict src` | **PASSED** (`Success: no issues found in 22 source files`) |
| **Gate 5** | `pytest -v` | **PASSED** (`67 passed in 37.40s` — `52` tests previos + `15` ítems Fase 1.2) |

### 3.2 Salida Íntegra Capturada de las 5 Compuertas (`67/67 passed`)

```text
=== Gate 1: Byte-level UTF-8 (no BOM) & LF-only check ===
Gate 1 passed (38 files checked).
=== Gate 2: Python AST hygiene & hexagonal boundary check ===
Gate 2 passed (30 Python files scanned).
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
collecting ... collected 67 items

tests/test_bybit_adapter_mocks.py::test_hmac_sha256_signing_for_get_and_post_requests PASSED [  1%]
tests/test_bybit_adapter_mocks.py::test_kline_drops_unclosed_bar_and_sorts_ascending PASSED [  2%]
tests/test_bybit_adapter_mocks.py::test_decimal_quantization_rounding_and_minimum_thresholds PASSED [  4%]
tests/test_bybit_adapter_mocks.py::test_http_500_and_nonzero_retcode_raise_exchange_protocol_error PASSED [  5%]
tests/test_bybit_adapter_mocks.py::test_dry_run_default_makes_zero_posts_and_mainnet_url_is_blocked PASSED [  7%]
tests/test_bybit_adapter_mocks.py::test_live_demo_submit_order_sends_stop_loss_and_never_take_profit PASSED [  8%]
tests/test_bybit_adapter_mocks.py::test_sqlite_state_store_roundtrip_tamper_detection_and_forensic_log PASSED [ 10%]
tests/test_causality_no_lookahead.py::test_full_pipeline_zero_lookahead_under_future_corruption PASSED [ 11%]
tests/test_causality_no_lookahead.py::test_z_score_uses_prior_sigma_not_current_sigma PASSED [ 13%]
tests/test_math_invariants.py::test_student_t_log_predictive_matches_scipy_exact PASSED [ 14%]
tests/test_math_invariants.py::test_bocpd_and_volatility_10k_step_stress_with_flats_and_shocks PASSED [ 16%]
tests/test_math_invariants.py::test_bocpd_detects_positive_and_negative_25_sigma_jumps PASSED [ 17%]
tests/test_math_invariants.py::test_kalman_joseph_form_invariants_and_huber_clipping PASSED [ 19%]
tests/test_math_invariants.py::test_non_finite_and_non_positive_inputs_raise_numerical_instability[nan] PASSED [ 20%]
tests/test_math_invariants.py::test_non_finite_and_non_positive_inputs_raise_numerical_instability[inf] PASSED [ 22%]
tests/test_math_invariants.py::test_non_finite_and_non_positive_inputs_raise_numerical_instability[-inf] PASSED [ 23%]
tests/test_math_invariants.py::test_non_finite_and_non_positive_inputs_raise_numerical_instability[0.0] PASSED [ 25%]
tests/test_math_invariants.py::test_non_finite_and_non_positive_inputs_raise_numerical_instability[-10.0] PASSED [ 26%]
tests/test_ntz_friction_guard.py::test_compute_ntz_band_floor_interior_and_ceiling PASSED [ 28%]
tests/test_ntz_friction_guard.py::test_ntz_zero_order_invariant_holds_exact_prev_weights PASSED [ 29%]
tests/test_ntz_friction_guard.py::test_ntz_partial_rebalance_to_nearest_band_edge PASSED [ 31%]
tests/test_ntz_friction_guard.py::test_friction_gate_blocks_new_open_never_blocks_risk_reducing_exit PASSED [ 32%]
tests/test_ntz_friction_guard.py::test_covariance_and_leverage_caps_hold_under_correlation_and_post_ntz_clamp PASSED [ 34%]
tests/test_ntz_friction_guard.py::test_catastrophe_hard_stop_and_zero_take_profit_field PASSED [ 35%]
tests/test_phase05_ablation_and_stopout.py::test_ablation_stats_identical_and_constant_series PASSED [ 37%]
tests/test_phase05_ablation_and_stopout.py::test_newey_west_hac_shifted_oscillating_differential_matches_manual PASSED [ 38%]
tests/test_phase05_ablation_and_stopout.py::test_jobson_korkie_memmel_uses_per_bar_sharpe_inside_theta PASSED [ 40%]
tests/test_phase05_ablation_and_stopout.py::test_compute_ntz_saturation_stats_exact_and_tol_boundaries PASSED [ 41%]
tests/test_phase05_ablation_and_stopout.py::test_apply_ntz_control_20bar_exact_parity_with_compute_portfolio_decision PASSED [ 43%]
tests/test_phase05_ablation_and_stopout.py::test_baseline_plus_ntz_hold_rebalance_and_no_friction_gate PASSED [ 44%]
tests/test_phase05_ablation_and_stopout.py::test_intrabar_stopout_reconciles_live_flat_and_avoids_stale_rebalance PASSED [ 46%]
tests/test_phase05_ablation_and_stopout.py::test_config_rejects_invalid_sl_trigger_by_and_non_positive_warning_equity PASSED [ 47%]
tests/test_phase05_ablation_and_stopout.py::test_submit_order_includes_sl_trigger_by_mark_price_only_when_stop_loss_set PASSED [ 49%]
tests/test_phase05_ablation_and_stopout.py::test_effective_min_notional_usdt_and_capital_quantization_warning PASSED [ 50%]
tests/test_phase05_ablation_and_stopout.py::test_cycle_noop_current_preserves_nonzero_portfolio_ann_vol PASSED [ 52%]
tests/test_phase06_long_horizon_and_static_band.py::test_ledoit_wolf_identical_constant_and_invalid_inputs PASSED [ 53%]
tests/test_phase06_long_horizon_and_static_band.py::test_ledoit_wolf_matches_manual_4moment_bartlett_hac_exact PASSED [ 55%]
tests/test_phase06_long_horizon_and_static_band.py::test_ledoit_wolf_converges_to_jkm_on_iid_normal_returns PASSED [ 56%]
tests/test_phase06_long_horizon_and_static_band.py::test_ledoit_wolf_hac_inflates_se_under_ar1_autocorrelation PASSED [ 58%]
tests/test_phase06_long_horizon_and_static_band.py::test_apply_ntz_control_fixed_delta_parity_behavior_and_validation PASSED [ 59%]
tests/test_phase06_long_horizon_and_static_band.py::test_static_band_runner_matches_ablation_cell_when_bounds_collapsed PASSED [ 61%]
tests/test_phase06_long_horizon_and_static_band.py::test_evaluate_phase06_verdict_all_five_branches_and_priority PASSED [ 62%]
tests/test_phase11_trading_stop_sync.py::test_hold_ntz_syncs_trading_stop_above_deadband PASSED [ 64%]
tests/test_phase11_trading_stop_sync.py::test_deadband_suppresses_trading_stop_update_below_25bps PASSED [ 65%]
tests/test_phase11_trading_stop_sync.py::test_missing_stop_loss_bypasses_deadband_and_syncs PASSED [ 67%]
tests/test_phase11_trading_stop_sync.py::test_trading_stop_retcode_34040_vs_10001_and_http_500 PASSED [ 68%]
tests/test_phase11_trading_stop_sync.py::test_mark_price_geometry_guard_triggers_emergency_reduce_only_close[Buy-1700.0-1600.004-1600.00-1595.00-1599.00-Sell] PASSED [ 70%]
tests/test_phase11_trading_stop_sync.py::test_mark_price_geometry_guard_triggers_emergency_reduce_only_close[Buy-1700.0-1600.004-1600.00-1600.00-1599.00-Sell] PASSED [ 71%]
tests/test_phase11_trading_stop_sync.py::test_mark_price_geometry_guard_triggers_emergency_reduce_only_close[Sell-1600.0-1699.996-1700.00-1705.00-1701.00-Buy] PASSED [ 73%]
tests/test_phase11_trading_stop_sync.py::test_mark_price_geometry_guard_triggers_emergency_reduce_only_close[Sell-1600.0-1699.996-1700.00-1700.00-1701.00-Buy] PASSED [ 74%]
tests/test_phase11_trading_stop_sync.py::test_rebalance_submitted_skips_redundant_sync_while_below_min_syncs PASSED [ 76%]
tests/test_phase11_trading_stop_sync.py::test_dry_run_never_posts_and_config_validates_stop_sync_min_rel_diff PASSED [ 77%]
tests/test_phase12_quantize_and_retry.py::test_quantize_decimal_bybit_multiples_and_normalization PASSED [ 79%]
tests/test_phase12_quantize_and_retry.py::test_set_trading_stop_btcusdt_tick_size_010_sends_exact_stop_loss PASSED [ 80%]
tests/test_phase12_quantize_and_retry.py::test_get_retries_retcode_10006_recovers_and_exhausts PASSED [ 82%]
tests/test_phase12_quantize_and_retry.py::test_get_retries_http_429_503_and_read_timeout_recover[http_429] PASSED [ 83%]
tests/test_phase12_quantize_and_retry.py::test_get_retries_http_429_503_and_read_timeout_recover[http_503] PASSED [ 85%]
tests/test_phase12_quantize_and_retry.py::test_get_retries_http_429_503_and_read_timeout_recover[read_timeout] PASSED [ 86%]
tests/test_phase12_quantize_and_retry.py::test_get_exhausts_http_503_and_read_timeout PASSED [ 88%]
tests/test_phase12_quantize_and_retry.py::test_signed_get_resigns_hmac_between_retries PASSED [ 89%]
tests/test_phase12_quantize_and_retry.py::test_post_never_retries_on_transient_errors[retcode_10006-submit_order] PASSED [ 91%]
tests/test_phase12_quantize_and_retry.py::test_post_never_retries_on_transient_errors[retcode_10006-set_trading_stop] PASSED [ 92%]
tests/test_phase12_quantize_and_retry.py::test_post_never_retries_on_transient_errors[http_503-submit_order] PASSED [ 94%]
tests/test_phase12_quantize_and_retry.py::test_post_never_retries_on_transient_errors[http_503-set_trading_stop] PASSED [ 95%]
tests/test_phase12_quantize_and_retry.py::test_post_never_retries_on_transient_errors[read_timeout-submit_order] PASSED [ 97%]
tests/test_phase12_quantize_and_retry.py::test_post_never_retries_on_transient_errors[read_timeout-set_trading_stop] PASSED [ 98%]
tests/test_phase12_quantize_and_retry.py::test_get_never_retries_non_transient_errors_and_validates_params PASSED [100%]

============================= 67 passed in 37.40s =============================
ALL VERIFICATION GATES PASSED.
```
