# BOCPD-Kalman-NTZ — Reporte Forense Fase 1.3 (Auditoría Discreta 5 Años OOS con Capital Pequeño `$2,000` + `$100/mes` y Lotes Reales de Bybit)

**Versión del Motor:** `0.1.0`  
**Rama Activa:** `feat/phase1.3-discrete-2000-dca`  
**Universo Objetivo:** Perpetuos Lineales Bybit (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`), horizonte `240` (4H)  
**Ventana OOS Real Auditada:** `2022-03-03 08:00 UTC` $\to$ `2026-12-02 04:00 UTC` (`10,409` barras OOS continuas, `4.753` años, `0` huecos; `10,949` barras alineadas totales en `data/market_cache_5y.sqlite`, `wf_warmup_bars = 540`)  
**Fecha de Cierre:** `2026-12-03`  
**Veredicto Frío de Microestructura / Capital Pequeño (Fase 1.3):** **`GO_3PAIRS`** *(viabilidad discreta a `$2,000` + `$100/mes` confirmada en 3 pares; ver Nota Epistémica vs Fase 0.6 en Sección 5)*  
**Compuertas (`.\scripts\verify_gates.ps1`):** **5/5 PASSED** (`73/73` tests aprobados across `9` suites — `67` previos intactos + `6` ítems Fase 1.3, código de salida `0`)

---

## 1. Diseño Contable & Especificaciones Discretas Verificadas

### 1.1 Invariantes de Cero Desviación & Separación Contable (Anti Alfa Falso por Depósitos)

1. **Cero Desviación en Motor Vivo:** No se modificó ningún archivo en `domain/`, `math/`, `engine/`, `infra/` (`bybit_v5_client.py`, `sqlite_store.py`), `app/runner.py`, ni los módulos/tests previos de Fases 0–1.2. Los `67` tests existentes permanecen intactos y en verde.
2. **Separación Estricta TWR / MWR / PnL Neto:**
   - **TWR por Cuotas NAV:** Al primer cierre 4H de cada nuevo mes UTC (`57` aportes de `$100` desde `2022-04-01 00:00 UTC` hasta `2026-12-01 00:00 UTC`), el depósito compra cuotas al NAV pre-depósito (`shares += deposit / nav_pre_dep`), dejando la rentabilidad de la barra estrictamente neutra ante aportes de capital. `TWR_CAGR`, `TWR_Sharpe`, `TWR_Sortino`, `TWR_MaxDD` y `TWR_AnnVol` se calculan únicamente sobre la serie de retornos TWR.
   - **MWR / XIRR Anualizado:** Resuelto por Newton-Bisección con salvaguarda (`tol = 1e-10`) sobre los flujos fechados exactos (`-initial` al `open_time_ms` de la barra `540`, `-100` en cada `close_time_ms` de cambio de mes UTC, `+Final_Equity` al cierre final `2026-12-02 04:00 UTC`, base `ACT/365F`).
   - **PnL Neto en USDT:** `Final_Equity_USDT - Total_Contributed_USDT`, acompañado de `Total_Fees_USDT`, `Total_Funding_USDT`, `Orders_Executed`, `Skipped_Below_Min_Count` y `Skipped_Below_Min_Rate`.

### 1.2 Especificaciones Discretas Reales de Bybit Linear (`data/market_cache_5y.sqlite`, `2026-12-03`)

| Símbolo | `qty_step` | `min_order_qty` | `max_order_qty` | `tick_size` | `min_notional_value` | `funding_interval` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `BTCUSDT` | `0.001` | `0.001` | `1500.000` | `0.10` | `5` USDT | `480` min |
| `ETHUSDT` | `0.01` | `0.01` | `10000.00` | `0.01` | `5` USDT | `480` min |
| `SOLUSDT` | `0.1` | `0.1` | `96000.0` | `0.010` | `5` USDT | `480` min |

En cada barra 4H OOS:
- Peso vivo previo = `(qty_i * close_t) / equity_t` (idéntico a [runner.py](../src/bocpd_kalman_ntz/app/runner.py#L434-L440)).
- Stop catastrófico intravela (`4.5 * sigma_{t-1}`) cuantizado con `tick_size` (`ROUND_DOWN` Long / `ROUND_UP` Short vía Fase 1.2 `quantize_decimal`), evaluado sobre `low`/`high` de la barra siguiente y excluyendo el funding del `close_time_ms` de la barra de stop-out.
- Órdenes con `action != HOLD_NTZ` se cuantizan con `quantize_decimal(min(raw_qty, max_order_qty), qty_step, ROUND_DOWN)` verificando `q_qty >= min_order_qty` y `q_qty * close_t >= min_notional_value`; si resultan en `None`, se contabiliza `SKIPPED_BELOW_MIN` y se conserva intacta la posición discreta previa (cero fracciones sintéticas).

---

## 2. Resultados Reales — Matriz de 6 Escenarios (`5Y OOS`, `10,409` Barras)

Ejecutado mediante [run_phase13_discrete_2000.py](../scripts/run_phase13_discrete_2000.py) sobre `data/market_cache_5y.sqlite` (artefacto persistido en [phase13_discrete_2000_results.json](./artifacts/phase13_discrete_2000_results.json)):

| Escenario | Aportado | Equity Final | PnL Neto | `TWR_CAGR` | `TWR_Sharpe` | `TWR_Sortino` | `TWR_MaxDD` | `TWR_AnnVol` | `MWR_XIRR` | Comisiones | Funding Neto | Órdenes Ejec. | Omitidas `< Min` | Tasa Omitidas |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `S0_CONTINUOUS` | `$7,700` | `$10,090.16` | **`+$2,390.16`** | **+8.49%** | **1.13** | 1.90 | 7.89% | 7.47% | +9.19% | `$623.14` | `-$58.34` | `4,179` | `0` | 0.0% |
| `S1_2000_DCA100_3PAIRS` | `$7,700` | `$10,054.15` | **`+$2,354.15`** | **+8.47%** | **1.14** | **1.93** | **7.50%** | **7.36%** | **+9.07%** | `$593.45` | `-$57.16` | `4,022` | `970` | 20.0% |
| `S2_2000_NODCA_3PAIRS` | `$2,000` | `$2,893.22` | `+$893.22` | +8.08% | 1.11 | 1.88 | 7.55% | 7.22% | +8.08% | `$225.14` | `-$20.59` | `3,331` | `1,904` | 37.3% |
| `S3_2000_DCA100_ETH_SOL` | `$7,700` | `$8,966.61` | `+$1,266.61` | +4.36% | 0.71 | 1.12 | 8.70% | 6.29% | +5.16% | `$315.75` | `-$51.78` | `2,825` | `498` | 15.4% |
| `B1_RISK_FREE_4_5` | `$7,700` | `$8,794.86` | `+$1,094.86` | +4.50% | 0.00 | 0.00 | 0.00% | 0.00% | +4.50% | `$0.00` | `$0.00` | `0` | `0` | 0.0% |
| `B2_SPOT_DCA_EW` | `$7,700` | `$8,566.62` | `+$866.62` | -0.56% | 0.31 | 0.43 | 77.24% | 63.02% | +3.61% | `$7.69` | `$0.00` | `174` | `0` | 0.0% |

### 2.1 Diagnóstico de Ejecución & Omisiones por Símbolo (`S1`, `S2`, `S3`)

| Escenario | `BTCUSDT` (Exec / Skip / Skip%) | `ETHUSDT` (Exec / Skip / Skip%) | `SOLUSDT` (Exec / Skip / Skip%) | Hard Stops | Rebalances |
| :--- | :--- | :--- | :--- | ---: | ---: |
| `S1_2000_DCA100_3PAIRS` | `1,822` / `555` / `23.9%` | `1,250` / `241` / `16.7%` | `950` / `174` / `16.1%` | `139` | `3,883` |
| `S2_2000_NODCA_3PAIRS` | `1,387` / `1,130` / `45.8%` | `1,094` / `467` / `30.7%` | `850` / `307` / `27.5%` | `129` | `3,202` |
| `S3_2000_DCA100_ETH_SOL` | — | `1,541` / `306` / `17.0%` | `1,284` / `192` / `13.4%` | `94` | `2,731` |

**Observaciones Clave:**
1. **Paridad `S0` vs Fase 0.6:** `S0_CONTINUOUS` reproduce exactamente los resultados de `A1` en Fase 0.6 (`+8.49%` CAGR, `1.13` Sharpe, `1.90` Sortino, `7.89%` MaxDD, `4,179` órdenes), validando el puente contable NAV sin distorsión por depósitos.
2. **Efecto Amortiguador en `S1` (`$2,000 + $100/mes`):** Aunque `20.0%` de los intentos de rebalanceo quedan por debajo de los mínimos de Bybit (`23.9%` en `BTCUSDT`), la retención de desempeño es virtualmente completa: `TWR_CAGR = +8.47%` vs `+8.49%`, `TWR_Sharpe = 1.14` vs `1.13`, `TWR_MaxDD = 7.50%` vs `7.89%` y `Net_PnL = +$2,354.15` (**2.15x** `B1` libre de riesgo `+$1,094.86` y **2.72x** `B2` Spot DCA pasivo `+$866.62`).
3. **Por qué `S3` (`ETH/SOL` sin `BTC`) empeora:** Excluir `BTCUSDT` recorta el `TWR_Sharpe` de `1.14` a `0.71` y el `Net_PnL` de `+$2,354.15` a `+$1,266.61` (`TWR_CAGR = +4.36%`). A `$2,000` + `$100/mes`, `BTCUSDT` ejecuta `1,822` órdenes y aporta el núcleo de tendencia de `2023` (`S1 +21.84%` vs `S3 +7.92%`), `2024` (`S1 +10.66%` vs `S3 +6.02%`) y `2026` (`S1 +9.62%` vs `S3 +3.90%`).
4. **Divergencia TWR vs XIRR en `B2_SPOT_DCA_EW`:** El Spot DCA pasivo sufre `-70.93%` TWR en `2022` (`MaxDD = 77.24%`), produciendo `TWR_CAGR = -0.56%`, pero sus compras mensuales durante los mínimos de `2022`–`2023` generan `MWR_XIRR = +3.61%` (`+$866.62` neto), aún por debajo del `4.5%` libre de riesgo (`+$1,094.86`).

---

## 3. Barrido de Capital Inicial (`$500` / `$1,000` / `$2,000` / `$4,000` / `$6,000`)

### 3.1 Barrido `3PAIRS + $100/mes DCA`

| Capital Inicial | DCA/mes | Aportado | Equity Final | PnL Neto | `B1` PnL Equiv. | `TWR_CAGR` | `TWR_Sharpe` | `TWR_MaxDD` | `MWR_XIRR` | Ejec. | Omitidas | Tasa Omit. | Estado |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `$500` | `$100` | `$6,200` | `$7,838.11` | `+$1,638.11` | `+$745.80` | +8.46% | 1.15 | 7.25% | +9.33% | `3,611` | `1,468` | 29.7% | **PASS** |
| `$1,000` | `$100` | `$6,700` | `$8,576.32` | `+$1,876.32` | `+$862.15` | +8.58% | 1.16 | 7.44% | +9.21% | `3,759` | `1,256` | 25.7% | **PASS** |
| **`$2,000`** | **`$100`** | **`$7,700`** | **`$10,054.15`** | **`+$2,354.15`** | **`+$1,094.86`** | **+8.47%** | **1.14** | **7.50%** | **+9.07%** | **`4,022`** | **`970`** | **20.0%** | **PASS** |
| `$4,000` | `$100` | `$9,700` | `$13,019.74` | `+$3,319.74` | `+$1,560.27` | +8.51% | 1.14 | 7.70% | +8.94% | `4,237` | `679` | 14.2% | **PASS** |
| `$6,000` | `$100` | `$11,700` | `$15,935.51` | `+$4,235.51` | `+$2,025.68` | +8.42% | 1.13 | 7.76% | +8.78% | `4,363` | `533` | 11.2% | **PASS** |

### 3.2 Barrido `3PAIRS + $0/mes (NODCA — Peor Caso de Cuantización)`

| Capital Inicial | DCA/mes | Aportado | Equity Final | PnL Neto | `B1` PnL Equiv. | `TWR_CAGR` | `TWR_Sharpe` | `TWR_MaxDD` | `MWR_XIRR` | Ejec. | Omitidas | Tasa Omit. | Estado |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `$500` | `$0` | `$500` | `$677.56` | `+$177.56` | `+$116.35` | +6.60% | 1.00 | 6.71% | +6.60% | `1,446` | `4,561` | **77.1%** | **PASS** |
| `$1,000` | `$0` | `$1,000` | `$1,442.62` | `+$442.62` | `+$232.70` | +8.02% | 1.14 | 7.48% | +8.02% | `2,429` | `3,095` | 57.3% | **PASS** |
| `$2,000` | `$0` | `$2,000` | `$2,893.22` | `+$893.22` | `+$465.41` | +8.08% | 1.11 | 7.55% | +8.08% | `3,331` | `1,904` | 37.3% | **PASS** |
| `$4,000` | `$0` | `$4,000` | `$5,863.53` | `+$1,863.53` | `+$930.82` | +8.38% | 1.13 | 7.73% | +8.38% | `3,948` | `1,058` | 21.7% | **PASS** |
| `$6,000` | `$0` | `$6,000` | `$8,822.21` | `+$2,822.21` | `+$1,396.23` | +8.45% | 1.14 | 7.79% | +8.45% | `4,198` | `752` | 15.6% | **PASS** |

**Lectura de Microestructura:** Sin DCA, la degradación por cuantización es claramente visible en `$500` (`77.1%` de omisiones en rebalanceos, `84.4%` en `BTCUSDT`, cayendo el CAGR a `+6.60%`), y converge hacia el óptimo continuo al alcanzar `$4,000`–`$6,000` (`21.7%` $\to$ `15.6%` de omisiones, CAGR `+8.38%` $\to$ `+8.45%`). Con DCA de `$100/mes`, incluso `$2,000` inicial supera la masa crítica rápidamente (`20.0%` de omisiones agregadas sobre 5 años).

---

## 4. Desglose Anual (`2022`–`2026`): `S1` vs `B1` y `B2`

La suma telescópica del PnL anual en USDT coincide al centavo con el PnL Neto acumulado (`S1`: `-122.94 + 737.21 + 588.55 + 326.70 + 824.63 = +2,354.15`):

| Año (Barras / Ventana UTC) | Aporte Año | `S1` (`$2k+$100/m`) TWR / SR / DD / PnL | `B1` (`4.5% RF`) TWR / PnL | `B2` (`Spot DCA EW`) TWR / SR / DD / PnL | `S0` (Cont.) TWR / PnL | `S3` (`ETH/SOL`) TWR / PnL |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| **2022** (`1,822`, `03-03` $\to$ `01-01`) | `$3,000` | `-4.46%` / `-1.25` / `6.78%` / `-$122.94` | `+3.73%` / `+$91.40` | `-70.93%` / `-1.49` / `77.24%` / `-$1,789.45` | `-4.98%` / `-$135.36` | `-3.87%` / `-$113.41` |
| **2023** (`2,190`, `01-01` $\to$ `01-01`) | `$1,200` | `+21.84%` / `2.04` / `6.11%` / `+$737.21` | `+4.50%` / `+$163.78` | `+266.82%` / `2.71` / `26.33%` / `+$4,453.05` | `+21.64%` / `+$728.18` | `+7.92%` / `+$281.85` |
| **2024** (`2,196`, `01-01` $\to$ `01-01`) | `$1,200` | `+10.66%` / `1.60` / `4.03%` / `+$588.55` | `+4.51%` / `+$225.73` | `+86.51%` / `1.25` / `38.17%` / `+$6,256.47` | `+10.89%` / `+$600.22` | `+6.02%` / `+$317.27` |
| **2025** (`2,190`, `01-01` $\to$ `01-01`) | `$1,200` | `+4.23%` / `0.76` / `4.88%` / `+$326.70` | `+4.50%` / `+$289.31` | `-20.37%` / `-0.05` / `53.53%` / `-$3,079.96` | `+4.58%` / `+$350.67` | `+7.18%` / `+$472.50` |
| **2026** (`2,011`, `01-01` $\to$ `12-02`) | `$1,100` | `+9.62%` / `1.18` / `6.28%` / `+$824.63` | `+4.12%` / `+$324.63` | `-38.52%` / `-0.81` / `49.66%` / `-$4,973.50` | `+9.87%` / `+$846.45` | `+3.90%` / `+$308.39` |
| **Total OOS** (`10,409` barras) | **`$7,700`** | **`+8.47%` CAGR / `1.14` SR / `+$2,354.15`** | **`+4.50%` / `+$1,094.86`** | **`-0.56%` CAGR / `+$866.62`** | **`+8.49%` / `+$2,390.16`** | **`+4.36%` / `+$1,266.61`** |

---

## 5. Veredicto Formal Fase 1.3 & Nota Epistémica

### 5.1 Evaluación Determinista del Veredicto (`GO_3PAIRS`)

| Criterio Formal | Regla | Valor `S1` (`3PAIRS`) | Resultado `S1` | Valor `S3` (`ETH/SOL`) | Resultado `S3` |
| :--- | :--- | ---: | :--- | ---: | :--- |
| Sharpe TWR mínimo | `TWR_Sharpe >= 0.75` | `1.1410` | **PASS** | `0.7102` | FAIL |
| Supera baseline libre de riesgo | `Net_PnL_USDT > $1,094.86` | `+$2,354.15` | **PASS** | `+$1,266.61` | PASS |
| MaxDD TWR acotado | `TWR_MaxDD <= 15.00%` | `7.50%` | **PASS** | `8.70%` | **PASS** |
| Retención vs control continuo | `TWR_Sharpe >= 0.70 * 1.1274 (0.7892)` | `1.1410` (`101.2%`) | **PASS** | `0.7102` (`63.0%`) | FAIL |
| Supera a `S1` (solo si `S1` falla) | `SR_S3 > SR_S1 and PnL_S3 > PnL_S1` | — | — | `0.71 < 1.14`, `$1,267 < $2,354` | FAIL |

**Veredicto Fase 1.3:** **`GO_3PAIRS`**.

> [!IMPORTANT]
> **Separación Epistémica (Microestructura Fase 1.3 vs Significancia Estadística Fase 0.6):**
> - **Fase 1.3 (`GO_3PAIRS`):** Demuestra de forma concluyente que la restricción de lotes discretos de Bybit (`0.001 BTC`, `0.01 ETH`, `0.1 SOL`, `$5` mínimo) **no impide** operar el motor a `$2,000 USDT + $100/mes` en los 3 pares: la estrategia retiene el `101.2%` del Sharpe continuo (`1.14` vs `1.13`), conserva `99.8%` de la CAGR (`+8.47%` vs `+8.49%`) y duplica ampliamente al baseline libre de riesgo (`+$2,354.15` vs `+$1,094.86`).
> - **Fase 0.6 (`HOLD_INVESTIGATE`):** Sigue vigente como restricción de inferencia estadística a nivel algorítmico (donde `A1 vs B1` obtuvo `p_LW = 0.1044` en `base` y `p_LW = 0.1256` en `stress`, ligeramente sobre `alpha = 0.10`). Por tanto, si se decide operar en **Bybit Demo** con `$2,000 USDT + $100/mes`, la configuración válida es **`3PAIRS` (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`)** sin excluir `BTCUSDT`.

---

## 6. Inventario Verificado `archivo:línea` & Compuertas (`5/5` PASSED)

### 6.1 Tabla `archivo:línea` Verificada en Disco

| Archivo | Líneas | Bytes | Contenido y Rangos Verificados |
| :--- | ---: | ---: | :--- |
| [implementation_plan.md](../implementation_plan.md#L431-L486) | `486` | `47,731` | Sección 9 (`L431-L486`): Contrato Fase 1.3 (`9.1` invariante, `9.2` specs Bybit, `9.3` ejecución discreta + NAV TWR + XIRR, `9.4` matriz 6 escenarios + barrido, `9.5` veredicto, `9.6` propiedad disjunta) |
| [app/discrete_capital_audit.py](../src/bocpd_kalman_ntz/app/discrete_capital_audit.py#L1-L1826) | `1,826` | `69,333` | `BYBIT_LIVE_INSTRUMENT_SPECS` (`L84-L112`), dataclasses (`L116-L204`), `compute_twr_metrics` (`L272-L329`), `compute_xirr` (`L359-L461`), `simulate_continuous_control` (`L612-L831`), `simulate_discrete_engine` (`L834-L1115`), `simulate_risk_free_baseline` (`L1118-L1213`), `simulate_spot_dca_ew_baseline` (`L1216-L1344`), `evaluate_phase13_verdict` (`L1363-L1409`), `compute_annual_dca_breakdown` (`L1412-L1492`), `run_phase13_discrete_audit` (`L1495-L1722`) |
| [scripts/run_phase13_discrete_2000.py](../scripts/run_phase13_discrete_2000.py#L1-L202) | `202` | `7,664` | Formateo de tablas (`L14-L126`), `main` CLI offline 5Y (`L129-L198`) |
| [tests/test_phase13_discrete_capital_audit.py](../tests/test_phase13_discrete_capital_audit.py#L1-L572) | `572` | `21,775` | `6` tests unitarios/adversariales (`L195-L572`): neutralidad TWR (`L195-L268`), exactitud XIRR (`L271-L312`), bloqueo sub-mínimo BTC (`L315-L367`), paridad `$10M` (`L370-L405`), 3 ramas de veredicto (`L408-L481`), stop intravela tick-quantized (`L484-L572`) |
| [DOCS/artifacts/phase13_discrete_2000_results.json](./artifacts/phase13_discrete_2000_results.json) | `1,285` | `42,577` | Artefacto JSON compacto con cobertura 5Y, specs, 6 escenarios, barridos DCA/NODCA (`$500..$6,000`), desglose anual y veredicto `GO_3PAIRS` |

### 6.2 Captura Íntegra de `.\scripts\verify_gates.ps1` (`73/73 passed`, Exit Code `0`)

```text
=== Gate 1: Byte-level UTF-8 (no BOM) & LF-only check ===
Gate 1 passed (43 files checked).
=== Gate 2: Python AST hygiene & hexagonal boundary check ===
Gate 2 passed (32 Python files scanned).
=== Gate 3: ruff check . ===
All checks passed!
=== Gate 4: mypy --strict src ===
Success: no issues found in 23 source files
=== Gate 5: pytest -v ===
============================= test session starts =============================
platform win32 -- Python 3.12.10, pytest-9.2.0, pluggy-1.7.0 -- D:\Desarrollo\BOCPD-Kalman-NTZ\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: D:\Desarrollo\BOCPD-Kalman-NTZ
configfile: pyproject.toml
testpaths: tests
plugins: anyio-4.16.0
collecting ... collected 73 items

tests/test_bybit_adapter_mocks.py::test_hmac_sha256_signing_for_get_and_post_requests PASSED [  1%]
tests/test_bybit_adapter_mocks.py::test_kline_drops_unclosed_bar_and_sorts_ascending PASSED [  2%]
tests/test_bybit_adapter_mocks.py::test_decimal_quantization_rounding_and_minimum_thresholds PASSED [  4%]
tests/test_bybit_adapter_mocks.py::test_http_500_and_nonzero_retcode_raise_exchange_protocol_error PASSED [  5%]
tests/test_bybit_adapter_mocks.py::test_dry_run_default_makes_zero_posts_and_mainnet_url_is_blocked PASSED [  6%]
tests/test_bybit_adapter_mocks.py::test_live_demo_submit_order_sends_stop_loss_and_never_take_profit PASSED [  8%]
tests/test_bybit_adapter_mocks.py::test_sqlite_state_store_roundtrip_tamper_detection_and_forensic_log PASSED [  9%]
tests/test_causality_no_lookahead.py::test_full_pipeline_zero_lookahead_under_future_corruption PASSED [ 10%]
tests/test_causality_no_lookahead.py::test_z_score_uses_prior_sigma_not_current_sigma PASSED [ 12%]
tests/test_math_invariants.py::test_student_t_log_predictive_matches_scipy_exact PASSED [ 13%]
tests/test_math_invariants.py::test_bocpd_and_volatility_10k_step_stress_with_flats_and_shocks PASSED [ 15%]
tests/test_math_invariants.py::test_bocpd_detects_positive_and_negative_25_sigma_jumps PASSED [ 16%]
tests/test_math_invariants.py::test_kalman_joseph_form_invariants_and_huber_clipping PASSED [ 17%]
tests/test_math_invariants.py::test_non_finite_and_non_positive_inputs_raise_numerical_instability[nan] PASSED [ 19%]
tests/test_math_invariants.py::test_non_finite_and_non_positive_inputs_raise_numerical_instability[inf] PASSED [ 20%]
tests/test_math_invariants.py::test_non_finite_and_non_positive_inputs_raise_numerical_instability[-inf] PASSED [ 21%]
tests/test_math_invariants.py::test_non_finite_and_non_positive_inputs_raise_numerical_instability[0.0] PASSED [ 23%]
tests/test_math_invariants.py::test_non_finite_and_non_positive_inputs_raise_numerical_instability[-10.0] PASSED [ 24%]
tests/test_ntz_friction_guard.py::test_compute_ntz_band_floor_interior_and_ceiling PASSED [ 26%]
tests/test_ntz_friction_guard.py::test_ntz_zero_order_invariant_holds_exact_prev_weights PASSED [ 27%]
tests/test_ntz_friction_guard.py::test_ntz_partial_rebalance_to_nearest_band_edge PASSED [ 28%]
tests/test_ntz_friction_guard.py::test_friction_gate_blocks_new_open_never_blocks_risk_reducing_exit PASSED [ 30%]
tests/test_ntz_friction_guard.py::test_covariance_and_leverage_caps_hold_under_correlation_and_post_ntz_clamp PASSED [ 31%]
tests/test_ntz_friction_guard.py::test_catastrophe_hard_stop_and_zero_take_profit_field PASSED [ 32%]
tests/test_phase05_ablation_and_stopout.py::test_ablation_stats_identical_and_constant_series PASSED [ 34%]
tests/test_phase05_ablation_and_stopout.py::test_newey_west_hac_shifted_oscillating_differential_matches_manual PASSED [ 35%]
tests/test_phase05_ablation_and_stopout.py::test_jobson_korkie_memmel_uses_per_bar_sharpe_inside_theta PASSED [ 36%]
tests/test_phase05_ablation_and_stopout.py::test_compute_ntz_saturation_stats_exact_and_tol_boundaries PASSED [ 38%]
tests/test_phase05_ablation_and_stopout.py::test_apply_ntz_control_20bar_exact_parity_with_compute_portfolio_decision PASSED [ 39%]
tests/test_phase05_ablation_and_stopout.py::test_baseline_plus_ntz_hold_rebalance_and_no_friction_gate PASSED [ 41%]
tests/test_phase05_ablation_and_stopout.py::test_intrabar_stopout_reconciles_live_flat_and_avoids_stale_rebalance PASSED [ 42%]
tests/test_phase05_ablation_and_stopout.py::test_config_rejects_invalid_sl_trigger_by_and_non_positive_warning_equity PASSED [ 43%]
tests/test_phase05_ablation_and_stopout.py::test_submit_order_includes_sl_trigger_by_mark_price_only_when_stop_loss_set PASSED [ 45%]
tests/test_phase05_ablation_and_stopout.py::test_effective_min_notional_usdt_and_capital_quantization_warning PASSED [ 46%]
tests/test_phase05_ablation_and_stopout.py::test_cycle_noop_current_preserves_nonzero_portfolio_ann_vol PASSED [ 47%]
tests/test_phase06_long_horizon_and_static_band.py::test_ledoit_wolf_identical_constant_and_invalid_inputs PASSED [ 49%]
tests/test_phase06_long_horizon_and_static_band.py::test_ledoit_wolf_matches_manual_4moment_bartlett_hac_exact PASSED [ 50%]
tests/test_phase06_long_horizon_and_static_band.py::test_ledoit_wolf_converges_to_jkm_on_iid_normal_returns PASSED [ 52%]
tests/test_phase06_long_horizon_and_static_band.py::test_ledoit_wolf_hac_inflates_se_under_ar1_autocorrelation PASSED [ 53%]
tests/test_phase06_long_horizon_and_static_band.py::test_apply_ntz_control_fixed_delta_parity_behavior_and_validation PASSED [ 54%]
tests/test_phase06_long_horizon_and_static_band.py::test_static_band_runner_matches_ablation_cell_when_bounds_collapsed PASSED [ 56%]
tests/test_phase06_long_horizon_and_static_band.py::test_evaluate_phase06_verdict_all_five_branches_and_priority PASSED [ 57%]
tests/test_phase11_trading_stop_sync.py::test_hold_ntz_syncs_trading_stop_above_deadband PASSED [ 58%]
tests/test_phase11_trading_stop_sync.py::test_deadband_suppresses_trading_stop_update_below_25bps PASSED [ 60%]
tests/test_phase11_trading_stop_sync.py::test_missing_stop_loss_bypasses_deadband_and_syncs PASSED [ 61%]
tests/test_phase11_trading_stop_sync.py::test_trading_stop_retcode_34040_vs_10001_and_http_500 PASSED [ 63%]
tests/test_phase11_trading_stop_sync.py::test_mark_price_geometry_guard_triggers_emergency_reduce_only_close[Buy-1700.0-1600.004-1600.00-1595.00-1599.00-Sell] PASSED [ 64%]
tests/test_phase11_trading_stop_sync.py::test_mark_price_geometry_guard_triggers_emergency_reduce_only_close[Buy-1700.0-1600.004-1600.00-1600.00-1599.00-Sell] PASSED [ 65%]
tests/test_phase11_trading_stop_sync.py::test_mark_price_geometry_guard_triggers_emergency_reduce_only_close[Sell-1600.0-1699.996-1700.00-1705.00-1701.00-Buy] PASSED [ 67%]
tests/test_phase11_trading_stop_sync.py::test_mark_price_geometry_guard_triggers_emergency_reduce_only_close[Sell-1600.0-1699.996-1700.00-1700.00-1701.00-Buy] PASSED [ 68%]
tests/test_phase11_trading_stop_sync.py::test_rebalance_submitted_skips_redundant_sync_while_below_min_syncs PASSED [ 69%]
tests/test_phase11_trading_stop_sync.py::test_dry_run_never_posts_and_config_validates_stop_sync_min_rel_diff PASSED [ 71%]
tests/test_phase12_quantize_and_retry.py::test_quantize_decimal_bybit_multiples_and_normalization PASSED [ 72%]
tests/test_phase12_quantize_and_retry.py::test_set_trading_stop_btcusdt_tick_size_010_sends_exact_stop_loss PASSED [ 73%]
tests/test_phase12_quantize_and_retry.py::test_get_retries_retcode_10006_recovers_and_exhausts PASSED [ 75%]
tests/test_phase12_quantize_and_retry.py::test_get_retries_http_429_503_and_read_timeout_recover[http_429] PASSED [ 76%]
tests/test_phase12_quantize_and_retry.py::test_get_retries_http_429_503_and_read_timeout_recover[http_503] PASSED [ 78%]
tests/test_phase12_quantize_and_retry.py::test_get_retries_http_429_503_and_read_timeout_recover[read_timeout] PASSED [ 79%]
tests/test_phase12_quantize_and_retry.py::test_get_exhausts_http_503_and_read_timeout PASSED [ 80%]
tests/test_phase12_quantize_and_retry.py::test_signed_get_resigns_hmac_between_retries PASSED [ 82%]
tests/test_phase12_quantize_and_retry.py::test_post_never_retries_on_transient_errors[retcode_10006-submit_order] PASSED [ 83%]
tests/test_phase12_quantize_and_retry.py::test_post_never_retries_on_transient_errors[retcode_10006-set_trading_stop] PASSED [ 84%]
tests/test_phase12_quantize_and_retry.py::test_post_never_retries_on_transient_errors[http_503-submit_order] PASSED [ 86%]
tests/test_phase12_quantize_and_retry.py::test_post_never_retries_on_transient_errors[http_503-set_trading_stop] PASSED [ 87%]
tests/test_phase12_quantize_and_retry.py::test_post_never_retries_on_transient_errors[read_timeout-submit_order] PASSED [ 89%]
tests/test_phase12_quantize_and_retry.py::test_post_never_retries_on_transient_errors[read_timeout-set_trading_stop] PASSED [ 90%]
tests/test_phase12_quantize_and_retry.py::test_get_never_retries_non_transient_errors_and_validates_params PASSED [ 91%]
tests/test_phase13_discrete_capital_audit.py::test_twr_neutrality_under_monthly_dca_zero_return PASSED [ 93%]
tests/test_phase13_discrete_capital_audit.py::test_xirr_accuracy_known_compounding_rates_and_validation PASSED [ 94%]
tests/test_phase13_discrete_capital_audit.py::test_discrete_quantization_blocks_subminimum_btc_orders PASSED [ 95%]
tests/test_phase13_discrete_capital_audit.py::test_asymptotic_parity_large_equity_matches_continuous_control PASSED [ 97%]
tests/test_phase13_discrete_capital_audit.py::test_verdict_evaluator_all_branches_and_sweep_breakeven PASSED [ 98%]
tests/test_phase13_discrete_capital_audit.py::test_discrete_intrabar_hard_stop_tick_quantization_and_funding_exclusion PASSED [100%]

============================= 73 passed in 43.42s =============================
ALL VERIFICATION GATES PASSED.
```
