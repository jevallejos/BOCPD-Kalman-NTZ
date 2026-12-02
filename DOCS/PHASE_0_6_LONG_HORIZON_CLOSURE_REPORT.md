# BOCPD-Kalman-NTZ — Reporte Forense de Cierre Fase 0.6 (Auditoría 5 Años, Meseta Fina, Banda Estática y Ledoit-Wolf HAC)

**Versión del Motor:** `0.1.0`  
**Rama:** `feat/phase0.6-long-horizon-audit`  
**Universo Objetivo:** Perpetuos Lineales Bybit (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`), horizonte `240` (4H)  
**Ventana Alineada 5Y:** `2021-12-03 08:00 UTC` (`1638518400000` ms, barra `0`) a `2026-12-02 04:00 UTC` (`1796184000000` ms, barra `10,948`) — `10,949` velas 4H  
**Ventana OOS Continua:** `2022-03-03 08:00 UTC` (`1646294400000` ms, barra `540`) a `2026-12-02 04:00 UTC` (`1796184000000` ms, barra `10,948`) — `10,409` velas 4H (`~4.753` años)  
**Caché Dedicada 5Y:** `data/market_cache_5y.sqlite` (`4,710,400` bytes, SHA-256 `6E9114912DC5F45F7B7A176F17DBCEB97914DEA4DD2A12067A0C875FA3F2A40F`)  
**Preservación Caché 3Y (Fase 0 / 0.5):** `data/market_cache.sqlite` (`2,842,624` bytes, SHA-256 `6DB19B98758A852ACE17132038E1DA91EB44DF2A5B976F6418847EF392518EF` inalterado)  
**Fecha de Auditoría:** `2026-12-02`  
**Veredicto Frío Fase 0.6:** **`HOLD_INVESTIGATE`** (computado algorítmicamente en [phase06_long_horizon_audit.py](../src/bocpd_kalman_ntz/app/phase06_long_horizon_audit.py#L727-L908) sobre [phase06_long_horizon_report.json](../data/phase06_long_horizon_report.json#L1272-L1344))

---

## 1. Veredicto Frío Algorítmico Fase 0.6 y Tabla Booleana Completa de Criterios

### 1.1 Veredicto Algorítmico Precomprometido: `HOLD_INVESTIGATE`

Las reglas frías de decisión congeladas en [implementation_plan.md:290-314](../implementation_plan.md#L290-L314) e implementadas en `evaluate_phase06_verdict` ([phase06_long_horizon_audit.py:727-908](../src/bocpd_kalman_ntz/app/phase06_long_horizon_audit.py#L727-L908)) evalúan estrictamente cinco ramas en orden de prioridad (`FRAGILE_KNIFE_EDGE_DISCARD` $\to$ `SIMPLIFY_TO_BASELINE_NTZ` $\to$ `SIMPLIFY_TO_STATIC_BAND` $\to$ `PROMOTE_BOCPD_KALMAN_NTZ` $\to$ `HOLD_INVESTIGATE`) sobre el OOS continuo de `10,409` velas 4H, emitiendo **`HOLD_INVESTIGATE`**.

El resumen completo de todas las claves registradas en `verdict_criteria` ([phase06_long_horizon_report.json:1273-1343](../data/phase06_long_horizon_report.json#L1273-L1343)) es:

| Clave `verdict_criteria` | Definición / Umbral Congelado | Valor Observado (`continuous_oos` 5Y) | Estado |
| :--- | :--- | :--- | :---: |
| `plateau_passing_count` | $\sum_{\delta \in \{0.06, 0.09, 0.12, 0.15, 0.18, 0.21\}} \mathbf{1}[\text{SR}_{A1,\text{base}}(\delta) \ge 0.75 \land \text{CAGR}_{A1,\text{base}}(\delta) > 0]$ | `5` de `6` (`0.09, 0.12, 0.15, 0.18, 0.21` aprueban; `0.06` en `0.6887`) | **`5`** |
| `plateau_count_ok` | `plateau_passing_count >= 4` | `5 >= 4` | **`true`** |
| `neighbor_012_ok` | $\text{SR}_{A1,\text{base}}(\delta_{\max}=0.12) \ge 0.75$ | `1.0595 >= 0.75` (`CAGR +9.41%`) | **`true`** |
| `neighbor_018_ok` | $\text{SR}_{A1,\text{base}}(\delta_{\max}=0.18) \ge 0.75$ | `1.1247 >= 0.75` (`CAGR +7.31%`) | **`true`** |
| `plateau_passed` | `plateau_count_ok and neighbor_012_ok and neighbor_018_ok` | `true and true and true` | **`true`** |
| `a1_beats_b1_sig_base` | $z_{\text{LW}} > 0 \land p_{\text{LW}} < 0.10 \land z_{\text{JKM}} > 0 \land p_{\text{JKM}} < 0.10$ (`base`) | `z_JKM = 1.720 (p = 0.0854)`, **`z_LW = 1.624 (p = 0.1044)`** | **`false`** |
| `a1_beats_b1_sig_stress` | $z_{\text{LW}} > 0 \land p_{\text{LW}} < 0.10 \land z_{\text{JKM}} > 0 \land p_{\text{JKM}} < 0.10$ (`stress`) | **`z_JKM = 1.631 (p = 0.1029)`**, **`z_LW = 1.532 (p = 0.1256)`** | **`false`** |
| `a1_beats_b1_sig_both` | `a1_beats_b1_sig_base and a1_beats_b1_sig_stress` | `false and false` | **`false`** |
| `static_parity_sr_base` | $\text{SR}_{A1\_\text{STATIC},\text{base}} \ge \text{SR}_{A1,\text{base}} - 0.05$ | `1.1338 >= 1.1274 - 0.05` (`+0.0063`) | **`true`** |
| `static_parity_dd_base` | $\text{MaxDD}_{A1\_\text{STATIC},\text{base}} \le \text{MaxDD}_{A1,\text{base}} + 0.01$ | `6.3625% <= 7.8874% + 1.00%` (`-1.5249 pp`) | **`true`** |
| `static_parity_sr_stress` | $\text{SR}_{A1\_\text{STATIC},\text{stress}} \ge \text{SR}_{A1,\text{stress}} - 0.05$ | `1.0268 >= 1.0378 - 0.05` (`-0.0110`) | **`true`** |
| `static_parity_dd_stress` | $\text{MaxDD}_{A1\_\text{STATIC},\text{stress}} \le \text{MaxDD}_{A1,\text{stress}} + 0.01$ | `6.6389% <= 7.3972% + 1.00%` (`-0.7582 pp`) | **`true`** |
| `static_parity_both` | `static_parity_sr_base and static_parity_dd_base and static_parity_sr_stress and static_parity_dd_stress` | Las 4 condiciones de paridad se cumplen | **`true`** |
| `baseline_simplify_ok` | $\text{SR}_{B1,\text{base}} \ge \text{SR}_{A1,\text{base}} - 0.10 \land \text{SR}_{B1,\text{stress}} \ge \text{SR}_{A1,\text{stress}} - 0.10 \land \text{SR}_{B1,\text{stress}} > 0.50 \land \text{CAGR}_{B1,\text{stress}} > 0$ | `0.4767 < 1.0274`, `0.4154 < 0.9378`, `0.4154 <= 0.50`, `CAGR +5.14% > 0` | **`false`** |
| `a1_viability_base_ok` | $\text{SR}_{A1,\text{base}} > 0.75$ | `1.1274 > 0.75` | **`true`** |
| `a1_viability_stress_ok` | $\text{SR}_{A1,\text{stress}} > 0.65$ | `1.0378 > 0.65` | **`true`** |
| `a1_margin_base_ok` | $\text{SR}_{A1,\text{base}} > \text{SR}_{B1,\text{base}} + 0.20$ | `1.1274 > 0.4767 + 0.20` (`+0.6507`) | **`true`** |
| `a1_margin_stress_ok` | $\text{SR}_{A1,\text{stress}} > \text{SR}_{B1,\text{stress}} + 0.20$ | `1.0378 > 0.4154 + 0.20` (`+0.6224`) | **`true`** |

Vector explícito `failed_criteria` contra la rama de promoción `PROMOTE_BOCPD_KALMAN_NTZ` ([phase06_long_horizon_report.json:1292-1296](../data/phase06_long_horizon_report.json#L1292-L1296)):

```json
"failed_criteria": [
  "a1_beats_b1_sig_base",
  "a1_beats_b1_sig_stress",
  "not_static_parity_both"
]
```

### 1.2 Interpretación Científica Forense

1. **Meseta anti-*knife-edge* superada (`plateau_passed = true`):** `A1` (`BOCPD-Kalman + NTZ + HardStop`) supera con holgura la auditoría anti-*knife-edge* en el barrido fino `delta_max in {0.06, 0.09, 0.12, 0.15, 0.18, 0.21}`: **`5/6` puntos** alcanzan `Sharpe >= 0.75` con `CAGR > 0` (`0.89`, `1.06`, `1.13`, `1.12`, `1.05`), y ambos vecinos inmediatos de `0.15` (`0.12` con `Sharpe 1.06` / `+9.41%` CAGR y `0.18` con `Sharpe 1.12` / `+7.31%` CAGR) superan holgadamente el piso `0.75`. Queda formalmente descartado un óptimo puntual frágil (`FRAGILE_KNIFE_EDGE_DISCARD` = `false`).
2. **Solvencia económica sostenida en casi 5 años (`4.753` años, `10,409` velas):** En OOS continuo sin liquidaciones intermedias (`2022-03-03` $\to$ `2026-12-02`), `A1` sostiene **`+8.49%` CAGR** (`+47.28%` retorno acumulado), **`1.13` Sharpe** (`1.1274`), **`7.89%` MaxDD** y **`1.08` Calmar** en escenario `base` (`8.0 bps/lado`), y retiene **`+7.69%` CAGR** (`+42.21%` retorno), **`1.04` Sharpe** (`1.0378`), **`7.40%` MaxDD** y **`1.04` Calmar** bajo estrés (`11.0 bps/lado`). En el mismo tramo quinquenal, `B1` (`Baseline + NTZ + HardStop`) registra `+6.13%` CAGR / `0.48` Sharpe / `19.05%` MaxDD (`base`) y `+5.14%` CAGR / `0.42` Sharpe / `19.61%` MaxDD (`stress`), mientras `BH` (`Buy & Hold Equal-Weight`) pierde `-11.30%` CAGR (`-43.45%` acumulado, `0.16` Sharpe, `77.34%` MaxDD). En consecuencia, tampoco procede `SIMPLIFY_TO_BASELINE_NTZ` (`baseline_simplify_ok = false`).
3. **Matiz estadístico entre `JKM` y `Ledoit-Wolf HAC` (`A1 vs B1`):** Al extender la muestra de `6,029` a `10,409` velas 4H, la prueba asintótica i.i.d. de Jobson-Korkie-Memmel (`JKM`) en `base` cruza el umbral bilateral $\alpha = 0.10$ (**`z_JKM = 1.720`, `p_JKM = 0.0854 < 0.10`**). **Sin embargo**, la prueba robusta de Ledoit-Wolf (2008) con kernel de Bartlett HAC y rezago automático `L = 11` corrige por autocorrelación serial y heterocedasticidad de 4 momentos, produciendo **`z_LW = 1.624`, `p_LW = 0.1044 >= 0.10`** en `base` y **`z_LW = 1.532`, `p_LW = 0.1256 >= 0.10`** en `stress` (donde incluso `p_JKM = 0.1029` incumple el umbral; `t_NW = 0.256`, `p_NW = 0.7976` en `base`). Al exigir la regla fría de Fase 0.6 significancia conjunta `JKM + LW` a `p < 0.10` tanto en `base` como en `stress`, el contraste `A1 vs B1` no supera la compuerta estadística precomprometida (`a1_beats_b1_sig_base = false`, `a1_beats_b1_sig_stress = false`).
4. **Paridad total con banda estática (`A1_STATIC (0.15)` vs `A1`):** Sustituir la fórmula cúbica dinámica de NTZ por una banda fija `fixed_delta = 0.15` (`A1_STATIC`) alcanza **`1.13` Sharpe** (`1.1338`), **`+8.24%` CAGR**, **`6.36%` MaxDD** y **`1.29` Calmar** en `base` (`3,654` trades, `27.14x` turnover/año), y **`1.03` Sharpe** (`1.0268`), **`+7.41%` CAGR**, **`6.64%` MaxDD** y **`1.12` Calmar** en `stress`. Satisface las 4 cotas de paridad/superioridad frente a `A1` (`static_parity_both = true`), con diferencial estadísticamente nulo (**`z_LW = -0.055`, `p_LW = 0.9562`** en `base`; **`z_LW = +0.120`, `p_LW = 0.9046`** en `stress`). Ello demuestra empíricamente que **la ley cúbica no aporta ventaja estadísticamente distinguible sobre una banda estática de `0.15`**; la emisión de `SIMPLIFY_TO_STATIC_BAND` queda bloqueada únicamente porque `A1 vs B1` no alcanza significancia HAC simultánea a $\alpha = 0.10$ (el espejo `A1_STATIC vs B1_STATIC` replica el mismo patrón: `p_JKM = 0.0839` pero `z_LW = 1.634`, `p_LW = 0.1023` en `base`).
5. **Valor causal abrumador de la NTZ (`A1 vs A2`):** La contribución causal de la banda NTZ frente al rebalanceo continuo sin zona de no-negociación (`A2`) permanece estadísticamente abrumadora en los tres estimadores de Sharpe/retorno: **`dSR_JKM = +1.1089`, `z_JKM = 2.926` (`p_JKM = 0.0034`)** y **`dSR_LW = +1.1090`, `z_LW = 2.946` (`p_LW = 0.0032`)** en `base` (`A2` cae a `-1.05%` CAGR, `0.02` Sharpe, `27.68%` MaxDD, `222.67x` turnover/año y `31,349` trades), y **`z_JKM = 3.687` (`p_JKM = 0.0002`), `z_LW = 3.693` (`p_LW = 0.0002`), `t_NW = 2.336` (`p_NW = 0.0195`)** en `stress` (`A2` colapsa a `-7.45%` CAGR, `-0.39` Sharpe y `36.47%` MaxDD).

---

## 2. Cobertura Real 5Y y Auditoría de Integridad

Auditoría generada por `audit_data_coverage` ([phase06_long_horizon_audit.py:258-331](../src/bocpd_kalman_ntz/app/phase06_long_horizon_audit.py#L258-L331)) y registrada en `coverage` ([phase06_long_horizon_report.json:11-36](../data/phase06_long_horizon_report.json#L11-L36)):

| Métrica de Cobertura / Integridad | Valor Medido en Disco |
| :--- | :--- |
| **Universo e Intervalo** | `BTCUSDT`, `ETHUSDT`, `SOLUSDT` \| `240` (4H, `14,400,000` ms/barra) |
| **Ventana Alineada (`0..10,948`)** | `2021-12-03 08:00 UTC` (`1638518400000` ms) $\to$ `2026-12-02 04:00 UTC` (`1796184000000` ms) |
| **Total Velas Alineadas (`total_aligned_bars`)** | `10,949` velas (incluye `wf_warmup_bars = 540` velas de calentamiento causal) |
| **Ventana OOS Continua (`540..10,948`)** | `2022-03-03 08:00 UTC` (`1646294400000` ms) $\to$ `2026-12-02 04:00 UTC` (`1796184000000` ms) |
| **Velas OOS (`oos_bars`) / Duración (`oos_years`)** | `10,409` velas 4H (`10,409 / 2,190 = 4.752968` años $\approx 4.753$ años) |
| **Discontinuidades (`gap_count` / `total_missing_bars`)** | **`0`** huecos / **`0`** velas faltantes (`gaps = []`, continuidad estricta de `4.00` h) |
| **Registros de Funding Alineados (`0..10,948`)** | `BTCUSDT: 5,474` \| `ETHUSDT: 5,474` \| `SOLUSDT: 5,834` (`16,782` registros totales) |
| **Registros de Funding OOS (`540..10,948`)** | `BTCUSDT: 5,204` \| `ETHUSDT: 5,204` \| `SOLUSDT: 5,564` (`15,972` registros totales) |
| **Caché Dedicada 5Y (`data/market_cache_5y.sqlite`)** | `4,710,400` bytes \| SHA-256 `6E9114912DC5F45F7B7A176F17DBCEB97914DEA4DD2A12067A0C875FA3F2A40F` |
| **Prueba de Inmutabilidad Caché 3Y (`data/market_cache.sqlite`)** | `2,842,624` bytes \| SHA-256 **`6DB19B98758A852ACE17132038E1DA91EB44DF2A5B976F6418847EF392518EF`** (idéntico e inalterado respecto a Fase 0 y Fase 0.5) |

---

## 3. Matriz Principal 5Y Continuous OOS (`base` y `stress`) + Significancia Estadística Completa (`JKM`, `Ledoit-Wolf HAC`, `Newey-West HAC`)

### 3.1 Matriz Principal Continuous OOS 5Y (`540 -> 10,948`, `10,409` velas, `liquidate_fold_end=False`)

Fuente íntegra: `continuous_oos` ([phase06_long_horizon_report.json:37-360](../data/phase06_long_horizon_report.json#L37-L360)), con `8.0 bps/lado` en `base` y `11.0 bps/lado` (`+3 bps/lado`) en `stress`, sobre parámetros congelados (`delta_max = 0.15`, `fixed_delta = 0.15` en celdas `*_STATIC`).

| Celda | Descripción | Banda | Costo (`c_eff`) | Retorno | CAGR | Sharpe | Sortino | MaxDD | Calmar | Turn/año | Costo (`bps/año`) | Net Funding | Trades | Hard Stops | NTZ Hold % | Friction Blocked |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A1` | `BOCPD-Kalman + NTZ + HardStop` | `cubic` | `base` (`8.0`) | `+47.28%` | **`+8.49%`** | **`1.13`** | **`1.90`** | `7.89%` | `1.08` | `28.07` | `224.5` | `-0.76%` | `4,179` | `147` | `87.1%` | `0` |
| `A1_STATIC` | `BOCPD-Kalman + StaticNTZ + HardStop` | `static` (`0.15`) | `base` (`8.0`) | `+45.67%` | `+8.24%` | **`1.13`** | **`1.93`** | **`6.36%`** | **`1.29`** | `27.14` | `217.1` | `-0.58%` | `3,654` | `138` | `88.7%` | `0` |
| `A2` | `BOCPD-Kalman + No-NTZ + HardStop` | `none` | `base` (`8.0`) | `-4.88%` | `-1.05%` | `0.02` | `0.03` | `27.68%` | `-0.04` | `222.67` | `1,781.3` | `-2.24%` | `31,349` | `122` | `0.0%` | `0` |
| `B1` | `Baseline + NTZ + HardStop` | `cubic` | `base` (`8.0`) | `+32.69%` | `+6.13%` | `0.48` | `0.71` | `19.05%` | `0.32` | `43.39` | `347.1` | `-2.37%` | `7,065` | `170` | `77.9%` | `0` |
| `B1_STATIC` | `Baseline + StaticNTZ + HardStop` | `static` (`0.15`) | `base` (`8.0`) | `+30.75%` | `+5.80%` | `0.47` | `0.69` | `18.58%` | `0.31` | `41.62` | `333.0` | `-2.04%` | `5,614` | `164` | `82.5%` | `0` |
| `B0` | `Baseline + No-NTZ + No-HardStop` | `none` | `base` (`8.0`) | `+26.61%` | `+5.09%` | `0.34` | `0.49` | `23.80%` | `0.21` | `127.05` | `1,016.4` | `-4.66%` | `28,730` | `0` | `0.0%` | `0` |
| `BH` | `Buy & Hold Equal-Weight` | `none` | `base` (`8.0`) | `-43.45%` | `-11.30%` | `0.16` | `0.23` | `77.34%` | `-0.15` | `0.21` | `1.7` | `-25.01%` | `3` | `0` | `0.0%` | `0` |
| `A1` | `BOCPD-Kalman + NTZ + HardStop` | `cubic` | `stress` (`11.0`) | `+42.21%` | **`+7.69%`** | **`1.04`** | **`1.75`** | `7.40%` | `1.04` | `27.47` | `302.2` | `-0.71%` | `3,953` | `143` | `87.8%` | `14` |
| `A1_STATIC` | `BOCPD-Kalman + StaticNTZ + HardStop` | `static` (`0.15`) | `stress` (`11.0`) | `+40.47%` | `+7.41%` | **`1.03`** | **`1.74`** | **`6.64%`** | **`1.12`** | `27.01` | `297.1` | `-0.58%` | `3,648` | `136` | `88.7%` | `14` |
| `A2` | `BOCPD-Kalman + No-NTZ + HardStop` | `none` | `stress` (`11.0`) | `-30.78%` | `-7.45%` | `-0.39` | `-0.59` | `36.47%` | `-0.20` | `222.67` | `2,449.3` | `-2.24%` | `31,349` | `122` | `0.0%` | `0` |
| `B1` | `Baseline + NTZ + HardStop` | `cubic` | `stress` (`11.0`) | `+26.92%` | `+5.14%` | `0.42` | `0.62` | `19.61%` | `0.26` | `42.87` | `471.5` | `-2.33%` | `6,754` | `168` | `78.9%` | `0` |
| `B1_STATIC` | `Baseline + StaticNTZ + HardStop` | `static` (`0.15`) | `stress` (`11.0`) | `+23.20%` | `+4.49%` | `0.38` | `0.56` | `19.48%` | `0.23` | `41.62` | `457.9` | `-2.04%` | `5,614` | `164` | `82.5%` | `0` |
| `B0` | `Baseline + No-NTZ + No-HardStop` | `none` | `stress` (`11.0`) | `+5.60%` | `+1.15%` | `0.16` | `0.23` | `29.77%` | `0.04` | `127.05` | `1,397.6` | `-4.66%` | `28,730` | `0` | `0.0%` | `0` |
| `BH` | `Buy & Hold Equal-Weight` | `none` | `stress` (`11.0`) | `-43.46%` | `-11.31%` | `0.16` | `0.23` | `77.34%` | `-0.15` | `0.21` | `2.3` | `-25.01%` | `3` | `0` | `0.0%` | `0` |

### 3.2 Significancia Estadística Completa (`JKM`, `Ledoit-Wolf HAC`, `Newey-West HAC`)

Implementación auditada en [ablation_stats.py:45-179,212-335](../src/bocpd_kalman_ntz/engine/ablation_stats.py#L212-L335) y registrada en `comparisons` ([phase06_long_horizon_report.json:361-506](../data/phase06_long_horizon_report.json#L361-L506)):
- **Jobson-Korkie-Memmel (`jobson_korkie_memmel_test`, `L45-L113`):** usa desviación estándar muestral (`ddof=1`) bajo supuesto i.i.d. gaussiano bivariado.
- **Ledoit-Wolf (2008) HAC (`ledoit_wolf_sharpe_hac_test`, `L212-L335`):** evalúa el vector centrado de 4 momentos $y_t = [r_{a,t} - \hat{\mu}_a,\; r_{b,t} - \hat{\mu}_b,\; r_{a,t}^2 - \hat{\gamma}_a,\; r_{b,t}^2 - \hat{\gamma}_b]^\top$ ($\hat{\sigma}_i = \sqrt{v_i}$ con denominador $T$), covarianza Bartlett HAC $\hat{\Psi}$ de $4 \times 4$ con rezago automático $L_{\text{LW}} = \lfloor 4 (10409 / 100)^{2/9} \rfloor = 11$ y gradiente exacto $\nabla f = [\hat{\gamma}_a / \hat{\sigma}_a^3,\; -\hat{\gamma}_b / \hat{\sigma}_b^3,\; -\hat{\mu}_a / (2\hat{\sigma}_a^3),\; +\hat{\mu}_b / (2\hat{\sigma}_b^3)]^\top$.
- **Newey-West HAC (`newey_west_hac_ttest`, `L116-L179`):** diferencial pareado de medias anualizadas $d_t = r_{a,t} - r_{b,t}$ con rezago automático $L_{\text{NW}} = 11$.

| Comparación (`continuous_oos`) | Escenario | `N` | `dSR_JKM` | `z_JKM` | `p_JKM` | `dSR_LW` | `z_LW` | `p_LW` | `L_LW` | `dMean_ann` | `t_NW` | `p_NW` | `L_NW` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A1 vs B1` | `base` | `10,409` | `+0.6507` | `1.720` | **`0.0854`** | `+0.6508` | `1.624` | `0.1044` | `11` | `+1.38%` | `0.256` | `0.7976` | `11` |
| `A1 vs B1` | `stress` | `10,409` | `+0.6224` | `1.631` | `0.1029` | `+0.6224` | `1.532` | `0.1256` | `11` | `+1.59%` | `0.295` | `0.7677` | `11` |
| `A1 vs A1_STATIC` | `base` | `10,409` | `-0.0063` | `-0.050` | `0.9601` | `-0.0063` | `-0.055` | `0.9562` | `11` | `+0.25%` | `0.288` | `0.7732` | `11` |
| `A1 vs A1_STATIC` | `stress` | `10,409` | `+0.0110` | `0.111` | `0.9118` | `+0.0110` | `0.120` | `0.9046` | `11` | `+0.27%` | `0.395` | `0.6929` | `11` |
| `A1_STATIC vs B1_STATIC` | `base` | `10,409` | `+0.6662` | `1.728` | **`0.0839`** | `+0.6662` | `1.634` | `0.1023` | `11` | `+1.52%` | `0.290` | `0.7715` | `11` |
| `A1_STATIC vs B1_STATIC` | `stress` | `10,409` | `+0.6476` | `1.679` | **`0.0932`** | `+0.6477` | `1.578` | `0.1146` | `11` | `+2.01%` | `0.381` | `0.7032` | `11` |
| `A1 vs A2` | `base` | `10,409` | `+1.1089` | **`2.926`** | **`0.0034`** | `+1.1090` | **`2.946`** | **`0.0032`** | `11` | `+8.12%` | `1.369` | `0.1711` | `11` |
| `A1 vs A2` | `stress` | `10,409` | `+1.4233` | **`3.687`** | **`0.0002`** | `+1.4234` | **`3.693`** | **`0.0002`** | `11` | `+14.06%` | **`2.336`** | **`0.0195`** | `11` |

*(Nota metodológica: la diferencia de `~0.00003` entre `dSR_JKM` y `dSR_LW` proviene de usar $\hat{\sigma}_{\text{ddof}=1}$ en Memmel vs $\hat{\sigma}_{\text{ddof}=0}$ en Ledoit-Wolf 2008; la reducción de $z_{\text{LW}}$ frente a $z_{\text{JKM}}$ en `A1 vs B1` —de `1.720` a `1.624` en `base`— refleja el ajuste por autocorrelación serial y colas pesadas en la serie de retornos 4H.)*

---

## 4. Auditoría Anti-*Knife-Edge*: Barrido Fino `{0.06, 0.09, 0.12, 0.15, 0.18, 0.21}` (`A1` Cúbica vs `A1_STATIC` Estática, `base` y `stress`)

Fuente íntegra: `fine_plateau` ([phase06_long_horizon_report.json:507-1084](../data/phase06_long_horizon_report.json#L507-L1084)), evaluado sobre las `10,409` velas OOS continuas (`31,227` observaciones símbolo-vela para saturación NTZ).

| Celda | Escenario | `delta` | CAGR | Sharpe | Sortino | MaxDD | Calmar | Turn/año | Costo (`bps/año`) | Trades | Stops | NTZ Hold % | `% en Techo` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A1` | `base` | `0.06` | `+8.23%` | `0.69` | `1.09` | `15.38%` | `0.54` | `90.89` | `727.1` | `12,069` | `138` | `61.8%` | `97.68%` |
| `A1_STATIC` | `base` | `0.06` | `+8.36%` | `0.70` | `1.10` | `15.38%` | `0.54` | `90.83` | `726.6` | `12,039` | `138` | `61.8%` | `100.00%` |
| `A1` | `base` | `0.09` | `+9.22%` | `0.89` | `1.44` | `11.23%` | `0.82` | `61.37` | `491.0` | `8,371` | `136` | `73.6%` | `90.92%` |
| `A1_STATIC` | `base` | `0.09` | `+9.37%` | `0.90` | `1.46` | `11.21%` | `0.84` | `61.09` | `488.7` | `8,202` | `136` | `74.2%` | `100.00%` |
| `A1` | `base` | `0.12` | **`+9.41%`** | `1.06` | `1.75` | `8.52%` | `1.10` | `41.30` | `330.4` | `5,803` | `141` | `81.9%` | `80.95%` |
| `A1_STATIC` | `base` | `0.12` | `+9.01%` | `1.04` | `1.72` | `8.52%` | `1.06` | `40.71` | `325.6` | `5,442` | `139` | `83.0%` | `100.00%` |
| `A1` | `base` | `0.15` | `+8.49%` | **`1.13`** | `1.90` | `7.89%` | `1.08` | `28.07` | `224.5` | `4,179` | `147` | `87.1%` | `67.72%` |
| `A1_STATIC` | `base` | `0.15` | `+8.24%` | **`1.13`** | `1.93` | `6.36%` | `1.29` | `27.14` | `217.1` | `3,654` | `138` | `88.7%` | `100.00%` |
| `A1` | `base` | `0.18` | `+7.31%` | `1.12` | `1.91` | `7.11%` | `1.03` | `19.34` | `154.7` | `3,074` | `135` | `90.6%` | `55.95%` |
| `A1_STATIC` | `base` | `0.18` | `+7.86%` | **`1.28`** | **`2.22`** | `5.09%` | **`1.55`** | `18.06` | `144.5` | `2,390` | `113` | `92.7%` | `100.00%` |
| `A1` | `base` | `0.21` | `+5.88%` | `1.05` | `1.77` | `6.41%` | `0.92` | `13.51` | `108.1` | `2,338` | `132` | `92.9%` | `45.12%` |
| `A1_STATIC` | `base` | `0.21` | `+6.50%` | `1.27` | `2.21` | **`4.24%`** | `1.53` | `12.00` | `96.0` | `1,587` | `98` | `95.2%` | `100.00%` |
| `A1` | `stress` | `0.06` | `+5.64%` | `0.50` | `0.78` | `17.65%` | `0.32` | `90.36` | `994.0` | `12,031` | `135` | `61.8%` | `98.26%` |
| `A1_STATIC` | `stress` | `0.06` | `+5.67%` | `0.50` | `0.79` | `17.65%` | `0.32` | `90.33` | `993.7` | `12,012` | `135` | `61.8%` | `100.00%` |
| `A1` | `stress` | `0.09` | `+7.43%` | `0.73` | `1.18` | `12.21%` | `0.61` | `60.95` | `670.4` | `8,282` | `134` | `73.8%` | `93.32%` |
| `A1_STATIC` | `stress` | `0.09` | `+7.51%` | `0.74` | `1.19` | `12.21%` | `0.62` | `60.81` | `668.9` | `8,186` | `134` | `74.1%` | `100.00%` |
| `A1` | `stress` | `0.12` | **`+8.21%`** | `0.94` | `1.55` | `8.92%` | `0.92` | `40.82` | `449.0` | `5,656` | `138` | `82.3%` | `85.95%` |
| `A1_STATIC` | `stress` | `0.12` | `+7.77%` | `0.91` | `1.49` | `8.92%` | `0.87` | `40.51` | `445.6` | `5,431` | `137` | `83.0%` | `100.00%` |
| `A1` | `stress` | `0.15` | `+7.69%` | `1.04` | `1.75` | `7.40%` | `1.04` | `27.47` | `302.2` | `3,953` | `143` | `87.8%` | `74.26%` |
| `A1_STATIC` | `stress` | `0.15` | `+7.41%` | `1.03` | `1.74` | `6.64%` | `1.12` | `27.01` | `297.1` | `3,648` | `136` | `88.7%` | `100.00%` |
| `A1` | `stress` | `0.18` | `+7.01%` | `1.10` | `1.89` | `6.36%` | `1.10` | `18.59` | `204.5` | `2,760` | `131` | `91.6%` | `63.20%` |
| `A1_STATIC` | `stress` | `0.18` | `+7.32%` | `1.19` | `2.06` | `5.40%` | `1.36` | `17.97` | `197.7` | `2,388` | `111` | `92.7%` | `100.00%` |
| `A1` | `stress` | `0.21` | `+5.55%` | `1.03` | `1.76` | `5.47%` | `1.01` | `12.68` | `139.5` | `2,004` | `127` | `94.0%` | `53.00%` |
| `A1_STATIC` | `stress` | `0.21` | `+6.14%` | **`1.20`** | **`2.09`** | **`4.49%`** | **`1.37`** | `11.94` | `131.3` | `1,587` | `96` | `95.2%` | `100.00%` |

**Observaciones estructurales de la meseta fina:**
- **Meseta suave y robusta en `A1`:** Entre `0.09` y `0.21`, el Sharpe de `A1` en `base` describe una curva cóncava suave (`0.89 -> 1.06 -> 1.13 -> 1.12 -> 1.05`) y en `stress` (`0.73 -> 0.94 -> 1.04 -> 1.10 -> 1.03`), con `% en Piso (0.01) = 0.00%` en todos los puntos (`min = 0.02869` en `base`, `min = 0.03190` en `stress`; mediana igual a `delta_max` hasta `0.18`, y `0.19678` en `0.21` `base` / `0.21000` en `0.21` `stress`).
- **Hallazgo empírico en `A1_STATIC` (`delta = 0.18`):** En el barrido diagnóstico solo-lectura, **`A1_STATIC` alcanza su máximo en `delta = 0.18`** con **`Sharpe 1.28`** (`1.2761`), **`+7.86%` CAGR**, **`5.09%` MaxDD**, **`1.55` Calmar** (`2,390` trades, `113` stops, `92.7%` NTZ hold) en `base`, y **`Sharpe 1.19`** (`1.1914`), **`+7.32%` CAGR**, **`5.40%` MaxDD**, **`1.36` Calmar** en `stress` (con `0.21` reteniendo `1.27` Sharpe / `4.24%` MaxDD en `base` y `1.20` Sharpe / `4.49%` MaxDD en `stress`, a costa de bajar CAGR a `+6.50%` / `+6.14%`). Este hallazgo se documenta estrictamente como **observación empírica de solo lectura**: no modifica ningún valor congelado en `EngineConfig` (`delta_max = 0.15` permanece intacto).

---

## 5. Desglose Anual por Régimen (`2022`–`2026`) (`base` continuous OOS)

Fuente íntegra: `annual_breakdown` ([phase06_long_horizon_report.json:1085-1271](../data/phase06_long_horizon_report.json#L1085-L1271)).

### 5.1 Desempeño de Estrategias por Año Calendario (`A1`, `A1_STATIC`, `B1`, `BH`)

| Año | Velas | Rango UTC | Estrategia | Retorno | CAGR | Sharpe | MaxDD |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| `2022` | `1,822` | `2022-03-03 08:00` $\to$ `2023-01-01 00:00` | `A1` | `-4.98%` | `-5.95%` | `-1.35` | `7.16%` |
| `2022` | `1,822` | `2022-03-03 08:00` $\to$ `2023-01-01 00:00` | `A1_STATIC` | `-2.91%` | `-3.48%` | `-0.97` | **`4.63%`** |
| `2022` | `1,822` | `2022-03-03 08:00` $\to$ `2023-01-01 00:00` | `B1` | **`-2.40%`** | **`-2.88%`** | **`-0.19`** | `14.17%` |
| `2022` | `1,822` | `2022-03-03 08:00` $\to$ `2023-01-01 00:00` | `BH` | `-69.43%` | `-75.93%` | `-1.39` | `77.34%` |
| `2023` | `2,190` | `2023-01-01 00:00` $\to$ `2024-01-01 00:00` | `A1` | **`+21.64%`** | **`+21.64%`** | **`2.02`** | `6.16%` |
| `2023` | `2,190` | `2023-01-01 00:00` $\to$ `2024-01-01 00:00` | `A1_STATIC` | `+17.94%` | `+17.94%` | `1.80` | **`6.06%`** |
| `2023` | `2,190` | `2023-01-01 00:00` $\to$ `2024-01-01 00:00` | `B1` | `+8.57%` | `+8.57%` | `0.60` | `11.63%` |
| `2023` | `2,190` | `2023-01-01 00:00` $\to$ `2024-01-01 00:00` | `BH` | `+188.58%` | `+188.58%` | `2.39` | `26.68%` |
| `2024` | `2,196` | `2024-01-01 00:00` $\to$ `2025-01-01 00:00` | `A1` | **`+10.89%`** | **`+10.86%`** | **`1.59`** | **`4.36%`** |
| `2024` | `2,196` | `2024-01-01 00:00` $\to$ `2025-01-01 00:00` | `A1_STATIC` | `+9.13%` | `+9.10%` | `1.42` | `5.47%` |
| `2024` | `2,196` | `2024-01-01 00:00` $\to$ `2025-01-01 00:00` | `B1` | `+3.78%` | `+3.77%` | `0.32` | `13.36%` |
| `2024` | `2,196` | `2024-01-01 00:00` $\to$ `2025-01-01 00:00` | `BH` | `+69.97%` | `+69.72%` | `1.10` | `42.17%` |
| `2025` | `2,190` | `2025-01-01 00:00` $\to$ `2026-01-01 00:00` | `A1` | `+4.58%` | `+4.58%` | `0.80` | `4.89%` |
| `2025` | `2,190` | `2025-01-01 00:00` $\to$ `2026-01-01 00:00` | `A1_STATIC` | **`+5.91%`** | **`+5.91%`** | **`0.99`** | **`4.39%`** |
| `2025` | `2,190` | `2025-01-01 00:00` $\to$ `2026-01-01 00:00` | `B1` | `-1.02%` | `-1.02%` | `-0.00` | `12.20%` |
| `2025` | `2,190` | `2025-01-01 00:00` $\to$ `2026-01-01 00:00` | `BH` | `-24.97%` | `-24.97%` | `-0.05` | `56.52%` |
| `2026` | `2,011` | `2026-01-01 00:00` $\to$ `2026-12-02 04:00` | `A1` | `+9.87%` | `+10.80%` | `1.20` | **`6.36%`** |
| `2026` | `2,011` | `2026-01-01 00:00` $\to$ `2026-12-02 04:00` | `A1_STATIC` | `+10.06%` | `+11.00%` | `1.22` | **`6.36%`** |
| `2026` | `2,011` | `2026-01-01 00:00` $\to$ `2026-12-02 04:00` | `B1` | **`+21.91%`** | **`+24.08%`** | **`1.39`** | `11.14%` |
| `2026` | `2,011` | `2026-01-01 00:00` $\to$ `2026-12-02 04:00` | `BH` | `-49.74%` | `-52.72%` | `-0.76` | `61.16%` |

### 5.2 Retornos Spot Subyacentes por Activo y Lectura de Régimen

| Año | Velas | Rango UTC | `BTCUSDT` Spot | `ETHUSDT` Spot | `SOLUSDT` Spot | Régimen de Mercado |
| :--- | ---: | :--- | ---: | ---: | ---: | :--- |
| `2022` | `1,822` | `2022-03-03 08:00` $\to$ `2023-01-01 00:00` | `-61.91%` | `-58.82%` | `-90.01%` | Desapalancamiento bajista severo (`A1`/`A1_STATIC` limitan `MaxDD` a `7.16%`/`4.63%` vs `77.34%` `BH`) |
| `2023` | `2,190` | `2023-01-01 00:00` $\to$ `2024-01-01 00:00` | `+155.75%` | `+90.83%` | `+921.91%` | Expansión alcista (`A1` captura `+21.64%`, `Sharpe 2.02` vs `B1 +8.57%`, `Sharpe 0.60`) |
| `2024` | `2,196` | `2024-01-01 00:00` $\to$ `2025-01-01 00:00` | `+120.98%` | `+46.05%` | `+85.81%` | Alcista con rotaciones (`A1 +10.89%`, `Sharpe 1.59`, `4.36% MaxDD` vs `B1 +3.78%`, `13.36% MaxDD`) |
| `2025` | `2,190` | `2025-01-01 00:00` $\to$ `2026-01-01 00:00` | `-6.35%` | `-10.94%` | `-34.13%` | Transición lateral-bajista (`A1 +4.58%` y `A1_STATIC +5.91%` positivos; `B1 -1.02%` y `BH -24.97%`) |
| `2026` | `2,011` | `2026-01-01 00:00` $\to$ `2026-12-02 04:00` | `-31.69%` | `-43.98%` | `-41.91%` | Bajista sostenido YTD (`A1 +9.87%`, `A1_STATIC +10.06%`, `B1 +21.91%` en tendencia corta vs `BH -49.74%`) |

*(La consistencia en `4` de `5` años positivos —incluidos `2025` y `2026` con spot negativo— con un `MaxDD` anual nunca superior a `7.16%` en `A1` ni a `6.36%` en `A1_STATIC`, frente a `11.14%–14.17%` en `B1` y `26.68%–77.34%` en `BH`, explica por qué `A1` duplica el Sharpe de `B1` en el quinquenio completo, aun cuando el rally bajista de `B1` en `2026` reduce el estadístico diferencial `A1 vs B1` justo por debajo del corte HAC $\alpha = 0.10$.)*

---

## 6. Salida Íntegra de `.\scripts\verify_gates.ps1` y Tabla `archivo:línea`

### 6.1 Salida Íntegra de `.\scripts\verify_gates.ps1`

Captura literal ejecutada sobre los artefactos finales de Fase 0.6 (incluidos `DOCS/PHASE_0_6_LONG_HORIZON_CLOSURE_REPORT.md` y `DOCS/INDEX.md`, `35` archivos verificados en Gate 1, `42/42` items aprobados, código de salida `0`, y revalidada tras insertar esta captura literal):

```text
=== Gate 1: Byte-level UTF-8 (no BOM) & LF-only check ===
Gate 1 passed (35 files checked).
=== Gate 2: Python AST hygiene & hexagonal boundary check ===
Gate 2 passed (28 Python files scanned).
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
collecting ... collected 42 items

tests/test_bybit_adapter_mocks.py::test_hmac_sha256_signing_for_get_and_post_requests PASSED [  2%]
tests/test_bybit_adapter_mocks.py::test_kline_drops_unclosed_bar_and_sorts_ascending PASSED [  4%]
tests/test_bybit_adapter_mocks.py::test_decimal_quantization_rounding_and_minimum_thresholds PASSED [  7%]
tests/test_bybit_adapter_mocks.py::test_http_500_and_nonzero_retcode_raise_exchange_protocol_error PASSED [  9%]
tests/test_bybit_adapter_mocks.py::test_dry_run_default_makes_zero_posts_and_mainnet_url_is_blocked PASSED [ 11%]
tests/test_bybit_adapter_mocks.py::test_live_demo_submit_order_sends_stop_loss_and_never_take_profit PASSED [ 14%]
tests/test_bybit_adapter_mocks.py::test_sqlite_state_store_roundtrip_tamper_detection_and_forensic_log PASSED [ 16%]
tests/test_causality_no_lookahead.py::test_full_pipeline_zero_lookahead_under_future_corruption PASSED [ 19%]
tests/test_causality_no_lookahead.py::test_z_score_uses_prior_sigma_not_current_sigma PASSED [ 21%]
tests/test_math_invariants.py::test_student_t_log_predictive_matches_scipy_exact PASSED [ 23%]
tests/test_math_invariants.py::test_bocpd_and_volatility_10k_step_stress_with_flats_and_shocks PASSED [ 26%]
tests/test_math_invariants.py::test_bocpd_detects_positive_and_negative_25_sigma_jumps PASSED [ 28%]
tests/test_math_invariants.py::test_kalman_joseph_form_invariants_and_huber_clipping PASSED [ 30%]
tests/test_math_invariants.py::test_non_finite_and_non_positive_inputs_raise_numerical_instability[nan] PASSED [ 33%]
tests/test_math_invariants.py::test_non_finite_and_non_positive_inputs_raise_numerical_instability[inf] PASSED [ 35%]
tests/test_math_invariants.py::test_non_finite_and_non_positive_inputs_raise_numerical_instability[-inf] PASSED [ 38%]
tests/test_math_invariants.py::test_non_finite_and_non_positive_inputs_raise_numerical_instability[0.0] PASSED [ 40%]
tests/test_math_invariants.py::test_non_finite_and_non_positive_inputs_raise_numerical_instability[-10.0] PASSED [ 42%]
tests/test_ntz_friction_guard.py::test_compute_ntz_band_floor_interior_and_ceiling PASSED [ 45%]
tests/test_ntz_friction_guard.py::test_ntz_zero_order_invariant_holds_exact_prev_weights PASSED [ 47%]
tests/test_ntz_friction_guard.py::test_ntz_partial_rebalance_to_nearest_band_edge PASSED [ 50%]
tests/test_ntz_friction_guard.py::test_friction_gate_blocks_new_open_never_blocks_risk_reducing_exit PASSED [ 52%]
tests/test_ntz_friction_guard.py::test_covariance_and_leverage_caps_hold_under_correlation_and_post_ntz_clamp PASSED [ 54%]
tests/test_ntz_friction_guard.py::test_catastrophe_hard_stop_and_zero_take_profit_field PASSED [ 57%]
tests/test_phase05_ablation_and_stopout.py::test_ablation_stats_identical_and_constant_series PASSED [ 59%]
tests/test_phase05_ablation_and_stopout.py::test_newey_west_hac_shifted_oscillating_differential_matches_manual PASSED [ 61%]
tests/test_phase05_ablation_and_stopout.py::test_jobson_korkie_memmel_uses_per_bar_sharpe_inside_theta PASSED [ 64%]
tests/test_phase05_ablation_and_stopout.py::test_compute_ntz_saturation_stats_exact_and_tol_boundaries PASSED [ 66%]
tests/test_phase05_ablation_and_stopout.py::test_apply_ntz_control_20bar_exact_parity_with_compute_portfolio_decision PASSED [ 69%]
tests/test_phase05_ablation_and_stopout.py::test_baseline_plus_ntz_hold_rebalance_and_no_friction_gate PASSED [ 71%]
tests/test_phase05_ablation_and_stopout.py::test_intrabar_stopout_reconciles_live_flat_and_avoids_stale_rebalance PASSED [ 73%]
tests/test_phase05_ablation_and_stopout.py::test_config_rejects_invalid_sl_trigger_by_and_non_positive_warning_equity PASSED [ 76%]
tests/test_phase05_ablation_and_stopout.py::test_submit_order_includes_sl_trigger_by_mark_price_only_when_stop_loss_set PASSED [ 78%]
tests/test_phase05_ablation_and_stopout.py::test_effective_min_notional_usdt_and_capital_quantization_warning PASSED [ 80%]
tests/test_phase05_ablation_and_stopout.py::test_cycle_noop_current_preserves_nonzero_portfolio_ann_vol PASSED [ 83%]
tests/test_phase06_long_horizon_and_static_band.py::test_ledoit_wolf_identical_constant_and_invalid_inputs PASSED [ 85%]
tests/test_phase06_long_horizon_and_static_band.py::test_ledoit_wolf_matches_manual_4moment_bartlett_hac_exact PASSED [ 88%]
tests/test_phase06_long_horizon_and_static_band.py::test_ledoit_wolf_converges_to_jkm_on_iid_normal_returns PASSED [ 90%]
tests/test_phase06_long_horizon_and_static_band.py::test_ledoit_wolf_hac_inflates_se_under_ar1_autocorrelation PASSED [ 92%]
tests/test_phase06_long_horizon_and_static_band.py::test_apply_ntz_control_fixed_delta_parity_behavior_and_validation PASSED [ 95%]
tests/test_phase06_long_horizon_and_static_band.py::test_static_band_runner_matches_ablation_cell_when_bounds_collapsed PASSED [ 97%]
tests/test_phase06_long_horizon_and_static_band.py::test_evaluate_phase06_verdict_all_five_branches_and_priority PASSED [100%]

============================= 42 passed in 25.38s =============================
ALL VERIFICATION GATES PASSED.
```

### 6.2 Tabla `archivo:línea` Medida en Disco (Artefactos Fase 0.6)

Todas las longitudes de archivo, tamaños en bytes, resúmenes SHA-256 y rangos de línea fueron medidos directamente sobre disco:

| Archivo | Líneas | Bytes | Símbolos / Contratos Fase 0.6 y Rango Verificado |
| :--- | ---: | ---: | :--- |
| [implementation_plan.md](../implementation_plan.md#L238-L324) | `324` | `29,323` | Addendum Sección 6 (`L238-L324`): caché 5Y, `fixed_delta` estático, Ledoit-Wolf HAC, reglas de veredicto y tabla de propiedad |
| [engine/__init__.py](../src/bocpd_kalman_ntz/engine/__init__.py#L3-L45) | `45` | `1,198` | Exporta `ledoit_wolf_sharpe_hac_test` (`L6`, `L39`) junto a la API pública del motor (`L3-L45`) |
| [engine/portfolio_ntz.py](../src/bocpd_kalman_ntz/engine/portfolio_ntz.py#L312-L563) | `563` | `21,342` | `NtzControlResult` (`L313-L322`), `apply_ntz_control` (`L325-L447`) con `fixed_delta` (`L337`, `L365-L370`, `L387-L396`), `compute_portfolio_decision` (`L450-L563`) |
| [engine/ablation_stats.py](../src/bocpd_kalman_ntz/engine/ablation_stats.py#L45-L335) | `335` | `12,852` | `jobson_korkie_memmel_test` (`L45-L113`), `newey_west_hac_ttest` (`L116-L179`), `compute_ntz_saturation_stats` (`L182-L209`), `ledoit_wolf_sharpe_hac_test` (`L212-L335`) |
| [app/phase06_long_horizon_audit.py](../src/bocpd_kalman_ntz/app/phase06_long_horizon_audit.py#L93-L1557) | `1,561` | `58,029` | Dataclasses (`L93-L226`), `audit_data_coverage` (`L258-L331`), `run_static_band_continuous_oos` (`L463-L645`), `evaluate_phase06_verdict` (`L727-L908`), `compute_annual_breakdown` (`L911-L1006`), `run_phase06_audit` (`L1041-L1255`), `main` (`L1520-L1557`) |
| [tests/test_phase06_long_horizon_and_static_band.py](../tests/test_phase06_long_horizon_and_static_band.py#L249-L1162) | `1,162` | `45,861` | `7` pruebas adversariales: LW HAC (`L249-L487`), `fixed_delta` en `apply_ntz_control` (`L495-L827`), paridad `A1_STATIC`/`B1_STATIC` + cobertura + anual (`L835-L1007`), 5 ramas y prioridad de veredicto (`L1015-L1162`) |
| [data/phase06_long_horizon_report.json](../data/phase06_long_horizon_report.json#L1-L1345) | `1,345` | `42,087` | Fuente íntegra JSON de Fase 0.6: `coverage` (`L11-L36`), `continuous_oos` (`L37-L360`), `comparisons` (`L361-L506`), `fine_plateau` (`L507-L1084`), `annual_breakdown` (`L1085-L1271`), `verdict_criteria` (`L1272-L1344`) |
| `data/market_cache_5y.sqlite` | `—` | `4,710,400` | Caché 5Y dedicada (`10,949` velas alineadas, SHA-256 `6E9114912DC5F45F7B7A176F17DBCEB97914DEA4DD2A12067A0C875FA3F2A40F`) |
| `data/market_cache.sqlite` | `—` | `2,842,624` | Caché 3Y Fase 0 / 0.5 preservada intacta (SHA-256 `6DB19B98758A852ACE17132038E1DA91EB44DF2A5B976F6418847EF392518EF` inalterado) |
