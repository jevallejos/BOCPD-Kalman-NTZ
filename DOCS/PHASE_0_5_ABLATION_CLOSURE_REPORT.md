# BOCPD-Kalman-NTZ — Reporte Forense de Cierre Fase 0.5 (Ablación 2×2, OOS Continuo y Blindaje Stop-Out)

**Versión del Motor:** `0.1.0`  
**Rama:** `feat/phase0.5-ablation-stopout`  
**Universo Objetivo:** Perpetuos Lineales Bybit (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`), horizonte `240` (4H)  
**Ventana OOS Continua:** `2024-03-02 04:00 UTC` (`1709352000000` ms, barra `540`) a `2026-12-02 00:00 UTC` (`1796169600000` ms, barra `6568`) — `6,029` velas 4H (`~2.753` años)  
**Ventana OOS Purgada (7 Folds):** `2024-03-09 04:00 UTC` a `2026-12-02 00:00 UTC` (`5,735` velas OOS en `7` folds tras `540` velas de calentamiento y purga de `42` velas/fold)  
**Fecha de Auditoría:** `2026-12-02`  
**Veredicto Frío Fase 0.5:** **`HOLD_INVESTIGATE`** (computado algorítmicamente en [phase05_ablation.py](../src/bocpd_kalman_ntz/app/phase05_ablation.py#L903-L963) sobre [phase05_ablation_report.json](../data/phase05_ablation_report.json#L2911-L2938))

---

## 1. Veredicto Frío H1 / H2 / H3 / H4 (Sin Adornos)

### 1.1 Veredicto Algorítmico Precomprometido: `HOLD_INVESTIGATE`

Las reglas frías de decisión congeladas en [implementation_plan.md:221-224](../implementation_plan.md#L221-L224) e implementadas en `evaluate_cold_verdict_details` ([phase05_ablation.py:903-963](../src/bocpd_kalman_ntz/app/phase05_ablation.py#L903-L963)) emiten **`HOLD_INVESTIGATE`**. El resumen booleano de criterios observado en `verdict_criteria` ([phase05_ablation_report.json:2911-2938](../data/phase05_ablation_report.json#L2911-L2938)) es:

| Regla / Criterio Precomprometido | Umbral Congelado | Valor Observado (`continuous_oos`) | Estado |
| :--- | :--- | :--- | :---: |
| `promote_sharpe_base_margin` | $\text{SR}_{A1,\text{base}} > \text{SR}_{B1,\text{base}} + 0.20$ | `1.1322 > 0.3665 + 0.20` (`+0.7657`) | `true` |
| `promote_sharpe_stress_margin` | $\text{SR}_{A1,\text{stress}} > \text{SR}_{B1,\text{stress}} + 0.20$ | `1.0516 > 0.2831 + 0.20` (`+0.7684`) | `true` |
| `promote_calmar_base` | $\text{Calmar}_{A1,\text{base}} > \text{Calmar}_{B1,\text{base}}$ | `1.2787 > 0.2350` | `true` |
| `promote_sharpe_stress_min` | $\text{SR}_{A1,\text{stress}} > 0.50$ | `1.0516 > 0.50` | `true` |
| `promote_cagr_stress_pos` | $\text{CAGR}_{A1,\text{stress}} > 0.0$ | `+7.54% > 0.0%` | `true` |
| `promote_jkm_sig` | $z_{\text{JKM}} > 0 \land p_{\text{JKM}} < 0.10$ | `z_JKM = 1.544`, `p_JKM = 0.1226` | **`false`** |
| `promote_nw_sig` | $t_{\text{NW}} > 0 \land p_{\text{NW}} < 0.10$ | `t_NW = 0.371`, `p_NW = 0.7104` | **`false`** |
| `simplify_sharpe_base_parity` | $\text{SR}_{B1,\text{base}} \ge \text{SR}_{A1,\text{base}} - 0.10$ | `0.3665 < 1.0322` | `false` |
| `simplify_sharpe_stress_parity` | $\text{SR}_{B1,\text{stress}} \ge \text{SR}_{A1,\text{stress}} - 0.10$ | `0.2831 < 0.9516` | `false` |
| `simplify_sharpe_stress_min` | $\text{SR}_{B1,\text{stress}} > 0.50$ | `0.2831 <= 0.50` | `false` |
| `simplify_cagr_stress_pos` | $\text{CAGR}_{B1,\text{stress}} > 0.0$ | `+3.16% > 0.0%` | `true` |

### 1.2 Evaluación Rigurosa por Hipótesis (H1–H4)

1. **H1 — Supervivencia en OOS Continuo sin huecos (`540..6568`, `6,029` velas):**
   - `A1` (`BOCPD-Kalman + NTZ + HardStop`) sobrevive con claridad en OOS continuo sin liquidaciones artificiales entre folds (`liquidate_fold_end=False`): en escenario `base` (`8.0 bps/lado`) obtiene **`+8.14%` CAGR**, **`1.13` Sharpe** (`1.1322`), **`1.86` Sortino**, **`6.36%` MaxDD** y **`1.28` Calmar** (`+24.03%` retorno acumulado). Bajo escenario `stress` (`+3 bps/lado` = `11.0 bps/lado`) retiene **`+7.54%` CAGR**, **`1.05` Sharpe** (`1.0516`), **`1.72` Sortino**, **`6.64%` MaxDD** y **`1.14` Calmar**.
   - Comparado con el OOS purgado de 7 folds (`5,735` velas, `liquidate_fold_end=True`), `A1` cede `+9.24%` $\to$ `+8.14%` en CAGR y `1.27` $\to$ `1.13` en Sharpe (con MaxDD casi idéntico: `6.31%` $\to$ `6.36%`). Esto confirma que el purgado de 7 folds **no infló artificialmente la viabilidad** de `A1`, aunque los cortes con cierre en cero sí amortiguaron ligeramente los arrastres inter-fold (`+1.10` pp de CAGR / `+0.14` de Sharpe). En contraste, `B1` (`Baseline + NTZ + HardStop`) se deteriora de forma mucho más pronunciada en OOS continuo (`+7.71%` $\to$ `+4.48%` CAGR, `0.57` $\to$ `0.37` Sharpe, `14.74%` $\to$ `19.05%` MaxDD).

2. **H2 — `BOCPD+Kalman` vs `Baseline` bajo la misma zona cúbica NTZ (`A1 vs B1`):**
   - **Ventaja económica:** `A1` supera holgadamente a `B1` en OOS continuo tanto en `base` (`Sharpe 1.13 vs 0.37`, `CAGR +8.14% vs +4.48%`, `MaxDD 6.36% vs 19.05%`, `Calmar 1.28 vs 0.24`, `turnover 25.97x vs 42.36x/año`) como en `stress` (`Sharpe 1.05 vs 0.28`, `CAGR +7.54% vs +3.16%`, `MaxDD 6.64% vs 19.61%`, `Calmar 1.14 vs 0.16`).
   - **Insuficiencia estadística formal:** **NO** alcanza significancia estadística al umbral precomprometido $\alpha = 0.10$ con el tamaño muestral disponible ($\approx 2.753$ años, `N = 6,029` velas 4H):
     - En `continuous_oos` (`base`): `dSR_ann = +0.7657`, **`z_JKM = 1.544` (`p_JKM = 0.1226`)** y **`t_NW = 0.371` (`p_NW = 0.7104`, `lag = 9`)**.
     - En `continuous_oos` (`stress`): `dSR_ann = +0.7684`, **`z_JKM = 1.541` (`p_JKM = 0.1233`)** y **`t_NW = 0.479` (`p_NW = 0.6319`)**.
     - En `purged_7fold` (`N = 5,735`): `z_JKM = 1.382` (`p_JKM = 0.1670`), `t_NW = 0.075` (`p_NW = 0.9400`) en `base`; `z_JKM = 1.401` (`p_JKM = 0.1613`), `t_NW = 0.197` (`p_NW = 0.8437`) en `stress`.
   - **Dictamen H2:** Aunque `BOCPD+Kalman` exhibe una superioridad económica sustancial sobre `Baseline + NTZ` (reduciendo el `MaxDD` a un tercio, de `19.05%` a `6.36%`, con `dSR_ann = +0.7657`), con `N = 6,029` velas 4H la diferencia de Sharpe no supera $p < 0.10$ (`p_JKM = 0.1226`). Por ello, la regla fría prohíbe promover automáticamente a `PROMOTE_BOCPD_KALMAN_NTZ`. Simultáneamente, tampoco existe base alguna para simplificar a `Baseline + NTZ` (`SIMPLIFY_TO_BASELINE_NTZ`): `B1` cae por debajo de `0.50` de Sharpe (`0.37` en base / `0.28` en estrés) y sufre `19.05%`–`19.61%` de `MaxDD`.

3. **H3 — Contribución causal de la NTZ cúbica (`A1 vs A2` y `B1 vs B2`):**
   - El verdadero motor de supervivencia **estadísticamente significativo** del sistema es la **Zona de No-Negociación Cúbica (NTZ)**:
     - En **`A1 vs A2`** (`continuous_oos`, `base`): `dSR_ann = +1.4987`, **`z_JKM = 3.094` (`p_JKM = 0.0020`)**, `dMean_ann = +14.13%`, **`t_NW = 1.832` (`p_NW = 0.0670`)**.
     - En **`A1 vs A2`** (`continuous_oos`, `stress`): `dSR_ann = +1.8253`, **`z_JKM = 3.727` (`p_JKM = 0.0002`)**, `dMean_ann = +20.35%`, **`t_NW = 2.606` (`p_NW = 0.0092`)**.
     - Sin NTZ, `A2` colapsa en OOS continuo `base` a **`-7.15%` CAGR** (`-0.37` Sharpe, `27.68%` MaxDD, **`225.40x` turnover/año**, `1,803.2 bps/año` en costos, **`18,148` trades**), y en `stress` a **`-13.23%` CAGR** (`-0.77` Sharpe, `36.47%` MaxDD, `2,479.4 bps/año`).
     - En **`B1 vs B2`** (`continuous_oos`), la NTZ también rescata al modelo tendencial: pasa de `-1.14%` CAGR (`0.05` Sharpe, `133.50x` turnover, `16,775` trades) a `+4.48%` CAGR (`0.37` Sharpe, `42.36x` turnover, `3,795` trades) en `base` (`z_JKM = 1.102`, `p_JKM = 0.2703`, `t_NW = 0.651`, `p_NW = 0.5148`), y de `-5.03%` a `+3.16%` CAGR en `stress` (`z_JKM = 1.440`, `p_JKM = 0.1500`).

4. **H4 — Saturación de `delta_max = 0.15` y sensibilidad diagnóstica `{0.15, 0.25, 0.40}`:**
   - Bajo `delta_max = 0.15`, el semiancho cúbico $\delta_{i,t}$ alcanza el techo el **`71.97%`** (`72.0%`) del tiempo en `A1` (`BTCUSDT: 95.99%`, `ETHUSDT: 70.76%`, `SOLUSDT: 49.18%`) y el **`74.98%`** (`75.0%`) en `B1` (`BTCUSDT: 91.39%`, `ETHUSDT: 74.90%`, `SOLUSDT: 58.65%`).
   - Sin embargo, el experimento de sensibilidad solo-lectura en `delta_max in {0.15, 0.25, 0.40}` demuestra un hallazgo estructural decisivo: **relajar `delta_max` a `0.25` o `0.40` destruye el rendimiento** en ambos motores:
     - `A1`: cae de `Sharpe 1.13` (`+8.14%` CAGR) en `0.15` a **`Sharpe 0.29`** (`+1.10%` CAGR) en `0.25` y **`Sharpe 0.31`** (`+0.78%` CAGR) en `0.40`.
     - `B1`: cae de `Sharpe 0.37` (`+4.48%` CAGR) en `0.15` a **`Sharpe 0.33`** (`+2.95%` CAGR) en `0.25` y **`Sharpe -0.34`** (`-2.89%` CAGR) en `0.40`.
   - En consecuencia, `delta_max = 0.15` no es un recorte arbitrario sino un **límite estructural indispensable**: sin este techo, las bandas cúbicas se expanden (`mediana = 0.19673` en `A1` y `0.21341` en `B1`, con `BTCUSDT` excediendo `0.30`) y congelan el portafolio (`95.5%`–`97.7%` de retención `HOLD_NTZ`, turnover de `25.97x` $\to$ `7.48x` $\to$ `2.15x/año`).

---

## 2. Matriz de Ablación 2×2 Completa + Significancia Estadística

Fuente íntegra: [phase05_ablation_report.json](../data/phase05_ablation_report.json) (`6,569` velas alineadas, `540` velas de calentamiento, `42` velas de purga en modo walk-forward, `8.0 bps/lado` base vs `11.0 bps/lado` estrés).

### 2.1 Purged 7-Fold OOS (`5,735` velas, `liquidate_fold_end=True`)

Ventana agregada de los 7 folds: `2024-03-09 04:00 UTC` (`1709956800000`) $\to$ `2026-12-02 00:00 UTC` (`1796169600000`).

| Celda | Descripción | Costo (`c_eff`) | Retorno | CAGR | Sharpe | Sortino | MaxDD | Calmar | Turn/año | Costo (`bps/año`) | Net Funding | Trades | Hard Stops | NTZ Hold % | Friction Blocked |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A1` | `BOCPD-Kalman + NTZ + HardStop` | `base` (`8.0`) | `+26.03%` | **`+9.24%`** | **`1.27`** | **`2.12`** | **`6.31%`** | **`1.46`** | `26.19` | `209.5` | `-0.62%` | `2,185` | `59` | `87.6%` | `0` |
| `A2` | `BOCPD-Kalman + No-NTZ + HardStop` | `base` (`8.0`) | `-14.49%` | `-5.80%` | `-0.28` | `-0.44` | `23.87%` | `-0.24` | `226.42` | `1,811.4` | `-1.65%` | `17,240` | `56` | `0.0%` | `0` |
| `B1` | `Baseline + NTZ + HardStop` | `base` (`8.0`) | `+21.47%` | `+7.71%` | `0.57` | `0.85` | `14.74%` | `0.52` | `43.18` | `345.5` | `-1.44%` | `3,589` | `77` | `79.6%` | `0` |
| `B2` | `Baseline + No-NTZ + HardStop` | `base` (`8.0`) | `-0.04%` | `-0.02%` | `0.11` | `0.16` | `22.05%` | `-0.00` | `135.02` | `1,080.2` | `-2.46%` | `15,995` | `58` | `0.0%` | `0` |
| `B0` | `Baseline + No-NTZ + No-HardStop` | `base` (`8.0`) | `-0.69%` | `-0.26%` | `0.10` | `0.14` | `22.14%` | `-0.01` | `131.97` | `1,055.7` | `-2.46%` | `15,958` | `0` | `0.0%` | `0` |
| `BH` | `Buy & Hold Equal-Weight` | `base` (`8.0`) | `-50.62%` | `-23.62%` | `-0.16` | `-0.22` | `65.60%` | `-0.36` | `5.41` | `43.3` | `-14.63%` | `21` | `0` | `0.0%` | `0` |
| `A1` | `BOCPD-Kalman + NTZ + HardStop` | `stress` (`11.0`) | `+24.24%` | **`+8.64%`** | **`1.19`** | **`1.98`** | **`6.62%`** | **`1.31`** | `25.90` | `284.9` | `-0.62%` | `2,108` | `58` | `88.1%` | `0` |
| `A2` | `BOCPD-Kalman + No-NTZ + HardStop` | `stress` (`11.0`) | `-28.44%` | `-11.99%` | `-0.69` | `-1.07` | `32.74%` | `-0.37` | `226.42` | `2,490.6` | `-1.65%` | `17,240` | `56` | `0.0%` | `0` |
| `B1` | `Baseline + NTZ + HardStop` | `stress` (`11.0`) | `+17.14%` | `+6.23%` | `0.48` | `0.72` | `15.54%` | `0.40` | `42.77` | `470.5` | `-1.40%` | `3,452` | `76` | `80.4%` | `0` |
| `B2` | `Baseline + No-NTZ + HardStop` | `stress` (`11.0`) | `-10.12%` | `-3.99%` | `-0.08` | `-0.12` | `25.79%` | `-0.15` | `135.02` | `1,485.2` | `-2.46%` | `15,995` | `58` | `0.0%` | `0` |
| `B0` | `Baseline + No-NTZ + No-HardStop` | `stress` (`11.0`) | `-10.48%` | `-4.14%` | `-0.09` | `-0.13` | `25.89%` | `-0.16` | `131.97` | `1,451.6` | `-2.46%` | `15,958` | `0` | `0.0%` | `0` |
| `BH` | `Buy & Hold Equal-Weight` | `stress` (`11.0`) | `-50.82%` | `-23.74%` | `-0.16` | `-0.22` | `65.65%` | `-0.36` | `5.41` | `59.5` | `-14.63%` | `21` | `0` | `0.0%` | `0` |

### 2.2 Continuous OOS (`540 -> 6568`, `6,029` velas, `liquidate_fold_end=False`)

Rango UTC exacto medido en [phase05_ablation_report.json:1924-1925](../data/phase05_ablation_report.json#L1924-L1925): **`2024-03-02 04:00 UTC`** (`start_time_ms = 1709352000000`) $\to$ **`2026-12-02 00:00 UTC`** (`end_time_ms = 1796169600000`), `6,029` velas 4H continuas sin cierres ni purgas inter-fold.

| Celda | Descripción | Costo (`c_eff`) | Retorno | CAGR | Sharpe | Sortino | MaxDD | Calmar | Turn/año | Costo (`bps/año`) | Net Funding | Trades | Hard Stops | NTZ Hold % | Friction Blocked |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A1` | `BOCPD-Kalman + NTZ + HardStop` | `base` (`8.0`) | `+24.03%` | **`+8.14%`** | **`1.13`** | **`1.86`** | **`6.36%`** | **`1.28`** | `25.97` | `207.7` | `-0.69%` | `2,288` | `67` | `87.7%` | `0` |
| `A2` | `BOCPD-Kalman + No-NTZ + HardStop` | `base` (`8.0`) | `-18.48%` | `-7.15%` | `-0.37` | `-0.57` | `27.68%` | `-0.26` | `225.40` | `1,803.2` | `-1.91%` | `18,148` | `61` | `0.0%` | `0` |
| `B1` | `Baseline + NTZ + HardStop` | `base` (`8.0`) | `+12.82%` | `+4.48%` | `0.37` | `0.54` | `19.05%` | `0.24` | `42.36` | `338.9` | `-1.51%` | `3,795` | `83` | `79.5%` | `0` |
| `B2` | `Baseline + No-NTZ + HardStop` | `base` (`8.0`) | `-3.11%` | `-1.14%` | `0.05` | `0.08` | `22.93%` | `-0.05` | `133.50` | `1,068.0` | `-2.80%` | `16,775` | `64` | `0.0%` | `0` |
| `B0` | `Baseline + No-NTZ + No-HardStop` | `base` (`8.0`) | `-5.48%` | `-2.03%` | `0.02` | `0.02` | `23.80%` | `-0.09` | `130.12` | `1,040.9` | `-2.82%` | `16,733` | `0` | `0.0%` | `0` |
| `BH` | `Buy & Hold Equal-Weight` | `base` (`8.0`) | `-52.45%` | `-23.67%` | `-0.07` | `-0.10` | `72.13%` | `-0.33` | `0.36` | `2.9` | `-17.38%` | `3` | `0` | `0.0%` | `0` |
| `A1` | `BOCPD-Kalman + NTZ + HardStop` | `stress` (`11.0`) | `+22.17%` | **`+7.54%`** | **`1.05`** | **`1.72`** | **`6.64%`** | **`1.14`** | `25.68` | `282.5` | `-0.68%` | `2,211` | `66` | `88.1%` | `0` |
| `A2` | `BOCPD-Kalman + No-NTZ + HardStop` | `stress` (`11.0`) | `-32.34%` | `-13.23%` | `-0.77` | `-1.19` | `36.47%` | `-0.36` | `225.40` | `2,479.4` | `-1.91%` | `18,148` | `61` | `0.0%` | `0` |
| `B1` | `Baseline + NTZ + HardStop` | `stress` (`11.0`) | `+8.95%` | `+3.16%` | `0.28` | `0.42` | `19.61%` | `0.16` | `41.93` | `461.2` | `-1.47%` | `3,651` | `82` | `80.3%` | `0` |
| `B2` | `Baseline + No-NTZ + HardStop` | `stress` (`11.0`) | `-13.25%` | `-5.03%` | `-0.13` | `-0.19` | `29.08%` | `-0.17` | `133.50` | `1,468.5` | `-2.80%` | `16,775` | `64` | `0.0%` | `0` |
| `B0` | `Baseline + No-NTZ + No-HardStop` | `stress` (`11.0`) | `-15.13%` | `-5.78%` | `-0.16` | `-0.24` | `29.77%` | `-0.19` | `130.12` | `1,431.3` | `-2.82%` | `16,733` | `0` | `0.0%` | `0` |
| `BH` | `Buy & Hold Equal-Weight` | `stress` (`11.0`) | `-52.47%` | `-23.68%` | `-0.07` | `-0.10` | `72.13%` | `-0.33` | `0.36` | `4.0` | `-17.38%` | `3` | `0` | `0.0%` | `0` |

### 2.3 Significancia Estadística Formal (Jobson-Korkie-Memmel y Newey-West HAC)

Implementación auditada en [ablation_stats.py:45-179](../src/bocpd_kalman_ntz/engine/ablation_stats.py#L45-L179):
- **Jobson-Korkie-Memmel (`jobson_korkie_memmel_test`):** emplea estrictamente los ratios de Sharpe **por vela** ($\text{SR}_a = \bar{r}_a / s_a$, $\text{SR}_b = \bar{r}_b / s_b$) dentro de la varianza asintótica $\hat{\theta} = \frac{1}{T}\left[2(1 - \rho) + \frac{1}{2}(\text{SR}_a^2 + \text{SR}_b^2 - 2\,\text{SR}_a\,\text{SR}_b\,\rho^2)\right]$ de Memmel (2003), reportando $\Delta \text{SR}_{\text{ann}} = (\text{SR}_a - \text{SR}_b)\sqrt{2190}$ y $p_{\text{JKM}} = 2\,\Phi(-|z_{\text{JKM}}|)$.
- **Newey-West HAC (`newey_west_hac_ttest`):** evalúa el diferencial pareado $d_t = r_{a,t} - r_{b,t}$ con rezago automático $\text{lag} = \lfloor 4 (T/100)^{2/9} \rfloor = 9$ y ponderación kernel de Bartlett $w_k = 1 - k / (\text{lag} + 1)$.

| Comparación | Modo | Escenario | `N` | `dSR_ann` | `z_JKM` | `p_JKM` | `dMean_ann` | `t_NW` | `p_NW` | `Lag NW` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A1 vs B1` | `continuous_oos` | `base` | `6,029` | `+0.7657` | `1.544` | `0.1226` | `+2.57%` | `0.371` | `0.7104` | `9` |
| `A1 vs B1` | `continuous_oos` | `stress` | `6,029` | `+0.7684` | `1.541` | `0.1233` | `+3.30%` | `0.479` | `0.6319` | `9` |
| `A1 vs B1` | `purged_7fold` | `base` | `5,735` | `+0.7012` | `1.382` | `0.1670` | `+0.53%` | `0.075` | `0.9400` | `9` |
| `A1 vs B1` | `purged_7fold` | `stress` | `5,735` | `+0.7125` | `1.401` | `0.1613` | `+1.39%` | `0.197` | `0.8437` | `9` |
| `A1 vs A2` | `continuous_oos` | `base` | `6,029` | `+1.4987` | **`3.094`** | **`0.0020`** | `+14.13%` | `1.832` | **`0.0670`** | `9` |
| `A1 vs A2` | `continuous_oos` | `stress` | `6,029` | `+1.8253` | **`3.727`** | **`0.0002`** | `+20.35%` | **`2.606`** | **`0.0092`** | `9` |
| `B1 vs B2` | `continuous_oos` | `base` | `6,029` | `+0.3118` | `1.102` | `0.2703` | `+4.32%` | `0.651` | `0.5148` | `9` |
| `B1 vs B2` | `continuous_oos` | `stress` | `6,029` | `+0.4135` | `1.440` | `0.1500` | `+7.05%` | `1.043` | `0.2970` | `9` |

---

## 3. Auditoría de Saturación NTZ (`delta_max`) y Sensibilidad Solo-Lectura

### 3.1 Distribución y Saturación NTZ con `delta_max = 0.15` (`continuous_oos`, `base`)

Sobre `6,029` velas OOS (`18,087` observaciones totales símbolo-vela; `6,029` observaciones por activo) calculadas mediante `compute_ntz_saturation_stats` ([ablation_stats.py:182-209](../src/bocpd_kalman_ntz/engine/ablation_stats.py#L182-L209)):

| Celda | Ámbito | Obs | Mín | Mediana | Media | Máx | `% en Piso (0.01)` | `% en Techo (0.15)` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A1` | **Global (3 activos)** | `18,087` | `0.04823` | `0.15000` | `0.14089` | `0.15000` | `0.00%` | **`71.97%`** |
| `A1` | `BTCUSDT` | `6,029` | `0.09864` | `0.15000` | `0.14916` | `0.15000` | `0.00%` | **`95.99%`** |
| `A1` | `ETHUSDT` | `6,029` | `0.06622` | `0.15000` | `0.14207` | `0.15000` | `0.00%` | `70.76%` |
| `A1` | `SOLUSDT` | `6,029` | `0.04823` | `0.14887` | `0.13145` | `0.15000` | `0.00%` | `49.18%` |
| `B1` | **Global (3 activos)** | `18,087` | `0.04069` | `0.15000` | `0.13963` | `0.15000` | `0.00%` | **`74.98%`** |
| `B1` | `BTCUSDT` | `6,029` | `0.06296` | `0.15000` | `0.14735` | `0.15000` | `0.00%` | **`91.39%`** |
| `B1` | `ETHUSDT` | `6,029` | `0.04069` | `0.15000` | `0.14128` | `0.15000` | `0.00%` | `74.90%` |
| `B1` | `SOLUSDT` | `6,029` | `0.04658` | `0.15000` | `0.13027` | `0.15000` | `0.00%` | `58.65%` |

### 3.2 Barrido Diagnóstico Solo-Lectura `delta_max in {0.15, 0.25, 0.40}` (`continuous_oos`, `base`)

| Celda | `delta_max` | CAGR | Sharpe | Sortino | MaxDD | Calmar | Turn/año | Costo (`bps/año`) | Trades | Stops | NTZ Hold % | Mediana $\delta$ | Media $\delta$ | `% en Techo` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A1` | **`0.15`** | **`+8.14%`** | **`1.13`** | **`1.86`** | `6.36%` | **`1.28`** | `25.97` | `207.7` | `2,288` | `67` | `87.7%` | `0.15000` | `0.14089` | `71.97%` |
| `A1` | `0.25` | `+1.10%` | `0.29` | `0.46` | `6.47%` | `0.17` | `7.48` | `59.8` | `878` | `59` | `95.5%` | `0.19673` | `0.19047` | `31.70%` |
| `A1` | `0.40` | `+0.78%` | `0.31` | `0.45` | `3.17%` | `0.25` | `2.15` | `17.2` | `462` | `48` | `97.7%` | `0.19673` | `0.21800` | `8.77%` |
| `B1` | `0.15` | `+4.48%` | `0.37` | `0.54` | `19.05%` | `0.24` | `42.36` | `338.9` | `3,795` | `83` | `79.5%` | `0.15000` | `0.13963` | `74.98%` |
| `B1` | `0.25` | `+2.95%` | `0.33` | `0.48` | `16.41%` | `0.18` | `23.28` | `186.3` | `3,113` | `81` | `83.2%` | `0.21341` | `0.19522` | `39.04%` |
| `B1` | `0.40` | `-2.89%` | `-0.34` | `-0.47` | `18.95%` | `-0.15` | `12.90` | `103.2` | `2,852` | `83` | `84.7%` | `0.21341` | `0.23266` | `14.46%` |

Desglose por activo en `delta_max = 0.40`:
- **`A1`:** `BTCUSDT` mediana `0.30358`, media `0.29580`, techo `23.64%`; `ETHUSDT` mediana `0.18368`, techo `1.03%`; `SOLUSDT` mediana `0.14887`, techo `1.64%`.
- **`B1`:** `BTCUSDT` mediana `0.31692`, media `0.29813`, techo `31.45%`; `ETHUSDT` mediana `0.20826`, techo `8.43%`; `SOLUSDT` mediana `0.16851`, techo `3.50%`.

Con un semiancho cercano a `0.30` en `BTCUSDT`, casi cualquier cambio de peso objetivo respecto al límite individual `max_asset_weight = 0.50` queda absorbido por `HOLD_NTZ`, paralizando la captura de tendencia sin eliminar la exposición residual a paradas de catástrofe (`48`–`59` stops en `A1`, `81`–`83` stops en `B1`). El techo congelado `delta_max = 0.15` se mantiene inalterado.

---

## 4. Evidencia de Blindaje de Ejecución & Microestructura

### 4.1 Reconciliación Explícita de Stop-Out Intravela (`app/runner.py`)

En producción o Bybit Demo, un stop de catástrofe puede liquidar una posición abierta entre cierres 4H mientras el snapshot SQLite sigue registrando el peso del cierre anterior. Si el motor pasara `snapshot.current_weights` a `compute_portfolio_decision`, la NTZ podría emitir `HOLD_NTZ` sobre un peso ya inexistente o calcular una orden errónea.

Blindaje implementado en [runner.py:406-447,493-505](../src/bocpd_kalman_ntz/app/runner.py#L406-L447):
1. Cuando `can_reconcile` es verdadero (`confirm_demo_orders=True` o credenciales válidas), `run_single_cycle` lee `positions = execution_client.get_positions(symbols)` (`/v5/position/list`) y calcula `live_weights[sym] = (_signed_position_qty(positions.get(sym)) * Decimal(str(latest_closes[sym]))) / equity`.
2. Si `snapshot is not None`, verifica por cada símbolo si `abs(snapshot_w) > config.flat_weight_eps` y se cumple alguna condición de divergencia (`abs(live_w) <= config.flat_weight_eps`, `snapshot_w * live_w < 0.0`, o `abs(live_w - snapshot_w) > max(0.05, 0.50 * abs(snapshot_w))`). Ante detección positiva emite en el ledger JSONL:
   `{"event": "INTRABAR_STOPOUT_DETECTED", "symbol": sym, "snapshot_weight": snapshot_w, "live_weight": live_w, "close_time_ms": latest_close_time_ms}`.
3. Asigna estrictamente `prev_weights_for_decision = live_weights` ([runner.py:447](../src/bocpd_kalman_ntz/app/runner.py#L447)) y lo pasa a `compute_portfolio_decision` ([runner.py:501](../src/bocpd_kalman_ntz/app/runner.py#L501)).

**Evidencia de prueba adversarial:** `test_intrabar_stopout_reconciles_live_flat_and_avoids_stale_rebalance` ([test_phase05_ablation_and_stopout.py:781-863](../tests/test_phase05_ablation_and_stopout.py#L781-L863)) siembra un snapshot con `BTCUSDT = +0.30` frente a `/v5/position/list = []` (`live_weight = 0.0`) y una barra con `0 < target_weights["BTCUSDT"] <= ntz_deltas["BTCUSDT"]`; verifica que se registra exactamente 1 evento `INTRABAR_STOPOUT_DETECTED`, `decision.prev_weights["BTCUSDT"] == 0.0`, `decision.final_weights["BTCUSDT"] == 0.0`, `HOLD_NTZ`, `0` POSTs en `/v5/order/create` y snapshot persistido actualizado a `0.0`.

### 4.2 Disparo Explícito `slTriggerBy="MarkPrice"` (`domain/config.py`, `infra/bybit_v5_client.py`)

- `EngineConfig.sl_trigger_by: str = "MarkPrice"` ([config.py:95](../src/bocpd_kalman_ntz/domain/config.py#L95)) está validado en `__post_init__` dentro de `{"MarkPrice", "LastPrice", "IndexPrice"}` ([config.py:8,209-213](../src/bocpd_kalman_ntz/domain/config.py#L209-L213)), lanzando `RiskGateViolationError` ante valores inválidos.
- `BybitV5Client.submit_order` ([bybit_v5_client.py:847-851,871-873](../src/bocpd_kalman_ntz/infra/bybit_v5_client.py#L871-L873)) incluye `"slTriggerBy": self._config.sl_trigger_by` exclusivamente cuando `intent.stop_loss_price is not None` (tanto en el payload vivo POST a `/v5/order/create` como en `raw_response` en modo `dry_run=True`), manteniendo cero claves de take-profit.
- Verificado en `test_config_rejects_invalid_sl_trigger_by_and_non_positive_warning_equity` y `test_submit_order_includes_sl_trigger_by_mark_price_only_when_stop_loss_set` ([test_phase05_ablation_and_stopout.py:871-933](../tests/test_phase05_ablation_and_stopout.py#L871-L933)).

### 4.3 Cuantización Real, `effective_min_notional_usdt` y Capital Mínimo Bybit Demo

Las especificaciones reales de contrato almacenadas en `data/market_cache.sqlite` muestran `minNotionalValue = 5` USDT para los tres activos, pero `qtyStep = 0.001` en `BTCUSDT` (`tickSize = 0.10`), `qtyStep = 0.01` en `ETHUSDT` (`tickSize = 0.01`) y `qtyStep = 0.1` en `SOLUSDT` (`tickSize = 0.010`).

La función `effective_min_notional_usdt(spec, price)` ([bybit_v5_client.py:87-112](../src/bocpd_kalman_ntz/infra/bybit_v5_client.py#L87-L112)) calcula en aritmética `Decimal` exacta:

$$
\text{effective\_min\_notional\_usdt} = \max\!\left(\text{minNotionalValue},\; \text{qtyStep} \times P\right)
$$

Para `BTCUSDT` a `$60,000` USDT con `qtyStep = 0.001`:

$$
\max\left(5,\; 0.001 \times 60{,}000\right) = \mathbf{\$60.000\text{ USDT}} \quad (\mathbf{12\times}\text{ mayor que los }\$5.0\text{ USDT nominales})
$$

Un rebalanceo mínimo de peso `1%` (`delta_min = 0.01`) sobre un equity de `$10,000` equivale a `$100` USDT, por debajo del umbral de seguridad $2 \times \$60 = \$120$ USDT (`100 < 120`), introduciendo truncamiento severo en `ROUND_DOWN`. Por ello:
- `EngineConfig.min_demo_equity_warning_usdt: float = 25000.0` ([config.py:96,214-217](../src/bocpd_kalman_ntz/domain/config.py#L96)) fija el umbral de advertencia operativa.
- `runner.py` ([runner.py:467-491](../src/bocpd_kalman_ntz/app/runner.py#L467-L491)) registra el evento forense `CAPITAL_QUANTIZATION_WARNING` cuando `equity < 25000.0` o cuando `0.01 * equity < 2 * effective_min_notional_usdt(spec, close)` en cualquier símbolo.
- Verificado en `test_effective_min_notional_usdt_and_capital_quantization_warning` ([test_phase05_ablation_and_stopout.py:936-1021](../tests/test_phase05_ablation_and_stopout.py#L936-L1021)): `$10,000` con BTC a `$60k` dispara el warning (`one_pct = 100 < 120`); `$30,000` con BTC a `$60k` no lo dispara (`one_pct = 300 >= 120`); y `$26,000` con BTC a `$150k` (`eff_min = $150`, `one_pct = 260 < 300`) sí lo dispara. Se recomienda un capital mínimo en Bybit Demo **$\ge \$25{,}000\text{ USDT}$**.

### 4.4 Corrección de Telemetría `CYCLE_NOOP_CURRENT` (`portfolio_ann_vol`)

En Fase 0, `_build_idempotent_hold_decision` devolvía `portfolio_ann_vol = 0.0` cuando `runner.py` detectaba que la última vela ya había sido procesada. Ahora ([runner.py:218-243,331-339](../src/bocpd_kalman_ntz/app/runner.py#L218-L243)), calcula la covarianza anualizada real mediante `shrunk_annualized_covariance(snapshot.covariance_state, variances_fallback, config)` y evalúa $\sqrt{\max(0,\, \mathbf{w}_{\text{snap}}^\top \Sigma_{\text{ann}} \mathbf{w}_{\text{snap}})}$, preservando el valor exacto en `PortfolioDecision` y en el evento `CYCLE_NOOP_CURRENT`. Verificado en `test_cycle_noop_current_preserves_nonzero_portfolio_ann_vol` ([test_phase05_ablation_and_stopout.py:1029-1129](../tests/test_phase05_ablation_and_stopout.py#L1029-L1129)).

### 4.5 Kernel Reutilizable NTZ (`apply_ntz_control`)

`apply_ntz_control` y `NtzControlResult` ([portfolio_ntz.py:312-436](../src/bocpd_kalman_ntz/engine/portfolio_ntz.py#L312-L436)) encapsulan la lógica de banda cúbica, rebalanceo parcial al borde, gate de fricción `3x` opcional (`mu_net_by_symbol is not None` en `A1`, `None` en `B1` sin inventar drift), clamp post-NTZ y stop de catástrofe. `compute_portfolio_decision` delega directamente en `apply_ntz_control` ([portfolio_ntz.py:526-538](../src/bocpd_kalman_ntz/engine/portfolio_ntz.py#L526-L538)) con paridad bit-a-bit verificada en 24 velas multirrégimen ([test_phase05_ablation_and_stopout.py:511-643](../tests/test_phase05_ablation_and_stopout.py#L511-L643)).

---

## 5. Salida Íntegra de `.\scripts\verify_gates.ps1` y Tabla `archivo:línea`

### 5.1 Salida Íntegra de `.\scripts\verify_gates.ps1`

Captura literal ejecutada sobre el código final de Fase 0.5 (`35/35` items aprobados, código de salida `0`; ejecutada inmediatamente antes de crear `DOCS/PHASE_0_5_ABLATION_CLOSURE_REPORT.md`, por lo que Gate 1 pasa de `31` a `32` archivos verificados al añadir este informe y se revalida en el gate final de cierre):

```text
=== Gate 1: Byte-level UTF-8 (no BOM) & LF-only check ===
Gate 1 passed (31 files checked).
=== Gate 2: Python AST hygiene & hexagonal boundary check ===
Gate 2 passed (26 Python files scanned).
=== Gate 3: ruff check . ===
All checks passed!
=== Gate 4: mypy --strict src ===
Success: no issues found in 21 source files
=== Gate 5: pytest -v ===
============================= test session starts =============================
platform win32 -- Python 3.12.10, pytest-9.2.0, pluggy-1.7.0 -- D:\Desarrollo\BOCPD-Kalman-NTZ\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: D:\Desarrollo\BOCPD-Kalman-NTZ
configfile: pyproject.toml
testpaths: tests
plugins: anyio-4.16.0
collecting ... collected 35 items

tests/test_bybit_adapter_mocks.py::test_hmac_sha256_signing_for_get_and_post_requests PASSED [  2%]
tests/test_bybit_adapter_mocks.py::test_kline_drops_unclosed_bar_and_sorts_ascending PASSED [  5%]
tests/test_bybit_adapter_mocks.py::test_decimal_quantization_rounding_and_minimum_thresholds PASSED [  8%]
tests/test_bybit_adapter_mocks.py::test_http_500_and_nonzero_retcode_raise_exchange_protocol_error PASSED [ 11%]
tests/test_bybit_adapter_mocks.py::test_dry_run_default_makes_zero_posts_and_mainnet_url_is_blocked PASSED [ 14%]
tests/test_bybit_adapter_mocks.py::test_live_demo_submit_order_sends_stop_loss_and_never_take_profit PASSED [ 17%]
tests/test_bybit_adapter_mocks.py::test_sqlite_state_store_roundtrip_tamper_detection_and_forensic_log PASSED [ 20%]
tests/test_causality_no_lookahead.py::test_full_pipeline_zero_lookahead_under_future_corruption PASSED [ 22%]
tests/test_causality_no_lookahead.py::test_z_score_uses_prior_sigma_not_current_sigma PASSED [ 25%]
tests/test_math_invariants.py::test_student_t_log_predictive_matches_scipy_exact PASSED [ 28%]
tests/test_math_invariants.py::test_bocpd_and_volatility_10k_step_stress_with_flats_and_shocks PASSED [ 31%]
tests/test_math_invariants.py::test_bocpd_detects_positive_and_negative_25_sigma_jumps PASSED [ 34%]
tests/test_math_invariants.py::test_kalman_joseph_form_invariants_and_huber_clipping PASSED [ 37%]
tests/test_math_invariants.py::test_non_finite_and_non_positive_inputs_raise_numerical_instability[nan] PASSED [ 40%]
tests/test_math_invariants.py::test_non_finite_and_non_positive_inputs_raise_numerical_instability[inf] PASSED [ 42%]
tests/test_math_invariants.py::test_non_finite_and_non_positive_inputs_raise_numerical_instability[-inf] PASSED [ 45%]
tests/test_math_invariants.py::test_non_finite_and_non_positive_inputs_raise_numerical_instability[0.0] PASSED [ 48%]
tests/test_math_invariants.py::test_non_finite_and_non_positive_inputs_raise_numerical_instability[-10.0] PASSED [ 51%]
tests/test_ntz_friction_guard.py::test_compute_ntz_band_floor_interior_and_ceiling PASSED [ 54%]
tests/test_ntz_friction_guard.py::test_ntz_zero_order_invariant_holds_exact_prev_weights PASSED [ 57%]
tests/test_ntz_friction_guard.py::test_ntz_partial_rebalance_to_nearest_band_edge PASSED [ 60%]
tests/test_ntz_friction_guard.py::test_friction_gate_blocks_new_open_never_blocks_risk_reducing_exit PASSED [ 62%]
tests/test_ntz_friction_guard.py::test_covariance_and_leverage_caps_hold_under_correlation_and_post_ntz_clamp PASSED [ 65%]
tests/test_ntz_friction_guard.py::test_catastrophe_hard_stop_and_zero_take_profit_field PASSED [ 68%]
tests/test_phase05_ablation_and_stopout.py::test_ablation_stats_identical_and_constant_series PASSED [ 71%]
tests/test_phase05_ablation_and_stopout.py::test_newey_west_hac_shifted_oscillating_differential_matches_manual PASSED [ 74%]
tests/test_phase05_ablation_and_stopout.py::test_jobson_korkie_memmel_uses_per_bar_sharpe_inside_theta PASSED [ 77%]
tests/test_phase05_ablation_and_stopout.py::test_compute_ntz_saturation_stats_exact_and_tol_boundaries PASSED [ 80%]
tests/test_phase05_ablation_and_stopout.py::test_apply_ntz_control_20bar_exact_parity_with_compute_portfolio_decision PASSED [ 82%]
tests/test_phase05_ablation_and_stopout.py::test_baseline_plus_ntz_hold_rebalance_and_no_friction_gate PASSED [ 85%]
tests/test_phase05_ablation_and_stopout.py::test_intrabar_stopout_reconciles_live_flat_and_avoids_stale_rebalance PASSED [ 88%]
tests/test_phase05_ablation_and_stopout.py::test_config_rejects_invalid_sl_trigger_by_and_non_positive_warning_equity PASSED [ 91%]
tests/test_phase05_ablation_and_stopout.py::test_submit_order_includes_sl_trigger_by_mark_price_only_when_stop_loss_set PASSED [ 94%]
tests/test_phase05_ablation_and_stopout.py::test_effective_min_notional_usdt_and_capital_quantization_warning PASSED [ 97%]
tests/test_phase05_ablation_and_stopout.py::test_cycle_noop_current_preserves_nonzero_portfolio_ann_vol PASSED [100%]

============================= 35 passed in 23.51s =============================
ALL VERIFICATION GATES PASSED.
```

### 5.2 Tabla `archivo:línea` Medida en Disco (Artefactos Fase 0.5)

Todas las longitudes de archivo, tamaños en bytes y rangos de línea fueron verificados directamente sobre disco:

| Archivo | Líneas | Bytes | Símbolos / Contratos Fase 0.5 y Rango Verificado |
| :--- | ---: | ---: | :--- |
| [implementation_plan.md](../implementation_plan.md#L154-L234) | `234` | `21,614` | Addendum Sección 5 (`L154-L234`): contratos Fase 0.5, reglas de veredicto frío y tabla de propiedad |
| [domain/config.py](../src/bocpd_kalman_ntz/domain/config.py#L95-L96) | `247` | `10,546` | `_VALID_SL_TRIGGER_BY` (`L8`), `sl_trigger_by` (`L95`), `min_demo_equity_warning_usdt` (`L96`), validación (`L209-L217`) |
| [engine/__init__.py](../src/bocpd_kalman_ntz/engine/__init__.py#L3-L43) | `43` | `1,130` | Exporta `NtzControlResult`, `apply_ntz_control`, `jobson_korkie_memmel_test`, `newey_west_hac_ttest`, `compute_ntz_saturation_stats` (`L3-L43`) |
| [engine/ablation_stats.py](../src/bocpd_kalman_ntz/engine/ablation_stats.py#L45-L209) | `209` | `8,067` | `jobson_korkie_memmel_test` (`L45-L113`), `newey_west_hac_ttest` (`L116-L179`), `compute_ntz_saturation_stats` (`L182-L209`) |
| [engine/portfolio_ntz.py](../src/bocpd_kalman_ntz/engine/portfolio_ntz.py#L312-L552) | `552` | `20,909` | `NtzControlResult` (`L312-L322`), `apply_ntz_control` (`L325-L436`), `compute_portfolio_decision` (`L439-L552`) |
| [infra/__init__.py](../src/bocpd_kalman_ntz/infra/__init__.py#L5-L17) | `17` | `413` | Exporta `effective_min_notional_usdt` (`L5`, `L14`) |
| [infra/bybit_v5_client.py](../src/bocpd_kalman_ntz/infra/bybit_v5_client.py#L87-L112) | `896` | `34,021` | `effective_min_notional_usdt` (`L87-L112`), `submit_order` con `slTriggerBy` (`L799-L896`) |
| [app/runner.py](../src/bocpd_kalman_ntz/app/runner.py#L173-L505) | `680` | `24,465` | `_build_idempotent_hold_decision` (`L173-L243`), `CYCLE_NOOP_CURRENT` (`L331-L339`), `INTRABAR_STOPOUT_DETECTED` y `live_weights` (`L406-L447`), `CAPITAL_QUANTIZATION_WARNING` (`L467-L491`) |
| [app/phase05_ablation.py](../src/bocpd_kalman_ntz/app/phase05_ablation.py#L206-L1414) | `1,418` | `51,340` | `precompute_ablation_inputs` (`L276-L411`), `run_ablation_cell` (`L475-L786`), `evaluate_cold_verdict_details` (`L903-L963`), `run_phase05_ablation` (`L966-L1192`), `main` (`L1379-L1414`) |
| [tests/test_phase05_ablation_and_stopout.py](../tests/test_phase05_ablation_and_stopout.py#L333-L1129) | `1,129` | `44,143` | `11` pruebas adversariales de estadística, paridad NTZ, stop-out intravela, `slTriggerBy`, `effective_min_notional_usdt` y telemetría `CYCLE_NOOP_CURRENT` (`L333-L1129`) |
