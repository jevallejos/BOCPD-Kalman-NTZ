# BOCPD-Kalman-NTZ — Project Documentation Hub

**Status:** Phase 1.4 5-Year OOS Small-Capital (`$250`/`$500`/`$1,000`) & Floor-`$5` Altcoin Universes Audit **COMPLETED** (`48/48` alt-universe cells `NO_GO`, `U0_MAJORS` `GO_SMALL_CAP` with `DCA100` at `$250`–`$1,000` & `DCA50` at `$1,000`, `CONDITIONAL_MICROSTRUCTURE_ONLY` without DCA; `79/79` tests passing across `10` suites, `5/5` gates exit `0`); Phase 0.6 Cold Algorithmic Verdict remains **`HOLD_INVESTIGATE`** across 5Y (`dry_run=True` default)  
**Target Environment:** Python `>= 3.12` | Bybit V5 Linear Perpetuals (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `240` / 4H)  
**Primary Execution Guard:** Strict `dry_run=True` by default; live Demo order transmission requires explicit `--confirm-demo-orders` and is hardcoded to `https://api-demo.bybit.com`.

---

## 1. Core Architecture & Verification Documents

| Document | Purpose |
| :--- | :--- |
| [PHASE_1_4_SMALL_CAP_ALT_UNIVERSES_REPORT.md](./PHASE_1_4_SMALL_CAP_ALT_UNIVERSES_REPORT.md) | Forensic Phase 1.4 report: 5-year (`10,410` OOS bars, `0` gaps) audit across `$250`/`$500`/`$1,000` (`+$2,000` ref), `NODCA`/`DCA50`/`DCA100`, `base`/`alt_stress` (`2.5x` slippage) on `U0..U4`, `9/9` live Bybit Linear specs (`N_min`, `alpha_i`, `rho_i`), Ledoit-Wolf HAC with Holm-Bonferroni (`M=5`), annual `$500` breakdown, `NO_GO` falsification of floor-`$5` alt universes vs `U0_MAJORS` `GO_SMALL_CAP` (`DCA100`), and `79/79` gates capture. |
| [artifacts/phase14_small_cap_alts_results.json](./artifacts/phase14_small_cap_alts_results.json) | Compact aggregated JSON metrics artifact produced by [run_phase14_small_cap_alts.py](../scripts/run_phase14_small_cap_alts.py) across `data/market_cache_5y_alts.sqlite`. |
| [PHASE_1_3_DISCRETE_2000_AUDIT_REPORT.md](./PHASE_1_3_DISCRETE_2000_AUDIT_REPORT.md) | Forensic Phase 1.3 report: 5-year (`10,409` OOS bars) discrete small-capital (`$2,000` + `$100/mo`) audit with verified Bybit linear lot specs (`0.001 BTC` / `0.01 ETH` / `0.1 SOL` / `$5` min notional), NAV-share TWR + XIRR separation, 6-scenario matrix (`S0`–`S3`, `B1`, `B2`), `$500`–`$6,000` sweep, annual breakdown, `GO_3PAIRS` verdict, and `73/73` gates capture. |
| [artifacts/phase13_discrete_2000_results.json](./artifacts/phase13_discrete_2000_results.json) | Compact aggregated JSON metrics artifact produced by [run_phase13_discrete_2000.py](../scripts/run_phase13_discrete_2000.py) across the 5-year cache. |
| [PHASE_1_2_QUANTIZE_AND_RETRY_REPORT.md](./PHASE_1_2_QUANTIZE_AND_RETRY_REPORT.md) | Forensic Phase 1.2 report: `08:00 UTC` `retCode=10006` autopsy, mathematical proof of `tickSize="0.10"` / non-power-of-10 bug in `quantize_decimal`, exact step-multiple implementation, bounded GET-only exponential backoff (`10006` / `429` / `5xx` / `TransportError` with per-attempt HMAC re-signing and 0 POST retries), verified `archivo:línea` table, and `67/67` gates output. |
| [PHASE_1_1_TRADING_STOP_SYNC_REPORT.md](./PHASE_1_1_TRADING_STOP_SYNC_REPORT.md) | Forensic Phase 1.1 report: diagnosis of live `08:00` / `12:00 UTC` `stopLoss` drift on open `ETHUSDT` short, `ExecutionPort.set_trading_stop` (`POST /v5/position/trading-stop`) contract, `25 bps` dead-band (`stop_sync_min_rel_diff = 0.0025`), missing-stop bypass, `retCode 34040` handling, `MarkPrice` geometry guard + emergency `reduceOnly` close, verified `archivo:línea` table, and `52/52` gates output. |
| [PHASE_0_6_LONG_HORIZON_CLOSURE_REPORT.md](./PHASE_0_6_LONG_HORIZON_CLOSURE_REPORT.md) | Forensic Phase 0.6 closure report: 5-year (`10,409` continuous OOS bars) cold algorithmic verdict (`HOLD_INVESTIGATE`), 0-gap data coverage & 3Y cache integrity proof, full 7-cell x 2-scenario (`A1`, `A1_STATIC`, `A2`, `B1`, `B1_STATIC`, `B0`, `BH`) matrix, JKM + Ledoit-Wolf (2008) HAC + Newey-West HAC significance tests, 24-point fine plateau sweep `{0.06..0.21}`, calendar-year breakdown (`2022`-`2026`), and `verify_gates.ps1` capture. |
| [PHASE_0_5_ABLATION_CLOSURE_REPORT.md](./PHASE_0_5_ABLATION_CLOSURE_REPORT.md) | Forensic Phase 0.5 closure report: cold H1–H4 verdict (`HOLD_INVESTIGATE`), full 2x2 factorial ablation (purged 7-fold & continuous OOS `6,029` bars), JKM & Newey-West HAC significance tests, NTZ `delta_max` saturation/sensitivity audit, intrabar stop-out & microstructure hardening proof, and `verify_gates.ps1` capture. |
| [PHASE_0_CLOSURE_REPORT.md](./PHASE_0_CLOSURE_REPORT.md) | Forensic Phase 0 closure report: mathematical & dimensional audit, causality proof, 4D compliance, deterministic numerical vectors, 7-fold Bybit 4H walk-forward evidence, dry-run smoke log, and Phase 1 Go/No-Go checklist. |
| [implementation_plan.md](../implementation_plan.md) | Frozen pre-flight architectural contract, hexagonal dependency rules, domain type/port specifications, disjoint module ownership, and Phase 0.5 / 0.6 / 1.1 / 1.2 / 1.3 / 1.4 contract addenda. |
| [pyproject.toml](../pyproject.toml) | Package metadata, runtime dependencies (`numpy`, `scipy`, `httpx`, `python-dotenv`), `pytest`, `ruff`, and `mypy --strict` configuration. |
| [verify_gates.ps1](../scripts/verify_gates.ps1) | Automated 5-gate verification suite (UTF-8/LF byte check, AST hygiene & hexagonal import check, `ruff check .`, `mypy --strict src`, `pytest -v`). |
| [.env.example](../.env.example) | Template environment configuration for Bybit Demo credentials, SQLite state database, and JSONL forensic ledger paths. |

---

## 2. Hexagonal Source Layout (`src/bocpd_kalman_ntz/`)

Dependencies point strictly inward: `app -> engine / infra -> math -> domain`.

| Layer | Module | Lines | Role |
| :--- | :--- | ---: | :--- |
| **Root** | [__init__.py](../src/bocpd_kalman_ntz/__init__.py) | 5 | Package version (`0.1.0`) export. |
| **Domain** | [domain/__init__.py](../src/bocpd_kalman_ntz/domain/__init__.py) | 63 | Public domain contract exports (including `TradingStopSyncResult`). |
| **Domain** | [domain/config.py](../src/bocpd_kalman_ntz/domain/config.py) | 256 | Frozen `EngineConfig` dataclass holding all physical, BOCPD, Kalman, NTZ, risk, cost, walk-forward, `sl_trigger_by`, `min_demo_equity_warning_usdt`, `stop_sync_min_rel_diff` (`0.0025`), and Bybit V5 constants with `__post_init__` domain validation. |
| **Domain** | [domain/errors.py](../src/bocpd_kalman_ntz/domain/errors.py) | 34 | Explicit 4-subclass exception hierarchy (`NumericalInstabilityError`, `ExchangeProtocolError`, `StateCorruptionError`, `RiskGateViolationError`). |
| **Domain** | [domain/ports.py](../src/bocpd_kalman_ntz/domain/ports.py) | 107 | Structural typing `Protocol` interfaces (`MarketDataPort`, `ExecutionPort` with `set_trading_stop`, `StateStorePort`). |
| **Domain** | [domain/types.py](../src/bocpd_kalman_ntz/domain/types.py) | 285 | Pure stdlib immutable state, market data, decision, `PositionSnapshot` (`stop_loss_price`, `leverage`, `position_idx`), `TradingStopSyncResult`, and order dataclasses (`OrderIntent` omits take-profit by design). |
| **Math** | [math/__init__.py](../src/bocpd_kalman_ntz/math/__init__.py) | 27 | Public mathematical kernel exports. |
| **Math** | [math/volatility.py](../src/bocpd_kalman_ntz/math/volatility.py) | 128 | Guarded `safe_log_return` and causal winsorized EWMA volatility (`z_t = r_t / sigma_{t-1}`). |
| **Math** | [math/bocpd.py](../src/bocpd_kalman_ntz/math/bocpd.py) | 253 | Conjugate Normal-Inverse-Gamma BOCPD in log space (`student_t_log_predictive`, `L_max=250` tail absorption, probability mass verification). |
| **Math** | [math/kalman_trend.py](../src/bocpd_kalman_ntz/math/kalman_trend.py) | 140 | BOCPD-coupled 2D local-trend Kalman filter with Huberized innovation clipping and Joseph-form covariance update. |
| **Engine** | [engine/__init__.py](../src/bocpd_kalman_ntz/engine/__init__.py) | 45 | Public portfolio, ablation/Ledoit-Wolf statistics, and benchmark engine exports. |
| **Engine** | [engine/ablation_stats.py](../src/bocpd_kalman_ntz/engine/ablation_stats.py) | 335 | Memmel (2003) Jobson-Korkie Sharpe equality test (`jobson_korkie_memmel_test`), Ledoit-Wolf (2008) 4-moment Bartlett HAC Sharpe test (`ledoit_wolf_sharpe_hac_test`), Newey-West HAC paired t-test (`newey_west_hac_ttest`), and NTZ saturation diagnostics (`compute_ntz_saturation_stats`). |
| **Engine** | [engine/portfolio_ntz.py](../src/bocpd_kalman_ntz/engine/portfolio_ntz.py) | 563 | Causal EWMA shrinkage covariance, joint risk-budget clamping, funding EWMA, reusable `apply_ntz_control` / `NtzControlResult` kernel with optional `fixed_delta` static-band control, `3x` friction gate, and catastrophe hard stops. |
| **Engine** | [engine/baseline_shadow.py](../src/bocpd_kalman_ntz/engine/baseline_shadow.py) | 140 | Strictly causal Baseline Shadow (`Donchian 20/10 + Dual-EMA 12/48`) sharing identical risk and covariance gates. |
| **Infra** | [infra/__init__.py](../src/bocpd_kalman_ntz/infra/__init__.py) | 17 | Public infrastructure adapter exports (including `effective_min_notional_usdt`). |
| **Infra** | [infra/bybit_v5_client.py](../src/bocpd_kalman_ntz/infra/bybit_v5_client.py) | 1142 | Bybit V5 HMAC-SHA256 signer (per-attempt re-signing on GET retries), closed-bar kline & funding pagination, exact step-multiple `quantize_decimal`, `effective_min_notional_usdt`, bounded GET-only exponential backoff (`max_get_retries=3`, `retry_base_delay_sec=1.0`, `10006`/`429`/`5xx`/`TransportError`, 0 POST retries), `slTriggerBy="MarkPrice"`, `set_trading_stop`, and demo-only execution adapter. |
| **Infra** | [infra/sqlite_store.py](../src/bocpd_kalman_ntz/infra/sqlite_store.py) | 497 | Atomic SQLite WAL snapshot persistence with SHA-256 tamper verification and `fsync`-flushed JSONL forensic ledger. |
| **App** | [app/__init__.py](../src/bocpd_kalman_ntz/app/__init__.py) | 3 | Application composition root package marker. |
| **App** | [app/backtest_walkforward.py](../src/bocpd_kalman_ntz/app/backtest_walkforward.py) | 1137 | Purged multi-fold walk-forward evaluator, SQLite market cache (`data/market_cache.sqlite`), and Phase 0 sensitivity/benchmark harness. |
| **App** | [app/phase05_ablation.py](../src/bocpd_kalman_ntz/app/phase05_ablation.py) | 1418 | Phase 0.5 2x2 factorial ablation (`A1/A2/B1/B2/B0/BH`) across purged 7-fold & continuous OOS, `delta_max` sensitivity, significance suite, and cold verdict evaluator. |
| **App** | [app/phase06_long_horizon_audit.py](../src/bocpd_kalman_ntz/app/phase06_long_horizon_audit.py) | 1561 | Phase 0.6 5-year multi-regime audit (`data/market_cache_5y.sqlite`), 0-gap data coverage audit, `A1_STATIC`/`B1_STATIC` controls, 24-point fine plateau sweep, JKM/Ledoit-Wolf HAC/Newey-West significance suite, calendar-year breakdown, and 5-branch cold verdict evaluator. |
| **App** | [app/discrete_capital_audit.py](../src/bocpd_kalman_ntz/app/discrete_capital_audit.py) | 1863 | Phase 1.3 5-year discrete small-capital & monthly DCA evaluator (`S0`–`S3`, `B1` `4.5%` RF, `B2` Spot DCA EW), NAV-share TWR, safeguarded Newton-Bisection XIRR, tick-quantized intrabar stops, optional `slippage_multiplier`, `mean_gross_leverage`, `$500`–`$6,000` capital sweep, annual breakdown, and deterministic Phase 1.3 verdict evaluator. |
| **App** | [app/small_cap_universe_audit.py](../src/bocpd_kalman_ntz/app/small_cap_universe_audit.py) | 1472 | Phase 1.4 multi-universe (`U0..U4`) small-capital (`$250/$500/$1,000/$2,000`) & altcoin audit: incremental isolated Bybit sync (`data/market_cache_5y_alts.sqlite`), live microstructure `N_min`/`alpha_i`/`rho_i`, zero-gap eligibility & deterministic fallback, `base`/`alt_stress` (`2.5x` slippage) matrix, Ledoit-Wolf HAC with Holm-Bonferroni (`M=5`), annual `$500` breakdown, and deterministic `GO_SMALL_CAP` / `CONDITIONAL_MICROSTRUCTURE_ONLY` / `NO_GO` evaluator. |
| **App** | [app/runner.py](../src/bocpd_kalman_ntz/app/runner.py) | 873 | Live/Demo 4H bar-close inference, intrabar stop-out live reconciliation (`INTRABAR_STOPOUT_DETECTED`), live `trading-stop` sync (`25 bps` dead-band, `TRADING_STOP_SYNCED`, `TRADING_STOP_GEOMETRY_BREACH` + emergency `reduceOnly` close), `CAPITAL_QUANTIZATION_WARNING`, real `CYCLE_NOOP_CURRENT` volatility telemetry, and persistent checkpoint runner. |

---

## 3. Adversarial Test Suites (`tests/`)

| Test Suite | Lines | Test Items | Verified Guarantees |
| :--- | ---: | ---: | :--- |
| [test_math_invariants.py](../tests/test_math_invariants.py) | 246 | 9 | Exact `scipy.stats.t.logpdf` parity, 10,000-step flat & shock stress stability, `p_cp > 0.5` on `+/-25 sigma` jumps, Joseph-form symmetry/PSD & Huber saturation, `NumericalInstabilityError` guards. |
| [test_causality_no_lookahead.py](../tests/test_causality_no_lookahead.py) | 287 | 2 | Bitwise prefix invariance across 200 bars under severe future price/funding corruption at cutoffs `(35, 95, 160)`, plus explicit `z_t == r_t / sigma_{t-1}` check. |
| [test_ntz_friction_guard.py](../tests/test_ntz_friction_guard.py) | 311 | 6 | Cubic NTZ floor/interior/ceiling exactness, `HOLD_NTZ` exact weight retention, partial rebalance to nearest band edge, `3x` friction gate blocking weak opens without blocking exits, post-NTZ `RISK_CLAMP`, catastrophe hard stops & zero `take_profit` field. |
| [test_bybit_adapter_mocks.py](../tests/test_bybit_adapter_mocks.py) | 487 | 7 | Independent HMAC-SHA256 verification (GET & POST), unclosed 4H bar rejection & ascending sort, `Decimal` quantization (`ROUND_DOWN`/`ROUND_UP` & min notional/qty), HTTP 500 & non-zero `retCode` errors, mainnet URL rejection, `dry_run=True` zero-POST guarantee, live `stopLoss` payload verification, and SQLite WAL SHA-256 tamper detection. |
| [test_phase05_ablation_and_stopout.py](../tests/test_phase05_ablation_and_stopout.py) | 1129 | 11 | JKM & Newey-West HAC manual parity, NTZ saturation bounds, 24-bar `apply_ntz_control` parity, `Baseline + NTZ` without friction gate, `INTRABAR_STOPOUT_DETECTED` live-flat reconciliation, `slTriggerBy="MarkPrice"`, `effective_min_notional_usdt` & `CAPITAL_QUANTIZATION_WARNING`, and `CYCLE_NOOP_CURRENT` `portfolio_ann_vol` preservation. |
| [test_phase06_long_horizon_and_static_band.py](../tests/test_phase06_long_horizon_and_static_band.py) | 1162 | 7 | Ledoit-Wolf (2008) 4-moment Bartlett HAC exact parity, convergence to JKM & AR(1) SE inflation, `apply_ntz_control` `fixed_delta` parity/validation, `A1_STATIC`/`B1_STATIC` continuous OOS parity, data coverage gap detection, calendar-year breakdown, and all 5 Phase 0.6 cold verdict branches & priority. |
| [test_phase11_trading_stop_sync.py](../tests/test_phase11_trading_stop_sync.py) | 1401 | 10 | Live `trading-stop` sync on `HOLD_NTZ` (`>= 25 bps`), dead-band suppression (`< 25 bps`), missing-stop bypass, `retCode 34040` / `10001` / HTTP `500`, `MarkPrice` geometry breach x4 + emergency `reduceOnly` close & snapshot zeroing, `REBALANCE` submitted vs `SKIPPED_BELOW_MIN` vs `BLOCKED_FRICTION_GATE`, `dry_run=True` zero-POST invariant, and `stop_sync_min_rel_diff` validation. |
| [test_phase12_quantize_and_retry.py](../tests/test_phase12_quantize_and_retry.py) | 507 | 15 | Exact step-multiple `quantize_decimal` (`0.10`, `0.010`, `0.05`, `10`, `1E+3`, negatives, invalid bounds), `set_trading_stop` `BTCUSDT` `tickSize="0.10"` (`"56075.4"`), `GET` retries & exhaustion (`retCode=10006`, HTTP `429`/`503`, `ReadTimeout`), per-attempt HMAC re-signing across `recv_window`, strict 0-retry `POST` invariant (`submit_order` & `set_trading_stop`), and non-transient error / constructor validation. |
| [test_phase13_discrete_capital_audit.py](../tests/test_phase13_discrete_capital_audit.py) | 572 | 6 | Deposit-neutral TWR invariance under `$100/mo` DCA, safeguarded XIRR accuracy against `10%` / `-25%` / `4.5%` schedules, sub-minimum `BTCUSDT` lot blocking (`0` executed / `100%` skipped at `$100`), `$10M` asymptotic convergence to `S0_CONTINUOUS`, all Phase 1.3 verdict branches & break-even sweeps, and intrabar tick-quantized stop-out funding exclusion. |
| [test_phase14_small_cap_universe_audit.py](../tests/test_phase14_small_cap_universe_audit.py) | 651 | 6 | Exact `N_min`, `alpha_i`, and `rho_i` for majors & floor-`$5` alts, manual 5-value Holm-Bonferroni monotonicity/bounds, missing-bar rejection & deterministic `ADA -> DOGE -> AVAX` fallback + protected cache guard, `alt_stress` (`2.5x` slippage) PnL monotonicity with identical ex-ante NTZ signals & prefix invariance, all Phase 1.4 verdict branches, and offline 5-universe mini-audit + LF JSON serialization. |

*(Total across all 10 suites: **79** test items — **42** Fase 0/0.5/0.6 + **10** Fase 1.1 + **15** Fase 1.2 + **6** Fase 1.3 + **6** Fase 1.4.)*

---

## 4. Quick-Start Operational Commands

All commands below assume PowerShell from the repository root (`D:\Desarrollo\BOCPD-Kalman-NTZ`) with the project virtual environment `.venv`.

### 4.1 Run Full Verification Gates (5/5 Gates)

```powershell
.\scripts\verify_gates.ps1
```

Executes:
1. Gate 1: Byte-level UTF-8 (no BOM) & LF-only (`\n`) check across repository text files.
2. Gate 2: Python AST hygiene & strict hexagonal inward-import boundary audit.
3. Gate 3: `ruff check .`
4. Gate 4: `mypy --strict src`
5. Gate 5: `pytest -v` (79/79 test items)

### 4.2 Run Phase 0 Purged Walk-Forward Backtest

**Offline replay using existing SQLite cache (`data/market_cache.sqlite`):**

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m bocpd_kalman_ntz.app.backtest_walkforward --offline-cache-only --output-json data\phase0_report.json
```

**Live public Bybit mainnet sync + walk-forward evaluation (3.0 years, public market endpoints only):**

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m bocpd_kalman_ntz.app.backtest_walkforward --years 3.0 --cache-db data\market_cache.sqlite --output-json data\phase0_report.json
```

### 4.3 Run 4H Paper/Demo Runner (`runner.py`)

**Single-cycle dry-run smoke test (default `dry_run=True`, submits zero orders):**

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m bocpd_kalman_ntz.app.runner --once
```

**Continuous 4H bar-close loop in dry-run mode (reads public bars, logs decisions to SQLite + JSONL):**

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m bocpd_kalman_ntz.app.runner
```

### 4.4 Run Phase 0.5 2x2 Ablation & Statistical Suite

**Offline replay using existing SQLite cache (`data/market_cache.sqlite`):**

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m bocpd_kalman_ntz.app.phase05_ablation --offline-cache-only --cache-db data\market_cache.sqlite --output-json data\phase05_ablation_report.json
```

### 4.5 Run Phase 0.6 5-Year Long-Horizon Audit (`phase06_long_horizon_audit`)

**Offline replay using dedicated 5Y SQLite cache (`data/market_cache_5y.sqlite`, keeping `data/market_cache.sqlite` untouched):**

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m bocpd_kalman_ntz.app.phase06_long_horizon_audit --offline-cache-only --cache-db data\market_cache_5y.sqlite --output-json data\phase06_long_horizon_report.json
```

**Live public Bybit mainnet sync + 5Y continuous OOS audit (`5.0` years, public market endpoints only):**

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m bocpd_kalman_ntz.app.phase06_long_horizon_audit --years 5.0 --cache-db data\market_cache_5y.sqlite --output-json data\phase06_long_horizon_report.json
```

### 4.6 Run Phase 1.3 5-Year Discrete Small-Capital & DCA Audit (`run_phase13_discrete_2000.py`)

```powershell
.\.venv\Scripts\python.exe scripts\run_phase13_discrete_2000.py
```

Reads `data/market_cache_5y.sqlite` offline and persists compact aggregated results to `DOCS/artifacts/phase13_discrete_2000_results.json`.

### 4.7 Run Phase 1.4 5-Year Small-Capital & Altcoin Universes Audit (`run_phase14_small_cap_alts.py`)

```powershell
.\.venv\Scripts\python.exe scripts\run_phase14_small_cap_alts.py --offline-cache-only
```

Syncs (when `--offline-cache-only` is omitted) or reads `data/market_cache_5y_alts.sqlite` for the 9-symbol candidate pool and persists aggregated results to `DOCS/artifacts/phase14_small_cap_alts_results.json`.

> [!CAUTION]
> **Bybit Demo Live Execution Lock (`--confirm-demo-orders`):**
> `runner.py` strictly defaults to `dry_run=True` (`--confirm-demo-orders` defaults to `False`). Passing `--confirm-demo-orders` unlocks live market order transmission strictly to Bybit Demo (`https://api-demo.bybit.com`) and requires valid `BYBIT_DEMO_API_KEY` and `BYBIT_DEMO_API_SECRET` values in `.env`. Do **not** pass `--confirm-demo-orders` until all Phase 1 Demo Go/No-Go prerequisites in [PHASE_0_CLOSURE_REPORT.md](./PHASE_0_CLOSURE_REPORT.md#6-known-limitations-telemetry-gaps--phase-1-handoff) have been verified.

---

## 5. Phase 0 Benchmark Snapshot (3-Year Bybit 4H OOS, 5,735 Bars)

| Strategy Configuration | CAGR | Sharpe | Sortino | MaxDD | Calmar | NTZ Hold % | Trades |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BOCPD-Kalman-NTZ (lambda=60, base)` | **+9.24%** | **1.27** | **2.12** | **6.31%** | **1.46** | 87.6% | 2,185 |
| `BOCPD-Kalman-NTZ (lambda=60, +3 bps/side stress)` | **+8.64%** | **1.19** | **1.98** | **6.62%** | **1.31** | 88.1% | 2,108 |
| `Baseline Shadow (Donchian 20/10 + Dual-EMA 12/48, base)` | -0.26% | 0.10 | 0.14 | 22.14% | -0.01 | 0.0% | 15,958 |
| `Buy & Hold (Equal-Weight BTC/ETH/SOL)` | -23.62% | -0.16 | -0.22 | 65.60% | -0.36 | 0.0% | 21 |

See [PHASE_0_CLOSURE_REPORT.md](./PHASE_0_CLOSURE_REPORT.md) for the complete mathematical derivation, numerical verification vectors, all 7 hyperparameter/stress configurations, and fold-by-fold breakdown.

---

## 6. Phase 0.5 Continuous OOS & 2x2 Ablation Snapshot (`6,029` Bars, `HOLD_INVESTIGATE`)

Across continuous OOS (`2024-03-02 04:00 UTC` to `2026-12-02 00:00 UTC`, `6,029` bars without inter-fold liquidation), `A1` (`BOCPD-Kalman + NTZ`) retains **+8.14% CAGR** (`1.13` Sharpe, `6.36%` MaxDD, `1.28` Calmar in base; `+7.54%` CAGR / `1.05` Sharpe in `+3 bps/side` stress), outperforming `B1` (`Baseline + NTZ`: `+4.48%` CAGR, `0.37` Sharpe, `19.05%` MaxDD) economically, but **without** reaching formal statistical significance at `alpha = 0.10` (`z_JKM = 1.544`, `p_JKM = 0.1226`; `t_NW = 0.371`, `p_NW = 0.7104`). Meanwhile, `A1 vs A2` proves the cubic NTZ is statistically causal (`p_JKM = 0.0020` base, `0.0002` stress; `A2` collapses to `-7.15%` CAGR, `-0.37` Sharpe, `18,148` trades), and sensitivity over `delta_max in {0.15, 0.25, 0.40}` confirms `delta_max = 0.15` (`71.97%` ceiling saturation in `A1`) is structurally necessary.

See [PHASE_0_5_ABLATION_CLOSURE_REPORT.md](./PHASE_0_5_ABLATION_CLOSURE_REPORT.md) for the full 2x2 ablation matrix, statistical tables, saturation/sensitivity audit, intrabar stop-out & microstructure hardening evidence, and `verify_gates.ps1` output.

---

## 7. Phase 0.6 5-Year Long-Horizon Audit Snapshot (`10,409` Continuous OOS Bars, `HOLD_INVESTIGATE`)

Across 5 years of aligned Bybit 4H data (`2021-12-03 08:00 UTC` to `2026-12-02 04:00 UTC`, `10,949` aligned bars, `0` gaps, `data/market_cache_5y.sqlite`; `data/market_cache.sqlite` SHA-256 preserved untouched), continuous OOS (`2022-03-03 08:00 UTC` to `2026-12-02 04:00 UTC`, `10,409` bars, `~4.753` years) yields cold algorithmic verdict **`HOLD_INVESTIGATE`**:

| Cell (`continuous_oos` 5Y) | Cost (`c_eff`) | CAGR | Sharpe | Sortino | MaxDD | Calmar | NTZ Hold % | Trades |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A1` (`BOCPD-Kalman + NTZ`) | `base` (`8.0`) | **+8.49%** | **1.13** | 1.90 | 7.89% | 1.08 | 87.1% | 4,179 |
| `A1_STATIC (0.15)` (`StaticNTZ`) | `base` (`8.0`) | +8.24% | **1.13** | **1.93** | **6.36%** | **1.29** | 88.7% | 3,654 |
| `A2` (`BOCPD-Kalman + No-NTZ`) | `base` (`8.0`) | -1.05% | 0.02 | 0.03 | 27.68% | -0.04 | 0.0% | 31,349 |
| `B1` (`Baseline + NTZ`) | `base` (`8.0`) | +6.13% | 0.48 | 0.71 | 19.05% | 0.32 | 77.9% | 7,065 |
| `B1_STATIC (0.15)` (`Baseline Static`) | `base` (`8.0`) | +5.80% | 0.47 | 0.69 | 18.58% | 0.31 | 82.5% | 5,614 |
| `B0` (`Baseline + No-NTZ + No-Stop`) | `base` (`8.0`) | +5.09% | 0.34 | 0.49 | 23.80% | 0.21 | 0.0% | 28,730 |
| `BH` (`Buy & Hold Equal-Weight`) | `base` (`8.0`) | -11.30% | 0.16 | 0.23 | 77.34% | -0.15 | 0.0% | 3 |
| `A1` (`BOCPD-Kalman + NTZ`) | `stress` (`11.0`) | **+7.69%** | **1.04** | **1.75** | 7.40% | 1.04 | 87.8% | 3,953 |
| `A1_STATIC (0.15)` (`StaticNTZ`) | `stress` (`11.0`) | +7.41% | **1.03** | **1.74** | **6.64%** | **1.12** | 88.7% | 3,648 |

- **Anti-Knife-Edge Plateau Cleared:** `A1` clears `5/6` grid points `{0.06..0.21}` with `Sharpe >= 0.75` and `CAGR > 0` (`0.89, 1.06, 1.13, 1.12, 1.05`), including neighbors `0.12` (`1.06`) and `0.18` (`1.12`). Empirically (read-only), `A1_STATIC` peaks at `delta = 0.18` (`1.28` Sharpe, `5.09%` MaxDD, `1.55` Calmar in `base`; `1.19` Sharpe, `5.40%` MaxDD in `stress`) without modifying frozen `EngineConfig` defaults.
- **JKM vs Ledoit-Wolf HAC Nuance:** `A1 vs B1` reaches `p_JKM = 0.0854 < 0.10` (`z_JKM = 1.720`) in `base`, but Ledoit-Wolf (2008) Bartlett HAC (`L = 11`) returns `z_LW = 1.624` (`p_LW = 0.1044`) in `base` and `z_LW = 1.532` (`p_LW = 0.1256`) in `stress` (`p_JKM = 0.1029`), failing the pre-committed `p < 0.10` HAC gate.
- **Static-Band Parity & Causal NTZ Value:** `A1_STATIC (0.15)` passes all 4 parity/superiority bounds vs `A1` (`z_LW = -0.055`, `p_LW = 0.9562` base; `SIMPLIFY_TO_STATIC_BAND` only gated by `A1 vs B1` significance at `alpha = 0.10`), while `A1 vs A2` remains overwhelmingly significant (`p_JKM = 0.0034`, `p_LW = 0.0032` base; `0.0002` stress).

See [PHASE_0_6_LONG_HORIZON_CLOSURE_REPORT.md](./PHASE_0_6_LONG_HORIZON_CLOSURE_REPORT.md) for the complete `verdict_criteria` table, 0-gap coverage audit, full 14-row matrix, statistical comparisons, 24-point fine plateau sweep, calendar-year breakdown (`2022`-`2026`), and `verify_gates.ps1` output.

---

## 8. Phase 1.1 Live `trading-stop` Synchronization Snapshot (`52/52` Tests Passed)

Phase 1.1 closes the live stop-loss synchronization gap observed at `08:00` / `12:00 UTC` on open positions without touching any frozen mathematical parameters or `math/` / `engine/` logic:
- **Dead-Band & Missing-Stop Bypass (`25 bps`):** `EngineConfig.stop_sync_min_rel_diff = 0.0025` updates `POST /v5/position/trading-stop` whenever `abs(target_sl - live_sl) / live_sl >= 0.0025` (`+61.42 bps` at `08:00 UTC` $\to$ `"1765.89"`), suppresses churn below `25 bps` (`+19.14 bps` at `12:00 UTC` $\to$ `0` POSTs), and unconditionally syncs missing/zero stops (`stopLoss=""` / `"0"`).
- **Coverage & Non-Redundancy:** Synchronizes open positions on `HOLD_NTZ`, `BLOCKED_FRICTION_GATE`, and `REBALANCE` skipped below exchange minimums, while skipping symbols that already submitted a live order (`SUBMITTED`) in the same bar.
- **`MarkPrice` Geometry Guard & Emergency `reduceOnly` Close:** Evaluates `q_sl < mark_price` (`Buy`) / `q_sl > mark_price` (`Sell`) prior to `dry_run` and POSTs; on breach (`GEOMETRY_BREACH`), emits `0` trading-stop POSTs, logs `TRADING_STOP_GEOMETRY_BREACH`, issues an opposite-side `reduceOnly=True` close order (`stop_loss_price=None`), and resets persisted `current_weights[sym] = 0.0` once submitted live.

See [PHASE_1_1_TRADING_STOP_SYNC_REPORT.md](./PHASE_1_1_TRADING_STOP_SYNC_REPORT.md) for the complete `08:00` / `12:00 UTC` diagnosis, specification, verified `archivo:línea` table, and `52/52` verification capture.

---

## 9. Phase 1.2 Exact `quantize_decimal` & GET-Only Exponential Backoff Snapshot (`67/67` Tests Passed)

Phase 1.2 hardens `BybitV5Client` against Bybit V5 tick-size rejection and transient rate-limit/HTTP failures while keeping `math/`, `engine/`, `domain/`, and `app/runner.py` completely untouched:
- **Exact Step-Multiple `quantize_decimal`:** Normalizes `step` (`norm_step = step.normalize()`, re-quantized to `Decimal("1")` when exponent `> 0`) and computes exact multiples of `norm_step` instead of calling `value.quantize(step)` — fixing `Decimal("62141.68")` with `0.10` (`ROUND_UP`) $\to$ `"62141.7"`, `Decimal("56075.3239")` with `0.10` (`ROUND_UP`) $\to$ `"56075.4"`, `0.05` steps, and `10` steps without scientific notation (`"120"`).
- **Bounded GET-Only Exponential Backoff & Per-Attempt HMAC Re-Signing:** `BybitV5Client` (`max_get_retries=3`, `retry_base_delay_sec=1.0`, `sleep_fn=time.sleep`) retries `GET` requests only on `httpx.TransportError` (including `TimeoutException`/`ReadTimeout`), HTTP `429`, HTTP `5xx`, or `retCode == 10006` with `1s, 2s, 4s` backoff and fresh `X-BAPI-TIMESTAMP` / `X-BAPI-SIGN` per attempt.
- **Zero-POST-Retry Safety Invariant:** `POST` endpoints (`/v5/order/create`, `/v5/position/trading-stop`) execute strictly `1` attempt with `0` sleeps under any error.

See [PHASE_1_2_QUANTIZE_AND_RETRY_REPORT.md](./PHASE_1_2_QUANTIZE_AND_RETRY_REPORT.md) for the complete `08:00 UTC` autopsy, `tickSize="0.10"` proof table, verified `archivo:línea` table, and `67/67` verification capture.

---

## 10. Phase 1.3 Discrete Small-Capital (`$2,000` + `$100/mo`) 5-Year OOS Snapshot (`GO_3PAIRS`, `73/73` Tests Passed)

Across the exact 5-year OOS window (`2022-03-03 08:00 UTC` $\to$ `2026-12-02 04:00 UTC`, `10,409` bars, `0` gaps, `57` monthly UTC `$100` deposits) with live Bybit Linear lot constraints (`BTCUSDT 0.001`, `ETHUSDT 0.01`, `SOLUSDT 0.1`, `$5` min notional):

| Scenario | Contributed | Final Equity | Net PnL | `TWR_CAGR` | `TWR_Sharpe` | `TWR_MaxDD` | `MWR_XIRR` | Exec / Skip (Skip%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `S0_CONTINUOUS` | `$7,700` | `$10,090.16` | `+$2,390.16` | +8.49% | 1.13 | 7.89% | +9.19% | `4,179` / `0` (`0.0%`) |
| `S1_2000_DCA100_3PAIRS` | `$7,700` | `$10,054.15` | **`+$2,354.15`** | **+8.47%** | **1.14** | **7.50%** | **+9.07%** | `4,022` / `970` (`20.0%`) |
| `S2_2000_NODCA_3PAIRS` | `$2,000` | `$2,893.22` | `+$893.22` | +8.08% | 1.11 | 7.55% | +8.08% | `3,331` / `1,904` (`37.3%`) |
| `S3_2000_DCA100_ETH_SOL` | `$7,700` | `$8,966.61` | `+$1,266.61` | +4.36% | 0.71 | 8.70% | +5.16% | `2,825` / `498` (`15.4%`) |
| `B1_RISK_FREE_4_5` | `$7,700` | `$8,794.86` | `+$1,094.86` | +4.50% | 0.00 | 0.00% | +4.50% | `0` / `0` (`0.0%`) |
| `B2_SPOT_DCA_EW` | `$7,700` | `$8,566.62` | `+$866.62` | -0.56% | 0.31 | 77.24% | +3.61% | `174` / `0` (`0.0%`) |

- **Formal Verdict (`GO_3PAIRS`):** `S1_2000_DCA100_3PAIRS` passes all 4 viability gates (`TWR_Sharpe 1.14 >= 0.75`, `Net_PnL +$2,354.15 > +$1,094.86`, `TWR_MaxDD 7.50% <= 15.0%`, and `101.2% >= 70%` retention vs `S0`). Dropping `BTCUSDT` (`S3`) degrades `TWR_Sharpe` to `0.71`.
- **Break-Even Capital Sweep (`$500`–`$6,000`):** All 5 initial capital tiers clear the viability gates (`min_viable_capital = $500`), though without DCA `$500` skips `77.1%` of rebalance attempts (`BTCUSDT 84.4%`, CAGR `+6.60%`) whereas `$2,000 + $100/mo` reduces skips to `20.0%` and reaches full continuous parity.

See [PHASE_1_3_DISCRETE_2000_AUDIT_REPORT.md](./PHASE_1_3_DISCRETE_2000_AUDIT_REPORT.md) for the complete 6-scenario matrix, per-symbol skip diagnostics, `$500`–`$6,000` DCA/No-DCA sweeps, calendar-year breakdown (`2022`–`2026`), and `73/73` verification capture.

---

## 11. Phase 1.4 Small-Capital (`$250`/`$500`/`$1,000`) & Floor-`$5` Altcoin Universes Snapshot (`79/79` Tests Passed)

Across `10,410` continuous 5Y OOS bars (`2022-03-05 00:00 UTC` $\to$ `2026-12-04 00:00 UTC`, `0` gaps across all `9` live Bybit Linear candidates in `data/market_cache_5y_alts.sqlite`, base caches untouched) with Holm-Bonferroni multiplicity correction (`M = 5`):

- **Altcoin Universes (`U1`–`U4`) Falsified (`48/48` `NO_GO`):** Dropping `BTCUSDT` (`N_min = $52.83`, `49.5%` vol) for `$5.00`-floor altcoins (`75.6%–94.7%` vol) drops continuous `TWR_Sharpe` from `1.15` (`U0_MAJORS`) to `-0.04..+0.46` (`base`), failing `TWR_Sharpe >= 0.85` across every capital tier (`$250..$2,000`) and DCA mode (`U1`/`U2`/`U4` significantly underperform `U0_MAJORS` with `p_Holm5 <= 0.0876` at `$500` and `<= 0.0404` at `$250/$1,000 DCA100`).
- **`U0_MAJORS` Small-Capital Thresholds:**
  - Without DCA (`NODCA`): `CONDITIONAL_MICROSTRUCTURE_ONLY` at `$250` (`SR 1.12`/`0.95` stress, `Skip% 89.9%`), `$500` (`SR 1.03`/`0.98` stress, `Skip% 77.1%`), `$1,000` (`SR 1.15`/`1.07` stress, `Skip% 57.3%`), and `$2,000` (`37.3%`).
  - With **`DCA100` (`$100/mo`)**: **`GO_SMALL_CAP`** at **`$250`** (`SR 1.16` base / `1.01` stress, `Skip% 32.8%`, PnL `+$1,571.28` vs `B1 +$689.03`), **`$500`** (`SR 1.17` / `1.04`, `Skip% 29.7%`, PnL `+$1,688.75` vs `B1 +$747.21`), **`$1,000`** (`SR 1.18` / `1.05`, `Skip% 25.7%`, PnL `+$1,933.98`), and **`$2,000`** (`SR 1.16` / `1.02`); with **`DCA50`**: **`GO_SMALL_CAP`** from **`$1,000`** (`SR 1.19` / `1.07`, `Skip% 34.6%`).

See [PHASE_1_4_SMALL_CAP_ALT_UNIVERSES_REPORT.md](./PHASE_1_4_SMALL_CAP_ALT_UNIVERSES_REPORT.md) for live specs (`alpha_i`/`rho_i`), full `$250..$2,000` matrix (`base` & `alt_stress` `2.5x`), Holm-Bonferroni (`M=5`) Ledoit-Wolf tables, `$500` annual breakdown, verified `archivo:línea` table, and `79/79` gates capture.
