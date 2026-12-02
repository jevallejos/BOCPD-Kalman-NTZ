# BOCPD-Kalman-NTZ — Project Documentation Hub

**Status:** Phase 0.5 Ablation, Continuous OOS & Stop-Out Hardening **COMPLETED** — Cold Verdict: **`HOLD_INVESTIGATE`** (`dry_run=True` default; Bybit Demo min equity `>= $25,000` USDT recommended)  
**Target Environment:** Python `>= 3.12` | Bybit V5 Linear Perpetuals (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `240` / 4H)  
**Primary Execution Guard:** Strict `dry_run=True` by default; live Demo order transmission requires explicit `--confirm-demo-orders` and is hardcoded to `https://api-demo.bybit.com`.

---

## 1. Core Architecture & Verification Documents

| Document | Purpose |
| :--- | :--- |
| [PHASE_0_5_ABLATION_CLOSURE_REPORT.md](./PHASE_0_5_ABLATION_CLOSURE_REPORT.md) | Forensic Phase 0.5 closure report: cold H1–H4 verdict (`HOLD_INVESTIGATE`), full 2x2 factorial ablation (purged 7-fold & continuous OOS `6,029` bars), JKM & Newey-West HAC significance tests, NTZ `delta_max` saturation/sensitivity audit, intrabar stop-out & microstructure hardening proof, and `verify_gates.ps1` capture. |
| [PHASE_0_CLOSURE_REPORT.md](./PHASE_0_CLOSURE_REPORT.md) | Forensic Phase 0 closure report: mathematical & dimensional audit, causality proof, 4D compliance, deterministic numerical vectors, 7-fold Bybit 4H walk-forward evidence, dry-run smoke log, and Phase 1 Go/No-Go checklist. |
| [implementation_plan.md](../implementation_plan.md) | Frozen pre-flight architectural contract, hexagonal dependency rules, domain type/port specifications, and disjoint module ownership. |
| [pyproject.toml](../pyproject.toml) | Package metadata, runtime dependencies (`numpy`, `scipy`, `httpx`, `python-dotenv`), `pytest`, `ruff`, and `mypy --strict` configuration. |
| [verify_gates.ps1](../scripts/verify_gates.ps1) | Automated 5-gate verification suite (UTF-8/LF byte check, AST hygiene & hexagonal import check, `ruff check .`, `mypy --strict src`, `pytest -v`). |
| [.env.example](../.env.example) | Template environment configuration for Bybit Demo credentials, SQLite state database, and JSONL forensic ledger paths. |

---

## 2. Hexagonal Source Layout (`src/bocpd_kalman_ntz/`)

Dependencies point strictly inward: `app -> engine / infra -> math -> domain`.

| Layer | Module | Lines | Role |
| :--- | :--- | ---: | :--- |
| **Root** | [__init__.py](../src/bocpd_kalman_ntz/__init__.py) | 5 | Package version (`0.1.0`) export. |
| **Domain** | [domain/__init__.py](../src/bocpd_kalman_ntz/domain/__init__.py) | 61 | Public domain contract exports. |
| **Domain** | [domain/config.py](../src/bocpd_kalman_ntz/domain/config.py) | 247 | Frozen `EngineConfig` dataclass holding all physical, BOCPD, Kalman, NTZ, risk, cost, walk-forward, `sl_trigger_by`, `min_demo_equity_warning_usdt`, and Bybit V5 constants with `__post_init__` domain validation. |
| **Domain** | [domain/errors.py](../src/bocpd_kalman_ntz/domain/errors.py) | 34 | Explicit 4-subclass exception hierarchy (`NumericalInstabilityError`, `ExchangeProtocolError`, `StateCorruptionError`, `RiskGateViolationError`). |
| **Domain** | [domain/ports.py](../src/bocpd_kalman_ntz/domain/ports.py) | 90 | Structural typing `Protocol` interfaces (`MarketDataPort`, `ExecutionPort`, `StateStorePort`). |
| **Domain** | [domain/types.py](../src/bocpd_kalman_ntz/domain/types.py) | 251 | Pure stdlib immutable state, market data, decision, and order dataclasses (`OrderIntent` omits take-profit by design). |
| **Math** | [math/__init__.py](../src/bocpd_kalman_ntz/math/__init__.py) | 27 | Public mathematical kernel exports. |
| **Math** | [math/volatility.py](../src/bocpd_kalman_ntz/math/volatility.py) | 128 | Guarded `safe_log_return` and causal winsorized EWMA volatility (`z_t = r_t / sigma_{t-1}`). |
| **Math** | [math/bocpd.py](../src/bocpd_kalman_ntz/math/bocpd.py) | 253 | Conjugate Normal-Inverse-Gamma BOCPD in log space (`student_t_log_predictive`, `L_max=250` tail absorption, probability mass verification). |
| **Math** | [math/kalman_trend.py](../src/bocpd_kalman_ntz/math/kalman_trend.py) | 140 | BOCPD-coupled 2D local-trend Kalman filter with Huberized innovation clipping and Joseph-form covariance update. |
| **Engine** | [engine/__init__.py](../src/bocpd_kalman_ntz/engine/__init__.py) | 43 | Public portfolio, ablation statistics, and benchmark engine exports. |
| **Engine** | [engine/ablation_stats.py](../src/bocpd_kalman_ntz/engine/ablation_stats.py) | 209 | Memmel (2003) Jobson-Korkie Sharpe equality test (`jobson_korkie_memmel_test`), Newey-West HAC paired t-test (`newey_west_hac_ttest`), and NTZ saturation diagnostics (`compute_ntz_saturation_stats`). |
| **Engine** | [engine/portfolio_ntz.py](../src/bocpd_kalman_ntz/engine/portfolio_ntz.py) | 552 | Causal EWMA shrinkage covariance, joint risk-budget clamping, funding EWMA, reusable `apply_ntz_control` / `NtzControlResult` kernel, `3x` friction gate, and catastrophe hard stops. |
| **Engine** | [engine/baseline_shadow.py](../src/bocpd_kalman_ntz/engine/baseline_shadow.py) | 140 | Strictly causal Baseline Shadow (`Donchian 20/10 + Dual-EMA 12/48`) sharing identical risk and covariance gates. |
| **Infra** | [infra/__init__.py](../src/bocpd_kalman_ntz/infra/__init__.py) | 17 | Public infrastructure adapter exports (including `effective_min_notional_usdt`). |
| **Infra** | [infra/bybit_v5_client.py](../src/bocpd_kalman_ntz/infra/bybit_v5_client.py) | 896 | Bybit V5 HMAC-SHA256 signer, closed-bar kline & funding pagination, `Decimal` step quantization, `effective_min_notional_usdt`, `slTriggerBy="MarkPrice"`, and demo-only execution adapter. |
| **Infra** | [infra/sqlite_store.py](../src/bocpd_kalman_ntz/infra/sqlite_store.py) | 497 | Atomic SQLite WAL snapshot persistence with SHA-256 tamper verification and `fsync`-flushed JSONL forensic ledger. |
| **App** | [app/__init__.py](../src/bocpd_kalman_ntz/app/__init__.py) | 3 | Application composition root package marker. |
| **App** | [app/backtest_walkforward.py](../src/bocpd_kalman_ntz/app/backtest_walkforward.py) | 1137 | Purged multi-fold walk-forward evaluator, SQLite market cache (`data/market_cache.sqlite`), and Phase 0 sensitivity/benchmark harness. |
| **App** | [app/phase05_ablation.py](../src/bocpd_kalman_ntz/app/phase05_ablation.py) | 1418 | Phase 0.5 2x2 factorial ablation (`A1/A2/B1/B2/B0/BH`) across purged 7-fold & continuous OOS, `delta_max` sensitivity, significance suite, and cold verdict evaluator. |
| **App** | [app/runner.py](../src/bocpd_kalman_ntz/app/runner.py) | 680 | Live/Demo 4H bar-close inference, intrabar stop-out live reconciliation (`INTRABAR_STOPOUT_DETECTED`), `CAPITAL_QUANTIZATION_WARNING`, real `CYCLE_NOOP_CURRENT` volatility telemetry, and persistent checkpoint runner. |

---

## 3. Adversarial Test Suites (`tests/`)

| Test Suite | Lines | Test Items | Verified Guarantees |
| :--- | ---: | ---: | :--- |
| [test_math_invariants.py](../tests/test_math_invariants.py) | 246 | 9 | Exact `scipy.stats.t.logpdf` parity, 10,000-step flat & shock stress stability, `p_cp > 0.5` on `+/-25 sigma` jumps, Joseph-form symmetry/PSD & Huber saturation, `NumericalInstabilityError` guards. |
| [test_causality_no_lookahead.py](../tests/test_causality_no_lookahead.py) | 287 | 2 | Bitwise prefix invariance across 200 bars under severe future price/funding corruption at cutoffs `(35, 95, 160)`, plus explicit `z_t == r_t / sigma_{t-1}` check. |
| [test_ntz_friction_guard.py](../tests/test_ntz_friction_guard.py) | 311 | 6 | Cubic NTZ floor/interior/ceiling exactness, `HOLD_NTZ` exact weight retention, partial rebalance to nearest band edge, `3x` friction gate blocking weak opens without blocking exits, post-NTZ `RISK_CLAMP`, catastrophe hard stops & zero `take_profit` field. |
| [test_bybit_adapter_mocks.py](../tests/test_bybit_adapter_mocks.py) | 487 | 7 | Independent HMAC-SHA256 verification (GET & POST), unclosed 4H bar rejection & ascending sort, `Decimal` quantization (`ROUND_DOWN`/`ROUND_UP` & min notional/qty), HTTP 500 & non-zero `retCode` errors, mainnet URL rejection, `dry_run=True` zero-POST guarantee, live `stopLoss` payload verification, and SQLite WAL SHA-256 tamper detection. |
| [test_phase05_ablation_and_stopout.py](../tests/test_phase05_ablation_and_stopout.py) | 1129 | 11 | JKM & Newey-West HAC manual parity, NTZ saturation bounds, 24-bar `apply_ntz_control` parity, `Baseline + NTZ` without friction gate, `INTRABAR_STOPOUT_DETECTED` live-flat reconciliation, `slTriggerBy="MarkPrice"`, `effective_min_notional_usdt` & `CAPITAL_QUANTIZATION_WARNING`, and `CYCLE_NOOP_CURRENT` `portfolio_ann_vol` preservation. |

*(Total across all 5 suites: **35** test items.)*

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
5. Gate 5: `pytest -v` (35/35 test items)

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
