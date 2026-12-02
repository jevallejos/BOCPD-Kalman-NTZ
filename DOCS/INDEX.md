# BOCPD-Kalman-NTZ — Project Documentation Hub

**Status:** Phase 0 Research & Falsification Gate **PASSED** (`dry_run=True` default; ready for Phase 1 Bybit Demo Paper Soak)  
**Target Environment:** Python `>= 3.12` | Bybit V5 Linear Perpetuals (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `240` / 4H)  
**Primary Execution Guard:** Strict `dry_run=True` by default; live Demo order transmission requires explicit `--confirm-demo-orders` and is hardcoded to `https://api-demo.bybit.com`.

---

## 1. Core Architecture & Verification Documents

| Document | Purpose |
| :--- | :--- |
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
| **Domain** | [domain/config.py](../src/bocpd_kalman_ntz/domain/config.py) | 233 | Frozen `EngineConfig` dataclass holding all physical, BOCPD, Kalman, NTZ, risk, cost, walk-forward, and Bybit V5 constants with `__post_init__` domain validation. |
| **Domain** | [domain/errors.py](../src/bocpd_kalman_ntz/domain/errors.py) | 34 | Explicit 4-subclass exception hierarchy (`NumericalInstabilityError`, `ExchangeProtocolError`, `StateCorruptionError`, `RiskGateViolationError`). |
| **Domain** | [domain/ports.py](../src/bocpd_kalman_ntz/domain/ports.py) | 90 | Structural typing `Protocol` interfaces (`MarketDataPort`, `ExecutionPort`, `StateStorePort`). |
| **Domain** | [domain/types.py](../src/bocpd_kalman_ntz/domain/types.py) | 251 | Pure stdlib immutable state, market data, decision, and order dataclasses (`OrderIntent` omits take-profit by design). |
| **Math** | [math/__init__.py](../src/bocpd_kalman_ntz/math/__init__.py) | 27 | Public mathematical kernel exports. |
| **Math** | [math/volatility.py](../src/bocpd_kalman_ntz/math/volatility.py) | 128 | Guarded `safe_log_return` and causal winsorized EWMA volatility (`z_t = r_t / sigma_{t-1}`). |
| **Math** | [math/bocpd.py](../src/bocpd_kalman_ntz/math/bocpd.py) | 253 | Conjugate Normal-Inverse-Gamma BOCPD in log space (`student_t_log_predictive`, `L_max=250` tail absorption, probability mass verification). |
| **Math** | [math/kalman_trend.py](../src/bocpd_kalman_ntz/math/kalman_trend.py) | 140 | BOCPD-coupled 2D local-trend Kalman filter with Huberized innovation clipping and Joseph-form covariance update. |
| **Engine** | [engine/__init__.py](../src/bocpd_kalman_ntz/engine/__init__.py) | 31 | Public portfolio & benchmark engine exports. |
| **Engine** | [engine/portfolio_ntz.py](../src/bocpd_kalman_ntz/engine/portfolio_ntz.py) | 473 | Causal EWMA shrinkage covariance, joint risk-budget clamping, funding EWMA, cubic NTZ band, `3x` friction gate, and catastrophe hard stops. |
| **Engine** | [engine/baseline_shadow.py](../src/bocpd_kalman_ntz/engine/baseline_shadow.py) | 140 | Strictly causal Baseline Shadow (`Donchian 20/10 + Dual-EMA 12/48`) sharing identical risk and covariance gates. |
| **Infra** | [infra/__init__.py](../src/bocpd_kalman_ntz/infra/__init__.py) | 15 | Public infrastructure adapter exports. |
| **Infra** | [infra/bybit_v5_client.py](../src/bocpd_kalman_ntz/infra/bybit_v5_client.py) | 862 | Bybit V5 HMAC-SHA256 signer, closed-bar kline & funding pagination, `Decimal` step quantization, and demo-only execution adapter. |
| **Infra** | [infra/sqlite_store.py](../src/bocpd_kalman_ntz/infra/sqlite_store.py) | 497 | Atomic SQLite WAL snapshot persistence with SHA-256 tamper verification and `fsync`-flushed JSONL forensic ledger. |
| **App** | [app/__init__.py](../src/bocpd_kalman_ntz/app/__init__.py) | 3 | Application composition root package marker. |
| **App** | [app/backtest_walkforward.py](../src/bocpd_kalman_ntz/app/backtest_walkforward.py) | 1137 | Purged multi-fold walk-forward evaluator, SQLite market cache (`data/market_cache.sqlite`), and Phase 0 sensitivity/benchmark harness. |
| **App** | [app/runner.py](../src/bocpd_kalman_ntz/app/runner.py) | 608 | Live/Demo 4H bar-close inference, position reconciliation, idempotent cycle execution, and persistent checkpoint runner. |

---

## 3. Adversarial Test Suites (`tests/`)

| Test Suite | Lines | Test Items | Verified Guarantees |
| :--- | ---: | ---: | :--- |
| [test_math_invariants.py](../tests/test_math_invariants.py) | 246 | 9 | Exact `scipy.stats.t.logpdf` parity, 10,000-step flat & shock stress stability, `p_cp > 0.5` on `+/-25 sigma` jumps, Joseph-form symmetry/PSD & Huber saturation, `NumericalInstabilityError` guards. |
| [test_causality_no_lookahead.py](../tests/test_causality_no_lookahead.py) | 287 | 2 | Bitwise prefix invariance across 200 bars under severe future price/funding corruption at cutoffs `(35, 95, 160)`, plus explicit `z_t == r_t / sigma_{t-1}` check. |
| [test_ntz_friction_guard.py](../tests/test_ntz_friction_guard.py) | 311 | 6 | Cubic NTZ floor/interior/ceiling exactness, `HOLD_NTZ` exact weight retention, partial rebalance to nearest band edge, `3x` friction gate blocking weak opens without blocking exits, post-NTZ `RISK_CLAMP`, catastrophe hard stops & zero `take_profit` field. |
| [test_bybit_adapter_mocks.py](../tests/test_bybit_adapter_mocks.py) | 487 | 7 | Independent HMAC-SHA256 verification (GET & POST), unclosed 4H bar rejection & ascending sort, `Decimal` quantization (`ROUND_DOWN`/`ROUND_UP` & min notional/qty), HTTP 500 & non-zero `retCode` errors, mainnet URL rejection, `dry_run=True` zero-POST guarantee, live `stopLoss` payload verification, and SQLite WAL SHA-256 tamper detection. |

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
5. Gate 5: `pytest -v` (24/24 test items)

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
