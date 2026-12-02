# BOCPD-Kalman-NTZ — Pre-Flight Architecture & Contract Freeze

**Repository:** `https://github.com/jevallejos/BOCPD-Kalman-NTZ.git`
**Root Directory:** `D:\Desarrollo\BOCPD-Kalman-NTZ`
**Python Target:** `>= 3.12` (Strict Typing: `mypy --strict`, Linting: `ruff`)
**File Encoding Invariant:** UTF-8 without BOM, LF (`\n`) line endings across all files.

---

## 0. Non-Negotiable Epistemic & 4D Architectural Rules

1. **Zero Turning-Point Heuristics:** No Elliott Waves, Fibonacci retracements/extensions, chartism patterns, or take-profit targets based on price-top/bottom prediction.
2. **4D Engineering Discipline:**
   - **Zero Duplication:** Single source of truth per mathematical operator, risk cap, quantization rule, and API signing.
   - **Zero Deviation:** Strict adherence to locked domain contracts and inward dependency graph.
   - **Deluge Control:** Minimal hexagonal layers (`domain`, `math`, `engine`, `infra`, `app`) with zero speculative abstractions.
   - **Zero Disguise:** No `except Exception: pass`, no silent HTTP/JSON/numeric fallbacks, no magic constants outside `domain/config.py`.
3. **Strict Causality (Zero Look-Ahead Bias):**
   - Decisions at bar close `t` depend strictly on closed bars `<= t` and settled funding rates with `funding_time_ms <= close_time_ms(t)`.
   - Standardized return `z_t = r_t / sigma_{t-1}` ALWAYS divides by the prior bar volatility `sigma_{t-1}`, never `sigma_t`.
   - Unclosed live candles (`open_time_ms + interval_ms > server_now_ms`) are strictly discarded before inference.
4. **Phase 0 Falsification Gate & Paper Execution Safety:**
   - Walk-Forward OOS compares `BOCPD-Kalman-NTZ` (`lambda_haz` in `{40, 60, 90}` + `+3 bps/side` stress) against `Baseline Shadow (Donchian 20/10 + Dual-EMA 12/48)` and `Buy & Hold` on 3 years of real Bybit 4H klines and real historical funding rates (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`).
   - Bybit Demo trading (`https://api-demo.bybit.com`) defaults strictly to `dry_run=True` and only transmits orders when explicitly unlocked via `--confirm-demo-orders`.

---

## 1. Strict Inward Hexagonal Dependency Matrix

Dependencies MUST point strictly inward (`app -> engine / infra -> math -> domain`):

| Layer | Allowed Internal Imports | Allowed External / Stdlib Imports | Forbidden Imports |
| :--- | :--- | :--- | :--- |
| `domain` | `domain.*` | Python stdlib only (`dataclasses`, `decimal`, `enum`, `math`, `typing`) | `math`, `engine`, `infra`, `app`, `numpy`, `scipy`, `httpx`, `sqlite3` |
| `math` | `domain.*`, `math.*` | stdlib, `numpy`, `scipy.special` | `engine`, `infra`, `app`, `httpx`, `sqlite3` |
| `engine` | `domain.*`, `math.*`, `engine.*` | stdlib, `numpy` | `infra`, `app`, `httpx`, `sqlite3` |
| `infra` | `domain.*`, `infra.*` | stdlib (`hmac`, `hashlib`, `json`, `sqlite3`, `decimal`, `time`), `httpx` | `math`, `engine`, `app`, `numpy`, `scipy` |
| `app` | `domain.*`, `math.*`, `engine.*`, `infra.*`, `app.*` | stdlib, `numpy`, `dotenv`, `httpx` | None (top-level composition root) |

---

## 2. Frozen Domain Contracts

### 2.1 Explicit Error Hierarchy (`domain/errors.py`)
- `BocpdKalmanNtzError(Exception)`: Root domain exception.
- `NumericalInstabilityError(BocpdKalmanNtzError)`: Raised on `NaN`, `Inf`, non-positive prices/variances, covariance PSD loss, or probability mass drift `|sum(p) - 1| >= mass_norm_tol`.
- `ExchangeProtocolError(BocpdKalmanNtzError)`: Raised on non-200 HTTP status, non-zero Bybit `retCode`, malformed payload, or missing credentials during live demo execution. Carries `status_code: int | None`, `ret_code: int | None`, `endpoint: str | None`.
- `StateCorruptionError(BocpdKalmanNtzError)`: Raised on SQLite checksum mismatch, missing/malformed JSON snapshot, or negative/corrupt state arrays on reload.
- `RiskGateViolationError(BocpdKalmanNtzError)`: Raised on invalid risk config (`max_gross_leverage > 1.0`, invalid bounds), post-clamp constraint breach (`w^T Sigma w > sigma_target^2` or `sum(|w|) > max_gross_leverage`), or attempting to point `ExecutionPort` at a non-demo URL.

### 2.2 Frozen Configuration (`domain/config.py`)
`@dataclass(frozen=True, slots=True) class EngineConfig` holds ALL physical, cost, BOCPD, Kalman, NTZ, baseline, walk-forward, and Bybit V5 parameters:
- Universe & Horizon: `symbols=("BTCUSDT", "ETHUSDT", "SOLUSDT")`, `category="linear"`, `interval="240"`, `bar_minutes=240`, `bars_per_year=2190`, `candle_close_grace_seconds=15`.
- Numerical Guards: `eps=1e-12`, `flat_weight_eps=1e-9`.
- Causal Volatility: `n_sigma=42`, `winsor_clip_z=5.0`, `sigma_min=1e-4`, `sigma_init=0.015`.
- BOCPD NIG: `l_max=250`, `lambda_haz=60.0`, `k_cp=3`, `nig_mu_0=0.0`, `nig_kappa_0=0.5`, `nig_alpha_0=2.0`, `nig_beta_0=2.0`, `mass_norm_tol=1e-12`.
- Kalman Trend: `phi=0.96`, `eta=15.0`, `q_x=0.25`, `q_v=0.01`, `huber_c=3.0`.
- Portfolio & NTZ: `sigma_target=0.20`, `max_gross_leverage=1.0`, `max_asset_weight=0.50`, `tau_z=1.5`, `cov_shrinkage=0.20`, `risk_aversion_gamma=2.0`, `sigma_w_sq_min=1e-5`, `sigma_w_sq_init=1e-4`, `delta_min=0.01`, `delta_max=0.15`, `friction_multiplier=3.0`, `hard_stop_sigma_mult=4.5`.
- Funding & VIP 0 Costs: `funding_ewma_span=18`, `default_funding_interval_minutes=480`, `taker_fee_rate=0.00055`, `maker_fee_rate=0.00020`, `slippage_rate=0.00025`, `extra_cost_rate=0.0`.
- Baseline Shadow: `donchian_entry_window=20`, `donchian_exit_window=10`, `ema_fast_span=12`, `ema_slow_span=48`.
- Walk-Forward: `wf_warmup_bars=540`, `wf_purge_bars=42`, `wf_fold_bars=900`.
- Endpoints & Timeouts: `bybit_mainnet_url="https://api.bybit.com"`, `bybit_demo_url="https://api-demo.bybit.com"`, `bybit_recv_window_ms=5000`, `http_timeout_seconds=30.0`.
- Derived Properties:
  - `alpha_sigma = 2.0 / (n_sigma + 1.0)`
  - `c_eff = taker_fee_rate + slippage_rate + extra_cost_rate`
  - `h_eff = 1.0 / (1.0 - phi)`
  - `hazard_rate = 1.0 / lambda_haz`
  - `interval_ms = bar_minutes * 60_000`

### 2.3 Domain Types (`domain/types.py`)
All dataclasses are `@dataclass(frozen=True, slots=True)` using pure stdlib types (`tuple`, `float`, `int`, `str`, `bool`, `Decimal`, `StrEnum`):
- `OrderSide(StrEnum)`: `BUY = "Buy"`, `SELL = "Sell"`.
- `RebalanceAction(StrEnum)`: `HOLD_NTZ`, `BLOCKED_FRICTION_GATE`, `REBALANCE`, `RISK_CLAMP`, `HARD_STOP`.
- `CandleBar(symbol, open_time_ms, close_time_ms, open, high, low, close, volume, turnover)`
- `FundingRateRecord(symbol, funding_time_ms, funding_rate)`
- `InstrumentSpec(symbol, tick_size, qty_step, min_order_qty, max_order_qty, min_notional_value, funding_interval_minutes)`
- `VolatilityState(sigma, last_close, step_count)`
- `VolatilityStep(state, sigma_prev, sigma_curr, log_return, winsorized_return, z_score)`
- `BocpdState(log_run_probs, run_probs, mu, kappa, alpha, beta, p_cp, step_count)`
- `KalmanState(x_hat, v_hat, cov, step_count)` where `cov: tuple[tuple[float, float], tuple[float, float]]` and properties `p11`, `p12`, `p21`, `p22`.
- `AssetSignal(symbol, close_time_ms, close_price, log_return, z_score, sigma_prev, sigma_curr, sigma_ann, p_cp, x_hat, v_hat, p22, funding_bar, mu_net, t_stat, psi)`
- `PortfolioDecision(close_time_ms, signals, target_weights, prev_weights, final_weights, ntz_deltas, actions, hard_stop_prices, portfolio_ann_vol, gross_leverage)`
- `OrderIntent(symbol, side, qty, reference_price, stop_loss_price, reduce_only, reason)` — **strictly NO `take_profit` field**.
- `OrderResult(symbol, order_id, side, qty, stop_loss_price, dry_run, status, raw_response)`
- `PositionSnapshot(symbol, side, size, entry_price, mark_price, stop_loss, unrealized_pnl)`
- `AccountBalance(coin, equity, wallet_balance, available_balance)`
- `CovarianceState(symbols, matrix, step_count)` where `matrix: tuple[tuple[float, ...], ...]`
- `BaselineAssetState(symbol, prior_highs, prior_lows, ema_fast, ema_slow, donchian_pos, step_count)`
- `EngineSnapshot(timestamp_ms, volatility_states, bocpd_states, kalman_states, covariance_state, funding_ewmas, current_weights, target_weights, sigma_w_sq, baseline_states, baseline_weights)`

### 2.4 Domain Ports (`domain/ports.py`)
- `MarketDataPort(Protocol)`:
  - `get_server_time_ms() -> int`
  - `get_closed_klines(symbol: str, interval: str, start_ms: int, end_ms: int, now_ms: int | None = None) -> list[CandleBar]`
  - `get_funding_history(symbol: str, start_ms: int, end_ms: int) -> list[FundingRateRecord]`
  - `get_instrument_spec(symbol: str) -> InstrumentSpec`
- `ExecutionPort(Protocol)`:
  - `get_wallet_balance(coin: str = "USDT") -> AccountBalance`
  - `get_positions(symbols: tuple[str, ...]) -> dict[str, PositionSnapshot]`
  - `quantize_order_intent(intent: OrderIntent, spec: InstrumentSpec) -> OrderIntent | None`
  - `submit_order(intent: OrderIntent, dry_run: bool = True) -> OrderResult`
- `StateStorePort(Protocol)`:
  - `save_snapshot(snapshot: EngineSnapshot) -> None`
  - `load_latest_snapshot() -> EngineSnapshot | None`
  - `append_forensic_event(event: dict[str, object]) -> None`

---

## 3. Mathematical & Control Specification

1. **Causal EWMA Volatility (`math/volatility.py`):**
   - `r_t = ln(max(P_t, eps) / max(P_{t-1}, eps))`
   - `z_t = r_t / sigma_{t-1}` (strictly causal)
   - `r_tilde_t = clip(r_t, -5 * sigma_{t-1}, +5 * sigma_{t-1})`
   - `sigma_t^2 = max(sigma_min^2, (1 - alpha_sigma) * sigma_{t-1}^2 + alpha_sigma * r_tilde_t^2)`, `alpha_sigma = 2 / (N_sigma + 1)`, `N_sigma = 42`, `sigma_min = 1e-4`.
2. **BOCPD Conjugate NIG (`math/bocpd.py`):**
   - Prior: `(mu_0=0, kappa_0=0.5, alpha_0=2.0, beta_0=2.0)`, constant hazard `H = 1 / lambda_haz` (`lambda_haz=60`), truncation `L_max = 250`.
   - Student-t log predictive evaluated purely in log space (`scipy.special.gammaln`, `np.log1p`, `scipy.special.logsumexp`).
   - Run length bin `L_max + 1` absorbed into `L_max` via `logsumexp` probability mass merging and log-weighted moment matching of NIG sufficient statistics.
   - Normalized probability mass verified: `abs(sum(p_t) - 1.0) < 1e-12` and `np.isfinite`.
   - Change-point mass: `P_cp_t = sum(p_t[0 : k_cp + 1])` with `k_cp = 3`.
3. **Kalman Local Trend (`math/kalman_trend.py`):**
   - Observation `y_t = ln(max(P_t, eps))`, state `[x_t, v_t]^T`, `F = [[1, 1], [0, phi]]` (`phi=0.96`), `H = [[1, 0]]`.
   - BOCPD-coupled covariance: `Q_t = sigma_{t-1}^2 * (1 + eta * P_cp_t) * diag(q_x, q_v)`, `R_t = sigma_{t-1}^2`.
   - Huberized innovation: `e_bar = clip(e_t, -3 * sqrt(S_t), +3 * sqrt(S_t))`.
   - Joseph-form covariance update: `P_{t|t} = (I - K H) P_{t|t-1} (I - K H)^T + K R_t K^T`, exact symmetrization `0.5 * (P + P^T)`, diagonal positivity & PSD check.
4. **Portfolio & Cubic No-Trade Zone (`engine/portfolio_ntz.py`):**
   - Per-4H-bar funding `f_bar`: EWMA (`span=18`) of `funding_rate / (funding_interval_minutes / 240)`.
   - Net drift `mu_net = v_hat - f_bar`, `t_stat = mu_net / sqrt(max(P_22, eps))`, `psi = tanh(t_stat / tau_z)`.
   - Annualized covariance `Sigma_ann = 2190 * ((1 - cov_shrinkage) * Sigma_ewma + cov_shrinkage * diag(Sigma_ewma))`.
   - Unclamped weight `w_raw_i = clip(psi_i * (sigma_target / sigma_ann_i), -max_asset_weight, +max_asset_weight)`, scaled jointly so `w^T Sigma_ann w <= sigma_target^2` and `sum(|w_i|) <= 1.0`.
   - Cubic NTZ half-width: `delta_t = clip(((3 * c_eff * max(sigma_w^2, 1e-5)) / (2 * gamma * sigma_t^2))^(1/3), delta_min, delta_max)`.
   - Partial rebalance to nearest band edge when `|w_star - w_prev| > delta_t`.
   - New-opening 3x round-trip friction gate: `abs(mu_net) * H_eff > 6 * c_eff` (`H_eff = 1 / (1 - phi)`), never blocking risk-reducing exits.
   - Post-NTZ risk invariant verification & proportional `RISK_CLAMP` enforcement.
   - Catastrophe Hard Stop at `P_t * exp(-/+ 4.5 * sigma_{t-1})` (zero take profit).
5. **Baseline Shadow (`engine/baseline_shadow.py`):**
   - Strictly causal Donchian 20/10 breakout (using closed bars strictly prior to `t`) combined equally with Dual-EMA 12/48 sign, volatility-targeted and covariance/leverage-constrained identically to `BOCPD-Kalman-NTZ`.

---

## 4. Disjoint File Ownership Table

| Agent | Role | Exclusive File Ownership |
| :--- | :--- | :--- |
| **Agent 0** | Lead Architect & Integrator | `implementation_plan.md`, `pyproject.toml`, `src/bocpd_kalman_ntz/__init__.py`, `src/bocpd_kalman_ntz/domain/__init__.py`, `src/bocpd_kalman_ntz/domain/config.py`, `src/bocpd_kalman_ntz/domain/types.py`, `src/bocpd_kalman_ntz/domain/ports.py`, `src/bocpd_kalman_ntz/domain/errors.py` |
| **Agent 1** | Math & Physics Engineer | `src/bocpd_kalman_ntz/math/__init__.py`, `src/bocpd_kalman_ntz/math/volatility.py`, `src/bocpd_kalman_ntz/math/bocpd.py`, `src/bocpd_kalman_ntz/math/kalman_trend.py` |
| **Agent 2** | Portfolio & Bybit Adapter Engineer | `src/bocpd_kalman_ntz/engine/__init__.py`, `src/bocpd_kalman_ntz/engine/portfolio_ntz.py`, `src/bocpd_kalman_ntz/engine/baseline_shadow.py`, `src/bocpd_kalman_ntz/infra/__init__.py`, `src/bocpd_kalman_ntz/infra/bybit_v5_client.py`, `src/bocpd_kalman_ntz/infra/sqlite_store.py`, `src/bocpd_kalman_ntz/app/__init__.py`, `src/bocpd_kalman_ntz/app/backtest_walkforward.py`, `src/bocpd_kalman_ntz/app/runner.py` |
| **Agent 3** | Adversarial QA & Gates Engineer | `tests/test_math_invariants.py`, `tests/test_causality_no_lookahead.py`, `tests/test_ntz_friction_guard.py`, `tests/test_bybit_adapter_mocks.py`, `scripts/verify_gates.ps1` |
| **Agent 4** | Forensic Technical Scribe | `DOCS/INDEX.md`, `DOCS/PHASE_0_CLOSURE_REPORT.md` |
