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

---

## 5. Phase 0.5 Contract Addendum (Ablation 2x2, Continuous OOS & Stop-Out Hardening)

### 5.1 Hexagonal Boundary Clarification
- `engine/ablation_stats.py` uses `scipy.stats.norm` (`scipy` is permitted for `engine` in Gate 2: `layer_forbidden_external["engine"] = {"httpx", "sqlite3"}`).

### 5.2 Frozen `domain/config.py` Additions (Zero Phase 0 Parameter Drift)
- All Phase 0 defaults in `EngineConfig` (`lambda_haz=60.0`, `delta_max=0.15`, `sigma_target=0.20`, etc.) remain unaltered.
- New fields on `EngineConfig`:
  - `sl_trigger_by: str = "MarkPrice"` — validated in `__post_init__` to belong to `{"MarkPrice", "LastPrice", "IndexPrice"}` (`RiskGateViolationError` otherwise).
  - `min_demo_equity_warning_usdt: float = 25000.0` — validated finite and strictly `> 0.0` in `__post_init__`.

### 5.3 Frozen `engine/portfolio_ntz.py` Reusable NTZ Kernel Contract
- `@dataclass(frozen=True, slots=True) class NtzControlResult`:
  - `final_weights: dict[str, float]`
  - `ntz_deltas: dict[str, float]`
  - `actions: dict[str, RebalanceAction]`
  - `hard_stop_prices: dict[str, float | None]`
  - `sigma_w_sq: dict[str, float]`
  - `portfolio_ann_vol: float`
  - `gross_leverage: float`
- Exact public signature:
  ```python
  def apply_ntz_control(
      symbols: tuple[str, ...],
      target_weights: dict[str, float],
      prev_weights: dict[str, float],
      prev_target_weights: dict[str, float],
      sigma_w_sq: dict[str, float],
      sigma_curr: dict[str, float],
      sigma_prev: dict[str, float],
      close_prices: dict[str, float],
      cov_ann: NDArray[np.float64],
      config: EngineConfig,
      mu_net_by_symbol: dict[str, float] | None = None,
  ) -> NtzControlResult:
  ```
- Behavior:
  - Updates `sigma_w_sq`, computes cubic `delta_t = compute_ntz_band(...)`, holds `prev_w` when `|target_w - prev_w| <= delta_t`, moves partially to nearest band edge `target_w - copysign(delta_t, target_w - prev_w)` otherwise, applies the `3x` round-trip friction gate ONLY when `mu_net_by_symbol is not None` (never inventing an artificial `mu_net` for `Baseline + NTZ`), runs post-NTZ `enforce_risk_budget` tagging modified legs `RebalanceAction.RISK_CLAMP`, computes `hard_stop_prices` at `4.5 * sigma_{t-1}`, and returns `NtzControlResult`.
  - `compute_portfolio_decision` delegates directly to `apply_ntz_control` with `mu_net_by_symbol={sym: signals[sym].mu_net for sym in config.symbols}`, guaranteeing exact `0.0` numerical difference vs Phase 0.

### 5.4 Frozen `engine/ablation_stats.py` Statistical Contracts
- `jobson_korkie_memmel_test(returns_a: Sequence[float] | NDArray[np.float64], returns_b: Sequence[float] | NDArray[np.float64], eps: float = 1e-12, bars_per_year: int = 2190) -> tuple[float, float, float]`:
  - Uses **per-bar** Sharpe ratios (`sr_a = mean(a) / std(a, ddof=1)`, `sr_b = mean(b) / std(b, ddof=1)`) inside Memmel's (2003) asymptotic variance:
    `theta = (1.0 / T) * (2.0 * (1.0 - rho) + 0.5 * (sr_a**2 + sr_b**2 - 2.0 * sr_a * sr_b * (rho**2)))`.
  - Returns `(sr_diff_ann, z_stat, two_sided_p_value)` where `sr_diff_ann = (sr_a - sr_b) * sqrt(bars_per_year)`, `z_stat = (sr_a - sr_b) / sqrt(theta)`, and `two_sided_p_value = 2.0 * float(scipy.stats.norm.sf(abs(z_stat)))`. Identical series (`abs(sr_a - sr_b) <= eps` and `theta <= eps`) return `(0.0, 0.0, 1.0)`.
- `newey_west_hac_ttest(returns_a: Sequence[float] | NDArray[np.float64], returns_b: Sequence[float] | NDArray[np.float64], max_lag: int | None = None, eps: float = 1e-12, bars_per_year: int = 2190) -> tuple[float, float, float, int]`:
  - Evaluates $d_t = r_{a,t} - r_{b,t}$, $u_t = d_t - \bar{d}$, automatic lag `lag_used = min(T - 1, max(0, floor(4 * (T / 100)^(2/9))))` when `max_lag is None`, Bartlett kernel `w_k = 1 - k / (lag_used + 1)`, HAC variance `omega = gamma_0 + 2 * sum_{k=1}^{lag_used} w_k * gamma_k`, `se = sqrt(omega / T)`, `t_stat = mean(d) / se`, `two_sided_p_value = 2.0 * float(scipy.stats.norm.sf(abs(t_stat)))`, and `mean_diff_ann = mean(d) * bars_per_year`.
  - Returns `(mean_diff_ann, t_stat, two_sided_p_value, lag_used)`.
- `compute_ntz_saturation_stats(deltas: Sequence[float] | NDArray[np.float64], delta_min: float, delta_max: float, tol: float = 1e-12) -> dict[str, float]`:
  - Returns `{"min": ..., "median": ..., "mean": ..., "max": ..., "pct_at_floor": ..., "pct_at_ceiling": ...}` with percentages in `[0.0, 100.0]`.

### 5.5 Frozen Execution Hardening & Forensic Reconciliation Contracts (`infra/bybit_v5_client.py`, `app/runner.py`)
- `effective_min_notional_usdt(spec: InstrumentSpec, price: Decimal | float) -> Decimal`:
  - Returns exact `Decimal` `max(spec.min_notional_value, spec.qty_step * price_dec)`.
- `BybitV5Client.submit_order`:
  - Emits `"slTriggerBy": self._config.sl_trigger_by` (`"MarkPrice"`) in live POST payload whenever `intent.stop_loss_price is not None` (and reflects it in dry-run `raw_response`), never emitting take-profit keys.
- Intrabar Stop-Out Reconciliation (`app/runner.py`):
  - When `reconciled == True`, reads real live weights from `/v5/position/list` (`live_weights`) and compares against `snapshot.current_weights` (`snapshot_w`) when `snapshot is not None`.
  - If any symbol satisfies `abs(snapshot_w) > flat_weight_eps` and (`abs(live_w) <= flat_weight_eps` or `snapshot_w * live_w < 0.0` or `abs(live_w - snapshot_w) > max(0.05, 0.50 * abs(snapshot_w))`), emits forensic event:
    `{"event": "INTRABAR_STOPOUT_DETECTED", "symbol": sym, "snapshot_weight": snapshot_w, "live_weight": live_w, "close_time_ms": latest_close_time_ms}`.
  - Strictly passes `live_weights` (never stale SQLite weights) as `prev_weights` to `compute_portfolio_decision`.
- Capital Microstructure Warning (`app/runner.py`):
  - Emits forensic event `CAPITAL_QUANTIZATION_WARNING` with exact `Decimal` string sizes whenever `equity < Decimal(str(config.min_demo_equity_warning_usdt))` or `Decimal("0.01") * equity < Decimal("2") * effective_min_notional_usdt(spec, close)` for any configured symbol:
    `{"event": "CAPITAL_QUANTIZATION_WARNING", "close_time_ms": int, "equity_usdt": str, "min_demo_equity_warning_usdt": float, "effective_min_notional_usdt": dict[str, str], "btc_effective_min_notional_usdt": str | None, "one_pct_equity_usdt": str, "reconciled": bool}`.
- Idempotent No-Op Volatility Telemetry (`_build_idempotent_hold_decision`):
  - Computes real `portfolio_ann_vol` from `shrunk_annualized_covariance(snapshot.covariance_state, variances_fallback, config)` and `snapshot.current_weights` (instead of `0.0`), and records it in `CYCLE_NOOP_CURRENT`.

### 5.6 Frozen Pre-Committed Cold Verdict Rules (H1–H4) in `app/phase05_ablation.py`
- `PROMOTE_BOCPD_KALMAN_NTZ`: Continuous OOS `A1` satisfies `sharpe_a1_base > sharpe_b1_base + 0.20`, `sharpe_a1_stress > sharpe_b1_stress + 0.20`, `calmar_a1_base > calmar_b1_base`, `sharpe_a1_stress > 0.50`, `cagr_a1_stress > 0.0`, AND statistical support (`(z_jkm_base > 0 and p_jkm_base < 0.10) or (t_nw_base > 0 and p_nw_base < 0.10)`).
- `SIMPLIFY_TO_BASELINE_NTZ`: Not promoted above, AND `sharpe_b1_base >= sharpe_a1_base - 0.10`, `sharpe_b1_stress >= sharpe_a1_stress - 0.10`, `sharpe_b1_stress > 0.50`, `cagr_b1_stress > 0.0`.
- `HOLD_INVESTIGATE`: All other outcomes (e.g., `A1` leads economically without statistical significance `p < 0.10`, or neither clears viability under continuous OOS + stress).

### 5.7 Phase 0.5 Disjoint File Ownership Table

| Agent | Role | Exclusive File Ownership |
| :--- | :--- | :--- |
| **Agent 0** | Lead Architect & Integrator | `implementation_plan.md`, `src/bocpd_kalman_ntz/domain/config.py`, `src/bocpd_kalman_ntz/engine/__init__.py`, `src/bocpd_kalman_ntz/infra/__init__.py` |
| **Agent 1** | Quantitative Ablation & Stats Engineer | `src/bocpd_kalman_ntz/engine/ablation_stats.py`, `src/bocpd_kalman_ntz/app/phase05_ablation.py` |
| **Agent 2** | Execution Hardening & Reusable NTZ Kernel | `src/bocpd_kalman_ntz/engine/portfolio_ntz.py`, `src/bocpd_kalman_ntz/infra/bybit_v5_client.py`, `src/bocpd_kalman_ntz/app/runner.py` |
| **Agent 3** | Adversarial QA & Red-Team Engineer | `tests/test_phase05_ablation_and_stopout.py` |
| **Agent 4** | Forensic Technical Scribe | `DOCS/PHASE_0_5_ABLATION_CLOSURE_REPORT.md`, `DOCS/INDEX.md` |

---

## 6. Phase 0.6 Contract Addendum (5-Year Multi-Regime Audit, Fine Plateau, Static-Band Control & Ledoit-Wolf HAC)

### 6.1 Dedicated 5-Year Cache & Zero-Deviation Rule
- All Phase 0 and Phase 0.5 frozen defaults in `EngineConfig` (`delta_max=0.15`, `lambda_haz=60.0`, `sigma_target=0.20`, etc.) remain strictly unaltered.
- `data/market_cache.sqlite` (backing Phase 0 and Phase 0.5 3-year reproducibility) MUST NOT be modified or overwritten. The 5-year audit syncs strictly into `data/market_cache_5y.sqlite`.
- All 35 existing Phase 0 + 0.5 tests must continue passing without modifying their expectations.

### 6.2 Frozen `engine/portfolio_ntz.py` Static-Band Extension
- Extended signature of `apply_ntz_control`:
  ```python
  def apply_ntz_control(
      symbols: tuple[str, ...],
      target_weights: dict[str, float],
      prev_weights: dict[str, float],
      prev_target_weights: dict[str, float],
      sigma_w_sq: dict[str, float],
      sigma_curr: dict[str, float],
      sigma_prev: dict[str, float],
      close_prices: dict[str, float],
      cov_ann: NDArray[np.float64],
      config: EngineConfig,
      mu_net_by_symbol: dict[str, float] | None = None,
      fixed_delta: float | None = None,
  ) -> NtzControlResult:
  ```
- Validation & Semantics:
  - When `fixed_delta is not None`: if `isinstance(fixed_delta, bool)` or `not math.isfinite(fixed_delta)` or `fixed_delta <= 0.0`, raise `NumericalInstabilityError`.
  - When `fixed_delta is not None`: set `delta_t = float(fixed_delta)` for every symbol without invoking `compute_ntz_band`. Keep the `sigma_w_sq` update, partial rebalance to nearest band edge, `3x` friction gate (only when `mu_net_by_symbol is not None`), post-NTZ `enforce_risk_budget` + `RebalanceAction.RISK_CLAMP`, and `compute_hard_stop_price` identical.
  - Default `fixed_delta=None` preserves bitwise parity with Phase 0.5; `compute_portfolio_decision` remains unaltered.

### 6.3 Frozen `engine/ablation_stats.py` Ledoit-Wolf (2008) HAC Sharpe Test
- Exact signature:
  ```python
  def ledoit_wolf_sharpe_hac_test(
      returns_a: Sequence[float] | NDArray[np.float64],
      returns_b: Sequence[float] | NDArray[np.float64],
      bars_per_year: int = 2190,
      max_lag: int | None = None,
      eps: float = 1e-12,
  ) -> tuple[float, float, float, int]:
  ```
- Mathematical specification (Ledoit & Wolf, 2008, *Robust Performance Hypothesis Testing with the Sharpe Ratio*):
  - Sample moments: $\hat{\mu}_i = \frac{1}{T}\sum_{t=1}^T r_{i,t}$, $\hat{\gamma}_i = \frac{1}{T}\sum_{t=1}^T r_{i,t}^2$, centered variance $v_i = \frac{1}{T}\sum_{t=1}^T (r_{i,t} - \hat{\mu}_i)^2$ (numerically stable equivalent of $\hat{\gamma}_i - \hat{\mu}_i^2$), $\hat{\sigma}_i = \sqrt{v_i}$, and per-bar Sharpe $\text{SR}_i = \hat{\mu}_i / \hat{\sigma}_i$.
  - Degeneracy handling: if both $\hat{\sigma}_a \le \text{eps}$ and $\hat{\sigma}_b \le \text{eps}$, return `(0.0, 0.0, 1.0, lag_used)`; if exactly one $\le \text{eps}$, raise `NumericalInstabilityError`.
  - Centered 4-dimensional moment vector: $y_t = [r_{a,t} - \hat{\mu}_a,\; r_{b,t} - \hat{\mu}_b,\; r_{a,t}^2 - \hat{\gamma}_a,\; r_{b,t}^2 - \hat{\gamma}_b]^\top$.
  - 4x4 Bartlett HAC covariance $\hat{\Psi}$: $\hat{\Gamma}_0 = \frac{1}{T} Y^\top Y$; automatic lag `lag_used = min(T - 1, max(0, floor(4 * (T / 100)^(2/9))))` when `max_lag is None` (or `min(T - 1, max_lag)`); $\hat{\Psi} = \hat{\Gamma}_0 + \sum_{k=1}^{L} \left(1 - \frac{k}{L+1}\right) (\hat{\Gamma}_k + \hat{\Gamma}_k^\top)$ where $\hat{\Gamma}_k = \frac{1}{T} Y[k:]^\top Y[:-k]$.
  - Exact gradient of $f(\mu_a, \mu_b, \gamma_a, \gamma_b) = \frac{\mu_a}{\sqrt{\gamma_a - \mu_a^2}} - \frac{\mu_b}{\sqrt{\gamma_b - \mu_b^2}}$:
    $$\nabla f = \left[\frac{\hat{\gamma}_a}{\hat{\sigma}_a^3},\; -\frac{\hat{\gamma}_b}{\hat{\sigma}_b^3},\; -\frac{\hat{\mu}_a}{2 \hat{\sigma}_a^3},\; +\frac{\hat{\mu}_b}{2 \hat{\sigma}_b^3}\right]^\top$$
  - Quadratic form $q = \nabla f^\top \hat{\Psi} \nabla f$: if $|\text{SR}_a - \text{SR}_b| \le \text{eps}$ and $q \le \text{eps}$, return `(0.0, 0.0, 1.0, lag_used)`. Negative-variance safeguard: if $q \le 0.0$, project to `max(float(grad @ gamma_0 @ grad), eps)`.
  - Per-bar standard error $\text{SE}_{\text{LW}} = \sqrt{\max(q, \text{eps}) / T}$, $z_{\text{LW}} = (\text{SR}_a - \text{SR}_b) / \text{SE}_{\text{LW}}$, two-sided p-value $p = 2\,\Phi(-|z_{\text{LW}}|)$, and annualized Sharpe differential $\Delta \text{SR}_{\text{ann}} = (\text{SR}_a - \text{SR}_b) \sqrt{\text{bars\_per\_year}}$.
  - Returns `(sr_diff_ann, z_lw, p_value, lag_used)`.

### 6.4 Frozen Algorithmic Cold Verdict Rules Phase 0.6 (`app/phase06_long_horizon_audit.py`)
- `Phase06VerdictCode = Literal["PROMOTE_BOCPD_KALMAN_NTZ", "SIMPLIFY_TO_STATIC_BAND", "SIMPLIFY_TO_BASELINE_NTZ", "FRAGILE_KNIFE_EDGE_DISCARD", "HOLD_INVESTIGATE"]`.
- Evaluated over **Continuous OOS 5Y** (`bar 540 -> end`, `liquidate_fold_end=False`):
  - Fine plateau grid on `A1` (cubic, `base`): `_FINE_DELTA_GRID = (0.06, 0.09, 0.12, 0.15, 0.18, 0.21)`:
    - `plateau_passing_count = sum(1 for d in _FINE_DELTA_GRID if sharpe(d) >= 0.75 and cagr(d) > 0.0)`
    - `plateau_count_ok = plateau_passing_count >= 4`
    - `neighbor_012_ok = sharpe(0.12) >= 0.75`
    - `neighbor_018_ok = sharpe(0.18) >= 0.75`
    - `plateau_passed = plateau_count_ok and neighbor_012_ok and neighbor_018_ok`
  - Statistical superiority (`A1 vs B1`, directional `z > 0` and two-sided `p < 0.10`):
    - `a1_beats_b1_sig_base = z_lw_base > 0.0 and p_lw_base < 0.10 and z_jkm_base > 0.0 and p_jkm_base < 0.10`
    - `a1_beats_b1_sig_stress = z_lw_stress > 0.0 and p_lw_stress < 0.10 and z_jkm_stress > 0.0 and p_jkm_stress < 0.10`
    - `a1_beats_b1_sig_both = a1_beats_b1_sig_base and a1_beats_b1_sig_stress`
  - Static-band parity (`A1_STATIC (0.15)` vs `A1 (0.15)`):
    - `static_parity_sr_base = sharpe_a1_static_base >= sharpe_a1_base - 0.05`
    - `static_parity_dd_base = maxdd_a1_static_base <= maxdd_a1_base + 0.01`
    - `static_parity_sr_stress = sharpe_a1_static_stress >= sharpe_a1_stress - 0.05`
    - `static_parity_dd_stress = maxdd_a1_static_stress <= maxdd_a1_stress + 0.01`
    - `static_parity_both = static_parity_sr_base and static_parity_dd_base and static_parity_sr_stress and static_parity_dd_stress`
- Strict evaluation priority order:
  1. `FRAGILE_KNIFE_EDGE_DISCARD`: `not plateau_passed`
  2. `SIMPLIFY_TO_BASELINE_NTZ`: `sharpe_b1_base >= sharpe_a1_base - 0.10 and sharpe_b1_stress >= sharpe_a1_stress - 0.10 and sharpe_b1_stress > 0.50 and cagr_b1_stress > 0.0`
  3. `SIMPLIFY_TO_STATIC_BAND`: `plateau_passed and a1_beats_b1_sig_both and static_parity_both`
  4. `PROMOTE_BOCPD_KALMAN_NTZ`: `plateau_passed and sharpe_a1_base > 0.75 and sharpe_a1_stress > 0.65 and sharpe_a1_base > sharpe_b1_base + 0.20 and sharpe_a1_stress > sharpe_b1_stress + 0.20 and a1_beats_b1_sig_both and (not static_parity_both)`
  5. `HOLD_INVESTIGATE`: all other outcomes (recording explicit `failed_criteria: list[str]`).

### 6.5 Phase 0.6 Disjoint File Ownership Table

| Agent | Role | Exclusive File Ownership |
| :--- | :--- | :--- |
| **Agent 0** | Lead Architect & Integrator | `implementation_plan.md`, `src/bocpd_kalman_ntz/engine/__init__.py` |
| **Agent 1** | Statistical Physics & Econometrics Engineer | `src/bocpd_kalman_ntz/engine/portfolio_ntz.py`, `src/bocpd_kalman_ntz/engine/ablation_stats.py` |
| **Agent 2** | Long-Horizon 5-Year OOS Audit Runner | `src/bocpd_kalman_ntz/app/phase06_long_horizon_audit.py` |
| **Agent 3** | Adversarial QA & Verification Engineer | `tests/test_phase06_long_horizon_and_static_band.py` |
| **Agent 4** | Forensic Technical Scribe | `DOCS/PHASE_0_6_LONG_HORIZON_CLOSURE_REPORT.md`, `DOCS/INDEX.md` |

---

## 7. Phase 1.1 Contract Addendum (Live `trading-stop` Synchronization)

### 7.1 Zero Mathematical Deviation & Minimum Scope Invariant
- All Phase 0, Phase 0.5, and Phase 0.6 frozen mathematical parameters in `EngineConfig` (`lambda_haz=60.0`, `phi=0.96`, `delta_max=0.15`, `sigma_target=0.20`, `hard_stop_sigma_mult=4.5`, etc.) and all modules under `math/` and `engine/` remain strictly unaltered.
- Synchronization via `POST /v5/position/trading-stop` covers open positions when no `SUBMITTED` order was sent for that symbol on the current bar (`HOLD_NTZ`, `BLOCKED_FRICTION_GATE`, and `REBALANCE` skipped below minimum thresholds), preserving single-source quantization (`quantize_decimal`: `ROUND_DOWN` for `Buy`, `ROUND_UP` for `Sell`), HMAC-SHA256 signing, and `_request_json`.

### 7.2 Frozen `domain/config.py` Addition
- `stop_sync_min_rel_diff: float = 0.0025` (`25 bps` relative dead-band for stop updates):
  - Validated in `EngineConfig.__post_init__`: must be non-`bool`, finite, and satisfy `0.0 <= stop_sync_min_rel_diff < 0.50` (`RiskGateViolationError` otherwise).

### 7.3 Frozen `domain/types.py` & `domain/ports.py` Contracts
- Backward-compatible extension of `@dataclass(frozen=True, slots=True) class PositionSnapshot` preserving the 7 positional fields `(symbol, side, size, entry_price, mark_price, stop_loss, unrealized_pnl)` with defaults on `(mark_price, stop_loss, unrealized_pnl)` and appending:
  - `stop_loss_price: Decimal | None = None` (synced bidirectionally with `stop_loss` in `__post_init__`; conflicting non-`None` values raise `RiskGateViolationError`)
  - `leverage: Decimal | None = None`
  - `position_idx: int = 0`
- New `@dataclass(frozen=True, slots=True) class TradingStopSyncResult` (exported in `domain/__init__.py`):
  - `symbol: str`, `side: OrderSide`, `prev_stop_loss: Decimal | None`, `target_stop_loss: Decimal`, `rel_diff: float | None`, `status: str` (`"UPDATED"`, `"UNCHANGED_34040"`, `"DRY_RUN_SIMULATED"`, `"GEOMETRY_BREACH"`), `dry_run: bool`, `raw_response: dict[str, object]`.
- Extended `ExecutionPort` protocol (`domain/ports.py`):
  ```python
  def set_trading_stop(
      self,
      symbol: str,
      side: OrderSide,
      stop_loss_price: Decimal,
      spec: InstrumentSpec,
      prev_stop_loss: Decimal | None = None,
      mark_price: Decimal | None = None,
      position_idx: int = 0,
      dry_run: bool = True,
  ) -> TradingStopSyncResult:
      ...
  ```

### 7.4 Dead-Band, Missing-Stop Bypass, `retCode 34040`, `MarkPrice` Geometry Guard & Emergency Close
- **Dead-band & missing-stop bypass (`app/runner.py`):** When `can_reconcile=True` and `sym` has no `SUBMITTED` order in the current cycle, `abs(final_weights[sym]) > flat_weight_eps`, `hard_stop_prices[sym] is not None`, `live_pos.size > 0`, and `live_pos.side` matches `final_weights[sym]` sign:
  - Quantize `target_sl` via `quantize_decimal(..., specs[sym].tick_size, ROUND_DOWN if BUY else ROUND_UP)`.
  - Synchronize if and only if:
    1. `live_pos.stop_loss_price is None or live_pos.stop_loss_price <= 0` (missing-stop bypass), OR
    2. `MarkPrice` geometry is already breached (`q_sl >= mark_price` for `Buy`, `q_sl <= mark_price` for `Sell`), OR
    3. `abs(float(target_sl - live_sl) / float(live_sl)) >= config.stop_sync_min_rel_diff` (`25 bps`).
- **Adapter execution & protocol handling (`infra/bybit_v5_client.py`):**
  - Enforces Demo URL (`https://api-demo.bybit.com`) via `_ensure_demo_trading_url()` (`RiskGateViolationError` otherwise).
  - Evaluates `MarkPrice` geometry BEFORE `dry_run` and POST: if `mark_price is not None and mark_price > 0` and (`(side == OrderSide.BUY and q_sl >= mark_price)` or `(side == OrderSide.SELL and q_sl <= mark_price)`), executes **zero POSTs** and returns `status="GEOMETRY_BREACH"`.
  - When `dry_run=True`: executes **zero POSTs** and returns `status="DRY_RUN_SIMULATED"` with the projected payload in `raw_response`.
  - When `dry_run=False`: sends compact signed JSON POST to `/v5/position/trading-stop` with strict payload `{"category": category, "symbol": symbol, "stopLoss": format(q_sl, "f"), "slTriggerBy": sl_trigger_by, "tpslMode": "Full", "positionIdx": position_idx}` (strictly zero take-profit keys). Accepts `retCode == 0` (`"UPDATED"`) and `retCode == 34040` (`"UNCHANGED_34040"`); any other non-zero `retCode` or HTTP error raises `ExchangeProtocolError`.
- **Emergency close on `GEOMETRY_BREACH` (`app/runner.py`):**
  - Logs forensic event `TRADING_STOP_GEOMETRY_BREACH` (`confirm_demo_orders`, `dry_run`, `symbol`, `side`, `mark_price`, `target_stop_loss`, `close_time_ms`).
  - Submits opposite-side `reduce_only=True` close order for `live_pos.size` (`stop_loss_price=None`, respecting `dry_run`), and if `status == "SUBMITTED"`, updates `final_weights[sym] = 0.0` in the persisted `EngineSnapshot` and `CYCLE_EXECUTED` payload.
  - Normal sync outcomes log `TRADING_STOP_SYNCED` and append to `CYCLE_EXECUTED["stop_syncs"]`.

### 7.5 Phase 1.1 Disjoint File Ownership Table

| Agent | Role | Exclusive File Ownership |
| :--- | :--- | :--- |
| **Agent 0** | Lead Architect & Integrator | `implementation_plan.md`, `src/bocpd_kalman_ntz/domain/config.py`, `src/bocpd_kalman_ntz/domain/types.py`, `src/bocpd_kalman_ntz/domain/ports.py`, `src/bocpd_kalman_ntz/domain/__init__.py` |
| **Agent 2** | Bybit V5 Trading-Stop & Runner Sync | `src/bocpd_kalman_ntz/infra/bybit_v5_client.py`, `src/bocpd_kalman_ntz/app/runner.py` |
| **Agent 3** | Adversarial QA & Verification Engineer | `tests/test_phase11_trading_stop_sync.py` |
| **Agent 4** | Forensic Technical Scribe | `DOCS/PHASE_1_1_TRADING_STOP_SYNC_REPORT.md`, `DOCS/INDEX.md` |

---

## 8. Phase 1.2 Contract Addendum (Exact Step-Multiple `quantize_decimal` & GET-Only Exponential Backoff)

### 8.1 Zero Mathematical Deviation & Minimum Scope Invariant
- All frozen mathematical parameters in `EngineConfig` and all modules under `math/`, `engine/`, `domain/`, and `app/runner.py` remain strictly unaltered; all `52` existing tests across `7` suites continue passing intact.
- Phase 1.2 scope is strictly bounded to `implementation_plan.md`, `src/bocpd_kalman_ntz/infra/bybit_v5_client.py`, `tests/test_phase12_quantize_and_retry.py`, `DOCS/PHASE_1_2_QUANTIZE_AND_RETRY_REPORT.md`, and `DOCS/INDEX.md` (UTF-8 without BOM, LF-only, inward hexagonal boundary preserved).

### 8.2 Exact Step-Multiple `quantize_decimal(value, step, rounding)` Contract (`infra/bybit_v5_client.py`)
- **Root Cause Eliminated:** Python `Decimal.quantize(step)` operates solely on the exponent of `step` and ignores non-`10^k` mantissas and trailing zeros (`Decimal("0.10")` has exponent `-2`, causing `Decimal("62141.68").quantize(Decimal("0.10"), rounding=ROUND_UP)` to emit `"62141.68"` instead of `"62141.7"`, and `Decimal("100.01")` with `step=Decimal("0.05")` to remain `"100.01"` instead of `"100.05"`).
- **Exact Semantics:**
  - Validate `value.is_finite()` and `step.is_finite() and step > 0` (`NumericalInstabilityError` otherwise).
  - Normalize step: `norm_step = step.normalize()`; if `norm_step.as_tuple().exponent` is an integer `> 0`, re-quantize via `norm_step = norm_step.quantize(Decimal("1"))` to prevent scientific notation (`1E+1`).
  - Compute exact multiples of `norm_step`:
    - When `value >= 0` and `rounding in (ROUND_DOWN, ROUND_UP)`: compute `units = value // norm_step` and `rem = value - units * norm_step`; if `rounding == ROUND_UP and rem > 0`: increment `units += 1`; return `units * norm_step`.
    - For negative values or other rounding modes: compute `units = (value / norm_step).to_integral_value(rounding=rounding)` and return `units * norm_step`.
  - If the result exponent is an integer `> 0`, normalize with `.quantize(Decimal("1"))` so outputs such as `Decimal("120")` never format in scientific notation (`1.2E+2`).
  - Canonical verification vectors: `(Decimal("62141.68"), Decimal("0.10"), ROUND_UP) == Decimal("62141.7")`, `(Decimal("56075.3239"), Decimal("0.10"), ROUND_UP) == Decimal("56075.4")`, `(Decimal("100.01"), Decimal("0.05"), ROUND_UP) == Decimal("100.05")`, `(Decimal("123.4"), Decimal("10"), ROUND_DOWN) == Decimal("120")`.

### 8.3 Bounded GET-Only Exponential Backoff & Per-Attempt HMAC Re-Signing (`infra/bybit_v5_client.py`)
- **Backward-Compatible Constructor Extensions on `BybitV5Client`:**
  - `max_get_retries: int = 3` (validated non-`bool` integer `>= 0`; `RiskGateViolationError` otherwise).
  - `retry_base_delay_sec: float = 1.0` (validated non-`bool`, finite, `>= 0.0`; `RiskGateViolationError` otherwise).
  - `sleep_fn: Callable[[float], None] = time.sleep` (used for both `request_pause_seconds` and exponential retry backoff).
- **Strict GET-Only Retry & Zero-POST-Retry Invariant in `_request_json`:**
  - If `method.upper() != "GET"` (including `POST /v5/order/create` and `POST /v5/position/trading-stop`): strictly `1` attempt and `0` sleeps (never retried under any transient error to eliminate double-execution risk).
  - If `method.upper() == "GET"`: up to `1 + max_get_retries` attempts (`4` attempts total by default).
  - **Retryable GET Conditions ONLY:**
    1. `httpx.TransportError` (including `httpx.TimeoutException` / `httpx.ReadTimeout`).
    2. HTTP status `429` or `500 <= status_code < 600`.
    3. JSON `retCode == 10006` (Bybit rate limit / `"Too many visits"`).
  - **Exponential Backoff:** Before retry after failed attempt `attempt` (`0, 1, 2`), call `sleep_fn(retry_base_delay_sec * (2 ** attempt))` (`1.0s`, `2.0s`, `4.0s` default).
  - **Per-Attempt HMAC Re-Signing:** When `signed=True`, regenerate `timestamp_ms` from `time.time()` and rebuild `sign_bybit_v5_request(...)` inside the attempt loop on every GET retry so `bybit_recv_window_ms = 5000` never expires across sleeps.
  - **Non-Retryable & Exhaustion Handling:** Non-transient HTTP statuses (`400`/`401`/`403`/`404`), malformed JSON, or non-`10006` Bybit `retCode` errors (`10001`/`10003`/`10004`) fail immediately after `1` attempt with `ExchangeProtocolError`; exhausting `1 + max_get_retries` GET attempts raises `ExchangeProtocolError` reporting exact error details and attempt count.

### 8.4 Phase 1.2 Disjoint File Ownership Table

| Agent | Role | Exclusive File Ownership |
| :--- | :--- | :--- |
| **Agent 0** | Lead Architect & Contract Lock | `implementation_plan.md` |
| **Agent 1** | `BybitV5Client` Hardening | `src/bocpd_kalman_ntz/infra/bybit_v5_client.py` |
| **Agent 2** | Adversarial QA & Verification | `tests/test_phase12_quantize_and_retry.py` |
| **Agent 3** | Forensic Technical Scribe | `DOCS/PHASE_1_2_QUANTIZE_AND_RETRY_REPORT.md`, `DOCS/INDEX.md` |

---

## 9. Phase 1.3 Contract Addendum (5-Year OOS Discrete Small-Capital & Monthly DCA Audit)

### 9.1 Zero-Deviation & Reuse Scope
- **Frozen Live Engine Invariant:** All modules under `src/bocpd_kalman_ntz/domain/`, `src/bocpd_kalman_ntz/math/`, `src/bocpd_kalman_ntz/engine/`, `src/bocpd_kalman_ntz/infra/` (including `bybit_v5_client.py` and `sqlite_store.py`), `src/bocpd_kalman_ntz/app/runner.py`, `app/backtest_walkforward.py`, `app/phase05_ablation.py`, `app/phase06_long_horizon_audit.py`, and all 67 existing tests across 8 suites remain strictly unmodified.
- **Read-Only Caches & Reuse:** `data/market_cache.sqlite` and `data/market_cache_5y.sqlite` remain strictly read-only. `app/discrete_capital_audit.py` reuses `load_aligned_market_data`, `precompute_ablation_inputs`, `audit_data_coverage`, `apply_ntz_control`, `compute_hard_stop_price`, `quantize_decimal`, and `effective_min_notional_usdt` while strictly respecting the inward hexagonal boundary (`app -> engine/infra -> math -> domain`).

### 9.2 Verified Live Bybit Linear Instrument Specifications (`2026-12-03`)
Matches `instrument_specs` persisted in `data/market_cache_5y.sqlite`:
- `BTCUSDT`: `qty_step=Decimal("0.001")`, `min_order_qty=Decimal("0.001")`, `tick_size=Decimal("0.10")`, `min_notional_value=Decimal("5")`, `max_order_qty=Decimal("1500.000")`, `funding_interval_minutes=480`.
- `ETHUSDT`: `qty_step=Decimal("0.01")`, `min_order_qty=Decimal("0.01")`, `tick_size=Decimal("0.01")`, `min_notional_value=Decimal("5")`, `max_order_qty=Decimal("10000.00")`, `funding_interval_minutes=480`.
- `SOLUSDT`: `qty_step=Decimal("0.1")`, `min_order_qty=Decimal("0.1")`, `tick_size=Decimal("0.010")`, `min_notional_value=Decimal("5")`, `max_order_qty=Decimal("96000.0")`, `funding_interval_minutes=480`.

### 9.3 Exact 4H Bar Discrete Execution, NAV-Share TWR, and XIRR Accounting
- **Warmup (`t < config.wf_warmup_bars`, `0..539`):** Evolves `sigma_w_sq` and `prev_target_weights` via `apply_ntz_control` with `prev_weights = 0.0`, identical to Phase 0.6.
- **Continuous OOS Loop (`t = wf_warmup_bars .. num_bars - 1`, `10,409` bars `2022-03-03 08:00 UTC` open / `12:00 UTC` close to `2026-12-02 04:00 UTC` close):**
  1. **Intrabar Catastrophe Hard Stop & Funding:** Prior active discrete position `qty[sym]` checks `curr_bar.low <= stop_p` (Long, exit `min(open, stop_p)`) or `curr_bar.high >= stop_p` (Short, exit `max(open, stop_p)`), where `stop_p` is `compute_hard_stop_price(prev_close, sigma_{t-1}, sign, config)` quantized with Phase 1.2 `quantize_decimal` (`tick_size`, `ROUND_DOWN` Long / `ROUND_UP` Short). Computes linear perpetual PnL `q * (exit_or_close - prev_close)`, stop exit fee `|q| * exit_p * c_eff`, and settled funding `-(q * prev_close) * funding_rate` (skipping funding at `close_time_ms` when stopped intrabar, identical to Phase 0.6).
  2. **Monthly UTC Deposit & Anti-Alpha-Falso NAV Unitization:** Triggered at the first 4H bar close whose UTC `(year, month)` differs from the previous OOS bar's `close_time_ms` UTC `(year, month)` (`57` monthly injections from `2022-04-01 00:00 UTC` to `2026-12-01 00:00 UTC` on the 5Y cache). Deposit buys NAV shares at `nav_pre_deposit = equity_pre_deposit / shares_prev` (`shares += deposit / nav_pre_deposit`, `equity_after_deposit = equity_pre_deposit + deposit`), strictly preserving deposit-neutral TWR bar returns.
  3. **Mark-to-Market Live Weights:** `live_w[sym] = (float(qty[sym]) * close_t[sym]) / equity_after_deposit` (identical to `app/runner.py`).
  4. **NTZ Decision & Discrete Order Quantization:** Invokes `apply_ntz_control` with `prev_weights = live_w`. For each symbol where `action != RebalanceAction.HOLD_NTZ`, computes `target_signed_qty = (equity_dec * target_w_dec) / close_dec` (explicit `Decimal("0")` when `abs(final_w) <= flat_weight_eps`), builds rebalance leg(s) mirroring `runner.py` (`close` if target flat, `[close, open]` on sign flip, single `delta_qty` otherwise), and quantizes each leg via `quantize_decimal(min(raw_qty, spec.max_order_qty), spec.qty_step, ROUND_DOWN)` checking `q_qty >= spec.min_order_qty` and `q_qty * close_dec >= spec.min_notional_value`. If rejected (`None`), increments `skipped_below_min_count` and preserves prior discrete `qty` unchanged (zero fractional positions); if accepted, updates signed `qty`, deducts `float(q_qty) * close_t * c_eff` from equity, and increments `rebalance_orders_executed`.
  5. **Bar TWR Return & Next-Bar Quantized Stop:** `twr_ret[t] = (nav_end / nav_prev) - 1.0` where `nav_end = equity_end / shares_after_deposit`. Computes next-bar quantized hard stop for each symbol with non-zero actual discrete `qty`.
  6. **MWR / XIRR Annualization:** Safeguarded Newton-Bisection root finder over exact cashflows `[(open_time_ms[wf_warmup_bars], -initial_capital), (close_time_ms[dep_t], -monthly_dca), ..., (close_time_ms[-1], +final_equity)]` using `ACT/365F` (`365.0 * 86_400_000 ms/year`, matching `bars_per_year * interval_ms`).

### 9.4 Mandatory 6-Scenario Matrix + Capital Sweep (`$500..$6,000`)
Over the identical 5-year OOS window:
1. `S0_CONTINUOUS`: Continuous control (`BTCUSDT/ETHUSDT/SOLUSDT`, `$2,000` + `$100/mo` NAV-unitized over exact Phase 0.6 `A1` continuous weights, zero lot restriction -> TWR matches Phase 0.6 `A1`).
2. `S1_2000_DCA100_3PAIRS`: `$2,000` initial + `$100/mo`, `BTCUSDT/ETHUSDT/SOLUSDT`, discrete Bybit lots.
3. `S2_2000_NODCA_3PAIRS`: `$2,000` initial + `$0/mo`, `BTCUSDT/ETHUSDT/SOLUSDT`, discrete Bybit lots.
4. `S3_2000_DCA100_ETH_SOL`: `$2,000` initial + `$100/mo`, `ETHUSDT/SOLUSDT` only (`replace(config, symbols=("ETHUSDT", "SOLUSDT"))` over the exact same aligned timestamps), discrete Bybit lots.
5. `B1_RISK_FREE_4_5`: `$2,000` initial + `$100/mo` compounded at `4.5%` annual (`r_bar = 1.045**(1/2190) - 1`).
6. `B2_SPOT_DCA_EW`: `$2,000` initial + `$100/mo` passive equal-weight Spot DCA (`1/3 BTC, 1/3 ETH, 1/3 SOL`, `0.10%` buy fee, zero leverage/funding).
- **Capital Sweep:** `$500, $1,000, $2,000, $4,000, $6,000` for `3PAIRS` (`+$100/mo DCA` and `$0/mo NODCA`), each evaluated against matched `B1(C, dca)` and `S0` to determine `min_viable_capital_dca100_usdt` and `min_viable_capital_nodca_usdt`.

### 9.5 Formal Verdict Criteria (`Phase13VerdictCode`)
- **Viability Predicate for candidate `X` vs `(S0, B1)`:**
  - `X.twr_sharpe >= 0.75`
  - `X.net_pnl_usdt > B1.net_pnl_usdt`
  - `X.twr_max_drawdown <= 0.15`
  - `X.twr_sharpe >= 0.70 * S0.twr_sharpe`
- **Priority Order:**
  1. `GO_3PAIRS`: `S1` satisfies all 4 viability criteria.
  2. `GO_ETH_SOL_ONLY`: `S1` fails, `S3` satisfies all 4 viability criteria, AND `S3.twr_sharpe > S1.twr_sharpe` AND `S3.net_pnl_usdt > S1.net_pnl_usdt`.
  3. `NO_GO_UNDERCAPITALIZED`: all other outcomes (reports minimum viable capital from `$500..$6,000` sweep).

### 9.6 Phase 1.3 Disjoint File Ownership Table

| Artifact / Module | Role |
| :--- | :--- |
| `implementation_plan.md` | Section 9 Phase 1.3 architectural & mathematical contract lock |
| `src/bocpd_kalman_ntz/app/discrete_capital_audit.py` | Discrete capital & DCA simulation engine, NAV TWR, XIRR, baselines, capital sweep & verdict evaluator |
| `scripts/run_phase13_discrete_2000.py` | Executable CLI running the 5Y cache audit and persisting compact JSON output |
| `tests/test_phase13_discrete_capital_audit.py` | Adversarial & invariant test suite (TWR neutrality, XIRR accuracy, discrete min-lot blocking, `$10M` asymptotic parity, all verdict branches, stop-out tick quantization) |
| `DOCS/artifacts/phase13_discrete_2000_results.json` | Compact aggregated JSON metrics artifact from the 5Y OOS run |
| `DOCS/PHASE_1_3_DISCRETE_2000_AUDIT_REPORT.md` | Forensic Phase 1.3 closure report & full tables |
| `DOCS/INDEX.md` | Documentation hub updated with Phase 1.3 modules, test count & snapshot |

---

## 10. Phase 1.4 Contract Addendum (Small-Capital `$250`/`$500`/`$1,000` & Low-Lot Altcoin Universes 5Y OOS Audit)

### 10.1 Zero-Deviation, Reuse & Isolated Cache Scope
- **Protected Live Engine & Base Caches:** `src/bocpd_kalman_ntz/domain/`, `src/bocpd_kalman_ntz/math/`, `src/bocpd_kalman_ntz/engine/`, `src/bocpd_kalman_ntz/infra/`, `src/bocpd_kalman_ntz/app/runner.py`, `data/market_cache.sqlite`, `data/market_cache_5y.sqlite` (SHA-256 `6E9114912DC5F45F7B7A176F17DBCEB97914DEA4DD2A12067A0C875FA3F2A40F`), and all 73 existing tests across 9 suites remain strictly unmodified.
- **Backward-Compatible Extension in `app/discrete_capital_audit.py`:** Adds `mean_gross_leverage: float = 0.0` at the end of `ScenarioAuditMetrics`, `_finalize_scenario_output`, and `_metrics_to_dict`, plus optional `slippage_multiplier: float = 1.0` on `simulate_continuous_control` and `simulate_discrete_engine` (execution-only slippage multiplier; frozen `EngineConfig` signals and `apply_ntz_control` remain identical ex-ante). All Phase 1.3 callers and outputs at default `slippage_multiplier=1.0` remain bitwise invariant.
- **Isolated 5-Year Altcoin Cache:** Downloads real Bybit Linear 4H closed klines, settled funding history, and live `instruments-info` (`GET` only, zero credentials) into `data/market_cache_5y_alts.sqlite` (covered by `data/*.sqlite` in `.gitignore`; never committed).

### 10.2 Pre-Registered Candidate Pool, Microstructure Equations & Coverage Eligibility
- **Pre-Registered Candidate Pool:**
  `CANDIDATE_POOL = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "LINKUSDT", "LTCUSDT", "ADAUSDT", "DOGEUSDT", "AVAXUSDT")`.
- **Verified Live Bybit Linear Instrument Specs (`2026-12-03`, `funding_interval_minutes=480`, `min_notional_value=5`):**
  - `BTCUSDT` (`qty_step=0.001`, `tick_size=0.10`), `ETHUSDT` (`qty_step=0.01`, `tick_size=0.01`), `SOLUSDT` (`qty_step=0.1`, `tick_size=0.010`), `XRPUSDT` (`qty_step=0.1`, `tick_size=0.0001`), `LINKUSDT` (`qty_step=0.1`, `tick_size=0.001`), `LTCUSDT` (`qty_step=0.1`, `tick_size=0.01`), `ADAUSDT` (`qty_step=1`, `tick_size=0.0001`), `DOGEUSDT` (`qty_step=1`, `tick_size=0.00001`), `AVAXUSDT` (`qty_step=0.1`, `tick_size=0.001`).
- **Microstructure Diagnostics per Candidate $i$ at Last Close $P_i$ and Capital $E \in \{250, 500, 1000\}$ (plus `$2,000` ref):**
  - Effective minimum notional: $N_{\min,i}(P_i) = \max(\text{effective\_min\_notional\_usdt}(\text{spec}_i, P_i),\; \text{min\_order\_qty}_i \cdot P_i)$.
  - Minimum weight quantum: $\alpha_i(E) = N_{\min,i}(P_i) / E$.
  - NTZ quantization blocking ratio: $\rho_i(E) = \alpha_i(E) / \delta_{\max}$ with frozen $\delta_{\max} = 0.15$.
  - 5Y annualized volatility: $\sigma_{\text{ann},i} = \text{std}_{\text{ddof}=1}(\ln(C_t / C_{t-1})) \sqrt{2190}$.
  - Universe mean off-diagonal pairwise correlation: $\bar{\rho}_{\text{pair}}(U)$ computed over OOS 4H log returns (`bar >= wf_warmup_bars`).
- **Strict Coverage Eligibility & Deterministic Fallback:**
  - Every symbol in a resolved universe MUST have `missing_bars_count == 0` over the common aligned 5Y grid (`>= 10,000` OOS bars after `wf_warmup_bars = 540`).
  - If any pre-registered symbol fails coverage, discard explicitly with recorded reason and replace sequentially from `FALLBACK_PRIORITY = ("ADAUSDT", "DOGEUSDT", "AVAXUSDT")` without data-mining or improvisation.

### 10.3 Frozen Pre-Registered 5 Universes (`M = 5`, Anti-Data-Mining)
1. `U0_MAJORS`: `("BTCUSDT", "ETHUSDT", "SOLUSDT")` (control)
2. `U1_FLOOR5_3P`: `("SOLUSDT", "XRPUSDT", "LINKUSDT")`
3. `U2_BTC_PROXY_3P`: `("LTCUSDT", "SOLUSDT", "XRPUSDT")`
4. `U3_FLOOR5_4P`: `("SOLUSDT", "XRPUSDT", "LINKUSDT", "ADAUSDT")` (fallback priority: `DOGEUSDT`, then `AVAXUSDT`)
5. `U4_ETH_ANCHOR_3P`: `("ETHUSDT", "SOLUSDT", "XRPUSDT")`

### 10.4 Experimental Matrix, Friction Profiles & Ledoit-Wolf HAC with Holm-Bonferroni (`M = 5`)
- **Initial Capitals:** `$250`, `$500`, `$1,000` (plus `$2,000` Phase 1.3 reference).
- **Monthly DCA Regimes:** `NODCA ($0/mo)`, `DCA50 ($50/mo)`, `DCA100 ($100/mo)`.
- **Execution Friction Profiles (`slippage_multiplier` applied purely at execution; signals & NTZ unchanged):**
  - `base`: `taker_fee_rate (5.5 bps) + 1.0 * slippage_rate (2.5 bps) = 8.0 bps/side`.
  - `alt_stress`: `taker_fee_rate (5.5 bps) + 2.5 * slippage_rate (6.25 bps) = 11.75 bps/side`.
- **Matched Baselines:** `B1_RISK_FREE_4_5` (`4.5%` annualized) and `B2_SPOT_DCA_EW` (equal-weight unleveraged spot DCA on that exact universe's symbols, `0.10%` buy fee).
- **Multiple-Hypothesis Inference (`M = 5`):** Within each `(capital, dca, friction)` slice, compute paired Ledoit-Wolf (2008) Bartlett HAC Sharpe tests (`ledoit_wolf_sharpe_hac_test`) for `U_k vs B2_SPOT_DCA_EW` and `U_k vs U0_MAJORS`, and adjust raw p-values via **Holm-Bonferroni** step-down procedure (`p_adj[j] = min(1.0, max_{r <= j} (M - r) * p_sorted[r])`, `M = 5`).

### 10.5 Deterministic Cell Verdict Rules (`Phase14CellVerdict`)
Evaluated per `(universe, capital, dca)` cell against matched `B1` and continuous control `S0(universe, friction)`:
- **5 Criteria per Friction Profile (`base`, `alt_stress`):**
  1. `sharpe_ge_0_85`: `twr_sharpe >= 0.85`
  2. `beats_b1_pnl`: `net_pnl_usdt > B1.net_pnl_usdt`
  3. `max_dd_le_0_15`: `twr_max_drawdown <= 0.15`
  4. `skip_rate_le_0_35`: `skipped_below_min_rate <= 0.35`
  5. `retention_ge_0_75`: `(twr_sharpe / S0.twr_sharpe) >= 0.75` (0.0 if `S0.twr_sharpe <= eps`)
- **Priority Order:**
  1. `GO_SMALL_CAP`: passes all 5 criteria in **both** `base` and `alt_stress`.
  2. `CONDITIONAL_MICROSTRUCTURE_ONLY`: passes the 4 core economic/risk criteria in `base` (`sharpe_ge_0_85`, `beats_b1_pnl`, `max_dd_le_0_15`, `retention_ge_0_75`), but fails `alt_stress` or has `base.skipped_below_min_rate > 0.35`.
  3. `NO_GO`: fails core criteria in `base` or does not beat `B1`.

### 10.6 Phase 1.4 Disjoint File Ownership Table

| Agent | Role | Exclusive File Ownership |
| :--- | :--- | :--- |
| **Agent 0** | Integrator & Contract Lock | `implementation_plan.md`, `src/bocpd_kalman_ntz/app/discrete_capital_audit.py` |
| **Agent 1** | Multi-Universe Data & Audit Engine | `src/bocpd_kalman_ntz/app/small_cap_universe_audit.py`, `scripts/run_phase14_small_cap_alts.py`, `DOCS/artifacts/phase14_small_cap_alts_results.json` |
| **Agent 2** | Adversarial Offline QA Engineer | `tests/test_phase14_small_cap_universe_audit.py` |
| **Agent 3** | Forensic Technical Scribe | `DOCS/PHASE_1_4_SMALL_CAP_ALT_UNIVERSES_REPORT.md`, `DOCS/INDEX.md` |
