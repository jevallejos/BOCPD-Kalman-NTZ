# BOCPD-Kalman-NTZ — Phase 0 Forensic Closure Report

**Engine Version:** `0.1.0`  
**Target Universe:** Bybit Linear Perpetuals (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`), `240` (4H) horizon  
**Evaluation Window:** `2023-12-03 04:00 UTC` to `2026-12-02 00:00 UTC` (`6,569` aligned bars; `5,735` purged OOS bars across `7` folds)  
**Audit Date:** `2026-12-02`  
**Phase 0 Verdict:** **PASS** (Research & Falsification Gate cleared; software frozen at `dry_run=True` for Phase 1 Bybit Demo Paper Soak)

---

## 1. Executive Verdict & Scope

### 1.1 Honest Phase 0 Falsification Verdict

The Phase 0 purged walk-forward falsification gate evaluated `BOCPD-Kalman-NTZ` out-of-sample across three years of real Bybit 4H perpetual klines and real settled historical funding rates (`data/market_cache.sqlite`) against a strictly causal trend-following benchmark (`Baseline Shadow: Donchian 20/10 + Dual-EMA 12/48` sharing identical volatility targeting, shrinkage covariance, and leverage bounds) and passive equal-weight `Buy & Hold`.

Across the `5,735` purged out-of-sample (OOS) bars (`7` non-overlapping folds separated by `42`-bar purge gaps after a `540`-bar initial warmup), the underlying spot market suffered severe net drawdowns (`BTCUSDT: -12.63%`, `ETHUSDT: -57.67%`, `SOLUSDT: -50.34%`). Under base Bybit VIP 0 transaction friction ($5.5\text{ bps}$ taker fee + $2.5\text{ bps}$ modeled slippage = $8.0\text{ bps/side}$), `BOCPD-Kalman-NTZ` (`lambda_haz=60`) delivered:

- **+9.24% CAGR**, **1.27 Sharpe**, **2.12 Sortino**, **6.31% MaxDD**, and **1.46 Calmar**.
- **87.6% NTZ Hold Rate**, compressing turnover to **26.19x/year** (`2,185` rebalance trades, `209.5 bps/year` fee/slippage drag, `-0.62%` cumulative net funding return) with **59** intra-bar catastrophe hard-stop executions.
- **Cost-Stress Resilience (`+3 bps/side` = $11.0\text{ bps/side}$):** Retained **+8.64% CAGR**, **1.19 Sharpe**, **1.98 Sortino**, **6.62% MaxDD**, and **1.31 Calmar** ($93.5\%$ CAGR retention; $93.7\%$ Sharpe retention).
- **Hyperparameter Plateau Stability ($\lambda_{\text{haz}} \in \{40, 60, 90\}$):** Smooth monotonic behavior rather than a spiky local peak (`lambda=40`: **+8.12% CAGR**, **1.19 Sharpe**, **5.86% MaxDD**; `lambda=60`: **+9.24% CAGR**, **1.27 Sharpe**, **6.31% MaxDD**; `lambda=90`: **+9.86% CAGR**, **1.30 Sharpe**, **6.52% MaxDD**).
- **Benchmark Dominance:** Outperformed `Baseline Shadow (base)` (**-0.26% CAGR**, **0.10 Sharpe**, **22.14% MaxDD**, **131.97x/year turnover**, **1,055.7 bps/year cost drag**, **15,958 trades**) and `Baseline Shadow (+3 bps/side)` (**-4.14% CAGR**, **-0.09 Sharpe**, **25.89% MaxDD**), as well as `Buy & Hold` (**-23.62% CAGR**, **-0.16 Sharpe**, **65.60% MaxDD**).

**Candid Negative Findings & Caveats:**
1. **Two Negative OOS Folds:** Fold 3 (`2025-01-17` to `2025-06-16`: `-1.44%` total return, `-3.48%` CAGR, `-0.69` Sharpe during cross-asset divergence where `BTCUSDT` rose `+4.81%` while `ETHUSDT` fell `-23.60%` and `SOLUSDT` fell `-26.31%`) and Fold 7 (`2026-10-07` to `2026-12-02`, `335` bars: `-0.46%` total return, `-2.99%` CAGR, `-0.43` Sharpe during a synchronized `-29.07%` to `-38.71%` market selloff) ended negative.
2. **Sub-Target Realized Volatility:** Realized OOS portfolio annualized volatility was **7.16%** (mean ex-ante volatility **4.44%**, mean gross leverage **0.1220**) against the **20.0%** `sigma_target` risk budget ceiling, reflecting conservative `tanh(t_stat / 1.5)` drift shrinkage and wide median cubic NTZ half-widths (`0.15000`).
3. **Zero Live Demo Auth Execution Yet:** Live authenticated endpoints on `https://api-demo.bybit.com` have not yet been exercised (`httpx.MockTransport` and unauthenticated public dry-run only; Section 6 defines the Phase 1 Go/No-Go checklist prior to unlocking `--confirm-demo-orders`).

### 1.2 Complete Repository File Inventory

All line counts, byte sizes, and encodings below were measured directly on disk (excluding `.venv/`, `.git/`, `data/`, caches, and `.egg-info`):

| File Path | Hexagonal Layer | Lines | Bytes | Role |
| :--- | :--- | ---: | ---: | :--- |
| [implementation_plan.md](../implementation_plan.md) | Specification | 150 | 13,380 | Pre-flight architecture & frozen contract baseline |
| [pyproject.toml](../pyproject.toml) | Build / Tooling | 54 | 1,127 | Dependencies, `pytest`, `ruff`, and `mypy --strict` configuration |
| [verify_gates.ps1](../scripts/verify_gates.ps1) | QA / Gates | 372 | 13,277 | 5-gate verification script (UTF-8/LF, AST, ruff, mypy, pytest) |
| [.editorconfig](../.editorconfig) | Tooling | 9 | 146 | UTF-8, LF, 4-space indentation rules |
| [.env.example](../.env.example) | Config Template | 10 | 372 | Template Bybit Demo & SQLite/JSONL paths |
| [.gitattributes](../.gitattributes) | VCS Config | 8 | 145 | LF enforcement for text/code artifacts |
| [.gitignore](../.gitignore) | VCS Config | 17 | 210 | Excludes `.venv`, caches, `.env`, `data/*.sqlite` |
| [__init__.py](../src/bocpd_kalman_ntz/__init__.py) | Package Root | 5 | 82 | Exposes `__version__ = "0.1.0"` |
| [domain/__init__.py](../src/bocpd_kalman_ntz/domain/__init__.py) | `domain` | 61 | 1,391 | Domain public API exports |
| [domain/config.py](../src/bocpd_kalman_ntz/domain/config.py) | `domain` | 233 | 9,860 | Frozen `EngineConfig` with finite & invariant guards |
| [domain/errors.py](../src/bocpd_kalman_ntz/domain/errors.py) | `domain` | 34 | 1,087 | 4 explicit domain exception subclasses |
| [domain/ports.py](../src/bocpd_kalman_ntz/domain/ports.py) | `domain` | 90 | 2,767 | `MarketDataPort`, `ExecutionPort`, `StateStorePort` Protocols |
| [domain/types.py](../src/bocpd_kalman_ntz/domain/types.py) | `domain` | 251 | 5,981 | Pure stdlib frozen dataclasses & enums (`OrderIntent` without take-profit) |
| [math/__init__.py](../src/bocpd_kalman_ntz/math/__init__.py) | `math` | 27 | 637 | Math layer public exports |
| [math/volatility.py](../src/bocpd_kalman_ntz/math/volatility.py) | `math` | 128 | 4,612 | Causal winsorized EWMA volatility & `safe_log_return` |
| [math/bocpd.py](../src/bocpd_kalman_ntz/math/bocpd.py) | `math` | 253 | 10,129 | Log-space conjugate NIG BOCPD & `L_max=250` tail absorption |
| [math/kalman_trend.py](../src/bocpd_kalman_ntz/math/kalman_trend.py) | `math` | 140 | 5,913 | BOCPD-coupled 2D Kalman trend filter with Huber & Joseph update |
| [engine/__init__.py](../src/bocpd_kalman_ntz/engine/__init__.py) | `engine` | 31 | 793 | Engine layer public exports |
| [engine/portfolio_ntz.py](../src/bocpd_kalman_ntz/engine/portfolio_ntz.py) | `engine` | 473 | 17,767 | Shrinkage covariance, risk budget, cubic NTZ, `3x` friction gate, hard stop |
| [engine/baseline_shadow.py](../src/bocpd_kalman_ntz/engine/baseline_shadow.py) | `engine` | 140 | 5,105 | Causal Donchian 20/10 + Dual-EMA 12/48 benchmark |
| [infra/__init__.py](../src/bocpd_kalman_ntz/infra/__init__.py) | `infra` | 15 | 345 | Infrastructure public exports |
| [infra/bybit_v5_client.py](../src/bocpd_kalman_ntz/infra/bybit_v5_client.py) | `infra` | 862 | 32,463 | Bybit V5 market/demo client, HMAC-SHA256 signer, `Decimal` quantizer |
| [infra/sqlite_store.py](../src/bocpd_kalman_ntz/infra/sqlite_store.py) | `infra` | 497 | 19,606 | SQLite WAL snapshot persistence with SHA-256 & JSONL forensic log |
| [app/__init__.py](../src/bocpd_kalman_ntz/app/__init__.py) | `app` | 3 | 116 | Application layer package marker |
| [app/backtest_walkforward.py](../src/bocpd_kalman_ntz/app/backtest_walkforward.py) | `app` | 1,137 | 41,046 | Purged walk-forward simulation & SQLite historical cache |
| [app/runner.py](../src/bocpd_kalman_ntz/app/runner.py) | `app` | 608 | 21,564 | Live/Demo 4H bar-close runner & reconciliation loop |
| [test_bybit_adapter_mocks.py](../tests/test_bybit_adapter_mocks.py) | `tests` | 487 | 16,903 | Adapter signing, kline filtering, Decimal rounding, HTTP/SQLite tests |
| [test_causality_no_lookahead.py](../tests/test_causality_no_lookahead.py) | `tests` | 287 | 11,263 | Prefix invariance under future corruption & causal `z_t` verification |
| [test_math_invariants.py](../tests/test_math_invariants.py) | `tests` | 246 | 10,079 | Student-$t$ parity, 10k stress, $\pm 25\sigma$ BOCPD, Joseph PSD & Huber tests |
| [test_ntz_friction_guard.py](../tests/test_ntz_friction_guard.py) | `tests` | 311 | 12,452 | Cubic NTZ bounds, zero-order invariance, `3x` gate, `RISK_CLAMP`, hard stops |

*(In addition, this documentation layer adds [DOCS/INDEX.md](./INDEX.md) and [DOCS/PHASE_0_CLOSURE_REPORT.md](./PHASE_0_CLOSURE_REPORT.md).)*

---

## 2. Mathematical & Physical Specification Audit

### 2.1 Subsystem Equations

#### (1) Causal Winsorized EWMA Volatility (`math/volatility.py`)

For strictly positive close prices $P_t, P_{t-1} > 0$ guarded by $\varepsilon = 10^{-12}$:

$$
r_t = \ln\!\left(\frac{\max(P_t, \varepsilon)}{\max(P_{t-1}, \varepsilon)}\right)
$$

Standardization uses strictly the **prior** bar volatility $\sigma_{t-1}$ (seeded at $\sigma_0 = \sigma_{\text{init}} = 0.015$ on bar $0$):

$$
z_t = \frac{r_t}{\sigma_{t-1}}, \qquad \tilde{r}_t = \operatorname{clip}\!\left(r_t,\; -z_{\text{clip}} \sigma_{t-1},\; +z_{\text{clip}} \sigma_{t-1}\right), \quad z_{\text{clip}} = 5.0
$$

$$
\sigma_t^2 = \max\!\left(\sigma_{\min}^2,\; (1 - \alpha_\sigma)\sigma_{t-1}^2 + \alpha_\sigma \tilde{r}_t^2\right), \qquad \alpha_\sigma = \frac{2}{N_\sigma + 1} = \frac{2}{43}, \qquad \sigma_{\min} = 10^{-4}
$$

#### (2) Conjugate Normal-Inverse-Gamma BOCPD (`math/bocpd.py`)

With Normal-Inverse-Gamma (NIG) prior $(\mu_0, \kappa_0, \alpha_0, \beta_0) = (0.0, 0.5, 2.0, 2.0)$, constant hazard $H = 1 / \lambda_{\text{haz}}$ ($\lambda_{\text{haz}} = 60.0$), and truncation horizon $L_{\max} = 250$:

For each run-length bin $\ell \in \{0, \dots, m_t\}$ with NIG hyperparameters $(\mu_\ell, \kappa_\ell, \alpha_\ell, \beta_\ell)$, the Student-$t$ marginal predictive density has degrees of freedom $\nu_\ell = 2\alpha_\ell$, squared scale $s_\ell^2 = \frac{2\beta_\ell(\kappa_\ell + 1)}{\kappa_\ell}$ (where the `scipy.stats.t` scale parameter satisfies $\text{scale}_\ell^2 = \frac{\beta_\ell(\kappa_\ell + 1)}{\alpha_\ell \kappa_\ell} = \frac{s_\ell^2}{\nu_\ell}$), and exact log predictive density:

$$
\ln p(z_t \mid \ell) = \ln\Gamma\!\left(\alpha_\ell + \tfrac{1}{2}\right) - \ln\Gamma(\alpha_\ell) - \frac{1}{2}\ln\!\left(\pi s_\ell^2\right) - \left(\alpha_\ell + \tfrac{1}{2}\right)\ln\!\left(1 + \frac{(z_t - \mu_\ell)^2}{s_\ell^2}\right)
$$

The joint log-probabilities grow surviving runs and accumulate the changepoint bin $\ell = 0$ purely via `logsumexp`:

$$
\ln \tilde{p}_{\text{growth}}(\ell + 1) = \ln p_{t-1}(\ell) + \ln p(z_t \mid \ell) + \ln(1 - H)
$$

$$
\ln \tilde{p}_{\text{cp}}(0) = \operatorname{logsumexp}_{\ell}\!\left(\ln p_{t-1}(\ell) + \ln p(z_t \mid \ell) + \ln H\right)
$$

Surviving sufficient statistics update by exact NIG conjugacy, while bin $\ell = 0$ resets to prior $(\mu_0, \kappa_0, \alpha_0, \beta_0)$:

$$
\kappa_{\ell+1}' = \kappa_\ell + 1, \quad \mu_{\ell+1}' = \frac{\kappa_\ell \mu_\ell + z_t}{\kappa_{\ell+1}'}, \quad \alpha_{\ell+1}' = \alpha_\ell + \frac{1}{2}, \quad \beta_{\ell+1}' = \beta_\ell + \frac{\kappa_\ell (z_t - \mu_\ell)^2}{2\kappa_{\ell+1}'}
$$

When the bin count exceeds $L_{\max} + 1 = 251$, all tail bins $\ell \ge L_{\max}$ are absorbed into slot $L_{\max}$ via log-space mass summation and normalized tail moment matching:

$$
\ln \tilde{p}_{L_{\max}}^{\text{merged}} = \operatorname{logsumexp}_{\ell \ge L_{\max}} \ln \tilde{p}_\ell, \qquad w_\ell^{\text{tail}} = \frac{\exp(\ln \tilde{p}_\ell - \ln \tilde{p}_{L_{\max}}^{\text{merged}})}{\sum_{j \ge L_{\max}} \exp(\ln \tilde{p}_j - \ln \tilde{p}_{L_{\max}}^{\text{merged}})}, \qquad \theta_{L_{\max}}^{\text{merged}} = \sum_{\ell \ge L_{\max}} w_\ell^{\text{tail}} \theta_\ell
$$

After normalization $\ln p_t(\ell) = \ln \tilde{p}_\ell - \operatorname{logsumexp}_j \ln \tilde{p}_j$ and probability-mass conservation verification ($\left|\sum_\ell p_t(\ell) - 1\right| < 10^{-12}$), the changepoint mass across $k_{\text{cp}} = 3$ is:

$$
P_{\text{cp}, t} = \sum_{\ell = 0}^{k_{\text{cp}}} p_t(\ell)
$$

#### (3) BOCPD-Coupled 2D Local-Trend Kalman Filter (`math/kalman_trend.py`)

With log-price observation $y_t = \ln(\max(P_t, \varepsilon))$, state vector $s_t = [x_t,\; v_t]^\top$, damped-trend transition $F$, observation matrix $H$, and BOCPD-modulated noise matrices:

$$
F = \begin{bmatrix} 1 & 1 \\ 0 & \phi \end{bmatrix}, \quad H = \begin{bmatrix} 1 & 0 \end{bmatrix}, \quad \phi = 0.96
$$

$$
Q_t = \sigma_{t-1}^2 \left(1 + \eta\, P_{\text{cp}, t}\right) \operatorname{diag}(q_x, q_v), \qquad R_t = \sigma_{t-1}^2, \qquad (\eta = 15.0,\; q_x = 0.25,\; q_v = 0.01)
$$

Prediction, Huberized innovation ($c = 3.0$), Kalman gain, and Joseph-form covariance update:

$$
\hat{s}_{t|t-1} = F \hat{s}_{t-1|t-1}, \qquad P_{t|t-1} = \frac{1}{2}\left(F P_{t-1|t-1} F^\top + Q_t + (F P_{t-1|t-1} F^\top + Q_t)^\top\right)
$$

$$
e_t = y_t - H \hat{s}_{t|t-1}, \qquad S_t = P_{t|t-1}^{(1,1)} + R_t, \qquad \bar{e}_t = \operatorname{clip}\!\left(e_t,\; -c\sqrt{S_t},\; +c\sqrt{S_t}\right)
$$

$$
K_t = \frac{P_{t|t-1} H^\top}{S_t}, \qquad \hat{s}_{t|t} = \hat{s}_{t|t-1} + K_t \bar{e}_t
$$

$$
P_{t|t}^{\text{Joseph}} = (I - K_t H) P_{t|t-1} (I - K_t H)^\top + K_t R_t K_t^\top, \qquad P_{t|t} = \frac{1}{2}\left(P_{t|t}^{\text{Joseph}} + (P_{t|t}^{\text{Joseph}})^\top\right)
$$

#### (4) Multi-Asset Shrinkage Covariance & Joint Risk Budget (`engine/portfolio_ntz.py`)

Using winsorized return vector $\tilde{\mathbf{r}}_t \in \mathbb{R}^N$ ($N = 3$):

$$
\Sigma_{\text{ewma}, t} = (1 - \alpha_\sigma)\Sigma_{\text{ewma}, t-1} + \alpha_\sigma (\tilde{\mathbf{r}}_t \tilde{\mathbf{r}}_t^\top), \qquad \Sigma_{ii, t} \ge \sigma_{\min}^2
$$

$$
\Sigma_{\text{ann}, t} = N_{\text{bars/yr}} \left[(1 - \lambda_{\text{cov}})\Sigma_{\text{ewma}, t} + \lambda_{\text{cov}} \operatorname{diag}(\Sigma_{\text{ewma}, t})\right], \qquad N_{\text{bars/yr}} = 2190, \quad \lambda_{\text{cov}} = 0.20
$$

Per-asset settled funding drift EWMA (adjusted from settlement interval $M_{\text{fund}}$, typically $480$ min, to $240$-min bar horizon), net drift, $t$-statistic, soft conviction score, and unclamped weight:

$$
\bar{f}_t = (1 - \alpha_f)\bar{f}_{t-1} + \alpha_f \left(f^{\text{settled}}_t \cdot \frac{240}{M_{\text{fund}}}\right), \qquad \alpha_f = \frac{2}{18 + 1}
$$

$$
\mu_{\text{net}, i, t} = \hat{v}_{i, t} - \bar{f}_{i, t}, \qquad t_{\text{stat}, i, t} = \frac{\mu_{\text{net}, i, t}}{\sqrt{\max(P_{22, i, t}, \varepsilon)}}, \qquad \psi_{i, t} = \tanh\!\left(\frac{t_{\text{stat}, i, t}}{\tau_z}\right), \qquad \tau_z = 1.5
$$

$$
w_{\text{raw}, i, t} = \psi_{i, t}\,\frac{\sigma_{\text{target}}}{\sigma_{\text{ann}, i, t}}, \qquad \sigma_{\text{ann}, i, t} = \sigma_{i, t}\sqrt{2190}, \qquad \sigma_{\text{target}} = 0.20
$$

Joint budget projection (`enforce_risk_budget`):

$$
w_{\text{clip}, i} = \operatorname{clip}\!\left(w_{\text{raw}, i},\; -w_{\max},\; +w_{\max}\right), \quad w_{\max} = 0.50
$$

$$
s_{\text{budget}} = \min\!\left(1.0,\; \frac{\sigma_{\text{target}}}{\sqrt{\mathbf{w}_{\text{clip}}^\top \Sigma_{\text{ann}, t} \mathbf{w}_{\text{clip}}}},\; \frac{L_{\max}^{\text{gross}}}{\sum_i |w_{\text{clip}, i}|}\right), \qquad \mathbf{w}^*_t = s_{\text{budget}} \mathbf{w}_{\text{clip}} \quad (L_{\max}^{\text{gross}} = 1.0)
$$

#### (5) Cubic NTZ Band, $3\times$ Friction Gate & Catastrophe Hard Stop (`engine/portfolio_ntz.py`)

Tracking the EWMA variance of target weight changes $\sigma_{w, i, t}^2$:

$$
\sigma_{w, i, t}^2 = \max\!\left(\sigma_{w, \min}^2,\; (1 - \alpha_\sigma)\sigma_{w, i, t-1}^2 + \alpha_\sigma \left(w^*_{i, t} - w^*_{i, t-1}\right)^2\right), \qquad \sigma_{w, \min}^2 = 10^{-5}
$$

$$
\delta_{i, t} = \operatorname{clip}\!\left(\left(\frac{3\, c_{\text{eff}}\, \sigma_{w, i, t}^2}{2\, \gamma\, \sigma_{i, t}^2}\right)^{1/3},\; \delta_{\min},\; \delta_{\max}\right), \qquad c_{\text{eff}} = c_{\text{taker}} + c_{\text{slip}} + c_{\text{extra}} = 0.0008, \quad \gamma = 2.0, \quad [\delta_{\min}, \delta_{\max}] = [0.01, 0.15]
$$

Partial rebalance to the nearest NTZ boundary and $3\times$ round-trip friction gate (horizon $H_{\text{eff}} = \frac{1}{1 - \phi} = 25.0$):

$$
w_{\text{cand}, i, t} = \begin{cases}
w_{i, t-1}, & \text{if } |w^*_{i, t} - w_{i, t-1}| \le \delta_{i, t} \quad (\text{HOLD\_NTZ}) \\[4pt]
0, & \text{if } |w^*_{i, t} - w_{i, t-1}| > \delta_{i, t},\; \left(|w_{i, t-1}| \le \varepsilon_{\text{flat}} \lor w_{i, t-1} w_{\text{edge}} < 0\right) \land |\mu_{\text{net}, i, t}| H_{\text{eff}} \le 2\cdot 3 \cdot c_{\text{eff}} \quad (\text{BLOCKED\_FRICTION\_GATE}) \\[4pt]
w_{\text{edge}} := w^*_{i, t} - \operatorname{sgn}(w^*_{i, t} - w_{i, t-1})\delta_{i, t}, & \text{otherwise} \quad (\text{REBALANCE})
\end{cases}
$$

Following a second `enforce_risk_budget(cand_weights)` pass (`RISK_CLAMP` if modified), every active position receives a server-side catastrophe stop-loss (zero take-profit):

$$
P_{\text{stop}, i, t} = \begin{cases}
P_{i, t} \exp\!\left(-4.5\,\sigma_{i, t-1}\right), & w_{\text{final}, i, t} > \varepsilon_{\text{flat}} \\
P_{i, t} \exp\!\left(+4.5\,\sigma_{i, t-1}\right), & w_{\text{final}, i, t} < -\varepsilon_{\text{flat}} \\
\text{None}, & |w_{\text{final}, i, t}| \le \varepsilon_{\text{flat}}
\end{cases}
$$

#### (6) Causal Baseline Shadow (`engine/baseline_shadow.py`)

Using strictly **prior** bars' highs and lows ($\text{prior\_highs}$, $\text{prior\_lows}$) before pushing bar $t$ and Dual-EMA $(12, 48)$ on close prices (active once $\text{step\_count} \ge 48$):

$$
\text{sig}_{\text{raw}, i, t} = \frac{1}{2}\operatorname{pos}_{\text{Donchian}(20/10), i, t} + \frac{1}{2}\operatorname{sgn}(\text{EMA}_{12, i, t} - \text{EMA}_{48, i, t}), \qquad w_{\text{raw}, i, t}^{\text{base}} = \text{sig}_{\text{raw}, i, t}\,\frac{\sigma_{\text{target}}}{\sigma_{\text{ann}, i, t}}
$$

routed through identical `shrunk_annualized_covariance` and `enforce_risk_budget`.

### 2.2 Dimensional Analysis & Edge/Boundary Guards

| Symbol / Quantity | Physical Dimension / Units | Numerical Guard / Tolerance |
| :--- | :--- | :--- |
| $P_t$, $P_{\text{stop}, t}$ | Quote price (`USDT`) | $P_t > 0$, $\text{finite}$, floored inside $\ln$ at $\varepsilon = 10^{-12}$ |
| $r_t$, $\tilde{r}_t$, $\sigma_t$, $\hat{v}_t$, $\bar{f}_t$, $\mu_{\text{net}}$ | Log return / per-4H-bar rate (`dimensionless / bar`) | $\sigma_t \ge \sigma_{\min} = 10^{-4}$; $\tilde{r}_t \in [-5\sigma_{t-1}, +5\sigma_{t-1}]$ |
| $z_t$, $t_{\text{stat}}$, $\psi_t$, $P_{\text{cp}, t}$ | Dimensionless ratio / probability | $z_t = r_t / \sigma_{t-1}$ finite; $P_{\text{cp}, t} \in [0, 1]$; $\left|\sum p_t - 1\right| < 10^{-12}$ |
| $y_t$, $\hat{x}_t$ | Log price (`ln(USDT)`) | Finite |
| $P_{22}$, $\sigma_w^2$ | Squared per-bar drift variance / squared weight delta variance | $P_{22} > 0$, PSD min eigenvalue $\ge -10^{-15}$; $\sigma_w^2 \ge \sigma_{w, \min}^2 = 10^{-5}$ |
| $\sigma_{\text{ann}}$, $\Sigma_{\text{ann}}$ | Annualized volatility / covariance (`1/sqrt(yr)`, `1/yr`) | Scaled by $2190 = 6 \times 365$; diagonal $\ge 2190 \sigma_{\min}^2$, PSD $\ge -\varepsilon$ |
| $w_i$, $\delta_t$, $c_{\text{eff}}$ | Portfolio capital fraction (`notional / equity`) | $|w_i| \le 0.50$, $\sum |w_i| \le 1.0$, $\delta_t \in [0.01, 0.15]$, flat if $|w_i| < 10^{-9}$ |
| $H_{\text{eff}}$ | Effective holding horizon (`bars`) | $1 / (1 - \phi) = 25.0$ bars ($= 100$ hours) |

### 2.3 Equation-to-Code Traceability Table

| Subsystem / Equation | Symbol / Function | Verified `file:line` Range |
| :--- | :--- | :--- |
| Guarded log return $r_t$ | `safe_log_return` | [volatility.py:28-48](../src/bocpd_kalman_ntz/math/volatility.py#L28-L48) (L43) |
| Causal $z_t = r_t / \sigma_{t-1}$, $\pm 5\sigma_{t-1}$ clip, EWMA $\sigma_t^2$ | `update_volatility` | [volatility.py:51-128](../src/bocpd_kalman_ntz/math/volatility.py#L51-L128) (L93-L104) |
| Student-$t$ log predictive density | `student_t_log_predictive` | [bocpd.py:41-94](../src/bocpd_kalman_ntz/math/bocpd.py#L41-L94) (L77-L90) |
| Log-space growth/cp, NIG update, $L_{\max}=250$ tail merge, mass check | `update_bocpd` | [bocpd.py:97-253](../src/bocpd_kalman_ntz/math/bocpd.py#L97-L253) (L153-L238) |
| BOCPD-coupled $Q_t$, Huber $\bar{e}_t$, Joseph $P_{t\|t}$ & PSD check | `update_kalman_trend` | [kalman_trend.py:44-140](../src/bocpd_kalman_ntz/math/kalman_trend.py#L44-L140) (L86-L130) |
| EWMA covariance & diagonal shrinkage $\Sigma_{\text{ann}}$ | `update_covariance`, `shrunk_annualized_covariance` | [portfolio_ntz.py:76-153](../src/bocpd_kalman_ntz/engine/portfolio_ntz.py#L76-L153) |
| Joint volatility & gross leverage projection + post-clamp check | `enforce_risk_budget` | [portfolio_ntz.py:156-210](../src/bocpd_kalman_ntz/engine/portfolio_ntz.py#L156-L210) |
| Per-4H settled funding EWMA $\bar{f}_t$ | `update_funding_ewma` | [portfolio_ntz.py:213-242](../src/bocpd_kalman_ntz/engine/portfolio_ntz.py#L213-L242) |
| Cubic NTZ half-width $\delta_t$ | `compute_ntz_band` | [portfolio_ntz.py:245-274](../src/bocpd_kalman_ntz/engine/portfolio_ntz.py#L245-L274) |
| Catastrophe hard stop $P_t \exp(\mp 4.5 \sigma_{t-1})$ | `compute_hard_stop_price` | [portfolio_ntz.py:277-308](../src/bocpd_kalman_ntz/engine/portfolio_ntz.py#L277-L308) |
| Full NTZ, `3x` friction gate & post-NTZ `RISK_CLAMP` | `compute_portfolio_decision` | [portfolio_ntz.py:311-473](../src/bocpd_kalman_ntz/engine/portfolio_ntz.py#L311-L473) |
| Causal Donchian 20/10 + Dual-EMA 12/48 Baseline Shadow | `update_baseline_asset`, `compute_baseline_weights` | [baseline_shadow.py:27-140](../src/bocpd_kalman_ntz/engine/baseline_shadow.py#L27-L140) |
| HMAC-SHA256 signing & `Decimal` step quantization | `sign_bybit_v5_request`, `quantize_decimal`, `quantize_order_intent` | [bybit_v5_client.py:40-84,720-769](../src/bocpd_kalman_ntz/infra/bybit_v5_client.py#L40-L84) |
| Unclosed bar filter & Demo-URL enforcement | `get_closed_klines`, `__init__`, `submit_order` | [bybit_v5_client.py:202-211,355-449,771-862](../src/bocpd_kalman_ntz/infra/bybit_v5_client.py#L355-L449) |
| Atomic SQLite WAL SHA-256 snapshot & JSONL forensic log | `SqliteStateStore` | [sqlite_store.py:396-497](../src/bocpd_kalman_ntz/infra/sqlite_store.py#L396-L497) |
| Purged walk-forward simulation, gap-adjusted stop & cost model | `align_market_data`, `build_purged_folds`, `run_strategy_simulation` | [backtest_walkforward.py:440-506,569-906](../src/bocpd_kalman_ntz/app/backtest_walkforward.py#L569-L906) |
| Live/Demo 4H runner, idempotent no-op & `--confirm-demo-orders` lock | `run_single_cycle`, `main` | [runner.py:224-604](../src/bocpd_kalman_ntz/app/runner.py#L224-L604) |

---

## 3. Adaptation & Causality Dynamics Audit

### 3.1 Formal Inductive Proof of Strict Zero-Lookahead Causality

**Theorem (Causal Prefix Invariance).** Let $\mathcal{F}_t = \sigma\!\left(\{B_s, F_s\}_{s \le t},\; t_{\text{now}} \ge t_{\text{close}}(t)\right)$ be the filtration generated solely by closed 4H kline bars $B_s$ with `close_time_ms` $\le t_{\text{now}}$ and settled funding events $F_s$ with `open_time_ms(s) < funding_time_ms <= close_time_ms(s)`. Every output state $( \sigma_t, \text{BOCPD}_t, \text{Kalman}_t, \Sigma_t, \bar{f}_t, \mathbf{w}_t, P_{\text{stop}, t}, \mathbf{w}_t^{\text{base}} )$ is $\mathcal{F}_t$-measurable and invariant to arbitrary mutations of $(B_u, F_u)$ for all $u > t$.

*Proof by induction on bar index $t \ge 0$:*
1. **Data Ingestion Boundary:** `BybitV5Client.get_closed_klines` ([bybit_v5_client.py:405-407](../src/bocpd_kalman_ntz/infra/bybit_v5_client.py#L405-L407)) discards any bar satisfying `open_time_ms + interval_ms > server_now_ms`, preventing partially formed live candles from entering $\mathcal{F}_t$. `align_market_data` ([backtest_walkforward.py:480-485](../src/bocpd_kalman_ntz/app/backtest_walkforward.py#L480-L485)) assigns funding records strictly within `(bar.open_time_ms, bar.close_time_ms]`.
2. **Base Case ($t = 0$):** Initial states depend strictly on `EngineConfig` constants and $P_0$ (`initial_kalman_state(bar.close)`), while `update_volatility` sets $\sigma_{\text{prev}} = \sigma_{\text{curr}} = \sigma_{\text{init}}$, $r_0 = z_0 = 0.0$ ([volatility.py:77-91](../src/bocpd_kalman_ntz/math/volatility.py#L77-L91)), and `update_baseline_asset` initializes `ema_fast = ema_slow = P_0`, `donchian_pos = 0.0` before recording `(high_0, low_0)` ([baseline_shadow.py:61-88](../src/bocpd_kalman_ntz/engine/baseline_shadow.py#L61-L88)). All depend solely on $B_0 \in \mathcal{F}_0$.
3. **Inductive Step ($t \ge 1$):** Assume all prior states are $\mathcal{F}_{t-1}$-measurable:
   - `update_volatility` reads $(P_t, P_{t-1}, \sigma_{t-1})$ to form $z_t = r_t / \sigma_{t-1}$ ([volatility.py:93-96](../src/bocpd_kalman_ntz/math/volatility.py#L93-L96)) **before** computing $\sigma_t$.
   - `update_bocpd` consumes $\mathcal{F}_{t-1}$ run-length posteriors and $z_t \in \mathcal{F}_t$, producing $P_{\text{cp}, t}$.
   - `update_kalman_trend` consumes $(\hat{s}_{t-1|t-1}, P_{t-1|t-1}) \in \mathcal{F}_{t-1}$ and $(P_t, \sigma_{t-1}, P_{\text{cp}, t}) \in \mathcal{F}_t$.
   - `update_covariance` consumes $\Sigma_{t-1} \in \mathcal{F}_{t-1}$ and winsorized $\tilde{\mathbf{r}}_t \in \mathcal{F}_t$.
   - `update_baseline_asset` compares $P_t$ against `max(prior_highs[-20:])` and `min(prior_lows[-20:])` ([baseline_shadow.py:72-88](../src/bocpd_kalman_ntz/engine/baseline_shadow.py#L72-L88)) **before** appending `high_t, low_t` to history.
   - In `run_strategy_simulation` ([backtest_walkforward.py:655-680](../src/bocpd_kalman_ntz/app/backtest_walkforward.py#L655-L680)), intra-bar PnL and hard-stop exits on bar $t$ use `prev_weights` and `prev_stops` from bar $t - 1$.
   Thus no node in the bar-$t$ DAG depends on any $u > t$. $\square$

**Empirical Verification (`tests/test_causality_no_lookahead.py`):** Corrupting all bars $u > \text{cutoff}$ by alternating $10\times$ / $0.01\times$ price spikes and sign-inverted funding rates (`-0.5` / `+0.5`) at cutoffs `(35, 95, 160)` over a 200-bar multi-regime sequence produced **exact bitwise equality** (`==`) across all outputs (`sigma_prev`, `sigma_curr`, `z_score`, `p_cp`, `x_hat`, `v_hat`, `p22`, `target_weights`, `final_weights`, `ntz_deltas`, `actions`, `hard_stop_prices`, `portfolio_ann_vol`, `gross_leverage`, `baseline_weights`).

### 3.2 Empirical $P_{\text{cp}, t}$ Jump & Kalman Coupling Dynamics

Using `EngineConfig()` defaults (`lambda_haz=60`, `k_cp=3`, `l_max=250`, `eta=15.0`, `rng=default_rng(77)`, $280$ calm bars $\mathcal{N}(0, 0.008^2)$ so $L_{\max}=250$ tail absorption is active at `251` bins, followed by synthetic $\pm 25\sigma_{\text{prev}}$ shocks at `step=280` and normal recovery bars `281..284`), live execution recorded:

**Case A — Positive $+25\sigma_{\text{prev}}$ Shock at `step=280`:**

| Step | $z_t$ | $\sigma_{\text{prev}}$ | $\sigma_{\text{curr}}$ | Bins | $\left|\sum p - 1\right|$ | $P_{\text{cp}, t}$ | $Q_t$ Mult $(1 + 15 P_{\text{cp}})$ | Kalman $\hat{v}_t$ | Kalman $P_{22}$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 250 | $+0.4072$ | `0.007225` | `0.007083` | 251 | `0.00e+00` | `0.048600` | `1.73x` | `+0.000671` | `4.636e-06` |
| 279 | $+1.1044$ | `0.008103` | `0.008144` | 251 | `0.00e+00` | `0.048789` | `1.73x` | `+0.000088` | `5.982e-06` |
| **280** | **$+25.0000$** | `0.008144` | `0.011848` | 251 | `2.22e-16` | **`0.999766`** | **`16.00x`** | `+0.001652` | `1.585e-05` |
| 281 | $+0.8237$ | `0.011848` | `0.011759` | 251 | `2.22e-16` | `0.992890` | `15.89x` | `+0.003412` | `3.655e-05` |
| 282 | $-0.2803$ | `0.011759` | `0.011504` | 251 | `1.11e-16` | `0.969813` | `15.55x` | `+0.007229` | `5.344e-05` |
| 283 | $-0.1416$ | `0.011504` | `0.011239` | 251 | `0.00e+00` | `0.978568` | `15.68x` | `+0.007718` | `6.605e-05` |
| 284 | $+0.8089$ | `0.011239` | `0.011148` | 251 | `0.00e+00` | `0.076914` | `2.15x` | `+0.007996` | `5.023e-05` |

**Case B — Negative $-25\sigma_{\text{prev}}$ Shock at `step=280`:**

| Step | $z_t$ | $\sigma_{\text{prev}}$ | $\sigma_{\text{curr}}$ | Bins | $\left|\sum p - 1\right|$ | $P_{\text{cp}, t}$ | $Q_t$ Mult $(1 + 15 P_{\text{cp}})$ | Kalman $\hat{v}_t$ | Kalman $P_{22}$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 250 | $+0.4072$ | `0.007225` | `0.007083` | 251 | `0.00e+00` | `0.048600` | `1.73x` | `+0.000671` | `4.636e-06` |
| 279 | $+1.1044$ | `0.008103` | `0.008144` | 251 | `0.00e+00` | `0.048789` | `1.73x` | `+0.000088` | `5.982e-06` |
| **280** | **$-25.0000$** | `0.008144` | `0.011848` | 251 | `2.22e-16` | **`0.999797`** | **`16.00x`** | `-0.001484` | `1.585e-05` |
| 281 | $+0.8237$ | `0.011848` | `0.011759` | 251 | `2.22e-16` | `0.994123` | `15.91x` | `-0.003249` | `3.657e-05` |
| 282 | $-0.2803$ | `0.011759` | `0.011504` | 251 | `2.22e-16` | `0.976518` | `15.65x` | `-0.006367` | `5.361e-05` |
| 283 | $-0.1416$ | `0.011504` | `0.011239` | 251 | `0.00e+00` | `0.980112` | `15.70x` | `-0.006600` | `6.622e-05` |
| 284 | $+0.8089$ | `0.011239` | `0.011148` | 251 | `2.22e-16` | `0.069962` | `2.05x` | `-0.003611` | `5.009e-05` |

*Key physical adaptation mechanisms visible in the telemetry:*
- **Instantaneous Changepoint Surge:** On both $+25\sigma$ and $-25\sigma$ jumps, $P_{\text{cp}, t}$ leaps from `0.0488` to **`0.9998`**, expanding Kalman process noise $Q_t$ to **`16.00x`** its calm baseline (`1 + 15 * p_cp`), permitting rapid slope re-estimation ($\hat{v}_t$ adapts smoothly without overreacting to the single outlier thanks to $\pm 3\sqrt{S_t}$ Huber clipping).
- **4-Bar Changepoint Memory Decay ($k_{\text{cp}} = 3$):** Because $P_{\text{cp}, t}$ sums run-length bins $0 \dots 3$, it stays elevated (`> 0.96`) across steps `280..283` before dropping to `~0.07` at step `284` once the post-shock regime stabilizes into run length $\ell \ge 4$.
- **Exact Probability Conservation:** Mass error $\left|\sum p - 1\right| \le 2.22 \times 10^{-16}$ across every bar, including active $L_{\max}=250$ tail merging.

### 3.3 Formal Proof of Portfolio Risk Invariants

**Theorem (Pre-NTZ and Post-NTZ Risk Budget Invariance).** For any positive-semidefinite annualized covariance matrix $\Sigma_{\text{ann}} \succeq 0$ and any finite candidate weight vector $\mathbf{w}_{\text{in}} \in \mathbb{R}^N$, the output $\mathbf{w}_{\text{out}} = \text{enforce\_risk\_budget}(\mathbf{w}_{\text{in}}, \Sigma_{\text{ann}}, \text{config})$ satisfies:

1. $\max_i |w_{\text{out}, i}| \le w_{\max} = 0.50$,
2. $\sum_{i=1}^N |w_{\text{out}, i}| \le L_{\max}^{\text{gross}} = 1.0 + \varepsilon_{\text{flat}}$,
3. $\sqrt{\mathbf{w}_{\text{out}}^\top \Sigma_{\text{ann}} \mathbf{w}_{\text{out}}} \le \sigma_{\text{target}} + O(\varepsilon_{\text{flat}})$ ($\sigma_{\text{target}} = 0.20$).

*Proof:*
1. `enforce_risk_budget` ([portfolio_ntz.py:176-182](../src/bocpd_kalman_ntz/engine/portfolio_ntz.py#L176-L182)) clips every coordinate to $[-w_{\max}, w_{\max}]$.
2. Let $v_{\text{clip}} = \sqrt{\max(0, \mathbf{w}_{\text{clip}}^\top \Sigma_{\text{ann}} \mathbf{w}_{\text{clip}})}$ and $g_{\text{clip}} = \sum_i |w_{\text{clip}, i}|$. Defining $s = \min\!\left(1.0,\; \sigma_{\text{target}} / v_{\text{clip}} \text{ (if } v_{\text{clip}} > \sigma_{\text{target}}\text{)},\; L_{\max}^{\text{gross}} / g_{\text{clip}} \text{ (if } g_{\text{clip}} > L_{\max}^{\text{gross}}\text{)}\right) \in (0, 1]$ and $\mathbf{w}_{\text{scaled}} = s\,\mathbf{w}_{\text{clip}}$:
   - $|w_{\text{scaled}, i}| = s |w_{\text{clip}, i}| \le w_{\max}$,
   - $\sum_i |w_{\text{scaled}, i}| = s\, g_{\text{clip}} \le L_{\max}^{\text{gross}}$,
   - $\mathbf{w}_{\text{scaled}}^\top \Sigma_{\text{ann}} \mathbf{w}_{\text{scaled}} = s^2 \mathbf{w}_{\text{clip}}^\top \Sigma_{\text{ann}} \mathbf{w}_{\text{clip}} \le \sigma_{\text{target}}^2$ by quadratic homogeneity.
3. Zeroing coordinates below `flat_weight_eps = 1e-9` is followed by an explicit runtime check ([portfolio_ntz.py:194-208](../src/bocpd_kalman_ntz/engine/portfolio_ntz.py#L194-L208)) raising `RiskGateViolationError` if either `final_var > sigma_target^2 + 1e-9` or `final_gross > max_gross_leverage + 1e-9`.
4. **Post-NTZ Enforcement:** Because `HOLD_NTZ` preserves `prev_weights` or moves partially to the NTZ edge during volatility spikes (when $\Sigma_{\text{ann}}$ expands), `cand_weights` can momentarily exceed $\sigma_{\text{target}}$ or $L_{\max}^{\text{gross}}$. Therefore `compute_portfolio_decision` runs `enforce_risk_budget` **twice**: pre-NTZ at line `396` (producing `target_weights`) and post-NTZ at line `442` (producing `final_weights` and tagging modified legs `RISK_CLAMP`). During the 3-year OOS walk-forward, `RISK_CLAMP` fired `21` times, strictly bounding maximum ex-ante volatility at `20.00%` and maximum gross leverage at `0.6280 <= 1.0`. $\square$

---

## 4. Architecture & 4D Compliance

### 4.1 Live AST Inward-Dependency Matrix

Verified via live Python AST scan (`forensic_verify.py`) and `scripts/verify_gates.ps1` Gate 2 across all 19 Python source modules:

| Layer | Allowed Internal | Observed Internal Imports | Observed External Imports | Asserts in `src/` | Except Blocks | Boundary Verdict |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| `domain` | `domain.*` | `['domain']` | `['dataclasses', 'decimal', 'enum', 'math', 'typing']` | 0 | 0 | **COMPLIANT** (pure stdlib) |
| `math` | `domain.*`, `math.*` | `['domain', 'math']` | `['math', 'numpy', 'scipy']` | 0 | 0 | **COMPLIANT** |
| `engine` | `domain.*`, `math.*`, `engine.*` | `['domain', 'engine']` | `['math', 'numpy']` | 0 | 0 | **COMPLIANT** |
| `infra` | `domain.*`, `infra.*` | `['domain', 'infra']` | `['decimal', 'hashlib', 'hmac', 'httpx', 'json', 'math', 'os', 'pathlib', 'sqlite3', 'time', 'typing', 'urllib']` | 0 | 7 | **COMPLIANT** (explicit `ExchangeProtocolError` / `StateCorruptionError` / `NumericalInstabilityError` re-raises) |
| `app` | Any internal | `['app', 'domain', 'engine', 'infra', 'math']` | `['argparse', 'dataclasses', 'decimal', 'dotenv', 'json', 'math', 'numpy', 'os', 'pathlib', 'sqlite3', 'time', 'typing']` | 0 | 1 | **COMPLIANT** (`KeyboardInterrupt` exit handler in `runner.py:603`) |

### 4.2 Configuration Parameter Traceability (`EngineConfig`)

All physical, statistical, cost, risk, benchmark, walk-forward, and API constants live exclusively in `EngineConfig` ([domain/config.py:17-233](../src/bocpd_kalman_ntz/domain/config.py#L17-L233)):

| Parameter Group | `EngineConfig` Fields & Frozen Defaults | Derived / Validated Invariants |
| :--- | :--- | :--- |
| **Universe & Horizon** | `symbols=("BTCUSDT", "ETHUSDT", "SOLUSDT")`, `category="linear"`, `interval="240"`, `bar_minutes=240`, `bars_per_year=2190`, `candle_close_grace_seconds=15` | `interval_ms = 14_400_000`; unique non-empty symbols |
| **Numerical Guards** | `eps=1e-12`, `flat_weight_eps=1e-9` | Strictly positive finite guards |
| **Causal Volatility** | `n_sigma=42`, `winsor_clip_z=5.0`, `sigma_min=1e-4`, `sigma_init=0.015` | `alpha_sigma = 2/43`; `sigma_init >= sigma_min > 0` |
| **BOCPD NIG** | `l_max=250`, `lambda_haz=60.0`, `k_cp=3`, `nig_mu_0=0.0`, `nig_kappa_0=0.5`, `nig_alpha_0=2.0`, `nig_beta_0=2.0`, `mass_norm_tol=1e-12` | `hazard_rate = 1/60`; `l_max >= k_cp >= 0`; `kappa_0, alpha_0, beta_0 > 0` |
| **Kalman Trend** | `phi=0.96`, `eta=15.0`, `q_x=0.25`, `q_v=0.01`, `huber_c=3.0` | `0 < phi < 1`; `eta >= 0`; `q_x, q_v, huber_c > 0` |
| **Portfolio & NTZ** | `sigma_target=0.20`, `max_gross_leverage=1.0`, `max_asset_weight=0.50`, `tau_z=1.5`, `cov_shrinkage=0.20`, `risk_aversion_gamma=2.0`, `sigma_w_sq_min=1e-5`, `sigma_w_sq_init=1e-4`, `delta_min=0.01`, `delta_max=0.15`, `friction_multiplier=3.0`, `hard_stop_sigma_mult=4.5` | `0 < max_gross_leverage <= 1.0`; `0 < delta_min <= delta_max`; `h_eff = 25.0` |
| **Funding & VIP 0 Costs** | `funding_ewma_span=18`, `default_funding_interval_minutes=480`, `taker_fee_rate=0.00055`, `maker_fee_rate=0.00020`, `slippage_rate=0.00025`, `extra_cost_rate=0.0` | `alpha_funding = 2/19`; `c_eff = 0.0008` |
| **Baseline Shadow** | `donchian_entry_window=20`, `donchian_exit_window=10`, `ema_fast_span=12`, `ema_slow_span=48` | `1 <= ema_fast_span < ema_slow_span` |
| **Walk-Forward** | `wf_warmup_bars=540`, `wf_purge_bars=42`, `wf_fold_bars=900` | `wf_warmup_bars >= ema_slow_span` |
| **Bybit V5 API** | `bybit_mainnet_url="https://api.bybit.com"`, `bybit_demo_url="https://api-demo.bybit.com"`, `bybit_recv_window_ms=5000`, `http_timeout_seconds=30.0` | Positive timeout & recv window; Demo URL enforced on execution |

### 4.3 4D Engineering Discipline Audit

1. **Zero Duplication:**
   - `enforce_risk_budget` and `shrunk_annualized_covariance` in `engine/portfolio_ntz.py` are reused verbatim by `engine/baseline_shadow.py` and across both pre-NTZ and post-NTZ risk passes.
   - `BybitV5Client._request_json` ([bybit_v5_client.py:241-324](../src/bocpd_kalman_ntz/infra/bybit_v5_client.py#L241-L324)) centralizes HTTP error checking, JSON parsing, HMAC signing, and `retCode != 0` enforcement; `quantize_decimal` centralizes `Decimal` rounding for quantities and stops.
   - `align_market_data` in `app/backtest_walkforward.py` is shared directly by `app/runner.py` ([runner.py:12](../src/bocpd_kalman_ntz/app/runner.py#L12)), and `_compute_metrics_from_series` computes both overall and per-fold OOS statistics uniformly.
2. **Zero Deviation:** Every dataclass (`EngineSnapshot`, `PortfolioDecision`, `OrderIntent`, etc.), `Protocol` port, error class, and parameter default matches [implementation_plan.md](../implementation_plan.md) 1:1.
3. **Deluge Control:** Exactly 5 hexagonal layers, 19 source modules, and 4 focused test suites; no speculative abstractions, unused factories, or dead flags.
4. **Zero Disguise:** Explicit 4-subclass exception hierarchy (`NumericalInstabilityError`, `ExchangeProtocolError`, `StateCorruptionError`, `RiskGateViolationError`); Gate 2 verifies zero bare `except: pass`, zero unfinished markers, zero `PYTEST_CURRENT_TEST` runtime branching, zero `assert` statements in `src/`, and zero banned turning-point heuristics (`fibonacci`, `elliott`, `take_profit` / `takeProfit`). `BybitV5Client` rejects any non-demo trading URL with `RiskGateViolationError` and defaults strictly to `dry_run=True`.

---

## 5. Deterministic Verification Evidence (Raw Proof)

### 5.1 Automated 5-Gate Suite Output (`verify_gates_raw.txt`)

Verbatim capture from `.\scripts\verify_gates.ps1` (exit code `0`; run prior to adding the two markdown files in `DOCS/`, which increases Gate 1's checked file count from `26` to `28`):

```text
=== Gate 1: Byte-level UTF-8 (no BOM) & LF-only check ===
Gate 1 passed (26 files checked).
=== Gate 2: Python AST hygiene & hexagonal boundary check ===
Gate 2 passed (23 Python files scanned).
=== Gate 3: ruff check . ===
All checks passed!
=== Gate 4: mypy --strict src ===
Success: no issues found in 19 source files
=== Gate 5: pytest -v ===
============================= test session starts =============================
platform win32 -- Python 3.12.10, pytest-9.2.0, pluggy-1.7.0 -- D:\Desarrollo\BOCPD-Kalman-NTZ\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: D:\Desarrollo\BOCPD-Kalman-NTZ
configfile: pyproject.toml
testpaths: tests
plugins: anyio-4.16.0
collecting ... collected 24 items

tests/test_bybit_adapter_mocks.py::test_hmac_sha256_signing_for_get_and_post_requests PASSED [  4%]
tests/test_bybit_adapter_mocks.py::test_kline_drops_unclosed_bar_and_sorts_ascending PASSED [  8%]
tests/test_bybit_adapter_mocks.py::test_decimal_quantization_rounding_and_minimum_thresholds PASSED [ 12%]
tests/test_bybit_adapter_mocks.py::test_http_500_and_nonzero_retcode_raise_exchange_protocol_error PASSED [ 16%]
tests/test_bybit_adapter_mocks.py::test_dry_run_default_makes_zero_posts_and_mainnet_url_is_blocked PASSED [ 20%]
tests/test_bybit_adapter_mocks.py::test_live_demo_submit_order_sends_stop_loss_and_never_take_profit PASSED [ 25%]
tests/test_bybit_adapter_mocks.py::test_sqlite_state_store_roundtrip_tamper_detection_and_forensic_log PASSED [ 29%]
tests/test_causality_no_lookahead.py::test_full_pipeline_zero_lookahead_under_future_corruption PASSED [ 33%]
tests/test_causality_no_lookahead.py::test_z_score_uses_prior_sigma_not_current_sigma PASSED [ 37%]
tests/test_math_invariants.py::test_student_t_log_predictive_matches_scipy_exact PASSED [ 41%]
tests/test_math_invariants.py::test_bocpd_and_volatility_10k_step_stress_with_flats_and_shocks PASSED [ 45%]
tests/test_math_invariants.py::test_bocpd_detects_positive_and_negative_25_sigma_jumps PASSED [ 50%]
tests/test_math_invariants.py::test_kalman_joseph_form_invariants_and_huber_clipping PASSED [ 54%]
tests/test_math_invariants.py::test_non_finite_and_non_positive_inputs_raise_numerical_instability[nan] PASSED [ 58%]
tests/test_math_invariants.py::test_non_finite_and_non_positive_inputs_raise_numerical_instability[inf] PASSED [ 62%]
tests/test_math_invariants.py::test_non_finite_and_non_positive_inputs_raise_numerical_instability[-inf] PASSED [ 66%]
tests/test_math_invariants.py::test_non_finite_and_non_positive_inputs_raise_numerical_instability[0.0] PASSED [ 70%]
tests/test_math_invariants.py::test_non_finite_and_non_positive_inputs_raise_numerical_instability[-10.0] PASSED [ 75%]
tests/test_ntz_friction_guard.py::test_compute_ntz_band_floor_interior_and_ceiling PASSED [ 79%]
tests/test_ntz_friction_guard.py::test_ntz_zero_order_invariant_holds_exact_prev_weights PASSED [ 83%]
tests/test_ntz_friction_guard.py::test_ntz_partial_rebalance_to_nearest_band_edge PASSED [ 87%]
tests/test_ntz_friction_guard.py::test_friction_gate_blocks_new_open_never_blocks_risk_reducing_exit PASSED [ 91%]
tests/test_ntz_friction_guard.py::test_covariance_and_leverage_caps_hold_under_correlation_and_post_ntz_clamp PASSED [ 95%]
tests/test_ntz_friction_guard.py::test_catastrophe_hard_stop_and_zero_take_profit_field PASSED [100%]

============================= 24 passed in 20.39s =============================
ALL VERIFICATION GATES PASSED.
```

### 5.2 Deterministic Numerical Verification Vectors

Every test vector below was executed independently via `.\.venv\Scripts\python.exe` against `scipy.stats.t.logpdf`, Python `math`/`hmac`/`hashlib`/`decimal`, and the live `bocpd_kalman_ntz` modules:

| Component | Input Vector | Expected (Independent Math / SciPy) | Observed (`bocpd_kalman_ntz`) | Error / Status |
| :--- | :--- | :--- | :--- | :--- |
| `safe_log_return` | `P_curr=108.0`, `P_prev=100.0` | `0.076961041136128` | `0.076961041136128` | `0.000e+00` (**EXACT**) |
| `update_volatility` causal $z_t$ & clip | `100 -> 108`, `sigma_prev=0.015` | `z=5.130736075741893` (`!= r/sigma_curr=3.5269`), `r_tilde=0.075`, `sigma_curr=0.021821154660` | `z=5.130736075741893`, `r_tilde=0.075`, `sigma_curr=0.021821154660` | `0.000e+00` (**EXACT**) |
| `update_volatility` flat floor | `500` flat bars at `100.0` | `sigma >= 1e-4` | `1.000000000000e-04` | Floor holds (**PASS**) |
| `student_t_log_predictive` | `5` NIG bins $\times$ `7` $z$ values in `[-30, 30]` | `scipy.stats.t.logpdf`: `z=-30 -> -12.356968748062`, `z=0 -> -1.530135397346`, `z=7.5 -> -5.875812358038` | Identical across all `35` evaluations | Max abs err `2.842e-14` (**PASS**) |
| `update_bocpd` mass & $+25\sigma$ / $-25\sigma$ (`seed=77`, 150 bars) | `pre_p_cp=0.037913`, then $+25\sigma$ or $-25\sigma$ | `|sum(p) - 1| < 1e-12`, `p_cp > 0.5` | $+25\sigma$: `p_cp=0.999919`, `mass_err=0.00e+00`; $-25\sigma$: `p_cp=0.999913`, `mass_err=0.00e+00` | Machine precision (**PASS**) |
| `update_kalman_trend` Huber & Joseph PSD | `P=100`, `sigma=0.01`, `p_cp=0.75`, `+25*sigma` vs `+100*sigma` | Saturated equal updates; `|P_12 - P_21| = 0`; `eig >= 0` | `x_hat=4.682703143426`, `v_hat=0.022144950488`; `diff=0.000e+00`; `|p12-p21|=0.000e+00`; `eigs=[8.078e-05, 1.727e-04]` | `0.000e+00` (**EXACT**) |
| `update_kalman_trend` $Q_t$ coupling | `p_cp=0.05` vs `p_cp=0.95` | `Q_mult`: `1.75x` vs `15.25x` | `P_22`: `1.305315e-04` vs `1.725096e-04` | Expanded on regime jump (**PASS**) |
| `compute_ntz_band` (floor / interior / ceil) | `(0.0, 1e-4, 2, 0.02)`, `(0.0008, 1e-4, 2, 0.008)`, `(0.0008, 0.01, 2, 0.0005)` | `0.010000000000`, `0.097871691029`, `0.150000000000` | `0.010000000000`, `0.097871691029`, `0.150000000000` | `0.000e+00` (**EXACT**) |
| `compute_hard_stop_price` | `P=42000`, `sigma_prev=0.02`, `w=+/-0.25` | Long: `38385.109781392`; Short: `45955.319915619` | Long: `38385.109781392`; Short: `45955.319915619` | `0.000e+00` (**EXACT**) |
| `3x` friction gate threshold | `c_eff=0.0008`, `H_eff=25.0`, `mult=3.0` | `6 * c_eff = 0.0048`; `min |mu_net| = 0.000192` (`1.92 bps/bar`) | `6 * c_eff = 0.004800`; `min |mu_net| = 0.00019200` | Exact match (**PASS**) |
| `sign_bybit_v5_request` | `ts=1700000000123`, `recv=5000`, `accountType=UNIFIED&coin=USDT` | `1ea2c70face0b0480ed3f417c7ec466317bad63e6fe805c3eccc7f12ff550149` | `1ea2c70face0b0480ed3f417c7ec466317bad63e6fe805c3eccc7f12ff550149` | Exact HMAC-SHA256 (**PASS**) |
| `quantize_decimal` & `quantize_order_intent` | `qty=0.0129`, `qtyStep=0.001`, `tickSize=0.1`, long `SL=40000.09`, short `SL=43000.01` | `quantize_decimal(1.239, 0.01, DOWN)=1.23`; long `(0.012, 40000.0)`; short `(0.012, 43000.1)` | `1.23`; long `(0.012, 40000.0)`; short `(0.012, 43000.1)` | Exact `Decimal` rounding (**PASS**) |

### 5.3 Phase 0 Purged Walk-Forward OOS Results (All 7 Configurations)

Source: `phase0_walkforward_report.json` (`6,569` aligned bars, `540` warmup, `42` purge bars/fold, `5,735` OOS bars across `7` folds):

| Strategy Configuration | CAGR | Sharpe | Sortino | MaxDD | Calmar | Turn/yr | Cost (bps/yr) | Net Funding | Trades | Hard Stops | NTZ Hold % | Friction Blocked |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BOCPD-Kalman-NTZ (lambda=60, base)` | **+9.24%** | **1.27** | **2.12** | **6.31%** | **1.46** | 26.19 | 209.5 | -0.62% | 2,185 | 59 | 87.6% | 0 |
| `BOCPD-Kalman-NTZ (lambda=40, plateau)` | +8.12% | 1.19 | 1.98 | 5.86% | 1.39 | 23.63 | 189.1 | -0.58% | 1,995 | 59 | 88.7% | 0 |
| `BOCPD-Kalman-NTZ (lambda=90, plateau)` | +9.86% | 1.30 | 2.17 | 6.52% | 1.51 | 28.30 | 226.4 | -0.65% | 2,310 | 60 | 86.9% | 0 |
| `BOCPD-Kalman-NTZ (lambda=60, +3 bps/side stress)` | +8.64% | 1.19 | 1.98 | 6.62% | 1.31 | 25.90 | 284.9 | -0.62% | 2,108 | 58 | 88.1% | 0 |
| `Baseline Shadow (Donchian 20/10 + Dual-EMA 12/48, base)` | -0.26% | 0.10 | 0.14 | 22.14% | -0.01 | 131.97 | 1,055.7 | -2.46% | 15,958 | 0 | 0.0% | 0 |
| `Baseline Shadow (+3 bps/side stress)` | -4.14% | -0.09 | -0.13 | 25.89% | -0.16 | 131.97 | 1,451.6 | -2.46% | 15,958 | 0 | 0.0% | 0 |
| `Buy & Hold (Equal-Weight BTC/ETH/SOL)` | -23.62% | -0.16 | -0.22 | 65.60% | -0.36 | 5.41 | 43.3 | -14.63% | 21 | 0 | 0.0% | 0 |

### 5.4 Chronological 7-Fold OOS Breakdown with Market Context

Exact fold UTC timestamps and underlying spot returns queried directly from `data/market_cache.sqlite` (`3,285` funding records per asset; contract specs: `BTCUSDT` tick `0.10`/step `0.001`, `ETHUSDT` tick `0.01`/step `0.01`, `SOLUSDT` tick `0.010`/step `0.1`):

| Fold | UTC Date Window (Bars) | Spot Asset Returns (BTC / ETH / SOL) | `BOCPD-Kalman-NTZ` ($\lambda=60$, base) | `Baseline Shadow` (base) | `Buy & Hold` (EW) |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | `2024-03-09 04:00` $\to$ `2024-08-06 04:00` (900) | `-18.52%` / `-36.58%` / `-5.09%` | Ret `+2.27%`, CAGR `+5.62%`, Sharpe `1.00`, MaxDD `4.36%`, NTZ `90.2%`, Stops `6` | Ret `+8.41%`, CAGR `+21.72%`, Sharpe `1.02`, MaxDD `10.37%` | Ret `-25.64%`, Sharpe `-0.69`, MaxDD `40.10%` |
| **2** | `2024-08-13 04:00` $\to$ `2025-01-10 04:00` (900) | `+58.67%` / `+22.49%` / `+31.65%` | Ret `+6.13%`, CAGR `+15.56%`, Sharpe `2.11`, MaxDD `2.46%`, NTZ `88.5%`, Stops `10` | Ret `+0.60%`, CAGR `+1.47%`, Sharpe `0.18`, MaxDD `9.37%` | Ret `+30.53%`, Sharpe `1.42`, MaxDD `20.62%` |
| **3** | `2025-01-17 04:00` $\to$ `2025-06-16 04:00` (900) | `+4.81%` / `-23.60%` / `-26.31%` | Ret `-1.44%`, CAGR `-3.48%`, Sharpe `-0.69`, MaxDD `3.46%`, NTZ `90.9%`, Stops `11` | Ret `-12.19%`, CAGR `-27.12%`, Sharpe `-1.36`, MaxDD `16.85%` | Ret `-16.95%`, Sharpe `-0.32`, MaxDD `51.62%` |
| **4** | `2025-06-23 04:00` $\to$ `2025-11-20 04:00` (900) | `-8.60%` / `+36.00%` / `+7.96%` | Ret `+7.40%`, CAGR `+18.97%`, Sharpe `2.42`, MaxDD `3.26%`, NTZ `85.5%`, Stops `4` | Ret `+15.06%`, CAGR `+40.68%`, Sharpe `1.71`, MaxDD `9.72%` | Ret `+7.90%`, Sharpe `0.61`, MaxDD `38.86%` |
| **5** | `2025-11-27 04:00` $\to$ `2026-04-26 04:00` (900) | `-15.03%` / `-23.86%` / `-39.65%` | Ret `+1.15%`, CAGR `+2.83%`, Sharpe `0.57`, MaxDD `4.52%`, NTZ `90.9%`, Stops `12` | Ret `-18.06%`, CAGR `-38.41%`, Sharpe `-2.16`, MaxDD `19.54%` | Ret `-26.85%`, Sharpe `-1.05`, MaxDD `42.91%` |
| **6** | `2026-05-03 04:00` $\to$ `2026-09-30 04:00` (900) | `+6.54%` / `+16.06%` / `+42.39%` | Ret `+8.95%`, CAGR `+23.20%`, Sharpe `1.91`, MaxDD `6.31%`, NTZ `79.6%`, Stops `10` | Ret `+6.89%`, CAGR `+17.60%`, Sharpe `0.82`, MaxDD `15.41%` | Ret `+20.01%`, Sharpe `1.20`, MaxDD `32.63%` |
| **7** | `2026-10-07 04:00` $\to$ `2026-12-02 00:00` (335) | `-29.07%` / `-36.29%` / `-38.71%` | Ret `-0.46%`, CAGR `-2.99%`, Sharpe `-0.43`, MaxDD `4.13%`, NTZ `88.1%`, Stops `6` | Ret `+2.91%`, CAGR `+20.59%`, Sharpe `0.94`, MaxDD `7.04%` | Ret `-35.32%`, Sharpe `-5.04`, MaxDD `39.30%` |

*(Full OOS Buy & Hold spot returns from index `581` close to `6568` close: `BTCUSDT -12.63%` [`68,290.10 -> 59,667.10`], `ETHUSDT -57.67%` [`3,927.11 -> 1,662.50`], `SOLUSDT -50.34%` [`145.88 -> 72.44`].)*

### 5.5 Live Dry-Run Smoke Verification Proof (`runner_smoke_raw.txt`)

Two consecutive executions of `runner.py --once` verified cold-start historical warmup (`544` bars) $\to$ atomic SQLite WAL checkpoint + JSONL forensic append (`CYCLE_EXECUTED`), followed immediately by warm-start idempotent replay (`CYCLE_NOOP_CURRENT`) with `dry_run: true`, `confirm_demo_orders: false`, and zero live orders:

```text
Cycle complete close_time_ms=1796169600000 weights={'BTCUSDT': 0.0, 'ETHUSDT': 0.0, 'SOLUSDT': 0.0} ann_vol=0.0000 gross_lev=0.0000
Cycle complete close_time_ms=1796169600000 weights={'BTCUSDT': 0.0, 'ETHUSDT': 0.0, 'SOLUSDT': 0.0} ann_vol=0.0000 gross_lev=0.0000
{"actions":{"BTCUSDT":"HOLD_NTZ","ETHUSDT":"HOLD_NTZ","SOLUSDT":"HOLD_NTZ"},"baseline_weights":{"BTCUSDT":0.0,"ETHUSDT":0.0,"SOLUSDT":0.3397978597896277},"close_time_ms":1796169600000,"confirm_demo_orders":false,"dry_run":true,"equity":"10000","event":"CYCLE_EXECUTED","final_weights":{"BTCUSDT":0.0,"ETHUSDT":0.0,"SOLUSDT":0.0},"gross_leverage":0.0,"hard_stop_prices":{"BTCUSDT":null,"ETHUSDT":null,"SOLUSDT":null},"orders":[],"portfolio_ann_vol":0.0,"reconciled":false,"server_now_ms":1796179797134,"target_weights":{"BTCUSDT":-0.08333700492364324,"ETHUSDT":-0.13208664247039426,"SOLUSDT":-0.031427474889641725}}
{"confirm_demo_orders":false,"event":"CYCLE_NOOP_CURRENT","server_now_ms":1796179828872,"timestamp_ms":1796169600000}
```

---

## 6. Known Limitations, Telemetry Gaps & Phase 1 Handoff

### 6.1 Analytical Review of Observed Limitations

1. **Why `friction_blocked_count == 0` Under Base VIP 0 Costs:**
   - Under `EngineConfig` defaults ($c_{\text{eff}} = 0.0008$, $H_{\text{eff}} = 25.0$), the `3x` friction gate blocks flat openings or sign flips whenever $|\mu_{\text{net}}| \cdot H_{\text{eff}} \le 6 c_{\text{eff}} = 0.0048$ (i.e., $|\mu_{\text{net}}| \le 1.92\text{ bps/bar}$).
   - Direct OOS telemetry inspection (`forensic_verify_sec5.py`) shows why zero bars hit `BLOCKED_FRICTION_GATE`: across all `1,487` symbol-bars where $|\mu_{\text{net}}| \cdot H_{\text{eff}} \le 0.0048$, Kalman drift uncertainty kept `|target_weight|` $\le 0.096618$, which remained strictly inside the cubic NTZ half-width $\delta_t$ (`min = 0.04823`, `median = 0.15000`, `max = 0.15000`; `below_thresh_open_candidates = 0`). Thus the cubic NTZ absorbed all low-drift openings via `HOLD_NTZ` before reaching the `3x` friction branch, while every actual flat `REBALANCE` opening had $|\mu_{\text{net}}| \cdot H_{\text{eff}} \ge 0.015033$ ($3.13\times$ above threshold).
   - The `3x` friction gate remains an active defense-in-depth invariant for higher-slippage/taker regimes or tighter `delta_min`, and all three branches (`flat open`, `direction flip`, `risk-reducing exit`) are verified in [test_ntz_friction_guard.py:189-233](../tests/test_ntz_friction_guard.py#L189-L233).
2. **Realized Volatility Gap (`7.16%` vs `20.0%` Cap):**
   - `sigma_target = 0.20` operates strictly as an upper risk ceiling rather than a forced volatility lever. Because mean $|t_{\text{stat}}| = 0.4499$ and `tanh(t_stat / 1.5)` yields mean $|\psi| = 0.2731$, while the median NTZ band is `0.15000`, mean ex-ante annualized volatility was `4.44%` (max `20.00%` capped by `21` `RISK_CLAMP` events), mean gross leverage was `0.1220` (max `0.6280`), and realized OOS portfolio volatility was `7.16%`. Phase 1 should preserve these frozen parameters rather than tuning leverage upwards prior to Demo soak telemetry.
3. **Negative Fold 3 & Fold 7 Behavior:**
   - Fold 3 (`BTC +4.81%`, `ETH -23.60%`, `SOL -26.31%`) experienced cross-asset trend divergence and choppy reversals, triggering `11` hard stops and a `-1.44%` fold return. Fold 7 (`335` bars, `-29%` to `-39%` crash across all three assets) triggered `6` hard stops and `-0.46%` return. While both remained tightly contained relative to `Buy & Hold` (`-16.95%` and `-35.32%`), they demonstrate that rapid correlated reversals still incur bounded stop slippage.
4. **Intra-Bar Stop & Execution Idealizations vs Exchange Microstructure:**
   - The walk-forward engine checks stops against bar OHLC (`low <= stop` / `high >= stop`) and fills at `min(open, stop)` / `max(open, stop)` with continuous weights, whereas live Bybit V5 perpetual stops depend on exchange trigger price selection (mark price vs last price), book depth at execution (`close + 15s` grace), `qtyStep` rounding (`ROUND_DOWN`), and `5 USDT` minimum notional filtering.
5. **Bybit Demo Authentication & Telemetry Gaps:**
   - Live Demo credentials (`BYBIT_DEMO_API_KEY`, `BYBIT_DEMO_API_SECRET`) have not yet been tested against live `https://api-demo.bybit.com` (`/v5/account/wallet-balance`, `/v5/position/list`, `/v5/order/create`). The smoke run fell back to `dry_run_equity="10000"` (`reconciled: false`).
   - Note also a minor telemetry artifact: `_build_idempotent_hold_decision` ([runner.py:219](../src/bocpd_kalman_ntz/app/runner.py#L219)) logs `portfolio_ann_vol=0.0` on `CYCLE_NOOP_CURRENT` fast-path no-ops (snapshot weights remain unaffected).

### 6.2 Phase 1 Go/No-Go Checklist (Before Unlocking `--confirm-demo-orders`)

Do **not** enable `--confirm-demo-orders` or allocate live capital until every item below is verified and logged:

- [ ] **1. Live Demo Credential & Endpoint Handshake:** Populate valid `BYBIT_DEMO_API_KEY` and `BYBIT_DEMO_API_SECRET` in local `.env` (never committed) and verify `runner.py --once` (still with `dry_run=True`, i.e., **without** `--confirm-demo-orders`) logs `reconciled: true` with non-zero USDT `equity` from `https://api-demo.bybit.com`.
- [ ] **2. Contract Quantization & Min-Notional Verification:** Confirm live `/v5/market/instruments-info` `qtyStep`, `tickSize`, `minOrderQty`, and `minNotionalValue` against Demo wallet equity so desired rebalance legs (`>= 0.01` weight) exceed `5 USDT` minimum notional without silent dropping.
- [ ] **3. Live Demo Order + Stop-Loss Round-Trip:** Execute one controlled single-cycle test with `--confirm-demo-orders --once` on Bybit Demo during an active signal and verify in the Bybit Demo UI / `/v5/position/list` that:
  - Order fills cleanly on `https://api-demo.bybit.com` with `order_id != null`,
  - Server-side `stopLoss` is attached at the quantized `4.5 * sigma_{t-1}` price,
  - Zero take-profit target is attached,
  - Subsequent `runner.py --once` accurately reconciles `curr_signed_qty` from `/v5/position/list`.
- [ ] **4. 14-to-30 Day Paper/Demo Soak Stability:** Run continuous 4H Demo cycles (`>= 84` consecutive 4H bars / `14` days) with zero unhandled exceptions, zero `StateCorruptionError` / `NumericalInstabilityError`, zero drift between SQLite snapshot `current_weights` and Bybit Demo positions, and forensic JSONL turnover/cost tracking aligned within expected model bounds.
- [ ] **5. Full 5-Gate Regression Re-Pass:** Confirm `.\scripts\verify_gates.ps1` exits `0` immediately prior to any promotion beyond Demo.
