"""Frozen configuration contract with explicit physical, cost, and risk invariants."""

import math
from dataclasses import dataclass

from bocpd_kalman_ntz.domain.errors import RiskGateViolationError

_VALID_SL_TRIGGER_BY: frozenset[str] = frozenset({"MarkPrice", "LastPrice", "IndexPrice"})


def _require_finite(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise RiskGateViolationError(
            f"Configuration parameter '{name}' must be finite, got {value}."
        )


@dataclass(frozen=True, slots=True)
class EngineConfig:
    """Immutable physical, statistical, risk, cost, and API configuration."""

    # Universe and bar horizon
    symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
    category: str = "linear"
    interval: str = "240"
    bar_minutes: int = 240
    bars_per_year: int = 2190
    candle_close_grace_seconds: int = 15

    # Numerical guards
    eps: float = 1e-12
    flat_weight_eps: float = 1e-9

    # Causal winsorized EWMA volatility
    n_sigma: int = 42
    winsor_clip_z: float = 5.0
    sigma_min: float = 1e-4
    sigma_init: float = 0.015

    # BOCPD conjugate Normal-Inverse-Gamma
    l_max: int = 250
    lambda_haz: float = 60.0
    k_cp: int = 3
    nig_mu_0: float = 0.0
    nig_kappa_0: float = 0.5
    nig_alpha_0: float = 2.0
    nig_beta_0: float = 2.0
    mass_norm_tol: float = 1e-12

    # Kalman local trend filter
    phi: float = 0.96
    eta: float = 15.0
    q_x: float = 0.25
    q_v: float = 0.01
    huber_c: float = 3.0

    # Portfolio targeting, multi-asset shrinkage covariance, and cubic NTZ
    sigma_target: float = 0.20
    max_gross_leverage: float = 1.0
    max_asset_weight: float = 0.50
    tau_z: float = 1.5
    cov_shrinkage: float = 0.20
    risk_aversion_gamma: float = 2.0
    sigma_w_sq_min: float = 1e-5
    sigma_w_sq_init: float = 1e-4
    delta_min: float = 0.01
    delta_max: float = 0.15
    friction_multiplier: float = 3.0
    hard_stop_sigma_mult: float = 4.5

    # Funding & Bybit VIP 0 transaction costs
    funding_ewma_span: int = 18
    default_funding_interval_minutes: int = 480
    taker_fee_rate: float = 0.00055
    maker_fee_rate: float = 0.00020
    slippage_rate: float = 0.00025
    extra_cost_rate: float = 0.0

    # Baseline shadow parameters (Donchian 20/10 + Dual-EMA 12/48)
    donchian_entry_window: int = 20
    donchian_exit_window: int = 10
    ema_fast_span: int = 12
    ema_slow_span: int = 48

    # Purged walk-forward schedule
    wf_warmup_bars: int = 540
    wf_purge_bars: int = 42
    wf_fold_bars: int = 900

    # Bybit V5 endpoints and HTTP parameters
    bybit_mainnet_url: str = "https://api.bybit.com"
    bybit_demo_url: str = "https://api-demo.bybit.com"
    bybit_recv_window_ms: int = 5000
    http_timeout_seconds: float = 30.0
    sl_trigger_by: str = "MarkPrice"
    min_demo_equity_warning_usdt: float = 25000.0
    stop_sync_min_rel_diff: float = 0.0025

    def __post_init__(self) -> None:
        if not self.symbols or len(set(self.symbols)) != len(self.symbols):
            raise RiskGateViolationError("symbols must be a non-empty tuple of unique symbols.")
        if self.bar_minutes <= 0 or self.bars_per_year <= 0:
            raise RiskGateViolationError("bar_minutes and bars_per_year must be positive.")
        if self.candle_close_grace_seconds < 0:
            raise RiskGateViolationError("candle_close_grace_seconds must be non-negative.")

        float_fields: tuple[tuple[str, float], ...] = (
            ("eps", self.eps),
            ("flat_weight_eps", self.flat_weight_eps),
            ("winsor_clip_z", self.winsor_clip_z),
            ("sigma_min", self.sigma_min),
            ("sigma_init", self.sigma_init),
            ("lambda_haz", self.lambda_haz),
            ("nig_mu_0", self.nig_mu_0),
            ("nig_kappa_0", self.nig_kappa_0),
            ("nig_alpha_0", self.nig_alpha_0),
            ("nig_beta_0", self.nig_beta_0),
            ("mass_norm_tol", self.mass_norm_tol),
            ("phi", self.phi),
            ("eta", self.eta),
            ("q_x", self.q_x),
            ("q_v", self.q_v),
            ("huber_c", self.huber_c),
            ("sigma_target", self.sigma_target),
            ("max_gross_leverage", self.max_gross_leverage),
            ("max_asset_weight", self.max_asset_weight),
            ("tau_z", self.tau_z),
            ("cov_shrinkage", self.cov_shrinkage),
            ("risk_aversion_gamma", self.risk_aversion_gamma),
            ("sigma_w_sq_min", self.sigma_w_sq_min),
            ("sigma_w_sq_init", self.sigma_w_sq_init),
            ("delta_min", self.delta_min),
            ("delta_max", self.delta_max),
            ("friction_multiplier", self.friction_multiplier),
            ("hard_stop_sigma_mult", self.hard_stop_sigma_mult),
            ("taker_fee_rate", self.taker_fee_rate),
            ("maker_fee_rate", self.maker_fee_rate),
            ("slippage_rate", self.slippage_rate),
            ("extra_cost_rate", self.extra_cost_rate),
            ("http_timeout_seconds", self.http_timeout_seconds),
            ("min_demo_equity_warning_usdt", self.min_demo_equity_warning_usdt),
            ("stop_sync_min_rel_diff", self.stop_sync_min_rel_diff),
        )
        for name, value in float_fields:
            _require_finite(name, value)

        if self.eps <= 0.0 or self.flat_weight_eps <= 0.0:
            raise RiskGateViolationError("eps and flat_weight_eps must be strictly positive.")
        if self.n_sigma < 1:
            raise RiskGateViolationError("n_sigma must be >= 1.")
        if (
            self.winsor_clip_z <= 0.0
            or self.sigma_min <= 0.0
            or self.sigma_init < self.sigma_min
        ):
            raise RiskGateViolationError(
                "Volatility bounds invalid: sigma_init >= sigma_min > 0 required."
            )
        if self.l_max < self.k_cp or self.k_cp < 0:
            raise RiskGateViolationError("Require l_max >= k_cp >= 0.")
        if self.lambda_haz <= 1.0:
            raise RiskGateViolationError("lambda_haz must be > 1.0 so hazard rate stays in (0, 1).")
        if self.nig_kappa_0 <= 0.0 or self.nig_alpha_0 <= 0.0 or self.nig_beta_0 <= 0.0:
            raise RiskGateViolationError(
                "NIG prior parameters kappa_0, alpha_0, beta_0 must be > 0."
            )
        if self.mass_norm_tol <= 0.0:
            raise RiskGateViolationError("mass_norm_tol must be > 0.")
        if not (0.0 < self.phi < 1.0):
            raise RiskGateViolationError("phi must lie strictly in (0, 1).")
        if self.eta < 0.0 or self.q_x <= 0.0 or self.q_v <= 0.0 or self.huber_c <= 0.0:
            raise RiskGateViolationError("Kalman eta >= 0 and q_x, q_v, huber_c > 0 required.")
        if not (0.0 < self.max_gross_leverage <= 1.0):
            raise RiskGateViolationError("max_gross_leverage must lie in (0, 1.0].")
        if not (0.0 < self.max_asset_weight <= self.max_gross_leverage):
            raise RiskGateViolationError("max_asset_weight must lie in (0, max_gross_leverage].")
        if self.sigma_target <= 0.0 or self.tau_z <= 0.0:
            raise RiskGateViolationError("sigma_target and tau_z must be > 0.")
        if not (0.0 <= self.cov_shrinkage <= 1.0):
            raise RiskGateViolationError("cov_shrinkage must lie in [0, 1].")
        if self.risk_aversion_gamma <= 0.0:
            raise RiskGateViolationError("risk_aversion_gamma must be > 0.")
        if self.sigma_w_sq_min <= 0.0 or self.sigma_w_sq_init < self.sigma_w_sq_min:
            raise RiskGateViolationError("sigma_w_sq_init >= sigma_w_sq_min > 0 required.")
        if self.delta_min <= 0.0 or self.delta_max < self.delta_min:
            raise RiskGateViolationError("Require 0 < delta_min <= delta_max.")
        if self.friction_multiplier <= 0.0 or self.hard_stop_sigma_mult <= 0.0:
            raise RiskGateViolationError(
                "friction_multiplier and hard_stop_sigma_mult must be > 0."
            )
        if self.funding_ewma_span < 1 or self.default_funding_interval_minutes <= 0:
            raise RiskGateViolationError(
                "funding_ewma_span >= 1 and funding interval > 0 required."
            )
        if self.taker_fee_rate < 0.0 or self.maker_fee_rate < 0.0 or self.slippage_rate < 0.0:
            raise RiskGateViolationError("Fee and slippage rates must be non-negative.")
        if self.extra_cost_rate < 0.0:
            raise RiskGateViolationError("extra_cost_rate must be non-negative.")
        if self.donchian_entry_window < 2 or self.donchian_exit_window < 1:
            raise RiskGateViolationError("Donchian windows must satisfy entry >= 2 and exit >= 1.")
        if self.ema_fast_span < 1 or self.ema_slow_span <= self.ema_fast_span:
            raise RiskGateViolationError("Require 1 <= ema_fast_span < ema_slow_span.")
        if (
            self.wf_warmup_bars < self.ema_slow_span
            or self.wf_purge_bars < 0
            or self.wf_fold_bars < 1
        ):
            raise RiskGateViolationError("Walk-forward bar lengths are invalid.")
        if self.bybit_recv_window_ms <= 0 or self.http_timeout_seconds <= 0.0:
            raise RiskGateViolationError("Bybit recv_window and HTTP timeout must be positive.")
        if self.sl_trigger_by not in _VALID_SL_TRIGGER_BY:
            raise RiskGateViolationError(
                f"sl_trigger_by must be one of {sorted(_VALID_SL_TRIGGER_BY)}, "
                f"got {self.sl_trigger_by!r}."
            )
        if self.min_demo_equity_warning_usdt <= 0.0:
            raise RiskGateViolationError(
                "min_demo_equity_warning_usdt must be strictly positive."
            )
        if isinstance(self.stop_sync_min_rel_diff, bool) or not (
            0.0 <= self.stop_sync_min_rel_diff < 0.50
        ):
            raise RiskGateViolationError(
                "stop_sync_min_rel_diff must satisfy 0.0 <= value < 0.50, "
                f"got {self.stop_sync_min_rel_diff!r}."
            )

    @property
    def alpha_sigma(self) -> float:
        """EWMA decay parameter 2 / (N_sigma + 1)."""
        return 2.0 / float(self.n_sigma + 1)

    @property
    def alpha_funding(self) -> float:
        """EWMA decay parameter for settled funding drift."""
        return 2.0 / float(self.funding_ewma_span + 1)

    @property
    def c_eff(self) -> float:
        """Effective one-way execution cost rate (taker fee + slippage + extra stress)."""
        return self.taker_fee_rate + self.slippage_rate + self.extra_cost_rate

    @property
    def h_eff(self) -> float:
        """Effective drift persistence horizon 1 / (1 - phi)."""
        return 1.0 / (1.0 - self.phi)

    @property
    def hazard_rate(self) -> float:
        """Constant BOCPD hazard probability 1 / lambda_haz."""
        return 1.0 / self.lambda_haz

    @property
    def interval_ms(self) -> int:
        """Bar duration in milliseconds."""
        return self.bar_minutes * 60_000
