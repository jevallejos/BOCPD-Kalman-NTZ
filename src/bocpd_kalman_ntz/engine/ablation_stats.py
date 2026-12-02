"""Statistical significance tests and NTZ saturation diagnostics for Phase 0.5 ablation."""

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from bocpd_kalman_ntz.domain.errors import NumericalInstabilityError, RiskGateViolationError


def _as_1d_finite_float_array(
    values: Sequence[float] | NDArray[np.float64],
    label: str,
) -> NDArray[np.float64]:
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise NumericalInstabilityError(
            f"{label} could not be converted to a float64 array."
        ) from exc

    if arr.ndim != 1:
        raise NumericalInstabilityError(f"{label} must be 1D, got shape {arr.shape}.")
    if arr.size == 0:
        raise NumericalInstabilityError(f"{label} must be non-empty.")
    if not bool(np.all(np.isfinite(arr))):
        raise NumericalInstabilityError(f"{label} contains non-finite values.")
    return arr


def _validate_positive_finite(value: float, label: str) -> float:
    if not math.isfinite(value) or value <= 0.0:
        raise RiskGateViolationError(f"{label} must be finite and > 0, got {value!r}.")
    return float(value)


def _validate_positive_int(value: int, label: str) -> int:
    if isinstance(value, bool) or value <= 0:
        raise RiskGateViolationError(f"{label} must be a positive integer, got {value!r}.")
    return int(value)


def jobson_korkie_memmel_test(
    returns_a: Sequence[float] | NDArray[np.float64],
    returns_b: Sequence[float] | NDArray[np.float64],
    eps: float = 1e-12,
    bars_per_year: int = 2190,
) -> tuple[float, float, float]:
    """Perform Memmel (2003) Jobson-Korkie asymptotic Sharpe equality test on paired returns."""
    eps_val = _validate_positive_finite(eps, "eps")
    bpy = _validate_positive_int(bars_per_year, "bars_per_year")

    arr_a = _as_1d_finite_float_array(returns_a, "returns_a")
    arr_b = _as_1d_finite_float_array(returns_b, "returns_b")

    if arr_a.size != arr_b.size:
        raise NumericalInstabilityError(
            f"returns_a and returns_b must have equal length, got {arr_a.size} and {arr_b.size}."
        )
    if arr_a.size < 2:
        raise NumericalInstabilityError(
            f"At least 2 observations are required for Sharpe comparison, got {arr_a.size}."
        )

    n_bars = int(arr_a.size)
    mean_a = float(np.mean(arr_a))
    mean_b = float(np.mean(arr_b))
    std_a = float(np.std(arr_a, ddof=1))
    std_b = float(np.std(arr_b, ddof=1))

    if not (
        math.isfinite(mean_a)
        and math.isfinite(mean_b)
        and math.isfinite(std_a)
        and math.isfinite(std_b)
    ):
        raise NumericalInstabilityError("Sample mean or std overflowed to non-finite values.")

    if std_a <= eps_val and std_b <= eps_val:
        return (0.0, 0.0, 1.0)
    if std_a <= eps_val or std_b <= eps_val:
        raise NumericalInstabilityError(
            f"Exactly one return series has degenerate std <= eps ({std_a:.3e}, {std_b:.3e})."
        )

    sr_a = mean_a / std_a
    sr_b = mean_b / std_b
    corr_matrix = np.corrcoef(arr_a, arr_b)
    rho_raw = float(corr_matrix[0, 1])
    if not math.isfinite(rho_raw):
        raise NumericalInstabilityError("Sample correlation between return series is non-finite.")
    rho = float(np.clip(rho_raw, -1.0, 1.0))

    theta = (1.0 / float(n_bars)) * (
        2.0 * (1.0 - rho)
        + 0.5 * (sr_a * sr_a + sr_b * sr_b - 2.0 * sr_a * sr_b * rho * rho)
    )
    if not (math.isfinite(sr_a) and math.isfinite(sr_b) and math.isfinite(theta)):
        raise NumericalInstabilityError("Memmel Sharpe test intermediate statistic is non-finite.")

    if abs(sr_a - sr_b) <= eps_val and theta <= eps_val:
        return (0.0, 0.0, 1.0)

    z_stat = (sr_a - sr_b) / math.sqrt(max(theta, eps_val))
    p_value = float(2.0 * float(norm.sf(abs(z_stat))))
    sr_diff_ann = (sr_a - sr_b) * math.sqrt(float(bpy))

    if not (math.isfinite(z_stat) and math.isfinite(p_value) and math.isfinite(sr_diff_ann)):
        raise NumericalInstabilityError("Memmel Sharpe test output is non-finite.")

    return (float(sr_diff_ann), float(z_stat), float(min(1.0, max(0.0, p_value))))


def newey_west_hac_ttest(
    returns_a: Sequence[float] | NDArray[np.float64],
    returns_b: Sequence[float] | NDArray[np.float64],
    max_lag: int | None = None,
    eps: float = 1e-12,
    bars_per_year: int = 2190,
) -> tuple[float, float, float, int]:
    """Perform Newey-West HAC paired t-test on return differentials r_a - r_b."""
    eps_val = _validate_positive_finite(eps, "eps")
    bpy = _validate_positive_int(bars_per_year, "bars_per_year")
    if max_lag is not None and (isinstance(max_lag, bool) or max_lag < 0):
        raise RiskGateViolationError(f"max_lag must be None or >= 0, got {max_lag!r}.")

    arr_a = _as_1d_finite_float_array(returns_a, "returns_a")
    arr_b = _as_1d_finite_float_array(returns_b, "returns_b")

    if arr_a.size != arr_b.size:
        raise NumericalInstabilityError(
            f"returns_a and returns_b must have equal length, got {arr_a.size} and {arr_b.size}."
        )
    if arr_a.size < 2:
        raise NumericalInstabilityError(
            f"At least 2 observations are required for HAC t-test, got {arr_a.size}."
        )

    n_bars = int(arr_a.size)
    if max_lag is None:
        auto_lag = math.floor(4.0 * ((float(n_bars) / 100.0) ** (2.0 / 9.0)))
        lag_used = min(n_bars - 1, max(0, int(auto_lag)))
    else:
        lag_used = min(n_bars - 1, int(max_lag))

    diff = arr_a - arr_b
    if not bool(np.all(np.isfinite(diff))):
        raise NumericalInstabilityError("Return differential contains non-finite values.")

    d_bar = float(np.mean(diff))
    if not math.isfinite(d_bar):
        raise NumericalInstabilityError("Mean return differential is non-finite.")

    resid = diff - d_bar
    mean_diff_ann = d_bar * float(bpy)

    gamma_0 = float(np.dot(resid, resid)) / float(n_bars)
    omega = gamma_0
    for k in range(1, lag_used + 1):
        bartlett_weight = 1.0 - (float(k) / float(lag_used + 1))
        gamma_k = float(np.dot(resid[k:], resid[:-k])) / float(n_bars)
        omega += 2.0 * bartlett_weight * gamma_k

    if not (math.isfinite(mean_diff_ann) and math.isfinite(omega)):
        raise NumericalInstabilityError("Newey-West HAC variance or mean diff is non-finite.")

    if abs(d_bar) <= eps_val and omega <= eps_val:
        return (0.0, 0.0, 1.0, lag_used)

    std_err = math.sqrt(max(omega, eps_val) / float(n_bars))
    t_stat = d_bar / std_err
    p_value = float(2.0 * float(norm.sf(abs(t_stat))))

    if not (math.isfinite(t_stat) and math.isfinite(p_value)):
        raise NumericalInstabilityError("Newey-West HAC t-test output is non-finite.")

    return (float(mean_diff_ann), float(t_stat), float(min(1.0, max(0.0, p_value))), lag_used)


def compute_ntz_saturation_stats(
    deltas: Sequence[float] | NDArray[np.float64],
    delta_min: float,
    delta_max: float,
    tol: float = 1e-12,
) -> dict[str, float]:
    """Compute distribution summary and floor/ceiling saturation percentages for NTZ half-widths."""
    d_min = _validate_positive_finite(delta_min, "delta_min")
    if not math.isfinite(delta_max) or delta_max < d_min:
        raise RiskGateViolationError(
            f"delta_max must be finite and >= delta_min ({d_min}), got {delta_max!r}."
        )
    if not math.isfinite(tol) or tol < 0.0:
        raise RiskGateViolationError(f"tol must be finite and >= 0, got {tol!r}.")

    arr = _as_1d_finite_float_array(deltas, "deltas")

    pct_floor = 100.0 * float(np.mean(arr <= (d_min + tol)))
    pct_ceiling = 100.0 * float(np.mean(arr >= (float(delta_max) - tol)))

    return {
        "min": float(np.min(arr)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "max": float(np.max(arr)),
        "pct_at_floor": float(min(100.0, max(0.0, pct_floor))),
        "pct_at_ceiling": float(min(100.0, max(0.0, pct_ceiling))),
    }


def ledoit_wolf_sharpe_hac_test(
    returns_a: Sequence[float] | NDArray[np.float64],
    returns_b: Sequence[float] | NDArray[np.float64],
    bars_per_year: int = 2190,
    max_lag: int | None = None,
    eps: float = 1e-12,
) -> tuple[float, float, float, int]:
    """Perform Ledoit-Wolf (2008) Bartlett HAC asymptotic Sharpe equality test."""
    eps_val = _validate_positive_finite(eps, "eps")
    bpy = _validate_positive_int(bars_per_year, "bars_per_year")
    if max_lag is not None and (isinstance(max_lag, bool) or max_lag < 0):
        raise RiskGateViolationError(f"max_lag must be None or >= 0, got {max_lag!r}.")

    arr_a = _as_1d_finite_float_array(returns_a, "returns_a")
    arr_b = _as_1d_finite_float_array(returns_b, "returns_b")

    if arr_a.size != arr_b.size:
        raise NumericalInstabilityError(
            f"returns_a and returns_b must have equal length, got {arr_a.size} and {arr_b.size}."
        )
    if arr_a.size < 2:
        raise NumericalInstabilityError(
            f"At least 2 observations are required for Sharpe comparison, got {arr_a.size}."
        )

    n_bars = int(arr_a.size)
    if max_lag is None:
        auto_lag = math.floor(4.0 * ((float(n_bars) / 100.0) ** (2.0 / 9.0)))
        lag_used = min(n_bars - 1, max(0, int(auto_lag)))
    else:
        lag_used = min(n_bars - 1, int(max_lag))

    mu_a = float(np.mean(arr_a))
    mu_b = float(np.mean(arr_b))
    sq_a = arr_a * arr_a
    sq_b = arr_b * arr_b
    gamma_a = float(np.mean(sq_a))
    gamma_b = float(np.mean(sq_b))
    centered_a = arr_a - mu_a
    centered_b = arr_b - mu_b
    var_a = float(np.mean(centered_a * centered_a))
    var_b = float(np.mean(centered_b * centered_b))
    std_a = math.sqrt(max(0.0, var_a))
    std_b = math.sqrt(max(0.0, var_b))

    if not (
        math.isfinite(mu_a)
        and math.isfinite(mu_b)
        and math.isfinite(gamma_a)
        and math.isfinite(gamma_b)
        and math.isfinite(var_a)
        and math.isfinite(var_b)
        and math.isfinite(std_a)
        and math.isfinite(std_b)
    ):
        raise NumericalInstabilityError("Sample moments overflowed to non-finite values.")

    if std_a <= eps_val and std_b <= eps_val:
        return (0.0, 0.0, 1.0, lag_used)
    if std_a <= eps_val or std_b <= eps_val:
        raise NumericalInstabilityError(
            f"Exactly one return series has degenerate std <= eps ({std_a:.3e}, {std_b:.3e})."
        )

    sr_a = mu_a / std_a
    sr_b = mu_b / std_b
    if not (math.isfinite(sr_a) and math.isfinite(sr_b)):
        raise NumericalInstabilityError("Per-bar Sharpe ratio overflowed to non-finite values.")

    moments = np.column_stack((centered_a, centered_b, sq_a - gamma_a, sq_b - gamma_b))
    gamma_0 = (moments.T @ moments) / float(n_bars)
    psi_hat = gamma_0.copy()
    for k in range(1, lag_used + 1):
        bartlett_weight = 1.0 - (float(k) / float(lag_used + 1))
        gamma_k = (moments[k:].T @ moments[:-k]) / float(n_bars)
        psi_hat = psi_hat + bartlett_weight * (gamma_k + gamma_k.T)

    denom_a = std_a**3
    denom_b = std_b**3
    if (
        not math.isfinite(denom_a)
        or not math.isfinite(denom_b)
        or denom_a <= 0.0
        or denom_b <= 0.0
    ):
        raise NumericalInstabilityError("Ledoit-Wolf gradient denominator is invalid.")

    grad = np.array(
        [
            gamma_a / denom_a,
            -gamma_b / denom_b,
            -mu_a / (2.0 * denom_a),
            mu_b / (2.0 * denom_b),
        ],
        dtype=np.float64,
    )

    if not (bool(np.all(np.isfinite(psi_hat))) and bool(np.all(np.isfinite(grad)))):
        raise NumericalInstabilityError("Ledoit-Wolf HAC matrix or gradient is non-finite.")

    quad_form = float(grad @ psi_hat @ grad)
    if not math.isfinite(quad_form):
        raise NumericalInstabilityError("Ledoit-Wolf quadratic variance estimate is non-finite.")

    if abs(sr_a - sr_b) <= eps_val and quad_form <= eps_val:
        return (0.0, 0.0, 1.0, lag_used)

    if quad_form <= 0.0:
        fallback_quad = float(grad @ gamma_0 @ grad)
        if not math.isfinite(fallback_quad):
            raise NumericalInstabilityError(
                "Ledoit-Wolf lag-0 fallback variance estimate is non-finite."
            )
        quad_form = max(fallback_quad, eps_val)

    se_lw = math.sqrt(max(quad_form, eps_val) / float(n_bars))
    z_lw = (sr_a - sr_b) / se_lw
    p_value = float(2.0 * float(norm.sf(abs(z_lw))))
    sr_diff_ann = (sr_a - sr_b) * math.sqrt(float(bpy))

    if not (math.isfinite(z_lw) and math.isfinite(p_value) and math.isfinite(sr_diff_ann)):
        raise NumericalInstabilityError("Ledoit-Wolf Sharpe test output is non-finite.")

    return (float(sr_diff_ann), float(z_lw), float(min(1.0, max(0.0, p_value))), lag_used)
