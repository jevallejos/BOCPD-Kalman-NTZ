"""BOCPD-coupled 2D local-trend Kalman filter with Huberized innovation and Joseph update."""

import math

import numpy as np

from bocpd_kalman_ntz.domain.config import EngineConfig
from bocpd_kalman_ntz.domain.errors import NumericalInstabilityError
from bocpd_kalman_ntz.domain.types import KalmanState

_PSD_EIG_TOL = -1e-15


def initial_kalman_state(initial_price: float, config: EngineConfig) -> KalmanState:
    """Initialize the 2D local-trend Kalman state from the first observed close price."""
    if not math.isfinite(initial_price) or initial_price <= 0.0:
        raise NumericalInstabilityError(
            f"Initial price must be finite and strictly positive, got {initial_price!r}."
        )
    if not math.isfinite(config.eps) or config.eps <= 0.0:
        raise NumericalInstabilityError(
            f"config.eps must be finite and strictly positive, got {config.eps!r}."
        )
    if not math.isfinite(config.sigma_init) or config.sigma_init < config.sigma_min:
        raise NumericalInstabilityError(
            f"config.sigma_init must be finite and >= sigma_min, got {config.sigma_init!r}."
        )

    x0 = math.log(max(float(initial_price), config.eps))
    var0 = config.sigma_init * config.sigma_init
    if not math.isfinite(x0) or not math.isfinite(var0) or var0 <= 0.0:
        raise NumericalInstabilityError(
            "Initial Kalman state parameters are non-finite or invalid."
        )

    return KalmanState(
        x_hat=x0,
        v_hat=0.0,
        cov=((var0, 0.0), (0.0, var0)),
        step_count=0,
    )


def update_kalman_trend(
    state: KalmanState,
    close_price: float,
    sigma_prev: float,
    p_cp: float,
    config: EngineConfig,
) -> KalmanState:
    """Perform one predict-update cycle with BOCPD process-noise scaling and Joseph update."""
    if not math.isfinite(close_price) or close_price <= 0.0:
        raise NumericalInstabilityError(
            f"Close price must be finite and strictly positive, got {close_price!r}."
        )
    if not math.isfinite(sigma_prev) or sigma_prev < config.sigma_min or sigma_prev <= 0.0:
        raise NumericalInstabilityError(
            f"sigma_prev must be finite and >= sigma_min ({config.sigma_min}), "
            f"got {sigma_prev!r}."
        )
    if not math.isfinite(p_cp) or not (0.0 <= p_cp <= 1.0):
        raise NumericalInstabilityError(
            f"Changepoint probability p_cp must lie in [0, 1], got {p_cp!r}."
        )
    if state.step_count < 0:
        raise NumericalInstabilityError(
            f"Kalman state step_count must be non-negative, got {state.step_count}."
        )
    if not (math.isfinite(state.x_hat) and math.isfinite(state.v_hat)):
        raise NumericalInstabilityError("Kalman state vector contains non-finite entries.")

    p_prev_mat = np.asarray(state.cov, dtype=np.float64)
    if p_prev_mat.shape != (2, 2) or not np.all(np.isfinite(p_prev_mat)):
        raise NumericalInstabilityError("Kalman state covariance must be a finite 2x2 matrix.")
    if float(p_prev_mat[0, 0]) <= 0.0 or float(p_prev_mat[1, 1]) <= 0.0:
        raise NumericalInstabilityError("Kalman input covariance diagonal entries must be > 0.")

    p_prev_sym = 0.5 * (p_prev_mat + p_prev_mat.T)
    if float(np.min(np.linalg.eigvalsh(p_prev_sym))) < _PSD_EIG_TOL:
        raise NumericalInstabilityError("Kalman input covariance failed PSD verification.")

    y_t = math.log(max(float(close_price), config.eps))
    if not math.isfinite(y_t):
        raise NumericalInstabilityError(f"Observed log price is non-finite for {close_price!r}.")

    f_mat = np.array([[1.0, 1.0], [0.0, config.phi]], dtype=np.float64)
    h_mat = np.array([[1.0, 0.0]], dtype=np.float64)
    s_prev_vec = np.array([state.x_hat, state.v_hat], dtype=np.float64)

    sigma_sq = float(sigma_prev) * float(sigma_prev)
    q_scale = sigma_sq * (1.0 + config.eta * float(p_cp))
    q_mat = np.diag(np.array([q_scale * config.q_x, q_scale * config.q_v], dtype=np.float64))
    r_var = sigma_sq

    s_pred = f_mat @ s_prev_vec
    p_pred_raw = f_mat @ p_prev_mat @ f_mat.T + q_mat
    p_pred = 0.5 * (p_pred_raw + p_pred_raw.T)

    innov = float(y_t - s_pred[0])
    s_innov = float(p_pred[0, 0] + r_var)
    if not math.isfinite(innov):
        raise NumericalInstabilityError("Kalman innovation is non-finite.")
    if not math.isfinite(s_innov) or s_innov <= config.eps:
        raise NumericalInstabilityError(
            f"Kalman innovation variance must be finite and > eps, got {s_innov!r}."
        )

    huber_bound = config.huber_c * math.sqrt(s_innov)
    innov_clipped = float(np.clip(innov, -huber_bound, huber_bound))

    k_gain = (p_pred @ h_mat.T) / s_innov
    s_post = s_pred + k_gain[:, 0] * innov_clipped

    # Joseph-form covariance update preserves symmetry and positive semi-definiteness.
    i_kh = np.eye(2, dtype=np.float64) - k_gain @ h_mat
    p_joseph = i_kh @ p_pred @ i_kh.T + (k_gain @ k_gain.T) * r_var
    p_post = 0.5 * (p_joseph + p_joseph.T)

    if not (np.all(np.isfinite(s_post)) and np.all(np.isfinite(p_post))):
        raise NumericalInstabilityError("Kalman posterior state or covariance is non-finite.")
    if float(p_post[0, 0]) <= 0.0 or float(p_post[1, 1]) <= 0.0:
        raise NumericalInstabilityError(
            "Kalman posterior covariance diagonal entries must be strictly positive."
        )

    min_eig = float(np.min(np.linalg.eigvalsh(p_post)))
    if not math.isfinite(min_eig) or min_eig < _PSD_EIG_TOL:
        raise NumericalInstabilityError(
            f"Kalman posterior covariance failed PSD check: min eigenvalue={min_eig!r}."
        )

    return KalmanState(
        x_hat=float(s_post[0]),
        v_hat=float(s_post[1]),
        cov=(
            (float(p_post[0, 0]), float(p_post[0, 1])),
            (float(p_post[1, 0]), float(p_post[1, 1])),
        ),
        step_count=state.step_count + 1,
    )
