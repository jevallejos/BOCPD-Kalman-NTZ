"""Mathematical invariant and red-team stress tests for math layer."""

import math

import numpy as np
import pytest
from scipy.stats import t as student_t

from bocpd_kalman_ntz.domain import EngineConfig, NumericalInstabilityError
from bocpd_kalman_ntz.math import (
    initial_bocpd_state,
    initial_kalman_state,
    initial_volatility_state,
    safe_log_return,
    student_t_log_predictive,
    update_bocpd,
    update_kalman_trend,
    update_volatility,
)


def test_student_t_log_predictive_matches_scipy_exact() -> None:
    """Verify log-space Student-t predictive matches scipy.stats.t.logpdf."""
    mu = np.array([0.0, 0.75, -1.5, 0.05, -2.5], dtype=np.float64)
    kappa = np.array([0.5, 5.0, 25.0, 250.5, 3.5], dtype=np.float64)
    alpha = np.array([2.0, 4.5, 14.5, 127.0, 3.25], dtype=np.float64)
    beta = np.array([2.0, 1.5, 10.0, 115.0, 8.0], dtype=np.float64)

    df = 2.0 * alpha
    scale = np.sqrt(beta * (kappa + 1.0) / (alpha * kappa))

    for z_val in (-30.0, -7.5, -1.25, 0.0, 0.85, 7.5, 30.0):
        actual = student_t_log_predictive(z_val, mu, kappa, alpha, beta)
        expected = np.asarray(student_t.logpdf(z_val, df=df, loc=mu, scale=scale), dtype=np.float64)
        assert actual.shape == mu.shape
        assert np.all(np.isfinite(actual))
        assert np.allclose(actual, expected, rtol=0.0, atol=1e-11)


def test_bocpd_and_volatility_10k_step_stress_with_flats_and_shocks() -> None:
    """Stress-test 10,000 bars with 500-bar flat regimes and +/-25 sigma shocks."""
    config = EngineConfig()
    rng = np.random.default_rng(20260401)

    vol_state = initial_volatility_state(config)
    bocpd_state = initial_bocpd_state(config)
    price = 100.0

    flat_ranges = (range(500, 1000), range(5000, 5500))
    pos_shock_steps = {1000, 5500}
    neg_shock_steps = {2500, 7500}
    shock_steps = pos_shock_steps | neg_shock_steps

    for step in range(10_000):
        in_flat = any(step in r for r in flat_ranges)
        if step == 0 or in_flat:
            next_price = price
        elif step in pos_shock_steps:
            next_price = price * math.exp(25.0 * vol_state.sigma)
        elif step in neg_shock_steps:
            next_price = price * math.exp(-25.0 * vol_state.sigma)
        elif 6000 <= step < 7500:
            next_price = price * math.exp(float(rng.normal(0.001, 0.03)))
        else:
            next_price = price * math.exp(float(rng.normal(0.0005, 0.01)))

        price = next_price
        vol_step = update_volatility(vol_state, price, config)
        vol_state = vol_step.state
        bocpd_state = update_bocpd(bocpd_state, vol_step.z_score, config)

        assert math.isfinite(vol_step.sigma_prev)
        assert math.isfinite(vol_step.sigma_curr)
        assert vol_step.sigma_prev >= config.sigma_min
        assert vol_step.sigma_curr >= config.sigma_min

        if in_flat:
            assert vol_step.log_return == 0.0
            assert vol_step.z_score == 0.0
            assert vol_step.sigma_curr >= config.sigma_min

        n_runs = len(bocpd_state.run_probs)
        assert n_runs <= config.l_max + 1
        assert len(bocpd_state.log_run_probs) == n_runs
        assert len(bocpd_state.mu) == n_runs
        assert len(bocpd_state.kappa) == n_runs
        assert len(bocpd_state.alpha) == n_runs
        assert len(bocpd_state.beta) == n_runs

        probs = np.asarray(bocpd_state.run_probs, dtype=np.float64)
        log_probs = np.asarray(bocpd_state.log_run_probs, dtype=np.float64)
        assert np.all(np.isfinite(probs))
        assert np.all(np.isfinite(log_probs))
        assert np.all(probs >= 0.0)
        assert np.all(np.isfinite(bocpd_state.mu))
        assert np.all(np.isfinite(bocpd_state.kappa))
        assert np.all(np.isfinite(bocpd_state.alpha))
        assert np.all(np.isfinite(bocpd_state.beta))

        assert abs(float(np.sum(probs)) - 1.0) < 1e-12
        assert math.isfinite(bocpd_state.p_cp)
        assert 0.0 <= bocpd_state.p_cp <= 1.0

        if step in shock_steps:
            assert bocpd_state.p_cp > 0.5


def test_bocpd_detects_positive_and_negative_25_sigma_jumps() -> None:
    """Verify p_cp spikes above 0.5 immediately on +/-25 sigma shocks after calm bars."""
    config = EngineConfig()
    rng = np.random.default_rng(77)

    for sign in (1.0, -1.0):
        vol_state = initial_volatility_state(config)
        bocpd_state = initial_bocpd_state(config)
        price = 500.0

        for step in range(150):
            if step > 0:
                price = price * math.exp(float(rng.normal(0.0, 0.008)))
            vol_step = update_volatility(vol_state, price, config)
            vol_state = vol_step.state
            bocpd_state = update_bocpd(bocpd_state, vol_step.z_score, config)

        shock_price = price * math.exp(sign * 25.0 * vol_state.sigma)
        shock_vol = update_volatility(vol_state, shock_price, config)
        shock_bocpd = update_bocpd(bocpd_state, shock_vol.z_score, config)
        assert shock_bocpd.p_cp > 0.5


def test_kalman_joseph_form_invariants_and_huber_clipping() -> None:
    """Verify Kalman symmetry, positivity, PSD eigenvalues, and Huber outlier bound."""
    config = EngineConfig()
    rng = np.random.default_rng(999)

    price = 250.0
    vol_state = initial_volatility_state(config)
    bocpd_state = initial_bocpd_state(config)
    kalman_state = initial_kalman_state(price, config)

    for step in range(1200):
        if 300 <= step < 800:
            next_price = price
        elif step == 800:
            next_price = price * math.exp(25.0 * vol_state.sigma)
        elif step == 1000:
            next_price = price * math.exp(-25.0 * vol_state.sigma)
        else:
            next_price = price * math.exp(float(rng.normal(0.0004, 0.012)))

        price = next_price
        vol_step = update_volatility(vol_state, price, config)
        vol_state = vol_step.state
        bocpd_state = update_bocpd(bocpd_state, vol_step.z_score, config)
        kalman_state = update_kalman_trend(
            kalman_state,
            price,
            vol_step.sigma_prev,
            bocpd_state.p_cp,
            config,
        )

        p_mat = np.array(kalman_state.cov, dtype=np.float64)
        assert p_mat.shape == (2, 2)
        assert np.all(np.isfinite(p_mat))
        assert math.isfinite(kalman_state.x_hat)
        assert math.isfinite(kalman_state.v_hat)
        assert math.isclose(kalman_state.p12, kalman_state.p21, rel_tol=0.0, abs_tol=1e-15)
        assert kalman_state.p11 > 0.0
        assert kalman_state.p22 > 0.0
        eigvals = np.linalg.eigvalsh(p_mat)
        assert np.all(eigvals >= 0.0)

    # Huber clipping must saturate extreme innovations identically regardless of shock size.
    base_price = 100.0
    base_state = initial_kalman_state(base_price, config)
    sigma_prev = 0.01
    p_cp = 0.75
    normal_state = update_kalman_trend(
        base_state, base_price * math.exp(0.5 * sigma_prev), sigma_prev, p_cp, config
    )
    pos_25 = update_kalman_trend(
        base_state, base_price * math.exp(25.0 * sigma_prev), sigma_prev, p_cp, config
    )
    pos_100 = update_kalman_trend(
        base_state, base_price * math.exp(100.0 * sigma_prev), sigma_prev, p_cp, config
    )
    neg_25 = update_kalman_trend(
        base_state, base_price * math.exp(-25.0 * sigma_prev), sigma_prev, p_cp, config
    )
    neg_100 = update_kalman_trend(
        base_state, base_price * math.exp(-100.0 * sigma_prev), sigma_prev, p_cp, config
    )

    assert math.isclose(pos_25.x_hat, pos_100.x_hat, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(pos_25.v_hat, pos_100.v_hat, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(neg_25.x_hat, neg_100.x_hat, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(neg_25.v_hat, neg_100.v_hat, rel_tol=0.0, abs_tol=1e-12)

    x_pred = base_state.x_hat + base_state.v_hat
    normal_step = abs(normal_state.x_hat - x_pred)
    clipped_step = abs(pos_25.x_hat - x_pred)
    assert clipped_step > normal_step
    assert clipped_step < 25.0 * sigma_prev


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf"), 0.0, -10.0])
def test_non_finite_and_non_positive_inputs_raise_numerical_instability(bad_value: float) -> None:
    """Verify invalid numeric inputs raise NumericalInstabilityError across math modules."""
    config = EngineConfig()
    vol_state = update_volatility(initial_volatility_state(config), 100.0, config).state
    kalman_state = initial_kalman_state(100.0, config)

    with pytest.raises(NumericalInstabilityError):
        safe_log_return(bad_value, 100.0, eps=config.eps)

    with pytest.raises(NumericalInstabilityError):
        safe_log_return(100.0, bad_value, eps=config.eps)

    with pytest.raises(NumericalInstabilityError):
        update_volatility(vol_state, bad_value, config)

    with pytest.raises(NumericalInstabilityError):
        initial_kalman_state(bad_value, config)

    with pytest.raises(NumericalInstabilityError):
        update_kalman_trend(kalman_state, bad_value, 0.01, 0.1, config)

    with pytest.raises(NumericalInstabilityError):
        update_kalman_trend(kalman_state, 100.0, bad_value, 0.1, config)

    if not math.isfinite(bad_value):
        bocpd_state = initial_bocpd_state(config)
        with pytest.raises(NumericalInstabilityError):
            update_bocpd(bocpd_state, bad_value, config)
        with pytest.raises(NumericalInstabilityError):
            update_kalman_trend(kalman_state, 100.0, 0.01, bad_value, config)
    else:
        arr_valid = np.array([1.0], dtype=np.float64)
        arr_bad = np.array([bad_value], dtype=np.float64)
        with pytest.raises(NumericalInstabilityError):
            student_t_log_predictive(0.0, np.array([0.0]), arr_bad, arr_valid, arr_valid)
        with pytest.raises(NumericalInstabilityError):
            student_t_log_predictive(0.0, np.array([0.0]), arr_valid, arr_bad, arr_valid)
        with pytest.raises(NumericalInstabilityError):
            student_t_log_predictive(0.0, np.array([0.0]), arr_valid, arr_valid, arr_bad)
