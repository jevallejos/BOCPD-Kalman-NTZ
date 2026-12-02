"""Engine layer public exports."""

from bocpd_kalman_ntz.engine.ablation_stats import (
    compute_ntz_saturation_stats,
    jobson_korkie_memmel_test,
    ledoit_wolf_sharpe_hac_test,
    newey_west_hac_ttest,
)
from bocpd_kalman_ntz.engine.baseline_shadow import (
    compute_baseline_weights,
    initial_baseline_state,
    update_baseline_asset,
)
from bocpd_kalman_ntz.engine.portfolio_ntz import (
    NtzControlResult,
    apply_ntz_control,
    compute_hard_stop_price,
    compute_ntz_band,
    compute_portfolio_decision,
    enforce_risk_budget,
    initial_covariance_state,
    shrunk_annualized_covariance,
    update_covariance,
    update_funding_ewma,
)

__all__ = [
    "NtzControlResult",
    "apply_ntz_control",
    "compute_baseline_weights",
    "compute_hard_stop_price",
    "compute_ntz_band",
    "compute_ntz_saturation_stats",
    "compute_portfolio_decision",
    "enforce_risk_budget",
    "initial_baseline_state",
    "initial_covariance_state",
    "jobson_korkie_memmel_test",
    "ledoit_wolf_sharpe_hac_test",
    "newey_west_hac_ttest",
    "shrunk_annualized_covariance",
    "update_baseline_asset",
    "update_covariance",
    "update_funding_ewma",
]
