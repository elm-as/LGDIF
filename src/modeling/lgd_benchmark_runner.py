"""Orchestrate the 4-model LGD benchmark suite (OLS, LGBM, Hurdle, ZOIB)."""

from __future__ import annotations

from src.core.lgd_config import LgdModelConfig
from src.core.lgd_contracts import LgdDatasetBundle, LgdDistributionForecast
from src.modeling.zoib_hurdle_models import (
    fit_predict_lgbm_regressor,
    fit_predict_ols_baseline,
    fit_predict_two_stage_hurdle,
    fit_predict_zoib_beta,
)


def run_lgd_model_suite(
    dataset: LgdDatasetBundle,
    model_cfg: LgdModelConfig,
) -> tuple[LgdDistributionForecast, ...]:
    """Train and generate full [0, 1] distributional forecasts for all four LGD models.

    Inputs:
        dataset: Chronologically split ``LgdDatasetBundle``.
        model_cfg: Frozen ``LgdModelConfig``.

    Returns:
        Ordered tuple of four ``LgdDistributionForecast`` records.
    """
    return (
        fit_predict_ols_baseline(dataset, model_cfg),
        fit_predict_lgbm_regressor(dataset, model_cfg),
        fit_predict_two_stage_hurdle(dataset, model_cfg),
        fit_predict_zoib_beta(dataset, model_cfg),
    )
