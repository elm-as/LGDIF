"""Bimodal [0, 1] calibration metrics: CRPS, Pinball Loss, 1-Wasserstein, and boundary mass."""

from __future__ import annotations

import numpy as np
from scipy.stats import wasserstein_distance

from src.core.lgd_config import LgdModelConfig
from src.core.lgd_contracts import CalibrationMetricRow, LgdDistributionForecast


def _pinball_loss(y_true: np.ndarray, y_quant: np.ndarray, tau: float) -> float:
    """Compute mean pinball (quantile) loss at level tau."""
    diff = y_true - y_quant
    return float(np.mean(np.maximum(tau * diff, (tau - 1.0) * diff)))


def sample_zoib_predictive_draws(
    forecast: LgdDistributionForecast,
    n_draws: int,
    seed: int,
) -> np.ndarray:
    """Draw deterministic Monte Carlo samples from each loan's bimodal [0, 1] distribution.

    Inputs:
        forecast: Fitted ``LgdDistributionForecast``.
        n_draws: Number of predictive draws per loan.
        seed: Deterministic RNG seed.

    Returns:
        Array of shape ``(n_loans, n_draws)`` bounded in ``[0, 1]``.
    """
    rng = np.random.default_rng(seed)
    n_loans = len(forecast.mean_pred)
    u = rng.random((n_loans, n_draws))
    p0 = forecast.p_zero[:, None]
    p1 = forecast.p_one[:, None]
    a = np.maximum(forecast.beta_mu * forecast.beta_phi, 1e-3)[:, None]
    b = np.maximum((1.0 - forecast.beta_mu) * forecast.beta_phi, 1e-3)[:, None]

    beta_samples = rng.beta(np.broadcast_to(a, (n_loans, n_draws)), np.broadcast_to(b, (n_loans, n_draws)))
    draws = np.where(u < p0, 0.0, np.where(u > (1.0 - p1), 1.0, beta_samples))
    return np.clip(draws, 0.0, 1.0)


def _compute_crps_from_draws(y_true: np.ndarray, draws: np.ndarray) -> float:
    """Compute empirical CRPS = E|X - y| - 0.5 * E|X - X'| via sorted draws."""
    term1 = np.mean(np.abs(draws - y_true[:, None]), axis=1)
    sorted_d = np.sort(draws, axis=1)
    m = sorted_d.shape[1]
    weights = (2.0 * np.arange(m, dtype=np.float64) - (m - 1.0)) / (m * m)
    term2 = np.sum(sorted_d * weights[None, :], axis=1)
    return float(np.mean(np.maximum(term1 - term2, 0.0)))


def evaluate_bimodal_calibration(
    y_test: np.ndarray,
    forecasts: tuple[LgdDistributionForecast, ...],
    model_cfg: LgdModelConfig,
) -> tuple[CalibrationMetricRow, ...]:
    """Evaluate CRPS, Pinball Loss, 1-Wasserstein, RMSE, MAE, and boundary mass calibration.

    Inputs:
        y_test: Observed OOT LGD values in ``[0, 1]``.
        forecasts: Tuple of ``LgdDistributionForecast`` objects.
        model_cfg: Frozen ``LgdModelConfig``.

    Returns:
        Tuple of ``CalibrationMetricRow`` results.
    """
    obs_one_pct = float((y_test >= model_cfg.one_eps).mean() * 100.0)
    rows: list[CalibrationMetricRow] = []
    for idx, fc in enumerate(forecasts):
        draws = sample_zoib_predictive_draws(fc, model_cfg.n_mc_crps, model_cfg.seed + idx * 17)
        crps = _compute_crps_from_draws(y_test, draws)
        w1 = float(wasserstein_distance(y_test, draws.ravel()))
        rmse = float(np.sqrt(np.mean((y_test - fc.mean_pred) ** 2)))
        mae = float(np.mean(np.abs(y_test - fc.mean_pred)))
        rows.append(
            CalibrationMetricRow(
                model_name=fc.model_name,
                rmse=round(rmse, 4),
                mae=round(mae, 4),
                crps=round(crps, 4),
                pinball_q10=round(_pinball_loss(y_test, fc.q10, 0.10), 4),
                pinball_q50=round(_pinball_loss(y_test, fc.q50, 0.50), 4),
                pinball_q90=round(_pinball_loss(y_test, fc.q90, 0.90), 4),
                wasserstein_1d=round(w1, 4),
                pred_one_mass_pct=round(float(fc.p_one.mean() * 100.0), 2),
                obs_one_mass_pct=round(obs_one_pct, 2),
                train_seconds=fc.train_seconds,
            )
        )
    return tuple(rows)
