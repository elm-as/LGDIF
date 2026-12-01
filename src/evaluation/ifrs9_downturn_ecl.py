"""IFRS 9 / Basel III Downturn LGD stress-testing (Frye-Jacobs) and recovery prioritization."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from src.core.lgd_config import GRADE_TTC_PD, LgdModelConfig
from src.core.lgd_contracts import (
    LgdDatasetBundle,
    LgdDistributionForecast,
    LgdEvaluationReport,
    RecoveryPrioritySummary,
    StressScenarioRow,
)
from src.evaluation.bimodal_calibration_metrics import evaluate_bimodal_calibration
from src.features.origination_feature_builder import is_leakage_free_feature_set

STRESS_SCENARIOS: tuple[tuple[str, int, float], ...] = (
    ("Baseline (TTC)", 0, 0.0),
    ("Mild Slowdown (+100 bps UNRATE)", 100, 0.65),
    ("Adverse (+200 bps UNRATE)", 200, 1.35),
    ("Severe Recession (+450 bps UNRATE)", 450, 2.33),
)


def _apply_frye_jacobs_downturn(
    base_lgd: np.ndarray,
    z_shock: float,
    rho: float,
) -> np.ndarray:
    """Map Through-the-Cycle LGD to Downturn LGD via Frye-Jacobs Vasicek systemic factor."""
    if z_shock <= 0.0:
        return np.clip(base_lgd, 0.0, 1.0)
    clipped = np.clip(base_lgd, 1e-4, 1.0 - 1e-4)
    k_val = norm.ppf(clipped)
    # Vasicek single-factor systemic shift increases expected loss severity under recession.
    stressed = norm.cdf((k_val + np.sqrt(rho) * z_shock) / np.sqrt(1.0 - rho))
    return np.clip(stressed, 0.0, 1.0)


def compute_ifrs9_stress_scenarios(
    dataset: LgdDatasetBundle,
    best_forecast: LgdDistributionForecast,
    model_cfg: LgdModelConfig,
) -> tuple[StressScenarioRow, ...]:
    """Compute portfolio IFRS 9 ECL under Baseline and Basel III Downturn LGD macro shocks.

    Inputs:
        dataset: ``LgdDatasetBundle`` providing test EAD and risk grades.
        best_forecast: Best-calibrated ``LgdDistributionForecast``.
        model_cfg: Frozen ``LgdModelConfig``.

    Returns:
        Tuple of ``StressScenarioRow`` scenarios.
    """
    pd_vec = np.array([GRADE_TTC_PD.get(str(g), 0.18) for g in dataset.grade_test], dtype=np.float64)
    ead = dataset.ead_test
    base_lgd = best_forecast.mean_pred
    base_mean = float(base_lgd.mean())
    base_ecl = float(np.sum(pd_vec * base_lgd * ead))

    rows: list[StressScenarioRow] = []
    for name, bps, z_val in STRESS_SCENARIOS:
        stressed_lgd = _apply_frye_jacobs_downturn(base_lgd, z_val, model_cfg.vasicek_rho)
        # PD also escalates modestly under systemic recession in IFRS 9 Stage 2/3 provisioning.
        stressed_pd = _apply_frye_jacobs_downturn(pd_vec, z_val * 0.5, model_cfg.vasicek_rho)
        ecl_usd = float(np.sum(stressed_pd * stressed_lgd * ead))
        delta_usd = ecl_usd - base_ecl
        rows.append(
            StressScenarioRow(
                scenario_name=name,
                unrate_shock_bps=bps,
                mean_lgd=round(float(stressed_lgd.mean()), 4),
                downturn_lgd_uplift_pct=round((float(stressed_lgd.mean()) - base_mean) * 100.0, 2),
                total_ecl_usd=round(ecl_usd, 2),
                ecl_delta_vs_base_usd=round(delta_usd, 2),
                ecl_delta_pct=round(100.0 * delta_usd / max(base_ecl, 1.0), 2),
            )
        )
    return tuple(rows)


def evaluate_recovery_prioritization(
    dataset: LgdDatasetBundle,
    best_forecast: LgdDistributionForecast,
    model_cfg: LgdModelConfig,
) -> RecoveryPrioritySummary:
    """Rank defaulted accounts by expected net recovery dollars and measure Top-20% lift.

    Inputs:
        dataset: ``LgdDatasetBundle`` with true OOT LGD and EAD.
        best_forecast: Best-calibrated ``LgdDistributionForecast``.
        model_cfg: Frozen ``LgdModelConfig``.

    Returns:
        ``RecoveryPrioritySummary`` comparing model targeting vs EAD-only and random baselines.
    """
    realized_net = (1.0 - dataset.y_test) * dataset.ead_test - model_cfg.collection_cost_usd
    expected_net = (1.0 - best_forecast.mean_pred) * dataset.ead_test - model_cfg.collection_cost_usd
    n_top = max(1, int(round(0.20 * len(realized_net))))

    model_order = np.argsort(-expected_net, kind="mergesort")[:n_top]
    ead_order = np.argsort(-dataset.ead_test, kind="mergesort")[:n_top]

    top_model_usd = float(np.sum(realized_net[model_order]))
    top_ead_usd = float(np.sum(realized_net[ead_order]))
    random_usd = float(np.mean(realized_net) * n_top)

    lift_random = 100.0 * (top_model_usd - random_usd) / max(abs(random_usd), 1.0)
    lift_ead = 100.0 * (top_model_usd - top_ead_usd) / max(abs(top_ead_usd), 1.0)
    profitable_pct = float((expected_net > 0.0).mean() * 100.0)
    return RecoveryPrioritySummary(
        top20_net_recovery_usd=round(top_model_usd, 2),
        ead_only_top20_recovery_usd=round(top_ead_usd, 2),
        random_top20_recovery_usd=round(random_usd, 2),
        lift_vs_random_pct=round(lift_random, 2),
        lift_vs_ead_only_pct=round(lift_ead, 2),
        profitable_accounts_pct=round(profitable_pct, 2),
    )


def build_lgd_evaluation_report(
    dataset: LgdDatasetBundle,
    forecasts: tuple[LgdDistributionForecast, ...],
    model_cfg: LgdModelConfig,
) -> LgdEvaluationReport:
    """Run full bimodal calibration, IFRS 9 stress-testing, and recovery prioritization."""
    cal_rows = evaluate_bimodal_calibration(dataset.y_test, forecasts, model_cfg)
    best_row = min(cal_rows, key=lambda r: (r.crps, r.wasserstein_1d))
    best_fc = next(fc for fc in forecasts if fc.model_name == best_row.model_name)
    stress_rows = compute_ifrs9_stress_scenarios(dataset, best_fc, model_cfg)
    recovery_summary = evaluate_recovery_prioritization(dataset, best_fc, model_cfg)
    return LgdEvaluationReport(
        calibration_rows=cal_rows,
        stress_rows=stress_rows,
        recovery_summary=recovery_summary,
        best_model_name=best_row.model_name,
        zero_leakage_verified=is_leakage_free_feature_set(dataset.feature_names),
    )
