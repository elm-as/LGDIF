"""Immutable domain contracts and custom exception for LGDIF."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


class LgdDataError(ValueError):
    """Raised when LendingClub input files or required LGD columns are invalid."""


@dataclass(frozen=True)
class DefaultCohortAudit:
    """Summary statistics of the defaulted loan cohort and bimodal LGD target."""

    total_raw_loans: int
    defaulted_loans: int
    train_loans: int
    test_loans: int
    mean_lgd: float
    zero_mass_pct: float
    one_mass_pct: float
    interior_mass_pct: float
    total_test_ead_usd: float


@dataclass(frozen=True)
class LgdDatasetBundle:
    """Chronologically split origination features and LGD/EAD targets."""

    x_train: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    ead_train: np.ndarray
    ead_test: np.ndarray
    grade_test: np.ndarray
    feature_names: tuple[str, ...]
    audit: DefaultCohortAudit
    raw_default_df: pd.DataFrame


@dataclass(frozen=True)
class LgdDistributionForecast:
    """Full bimodal [0, 1] predictive distribution for a fitted LGD model."""

    model_name: str
    mean_pred: np.ndarray
    p_zero: np.ndarray
    p_one: np.ndarray
    beta_mu: np.ndarray
    beta_phi: float
    q10: np.ndarray
    q50: np.ndarray
    q90: np.ndarray
    train_seconds: float


@dataclass(frozen=True)
class CalibrationMetricRow:
    """Bimodal [0, 1] calibration and accuracy metrics on OOT defaulted loans."""

    model_name: str
    rmse: float
    mae: float
    crps: float
    pinball_q10: float
    pinball_q50: float
    pinball_q90: float
    wasserstein_1d: float
    pred_one_mass_pct: float
    obs_one_mass_pct: float
    train_seconds: float


@dataclass(frozen=True)
class StressScenarioRow:
    """IFRS 9 / Basel III macro downturn ECL provisioning scenario output."""

    scenario_name: str
    unrate_shock_bps: int
    mean_lgd: float
    downturn_lgd_uplift_pct: float
    total_ecl_usd: float
    ecl_delta_vs_base_usd: float
    ecl_delta_pct: float


@dataclass(frozen=True)
class RecoveryPrioritySummary:
    """Collection desk recovery prioritization lift vs EAD-only and random baselines."""

    top20_net_recovery_usd: float
    ead_only_top20_recovery_usd: float
    random_top20_recovery_usd: float
    lift_vs_random_pct: float
    lift_vs_ead_only_pct: float
    profitable_accounts_pct: float


@dataclass(frozen=True)
class LgdEvaluationReport:
    """Aggregated evaluation outputs across all models, IFRS 9 stress, and recovery."""

    calibration_rows: tuple[CalibrationMetricRow, ...]
    stress_rows: tuple[StressScenarioRow, ...]
    recovery_summary: RecoveryPrioritySummary
    best_model_name: str
    zero_leakage_verified: bool


@dataclass(frozen=True)
class LgdVisualizationPayload:
    """Read-only bundle consumed by static PNG and interactive Plotly visualizers."""

    dataset: LgdDatasetBundle
    forecasts: tuple[LgdDistributionForecast, ...]
    evaluation: LgdEvaluationReport
