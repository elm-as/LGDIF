"""Data integrity, zero post-default leakage, bimodal ZOIB calibration, and IFRS 9 stress tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.core.lgd_config import LgdModelConfig, POST_DEFAULT_LEAKAGE_COLUMNS
from src.core.lgd_contracts import LgdDataError
from src.evaluation.ifrs9_downturn_ecl import build_lgd_evaluation_report
from src.features.origination_feature_builder import (
    build_lgd_dataset_bundle,
    is_leakage_free_feature_set,
)
from src.ingestion.lendingclub_loader import load_defaulted_loans_dataframe
from src.modeling.lgd_benchmark_runner import run_lgd_model_suite


def _build_synthetic_defaults_df(n_rows: int = 360) -> pd.DataFrame:
    """Create a realistic bimodal [0, 1] synthetic defaulted loan cohort for unit testing."""
    rng = np.random.default_rng(42)
    years = np.where(np.arange(n_rows) < n_rows // 2, 2010, 2011)
    grades = rng.choice(["A", "B", "C", "D", "E"], size=n_rows)
    funded = rng.uniform(3000.0, 25000.0, size=n_rows)
    ead = funded * rng.uniform(0.4, 0.95, size=n_rows)
    u = rng.random(n_rows)
    lgd = np.where(u < 0.05, 0.0, np.where(u > 0.65, 1.0, rng.beta(6.0, 1.2, size=n_rows)))
    return pd.DataFrame(
        {
            "funded_amnt": funded,
            "term": rng.choice([" 36 months", " 60 months"], size=n_rows),
            "int_rate": [f"{r:.2f}%" for r in rng.uniform(7.0, 22.0, size=n_rows)],
            "installment": funded / 36.0,
            "grade": grades,
            "emp_length": rng.choice(["< 1 year", "3 years", "10+ years"], size=n_rows),
            "annual_inc": rng.uniform(30000.0, 140000.0, size=n_rows),
            "dti": rng.uniform(3.0, 30.0, size=n_rows),
            "delinq_2yrs": rng.integers(0, 3, size=n_rows),
            "inq_last_6mths": rng.integers(0, 5, size=n_rows),
            "open_acc": rng.integers(3, 18, size=n_rows),
            "pub_rec": rng.integers(0, 2, size=n_rows),
            "revol_bal": rng.uniform(500.0, 25000.0, size=n_rows),
            "revol_util": [f"{r:.1f}%" for r in rng.uniform(10.0, 95.0, size=n_rows)],
            "total_acc": rng.integers(6, 35, size=n_rows),
            "home_ownership": rng.choice(["RENT", "MORTGAGE", "OWN"], size=n_rows),
            "verification_status": rng.choice(["Verified", "Not Verified"], size=n_rows),
            "purpose": rng.choice(["debt_consolidation", "small_business", "credit_card"], size=n_rows),
            "issue_year": years,
            "ead_usd": ead,
            "lgd": lgd,
        }
    )


def test_missing_csv_raises_lgd_data_error(tmp_path: Path) -> None:
    """Missing LendingClub CSV must raise LgdDataError explicitly."""
    with pytest.raises(LgdDataError):
        load_defaulted_loans_dataframe(tmp_path / "does_not_exist.csv")


def test_zero_post_default_leakage_and_train_only_imputation() -> None:
    """Feature builder must exclude all post-default columns and impute test NaNs from train only."""
    df = _build_synthetic_defaults_df(200)
    df.loc[df["issue_year"] == 2011, "dti"] = np.nan
    bundle = build_lgd_dataset_bundle(df, total_raw_loans=1000, model_cfg=LgdModelConfig())
    assert is_leakage_free_feature_set(bundle.feature_names)
    assert POST_DEFAULT_LEAKAGE_COLUMNS.isdisjoint(bundle.feature_names)
    assert np.all(np.isfinite(bundle.x_train))
    assert np.all(np.isfinite(bundle.x_test))


def test_end_to_end_bimodal_models_and_ifrs9_stress_monotonicity() -> None:
    """All 4 LGD models must produce bounded [0,1] forecasts and monotonic IFRS 9 downturn ECL."""
    df = _build_synthetic_defaults_df(320)
    cfg = LgdModelConfig(n_mc_crps=80)
    bundle = build_lgd_dataset_bundle(df, total_raw_loans=2000, model_cfg=cfg)
    forecasts = run_lgd_model_suite(bundle, cfg)
    assert len(forecasts) == 4
    for fc in forecasts:
        assert float(fc.mean_pred.min()) >= 0.0
        assert float(fc.mean_pred.max()) <= 1.0
        assert np.all(fc.q10 <= fc.q50 + 1e-9)
        assert np.all(fc.q50 <= fc.q90 + 1e-9)

    report = build_lgd_evaluation_report(bundle, forecasts, cfg)
    assert report.zero_leakage_verified
    ecls = [row.total_ecl_usd for row in report.stress_rows]
    assert ecls == sorted(ecls), "IFRS 9 ECL must increase monotonically with macro downturn severity"
    assert report.stress_rows[-1].ecl_delta_pct > 0.0
