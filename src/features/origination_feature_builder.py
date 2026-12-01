"""Leak-free origination feature engineering and chronological OOT splitting for LGDIF."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.lgd_config import (
    GRADE_ORDER,
    HISTORICAL_UNRATE_BY_YEAR,
    POST_DEFAULT_LEAKAGE_COLUMNS,
    LgdModelConfig,
)
from src.core.lgd_contracts import DefaultCohortAudit, LgdDataError, LgdDatasetBundle


def _parse_percent_series(series: pd.Series) -> np.ndarray:
    """Convert percentage strings like '13.56%' into numeric floats."""
    cleaned = series.astype(str).str.replace("%", "", regex=False).str.strip()
    return pd.to_numeric(cleaned, errors="coerce").to_numpy(dtype=np.float64)


def _parse_emp_length(series: pd.Series) -> np.ndarray:
    """Parse LendingClub employment length strings into numeric years."""
    text = series.fillna("0").astype(str).str.lower()
    extracted = text.str.extract(r"(\d+)")[0]
    vals = pd.to_numeric(extracted, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    return np.where(text.str.contains("<"), 0.5, vals)


def _build_numeric_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Extract strictly origination-time borrower, contract, and macro features."""
    out = pd.DataFrame(index=df.index)
    funded = pd.to_numeric(df["funded_amnt"], errors="coerce").fillna(0.0)
    annual_inc = pd.to_numeric(df["annual_inc"], errors="coerce").clip(lower=1000.0).fillna(50000.0)
    installment = pd.to_numeric(df.get("installment", funded / 36.0), errors="coerce").fillna(0.0)
    term_m = df["term"].astype(str).str.extract(r"(\d+)")[0]

    out["log_funded_amnt"] = np.log1p(np.maximum(funded, 0.0))
    out["term_months"] = pd.to_numeric(term_m, errors="coerce").fillna(36.0)
    out["int_rate_pct"] = _parse_percent_series(df["int_rate"])
    out["grade_num"] = df["grade"].astype(str).str.strip().map(lambda g: GRADE_ORDER.get(g, 4))
    out["emp_length_years"] = _parse_emp_length(df.get("emp_length", pd.Series("0", index=df.index)))
    out["log_annual_inc"] = np.log1p(annual_inc)
    out["dti_ratio"] = pd.to_numeric(df["dti"], errors="coerce")
    out["loan_to_income"] = np.clip(funded / annual_inc, 0.0, 5.0)
    out["installment_to_income"] = np.clip((installment * 12.0) / annual_inc, 0.0, 2.0)
    out["delinq_2yrs"] = pd.to_numeric(df.get("delinq_2yrs", 0.0), errors="coerce").fillna(0.0)
    out["inq_last_6mths"] = pd.to_numeric(df.get("inq_last_6mths", 0.0), errors="coerce").fillna(0.0)
    out["open_acc"] = pd.to_numeric(df.get("open_acc", 5.0), errors="coerce").fillna(5.0)
    out["pub_rec"] = pd.to_numeric(df.get("pub_rec", 0.0), errors="coerce").fillna(0.0)
    out["log_revol_bal"] = np.log1p(
        np.maximum(pd.to_numeric(df.get("revol_bal", 0.0), errors="coerce").fillna(0.0), 0.0)
    )
    out["revol_util_pct"] = _parse_percent_series(df.get("revol_util", pd.Series("50%", index=df.index)))
    out["total_acc"] = pd.to_numeric(df.get("total_acc", 15.0), errors="coerce").fillna(15.0)
    out["unrate_orig_pct"] = df["issue_year"].map(lambda y: HISTORICAL_UNRATE_BY_YEAR.get(int(y), 8.5))

    home = df.get("home_ownership", pd.Series("RENT", index=df.index)).astype(str).str.upper()
    out["home_mortgage"] = (home == "MORTGAGE").astype(np.float64)
    out["home_own"] = (home == "OWN").astype(np.float64)
    verif = df.get("verification_status", pd.Series("Not Verified", index=df.index)).astype(str)
    out["income_verified"] = (verif != "Not Verified").astype(np.float64)
    purpose = df.get("purpose", pd.Series("debt_consolidation", index=df.index)).astype(str)
    out["purpose_debt_consol"] = (purpose == "debt_consolidation").astype(np.float64)
    out["purpose_small_business"] = (purpose == "small_business").astype(np.float64)
    return out


def is_leakage_free_feature_set(feature_names: tuple[str, ...]) -> bool:
    """Verify zero post-default or repayment columns exist in the feature schema."""
    return len(POST_DEFAULT_LEAKAGE_COLUMNS.intersection(feature_names)) == 0


def build_lgd_dataset_bundle(
    defaults_df: pd.DataFrame,
    total_raw_loans: int,
    model_cfg: LgdModelConfig,
) -> LgdDatasetBundle:
    """Build strictly leak-free chronological train/test arrays with train-only imputation.

    Inputs:
        defaults_df: Defaulted loans DataFrame with ``lgd``, ``ead_usd``, and ``issue_year``.
        total_raw_loans: Total LendingClub loans prior to filtering to defaults.
        model_cfg: Frozen ``LgdModelConfig``.

    Returns:
        Immutable ``LgdDatasetBundle``.
    """
    if defaults_df.empty:
        raise LgdDataError("Defaulted loans DataFrame is empty.")

    feat_df = _build_numeric_feature_frame(defaults_df)
    feature_names = tuple(feat_df.columns.tolist())
    if not is_leakage_free_feature_set(feature_names):
        raise LgdDataError("Post-default leakage column detected in origination feature set.")

    train_mask = (defaults_df["issue_year"] < model_cfg.oot_split_year).to_numpy()
    test_mask = ~train_mask
    if not np.any(train_mask) or not np.any(test_mask):
        raise LgdDataError("Chronological OOT split produced an empty train or test partition.")

    x_raw = feat_df.to_numpy(dtype=np.float64)
    train_medians = np.nanmedian(x_raw[train_mask], axis=0)
    train_medians = np.where(np.isfinite(train_medians), train_medians, 0.0)

    x_imputed = np.where(np.isfinite(x_raw), x_raw, train_medians)
    x_train = x_imputed[train_mask]
    x_test = x_imputed[test_mask]
    y_all = defaults_df["lgd"].to_numpy(dtype=np.float64)
    ead_all = defaults_df["ead_usd"].to_numpy(dtype=np.float64)
    grade_all = defaults_df["grade"].astype(str).str.strip().to_numpy()

    audit = DefaultCohortAudit(
        total_raw_loans=total_raw_loans,
        defaulted_loans=int(len(defaults_df)),
        train_loans=int(train_mask.sum()),
        test_loans=int(test_mask.sum()),
        mean_lgd=round(float(y_all.mean()), 4),
        zero_mass_pct=round(float((y_all <= model_cfg.zero_eps).mean() * 100.0), 2),
        one_mass_pct=round(float((y_all >= model_cfg.one_eps).mean() * 100.0), 2),
        interior_mass_pct=round(
            float(((y_all > model_cfg.zero_eps) & (y_all < model_cfg.one_eps)).mean() * 100.0), 2
        ),
        total_test_ead_usd=round(float(ead_all[test_mask].sum()), 2),
    )
    return LgdDatasetBundle(
        x_train=x_train,
        x_test=x_test,
        y_train=y_all[train_mask],
        y_test=y_all[test_mask],
        ead_train=ead_all[train_mask],
        ead_test=ead_all[test_mask],
        grade_test=grade_all[test_mask],
        feature_names=feature_names,
        audit=audit,
        raw_default_df=defaults_df.copy(),
    )
