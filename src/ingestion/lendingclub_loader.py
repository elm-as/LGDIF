"""LendingClub 2007-2011 raw acquisition, validation, and defaulted cohort extraction."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import zipfile

import numpy as np
import pandas as pd

from src.core.lgd_config import KAGGLE_DATASET_SLUG, KAGGLE_EXECUTABLE, LgdPathConfig
from src.core.lgd_contracts import LgdDataError

REQUIRED_RAW_COLUMNS: tuple[str, ...] = (
    "loan_status",
    "funded_amnt",
    "total_rec_prncp",
    "recoveries",
    "collection_recovery_fee",
    "issue_d",
    "int_rate",
    "term",
    "grade",
    "annual_inc",
    "dti",
)


def _extract_if_zipped(target_csv: Path) -> None:
    """Extract loan.csv in place if Kaggle saved a zip archive under the CSV filename."""
    if not target_csv.exists() or not zipfile.is_zipfile(target_csv):
        return
    tmp_dir = target_csv.parent / "_extract_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target_csv) as zf:
        zf.extractall(tmp_dir)
    target_csv.unlink()
    for extracted in tmp_dir.glob("*"):
        extracted.rename(target_csv.parent / extracted.name)
    tmp_dir.rmdir()


def ensure_lendingclub_csv(paths: LgdPathConfig) -> Path:
    """Ensure LendingClub loan.csv is downloaded and unzipped in data/raw.

    Inputs:
        paths: Frozen ``LgdPathConfig``.

    Returns:
        Path to verified ``loan.csv``.
    """
    paths.raw_dir.mkdir(parents=True, exist_ok=True)
    if paths.loan_csv_path.exists() and paths.loan_csv_path.stat().st_size > 0:
        _extract_if_zipped(paths.loan_csv_path)
        return paths.loan_csv_path

    env = os.environ.copy()
    if paths.kaggle_config_dir.exists():
        env["KAGGLE_CONFIG_DIR"] = str(paths.kaggle_config_dir)
    cmd = [
        KAGGLE_EXECUTABLE,
        "datasets",
        "download",
        "-d",
        KAGGLE_DATASET_SLUG,
        "-f",
        "loan.csv",
        "-p",
        str(paths.raw_dir),
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise LgdDataError(f"Kaggle download failed for LendingClub loan.csv: {proc.stderr.strip()}")
    _extract_if_zipped(paths.loan_csv_path)
    if not paths.loan_csv_path.exists():
        raise LgdDataError(f"Expected loan.csv missing at {paths.loan_csv_path}")
    return paths.loan_csv_path


def load_defaulted_loans_dataframe(csv_path: Path) -> tuple[pd.DataFrame, int]:
    """Load LendingClub CSV, validate schema, and compute Basel III EAD and LGD.

    Inputs:
        csv_path: Path to ``loan.csv``.

    Returns:
        Tuple of ``(defaulted_df, total_raw_loans)`` with ``ead_usd`` and ``lgd`` columns.
    """
    if not csv_path.exists():
        raise LgdDataError(f"LendingClub CSV not found: {csv_path}")
    raw_df = pd.read_csv(csv_path, low_memory=False)
    missing = [col for col in REQUIRED_RAW_COLUMNS if col not in raw_df.columns]
    if missing:
        raise LgdDataError(f"Missing required LendingClub columns: {missing}")

    total_raw = int(len(raw_df))
    defaults = raw_df[raw_df["loan_status"] == "Charged Off"].copy()
    if defaults.empty:
        raise LgdDataError("No 'Charged Off' defaulted loans found in input CSV.")

    funded = pd.to_numeric(defaults["funded_amnt"], errors="coerce").fillna(0.0)
    rec_prncp = pd.to_numeric(defaults["total_rec_prncp"], errors="coerce").fillna(0.0)
    recoveries = pd.to_numeric(defaults["recoveries"], errors="coerce").fillna(0.0)
    rec_fee = pd.to_numeric(defaults["collection_recovery_fee"], errors="coerce").fillna(0.0)

    # Basel III Exposure at Default = unrecovered principal at charge-off (floored at $1).
    ead = np.maximum(funded.to_numpy(dtype=np.float64) - rec_prncp.to_numpy(dtype=np.float64), 1.0)
    net_rec = np.maximum(recoveries.to_numpy(dtype=np.float64) - rec_fee.to_numpy(dtype=np.float64), 0.0)
    lgd = np.clip(1.0 - net_rec / ead, 0.0, 1.0)

    defaults["ead_usd"] = ead
    defaults["net_recovery_usd"] = net_rec
    defaults["lgd"] = lgd
    parsed_issue = pd.to_datetime(defaults["issue_d"], format="%b-%y", errors="coerce")
    defaults["issue_year"] = parsed_issue.dt.year.fillna(2011).astype(int)
    defaults["issue_month"] = parsed_issue.dt.month.fillna(1).astype(int)
    return defaults.reset_index(drop=True), total_raw
