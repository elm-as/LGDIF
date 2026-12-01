"""Frozen configuration dataclasses and domain constants for LGDIF."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

KAGGLE_DATASET_SLUG = "imsparsh/lending-club-loan-dataset-2007-2011"
KAGGLE_EXECUTABLE = r"C:\Users\elmas\AppData\Local\Programs\Python\Python310\Scripts\kaggle.exe"

# Columns strictly prohibited in features because they are observed after default/repayment.
POST_DEFAULT_LEAKAGE_COLUMNS: frozenset[str] = frozenset(
    {
        "loan_status",
        "total_pymnt",
        "total_pymnt_inv",
        "total_rec_prncp",
        "total_rec_int",
        "total_rec_late_fee",
        "recoveries",
        "collection_recovery_fee",
        "last_pymnt_d",
        "last_pymnt_amnt",
        "next_pymnt_d",
        "out_prncp",
        "out_prncp_inv",
        "last_credit_pull_d",
    }
)

GRADE_ORDER: dict[str, int] = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6, "G": 7}

# Through-the-cycle annual PD proxy by LendingClub risk grade for IFRS 9 ECL simulation.
GRADE_TTC_PD: dict[str, float] = {
    "A": 0.060,
    "B": 0.122,
    "C": 0.171,
    "D": 0.219,
    "E": 0.268,
    "F": 0.326,
    "G": 0.378,
}

# Annual average US unemployment rate (%) for 2007-2011 (FRED UNRATE benchmark).
HISTORICAL_UNRATE_BY_YEAR: dict[int, float] = {
    2007: 4.62,
    2008: 5.80,
    2009: 9.28,
    2010: 9.61,
    2011: 8.93,
}


@dataclass(frozen=True)
class LgdPathConfig:
    """Filesystem paths for raw LendingClub data, artifacts, and figures."""

    project_root: Path
    raw_dir: Path
    processed_dir: Path
    artifacts_dir: Path
    images_dir: Path
    loan_csv_path: Path
    results_json_path: Path
    dashboard_html_path: Path
    kaggle_config_dir: Path


@dataclass(frozen=True)
class LgdModelConfig:
    """Hyperparameters for ZOIB, Two-Stage Hurdle, and IFRS 9 stress scenarios."""

    oot_split_year: int = 2011
    zero_eps: float = 0.01
    one_eps: float = 0.99
    beta_precision_floor: float = 2.0
    beta_precision_cap: float = 60.0
    n_mc_crps: int = 250
    collection_cost_usd: float = 150.0
    vasicek_rho: float = 0.15
    seed: int = 42


@dataclass(frozen=True)
class PlotThemeConfig:
    """Institutional credit-risk visual palette (no AI indigo)."""

    page_bg: str = "#F7F8FA"
    surface_bg: str = "#FFFFFF"
    navy: str = "#0F2942"
    teal: str = "#0F766E"
    amber: str = "#B45309"
    crimson: str = "#B91C1C"
    slate: str = "#475569"
    dpi: int = 300


@dataclass(frozen=True)
class LgdPipelineConfig:
    """Master immutable configuration for LGDIF."""

    paths: LgdPathConfig
    model: LgdModelConfig
    theme: PlotThemeConfig

    @classmethod
    def create_default(cls, root_dir: Path) -> LgdPipelineConfig:
        """Build default frozen configuration anchored at project root."""
        root = root_dir.resolve()
        raw_dir = root / "data" / "raw"
        processed_dir = root / "data" / "processed"
        artifacts_dir = root / "artifacts"
        images_dir = root / "images"
        kaggle_env = os.environ.get("KAGGLE_CONFIG_DIR")
        kaggle_dir = Path(kaggle_env) if kaggle_env else root.parent / "PCCF"
        paths = LgdPathConfig(
            project_root=root,
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            artifacts_dir=artifacts_dir,
            images_dir=images_dir,
            loan_csv_path=raw_dir / "loan.csv",
            results_json_path=artifacts_dir / "results.json",
            dashboard_html_path=artifacts_dir / "dashboard.html",
            kaggle_config_dir=kaggle_dir,
        )
        return cls(paths=paths, model=LgdModelConfig(), theme=PlotThemeConfig())
