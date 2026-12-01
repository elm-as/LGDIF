"""End-to-end CLI orchestrator for LGDIF: Loss Given Default & IFRS 9 Recovery Intelligence."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from src.core.lgd_config import LgdPipelineConfig
from src.core.lgd_contracts import LgdVisualizationPayload
from src.evaluation.ifrs9_downturn_ecl import build_lgd_evaluation_report
from src.features.origination_feature_builder import build_lgd_dataset_bundle
from src.ingestion.lendingclub_loader import ensure_lendingclub_csv, load_defaulted_loans_dataframe
from src.modeling.lgd_benchmark_runner import run_lgd_model_suite
from src.visualization.lgd_plotly_dashboard import generate_lgd_dashboard
from src.visualization.lgd_static_figures import FIGURE_FILES, render_lgdif_figures


def _serialize_results(payload: LgdVisualizationPayload, config: LgdPipelineConfig) -> dict:
    """Serialize LGDIF cohort audit, bimodal calibration, IFRS 9 stress, and recovery KPIs."""
    ev = payload.evaluation
    best_row = next(r for r in ev.calibration_rows if r.model_name == ev.best_model_name)
    severe_row = ev.stress_rows[-1]
    return {
        "project": "LGDIF",
        "dataset": {
            "source": "LendingClub Defaulted Loans (2007-2011 Charged Off Cohort)",
            **asdict(payload.dataset.audit),
        },
        "primary_kpis": {
            "best_model": ev.best_model_name,
            "best_crps": best_row.crps,
            "best_wasserstein_1d": best_row.wasserstein_1d,
            "best_rmse": best_row.rmse,
            "best_pinball_q50": best_row.pinball_q50,
            "severe_downturn_ecl_delta_pct": severe_row.ecl_delta_pct,
            "severe_downturn_mean_lgd": severe_row.mean_lgd,
            "recovery_lift_vs_random_pct": ev.recovery_summary.lift_vs_random_pct,
            "recovery_lift_vs_ead_only_pct": ev.recovery_summary.lift_vs_ead_only_pct,
            "zero_leakage_verified": ev.zero_leakage_verified,
        },
        "calibration_benchmark": [asdict(r) for r in ev.calibration_rows],
        "ifrs9_stress_scenarios": [asdict(r) for r in ev.stress_rows],
        "recovery_prioritization": asdict(ev.recovery_summary),
        "hyperparameters": asdict(config.model),
        "figures": list(FIGURE_FILES),
    }


def execute_lgdif_pipeline(config: LgdPipelineConfig) -> dict:
    """Run all six LGDIF stages and write JSON, PNG, and HTML artifacts.

    Inputs:
        config: Master frozen ``LgdPipelineConfig``.

    Returns:
        Serialized results dictionary saved to ``artifacts/results.json``.
    """
    print("[1/6] Ensuring LendingClub dataset & extracting Basel III defaulted cohort...")
    csv_path = ensure_lendingclub_csv(config.paths)
    defaults_df, total_raw = load_defaulted_loans_dataframe(csv_path)

    print("[2/6] Building strictly leak-free origination features & OOT split...")
    dataset = build_lgd_dataset_bundle(defaults_df, total_raw, config.model)

    print("[3/6] Fitting 4-model bimodal LGD suite (OLS, LightGBM, Two-Stage Hurdle, ZOIB)...")
    forecasts = run_lgd_model_suite(dataset, config.model)

    print("[4/6] Evaluating CRPS, Pinball, 1-Wasserstein, IFRS 9 Downturn ECL & recovery lift...")
    evaluation = build_lgd_evaluation_report(dataset, forecasts, config.model)

    print("[5/6] Rendering 300 DPI static PNGs & interactive Plotly dashboard...")
    payload = LgdVisualizationPayload(dataset=dataset, forecasts=forecasts, evaluation=evaluation)
    render_lgdif_figures(payload, config.theme, config.paths.images_dir)
    generate_lgd_dashboard(payload, config.theme, config.paths.dashboard_html_path)

    print("[6/6] Serializing artifacts/results.json...")
    results = _serialize_results(payload, config)
    config.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    config.paths.results_json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    """CLI entrypoint for LGDIF."""
    config = LgdPipelineConfig.create_default(Path(__file__).resolve().parent)
    summary = execute_lgdif_pipeline(config)
    kpis = summary["primary_kpis"]
    print(
        f"Completed LGDIF | Best={kpis['best_model']} | CRPS={kpis['best_crps']:.4f} "
        f"| W1={kpis['best_wasserstein_1d']:.4f} | Severe ECL Delta={kpis['severe_downturn_ecl_delta_pct']:+.1f}%"
    )


if __name__ == "__main__":
    main()
