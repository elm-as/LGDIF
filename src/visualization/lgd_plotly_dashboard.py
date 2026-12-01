"""Standalone HTML5 Plotly executive dashboard for LGDIF."""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.core.lgd_config import PlotThemeConfig
from src.core.lgd_contracts import LgdVisualizationPayload


def generate_lgd_dashboard(
    payload: LgdVisualizationPayload,
    theme: PlotThemeConfig,
    output_path: Path,
) -> Path:
    """Build self-contained HTML5 Plotly dashboard for LGD calibration and IFRS 9 stress."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cal_rows = payload.evaluation.calibration_rows
    stress_rows = payload.evaluation.stress_rows
    audit = payload.dataset.audit

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Bimodal LGD Calibration: CRPS vs 1-Wasserstein",
            "IFRS 9 Portfolio ECL Under Macro Downturn Shocks ($M)",
        ),
    )
    fig.add_trace(
        go.Bar(
            name="CRPS",
            x=[r.model_name for r in cal_rows],
            y=[r.crps for r in cal_rows],
            marker_color=theme.navy,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            name="1-Wasserstein",
            x=[r.model_name for r in cal_rows],
            y=[r.wasserstein_1d for r in cal_rows],
            marker_color=theme.teal,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            name="Portfolio ECL ($M)",
            x=[r.scenario_name for r in stress_rows],
            y=[round(r.total_ecl_usd / 1e6, 3) for r in stress_rows],
            marker_color=[theme.navy, theme.teal, theme.amber, theme.crimson],
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig.update_layout(
        title=(
            f"LGDIF Executive Telemetry | {audit.defaulted_loans:,} Charged-Off Loans | "
            f"Best: {payload.evaluation.best_model_name}"
        ),
        barmode="group",
        template="plotly_white",
        paper_bgcolor=theme.page_bg,
        plot_bgcolor=theme.surface_bg,
        font={"family": "Inter, Segoe UI, sans-serif", "color": theme.navy},
        height=520,
    )
    fig.write_html(str(output_path), include_plotlyjs="cdn")
    return output_path
