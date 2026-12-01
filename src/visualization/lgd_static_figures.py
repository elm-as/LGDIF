"""300 DPI static Matplotlib figures for LGDIF bimodal calibration, IFRS 9 stress, and recovery."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.core.lgd_config import PlotThemeConfig
from src.core.lgd_contracts import LgdVisualizationPayload
from src.evaluation.bimodal_calibration_metrics import sample_zoib_predictive_draws

FIGURE_FILES: tuple[str, ...] = (
    "lgdif_bimodal_distribution.png",
    "lgdif_calibration_benchmark.png",
    "lgdif_ifrs9_stress_ecl.png",
    "lgdif_recovery_prioritization.png",
)


def _style_axis(ax: plt.Axes, theme: PlotThemeConfig) -> None:
    """Apply clean institutional credit-risk axis styling."""
    ax.set_facecolor(theme.surface_bg)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.5, color="#CBD5E1")


def _plot_bimodal_distribution(
    payload: LgdVisualizationPayload,
    theme: PlotThemeConfig,
    out_path: Path,
) -> None:
    """Plot empirical OOT LGD distribution vs ZOIB/Hurdle and OLS predictive densities."""
    y_test = payload.dataset.y_test
    best_fc = next(fc for fc in payload.forecasts if fc.model_name == payload.evaluation.best_model_name)
    ols_fc = payload.forecasts[0]
    best_draws = sample_zoib_predictive_draws(best_fc, 80, 101).ravel()
    ols_draws = sample_zoib_predictive_draws(ols_fc, 80, 102).ravel()

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), facecolor=theme.page_bg)
    bins = np.linspace(0.0, 1.0, 26)
    axes[0].hist(y_test, bins=bins, density=True, alpha=0.55, color=theme.navy, label="Observed OOT LGD")
    axes[0].hist(
        best_draws, bins=bins, density=True, histtype="step", linewidth=2.2, color=theme.teal, label=best_fc.model_name
    )
    axes[0].hist(
        ols_draws, bins=bins, density=True, histtype="step", linewidth=1.8, linestyle="--", color=theme.crimson, label="Clipped OLS"
    )
    axes[0].set_title("Bimodal [0, 1] LGD Density: Observed vs Predictive", fontweight="bold", color=theme.navy)
    axes[0].set_xlabel("Loss Given Default (LGD)")
    axes[0].set_ylabel("Density")
    axes[0].legend(frameon=False, fontsize=8.5)
    _style_axis(axes[0], theme)

    obs_q = np.quantile(y_test, np.linspace(0.02, 0.98, 40))
    best_q = np.quantile(best_draws, np.linspace(0.02, 0.98, 40))
    ols_q = np.quantile(ols_draws, np.linspace(0.02, 0.98, 40))
    axes[1].plot([0, 1], [0, 1], linestyle=":", color=theme.slate, linewidth=1.3, label="Perfect Calibration")
    axes[1].plot(obs_q, best_q, color=theme.teal, linewidth=2.2, marker="o", markersize=3, label=best_fc.model_name)
    axes[1].plot(obs_q, ols_q, color=theme.crimson, linewidth=1.8, linestyle="--", label="Clipped OLS")
    axes[1].set_title("Marginal Quantile-Quantile Calibration on [0, 1]", fontweight="bold", color=theme.navy)
    axes[1].set_xlabel("Empirical OOT LGD Quantiles")
    axes[1].set_ylabel("Predicted Distribution Quantiles")
    axes[1].legend(frameon=False, fontsize=8.5)
    _style_axis(axes[1], theme)

    fig.tight_layout()
    fig.savefig(out_path, dpi=theme.dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_calibration_benchmark(
    payload: LgdVisualizationPayload,
    theme: PlotThemeConfig,
    out_path: Path,
) -> None:
    """Compare CRPS, 1-Wasserstein, and boundary P(LGD=1) calibration across all 4 models."""
    rows = payload.evaluation.calibration_rows
    names = [r.model_name for r in rows]
    y_pos = np.arange(len(names))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), facecolor=theme.page_bg)
    crps_vals = [r.crps for r in rows]
    w1_vals = [r.wasserstein_1d for r in rows]
    axes[0].barh(y_pos - 0.18, crps_vals, height=0.34, color=theme.navy, label="CRPS (lower is better)")
    axes[0].barh(y_pos + 0.18, w1_vals, height=0.34, color=theme.teal, label="1-Wasserstein (lower is better)")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(names, fontsize=9)
    axes[0].set_title("Distributional Calibration: CRPS & 1-Wasserstein", fontweight="bold", color=theme.navy)
    axes[0].set_xlabel("Distributional Error")
    axes[0].legend(frameon=False, fontsize=8.5)
    _style_axis(axes[0], theme)

    pred_one = [r.pred_one_mass_pct for r in rows]
    obs_one = rows[0].obs_one_mass_pct
    colors = [theme.teal if r.model_name == payload.evaluation.best_model_name else theme.amber for r in rows]
    axes[1].barh(y_pos, pred_one, height=0.52, color=colors, alpha=0.9)
    axes[1].axvline(obs_one, color=theme.crimson, linestyle="--", linewidth=2.0, label=f"Observed OOT Mass ({obs_one:.1f}%)")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(names, fontsize=9)
    axes[1].set_title("Boundary Spike Calibration: Predicted vs Observed P(LGD=1)", fontweight="bold", color=theme.navy)
    axes[1].set_xlabel("Total-Loss Boundary Mass (%)")
    axes[1].legend(frameon=False, fontsize=8.5)
    _style_axis(axes[1], theme)

    fig.tight_layout()
    fig.savefig(out_path, dpi=theme.dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_ifrs9_stress(
    payload: LgdVisualizationPayload,
    theme: PlotThemeConfig,
    out_path: Path,
) -> None:
    """Plot Downturn LGD uplift and IFRS 9 portfolio ECL across macro stress scenarios."""
    rows = payload.evaluation.stress_rows
    labels = [r.scenario_name.replace(" (", "\n(") for r in rows]
    x_pos = np.arange(len(rows))
    ecl_m = [r.total_ecl_usd / 1e6 for r in rows]
    lgd_pct = [r.mean_lgd * 100.0 for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), facecolor=theme.page_bg)
    bar_colors = [theme.navy, theme.teal, theme.amber, theme.crimson]
    bars = axes[0].bar(x_pos, ecl_m, color=bar_colors, width=0.55)
    for bar, row in zip(bars, rows):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.05,
            f"${bar.get_height():.2f}M\n({row.ecl_delta_pct:+.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=theme.navy,
        )
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylabel("Expected Credit Loss ($ Millions)")
    axes[0].set_title("IFRS 9 Portfolio ECL Under Macro Downturn Shocks", fontweight="bold", color=theme.navy)
    _style_axis(axes[0], theme)

    axes[1].plot(x_pos, lgd_pct, color=theme.crimson, marker="o", linewidth=2.4, markersize=7)
    for x_i, val in zip(x_pos, lgd_pct):
        axes[1].text(x_i, val + 0.3, f"{val:.2f}%", ha="center", fontsize=9, fontweight="bold", color=theme.navy)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(labels, fontsize=8.5)
    axes[1].set_ylabel("Mean Portfolio LGD (%)")
    axes[1].set_title("Basel III Frye-Jacobs Downturn LGD Curve", fontweight="bold", color=theme.navy)
    _style_axis(axes[1], theme)

    fig.tight_layout()
    fig.savefig(out_path, dpi=theme.dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_recovery_prioritization(
    payload: LgdVisualizationPayload,
    theme: PlotThemeConfig,
    out_path: Path,
) -> None:
    """Plot cumulative net recovery curve comparing model ranking vs EAD-only and random."""
    ds = payload.dataset
    best_fc = next(fc for fc in payload.forecasts if fc.model_name == payload.evaluation.best_model_name)
    realized_net = (1.0 - ds.y_test) * ds.ead_test - 150.0
    expected_net = (1.0 - best_fc.mean_pred) * ds.ead_test - 150.0

    pct_grid = np.linspace(0.05, 1.0, 20)
    model_ord = np.argsort(-expected_net, kind="mergesort")
    ead_ord = np.argsort(-ds.ead_test, kind="mergesort")
    cum_model = [float(np.sum(realized_net[model_ord[: max(1, int(p * len(realized_net)))]])) / 1e3 for p in pct_grid]
    cum_ead = [float(np.sum(realized_net[ead_ord[: max(1, int(p * len(realized_net)))]])) / 1e3 for p in pct_grid]
    cum_rand = [float(np.mean(realized_net) * p * len(realized_net)) / 1e3 for p in pct_grid]

    fig, ax = plt.subplots(figsize=(10.5, 4.8), facecolor=theme.page_bg)
    ax.plot(pct_grid * 100, cum_model, color=theme.teal, linewidth=2.5, marker="o", markersize=4, label=f"{best_fc.model_name} Priority")
    ax.plot(pct_grid * 100, cum_ead, color=theme.amber, linewidth=2.0, linestyle="--", label="EAD-Only Priority")
    ax.plot(pct_grid * 100, cum_rand, color=theme.slate, linewidth=1.6, linestyle=":", label="Random Collection Baseline")
    ax.axvline(20.0, color=theme.crimson, linestyle="-.", linewidth=1.2, alpha=0.8, label="Top-20% Collection Capacity")
    ax.set_title("Collection Desk Cumulative Net Recovery ($K after $150/Account Cost)", fontweight="bold", color=theme.navy)
    ax.set_xlabel("Share of Defaulted Portfolio Worked (%)")
    ax.set_ylabel("Cumulative Realized Net Recovery ($ Thousands)")
    ax.legend(frameon=False, fontsize=9)
    _style_axis(ax, theme)

    fig.tight_layout()
    fig.savefig(out_path, dpi=theme.dpi, bbox_inches="tight")
    plt.close(fig)


def render_lgdif_figures(
    payload: LgdVisualizationPayload,
    theme: PlotThemeConfig,
    images_dir: Path,
) -> tuple[Path, ...]:
    """Render all four 300 DPI LGDIF static PNG charts."""
    images_dir.mkdir(parents=True, exist_ok=True)
    paths = tuple(images_dir / name for name in FIGURE_FILES)
    _plot_bimodal_distribution(payload, theme, paths[0])
    _plot_calibration_benchmark(payload, theme, paths[1])
    _plot_ifrs9_stress(payload, theme, paths[2])
    _plot_recovery_prioritization(payload, theme, paths[3])
    return paths
