"""Render real-cohort figures in a clean Python process."""
from pathlib import Path
import argparse
import json

import pandas as pd

from figure_style import cluster_color_map


def save_png_and_pdf(fig, png_path: Path) -> None:
    """Save one figure as a high-resolution PNG and a vector PDF."""
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(png_path.with_suffix(".pdf"), format="pdf",
                bbox_inches="tight", facecolor="white")


def render_figures(cohort: str, predictions: pd.DataFrame, coordinates: pd.DataFrame,
                   survival_table: pd.DataFrame, survival_summary: dict,
                   figures_dir: Path, time_unit: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from lifelines import KaplanMeierFitter

    figures_dir.mkdir(parents=True, exist_ok=True)
    clusters = sorted(predictions["cluster"].unique())
    colors = cluster_color_map(cohort, clusters)

    plot_data = coordinates.join(predictions.set_index("sample_id")["cluster"])
    fig, ax = plt.subplots(figsize=(6.2, 5.0), layout="constrained")
    for cluster in clusters:
        subset = plot_data[plot_data["cluster"] == cluster]
        ax.scatter(
            subset.iloc[:, 0], subset.iloc[:, 1], s=18, alpha=0.78,
            color=colors[cluster], edgecolors="white", linewidths=0.2,
            label=f"Cluster {cluster} (n={len(subset)})",
        )
    ax.set_xlabel(coordinates.columns[0])
    ax.set_ylabel(coordinates.columns[1])
    ax.set_title(f"{cohort} unified Diffusion Map representation")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    save_png_and_pdf(fig, figures_dir / "unified_dm_embedding.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 5.3), layout="constrained")
    for cluster in clusters:
        subset = survival_table[survival_table["cluster"] == cluster]
        if len(subset) < 2:
            continue
        fitter = KaplanMeierFitter(label=f"Cluster {cluster} (n={len(subset)})")
        fitter.fit(subset["time"], event_observed=subset["event"])
        fitter.plot_survival_function(
            ax=ax, ci_show=False, color=colors[cluster], linewidth=2
        )
    ax.set_xlabel(f"Time ({time_unit})")
    ax.set_ylabel("Survival probability")
    ax.set_ylim(0, 1.03)
    ax.set_title(f"{cohort} survival by IMGF cluster")
    ax.text(
        0.98, 0.97,
        f"Global log-rank p = {survival_summary['global_logrank_p']:.3g}",
        transform=ax.transAxes, ha="right", va="top", fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.9},
    )
    ax.legend(frameon=False, fontsize=8)
    save_png_and_pdf(fig, figures_dir / "kaplan_meier.png")
    plt.close(fig)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--coordinates", type=Path, required=True)
    parser.add_argument("--survival-table", type=Path, required=True)
    parser.add_argument("--survival-summary", type=Path, required=True)
    parser.add_argument("--figures-dir", type=Path, required=True)
    parser.add_argument("--time-unit", required=True)
    args = parser.parse_args()

    predictions = pd.read_csv(args.predictions)
    predictions["sample_id"] = predictions["sample_id"].astype(str)
    coordinates = pd.read_csv(args.coordinates, index_col=0)
    coordinates.index = coordinates.index.astype(str)
    coordinates = coordinates.loc[predictions["sample_id"]]
    survival_table = pd.read_csv(args.survival_table, index_col=0)
    survival_summary = json.loads(args.survival_summary.read_text(encoding="utf-8"))
    render_figures(
        args.cohort, predictions, coordinates, survival_table, survival_summary,
        args.figures_dir, args.time_unit,
    )


if __name__ == "__main__":
    main()
