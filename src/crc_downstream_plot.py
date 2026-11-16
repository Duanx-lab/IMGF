"""Render CRC downstream figures from saved result tables."""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": 8,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figure_style import cluster_color


def save_figure(fig, output: Path) -> None:
    fig.savefig(output, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_contingency(table: pd.DataFrame, output: Path, title: str) -> None:
    values = table.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(7.0, 4.8), layout="constrained")
    image = ax.imshow(values, cmap="Blues", aspect="auto")
    threshold = values.max(initial=0) * 0.55
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            value = int(values[row, column])
            ax.text(
                column, row, str(value), ha="center", va="center", fontsize=9,
                color="white" if value > threshold else "black",
            )
    ax.set_xticks(
        range(len(table.columns)), table.columns, rotation=25, ha="right",
        rotation_mode="anchor",
    )
    ax.set_yticks(range(len(table.index)), [f"Cluster {value}" for value in table.index])
    ax.set_xlabel("CMS subtype")
    ax.set_ylabel("Current CRC IMGF cluster")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, label="Patients", shrink=0.82)
    save_figure(fig, output)


def plot_sankey(table: pd.DataFrame, output: Path) -> None:
    from matplotlib.patches import Rectangle

    values = table.to_numpy(dtype=float)
    total = float(values.sum())
    if total <= 0:
        raise ValueError("Cannot draw CRC Sankey plot from an empty table")
    gap = 0.018

    def blocks(totals: np.ndarray) -> list[tuple[float, float]]:
        usable = 1.0 - gap * max(len(totals) - 1, 0)
        scaled = totals / totals.sum() * usable
        result, cursor = [], 0.0
        for height in scaled:
            result.append((cursor, cursor + height))
            cursor += height + gap
        return result

    left_totals = values.sum(axis=1)
    right_totals = values.sum(axis=0)
    left_blocks = blocks(left_totals)
    right_blocks = blocks(right_totals)
    left_cursor = [start for start, _ in left_blocks]
    right_cursor = [start for start, _ in right_blocks]
    cluster_colors = [cluster_color("CRC", value) for value in table.index]
    cms_colors = plt.get_cmap("Set2")(np.linspace(0, 1, len(right_blocks)))
    fig, ax = plt.subplots(figsize=(10.2, 6.2), layout="constrained")
    x = np.linspace(0.18, 0.82, 160)
    t = (x - x.min()) / (x.max() - x.min())
    smooth = t * t * (3 - 2 * t)
    left_usable = 1.0 - gap * max(len(left_totals) - 1, 0)
    right_usable = 1.0 - gap * max(len(right_totals) - 1, 0)
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            if values[row, column] <= 0:
                continue
            left_height = values[row, column] / total * left_usable
            right_height = values[row, column] / total * right_usable
            y0_left, y1_left = left_cursor[row], left_cursor[row] + left_height
            y0_right, y1_right = right_cursor[column], right_cursor[column] + right_height
            lower = (1 - smooth) * y0_left + smooth * y0_right
            upper = (1 - smooth) * y1_left + smooth * y1_right
            ax.fill_between(x, lower, upper, color=cluster_colors[row], alpha=0.42, linewidth=0)
            left_cursor[row], right_cursor[column] = y1_left, y1_right
    for row, (start, end) in enumerate(left_blocks):
        ax.add_patch(Rectangle((0.12, start), 0.06, end - start, color=cluster_colors[row]))
        ax.text(0.11, (start + end) / 2, f"Cluster {table.index[row]}", ha="right", va="center")
    for column, (start, end) in enumerate(right_blocks):
        ax.add_patch(Rectangle((0.82, start), 0.06, end - start, color=cms_colors[column]))
        ax.text(0.89, (start + end) / 2, str(table.columns[column]), ha="left", va="center")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 1.02)
    ax.axis("off")
    ax.set_title("Patient flow from current CRC IMGF clusters to CMS subtypes", pad=12)
    save_figure(fig, output)


def plot_classifier_metrics(metrics: pd.DataFrame, output: Path) -> None:
    classifiers = list(dict.fromkeys(metrics["classifier"]))
    combinations = list(dict.fromkeys(metrics["combination"]))
    measures = [
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro-F1"),
        ("weighted_f1", "Weighted-F1"),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(12, 13), layout="constrained")
    width = 0.8 / len(combinations)
    colors = plt.get_cmap("tab10")(np.linspace(0, 0.8, len(combinations)))
    x = np.arange(len(classifiers))
    for ax, (column, label) in zip(axes, measures):
        pivot = metrics.pivot(index="classifier", columns="combination", values=column)
        for index, combination in enumerate(combinations):
            values = [
                pivot.at[classifier, combination]
                if classifier in pivot.index and combination in pivot.columns else np.nan
                for classifier in classifiers
            ]
            ax.bar(
                x - 0.4 + width / 2 + index * width, values, width,
                label=combination, color=colors[index],
            )
        ax.set_xticks(x, classifiers)
        ax.set_ylim(0, 1)
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_title("CRC current IMGF K=4 labels: classifier comparison")
    axes[0].legend(frameon=False, ncol=4, fontsize=8)
    save_figure(fig, output)


def plot_survival(table: pd.DataFrame, p_value: float, classifier: str, output: Path) -> None:
    from lifelines import KaplanMeierFitter

    clusters = sorted(table["predicted_cluster"].unique())
    colors = [cluster_color("CRC", cluster) for cluster in clusters]
    fig, ax = plt.subplots(figsize=(7.3, 5.4), layout="constrained")
    for color, cluster in zip(colors, clusters):
        subset = table[table["predicted_cluster"] == cluster]
        fitter = KaplanMeierFitter(label=f"Cluster {cluster} (n={len(subset)})")
        fitter.fit(subset["os_time_month"], subset["os_event"])
        fitter.plot_survival_function(ax=ax, ci_show=False, color=color, linewidth=2)
    ax.set_xlabel("Overall survival (months)")
    ax.set_ylabel("Survival probability")
    ax.set_ylim(0, 1.03)
    ax.set_title(f"GSE39582 OS by {classifier}-predicted IMGF cluster")
    ax.text(
        0.98, 0.97, f"Global log-rank p = {p_value:.3g}",
        transform=ax.transAxes, ha="right", va="top",
        bbox={"facecolor": "white", "edgecolor": "#cccccc"},
    )
    ax.legend(frameon=False, fontsize=8)
    save_figure(fig, output)


def render(task: str, results_dir: Path, figures_dir: Path) -> None:
    folder = "external_validation" if task == "external" else task
    result = results_dir / folder
    figure = figures_dir / folder
    figure.mkdir(parents=True, exist_ok=True)
    if task == "reference":
        table = pd.read_csv(result / "cluster_cms_contingency.csv", index_col=0)
        plot_contingency(
            table, figure / "cluster_cms_heatmap.png",
            "CRC current IMGF K=4 clusters versus CMS subtypes",
        )
        plot_sankey(table, figure / "cluster_cms_sankey.png")
    elif task == "classifiers":
        metrics = pd.read_csv(result / "classifier_metrics.csv")
        plot_classifier_metrics(metrics, figure / "classifier_metrics.png")
    elif task == "external":
        table = pd.read_csv(result / "predicted_cluster_cms_contingency.csv", index_col=0)
        plot_contingency(
            table, figure / "gse39582_cluster_cms_heatmap.png",
            "GSE39582 predicted IMGF clusters versus CMS subtypes",
        )
        survival = pd.read_csv(result / "gse39582_os_table.csv")
        summary = json.loads((result / "summary.json").read_text(encoding="utf-8"))
        plot_survival(
            survival, float(summary["global_logrank_p"]),
            str(summary["selected_classifier"]),
            figure / "gse39582_os_kaplan_meier.png",
        )
    else:
        raise ValueError(f"Unknown CRC plotting task: {task}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task", choices=["reference", "classifiers", "external"], required=True
    )
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--figures-dir", type=Path, required=True)
    args = parser.parse_args()
    render(args.task, args.results_dir, args.figures_dir)


if __name__ == "__main__":
    main()
