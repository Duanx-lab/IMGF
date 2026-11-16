"""Render BRCA downstream figures in an isolated Python process."""
from pathlib import Path
import argparse
import json
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from brca_downstream import (  # noqa: E402
    _plot_classifier_metrics,
    _plot_contingency,
    _plot_external_survival,
    _plot_oncoprint,
    _plot_sankey,
)


def render(task: str, results_dir: Path, figures_dir: Path) -> None:
    output_name = "external_validation" if task == "external" else task
    result = results_dir / output_name
    figure = figures_dir / output_name
    figure.mkdir(parents=True, exist_ok=True)
    if task == "pam50":
        contingency = pd.read_csv(result / "cluster_pam50_contingency.csv", index_col=0)
        _plot_contingency(contingency, figure / "cluster_pam50_heatmap.png")
        _plot_sankey(contingency, figure / "cluster_pam50_sankey.png")
    elif task == "mutation":
        matrix = pd.read_csv(result / "oncoprint_matrix.csv", index_col=0, keep_default_na=False)
        annotations = pd.read_csv(result / "oncoprint_annotations.csv", index_col=0)
        annotations.index = annotations.index.astype(str)
        matrix.columns = matrix.columns.astype(str)
        annotations = annotations.loc[matrix.columns]
        _plot_oncoprint(matrix, annotations, figure / "brca_oncoprint.png")
    elif task == "classifiers":
        metrics = pd.read_csv(result / "classifier_metrics.csv")
        _plot_classifier_metrics(metrics, figure / "classifier_metrics.png")
    elif task == "external":
        contingency = pd.read_csv(
            result / "predicted_cluster_pam50_contingency.csv", index_col=0
        )
        _plot_contingency(
            contingency, figure / "metabric_cluster_pam50_heatmap.png",
            title="METABRIC predicted IMGF cluster versus PAM50 subtype",
        )
        survival = pd.read_csv(result / "metabric_dfs_table.csv")
        summary = json.loads((result / "summary.json").read_text(encoding="utf-8"))
        if summary.get("global_logrank_p") is not None:
            _plot_external_survival(
                survival, float(summary["global_logrank_p"]),
                figure / "metabric_dfs_kaplan_meier.png",
            )
    else:
        raise ValueError(f"Unknown plot task: {task}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task", choices=["pam50", "mutation", "classifiers", "external"], required=True
    )
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--figures-dir", type=Path, required=True)
    args = parser.parse_args()
    render(args.task, args.results_dir, args.figures_dir)


if __name__ == "__main__":
    main()
