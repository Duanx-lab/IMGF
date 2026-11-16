"""Visualize modality-specific and unified patient affinity graphs."""
from __future__ import annotations

from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np
import pandas as pd

from figure_style import cluster_color_map


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})


def _save_png_and_pdf(fig, output_path: Path) -> None:
    """Save a network figure as PNG and as a same-name vector PDF."""
    fig.savefig(output_path, format="png", dpi=300,
                bbox_inches="tight", facecolor="white")
    fig.savefig(output_path.with_suffix(".pdf"), format="pdf",
                bbox_inches="tight", facecolor="white")


def validate_affinity(graph: pd.DataFrame) -> pd.DataFrame:
    """Return a finite, nonnegative, symmetric affinity matrix with labeled IDs."""
    if not isinstance(graph, pd.DataFrame) or graph.shape[0] != graph.shape[1]:
        raise ValueError("The final affinity graph must be a square DataFrame")
    graph = graph.copy()
    graph.index = graph.index.astype(str)
    graph.columns = graph.columns.astype(str)
    if not graph.index.is_unique or not graph.columns.is_unique:
        raise ValueError("The final affinity graph contains duplicate sample IDs")
    if set(graph.index) != set(graph.columns):
        raise ValueError("Affinity row and column IDs do not match")
    graph = graph.loc[graph.index, graph.index]
    values = graph.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("The final affinity graph contains nonfinite values")
    if np.any(values < -1e-12):
        raise ValueError("The final affinity graph contains negative weights")
    values = np.maximum((values + values.T) / 2.0, 0.0)
    np.fill_diagonal(values, 0.0)
    if np.any(values.sum(axis=1) <= 0):
        raise ValueError("The final affinity graph contains an isolated sample")
    return pd.DataFrame(values, index=graph.index, columns=graph.index)


def select_top_edges(graph: pd.DataFrame, top_k: int = 3) -> pd.DataFrame:
    """Select the union of each node's strongest non-self edges for display only."""
    graph = validate_affinity(graph)
    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    values = graph.to_numpy(dtype=float)
    ids = graph.index.to_numpy()
    edge_weights: dict[tuple[str, str], float] = {}
    for row, sample_id in enumerate(ids):
        positive = np.flatnonzero(values[row] > 0)
        if not len(positive):
            continue
        order = positive[np.argsort(values[row, positive], kind="stable")[-top_k:]]
        for column in order:
            target = ids[column]
            source, destination = sorted((str(sample_id), str(target)))
            edge_weights[(source, destination)] = max(
                edge_weights.get((source, destination), 0.0),
                float(values[row, column]),
            )
    if not edge_weights:
        raise ValueError("No positive affinity edge is available for visualization")
    rows = [{"source": source, "target": target, "weight": weight}
            for (source, target), weight in edge_weights.items()]
    return pd.DataFrame(rows).sort_values(
        ["weight", "source", "target"], ascending=[False, True, True]
    ).reset_index(drop=True)


def load_node_labels(path: str | Path | None, node_ids, label_column: str):
    """Load optional node colors from a predictions table."""
    if path is None:
        return None
    labels = pd.read_csv(path)
    required = {"sample_id", label_column}
    if not required.issubset(labels.columns):
        raise ValueError(f"Node label table must contain {sorted(required)}")
    labels["sample_id"] = labels["sample_id"].astype(str)
    if labels["sample_id"].duplicated().any():
        raise ValueError("Node label table contains duplicate sample IDs")
    labels = labels.set_index("sample_id")[label_column]
    missing = set(node_ids) - set(labels.index)
    if missing:
        raise ValueError(f"Node labels are missing {len(missing)} graph samples")
    return labels.loc[list(node_ids)]


def _network_from_affinity(affinity: pd.DataFrame, top_k: int, seed: int):
    """Build a display-only sparse network while retaining every graph node."""
    edges = select_top_edges(affinity, top_k=top_k)
    network = nx.Graph()
    network.add_nodes_from(affinity.index)
    network.add_weighted_edges_from(
        edges[["source", "target", "weight"]].itertuples(index=False, name=None)
    )
    positions = nx.spring_layout(
        network,
        weight="weight",
        seed=int(seed),
        iterations=200,
        k=1.6 / np.sqrt(len(network)),
    )
    return network, edges, positions


def _edge_style(network: nx.Graph):
    """Map displayed affinity weights to readable line widths and opacity."""
    weights = np.array([data["weight"] for _, _, data in network.edges(data=True)])
    low, high = np.quantile(weights, [0.05, 0.95])
    scale = np.clip((weights - low) / max(high - low, np.finfo(float).eps), 0, 1)
    widths = 0.15 + 0.85 * scale
    alphas = 0.05 + 0.28 * scale
    colors = [(0.35, 0.39, 0.43, float(alpha)) for alpha in alphas]
    return widths, colors


def _cluster_color_map(all_labels: pd.Series | None, cohort: str | None = None):
    """Create one label-to-color mapping shared by every panel."""
    if all_labels is None:
        return None
    categories = sorted(pd.unique(all_labels))
    if cohort is not None:
        return cluster_color_map(cohort, categories)
    palette = plt.get_cmap("tab20")
    return {
        category: palette(index / max(len(categories) - 1, 1))
        for index, category in enumerate(categories)
    }


def _draw_network_panel(ax, affinity, labels, color_map, top_k, seed, title):
    """Draw one affinity network on an existing axes and return edge metadata."""
    network, edges, positions = _network_from_affinity(affinity, top_k, seed)
    widths, edge_colors = _edge_style(network)
    nx.draw_networkx_edges(
        network, positions, ax=ax, width=widths, edge_color=edge_colors,
    )
    if labels is None:
        node_colors = "#3f7cac"
    else:
        node_colors = [color_map[labels.loc[node]] for node in network.nodes]
    nx.draw_networkx_nodes(
        network,
        positions,
        ax=ax,
        node_size=10,
        node_color=node_colors,
        linewidths=0.12,
        edgecolors="white",
        alpha=0.92,
    )
    ax.set_title(f"{title} (n = {len(network):,})", fontsize=9, pad=5)
    ax.text(
        0.01,
        0.01,
        f"{len(edges):,} displayed edges; top {top_k} per patient",
        transform=ax.transAxes,
        fontsize=6,
        color="#4a4a4a",
        ha="left",
        va="bottom",
    )
    ax.set_axis_off()
    metadata = {
        "nodes_total": len(network),
        "original_nonself_edges": int(np.count_nonzero(
            np.triu(affinity.to_numpy(dtype=float), 1)
        )),
        "displayed_edges": len(edges),
    }
    return edges, metadata


def plot_similarity_network(
        graph_path: str | Path,
        output_path: str | Path,
        labels_path: str | Path | None = None,
        label_column: str = "cluster",
        top_k: int = 3,
        seed: int = 42,
        title: str = "Final unified patient similarity network",
        edge_table_path: str | Path | None = None,
        metadata_path: str | Path | None = None,
        cohort: str | None = None):
    """Render a spring-layout network from the strongest final-affinity edges."""
    graph_path, output_path = Path(graph_path), Path(output_path)
    if output_path.suffix.lower() != ".png":
        raise ValueError("The current project output profile requires a .png network figure")
    affinity = validate_affinity(pd.read_csv(graph_path, index_col=0))
    labels = load_node_labels(labels_path, affinity.index, label_column)
    color_map = _cluster_color_map(labels, cohort)
    fig, ax = plt.subplots(figsize=(7.2, 6.2), layout="constrained")
    edges, panel_metadata = _draw_network_panel(
        ax, affinity, labels, color_map, top_k, seed, title
    )
    if color_map:
        legend_handles = [
            Line2D([], [], marker="o", linestyle="", markersize=4,
                   markerfacecolor=color, markeredgewidth=0,
                   label=f"Cluster {category}")
            for category, color in color_map.items()
        ]
        ax.legend(handles=legend_handles, title="Cluster", ncol=2,
                  loc="center left", bbox_to_anchor=(1.01, 0.5),
                  handletextpad=0.3, columnspacing=0.8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _save_png_and_pdf(fig, output_path)
    plt.close(fig)

    if edge_table_path is not None:
        edge_table_path = Path(edge_table_path)
        edge_table_path.parent.mkdir(parents=True, exist_ok=True)
        edges.to_csv(edge_table_path, index=False)
    metadata = {
        "source_graph": str(graph_path),
        **panel_metadata,
        "edge_rule": f"union of top {top_k} positive non-self affinities per patient",
        "all_nodes_retained": True,
        "layout": "NetworkX weighted spring layout",
        "layout_seed": int(seed),
        "node_color": label_column if labels is not None else "uniform",
        "analysis_impact": "None; edge filtering is visualization only",
    }
    if metadata_path is not None:
        metadata_path = Path(metadata_path)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def plot_similarity_network_grid(
        graph_paths,
        output_path: str | Path,
        panel_titles,
        labels_path: str | Path | None = None,
        label_paths=None,
        label_column: str = "cluster",
        top_k: int = 3,
        seed: int = 42,
        title: str = "Patient similarity networks",
        edge_table_path: str | Path | None = None,
        metadata_path: str | Path | None = None,
        cohort: str | None = None):
    """Render four labeled affinity graphs in a 2x2 grid."""
    graph_paths = [Path(path) for path in graph_paths]
    panel_titles = list(panel_titles)
    output_path = Path(output_path)
    if len(graph_paths) != 4 or len(panel_titles) != 4:
        raise ValueError("The four-panel network figure requires four graphs and four titles")
    if output_path.suffix.lower() != ".png":
        raise ValueError("The current project output profile requires a .png network figure")

    affinities = [validate_affinity(pd.read_csv(path, index_col=0))
                  for path in graph_paths]
    if labels_path is not None and label_paths is not None:
        raise ValueError("Use either one shared label file or four panel label files")
    if label_paths is not None:
        label_paths = [Path(path) for path in label_paths]
        if len(label_paths) != 4:
            raise ValueError("Four-panel figures require four panel label files")
        panel_labels = [
            load_node_labels(path, affinity.index, label_column)
            for path, affinity in zip(label_paths, affinities)
        ]
        combined_labels = pd.concat(panel_labels, ignore_index=True)
    else:
        all_node_ids = list(dict.fromkeys(
            sample_id for affinity in affinities for sample_id in affinity.index
        ))
        shared_labels = load_node_labels(labels_path, all_node_ids, label_column)
        panel_labels = [
            None if shared_labels is None else shared_labels.loc[affinity.index]
            for affinity in affinities
        ]
        combined_labels = shared_labels
    color_map = _cluster_color_map(combined_labels, cohort)

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 8.4), layout="constrained")
    combined_edges = []
    panel_records = []
    for index, (ax, graph_path, affinity, panel_title) in enumerate(zip(
            axes.flat, graph_paths, affinities, panel_titles)):
        labels = panel_labels[index]
        edges, panel_metadata = _draw_network_panel(
            ax, affinity, labels, color_map, top_k, seed + index, panel_title
        )
        edge_copy = edges.copy()
        edge_copy.insert(0, "network", panel_title)
        combined_edges.append(edge_copy)
        panel_records.append({
            "title": panel_title,
            "source_graph": str(graph_path),
            **panel_metadata,
        })

    if color_map:
        legend_handles = [
            Line2D([], [], marker="o", linestyle="", markersize=4,
                   markerfacecolor=color, markeredgewidth=0,
                   label=f"Cluster {category}")
            for category, color in color_map.items()
        ]
        fig.legend(
            handles=legend_handles,
            title="Cluster",
            ncol=min(8, len(legend_handles)),
            loc="outside lower center",
            handletextpad=0.25,
            columnspacing=0.75,
        )
    fig.suptitle(title, fontsize=11)
    comparison_note = (
        " K-means cluster numbers are assigned independently across panels; "
        "matching colors do not establish cluster correspondence."
        if label_paths is not None else ""
    )
    fig.text(
        0.5,
        0.005,
        "Layouts are calculated separately; node positions are not comparable across panels. "
        f"Edge filtering is for display only.{comparison_note}",
        ha="center",
        va="bottom",
        fontsize=6.5,
        color="#4a4a4a",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _save_png_and_pdf(fig, output_path)
    plt.close(fig)

    if edge_table_path is not None:
        edge_table_path = Path(edge_table_path)
        edge_table_path.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(combined_edges, ignore_index=True).to_csv(edge_table_path, index=False)
    metadata = {
        "figure_type": "four-panel patient similarity network",
        "panels": panel_records,
        "edge_rule": f"union of top {top_k} positive non-self affinities per patient",
        "all_nodes_retained_within_each_graph": True,
        "layout": "separate NetworkX weighted spring layout for each panel",
        "layout_seed_start": int(seed),
        "node_color": label_column if combined_labels is not None else "uniform",
        "label_source": (
            "one K-means label file per panel" if label_paths is not None
            else "shared file" if combined_labels is not None else "uniform"
        ),
        "shared_color_mapping": combined_labels is not None,
        "analysis_impact": "None; edge filtering and layout are visualization only",
    }
    if metadata_path is not None:
        metadata_path = Path(metadata_path)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main():
    parser = argparse.ArgumentParser()
    graph_group = parser.add_mutually_exclusive_group(required=True)
    graph_group.add_argument("--graph", type=Path)
    graph_group.add_argument("--graphs", type=Path, nargs=4)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--label-files", type=Path, nargs=4)
    parser.add_argument("--label-column", default="cluster")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--title", default="Final unified patient similarity network")
    parser.add_argument("--panel-titles", nargs=4,
                        default=["mRNA fused graph", "Protein fused graph",
                                 "Methylation fused graph", "Final unified graph"])
    parser.add_argument("--edge-table", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--cohort", choices=["BRCA", "CRC"])
    args = parser.parse_args()
    if args.graphs:
        plot_similarity_network_grid(
            args.graphs, args.output, args.panel_titles,
            labels_path=args.labels, label_paths=args.label_files,
            label_column=args.label_column, top_k=args.top_k,
            seed=args.seed, title=args.title,
            edge_table_path=args.edge_table, metadata_path=args.metadata,
            cohort=args.cohort,
        )
    else:
        plot_similarity_network(
            args.graph, args.output, args.labels, args.label_column,
            args.top_k, args.seed, args.title, args.edge_table, args.metadata,
            args.cohort)


if __name__ == "__main__":
    main()
