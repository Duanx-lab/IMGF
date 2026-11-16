"""Plot simulation metrics and exploratory embeddings."""
from pathlib import Path
import json
import os

os.environ.pop("LC_ALL", None)
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pipeline import ROOT, load_data, split_views, save_json

COLORS = {"IMGF": "#bc4749", "IntegrAO": "#7364a4",
          "NEMO": "#3283a8", "MSNE": "#c4873b"}
MARKERS = {"IMGF": "o", "IntegrAO": "s", "NEMO": "^", "MSNE": "D"}
TITLES = {"mRNA_complete": "mRNA complete", "Protein_complete": "Protein complete",
          "Methyl_complete": "Methylation complete", "all_missing": "All omics partially missing"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                     "font.size": 8, "axes.spines.right": False, "axes.spines.top": False,
                     "pdf.fonttype": 42, "svg.fonttype": "none", "legend.frameon": False})


def configured_path(config, key, default):
    bases = {"simulation_dir": "data", "results_dir": "results", "figures_dir": "figures",
             "logs_dir": "logs", "reports_dir": "reports"}
    if key in config:
        path = Path(config[key])
    elif key in bases and config.get("simulation", {}).get("cluster_design"):
        simulation = config["simulation"]
        delta = f"{float(simulation['delta']):g}"
        experiment = Path("simulations") / f"cluster_{simulation['cluster_design']}" / \
            f"delta_{delta}" / f"seed_{simulation['seed']}"
        path = Path(bases[key]) / experiment
    else:
        path = Path(default)
    return path if path.is_absolute() else ROOT / path


def export(fig, name, folder, formats):
    for extension in formats:
        options = {"bbox_inches": "tight", "facecolor": "white"}
        if extension == "png":
            options["dpi"] = 300
        fig.savefig(folder / f"{name}.{extension}", **options)
    plt.close(fig)


def metric_panel(ax, table, scenario, metric, methods):
    data = table[table.scenario == scenario]
    for method in methods:
        rows = data[data.method == method].sort_values("ratio")
        values = rows[metric].where(rows.status == "success")
        ax.plot(rows.ratio, values, marker=MARKERS[method], markersize=3, linewidth=1.2,
                color=COLORS[method], label=method)
    failures = data[data.status != "success"].groupby("method").size()
    if len(failures):
        note = "; ".join(f"{m}: {n}/{len(data[data.method == m])} failed" for m, n in failures.items())
        ax.text(.02, .03, note, transform=ax.transAxes, fontsize=6.5, color="#444444")
    ax.set(title=TITLES[scenario], xlabel="Shared samples / union", ylabel=metric, xlim=(.05, .95))
    if metric == "NMI": ax.set_ylim(0, 1.03)
    elif metric == "ARI": ax.set_ylim(-.1, 1.03)
    ax.set_xticks([.1, .3, .5, .7, .9])
    ax.grid(alpha=.18)


def scatter_panel(ax, frame, title, labels, cmap):
    c = [cmap[int(labels.loc[s])-1] for s in frame.index]
    ax.scatter(frame.UMAP1, frame.UMAP2, s=6, c=c, alpha=.8, linewidths=0, rasterized=True)
    ax.set(title=title, xlabel="UMAP 1", ylabel="UMAP 2")
    ax.set_xticks([])
    ax.set_yticks([])


def render_screening(config, table, figures_root):
    """Write one compact PNG for delta screening and no plot-source tables."""
    scenarios, methods = config["scenarios"], config["methods"]
    expected = len(scenarios) * len(config["ratios"]) * len(methods)
    if len(table) != expected or table.duplicated(["scenario", "ratio", "method"]).any():
        raise ValueError("Incomplete or duplicate benchmark table")
    figures_root.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, len(scenarios), figsize=(12, 6.2), layout="constrained")
    for column, scenario in enumerate(scenarios):
        metric_panel(axes[0, column], table, scenario, "NMI", methods)
        metric_panel(axes[1, column], table, scenario, "ARI", methods)
        axes[0, column].text(-.13, 1.07, chr(97 + column), transform=axes[0, column].transAxes,
                             fontweight="bold")
        axes[1, column].text(-.13, 1.07, chr(101 + column), transform=axes[1, column].transAxes,
                             fontweight="bold")
    handles = [Line2D([], [], color=COLORS[m], marker=MARKERS[m], label=m, markersize=4)
               for m in methods]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(methods))
    if "dataset_label" in config:
        title = f"{config['dataset_label']}: clustering agreement"
    else:
        delta = float(config["simulation"]["delta"])
        title = f"Delta screening: clustering agreement (delta = {delta:g})"
    fig.suptitle(title, fontsize=10)
    dm_components = int(config["dm_components"])
    export(fig, f"screening_metrics_dm{dm_components}", figures_root, ("png",))
    print("Compact screening figure saved.", flush=True)


def render_all(config):
    results_root = configured_path(config, "results_dir", "results")
    figures_root = configured_path(config, "figures_dir", "figures")
    reports_root = configured_path(config, "reports_dir", "reports")
    data_root = configured_path(config, "simulation_dir", "data/simulated")
    figures_root.mkdir(parents=True, exist_ok=True)
    reports_root.mkdir(parents=True, exist_ok=True)
    formats = tuple(config.get("figure_formats", ["png", "pdf", "svg"]))
    unsupported = set(formats) - {"png", "pdf", "svg"}
    if not formats or unsupported:
        raise ValueError(f"Unsupported figure formats: {sorted(unsupported)}")
    table = pd.read_csv(results_root / "benchmark_metrics.csv")
    if config.get("output_profile") == "screening":
        render_screening(config, table, figures_root)
        return
    scenarios, methods = config["scenarios"], config["methods"]
    expected = len(scenarios)*len(config["ratios"])*len(methods)
    if len(table) != expected or table.duplicated(["scenario", "ratio", "method"]).any():
        raise ValueError("Incomplete or duplicate benchmark table")
    table.to_csv(figures_root / "source_metrics.csv", index=False)
    for metric in ("NMI", "ARI"):
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8), layout="constrained")
        for i, (ax, scenario) in enumerate(zip(axes.flat, scenarios)):
            metric_panel(ax, table, scenario, metric, methods)
            ax.text(-.13, 1.07, chr(97+i), transform=ax.transAxes, fontweight="bold")
        handles = [Line2D([], [], color=COLORS[m], marker=MARKERS[m], label=m, markersize=4) for m in methods]
        fig.legend(handles=handles, loc="outside lower center", ncol=4)
        fig.suptitle(f"True missingness benchmark: {metric} (one fixed seed)", fontsize=10)
        export(fig, f"{metric.lower()}_curves", figures_root, formats)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.7), layout="constrained")
    for ax, scenario in zip(axes.flat, scenarios):
        for method in methods:
            rows = table[(table.scenario == scenario) & (table.method == method)].sort_values("ratio")
            ax.plot(rows.ratio, rows.seconds, marker=MARKERS[method], color=COLORS[method],
                    markersize=3, linewidth=1, label=method)
            failed = rows[rows.status != "success"]
            ax.scatter(failed.ratio, failed.seconds, marker="x", color="black", s=18, zorder=4)
        ax.set(title=TITLES[scenario], xlabel="Shared samples / union", ylabel="Wall time (s)")
        ax.grid(alpha=.18)
    handles, _ = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles=handles, loc="outside lower center", ncol=4)
    fig.suptitle("CPU runtime; black crosses mark failed attempts", fontsize=10)
    export(fig, "timing_ratio", figures_root, formats)

    fig, ax = plt.subplots(figsize=(5.5, 3.5), layout="constrained")
    means = table.groupby("method").seconds.mean().reindex(methods)
    ax.bar(methods, means, color=[COLORS[m] for m in methods], width=.65)
    ax.set_ylim(0, float(means.max()) * 1.18)
    ax.set(ylabel="Mean wall time per attempt (s)", title="CPU runtime across 36 cases per method")
    ax.text(.01, .98, "Includes failed attempts; no repeated-seed uncertainty", transform=ax.transAxes,
            va="top", fontsize=7)
    export(fig, "timing_bar", figures_root, formats)

    import umap
    datasets, truth = load_data(data_root)
    views, mask = split_views(datasets, "all_missing", .7, config["seed"])
    coordinates = []
    umap_source = figures_root / "umap_source"
    umap_source.mkdir(parents=True, exist_ok=True)
    names = ["mRNA", "Protein", "Methylation"]
    for view, name in zip(views, names):
        values = view.to_numpy(dtype=float)
        sd = values.std(axis=0, ddof=1)
        keep = sd > 0
        values = (values[:, keep]-values[:, keep].mean(axis=0))/sd[keep]
        xy = umap.UMAP(n_neighbors=15, min_dist=.1, random_state=config["seed"], n_jobs=1).fit_transform(values)
        frame = pd.DataFrame(xy, index=view.index, columns=["UMAP1", "UMAP2"])
        frame.to_csv(umap_source / f"{name.lower()}.csv")
        coordinates.append(frame)
    case = results_root / "benchmark/all_missing_0.7/IMGF"
    status = json.loads((case / "status.json").read_text())
    dm_path = case / "dm_embedding.csv"
    diagnostics = json.loads((case / "dm_diagnostics.json").read_text()) if (case / "dm_diagnostics.json").exists() else {}
    integrated = None
    if dm_path.exists():
        embedding = pd.read_csv(dm_path, index_col=0)
        valid_columns = np.any(embedding.values != 0, axis=0)
        if valid_columns.any():

            values = embedding.values[:, valid_columns]
            scale = float(np.max(np.abs(values)))
            xy = umap.UMAP(n_neighbors=15, min_dist=.1, random_state=config["seed"], n_jobs=1).fit_transform(values / scale)
            integrated = pd.DataFrame(xy, index=embedding.index, columns=["UMAP1", "UMAP2"])
            integrated.to_csv(umap_source / "integrated_diagnostic.csv")
            save_json(umap_source / "display_transform.json", {"global_divisor": scale,
                      "nonzero_components": int(valid_columns.sum()), "clustering_status": status["status"],
                      "purpose": "UMAP visualization only; never fed into clustering"})
    palette = list(plt.get_cmap("tab20").colors[:15])
    def integrated_panel(ax):
        if integrated is None:
            ax.text(.5, .5, "IMGF embedding unavailable\nSee failure diagnostics", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
        else:
            title = "IMGF embedding" if status["status"] == "success" else "IMGF: degenerate DM (diagnostic only)"
            scatter_panel(ax, integrated, title, truth, palette)
    for frame, name in zip(coordinates, names):
        fig, ax = plt.subplots(figsize=(3.5, 3), layout="constrained")
        scatter_panel(ax, frame, f"{name} before fusion (n={len(frame)})", truth, palette)
        export(fig, f"umap_single_{name.lower()}", figures_root, formats)
    fig, ax = plt.subplots(figsize=(4, 3.3), layout="constrained")
    integrated_panel(ax)
    export(fig, "umap_integrated", figures_root, formats)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6), layout="constrained")
    for ax, frame, name in zip(axes.flat, coordinates, names):
        scatter_panel(ax, frame, f"{name} before fusion (n={len(frame)})", truth, palette)
    integrated_panel(axes.flat[3])
    legend = [Line2D([], [], marker="o", linestyle="", color=palette[i], label=str(i+1), markersize=4) for i in range(15)]
    fig.legend(handles=legend, title="Simulated cluster (color only)", loc="outside lower center", ncol=15, fontsize=6)
    fig.suptitle("UMAP: actual missingness, overlap = 0.7; axes are not comparable", fontsize=9)
    export(fig, "umap_overview", figures_root, formats)

    fig, axes = plt.subplots(2, 4, figsize=(12, 6.3), layout="constrained")
    for ax, scenario in zip(axes[0], scenarios): metric_panel(ax, table, scenario, "NMI", methods)
    for ax, frame, name in zip(axes[1], coordinates, names): scatter_panel(ax, frame, name, truth, palette)
    integrated_panel(axes[1,3])
    fig.legend(handles=[Line2D([], [], color=COLORS[m], marker=MARKERS[m], label=m) for m in methods],
               loc="outside lower center", ncol=4)
    fig.suptitle("Clustering benchmark and exploratory UMAP; failed IMGF scores are not imputed", fontsize=10)
    export(fig, "final_figure", figures_root, formats)

    rows = []
    for status_path in (results_root / "benchmark").glob("*/IMGF/dm_diagnostics.json"):
        info = json.loads(status_path.read_text())
        modality_info = info.get("modalities")
        if modality_info:
            for item in modality_info:
                rows.append({"case": status_path.parent.parent.name,
                             "modality": item["modality"],
                             "effective_components": item["positive_nontrivial_components"], **{
                             f"eigenvalue_{i}": v for i, v in enumerate(item["eigenvalues"])}})
        else:
            rows.append({"case": status_path.parent.parent.name, "modality": "combined_graph",
                         "effective_components": info["positive_nontrivial_components"], **{
                         f"eigenvalue_{i}": v for i, v in enumerate(info["eigenvalues"])}})
    pd.DataFrame(rows).to_csv(results_root / "dm_spectrum_summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 3.4), layout="constrained")
    if diagnostics:
        modality_info = diagnostics.get("modalities")
        if modality_info:
            for item in modality_info:
                values = np.array(item["eigenvalues"])[1:]
                ax.semilogy(np.arange(1, len(values)+1), np.maximum(values, 1e-18),
                            "o-", label=item["modality"])
        else:
            values = np.array(diagnostics["eigenvalues"])[1:]
            ax.semilogy(np.arange(1, len(values)+1), np.maximum(values, 1e-18),
                        "o-", color=COLORS["IMGF"], label="Combined graph")
        ax.axhline(1e-10, linestyle="--", color="gray", label="Existing DM eigenvalue threshold")
        ax.set(xlabel="Nontrivial component index", ylabel="Eigenvalue",
               title=f"Per-modality {config['dm_components']}D DM after {config['iterations']} fusion iterations: all-missing overlap 0.7")
        ax.legend(fontsize=7)
    export(fig, "dm_spectrum", figures_root, formats)
    save_json(reports_root / "figure_contract.json", {
        "claim": "Observed performance and runtime under actual sample missingness; no assumed winner",
        "backend": "python", "archetype": "quantitative grid", "replicates": 1,
        "uncertainty": "Not estimated", "missing_scores": "Gaps with failure annotations",
        "umap": "Exploratory only; labels determine color, not coordinates",
        "formats": list(formats), "font_floor_pt": 6,
        "source_metrics": str(figures_root / "source_metrics.csv"),
        "reused_style": "Local four-scenario arrangement only"})
    print("Figures and source tables saved.", flush=True)


if __name__ == "__main__":
    import sys
    current_config = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    render_all(current_config)
