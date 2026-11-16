"""Evaluate BRCA survival across overlap ratios."""
from __future__ import annotations

from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys


os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONFAULTHANDLER"] = "1"

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from figure_style import COHORT_CLUSTER_COLORS  # noqa: E402

DEFAULT_CONFIG = ROOT / "BRCA" / "config" / "default.json"
DEFAULT_RATIOS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
FIXED_CLUSTERS = 5


def select_variable_features_in_memory(
    omics: dict[str, pd.DataFrame], modalities: list[str], top_n: int
) -> dict[str, pd.DataFrame]:
    selected: dict[str, pd.DataFrame] = {}
    for modality in modalities:
        frame = omics[modality]
        variances = frame.var(axis=0)
        valid = variances[np.isfinite(variances) & (variances > 0)]
        if valid.empty:
            raise ValueError(f"No variable features remain in {modality}")
        features = valid.sort_values(ascending=False, kind="mergesort").head(top_n).index
        selected[modality] = frame.loc[:, features].copy()
    return selected


def cluster_from_fused_graphs(
    graphs: list[pd.DataFrame], modalities: list[str], config: dict
) -> tuple[list[str], np.ndarray]:
    from threadpoolctl import threadpool_limits
    from pipeline import align_and_merge_dm_embeddings, diffusion_map

    embeddings = []
    with threadpool_limits(limits=1):
        for number, graph in enumerate(graphs, 1):
            print(f"[DM] modality {number}/{len(graphs)}", flush=True)
            embedding, diagnostics = diffusion_map(
                graph, int(config["dm_components"])
            )
            if diagnostics["positive_nontrivial_components"] < int(
                config["dm_components"]
            ):
                raise ValueError("A modality graph has too few positive DM components")
            embeddings.append(embedding)

        print("[DM] aligning modality embeddings", flush=True)
        merged, _, _ = align_and_merge_dm_embeddings(embeddings, modalities)

        from sklearn.cluster import KMeans

        print(f"[K-means] K={FIXED_CLUSTERS}", flush=True)
        labels = KMeans(
            n_clusters=FIXED_CLUSTERS,
            random_state=int(config["seed"]),
            n_init=int(config["kmeans_n_init"]),
        ).fit_predict(merged)

    if len(np.unique(labels)) != FIXED_CLUSTERS:
        raise ValueError("K-means produced fewer than five populated clusters")
    return list(merged.index), labels.astype(int) + 1


def prepare_survival(
    sample_ids: list[str], labels: np.ndarray, clinical: pd.DataFrame, config: dict
) -> pd.DataFrame:
    predictions = pd.DataFrame({"sample_id": sample_ids, "cluster": labels}).set_index(
        "sample_id"
    )
    table = predictions.join(clinical, how="left")
    settings = config["survival"]
    table["time"] = pd.to_numeric(table[settings["time_column"]], errors="coerce")
    table["time"] /= float(settings.get("time_divisor", 1.0))
    table["event"] = pd.to_numeric(table[settings["event_column"]], errors="coerce")
    valid = table.dropna(subset=["time", "event", "cluster"]).copy()
    valid = valid[(valid["time"] >= 0) & valid["event"].isin([0, 1])]
    if valid["cluster"].nunique() != FIXED_CLUSTERS:
        raise ValueError("Fewer than five clusters contain valid survival records")
    return valid.loc[:, ["cluster", "time", "event"]]


def draw_survival_curve(
    survival: pd.DataFrame, ratio: float, destination: Path, time_unit: str
) -> float:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import multivariate_logrank_test

    test = multivariate_logrank_test(
        survival["time"], survival["cluster"], survival["event"]
    )
    p_value = float(test.p_value)
    colors = COHORT_CLUSTER_COLORS["BRCA"]

    fig, ax = plt.subplots(figsize=(7.4, 5.4), layout="constrained")
    for cluster in range(1, FIXED_CLUSTERS + 1):
        subset = survival[survival["cluster"] == cluster]
        fitter = KaplanMeierFitter(
            label=f"Cluster {cluster} (n={len(subset)})"
        )
        fitter.fit(subset["time"], event_observed=subset["event"])
        fitter.plot_survival_function(
            ax=ax,
            ci_show=False,
            color=colors[cluster],
            linestyle="-",
            linewidth=2.2,
        )

    ax.set_xlabel(f"Time ({time_unit})")
    ax.set_ylabel("Survival probability")
    ax.set_ylim(0, 1.03)
    ax.set_title(f"BRCA survival; overlap={ratio:.1f}, K={FIXED_CLUSTERS}")
    ax.text(
        0.98,
        0.97,
        f"Global log-rank p = {p_value:.3g}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.9},
    )
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(
        destination.with_suffix(".pdf"), format="pdf",
        bbox_inches="tight", facecolor="white",
    )
    plt.close(fig)
    return p_value


def compute_one_ratio(
    config_path: Path,
    ratio: float,
    survival_output: Path,
    artifact_output: Path | None = None,
) -> None:
    from pipeline import dm_predict, run_r_fusion
    from real_cohort_analysis import load_brca, split_all_missing, validate_inputs

    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("cohort") != "BRCA":
        raise ValueError("This experiment requires the BRCA configuration")
    if int(config["clusters"]) != FIXED_CLUSTERS:
        raise ValueError("BRCA overlap sensitivity is configured for fixed K=5")

    modalities = list(config["modalities"])
    omics, clinical, reference, _ = load_brca(config)
    validate_inputs(omics, clinical, reference, modalities)
    selected = select_variable_features_in_memory(
        omics, modalities, int(config["top_variable_features"])
    )
    views, mask = split_all_missing(selected, modalities, ratio, int(config["seed"]))




    working = survival_output.parent / "fusion_work"
    shutil.rmtree(working, ignore_errors=True)
    input_dir = working / "input"
    fusion_dir = working / "imgf"
    input_dir.mkdir(parents=True, exist_ok=True)
    fusion_dir.mkdir(parents=True, exist_ok=True)
    try:
        for number, view in enumerate(views, 1):
            view.to_csv(input_dir / f"view{number}.tsv", sep="\t")

        fusion_config = {
            "rscript": config["rscript"],
            "iterations": int(config["iterations"]),
            "fusion_knn": int(config["fusion_knn"]),
            "dm_components": int(config["dm_components"]),
            "seed": int(config["seed"]),
            "kmeans_n_init": int(config["kmeans_n_init"]),
            "output_profile": "screening",
        }
        print(f"[BRCA overlap={ratio:.1f}] running fusion", flush=True)
        graphs, _ = run_r_fusion(input_dir, fusion_dir, fusion_config)
        print(f"[BRCA overlap={ratio:.1f}] fusion completed", flush=True)
        if artifact_output is None:
            sample_ids, labels = cluster_from_fused_graphs(
                graphs, modalities, config
            )
        else:
            artifact_output.mkdir(parents=True, exist_ok=True)
            mask.to_csv(artifact_output / "missingness.csv")
            membership = mask.copy()
            membership["membership_group"] = membership.apply(
                lambda row: (
                    "shared_all"
                    if bool(row[modalities].all())
                    else f"{next(name for name in modalities if bool(row[name]))}_only"
                ),
                axis=1,
            )
            membership.to_csv(artifact_output / "sample_membership.csv")
            sample_ids, labels_zero_based, _ = dm_predict(
                graphs,
                artifact_output,
                fusion_config,
                n_clusters=FIXED_CLUSTERS,
                modality_names=modalities,
            )
            labels = labels_zero_based.astype(int) + 1
            pd.DataFrame(
                {"sample_id": sample_ids, "cluster": labels}
            ).to_csv(artifact_output / "predictions.csv", index=False)
        survival = prepare_survival(sample_ids, labels, clinical, config)
        survival_output.parent.mkdir(parents=True, exist_ok=True)
        survival.to_csv(survival_output)
        print(
            f"[BRCA overlap={ratio:.1f}] computation completed; "
            f"samples={len(survival)}",
            flush=True,
        )
    finally:
        shutil.rmtree(working, ignore_errors=True)


def run_parent(
    config_path: Path, ratios: list[float], export_artifacts: bool = False
) -> None:
    temp_parent = ROOT.parent / "brca_overlap_k5_stage_v2"
    temp_parent.mkdir(parents=True, exist_ok=True)
    staging_root = temp_parent / "overlap_survival_staging"
    staging_root.mkdir(parents=True, exist_ok=True)
    for ratio in ratios:
        staging = staging_root / f"overlap_{ratio:.1f}"
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True, exist_ok=True)
        try:
            survival_path = staging / "survival.csv"
            temporary_png = staging / "kaplan_meier_k5.png"
            temporary_pdf = staging / "kaplan_meier_k5.pdf"
            artifact_staging = staging / "IMGF_k5"
            compute_command = [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                "--config",
                str(config_path),
                "--worker-ratio",
                f"{ratio:.12g}",
                "--worker-survival-output",
                str(survival_path),
            ]
            if export_artifacts:
                compute_command.extend(
                    ["--worker-artifact-output", str(artifact_staging)]
                )
            completed = subprocess.run(compute_command, cwd=ROOT)
            if completed.returncode:
                raise subprocess.CalledProcessError(
                    completed.returncode, compute_command
                )



            plot_command = [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                "--config",
                str(config_path),
                "--plot-ratio",
                f"{ratio:.12g}",
                "--survival-input",
                str(survival_path),
                "--plot-output",
                str(temporary_png),
            ]
            plotted = subprocess.run(plot_command, cwd=ROOT)
            if plotted.returncode:
                raise subprocess.CalledProcessError(plotted.returncode, plot_command)

            output_dir = ROOT / "BRCA" / f"overlap_{ratio:.1f}"
            output_dir.mkdir(parents=True, exist_ok=True)
            os.replace(temporary_png, output_dir / "kaplan_meier_k5.png")
            os.replace(temporary_pdf, output_dir / "kaplan_meier_k5.pdf")
            pdf_delivery = ROOT / "BRCA" / "figures" / "overlap_survival_k5"
            pdf_delivery.mkdir(parents=True, exist_ok=True)
            shutil.copy2(
                output_dir / "kaplan_meier_k5.pdf",
                pdf_delivery / f"kaplan_meier_overlap_{ratio:.1f}_k5.pdf",
            )
            if export_artifacts:
                artifact_output = output_dir / "IMGF_k5"
                shutil.copytree(
                    artifact_staging, artifact_output, dirs_exist_ok=True
                )
                predictions_output = output_dir / "predictions_k5.csv"
                shutil.copy2(
                    artifact_output / "predictions.csv", predictions_output
                )
                shutil.copy2(
                    artifact_output / "sample_membership.csv",
                    output_dir / "sample_membership.csv",
                )
            print(f"[BRCA overlap={ratio:.1f}] saved {output_dir}", flush=True)
        finally:
            shutil.rmtree(staging, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate BRCA K=5 survival curves for selected overlap ratios."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--ratios", nargs="+", type=float, default=list(DEFAULT_RATIOS))
    parser.add_argument(
        "--export-artifacts",
        action="store_true",
        help=(
            "Retain predictions, DM files, the complete second-affs graph, "
            "for each requested ratio."
        ),
    )
    parser.add_argument("--worker-ratio", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--worker-survival-output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker-artifact-output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--plot-ratio", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--survival-input", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--plot-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    internal_modes = sum(
        value is not None for value in (args.worker_ratio, args.plot_ratio)
    )
    if internal_modes > 1:
        raise ValueError("Only one internal worker mode may be selected")
    ratios = (
        [args.worker_ratio]
        if args.worker_ratio is not None
        else ([args.plot_ratio] if args.plot_ratio is not None else args.ratios)
    )
    if any(not 0 < ratio <= 1 for ratio in ratios):
        raise ValueError("Every overlap ratio must be in (0, 1]")
    if len(set(ratios)) != len(ratios):
        raise ValueError("Overlap ratios must be unique")

    if args.worker_ratio is not None:
        if args.worker_survival_output is None:
            raise ValueError("The compute worker requires --worker-survival-output")
        compute_one_ratio(
            args.config.resolve(),
            args.worker_ratio,
            args.worker_survival_output.resolve(),
            (
                args.worker_artifact_output.resolve()
                if args.worker_artifact_output is not None
                else None
            ),
        )
    elif args.plot_ratio is not None:
        if (
            args.survival_input is None
            or args.plot_output is None
        ):
            raise ValueError("The plot worker requires survival and plot outputs")
        config = json.loads(args.config.resolve().read_text(encoding="utf-8"))
        survival = pd.read_csv(args.survival_input.resolve(), index_col=0)
        p_value = draw_survival_curve(
            survival,
            args.plot_ratio,
            args.plot_output.resolve(),
            str(config["survival"]["time_unit"]),
        )
        print(
            f"[BRCA overlap={args.plot_ratio:.1f}] plot completed; "
            f"log-rank p={p_value:.6g}",
            flush=True,
        )
    else:
        run_parent(args.config.resolve(), ratios, args.export_artifacts)


if __name__ == "__main__":
    main()
