"""Run BRCA or CRC through the current refactored IMGF workflow."""
from __future__ import annotations

from pathlib import Path
from itertools import combinations
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pipeline import dm_predict, run_r_fusion  # noqa: E402


def save_json(path: str | Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def project_path(path: str | Path) -> Path:
    """Resolve a project-relative path without changing the saved upstream files."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_brca(config: dict):
    import pyreadr

    source = Path(config["source"]["rdata"])
    objects = pyreadr.read_r(source)
    names = config["source"]["objects"]
    omics = {}
    for modality, object_name in names.items():
        frame = objects[object_name].copy()
        frame.index = frame.index.astype(str)
        frame.columns = frame.columns.astype(str)
        omics[modality] = frame
    clinical = objects[config["source"]["clinical_object"]].copy()
    clinical.index = clinical.index.astype(str)
    clinical.index.name = "sample_id"
    labels = pd.read_csv(config["source"]["reference_labels"])
    labels["sample"] = labels["sample"].astype(str)
    reference = labels.set_index("sample")["class"].rename("reference_class")
    return omics, clinical, reference, {
        "source_files": [source, Path(config["source"]["reference_labels"])],
        "sample_id_strategy": "RData row names",
    }


def load_crc(config: dict):
    source = config["source"]
    omics = {
        modality: pd.read_csv(path)
        for modality, path in source["omics"].items()
    }
    clinical = pd.read_csv(source["clinical"])
    sizes = {len(frame) for frame in [*omics.values(), clinical]}
    if len(sizes) != 1:
        raise ValueError("CRC omics and clinical tables have different row counts")
    sample_ids = [f"CRC_{number:04d}" for number in range(1, len(clinical) + 1)]
    for frame in omics.values():
        frame.index = sample_ids
        frame.index.name = "sample_id"
        frame.columns = frame.columns.astype(str)
    clinical.index = sample_ids
    clinical.index.name = "sample_id"
    clinical = clinical.rename(columns=source["clinical_columns"])
    reference = clinical["CMS"].rename("reference_class")
    return omics, clinical, reference, {
        "source_files": [*(Path(path) for path in source["omics"].values()),
                         Path(source["clinical"])],
        "sample_id_strategy": (
            "Stable row-order proxy IDs because the supplied CRC CSV files contain no patient ID column"
        ),
    }


def validate_inputs(omics: dict[str, pd.DataFrame], clinical: pd.DataFrame,
                    reference: pd.Series, modality_order: list[str]) -> dict:
    if set(omics) != set(modality_order):
        raise ValueError("Configured modalities do not match loaded omics")
    first_ids = list(omics[modality_order[0]].index.astype(str))
    first_set = set(first_ids)
    audit = {"modalities": {}, "clinical": {}}
    for name in modality_order:
        frame = omics[name]
        frame.index = frame.index.astype(str)
        if not frame.index.is_unique or not frame.columns.is_unique:
            raise ValueError(f"{name} contains duplicate sample or feature IDs")
        if set(frame.index) != first_set:
            raise ValueError(f"{name} sample IDs differ from the other modalities")
        values = frame.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{name} contains nonfinite values")
        variances = frame.var(axis=0)
        audit["modalities"][name] = {
            "samples": len(frame),
            "features": len(frame.columns),
            "constant_features": int((~np.isfinite(variances) | (variances <= 0)).sum()),
        }
    if not clinical.index.is_unique:
        raise ValueError("Clinical data contain duplicate sample IDs")
    if set(clinical.index.astype(str)) != first_set:
        raise ValueError("Clinical IDs do not match omics IDs")
    missing_reference = first_set - set(reference.dropna().index.astype(str))
    audit["clinical"] = {
        "samples": len(clinical),
        "columns": list(map(str, clinical.columns)),
        "missing_values": {str(column): int(clinical[column].isna().sum())
                           for column in clinical.columns},
        "samples_without_reference_class": len(missing_reference),
    }
    return audit


def select_variable_features(omics: dict[str, pd.DataFrame], modality_order: list[str],
                             top_n: int, data_dir: Path):
    selected, rows = {}, []
    data_dir.mkdir(parents=True, exist_ok=True)
    for modality in modality_order:
        frame = omics[modality]
        variances = frame.var(axis=0)
        valid = variances[np.isfinite(variances) & (variances > 0)]
        if valid.empty:
            raise ValueError(f"No variable features remain in {modality}")
        feature_ids = valid.sort_values(ascending=False, kind="mergesort").head(top_n).index
        selected[modality] = frame.loc[:, feature_ids].copy()
        selected[modality].to_csv(
            data_dir / f"{modality}.tsv.gz", sep="\t", compression="gzip"
        )
        rows.extend({"modality": modality, "feature": str(feature),
                     "variance": float(valid.loc[feature])}
                    for feature in feature_ids)
    pd.DataFrame(rows).to_csv(data_dir / "selected_features.csv", index=False)
    return selected


def split_all_missing(omics: dict[str, pd.DataFrame], modality_order: list[str],
                      ratio: float, seed: int):
    ids = np.array(sorted(omics[modality_order[0]].index.astype(str)))
    rng = np.random.RandomState(seed)
    shuffled = ids[rng.permutation(len(ids))]
    n_common = int(round(len(ids) * ratio))
    common = set(shuffled[:n_common])
    unique_groups = np.array_split(shuffled[n_common:], len(modality_order))
    keep_sets = [common | set(group) for group in unique_groups]
    views = [omics[name].loc[sorted(keep)]
             for name, keep in zip(modality_order, keep_sets)]
    mask = pd.DataFrame(
        {name: [sample_id in keep for sample_id in ids]
         for name, keep in zip(modality_order, keep_sets)},
        index=ids,
    )
    mask.index.name = "sample_id"
    return views, mask


def adjust_bh(p_values):
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 1.0
    for rank in range(len(values) - 1, -1, -1):
        index = order[rank]
        candidate = values[index] * len(values) / (rank + 1)
        running = min(running, candidate)
        adjusted[index] = min(running, 1.0)
    return adjusted


def analyze_reference(predictions: pd.DataFrame, reference: pd.Series,
                      results_dir: Path):
    from scipy.stats import chi2_contingency
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    table = predictions.set_index("sample_id")[["cluster"]].join(reference, how="left")
    valid = table.dropna(subset=["reference_class"])
    contingency = pd.crosstab(valid["cluster"], valid["reference_class"])
    contingency.to_csv(results_dir / "cluster_reference_contingency.csv")
    if contingency.shape[0] < 2 or contingency.shape[1] < 2:
        return {"samples": len(valid), "NMI": None, "ARI": None,
                "chi_square_p": None, "cramers_v": None}
    chi_square, p_value, _, _ = chi2_contingency(contingency)
    denominator = len(valid) * min(contingency.shape[0] - 1, contingency.shape[1] - 1)
    cramers_v = float(np.sqrt(chi_square / denominator)) if denominator > 0 else None
    return {
        "samples": len(valid),
        "NMI": float(normalized_mutual_info_score(valid["reference_class"], valid["cluster"])),
        "ARI": float(adjusted_rand_score(valid["reference_class"], valid["cluster"])),
        "chi_square_p": float(p_value),
        "cramers_v": cramers_v,
    }


def analyze_survival(predictions: pd.DataFrame, clinical: pd.DataFrame,
                     reference: pd.Series, config: dict, results_dir: Path):
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import logrank_test, multivariate_logrank_test

    settings = config["survival"]
    joined = predictions.set_index("sample_id").join(clinical, how="left").join(
        reference, how="left"
    )
    joined["time"] = pd.to_numeric(joined[settings["time_column"]], errors="coerce")
    joined["time"] = joined["time"] / float(settings.get("time_divisor", 1.0))
    joined["event"] = pd.to_numeric(joined[settings["event_column"]], errors="coerce")
    valid = joined.dropna(subset=["time", "event", "cluster"]).copy()
    valid = valid[(valid["time"] >= 0) & valid["event"].isin([0, 1])]
    valid.index.name = "sample_id"
    valid.to_csv(results_dir / "survival_analysis_table.csv")
    if valid["cluster"].nunique() < 2:
        raise ValueError("Survival analysis requires at least two populated clusters")
    global_test = multivariate_logrank_test(valid["time"], valid["cluster"], valid["event"])
    pairwise = []
    for first, second in combinations(sorted(valid["cluster"].unique()), 2):
        first_mask, second_mask = valid["cluster"] == first, valid["cluster"] == second
        result = logrank_test(
            valid.loc[first_mask, "time"], valid.loc[second_mask, "time"],
            valid.loc[first_mask, "event"], valid.loc[second_mask, "event"],
        )
        pairwise.append({
            "cluster_1": int(first), "cluster_2": int(second),
            "n_1": int(first_mask.sum()), "n_2": int(second_mask.sum()),
            "p_value": float(result.p_value),
        })
    pairwise_frame = pd.DataFrame(pairwise)
    if len(pairwise_frame):
        pairwise_frame["p_bh"] = adjust_bh(pairwise_frame["p_value"])
    pairwise_frame.to_csv(results_dir / "pairwise_logrank.csv", index=False)

    reference_p = None
    reference_valid = valid.dropna(subset=["reference_class"])
    if reference_valid["reference_class"].nunique() >= 2:
        reference_test = multivariate_logrank_test(
            reference_valid["time"], reference_valid["reference_class"],
            reference_valid["event"],
        )
        reference_p = float(reference_test.p_value)
    cluster_summary = valid.groupby("cluster").agg(
        samples=("event", "size"), events=("event", "sum"),
        median_follow_up=("time", "median"),
    ).reset_index()
    cluster_summary.to_csv(results_dir / "cluster_survival_summary.csv", index=False)
    summary = {
        "samples": len(valid),
        "events": int(valid["event"].sum()),
        "global_logrank_p": float(global_test.p_value),
        "reference_logrank_p": reference_p,
        "time_unit": settings["time_unit"],
        "pairwise_tests": len(pairwise_frame),
        "pairwise_bh_below_0.05": int((pairwise_frame.get("p_bh", pd.Series(dtype=float)) < 0.05).sum()),
    }
    save_json(results_dir / "survival_summary.json", summary)
    return valid, summary, KaplanMeierFitter


def run_functional_heatmaps(expression: pd.DataFrame, predictions_path: Path,
                            config: dict, directories: dict[str, Path]) -> dict:
    """Run the legacy-style cluster pathway analysis with current IMGF labels."""
    settings = config.get("functional_heatmaps", {})
    status_path = directories["results"] / "functional_heatmaps" / "status.json"
    if not settings.get("enabled", False):
        status = {"status": "skipped", "reason": "disabled in configuration"}
        save_json(status_path, status)
        return status

    gene_sets = Path(settings["gene_sets"])
    if not gene_sets.is_file():
        message = f"Gene-set file does not exist: {gene_sets}"
        status = {"status": "failed", "error": message}
        save_json(status_path, status)
        if settings.get("strict", False):
            raise FileNotFoundError(message)
        return status

    expression_path = directories["tmp"] / "functional_expression.tsv"
    expression.to_csv(expression_path, sep="\t")
    output_dir = directories["results"] / "functional_heatmaps"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = directories["figures"] / (
        f"functional_pathway_heatmaps_k{int(config['clusters'])}.png"
    )
    log_path = directories["logs"] / "functional_heatmaps.log"

    command = [
        config["rscript"], "--vanilla", "src/functional_heatmaps.R",
        str(expression_path.relative_to(PROJECT_ROOT)),
        str(predictions_path.relative_to(PROJECT_ROOT)),
        str(gene_sets),
        str(output_dir.relative_to(PROJECT_ROOT)),
        str(figure_path.relative_to(PROJECT_ROOT)),
        str(int(config["seed"])),
        str(int(settings.get("threads", 1))),
        str(config["cohort"]),
    ]
    start = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.run(
            command, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT
        )
    status = {
        "status": "success" if process.returncode == 0 else "failed",
        "return_code": int(process.returncode),
        "seconds": time.perf_counter() - start,
        "gene_sets": str(gene_sets),
        "expression_modality": settings.get("expression_modality", "mRNA"),
        "log": str(log_path),
    }
    if process.returncode:
        status["error"] = "Functional heatmap analysis failed; see the recorded R log"
    save_json(status_path, status)
    if process.returncode and settings.get("strict", False):
        raise RuntimeError(status["error"])
    return status


def run_standard_figures(cohort: str, config: dict, directories: dict[str, Path],
                         fusion_dir: Path) -> dict:
    """Render matplotlib/lifelines figures in a clean subprocess."""
    status_path = directories["results"] / "standard_figures_status.json"
    log_path = directories["logs"] / "standard_figures.log"
    command = [
        sys.executable, "-B", str(PROJECT_ROOT / "src" / "real_cohort_plot.py"),
        "--cohort", cohort,
        "--predictions", str(directories["results"] / "predictions.csv"),
        "--coordinates", str(fusion_dir / "dm_embedding.csv"),
        "--survival-table", str(directories["results"] / "survival_analysis_table.csv"),
        "--survival-summary", str(directories["results"] / "survival_summary.json"),
        "--figures-dir", str(directories["figures"]),
        "--time-unit", str(config["survival"]["time_unit"]),
    ]
    if cohort == "BRCA":
        command = [
            config["rscript"], "--vanilla", "src/brca_formal_plot.R", "--task", "core",
            "--results-dir", str(directories["results"].relative_to(PROJECT_ROOT)),
            "--figures-dir", str(directories["figures"].relative_to(PROJECT_ROOT)),
            "--coordinates", str((fusion_dir / "dm_embedding.csv").relative_to(PROJECT_ROOT)),
        ]
    start = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.run(
            command, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT
        )
    status = {
        "status": "success" if process.returncode == 0 else "failed",
        "return_code": int(process.returncode),
        "seconds": time.perf_counter() - start,
        "log": str(log_path),
        "outputs": [
            str(directories["figures"] / "unified_dm_embedding.png"),
            str(directories["figures"] / "unified_dm_embedding.pdf"),
            str(directories["figures"] / "kaplan_meier.png"),
            str(directories["figures"] / "kaplan_meier.pdf"),
        ],
    }
    if cohort == "BRCA":
        status["backend"] = "R"
        status["outputs"] = [str(directories["figures"] / name) for name in (
            "unified_dm_embedding.pdf", "kaplan_meier.pdf", "umap_integrated.pdf")]
    save_json(status_path, status)
    if process.returncode:
        raise RuntimeError(
            f"Standard figure subprocess failed with code {process.returncode}; "
            f"see {log_path}"
        )
    return status


def write_report(cohort: str, config: dict, audit: dict, mask: pd.DataFrame,
                 metrics: dict, reports_dir: Path):
    modality_counts = ", ".join(
        f"{name}={int(mask[name].sum())}" for name in config["modalities"]
    )
    survival = metrics["survival"]
    reference = metrics["reference_association"]
    limitation = audit["sample_id_strategy"]
    functional = metrics["functional_heatmaps"]
    text = f"""# {cohort} IMGF analysis report

## Analysis design

- Method: `affs -> code_integrao fusion -> per-modality DM -> ID-aligned DM merge -> K-means`.
- Missingness scenario: all three omics partially missing, overlap ratio {config['overlap_ratio']}.
- Feature filtering: top {config['top_variable_features']} variable features per modality, followed by the standardization inside `code_integrao_fusion.R`.
- Fusion: {config['iterations']} iterations, KNN={config['fusion_knn']}.
- Diffusion Map: {config['dm_components']} dimensions for each modality-specific fused graph.
- DM merge: similarity Procrustes alignment on shared patient IDs, followed by the mean for duplicate patients.
- Final graph: a second `affs` call on the merged patient-by-DM matrix, retained for network visualization only.
- Clustering input: the aligned and merged DM coordinate matrix, not the second `affs` graph.
- Clusters: K={config['clusters']}, fixed before this run.
- Random seed: {config['seed']}.

## Data audit

- Total patients: {len(mask)}.
- Common patients: {int(mask.all(axis=1).sum())}.
- Patients per modality: {modality_counts}.
- Sample ID handling: {limitation}.

## Main results

- Survival records analyzed: {survival['samples']}; events: {survival['events']}.
- Global log-rank p-value: {survival['global_logrank_p']:.6g}.
- Reference-class NMI: {reference['NMI']}.
- Reference-class ARI: {reference['ARI']}.
- Cluster/reference chi-square p-value: {reference['chi_square_p']}.
- Cramer's V: {reference['cramers_v']}.
- Functional pathway heatmaps: {functional['status']}.

The integration and clustering stages are the same refactored IMGF method used by the simulation pipeline. Clinical classes, survival outcomes, and full expression used for post-clustering pathway interpretation are joined only after the labels have been generated; they do not affect fusion, DM, the second affinity graph, or K-means clustering.
"""
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "analysis_report.md").write_text(text, encoding="utf-8")


def cluster_existing_dm(
    fusion_dir: Path, config: dict, diagnostics_output: Path | None = None
):
    """Recluster a saved unified DM embedding without recomputing fusion or DM."""
    from sklearn.cluster import KMeans

    required = [
        fusion_dir / "dm_embedding.csv",
        fusion_dir / "union_graph.csv.gz",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Downstream-only analysis requires existing upstream artifacts: "
            + ", ".join(missing)
        )

    coordinates = pd.read_csv(fusion_dir / "dm_embedding.csv", index_col=0)
    coordinates.index = coordinates.index.astype(str)
    if not coordinates.index.is_unique:
        raise ValueError("Saved unified DM embedding contains duplicate patient IDs")
    values = coordinates.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Saved unified DM embedding contains nonfinite values")

    cluster_number = int(config["clusters"])
    if np.unique(values, axis=0).shape[0] < cluster_number:
        raise ValueError("Saved unified DM embedding has fewer distinct points than clusters")
    start = time.perf_counter()
    fixed_path = config.get("fixed_predictions")
    if fixed_path:
        fixed = pd.read_csv(project_path(fixed_path), dtype={"sample_id": str}).set_index("sample_id")
        if not fixed.index.is_unique or set(fixed.index) != set(coordinates.index):
            raise ValueError("Fixed classification does not match the saved DM patient IDs")
        observed = pd.to_numeric(fixed.loc[coordinates.index, "cluster"], errors="raise").to_numpy()
        if not np.equal(observed, observed.astype(int)).all() or set(observed) != set(range(1, cluster_number+1)):
            raise ValueError("Fixed classification contains unexpected class IDs")
        labels = observed.astype(int) - 1
    else:
        labels = KMeans(
            n_clusters=cluster_number,
            random_state=int(config["seed"]),
            n_init=int(config["kmeans_n_init"]),
        ).fit_predict(coordinates)
    kmeans_seconds = time.perf_counter() - start
    if len(np.unique(labels)) != cluster_number:
        raise ValueError("Downstream-only clustering produced fewer populated clusters than requested")

    diagnostics_path = fusion_dir / "dm_diagnostics.json"
    if diagnostics_path.exists():
        diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
        diagnostics["clustering"] = {
            "method": "kmeans",
            "input": "dm_embedding.csv",
            "clusters": cluster_number,
            "second_affs_graph_use": "network visualization only",
            "upstream_artifacts_reused": True,
            "fixed_predictions_reused": bool(fixed_path),
        }
        save_json(diagnostics_output or diagnostics_path, diagnostics)
    return list(coordinates.index), labels, coordinates, kmeans_seconds


def run(config_path: str | Path, downstream_only: bool = False):
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    os.chdir(PROJECT_ROOT)
    cohort_root = config_path.parent.parent
    directories = {name: cohort_root / name for name in
                   ["data", "results", "figures", "logs", "reports", "tmp", "cache"]}
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    os.environ.update({
        "TMP": str(directories["tmp"]),
        "TEMP": str(directories["tmp"]),
        "TMPDIR": str(directories["tmp"]),
        "MPLCONFIGDIR": str(directories["cache"] / "matplotlib"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": str(config.get("threads", 2)),
        "MKL_NUM_THREADS": str(config.get("threads", 2)),
    })
    cohort = config["cohort"]
    start = time.perf_counter()
    print(f"[{cohort}] Loading source data", flush=True)
    if cohort == "BRCA":
        omics, clinical, reference, source_info = load_brca(config)
    elif cohort == "CRC":
        omics, clinical, reference, source_info = load_crc(config)
    else:
        raise ValueError(f"Unsupported cohort: {cohort}")

    audit = validate_inputs(omics, clinical, reference, config["modalities"])
    audit.update(source_info)
    audit["source_files"] = [str(path) for path in source_info["source_files"]]
    audit["source_hashes"] = {str(path): sha256(path) for path in source_info["source_files"]}
    audit["sample_id_strategy"] = source_info["sample_id_strategy"]
    audit["reference_class_counts"] = {
        str(key): int(value) for key, value in reference.value_counts(dropna=False).items()
    }
    clinical.to_csv(directories["data"] / "clinical.csv")
    reference.to_csv(directories["data"] / "reference_classes.csv")

    formal_fusion_dir = directories["results"] / "imgf"
    formal_fusion_dir.mkdir(parents=True, exist_ok=True)
    fusion_dir = formal_fusion_dir
    if downstream_only:
        upstream = config.get("downstream_upstream")
        if upstream:
            fusion_dir = project_path(upstream["imgf_dir"]).resolve()
            missingness_path = project_path(upstream["missingness"]).resolve()
            config = dict(config)
            config["overlap_ratio"] = float(upstream["overlap_ratio"])
            audit["reused_upstream"] = {
                "imgf_dir": str(fusion_dir),
                "missingness": str(missingness_path),
                "overlap_ratio": float(upstream["overlap_ratio"]),
            }
        else:
            missingness_path = directories["data"] / "missingness.csv"
        if not missingness_path.exists():
            raise FileNotFoundError(
                f"Downstream-only analysis requires {missingness_path}"
            )
        mask = pd.read_csv(missingness_path, index_col=0)
        mask.index = mask.index.astype(str)
        if set(mask.columns) != set(config["modalities"]):
            raise ValueError("Saved missingness table does not match configured modalities")
        mask = mask.loc[:, config["modalities"]].astype(bool)
        audit["missingness"] = {
            "scenario": "all_missing",
            "overlap_ratio": float(config["overlap_ratio"]),
            "union_samples": len(mask),
            "common_samples": int(mask.all(axis=1).sum()),
            "view_samples": {
                name: int(mask[name].sum()) for name in config["modalities"]
            },
        }
        audit["upstream_artifacts_reused"] = True
        save_json(directories["reports"] / "data_audit.json", audit)
        print(
            f"[{cohort}] Reusing saved fusion and DM; "
            + (f"using fixed K={config['clusters']} classification" if config.get("fixed_predictions")
               else f"running K-means with K={config['clusters']}"),
            flush=True,
        )
        ids, labels, coordinates, kmeans_seconds = cluster_existing_dm(
            fusion_dir, config,
            diagnostics_output=directories["results"] / "clustering_diagnostics.json",
        )
        fusion_timing = {
            "mode": "reused_existing_fusion_dm_and_second_affs",
            "kmeans_seconds": kmeans_seconds,
        }
    else:
        print(f"[{cohort}] Selecting variable features", flush=True)
        selected = select_variable_features(
            omics, config["modalities"], int(config["top_variable_features"]),
            directories["data"] / "processed",
        )
        views, mask = split_all_missing(
            selected, config["modalities"], float(config["overlap_ratio"]), int(config["seed"])
        )
        audit["missingness"] = {
            "scenario": "all_missing",
            "overlap_ratio": float(config["overlap_ratio"]),
            "union_samples": len(mask),
            "common_samples": int(mask.all(axis=1).sum()),
            "view_samples": {name: int(mask[name].sum()) for name in config["modalities"]},
        }
        save_json(directories["reports"] / "data_audit.json", audit)
        mask.to_csv(directories["data"] / "missingness.csv")

        input_dir = directories["results"] / "input"
        input_dir.mkdir(parents=True, exist_ok=True)
        for number, view in enumerate(views, 1):
            view.to_csv(input_dir / f"view{number}.tsv", sep="\t")

        fusion_config = {
            "rscript": config["rscript"],
            "iterations": int(config["iterations"]),
            "fusion_knn": int(config["fusion_knn"]),
            "dm_components": int(config["dm_components"]),
            "seed": int(config["seed"]),
            "kmeans_n_init": int(config["kmeans_n_init"]),
            "output_profile": "detailed",
        }
        print(f"[{cohort}] Running code_integrao fusion", flush=True)
        r_input_dir = input_dir.relative_to(PROJECT_ROOT)
        r_fusion_dir = fusion_dir.relative_to(PROJECT_ROOT)
        graphs, fusion_timing = run_r_fusion(r_input_dir, r_fusion_dir, fusion_config)

        print(f"[{cohort}] Running per-modality DM, K-means, and second-affs export", flush=True)
        ids, labels, downstream_timing = dm_predict(
            graphs,
            fusion_dir,
            fusion_config,
            n_clusters=int(config["clusters"]),
            modality_names=config["modalities"],
        )
        fusion_timing.update(downstream_timing)
        coordinates = pd.read_csv(fusion_dir / "dm_embedding.csv", index_col=0)
        coordinates.index = coordinates.index.astype(str)
        coordinates = coordinates.loc[ids]

    predictions = pd.DataFrame({
        "sample_id": ids,
        "cluster": labels.astype(int) + 1,
    })
    if config.get("fixed_predictions"):
        expected = pd.read_csv(project_path(config["fixed_predictions"]), dtype={"sample_id": str})
        observed = predictions.set_index("sample_id")["cluster"].sort_index()
        fixed = expected.set_index("sample_id")["cluster"].sort_index()
        if not observed.equals(fixed):
            raise ValueError("New clustering differs from the chosen formal labels; use --stage recluster to reuse them")
    predictions_path = directories["results"] / "predictions.csv"
    predictions.to_csv(predictions_path, index=False)
    coordinates = coordinates.loc[predictions["sample_id"]]

    reference_metrics = analyze_reference(predictions, reference, directories["results"])
    survival_table, survival_metrics, _ = analyze_survival(
        predictions, clinical, reference, config, directories["results"]
    )
    functional_settings = config.get("functional_heatmaps", {})
    expression_modality = functional_settings.get("expression_modality", "mRNA")
    if expression_modality not in omics:
        raise ValueError(
            f"Functional heatmap modality is not available: {expression_modality}"
        )
    functional_status = run_functional_heatmaps(
        omics[expression_modality], predictions_path, config, directories
    )
    from sklearn.metrics import silhouette_score
    silhouette = float(silhouette_score(coordinates, labels))
    metrics = {
        "cohort": cohort,
        "method": "refactored_imgf_per_modality_dm_kmeans_second_affs_visualization",
        "clusters": int(config["clusters"]),
        "dm_components": int(config["dm_components"]),
        "cluster_sizes": {str(key): int(value) for key, value in
                          predictions["cluster"].value_counts().sort_index().items()},
        "unified_dm_silhouette": silhouette,
        "reference_association": reference_metrics,
        "survival": survival_metrics,
        "functional_heatmaps": functional_status,
        "fusion_timing": fusion_timing,
        "total_seconds": time.perf_counter() - start,
    }
    save_json(directories["results"] / "metrics.json", metrics)
    pd.DataFrame([{
        "cohort": cohort,
        "K": config["clusters"],
        "silhouette": silhouette,
        "NMI_reference": reference_metrics["NMI"],
        "ARI_reference": reference_metrics["ARI"],
        "cramers_v": reference_metrics["cramers_v"],
        "global_logrank_p": survival_metrics["global_logrank_p"],
        "samples": survival_metrics["samples"],
        "events": survival_metrics["events"],
    }]).to_csv(directories["results"] / "summary_metrics.csv", index=False)

    import gc
    del omics
    if not downstream_only:
        del selected, views, graphs
    gc.collect()
    standard_figures = run_standard_figures(cohort, config, directories, fusion_dir)
    metrics["standard_figures"] = standard_figures
    save_json(directories["results"] / "metrics.json", metrics)
    metrics["total_seconds"] = time.perf_counter() - start
    save_json(directories["results"] / "metrics.json", metrics)
    write_report(cohort, config, audit, mask, metrics, directories["reports"])
    save_json(directories["reports"] / "effective_config.json", config)
    from sync_real_cohort_pdfs import sync_cohort_pdfs
    sync_result = sync_cohort_pdfs(cohort, strict=False)
    print(
        f"[{cohort}] PDF delivery synchronized: "
        f"{len(sync_result['copied'])} copied, "
        f"{len(sync_result['missing'])} missing",
        flush=True,
    )
    print(f"[{cohort}] Completed in {metrics['total_seconds']:.1f} seconds", flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--downstream-only",
        action="store_true",
        help="Reuse saved fusion/DM artifacts and rerun clustering and downstream analyses.",
    )
    args = parser.parse_args()
    config_path = args.config.resolve()
    reports_dir = config_path.parent.parent / "reports"
    try:
        metrics = run(config_path, downstream_only=args.downstream_only)
    except Exception as error:
        save_json(reports_dir / "status.json", {
            "status": "failed",
            "error_type": type(error).__name__,
            "error": str(error),
        })
        raise
    save_json(reports_dir / "status.json", {
        "status": "success",
        "method": metrics["method"],
        "cohort": metrics["cohort"],
        "total_seconds": metrics["total_seconds"],
    })


if __name__ == "__main__":
    main()
