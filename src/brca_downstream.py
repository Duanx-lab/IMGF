"""Run PAM50, mutation, classifier and METABRIC analyses."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import argparse
import json
import os
import re
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd

from figure_style import cluster_color, cluster_color_map


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAM50_LEVELS = ["Basal", "Her2", "LumA", "LumB", "Normal"]


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def save_json(path: str | Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def _save_png_and_pdf(fig, output: str | Path) -> None:
    """Save one downstream plot in both raster and vector formats."""
    output = Path(output)
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(output.with_suffix(".pdf"), format="pdf",
                bbox_inches="tight", facecolor="white")


def normalize_tcga_sample_id(value: object) -> str:
    """Map a TCGA aliquot/barcode or an existing short ID to the cohort ID."""
    text = str(value).strip()
    match = re.match(r"^TCGA-[^-]+-([^-]+)", text, flags=re.IGNORECASE)
    return match.group(1).upper() if match else text


def load_config(path: str | Path) -> dict:
    config = json.loads(resolve_path(path).read_text(encoding="utf-8"))
    if config.get("cohort") != "BRCA":
        raise ValueError("This downstream workflow is specific to BRCA")
    return config


def make_directories(config: dict) -> dict[str, Path]:
    output = config["output"]
    directories = {
        "results": resolve_path(output["results_dir"]),
        "figures": resolve_path(output["figures_dir"]),
        "logs": resolve_path(output["logs_dir"]),
        "reports": resolve_path(output["reports_dir"]),
    }
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    return directories


def run_plot_subprocess(task: str, directories: dict[str, Path]) -> None:
    """Render figures in a clean process to avoid Windows native-library crashes."""
    log_path = directories["logs"] / f"downstream_plot_{task}.log"
    command = [
        "D:/Mysoftware/R/R-4.3.1/bin/Rscript.exe", "--vanilla", "src/brca_formal_plot.R",
        "--task", task,
        "--results-dir", str(directories["results"].relative_to(PROJECT_ROOT)),
        "--figures-dir", str(directories["figures"].relative_to(PROJECT_ROOT)),
        "--qa-dir", str((directories["reports"] / "figure_QA").relative_to(PROJECT_ROOT)),
    ]
    environment = os.environ.copy()
    environment.update({
        "MPLCONFIGDIR": str(PROJECT_ROOT / "BRCA" / "cache" / "matplotlib"),
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    })
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.run(
            command, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT,
            env=environment,
        )
    if process.returncode:
        raise RuntimeError(
            f"{task} figure subprocess failed with code {process.returncode}; see {log_path}"
        )


def load_current_labels(config: dict) -> pd.DataFrame:
    predictions = pd.read_csv(resolve_path(config["inputs"]["predictions"]))
    required = {"sample_id", "cluster"}
    if not required.issubset(predictions.columns):
        raise ValueError(f"Predictions must contain {sorted(required)}")
    predictions = predictions.loc[:, ["sample_id", "cluster"]].copy()
    predictions["sample_id"] = predictions["sample_id"].map(normalize_tcga_sample_id)
    predictions["cluster"] = pd.to_numeric(predictions["cluster"], errors="raise").astype(int)
    if predictions["sample_id"].duplicated().any():
        raise ValueError("Current BRCA predictions contain duplicate patient IDs")
    expected = int(config["expected_clusters"])
    observed = sorted(predictions["cluster"].unique())
    if len(observed) != expected:
        raise ValueError(
            f"Expected {expected} current BRCA clusters, but found labels {observed}"
        )
    return predictions.sort_values("sample_id").reset_index(drop=True)


def load_brca_rdata(config: dict) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    import pyreadr

    settings = config["inputs"]["brca_rdata"]
    objects = pyreadr.read_r(resolve_path(settings["file"]))
    omics = {}
    for modality, object_name in settings["omics_objects"].items():
        if object_name not in objects:
            raise KeyError(f"Object {object_name!r} is absent from the BRCA RData")
        frame = objects[object_name].copy()
        frame.index = frame.index.map(normalize_tcga_sample_id)
        frame.columns = frame.columns.astype(str)
        if not frame.index.is_unique or not frame.columns.is_unique:
            raise ValueError(f"{modality} contains duplicate sample or feature IDs")
        omics[modality] = frame
    clinical_name = settings["clinical_object"]
    clinical = objects[clinical_name].copy()
    clinical.index = clinical.index.map(normalize_tcga_sample_id)
    clinical.index.name = "sample_id"
    return omics, clinical


def _formal_pam50_table(config: dict) -> pd.DataFrame:
    settings = config["pam50"]
    clinical = pd.read_csv(resolve_path(settings["clinical_file"]))
    source_column = settings["source_column"]
    if settings.get("source_value") is not None:
        clinical = clinical[
            clinical[source_column].astype(str).str.casefold()
            == str(settings["source_value"]).casefold()
        ].copy()
    required = {settings["sample_column"], settings["label_column"]}
    if not required.issubset(clinical.columns):
        raise ValueError(f"PAM50 clinical file must contain {sorted(required)}")
    clinical["sample_id"] = clinical[settings["sample_column"]].map(
        normalize_tcga_sample_id
    )
    clinical["pam50"] = clinical[settings["label_column"]].astype("string")
    clinical.loc[~clinical["pam50"].isin(PAM50_LEVELS), "pam50"] = pd.NA
    conflicts = clinical.dropna(subset=["pam50"]).groupby("sample_id")["pam50"].nunique()
    if (conflicts > 1).any():
        bad = conflicts[conflicts > 1].index.tolist()[:5]
        raise ValueError(f"Conflicting PAM50 labels for patient IDs: {bad}")
    return clinical.drop_duplicates("sample_id", keep="first")


def _association_metrics(table: pd.DataFrame, first: str, second: str) -> dict:
    from scipy.stats import chi2_contingency
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    valid = table.dropna(subset=[first, second])
    contingency = pd.crosstab(valid[first], valid[second])
    if contingency.shape[0] < 2 or contingency.shape[1] < 2:
        return {
            "samples": int(len(valid)), "NMI": None, "ARI": None,
            "chi_square_p": None, "cramers_v": None,
        }
    chi_square, p_value, _, _ = chi2_contingency(contingency)
    denominator = len(valid) * min(contingency.shape[0] - 1, contingency.shape[1] - 1)
    return {
        "samples": int(len(valid)),
        "NMI": float(normalized_mutual_info_score(valid[first], valid[second])),
        "ARI": float(adjusted_rand_score(valid[first], valid[second])),
        "chi_square_p": float(p_value),
        "cramers_v": float(np.sqrt(chi_square / denominator)),
    }


def _plot_contingency(contingency: pd.DataFrame, output: Path,
                      title: str = "BRCA IMGF clusters versus formal PAM50 labels") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.0, 4.8), layout="constrained")
    values = contingency.to_numpy(dtype=float)
    image = ax.imshow(values, cmap="Blues", aspect="auto")
    threshold = values.max(initial=0) * 0.55
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            value = int(values[row, column])
            ax.text(
                column, row, str(value), ha="center", va="center",
                color="white" if value > threshold else "black", fontsize=9,
            )
    ax.set_xticks(range(len(contingency.columns)), contingency.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(contingency.index)), [f"Cluster {x}" for x in contingency.index])
    ax.set_xlabel("PAM50 subtype")
    ax.set_ylabel("Current BRCA IMGF cluster")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, label="Patients", shrink=0.82)
    _save_png_and_pdf(fig, output)
    plt.close(fig)


def _plot_sankey(contingency: pd.DataFrame, output: Path) -> None:
    """Draw a dependency-free alluvial representation of the contingency table."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    values = contingency.to_numpy(dtype=float)
    total = values.sum()
    if total <= 0:
        raise ValueError("Cannot draw a Sankey plot from an empty contingency table")
    gap = 0.018
    left_totals = values.sum(axis=1) / total
    right_totals = values.sum(axis=0) / total

    def blocks(totals: np.ndarray) -> list[tuple[float, float]]:
        usable = 1.0 - gap * max(len(totals) - 1, 0)
        scaled = totals / totals.sum() * usable
        answer, cursor = [], 0.0
        for height in scaled:
            answer.append((cursor, cursor + height))
            cursor += height + gap
        return answer

    left_blocks, right_blocks = blocks(left_totals), blocks(right_totals)
    left_cursor = [start for start, _ in left_blocks]
    right_cursor = [start for start, _ in right_blocks]
    cluster_colors = [cluster_color("BRCA", value) for value in contingency.index]
    pam_colors = plt.get_cmap("Set2")(np.linspace(0, 1, len(right_blocks)))
    fig, ax = plt.subplots(figsize=(10.5, 6.5), layout="constrained")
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
        ax.text(0.11, (start + end) / 2, f"Cluster {contingency.index[row]}", ha="right", va="center")
    for column, (start, end) in enumerate(right_blocks):
        ax.add_patch(Rectangle((0.82, start), 0.06, end - start, color=pam_colors[column]))
        ax.text(0.89, (start + end) / 2, str(contingency.columns[column]), ha="left", va="center")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 1.02)
    ax.axis("off")
    ax.set_title("Patient flow from current BRCA IMGF clusters to PAM50 subtypes", pad=12)
    _save_png_and_pdf(fig, output)
    plt.close(fig)


def run_pam50(config: dict, directories: dict[str, Path]) -> dict:
    predictions = load_current_labels(config)
    pam50 = _formal_pam50_table(config)
    joined = predictions.merge(pam50[["sample_id", "pam50"]], on="sample_id", how="left")
    output_dir = directories["results"] / "pam50"
    figure_dir = directories["figures"] / "pam50"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    joined.to_csv(output_dir / "pam50_assignments.csv", index=False)
    joined.loc[joined["pam50"].isna(), ["sample_id", "cluster"]].to_csv(
        output_dir / "unmatched_patients.csv", index=False
    )
    valid = joined.dropna(subset=["pam50"]).copy()
    valid["pam50"] = pd.Categorical(valid["pam50"], PAM50_LEVELS, ordered=True)
    contingency = pd.crosstab(valid["cluster"], valid["pam50"], dropna=False)
    contingency = contingency.reindex(columns=PAM50_LEVELS, fill_value=0)
    contingency.to_csv(output_dir / "cluster_pam50_contingency.csv")
    metrics = _association_metrics(valid, "cluster", "pam50")
    metrics["unmatched_patients"] = int(joined["pam50"].isna().sum())
    save_json(output_dir / "pam50_association.json", metrics)
    run_plot_subprocess("pam50", directories)
    return {"status": "success", **metrics}


def _load_mutations(config: dict) -> pd.DataFrame:
    settings = config["mutation"]
    path = resolve_path(settings["file"])
    if not path.is_file():
        raise FileNotFoundError(
            f"Somatic mutation input is absent: {path}. Use the supplied template."
        )
    separator = "\t" if path.name.lower().endswith((".maf", ".maf.gz", ".tsv", ".tsv.gz")) else ","
    frame = pd.read_csv(path, sep=separator, low_memory=False)
    aliases = settings["columns"]
    required = {aliases["sample"], aliases["gene"]}
    if not required.issubset(frame.columns):
        raise ValueError(f"Mutation file must contain {sorted(required)}")
    variant_column = aliases.get("variant_class")
    output = pd.DataFrame({
        "sample_id": frame[aliases["sample"]].map(normalize_tcga_sample_id),
        "gene": frame[aliases["gene"]].astype(str),
        "variant_class": (
            frame[variant_column].fillna("Mutation").astype(str)
            if variant_column in frame.columns else "Mutation"
        ),
    })
    return output.dropna(subset=["sample_id", "gene"]).drop_duplicates()


def _plot_oncoprint(matrix: pd.DataFrame, annotations: pd.DataFrame, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.patches import Patch, Rectangle

    mutation_classes = sorted({
        item for value in matrix.to_numpy().ravel() if isinstance(value, str) and value
        for item in value.split(";")
    })
    palette = plt.get_cmap("tab10")
    mutation_colors = {
        name: palette(index % 10) for index, name in enumerate(mutation_classes)
    }
    cluster_levels = sorted(annotations["cluster"].dropna().unique())
    cluster_colors = cluster_color_map("BRCA", cluster_levels)
    pam_palette = plt.get_cmap("Set2")
    pam_colors = {value: pam_palette(index / max(len(PAM50_LEVELS) - 1, 1))
                  for index, value in enumerate(PAM50_LEVELS)}
    stages = sorted(annotations["pstage"].dropna().astype(str).unique())
    stage_palette = plt.get_cmap("Pastel1")
    stage_colors = {value: stage_palette(index / max(len(stages) - 1, 1))
                    for index, value in enumerate(stages)}
    ages = pd.to_numeric(annotations["age"], errors="coerce")
    age_norm = Normalize(vmin=float(ages.min()), vmax=float(ages.max()))
    age_cmap = plt.get_cmap("viridis")

    rows = list(matrix.index) + ["IMGF cluster", "PAM50", "Pathological stage", "Age"]
    n_samples, n_rows = len(matrix.columns), len(rows)
    fig, ax = plt.subplots(figsize=(max(12, n_samples / 32), 6.2), layout="constrained")
    for column, sample_id in enumerate(matrix.columns):
        for row, gene in enumerate(matrix.index):
            value = matrix.at[gene, sample_id]
            ax.add_patch(Rectangle((column, row), 1, 1, facecolor="#f3f3f3", edgecolor="white", linewidth=0.1))
            if isinstance(value, str) and value:
                variants = value.split(";")
                for part, variant in enumerate(variants):
                    ax.add_patch(Rectangle(
                        (column, row + part / len(variants)), 1, 1 / len(variants),
                        facecolor=mutation_colors[variant], edgecolor="none",
                    ))
        base = len(matrix.index)
        values_and_colors = [
            (annotations.at[sample_id, "cluster"], cluster_colors),
            (annotations.at[sample_id, "pam50"], pam_colors),
            (str(annotations.at[sample_id, "pstage"]), stage_colors),
        ]
        for offset, (value, colors) in enumerate(values_and_colors):
            color = colors.get(value, "#dddddd")
            ax.add_patch(Rectangle((column, base + offset), 1, 1, facecolor=color, edgecolor="white", linewidth=0.1))
        age = pd.to_numeric(pd.Series([annotations.at[sample_id, "age"]]), errors="coerce").iloc[0]
        age_color = age_cmap(age_norm(age)) if np.isfinite(age) else "#dddddd"
        ax.add_patch(Rectangle((column, base + 3), 1, 1, facecolor=age_color, edgecolor="white", linewidth=0.1))
    ax.set_xlim(0, n_samples)
    ax.set_ylim(n_rows, 0)
    ax.set_yticks(np.arange(n_rows) + 0.5, rows)
    ax.set_xticks([])
    ax.set_title(
        f"BRCA somatic mutation OncoPrint ordered by current IMGF "
        f"K={len(cluster_levels)} clusters"
    )
    handles = [Patch(color=color, label=name) for name, color in mutation_colors.items()]
    handles += [Patch(color=color, label=f"Cluster {name}") for name, color in cluster_colors.items()]
    if handles:
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=7)
    _save_png_and_pdf(fig, output)
    plt.close(fig)


def run_mutation(config: dict, directories: dict[str, Path]) -> dict:
    settings = config["mutation"]
    output_dir = directories["results"] / "mutation"
    figure_dir = directories["figures"] / "mutation"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    try:
        mutations = _load_mutations(config)
    except FileNotFoundError as error:
        status = {"status": "skipped", "reason": str(error)}
        save_json(output_dir / "status.json", status)
        if settings.get("strict", False):
            raise
        return status

    predictions = load_current_labels(config)
    pam50 = _formal_pam50_table(config)[["sample_id", "pam50"]]
    _, clinical = load_brca_rdata(config)
    clinical_columns = [column for column in ["pstage", "age"] if column in clinical.columns]
    annotations = predictions.merge(pam50, on="sample_id", how="left").set_index("sample_id")
    annotations = annotations.join(clinical[clinical_columns], how="left")
    for required in ["pstage", "age"]:
        if required not in annotations:
            annotations[required] = pd.NA
    genes = list(settings["genes"])
    mutations = mutations[
        mutations["sample_id"].isin(annotations.index) & mutations["gene"].isin(genes)
    ].copy()
    if mutations.empty:
        raise ValueError(
            "No configured mutation gene can be matched to the current BRCA patient IDs"
        )
    grouped = mutations.groupby(["gene", "sample_id"])["variant_class"].agg(
        lambda values: ";".join(sorted(set(values)))
    )
    matrix = grouped.unstack(fill_value="").reindex(index=genes, fill_value="")
    matrix = matrix.reindex(columns=annotations.index, fill_value="")
    burdens = (matrix != "").sum(axis=0)
    ordering = pd.DataFrame({
        "cluster": annotations["cluster"],
        "pam50": pd.Categorical(annotations["pam50"], PAM50_LEVELS, ordered=True),
        "burden": burdens,
    }).sort_values(["cluster", "pam50", "burden"], ascending=[True, True, False]).index
    matrix = matrix.loc[:, ordering]
    annotations = annotations.loc[ordering]
    matrix.to_csv(output_dir / "oncoprint_matrix.csv")
    annotations.to_csv(output_dir / "oncoprint_annotations.csv")
    frequencies = (matrix != "").sum(axis=1).rename("mutated_patients").to_frame()
    frequencies["frequency"] = frequencies["mutated_patients"] / len(matrix.columns)
    frequencies.to_csv(output_dir / "mutation_frequencies.csv")
    run_plot_subprocess("mutation", directories)
    status = {
        "status": "success", "patients": int(len(matrix.columns)),
        "mutation_records": int(len(mutations)), "genes": genes,
    }
    save_json(output_dir / "status.json", status)
    return status


def select_top_variable_features(frame: pd.DataFrame, number: int) -> pd.DataFrame:
    values = frame.apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("Omics matrix contains nonfinite values")
    variances = values.var(axis=0)
    valid = variances[np.isfinite(variances) & (variances > 0)]
    if valid.empty:
        raise ValueError("No variable features remain")
    selected = valid.sort_values(ascending=False, kind="mergesort").head(number).index
    return values.loc[:, selected]


@dataclass
class DiffusionModel:
    feature_names: list[str]
    mean: np.ndarray
    scale: np.ndarray
    training_standardized: np.ndarray
    eigenvectors: np.ndarray
    eigenvalues: np.ndarray
    bandwidth_squared: float


def fit_diffusion_map(frame: pd.DataFrame, components: int = 2) -> tuple[pd.DataFrame, DiffusionModel]:
    """Fit a Gaussian-kernel diffusion map and retain a Nyström model."""
    from scipy.spatial.distance import pdist, squareform

    values = frame.to_numpy(dtype=float)
    mean = values.mean(axis=0)
    scale = values.std(axis=0, ddof=1)
    if np.any(~np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError("Diffusion Map input contains constant or invalid features")
    standardized = (values - mean) / scale
    squared_distance = squareform(pdist(standardized, metric="sqeuclidean"))
    positive = squared_distance[np.triu_indices_from(squared_distance, k=1)]
    positive = positive[np.isfinite(positive) & (positive > 0)]
    if positive.size == 0:
        raise ValueError("Diffusion Map cannot estimate a positive kernel bandwidth")
    bandwidth_squared = float(np.median(positive))
    kernel = np.exp(-squared_distance / (2.0 * bandwidth_squared))
    degree = kernel.sum(axis=1)
    if np.any(degree <= 0):
        raise ValueError("Diffusion Map kernel contains an empty row")
    symmetric = kernel / np.sqrt(np.outer(degree, degree))
    eigenvalues, eigenvectors_symmetric = np.linalg.eigh(symmetric)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors_symmetric = eigenvectors_symmetric[:, order]
    if len(eigenvalues) <= components:
        raise ValueError("Too few nontrivial diffusion components")
    retained_values = eigenvalues[1:components + 1]
    markov_eigenvectors = (
        eigenvectors_symmetric[:, 1:components + 1] / np.sqrt(degree[:, None])
    )
    coordinates = markov_eigenvectors * retained_values[None, :]
    if not np.isfinite(coordinates).all():
        raise ValueError("Nonfinite Diffusion Map coordinates")
    columns = [f"DC{index}" for index in range(1, components + 1)]
    embedding = pd.DataFrame(coordinates, index=frame.index, columns=columns)
    model = DiffusionModel(
        feature_names=list(frame.columns), mean=mean, scale=scale,
        training_standardized=standardized, eigenvectors=markov_eigenvectors,
        eigenvalues=retained_values, bandwidth_squared=bandwidth_squared,
    )
    return embedding, model


def nystrom_project(frame: pd.DataFrame, model: DiffusionModel,
                    standardization: str = "training") -> pd.DataFrame:
    from scipy.spatial.distance import cdist

    missing = set(model.feature_names) - set(frame.columns)
    if missing:
        raise ValueError(f"External data are missing {len(missing)} required mRNA features")
    values = frame.loc[:, model.feature_names].to_numpy(dtype=float)
    if standardization == "training":
        standardized = (values - model.mean) / model.scale
    elif standardization == "cohort_zscore":
        external_mean = values.mean(axis=0)
        external_scale = values.std(axis=0, ddof=1)
        if np.any(~np.isfinite(external_scale)) or np.any(external_scale <= 0):
            raise ValueError("External cohort contains constant or invalid selected features")
        standardized = (values - external_mean) / external_scale
    else:
        raise ValueError(f"Unknown external standardization: {standardization}")
    squared_distance = cdist(
        standardized, model.training_standardized, metric="sqeuclidean"
    )
    cross_kernel = np.exp(-squared_distance / (2.0 * model.bandwidth_squared))
    row_sum = cross_kernel.sum(axis=1)
    if np.any(row_sum <= 0):
        raise ValueError("Nyström cross-kernel contains an empty row")
    transition = cross_kernel / row_sum[:, None]

    coordinates = transition @ model.eigenvectors
    return pd.DataFrame(
        coordinates, index=frame.index,
        columns=[f"DC{index}" for index in range(1, coordinates.shape[1] + 1)],
    )


def _r_xgboost_predict(x_train: np.ndarray, y_train: np.ndarray,
                       x_test: np.ndarray, seed: int, settings: dict,
                       work_dir: Path) -> np.ndarray:
    import shutil

    work_dir.mkdir(parents=True, exist_ok=True)
    train_path = work_dir / "train.csv"
    test_path = work_dir / "test.csv"
    prediction_path = work_dir / "predictions.csv"
    train = pd.DataFrame(x_train)
    train["label"] = y_train
    train.to_csv(train_path, index=False)
    pd.DataFrame(x_test).to_csv(test_path, index=False)
    command = [
        settings["rscript"], "--vanilla", str(PROJECT_ROOT / "src" / "xgboost_classifier.R"),
        str(train_path), str(test_path), str(prediction_path), str(seed),
        str(int(settings["xgb_rounds"])),
    ]
    process = subprocess.run(
        command, cwd=PROJECT_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    )
    if process.returncode:
        raise RuntimeError(f"R xgboost failed: {(process.stdout or '').strip()}")
    predicted = pd.read_csv(prediction_path)["prediction"].to_numpy()
    shutil.rmtree(work_dir, ignore_errors=True)
    return predicted


def _classifier_predict(name: str, x_train: np.ndarray, y_train: np.ndarray,
                        x_test: np.ndarray, seed: int, settings: dict,
                        work_dir: Path) -> np.ndarray:
    if name == "RF":
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(
            n_estimators=int(settings["rf_trees"]), random_state=seed, n_jobs=1
        )
    elif name == "SVM":
        from sklearn.svm import SVC
        model = SVC(kernel="rbf", C=1.0, gamma="scale")
    elif name == "XGBoost":
        from sklearn.preprocessing import LabelEncoder
        try:
            from xgboost import XGBClassifier
        except ImportError:
            return _r_xgboost_predict(
                x_train, y_train, x_test, seed, settings, work_dir
            )
        encoder = LabelEncoder().fit(y_train)
        model = XGBClassifier(
            objective="multi:softmax", num_class=len(encoder.classes_),
            n_estimators=int(settings["xgb_rounds"]), max_depth=4,
            learning_rate=0.1, subsample=0.8, colsample_bytree=1.0,
            random_state=seed, n_jobs=1, eval_metric="mlogloss",
        )
        model.fit(x_train, encoder.transform(y_train))
        return encoder.inverse_transform(model.predict(x_test).astype(int))
    elif name == "MLP":
        from sklearn.neural_network import MLPClassifier
        model = MLPClassifier(
            hidden_layer_sizes=(int(settings["mlp_hidden"]),),
            alpha=0.01, max_iter=int(settings["mlp_max_iter"]), random_state=seed,
        )
    elif name == "KNN":
        from sklearn.neighbors import KNeighborsClassifier
        model = KNeighborsClassifier(n_neighbors=int(settings["knn_neighbors"]))
    else:
        raise ValueError(f"Unknown classifier: {name}")
    model.fit(x_train, y_train)
    return model.predict(x_test)


def _plot_classifier_metrics(metrics: pd.DataFrame, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    classifiers = list(dict.fromkeys(metrics["classifier"]))
    combinations_order = list(dict.fromkeys(metrics["combination"]))
    measures = [
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro-F1"),
        ("weighted_f1", "Weighted-F1"),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(12, 13), layout="constrained")
    width = 0.8 / len(combinations_order)
    colors = plt.get_cmap("tab10")(np.linspace(0, 0.8, len(combinations_order)))
    x = np.arange(len(classifiers))
    for ax, (column, label) in zip(axes, measures):
        for index, combination in enumerate(combinations_order):
            subset = metrics.pivot(index="classifier", columns="combination", values=column)
            values = [
                subset.at[classifier, combination]
                if classifier in subset.index and combination in subset.columns else np.nan
                for classifier in classifiers
            ]
            ax.bar(x - 0.4 + width / 2 + index * width, values, width,
                   label=combination, color=colors[index])
        ax.set_xticks(x, classifiers)
        ax.set_ylim(0, 1)
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_title("BRCA current IMGF labels: classifier comparison")
    axes[0].legend(frameon=False, ncol=4, fontsize=8)
    _save_png_and_pdf(fig, output)
    plt.close(fig)


def prepare_classifier_embeddings(config: dict, output_dir: Path) -> tuple[dict[str, pd.DataFrame], pd.Series]:
    settings = config["classifiers"]
    predictions = load_current_labels(config).set_index("sample_id")
    omics, _ = load_brca_rdata(config)
    embeddings: dict[str, pd.DataFrame] = {}
    selected_rows = []
    for modality in config["modalities"]:
        frame = omics[modality].loc[predictions.index]
        selected = select_top_variable_features(frame, int(settings["top_variable_features"]))
        embedding, _ = fit_diffusion_map(selected, int(settings["dm_components"]))
        embedding.columns = [f"{modality}_DC{index}" for index in range(1, embedding.shape[1] + 1)]
        embeddings[modality] = embedding
        embedding.to_csv(output_dir / f"{modality}_dm_features.csv")
        selected_rows.extend({"modality": modality, "feature": feature}
                             for feature in selected.columns)
    pd.DataFrame(selected_rows).to_csv(output_dir / "selected_features.csv", index=False)
    return embeddings, predictions["cluster"]


def run_classifiers(config: dict, directories: dict[str, Path]) -> dict:
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    settings = config["classifiers"]
    output_dir = directories["results"] / "classifiers"
    figure_dir = directories["figures"] / "classifiers"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    embeddings, labels = prepare_classifier_embeddings(config, output_dir)
    sample_ids = labels.index.to_numpy()
    train_ids, test_ids = train_test_split(
        sample_ids, train_size=int(settings["train_samples"]),
        random_state=int(config["seed"]), stratify=labels.loc[sample_ids].to_numpy(),
    )
    pd.DataFrame({
        "sample_id": np.concatenate([train_ids, test_ids]),
        "split": ["train"] * len(train_ids) + ["test"] * len(test_ids),
    }).to_csv(output_dir / "train_test_split.csv", index=False)

    modality_names = list(config["modalities"])
    feature_sets = {}
    for size in range(1, len(modality_names) + 1):
        for names in combinations(modality_names, size):
            feature_sets["+".join(names)] = pd.concat([embeddings[name] for name in names], axis=1)
    metric_rows, prediction_rows, failure_rows = [], [], []



    xgboost_stage_root = PROJECT_ROOT.parent / "brca_downstream_xgboost_stage"
    for combination, features in feature_sets.items():
        scaler = StandardScaler().fit(features.loc[train_ids])
        x_train = scaler.transform(features.loc[train_ids])
        x_test = scaler.transform(features.loc[test_ids])
        y_train = labels.loc[train_ids].to_numpy()
        y_test = labels.loc[test_ids].to_numpy()
        for classifier in settings["models"]:
            try:
                predicted = _classifier_predict(
                    classifier, x_train, y_train, x_test,
                    int(config["seed"]), settings,
                    xgboost_stage_root / re.sub(r"[^A-Za-z0-9]+", "_", combination),
                )
                metric_rows.append({
                    "combination": combination, "classifier": classifier,
                    "accuracy": float(accuracy_score(y_test, predicted)),
                    "macro_f1": float(f1_score(y_test, predicted, average="macro", zero_division=0)),
                    "weighted_f1": float(f1_score(y_test, predicted, average="weighted", zero_division=0)),
                    "train_samples": len(train_ids), "test_samples": len(test_ids),
                })
                prediction_rows.extend({
                    "sample_id": sample_id, "combination": combination,
                    "classifier": classifier, "true_cluster": int(truth),
                    "predicted_cluster": int(prediction),
                } for sample_id, truth, prediction in zip(test_ids, y_test, predicted))
            except Exception as error:
                failure_rows.append({
                    "combination": combination, "classifier": classifier,
                    "error": f"{type(error).__name__}: {error}",
                })
    metrics = pd.DataFrame(metric_rows)
    if metrics.empty:
        raise RuntimeError("All classifier comparisons failed")
    metrics.to_csv(output_dir / "classifier_metrics.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(output_dir / "classifier_predictions.csv", index=False)
    pd.DataFrame(failure_rows, columns=["combination", "classifier", "error"]).to_csv(
        output_dir / "classifier_failures.csv", index=False
    )
    run_plot_subprocess("classifiers", directories)
    status = {
        "status": "success" if not failure_rows else "partial",
        "successful_comparisons": int(len(metrics)),
        "failed_comparisons": int(len(failure_rows)),
        "train_samples": int(len(train_ids)), "test_samples": int(len(test_ids)),
    }
    save_json(output_dir / "status.json", status)
    return status


def _read_r_object(path: Path, object_name: str) -> pd.DataFrame:
    import pyreadr

    objects = pyreadr.read_r(path)
    if object_name not in objects:
        raise KeyError(f"Object {object_name!r} is absent from {path}")
    frame = objects[object_name].copy()
    frame.index = frame.index.astype(str)
    frame.columns = frame.columns.astype(str)
    return frame


def _plot_external_survival(table: pd.DataFrame, p_value: float, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from lifelines import KaplanMeierFitter

    clusters = sorted(table["predicted_cluster"].unique())
    colors = [cluster_color("BRCA", cluster) for cluster in clusters]
    fig, ax = plt.subplots(figsize=(7.3, 5.4), layout="constrained")
    for color, cluster in zip(colors, clusters):
        subset = table[table["predicted_cluster"] == cluster]
        fitter = KaplanMeierFitter(label=f"Cluster {cluster} (n={len(subset)})")
        fitter.fit(subset["dfs_month"], subset["dfs_event"])
        fitter.plot_survival_function(ax=ax, ci_show=False, color=color, linewidth=2)
    ax.set_xlabel("Disease-free survival (months)")
    ax.set_ylabel("Survival probability")
    ax.set_ylim(0, 1.03)
    ax.set_title("METABRIC DFS by BRCA-trained IMGF cluster prediction")
    ax.text(0.98, 0.97, f"Global log-rank p = {p_value:.3g}", transform=ax.transAxes,
            ha="right", va="top", bbox={"facecolor": "white", "edgecolor": "#cccccc"})
    ax.legend(frameon=False, fontsize=8)
    _save_png_and_pdf(fig, output)
    plt.close(fig)


def fit_external_classifier(
    name: str,
    x_training: np.ndarray,
    y_training: np.ndarray,
    x_external: np.ndarray,
    config: dict,
    work_dir: Path,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Fit the classifier selected from the mRNA comparison and predict METABRIC."""
    settings = config["classifiers"]
    seed = int(config["seed"])
    if name == "RF":
        from sklearn.ensemble import RandomForestClassifier

        model = RandomForestClassifier(
            n_estimators=int(settings["rf_trees"]), random_state=seed, n_jobs=1
        )
    elif name == "SVM":
        from sklearn.svm import SVC

        model = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True,
                    random_state=seed)
    elif name == "MLP":
        from sklearn.neural_network import MLPClassifier

        model = MLPClassifier(
            hidden_layer_sizes=(int(settings["mlp_hidden"]),),
            alpha=0.01,
            max_iter=int(settings["mlp_max_iter"]),
            random_state=seed,
        )
    elif name == "KNN":
        from sklearn.neighbors import KNeighborsClassifier

        model = KNeighborsClassifier(n_neighbors=int(settings["knn_neighbors"]))
    elif name == "XGBoost":
        from sklearn.preprocessing import LabelEncoder

        try:
            from xgboost import XGBClassifier
        except ImportError:
            predicted = _r_xgboost_predict(
                x_training, y_training, x_external, seed, settings, work_dir
            ).astype(int)
            return predicted, None, np.sort(np.unique(y_training))
        encoder = LabelEncoder().fit(y_training)
        model = XGBClassifier(
            objective="multi:softprob",
            num_class=len(encoder.classes_),
            n_estimators=int(settings["xgb_rounds"]),
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=1.0,
            random_state=seed,
            n_jobs=1,
            eval_metric="mlogloss",
        )
        model.fit(x_training, encoder.transform(y_training))
        encoded = model.predict(x_external).astype(int)
        return (
            encoder.inverse_transform(encoded),
            model.predict_proba(x_external),
            encoder.classes_,
        )
    else:
        raise ValueError(f"Unknown external-validation classifier: {name}")

    model.fit(x_training, y_training)
    predicted = model.predict(x_external).astype(int)
    probabilities = (
        model.predict_proba(x_external)
        if hasattr(model, "predict_proba")
        else None
    )
    return predicted, probabilities, np.asarray(model.classes_)


def run_external_validation(config: dict, directories: dict[str, Path]) -> dict:
    from lifelines.statistics import multivariate_logrank_test
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    from sklearn.preprocessing import StandardScaler

    settings = config["external_validation"]
    output_dir = directories["results"] / "external_validation"
    figure_dir = directories["figures"] / "external_validation"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    predictions = load_current_labels(config).set_index("sample_id")
    omics, _ = load_brca_rdata(config)
    training = omics[settings["training_modality"]].loc[predictions.index]
    selected = select_top_variable_features(training, int(settings["top_variable_features"]))
    external_expression = _read_r_object(
        resolve_path(settings["expression_rdata"]), settings["expression_object"]
    )
    available = [feature for feature in selected.columns if feature in external_expression.columns]
    if len(available) < int(settings["minimum_common_features"]):
        raise ValueError(
            f"Only {len(available)} selected BRCA mRNA features are present in METABRIC"
        )
    selected = selected.loc[:, available]
    external_expression = external_expression.loc[:, available]
    external_variance = external_expression.var(axis=0)
    variable_external = external_variance[
        np.isfinite(external_variance) & (external_variance > 0)
    ].index
    selected = selected.loc[:, variable_external]
    external_expression = external_expression.loc[:, variable_external]
    available = list(variable_external)
    training_embedding, dm_model = fit_diffusion_map(
        selected, int(settings["dm_components"])
    )

    clinical = pd.read_csv(resolve_path(settings["clinical_file"]))
    clinical = clinical[
        clinical[settings["source_column"]].astype(str).str.casefold()
        == str(settings["source_value"]).casefold()
    ].copy()
    clinical["sample_id"] = clinical[settings["sample_column"]].astype(str)
    clinical = clinical.set_index("sample_id", drop=False)
    eligible = sorted(
        set(external_expression.index) & set(clinical.index[clinical[settings["pam50_column"]].isin(PAM50_LEVELS)])
    )
    requested = int(settings["sample_size"])
    if len(eligible) < requested:
        raise ValueError(f"METABRIC has only {len(eligible)} eligible samples; {requested} requested")
    rng = np.random.RandomState(int(config["seed"]))
    external_ids = np.sort(rng.choice(eligible, size=requested, replace=False))
    external_embedding = nystrom_project(
        external_expression.loc[external_ids], dm_model,
        standardization=settings.get("standardization", "cohort_zscore"),
    )

    scaler = StandardScaler().fit(training_embedding)
    x_training = scaler.transform(training_embedding)
    x_external = scaler.transform(external_embedding)
    classifier_name = str(settings.get("classifier", "RF"))
    predicted, probabilities, classifier_classes = fit_external_classifier(
        classifier_name,
        x_training,
        predictions.loc[training_embedding.index, "cluster"].to_numpy(),
        x_external,
        config,
        PROJECT_ROOT.parent / "brca_external_classifier_stage",
    )
    result = pd.DataFrame({
        "sample_id": external_ids,
        "predicted_cluster": predicted,
        "PAM50_true": clinical.loc[external_ids, settings["pam50_column"]].to_numpy(),
        "dfs_month": pd.to_numeric(
            clinical.loc[external_ids, settings["dfs_time_column"]], errors="coerce"
        ).to_numpy(),
        "dfs_event": pd.to_numeric(
            clinical.loc[external_ids, settings["dfs_event_column"]], errors="coerce"
        ).to_numpy(),
    })
    if probabilities is not None:
        for index, cluster in enumerate(classifier_classes):
            result[f"probability_cluster_{cluster}"] = probabilities[:, index]
    result.to_csv(output_dir / "metabric_predictions.csv", index=False)
    external_embedding.to_csv(output_dir / "metabric_dm_projection.csv")
    pd.DataFrame({"feature": available}).to_csv(output_dir / "common_mrna_features.csv", index=False)

    contingency = pd.crosstab(result["predicted_cluster"], result["PAM50_true"])
    contingency = contingency.reindex(columns=PAM50_LEVELS, fill_value=0)
    contingency.to_csv(output_dir / "predicted_cluster_pam50_contingency.csv")
    comparison = {
        "NMI": float(normalized_mutual_info_score(result["PAM50_true"], result["predicted_cluster"])),
        "ARI": float(adjusted_rand_score(result["PAM50_true"], result["predicted_cluster"])),
    }

    projection_diagnostics = {
        "standardization": settings.get("standardization", "cohort_zscore"),
        "training_embedding": {
            "minimum": training_embedding.min().to_dict(),
            "maximum": training_embedding.max().to_dict(),
            "standard_deviation": training_embedding.std().to_dict(),
        },
        "external_embedding": {
            "minimum": external_embedding.min().to_dict(),
            "maximum": external_embedding.max().to_dict(),
            "standard_deviation": external_embedding.std().to_dict(),
        },
        "predicted_cluster_counts": {
            str(key): int(value) for key, value in result["predicted_cluster"].value_counts().items()
        },
    }
    save_json(output_dir / "projection_diagnostics.json", projection_diagnostics)

    survival = result.dropna(subset=["dfs_month", "dfs_event"]).copy()
    survival = survival[(survival["dfs_month"] >= 0) & survival["dfs_event"].isin([0, 1])]
    truncation = float(settings["dfs_truncate_months"])
    survival.loc[(survival["dfs_month"] > truncation) & (survival["dfs_event"] == 1), "dfs_event"] = 0
    survival["dfs_month"] = survival["dfs_month"].clip(upper=truncation)
    survival.to_csv(output_dir / "metabric_dfs_table.csv", index=False)
    if survival["predicted_cluster"].nunique() < 2:
        summary = {
            "status": "degenerate", "samples": int(len(result)),
            "survival_samples": int(len(survival)), "events": int(survival["dfs_event"].sum()),
            "common_mrna_features": int(len(available)),
            "pam50_NMI": comparison["NMI"], "pam50_ARI": comparison["ARI"],
            "global_logrank_p": None,
            "reason": "All METABRIC samples were assigned to one predicted cluster; DFS comparison is undefined",
            "validation_model": (
                f"mRNA DM{int(settings['dm_components'])} plus {classifier_name} trained on current BRCA "
                f"K={config['expected_clusters']} labels"
            ),
            "selected_classifier": classifier_name,
        }
        save_json(output_dir / "summary.json", summary)
        run_plot_subprocess("external", directories)
        return summary
    test = multivariate_logrank_test(
        survival["dfs_month"], survival["predicted_cluster"], survival["dfs_event"]
    )
    summary = {
        "status": "success", "samples": int(len(result)),
        "survival_samples": int(len(survival)), "events": int(survival["dfs_event"].sum()),
        "common_mrna_features": int(len(available)),
        "pam50_NMI": comparison["NMI"], "pam50_ARI": comparison["ARI"],
        "global_logrank_p": float(test.p_value),
        "validation_model": (
            f"mRNA DM{int(settings['dm_components'])} plus {classifier_name} trained on current BRCA "
            f"K={config['expected_clusters']} labels"
        ),
        "selected_classifier": classifier_name,
    }
    save_json(output_dir / "summary.json", summary)
    run_plot_subprocess("external", directories)
    return summary


def write_summary(config: dict, directories: dict[str, Path], statuses: dict) -> None:
    lines = [
        "# BRCA downstream completion status", "",
        f"This report covers analyses downstream of the saved current "
        f"K={config['expected_clusters']} labels.",
        "The IMGF fusion, DM merge, and K-means labels are not recomputed.", "",
        "| Stage | Status |", "|---|---|",
    ]
    for stage, status in statuses.items():
        lines.append(f"| {stage} | {status.get('status', 'unknown')} |")
    lines += [
        "", "## Fixed design", "",
        f"- Current cluster target: K={config['expected_clusters']}.",
        "- PAM50 is used only for post-clustering association.",
        "- Classifier targets are the saved current IMGF cluster labels.",
        "- METABRIC PAM50 labels evaluate association; they are not classifier targets.",
        "- METABRIC DFS is used only after external cluster prediction.",
        "- Missing mutation input is reported as skipped and is never fabricated.",
    ]
    (directories["reports"] / "downstream_analysis_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def merge_saved_statuses(directories: dict[str, Path], updates: dict) -> dict:
    status_path = directories["reports"] / "downstream_status.json"
    saved = {}
    if status_path.is_file():
        try:
            saved = json.loads(status_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            saved = {}
    saved.pop("run", None)
    saved.update(updates)
    return saved


def run(config_path: str | Path, stage: str = "all") -> dict:
    config = load_config(config_path)
    directories = make_directories(config)
    functions = {
        "pam50": run_pam50,
        "mutation": run_mutation,
        "classifiers": run_classifiers,
        "external": run_external_validation,
    }
    selected = list(functions) if stage == "all" else [stage]
    statuses = {}
    started = time.perf_counter()
    for name in selected:
        print(f"[BRCA downstream] Starting {name}", flush=True)
        try:
            statuses[name] = functions[name](config, directories)
            output_name = "external_validation" if name == "external" else name
            save_json(directories["results"] / output_name / "status.json", statuses[name])
        except Exception as error:
            statuses[name] = {
                "status": "failed", "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            }
            output_name = "external_validation" if name == "external" else name
            save_json(directories["results"] / output_name / "status.json", statuses[name])
            combined = merge_saved_statuses(directories, statuses)
            save_json(directories["reports"] / "downstream_status.json", combined)
            write_summary(config, directories, combined)
            raise
        print(f"[BRCA downstream] Finished {name}: {statuses[name]['status']}", flush=True)
    statuses["run"] = {
        "status": "success", "stage": stage,
        "seconds": time.perf_counter() - started,
    }
    combined = merge_saved_statuses(directories, statuses)
    save_json(directories["reports"] / "downstream_status.json", combined)
    write_summary(config, directories, combined)
    return combined


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--stage", choices=["all", "pam50", "mutation", "classifiers", "external"],
        default="all",
    )
    args = parser.parse_args()
    run(args.config, args.stage)


if __name__ == "__main__":
    main()
