"""Run CMS, classifier and GSE39582 analyses."""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from brca_downstream import (  # noqa: E402
    _classifier_predict,
    fit_diffusion_map,
    nystrom_project,
    select_top_variable_features,
)


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def load_config(path: str | Path) -> dict:
    return json.loads(resolve_path(path).read_text(encoding="utf-8"))


def make_directories(config: dict) -> dict[str, Path]:
    directories = {
        name: resolve_path(value) for name, value in config["output"].items()
    }
    for path in directories.values():
        path.mkdir(parents=True, exist_ok=True)
    return directories


def load_labels(config: dict) -> pd.DataFrame:
    labels = pd.read_csv(resolve_path(config["inputs"]["predictions"]))
    required = {"sample_id", "cluster"}
    if not required.issubset(labels.columns):
        raise ValueError(f"CRC predictions must contain {sorted(required)}")
    labels = labels.loc[:, ["sample_id", "cluster"]].copy()
    labels["sample_id"] = labels["sample_id"].astype(str)
    labels["cluster"] = pd.to_numeric(labels["cluster"], errors="raise").astype(int)
    if labels["sample_id"].duplicated().any():
        raise ValueError("CRC predictions contain duplicate sample IDs")
    observed = sorted(labels["cluster"].unique())
    expected = int(config["expected_clusters"])
    if len(observed) != expected:
        raise ValueError(f"Expected {expected} CRC clusters but found {observed}")
    return labels


def read_omics_matrix(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(resolve_path(path), sep="\t", compression="infer")
    if "sample_id" not in frame.columns:
        raise ValueError(f"Omics table lacks sample_id: {path}")
    frame["sample_id"] = frame["sample_id"].astype(str)
    if frame["sample_id"].duplicated().any():
        raise ValueError(f"Omics table contains duplicate sample IDs: {path}")
    frame = frame.set_index("sample_id")
    values = frame.apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError(f"Omics table contains nonfinite values: {path}")
    return values


def load_omics(config: dict) -> dict[str, pd.DataFrame]:
    return {
        modality: read_omics_matrix(config["inputs"]["omics"][modality])
        for modality in config["modalities"]
    }


def association_metrics(table: pd.DataFrame, first: str, second: str) -> dict:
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


def run_plot_subprocess(task: str, directories: dict[str, Path]) -> None:
    command = [
        sys.executable, "-B", str(PROJECT_ROOT / "src" / "crc_downstream_plot.py"),
        "--task", task,
        "--results-dir", str(directories["results_dir"]),
        "--figures-dir", str(directories["figures_dir"]),
    ]
    if task == "classifiers":

        command = [
            "D:/Mysoftware/R/R-4.3.1/bin/Rscript.exe", "--vanilla", "src/brca_formal_plot.R",
            "--task", task, "--cohort", "CRC",
            "--results-dir", str(directories["results_dir"].relative_to(PROJECT_ROOT)),
            "--figures-dir", str(directories["figures_dir"].relative_to(PROJECT_ROOT)),
            "--qa-dir", "CRC/reports/figure_QA",
        ]
    process = subprocess.run(
        command, cwd=PROJECT_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    )
    log = directories["logs_dir"] / f"downstream_plot_{task}.log"
    log.write_text(process.stdout or "", encoding="utf-8")
    if process.returncode:
        raise RuntimeError(f"CRC {task} plotting failed; see {log}")


def run_reference(config: dict, directories: dict[str, Path]) -> dict:
    output = directories["results_dir"] / "reference"
    output.mkdir(parents=True, exist_ok=True)
    labels = load_labels(config)
    reference = pd.read_csv(resolve_path(config["inputs"]["reference_classes"]))
    if not {"sample_id", "reference_class"}.issubset(reference.columns):
        raise ValueError("CRC reference table must contain sample_id and reference_class")
    reference["sample_id"] = reference["sample_id"].astype(str)
    joined = labels.merge(reference, on="sample_id", how="left", validate="one_to_one")
    joined.to_csv(output / "cluster_cms_assignments.csv", index=False)
    cms_levels = config["reference"]["levels"]
    missing_mask = joined["reference_class"].isna()
    non_cms_mask = (~missing_mask) & (~joined["reference_class"].isin(cms_levels))
    excluded = joined.loc[missing_mask | non_cms_mask].copy()
    excluded["exclusion_reason"] = np.where(
        excluded["reference_class"].isna(),
        "missing_reference_label",
        "not_assigned_to_formal_CMS",
    )
    excluded.to_csv(output / "excluded_reference_labels.csv", index=False)


    excluded[["sample_id", "cluster", "reference_class", "exclusion_reason"]].to_csv(
        output / "unmatched_patients.csv", index=False
    )
    valid = joined.loc[joined["reference_class"].isin(cms_levels)].copy()
    valid["reference_class"] = pd.Categorical(
        valid["reference_class"], cms_levels, ordered=True
    )
    contingency = pd.crosstab(valid["cluster"], valid["reference_class"], dropna=False)
    contingency = contingency.reindex(columns=cms_levels, fill_value=0)
    contingency.to_csv(output / "cluster_cms_contingency.csv")
    metrics = association_metrics(valid, "cluster", "reference_class")
    metrics.update(
        {
            "cms_labeled_patients": int(len(valid)),
            "missing_reference_patients": int(missing_mask.sum()),
            "non_cms_label_patients": int(non_cms_mask.sum()),
            "unmatched_patients": int(len(excluded)),
        }
    )
    save_json(output / "association.json", metrics)
    run_plot_subprocess("reference", directories)
    status = {"status": "success", **metrics}
    save_json(output / "status.json", status)
    return status


def prepare_classifier_embeddings(
    config: dict, output: Path
) -> tuple[dict[str, pd.DataFrame], pd.Series]:
    settings = config["classifiers"]
    labels = load_labels(config).set_index("sample_id")["cluster"]
    omics = load_omics(config)
    embeddings: dict[str, pd.DataFrame] = {}
    selected_rows: list[dict] = []
    for modality in config["modalities"]:
        missing = labels.index.difference(omics[modality].index)
        if len(missing):
            raise ValueError(f"{modality} is missing {len(missing)} labelled CRC patients")
        frame = omics[modality].loc[labels.index]
        selected = select_top_variable_features(
            frame, int(settings["top_variable_features"])
        )
        embedding, _ = fit_diffusion_map(selected, int(settings["dm_components"]))
        embedding.columns = [
            f"{modality}_DC{index}" for index in range(1, embedding.shape[1] + 1)
        ]
        embeddings[modality] = embedding
        embedding.to_csv(output / f"{modality}_dm_features.csv")
        selected_rows.extend(
            {"modality": modality, "feature": feature} for feature in selected.columns
        )
    pd.DataFrame(selected_rows).to_csv(output / "selected_features.csv", index=False)
    return embeddings, labels


def classifier_feature_sets(
    embeddings: dict[str, pd.DataFrame], modality_names: list[str]
) -> dict[str, pd.DataFrame]:
    feature_sets: dict[str, pd.DataFrame] = {}
    for size in range(1, len(modality_names) + 1):
        for names in combinations(modality_names, size):
            feature_sets["+".join(names)] = pd.concat(
                [embeddings[name] for name in names], axis=1
            )
    return feature_sets


def write_selection_instructions(metrics: pd.DataFrame, directories: dict[str, Path]) -> None:
    mrna = metrics.loc[metrics["combination"] == "mRNA"].sort_values(
        ["weighted_f1", "macro_f1", "accuracy"], ascending=False
    )
    lines = [
        "# CRC external validation classifier selection", "",
        "External validation uses mRNA diffusion-map features available in GSE39582.",
        "Review the comparison below before selecting a classifier in",
        "`external_validation.selected_classifier` in `CRC/config/downstream.json`.", "",
        "| classifier | accuracy | macro_f1 | weighted_f1 |", "|---|---:|---:|---:|",
    ]
    for row in mrna.itertuples(index=False):
        lines.append(
            f"| {row.classifier} | {row.accuracy:.4f} | "
            f"{row.macro_f1:.4f} | {row.weighted_f1:.4f} |"
        )
    lines.extend([
        "", "Configuration example:", "", "```json",
        '"selected_classifier": "RF"', "```", "",
        "Run `--stage external` after selecting the classifier.",
    ])
    (directories["reports_dir"] / "CRC_external_classifier_selection.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def run_classifiers(config: dict, directories: dict[str, Path]) -> dict:
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    settings = config["classifiers"]
    output = directories["results_dir"] / "classifiers"
    output.mkdir(parents=True, exist_ok=True)
    embeddings, labels = prepare_classifier_embeddings(config, output)
    sample_ids = labels.index.to_numpy()
    train_size = int(np.floor(len(sample_ids) * float(settings["train_fraction"])))
    train_ids, test_ids = train_test_split(
        sample_ids, train_size=train_size, random_state=int(config["seed"]),
        stratify=labels.loc[sample_ids].to_numpy(),
    )
    pd.DataFrame({
        "sample_id": np.concatenate([train_ids, test_ids]),
        "split": ["train"] * len(train_ids) + ["test"] * len(test_ids),
    }).to_csv(output / "train_test_split.csv", index=False)

    feature_sets = classifier_feature_sets(embeddings, list(config["modalities"]))
    metric_rows: list[dict] = []
    prediction_rows: list[dict] = []
    failure_rows: list[dict] = []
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
                    Path(tempfile.gettempdir()) / "imgf_crc_xgboost" /
                    re.sub(r"[^A-Za-z0-9]+", "_", combination),
                )
                metric_rows.append({
                    "combination": combination, "classifier": classifier,
                    "accuracy": float(accuracy_score(y_test, predicted)),
                    "macro_f1": float(f1_score(y_test, predicted, average="macro", zero_division=0)),
                    "weighted_f1": float(f1_score(y_test, predicted, average="weighted", zero_division=0)),
                    "train_samples": int(len(train_ids)), "test_samples": int(len(test_ids)),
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
        raise RuntimeError("All CRC classifier comparisons failed")
    metrics.to_csv(output / "classifier_metrics.csv", index=False)
    metrics.sort_values(
        ["weighted_f1", "macro_f1", "accuracy"], ascending=False
    ).to_csv(output / "classifier_ranking.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(output / "classifier_predictions.csv", index=False)
    pd.DataFrame(
        failure_rows, columns=["combination", "classifier", "error"]
    ).to_csv(output / "classifier_failures.csv", index=False)
    write_selection_instructions(metrics, directories)
    run_plot_subprocess("classifiers", directories)
    status = {
        "status": "success" if not failure_rows else "partial",
        "successful_comparisons": int(len(metrics)),
        "failed_comparisons": int(len(failure_rows)),
        "train_samples": int(len(train_ids)), "test_samples": int(len(test_ids)),
        "external_validation": "waiting_for_explicit_classifier_selection",
    }
    save_json(output / "status.json", status)
    return status


def collapse_mrna_to_symbols(frame: pd.DataFrame) -> pd.DataFrame:
    symbols = [str(column).split("|", 1)[0].strip() for column in frame.columns]
    valid = [bool(symbol) for symbol in symbols]
    collapsed = frame.loc[:, valid].copy()
    collapsed.columns = [symbol for symbol, keep in zip(symbols, valid) if keep]
    return collapsed.T.groupby(level=0, sort=False).mean().T


def extract_gse39582(
    config: dict, selected_genes: list[str], directories: dict[str, Path]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    settings = config["external_validation"]
    data_dir = directories["data_dir"] / "external"
    data_dir.mkdir(parents=True, exist_ok=True)
    genes_path = data_dir / "requested_mrna_features.csv"
    expression_path = data_dir / "GSE39582_mRNA.tsv.gz"
    clinical_path = data_dir / "GSE39582_clinical.csv"
    pd.DataFrame({"feature": selected_genes}).to_csv(genes_path, index=False)
    helper_source = (PROJECT_ROOT / "src" / "extract_crc_gse39582.R").read_text(
        encoding="utf-8"
    )



    staging_root = PROJECT_ROOT.parent / "tmp" / "crc_gse39582_external"
    staging_root.mkdir(parents=True, exist_ok=True)
    staged_genes = staging_root / "requested_mrna_features.csv"
    staged_expression = staging_root / "GSE39582_mRNA.tsv.gz"
    staged_clinical = staging_root / "GSE39582_clinical.csv"
    shutil.copyfile(genes_path, staged_genes)
    command = [
        config["classifiers"]["rscript"], "--vanilla", "-",
        str(resolve_path(settings["rdata"])), str(staged_genes),
        str(staged_expression), str(staged_clinical),
    ]
    process = subprocess.run(
        command, cwd=staging_root, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, input=helper_source, text=True,
        encoding="utf-8", errors="replace",
    )
    (directories["logs_dir"] / "gse39582_extraction.log").write_text(
        process.stdout or "", encoding="utf-8"
    )
    if process.returncode:
        raise RuntimeError("GSE39582 extraction failed; see gse39582_extraction.log")
    shutil.copyfile(staged_expression, expression_path)
    shutil.copyfile(staged_clinical, clinical_path)
    expression = pd.read_csv(expression_path, sep="\t", compression="gzip")
    clinical = pd.read_csv(clinical_path)
    expression["sample_id"] = expression["sample_id"].astype(str)
    clinical["sample_id"] = clinical["sample_id"].astype(str)
    return expression.set_index("sample_id"), clinical.set_index("sample_id")


def selected_classifier(config: dict, metrics: pd.DataFrame) -> tuple[str | None, dict | None]:
    name = config["external_validation"].get("selected_classifier")
    if name in (None, "", "SELECT_AFTER_REVIEW"):
        return None, None
    valid = list(config["classifiers"]["models"])
    if name not in valid:
        raise ValueError(f"selected_classifier must be one of {valid}; got {name!r}")
    row = metrics[(metrics["combination"] == "mRNA") & (metrics["classifier"] == name)]
    if len(row) != 1:
        raise ValueError(f"No unique mRNA classifier result is available for {name}")
    return name, row.iloc[0].to_dict()


def run_external(config: dict, directories: dict[str, Path]) -> dict:
    from lifelines.statistics import multivariate_logrank_test
    from sklearn.preprocessing import StandardScaler

    output = directories["results_dir"] / "external_validation"
    output.mkdir(parents=True, exist_ok=True)
    metrics_path = directories["results_dir"] / "classifiers" / "classifier_metrics.csv"
    if not metrics_path.is_file():
        status = {
            "status": "waiting_for_classifier_results",
            "reason": "Run --stage classifiers before external validation",
        }
        save_json(output / "status.json", status)
        return status
    metrics = pd.read_csv(metrics_path)
    classifier, internal_metric = selected_classifier(config, metrics)
    if classifier is None:
        status = {
            "status": "waiting_for_classifier_selection",
            "reason": (
                "Review classifier_metrics.csv, then set external_validation."
                "selected_classifier in CRC/config/downstream.json"
            ),
        }
        save_json(output / "status.json", status)
        return status

    labels = load_labels(config).set_index("sample_id")["cluster"]
    mrna = read_omics_matrix(config["inputs"]["omics"]["mRNA"])
    training = collapse_mrna_to_symbols(mrna.loc[labels.index])
    training = select_top_variable_features(
        training, int(config["external_validation"]["top_variable_features"])
    )
    external, clinical = extract_gse39582(
        config, list(training.columns), directories
    )
    common = [feature for feature in training.columns if feature in external.columns]
    training = training.loc[:, common]
    external = external.loc[:, common]
    ext_var = external.var(axis=0)
    valid_features = ext_var[np.isfinite(ext_var) & (ext_var > 0)].index
    training = training.loc[:, valid_features]
    external = external.loc[:, valid_features]
    minimum = int(config["external_validation"]["minimum_common_features"])
    if len(valid_features) < minimum:
        raise ValueError(
            f"GSE39582 shares only {len(valid_features)} usable genes; {minimum} required"
        )

    training_embedding, model = fit_diffusion_map(
        training, int(config["external_validation"]["dm_components"])
    )
    external_embedding = nystrom_project(
        external, model,
        standardization=config["external_validation"].get(
            "standardization", "cohort_zscore"
        ),
    )
    scaler = StandardScaler().fit(training_embedding)
    x_training = scaler.transform(training_embedding)
    x_external = scaler.transform(external_embedding)
    predicted = _classifier_predict(
        classifier, x_training, labels.loc[training_embedding.index].to_numpy(),
        x_external, int(config["seed"]), config["classifiers"],
        Path(tempfile.gettempdir()) / "imgf_crc_xgboost_external",
    ).astype(int)

    result = pd.DataFrame({
        "sample_id": external_embedding.index,
        "predicted_cluster": predicted,
    }).set_index("sample_id").join(clinical, how="left").reset_index()
    result.to_csv(output / "gse39582_predictions.csv", index=False)
    training_embedding.to_csv(output / "training_mrna_dm_embedding.csv")
    external_embedding.to_csv(output / "gse39582_dm_projection.csv")
    pd.DataFrame({"feature": valid_features}).to_csv(
        output / "common_mrna_features.csv", index=False
    )
    selection = {
        "selected_classifier": classifier,
        "external_feature_set": "mRNA",
        "internal_mrna_test_metrics": internal_metric,
        "selection_source": "explicit CRC/config/downstream.json setting",
    }
    save_json(output / "selected_model.json", selection)

    cms_valid = result.dropna(subset=["CMS"]).copy()
    cms_levels = config["reference"]["levels"]
    cms_valid["CMS"] = pd.Categorical(cms_valid["CMS"], cms_levels, ordered=True)
    contingency = pd.crosstab(cms_valid["predicted_cluster"], cms_valid["CMS"], dropna=False)
    contingency = contingency.reindex(columns=cms_levels, fill_value=0)
    contingency.to_csv(output / "predicted_cluster_cms_contingency.csv")
    cms_metrics = association_metrics(cms_valid, "predicted_cluster", "CMS")

    survival = result.dropna(subset=["os_time_month", "os_event"]).copy()
    survival["os_time_month"] = pd.to_numeric(survival["os_time_month"], errors="coerce")
    survival["os_event"] = pd.to_numeric(survival["os_event"], errors="coerce")
    survival = survival.dropna(subset=["os_time_month", "os_event"])
    survival = survival[
        (survival["os_time_month"] >= 0) & survival["os_event"].isin([0, 1])
    ]
    truncation = float(config["external_validation"]["os_truncate_months"])
    survival.loc[
        (survival["os_time_month"] > truncation) & (survival["os_event"] == 1),
        "os_event",
    ] = 0
    survival["os_time_month"] = survival["os_time_month"].clip(upper=truncation)
    survival.to_csv(output / "gse39582_os_table.csv", index=False)
    p_value = None
    if survival["predicted_cluster"].nunique() >= 2:
        test = multivariate_logrank_test(
            survival["os_time_month"], survival["predicted_cluster"],
            survival["os_event"],
        )
        p_value = float(test.p_value)
    summary = {
        "status": "success" if p_value is not None else "degenerate",
        "selected_classifier": classifier,
        "external_feature_set": "mRNA",
        "samples": int(len(result)),
        "survival_samples": int(len(survival)),
        "events": int(survival["os_event"].sum()),
        "common_mrna_features": int(len(valid_features)),
        "cms_samples": int(len(cms_valid)),
        "cms_NMI": cms_metrics["NMI"], "cms_ARI": cms_metrics["ARI"],
        "global_logrank_p": p_value,
        "predicted_cluster_counts": {
            str(key): int(value)
            for key, value in result["predicted_cluster"].value_counts().sort_index().items()
        },
    }
    save_json(output / "summary.json", summary)
    if p_value is not None:
        run_plot_subprocess("external", directories)
    save_json(output / "status.json", summary)
    return summary


def merge_statuses(directories: dict[str, Path], current: dict) -> dict:
    answer: dict = {}
    folders = {
        "reference": "reference",
        "classifiers": "classifiers",
        "external": "external_validation",
    }
    for name, folder in folders.items():
        path = directories["results_dir"] / folder / "status.json"
        if path.is_file():
            answer[name] = json.loads(path.read_text(encoding="utf-8"))
    answer.update(current)
    return answer


def write_summary(directories: dict[str, Path], statuses: dict) -> None:
    lines = [
        "# CRC downstream status", "",
        "The current IMGF K=4 labels are the targets of all downstream analyses.",
        "External GSE39582 validation is never included in the evaluation stage.",
        "It runs only after an explicit classifier is selected in the configuration.", "",
    ]
    for name in ["reference", "classifiers", "external"]:
        if name in statuses:
            lines.append(f"- {name}: {statuses[name].get('status')}")
    (directories["reports_dir"] / "crc_downstream_status.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def run(config_path: str | Path, stage: str) -> dict:
    config = load_config(config_path)
    directories = make_directories(config)
    functions = {
        "reference": run_reference,
        "classifiers": run_classifiers,
        "external": run_external,
    }
    selected = ["reference", "classifiers"] if stage in {"all", "evaluate"} else [stage]
    current: dict = {}
    started = time.perf_counter()
    for name in selected:
        print(f"[CRC downstream] Starting {name}", flush=True)
        try:
            current[name] = functions[name](config, directories)
        except Exception as error:
            current[name] = {
                "status": "failed", "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            }
            folder = "external_validation" if name == "external" else name
            save_json(directories["results_dir"] / folder / "status.json", current[name])
            combined = merge_statuses(directories, current)
            save_json(directories["reports_dir"] / "downstream_status.json", combined)
            write_summary(directories, combined)
            raise
        print(f"[CRC downstream] Finished {name}: {current[name]['status']}", flush=True)
    current["run"] = {
        "status": "success", "stage": stage,
        "seconds": time.perf_counter() - started,
    }
    combined = merge_statuses(directories, current)
    save_json(directories["reports_dir"] / "downstream_status.json", combined)
    write_summary(directories, combined)
    return combined


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=["all", "evaluate", "reference", "classifiers", "external"],
        default="evaluate",
    )
    parser.add_argument(
        "--config", default=str(PROJECT_ROOT / "CRC" / "config" / "downstream.json")
    )
    args = parser.parse_args()
    run(args.config, args.stage)


if __name__ == "__main__":
    main()
