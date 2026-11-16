"""Run pan-cancer K selection and survival comparisons."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
VENDOR = SRC / "vendor"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(VENDOR))

from pipeline import predict  # noqa: E402


METHODS = ("IMGF", "IntegrAO", "MSNE", "NEMO")
MODALITIES = ("mRNA", "Methylation", "miRNA")
DEFAULT_OUTPUT = ROOT / "pancancer_survival_comparison"
IMGF_PVALUE_SUBDIR = "imgf_pvalue_only"
PVALUE_COMPARISON_SUBDIR = "pvalue_only_comparison"
FIXED_PVALUE_K = {"BRCA1": 5, "CRC": 4}


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def project_relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def expected_prepared_files(directory: Path) -> list[Path]:
    return [
        *(directory / f"{name}.tsv.gz" for name in MODALITIES),
        directory / "survival.csv",
        directory / "reference_labels.csv",
        directory / "selected_features.csv",
        directory / "preparation_metadata.csv",
    ]


def prepare_cohort(
    source: Path,
    prepared: Path,
    top_features: int,
    rscript: Path,
    log_path: Path,
    force: bool,
) -> None:
    if not force and all(path.is_file() for path in expected_prepared_files(prepared)):
        return
    if force and prepared.exists():
        shutil.rmtree(prepared)
    prepared.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(rscript), "--vanilla", "src/prepare_survival_comparison_rdata.R",
        str(source.resolve()), project_relative(prepared), str(top_features),
    ]
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False
        )
    if completed.returncode:
        raise subprocess.CalledProcessError(completed.returncode, command)
    missing = [path for path in expected_prepared_files(prepared) if not path.is_file()]
    if missing:
        raise RuntimeError(f"Preparation did not create: {missing}")


def load_prepared(directory: Path) -> tuple[list[pd.DataFrame], pd.DataFrame]:
    datasets: list[pd.DataFrame] = []
    for modality in MODALITIES:
        frame = pd.read_csv(directory / f"{modality}.tsv.gz", sep="\t", index_col=0)
        frame.index = frame.index.astype(str)
        frame.columns = frame.columns.astype(str)
        if not frame.index.is_unique or not frame.columns.is_unique:
            raise ValueError(f"Duplicate IDs in prepared {modality}")
        if not np.isfinite(frame.to_numpy(dtype=float)).all():
            raise ValueError(f"Nonfinite values in prepared {modality}")
        datasets.append(frame)

    reference_ids = list(datasets[0].index)
    reference_set = set(reference_ids)
    for modality, frame in zip(MODALITIES[1:], datasets[1:]):
        if set(frame.index) != reference_set:
            raise ValueError(f"Prepared sample IDs differ in {modality}")
        frame = frame.loc[reference_ids]
    datasets = [frame.loc[reference_ids] for frame in datasets]

    survival = pd.read_csv(directory / "survival.csv")
    required = {"sample_id", "time", "event"}
    if not required.issubset(survival.columns):
        raise ValueError("Prepared survival table lacks sample_id, time, or event")
    survival["sample_id"] = survival["sample_id"].astype(str)
    if survival["sample_id"].duplicated().any():
        raise ValueError("Prepared survival table contains duplicate sample IDs")
    if set(survival["sample_id"]) != reference_set:
        raise ValueError("Prepared survival and omics sample IDs differ")
    return datasets, survival


def split_all_missing(
    datasets: list[pd.DataFrame], ratio: float, seed: int
) -> tuple[list[pd.DataFrame], pd.DataFrame]:
    ids = np.asarray(sorted(datasets[0].index.astype(str)))
    if any(set(frame.index.astype(str)) != set(ids) for frame in datasets):
        raise ValueError("Complete omics views do not have the same sample set")
    rng = np.random.RandomState(seed)
    shuffled = ids[rng.permutation(len(ids))]
    common_count = int(round(len(ids) * ratio))
    common = set(shuffled[:common_count])
    unique_groups = np.array_split(shuffled[common_count:], len(datasets))
    keep_sets = [common | set(group) for group in unique_groups]
    views = [
        frame.loc[sorted(keep)].copy()
        for frame, keep in zip(datasets, keep_sets)
    ]
    mask = pd.DataFrame(
        {
            name: [sample_id in keep for sample_id in ids]
            for name, keep in zip(MODALITIES, keep_sets)
        },
        index=ids,
    )
    mask.index.name = "sample_id"
    if not mask.any(axis=1).all():
        raise ValueError("Missingness construction lost patients from the union")
    return views, mask


def save_or_validate_ratio_inputs(
    ratio_root: Path, views: list[pd.DataFrame], mask: pd.DataFrame
) -> Path:
    ratio_root.mkdir(parents=True, exist_ok=True)
    mask_path = ratio_root / "missingness.csv"
    integer_mask = mask.astype(int)
    if mask_path.exists():
        existing = pd.read_csv(mask_path, index_col=0).astype(int)
        existing.index = existing.index.astype(str)
        existing = existing.loc[integer_mask.index, integer_mask.columns]
        pd.testing.assert_frame_equal(existing, integer_mask)
    else:
        integer_mask.to_csv(mask_path)

    input_dir = ratio_root / "input_views"
    input_dir.mkdir(parents=True, exist_ok=True)
    for number, view in enumerate(views, 1):
        path = input_dir / f"view{number}.tsv"
        if not path.exists():
            view.to_csv(path, sep="\t")
    return input_dir


def method_config(args: argparse.Namespace, clusters: int) -> dict:
    return {
        "rscript": str(args.rscript.resolve()),
        "iterations": args.iterations,
        "fusion_knn": args.fusion_knn,
        "dm_components": args.dm_components,
        "seed": args.seed,
        "kmeans_n_init": args.kmeans_n_init,
        "output_profile": "detailed",
        "threads": args.threads,
        "integrao_epochs": args.integrao_epochs,
        "simulation": {"clusters": clusters},
        "msne": {
            "k": args.msne_k,
            "num_walks": args.msne_num_walks,
            "walk_length": args.msne_walk_length,
            "embed_size": args.msne_embed_size,
            "window_size": args.msne_window_size,
        },
    }


def run_k_selection_worker(args: argparse.Namespace) -> None:
    if args.prepared_dir is None or args.task_dir is None or args.cohort is None:
        raise ValueError("K-selection worker arguments are incomplete")
    task_dir = args.task_dir.resolve()
    if args.force and task_dir.exists():
        shutil.rmtree(task_dir)
    task_dir.mkdir(parents=True, exist_ok=True)
    datasets, _ = load_prepared(args.prepared_dir.resolve())
    views, mask = split_all_missing(
        datasets, args.k_selection_ratio, args.seed
    )
    input_dir = save_or_validate_ratio_inputs(task_dir, views, mask)

    imgf_dir = task_dir / "IMGF"
    imgf_dir.mkdir(parents=True, exist_ok=True)
    config = method_config(args, clusters=2)
    start = time.perf_counter()
    ids, labels, timing = predict("IMGF", views, input_dir, imgf_dir, config)
    pd.DataFrame(
        {"sample_id": ids, "provisional_cluster_k2": np.asarray(labels) + 1}
    ).to_csv(imgf_dir / "provisional_predictions_k2.csv", index=False)
    write_json(
        imgf_dir / "worker_timing.json",
        {"wall_seconds": time.perf_counter() - start, "components": timing},
    )

    selection_dir = task_dir / "cluster_number_selection"
    command = [
        str(args.rscript.resolve()), "--vanilla", "src/select_k_from_union_graph.R",
        project_relative(imgf_dir / "union_graph.csv.gz"),
        project_relative(selection_dir), args.cohort,
        str(args.k_min), str(args.k_max), "src/es_num_graph.R",
        str(args.reference_k or "NA"),
    ]
    with (task_dir / "k_selection.log").open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False
        )
    if completed.returncode:
        raise subprocess.CalledProcessError(completed.returncode, command)


def run_survival_worker(args: argparse.Namespace, pvalue_only: bool = False) -> None:
    required = (args.prepared_dir, args.task_dir, args.ratio_root, args.cohort, args.method)
    if any(value is None for value in required) or args.ratio is None or args.clusters is None:
        raise ValueError("Survival worker arguments are incomplete")
    if args.method not in METHODS:
        raise ValueError(f"Unknown method: {args.method}")
    task_dir = args.task_dir.resolve()
    if args.force and task_dir.exists():
        shutil.rmtree(task_dir)
    task_dir.mkdir(parents=True, exist_ok=True)
    datasets, survival = load_prepared(args.prepared_dir.resolve())
    views, mask = split_all_missing(datasets, args.ratio, args.seed)
    input_dir = save_or_validate_ratio_inputs(args.ratio_root.resolve(), views, mask)

    config = method_config(args, clusters=args.clusters)
    start = time.perf_counter()
    ids, labels, timing = predict(args.method, views, input_dir, task_dir, config)
    labels = np.asarray(labels, dtype=int) + 1
    predictions = pd.DataFrame({"sample_id": list(map(str, ids)), "cluster": labels})
    if predictions["sample_id"].duplicated().any():
        raise ValueError("Method returned duplicate patient IDs")
    if set(predictions["sample_id"]) != set(survival["sample_id"]):
        raise ValueError("Method predictions do not cover the full patient union")
    if predictions["cluster"].nunique() != args.clusters:
        raise ValueError("Method returned fewer populated clusters than requested")
    predictions.to_csv(task_dir / "predictions.csv", index=False)

    survival_table = predictions.merge(
        survival, on="sample_id", how="left", validate="one_to_one", sort=False
    )
    survival_table.to_csv(task_dir / "survival_table.csv", index=False)
    write_json(
        task_dir / "worker_timing.json",
        {"wall_seconds": time.perf_counter() - start, "components": timing},
    )

    if pvalue_only:
        command = [
            str(args.rscript.resolve()), "--vanilla", "src/survival_logrank_pvalue_only.R",
            project_relative(task_dir / "survival_table.csv"),
            project_relative(task_dir / "logrank_summary.csv"),
        ]
        log_path = task_dir / "logrank_pvalue.log"
    else:
        title = (
            f"{args.cohort}: {args.method}; overlap={args.ratio:.1f}; "
            f"K={args.clusters}"
        )
        command = [
            str(args.rscript.resolve()), "--vanilla", "src/survival_method_logrank.R",
            project_relative(task_dir / "survival_table.csv"),
            project_relative(task_dir / "kaplan_meier.pdf"),
            project_relative(task_dir / "logrank_summary.csv"),
            project_relative(task_dir / "cluster_survival_counts.csv"),
            title,
        ]
        log_path = task_dir / "survival_plot.log"
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False
        )
    if completed.returncode:
        raise subprocess.CalledProcessError(completed.returncode, command)


def worker_command_base(args: argparse.Namespace) -> list[str]:
    return [
        sys.executable, "-B", str(Path(__file__).resolve()),
        "--rscript", str(args.rscript.resolve()),
        "--seed", str(args.seed),
        "--iterations", str(args.iterations),
        "--fusion-knn", str(args.fusion_knn),
        "--dm-components", str(args.dm_components),
        "--k-selection-ratio", str(args.k_selection_ratio),
        "--kmeans-n-init", str(args.kmeans_n_init),
        "--integrao-epochs", str(args.integrao_epochs),
        "--threads", str(args.threads),
        "--msne-k", str(args.msne_k),
        "--msne-num-walks", str(args.msne_num_walks),
        "--msne-walk-length", str(args.msne_walk_length),
        "--msne-embed-size", str(args.msne_embed_size),
        "--msne-window-size", str(args.msne_window_size),
    ]


def run_isolated(command: list[str], log_path: Path, threads: int) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        environment[variable] = str(threads)
    environment["CUDA_VISIBLE_DEVICES"] = ""
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            command, cwd=ROOT, env=environment,
            stdout=log, stderr=subprocess.STDOUT, check=False,
        )
    return completed.returncode


def resolve_sources(data_dir: Path, requested: list[str] | None) -> list[Path]:
    available = {
        path.stem.upper(): path
        for path in sorted(data_dir.glob("*.RData"))
    }
    if not available:
        raise FileNotFoundError(f"No RData files found under {data_dir}")
    if not requested:
        return list(available.values())
    unknown = [name for name in requested if name.upper() not in available]
    if unknown:
        raise ValueError(f"Unknown cohorts {unknown}; available: {sorted(available)}")
    return [available[name.upper()] for name in requested]


def update_selected_k(output_root: Path, selections: list[pd.DataFrame]) -> Path:
    path = output_root / "selected_k.csv"
    new = pd.concat(selections, ignore_index=True).sort_values("cohort")
    if path.exists():
        old = pd.read_csv(path)
        if {"cohort", "selected_k"}.issubset(old.columns):
            overrides = old.set_index("cohort")["selected_k"]
            for index, row in new.iterrows():
                cohort = row["cohort"]
                if cohort in overrides.index and pd.notna(overrides.loc[cohort]):
                    new.loc[index, "selected_k"] = int(overrides.loc[cohort])
    new.to_csv(path, index=False)
    return path


def update_reference_k(output_root: Path, sources: list[Path]) -> Path:
    """Create an editable reference-K table without treating literature as truth."""
    path = output_root / "reference_k.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    old_rows = old.set_index("cohort") if "cohort" in old.columns else pd.DataFrame()
    rows: list[dict] = []
    for source in sources:
        cohort = source.stem
        metadata = pd.read_csv(
            output_root / "prepared" / cohort / "preparation_metadata.csv"
        ).iloc[0]
        data_k = metadata.get("reference_class_count", np.nan)
        data_field = metadata.get("reference_column", np.nan)
        if pd.isna(data_k) or int(data_k) < 2:
            data_k = np.nan
        else:
            data_k = int(data_k)

        literature_k = 5 if cohort.upper() == "BRCA1" else np.nan
        note = (
            "Canonical PAM50 has five subtypes; the RData PAM50 column is binary "
            "and duplicates the event field, so it is not used as a data label."
            if cohort.upper() == "BRCA1"
            else (
                "Four observed CMS labels after excluding NOLBL and missing values."
                if cohort.upper() == "CRC" and not pd.isna(data_k)
                else "No subtype label is stored in this RData; add a literature/manual reference if justified."
            )
        )
        reference_k = data_k if not pd.isna(data_k) else literature_k
        reference_source = (
            "RData label" if not pd.isna(data_k)
            else ("canonical literature classification" if not pd.isna(literature_k) else "unavailable")
        )
        if not old_rows.empty and cohort in old_rows.index:
            previous = old_rows.loc[cohort]
            if isinstance(previous, pd.DataFrame):
                raise ValueError(f"Duplicate cohort rows in existing reference_k.csv: {cohort}")
            if pd.notna(previous.get("reference_k", np.nan)):
                reference_k = int(previous["reference_k"])
                reference_source = str(previous.get("reference_source", "manual override"))
                note = str(previous.get("note", note))
        rows.append({
            "cohort": cohort,
            "data_reference_field": data_field,
            "data_reference_k": data_k,
            "literature_reference_k": literature_k,
            "reference_k": reference_k,
            "reference_source": reference_source,
            "note": note,
        })
    pd.DataFrame(rows).sort_values("cohort").to_csv(path, index=False)
    return path


def load_reference_k(path: Path, cohorts: list[str]) -> dict[str, int | None]:
    if not path.exists():
        return {cohort: None for cohort in cohorts}
    table = pd.read_csv(path)
    if not {"cohort", "reference_k"}.issubset(table.columns):
        raise ValueError("reference_k.csv must contain cohort and reference_k")
    table = table.drop_duplicates("cohort", keep=False).set_index("cohort")
    mapping: dict[str, int | None] = {}
    for cohort in cohorts:
        value = table.loc[cohort, "reference_k"] if cohort in table.index else np.nan
        mapping[cohort] = None if pd.isna(value) else int(value)
    return mapping


def execute_k_selection(
    args: argparse.Namespace, sources: list[Path], output_root: Path
) -> None:
    reference_map = load_reference_k(
        output_root / "reference_k.csv", [source.stem for source in sources]
    )
    selections: list[pd.DataFrame] = []
    failures: list[dict] = []
    for source in sources:
        cohort = source.stem
        prepared = output_root / "prepared" / cohort
        task_dir = (
            output_root / "k_selection" / cohort /
            f"overlap_{args.k_selection_ratio:.1f}"
        )
        selection_path = task_dir / "cluster_number_selection" / "k_selection.csv"
        if args.force or not selection_path.exists():
            command = worker_command_base(args) + [
                "--worker-kind", "k-selection",
                "--cohort", cohort,
                "--prepared-dir", str(prepared),
                "--task-dir", str(task_dir),
                "--k-min", str(args.k_min), "--k-max", str(args.k_max),
                "--reference-k", str(reference_map[cohort] or "NA"),
            ]
            if args.force:
                command.append("--force")
            print(
                f"[{cohort}] overlap={args.k_selection_ratio:.1f} "
                "IMGF and K selection",
                flush=True,
            )
            return_code = run_isolated(
                command, output_root / "logs" / "k_selection" / f"{cohort}.log",
                args.threads,
            )
            if return_code:
                failures.append({"cohort": cohort, "return_code": return_code})
                print(f"[{cohort}] failed; see K-selection log", flush=True)
                continue
        selection = pd.read_csv(selection_path)
        selection["k_selection_overlap_ratio"] = args.k_selection_ratio
        selections.append(selection)
    if selections:
        selected_path = update_selected_k(output_root, selections)
        print(f"Review or edit selected K values: {selected_path}", flush=True)
    pd.DataFrame(failures, columns=["cohort", "return_code"]).to_csv(
        output_root / "summaries" / "k_selection_failures.csv", index=False
    )


def load_selected_k(path: Path, cohorts: list[str]) -> dict[str, int]:
    if not path.is_file():
        raise FileNotFoundError(
            f"K table is missing: {path}. Run --stage k-selection first."
        )
    table = pd.read_csv(path)
    if not {"cohort", "selected_k"}.issubset(table.columns):
        raise ValueError("selected_k.csv must contain cohort and selected_k")
    table = table.drop_duplicates("cohort", keep=False).set_index("cohort")
    missing = [cohort for cohort in cohorts if cohort not in table.index]
    if missing:
        raise ValueError(f"Selected K is missing for cohorts: {missing}")
    mapping = {cohort: int(table.loc[cohort, "selected_k"]) for cohort in cohorts}
    if any(value < 2 for value in mapping.values()):
        raise ValueError("Every selected K must be at least 2")
    return mapping


def select_pvalue_k_values(
    output_root: Path,
    analysis_root: Path,
    cohorts: list[str],
    overlap_ratio: float,
    k_min: int,
    k_max: int,
) -> tuple[dict[str, int], Path]:
    """Select the lowest-cost local minimum in [k_min, k_max]."""
    analysis_root.mkdir(parents=True, exist_ok=True)
    selected_rows: list[dict] = []
    candidate_rows: list[pd.DataFrame] = []

    for cohort in cohorts:
        score_path = (
            output_root / "k_selection" / cohort /
            f"overlap_{overlap_ratio:.1f}" / "cluster_number_selection" /
            "k_scores.csv"
        )
        if not score_path.is_file():
            raise FileNotFoundError(
                f"K score curve is missing for {cohort}: {score_path}. "
                "Run --stage k-selection at overlap 0.8 first."
            )
        scores = pd.read_csv(score_path)
        required = {"k", "separation_cost", "is_local_minimum"}
        if not required.issubset(scores.columns):
            raise ValueError(f"K score table lacks {sorted(required)}: {score_path}")
        scores["k"] = pd.to_numeric(scores["k"], errors="raise").astype(int)
        scores["separation_cost"] = pd.to_numeric(
            scores["separation_cost"], errors="raise"
        )
        local_text = scores["is_local_minimum"].astype(str).str.strip().str.lower()
        scores["is_local_minimum"] = local_text.isin({"true", "1", "yes"})
        in_range = scores[scores["k"].between(k_min, k_max)].copy()
        missing_k = set(range(k_min, k_max + 1)) - set(in_range["k"])
        if missing_k:
            raise ValueError(
                f"{cohort} K curve is missing candidate values: {sorted(missing_k)}"
            )

        fixed = FIXED_PVALUE_K.get(cohort.upper())
        if fixed is not None:
            if not k_min <= fixed <= k_max:
                raise ValueError(
                    f"Fixed {cohort} K={fixed} is outside [{k_min}, {k_max}]"
                )
            selected_frame = in_range[in_range["k"] == fixed]
            if selected_frame.empty:
                raise ValueError(f"Fixed {cohort} K={fixed} is absent from its score curve")
            selected = selected_frame.iloc[0]
            rule = "fixed_by_request"
        else:
            local = in_range[in_range["is_local_minimum"]].copy()
            if local.empty:
                raise ValueError(
                    f"{cohort} has no local minimum between K={k_min} and K={k_max}"
                )
            selected = local.sort_values(
                ["separation_cost", "k"], ascending=[True, True]
            ).iloc[0]
            rule = "lowest_separation_cost_among_local_minima"

        selected_k = int(selected["k"])
        in_range.insert(0, "cohort", cohort)
        in_range["selected"] = in_range["k"].eq(selected_k)
        in_range["selection_rule"] = rule
        candidate_rows.append(in_range)
        selected_rows.append({
            "cohort": cohort,
            "selected_k": selected_k,
            "separation_cost": float(selected["separation_cost"]),
            "is_local_minimum": bool(selected["is_local_minimum"]),
            "selection_rule": rule,
            "k_range": f"{k_min}-{k_max}",
            "source_overlap_ratio": overlap_ratio,
            "source_k_scores": project_relative(score_path),
        })

    selected_table = pd.DataFrame(selected_rows).sort_values("cohort")
    selected_path = analysis_root / "selected_k.csv"
    selected_table.to_csv(selected_path, index=False)
    pd.concat(candidate_rows, ignore_index=True).to_csv(
        analysis_root / f"k_candidates_{k_min}_to_{k_max}.csv", index=False
    )
    mapping = dict(zip(selected_table["cohort"], selected_table["selected_k"]))
    return {key: int(value) for key, value in mapping.items()}, selected_path


def read_task_result(
    cohort: str, ratio: float, method: str, clusters: int, task_dir: Path
) -> dict:
    summary_path = task_dir / "logrank_summary.csv"
    if not summary_path.exists():
        return {
            "cohort": cohort, "overlap_ratio": ratio, "method": method,
            "selected_k": clusters, "status": "failed", "global_logrank_p": np.nan,
        }
    summary = pd.read_csv(summary_path).iloc[0].to_dict()
    return {
        "cohort": cohort, "overlap_ratio": ratio, "method": method,
        "selected_k": clusters, "status": "success", **summary,
    }


def execute_survival(
    args: argparse.Namespace, sources: list[Path], output_root: Path
) -> None:
    cohorts = [source.stem for source in sources]
    cluster_map = load_selected_k(output_root / "selected_k.csv", cohorts)
    rows: list[dict] = []
    for source in sources:
        cohort = source.stem
        clusters = cluster_map[cohort]
        prepared = output_root / "prepared" / cohort
        for ratio in args.ratios:
            ratio_root = output_root / "survival" / cohort / f"overlap_{ratio:.1f}"
            for method in args.methods:
                task_dir = ratio_root / method
                summary_path = task_dir / "logrank_summary.csv"
                if args.force or not summary_path.exists():
                    command = worker_command_base(args) + [
                        "--worker-kind", "survival",
                        "--cohort", cohort,
                        "--prepared-dir", str(prepared),
                        "--ratio-root", str(ratio_root),
                        "--task-dir", str(task_dir),
                        "--ratio", str(ratio),
                        "--method", method,
                        "--clusters", str(clusters),
                    ]
                    if args.force:
                        command.append("--force")
                    print(
                        f"[{cohort}] overlap={ratio:.1f}, K={clusters}, method={method}",
                        flush=True,
                    )
                    return_code = run_isolated(
                        command,
                        output_root / "logs" / "survival" / cohort /
                        f"overlap_{ratio:.1f}_{method}.log",
                        args.threads,
                    )
                    if return_code:
                        print(f"[{cohort}/{ratio:.1f}/{method}] failed", flush=True)
                rows.append(read_task_result(cohort, ratio, method, clusters, task_dir))

    summary_dir = output_root / "summaries"
    summary_dir.mkdir(parents=True, exist_ok=True)
    long_table = pd.DataFrame(rows).sort_values(["cohort", "overlap_ratio", "method"])
    long_table.to_csv(summary_dir / "survival_pvalues_long.csv", index=False)
    successful = long_table[long_table["status"] == "success"]
    if not successful.empty:
        wide = successful.pivot(
            index=["cohort", "overlap_ratio", "selected_k"],
            columns="method", values="global_logrank_p",
        ).reset_index()
        wide.to_csv(summary_dir / "survival_pvalues_wide.csv", index=False)
    print(f"Survival comparison summary: {summary_dir}", flush=True)


def execute_plot_free_pvalues(
    args: argparse.Namespace,
    sources: list[Path],
    output_root: Path,
    methods: list[str],
    analysis_subdir: str,
    filename_prefix: str,
) -> None:
    """Run each method once per cohort/overlap/K combination, without plots."""
    cohorts = [source.stem for source in sources]
    analysis_root = output_root / analysis_subdir
    cluster_map, selected_path = select_pvalue_k_values(
        output_root, analysis_root, cohorts,
        args.k_selection_ratio, args.k_min, args.k_max,
    )
    rows: list[dict] = []
    for source in sources:
        cohort = source.stem
        clusters = cluster_map[cohort]
        prepared = output_root / "prepared" / cohort
        for ratio in args.ratios:
            ratio_root = analysis_root / "runs" / cohort / f"overlap_{ratio:.1f}"


            k_root = ratio_root / f"K_{clusters}"
            for method in methods:
                task_dir = k_root / method
                summary_path = task_dir / "logrank_summary.csv"
                if args.force or not summary_path.exists():
                    command = worker_command_base(args) + [
                        "--worker-kind", "pvalue",
                        "--cohort", cohort,
                        "--prepared-dir", str(prepared),
                        "--ratio-root", str(ratio_root),
                        "--task-dir", str(task_dir),
                        "--ratio", str(ratio),
                        "--method", method,
                        "--clusters", str(clusters),
                    ]
                    if args.force:
                        command.append("--force")
                    print(
                        f"[{cohort}] overlap={ratio:.1f}, K={clusters}, "
                        f"method={method}, p-value only",
                        flush=True,
                    )
                    return_code = run_isolated(
                        command,
                        analysis_root / "logs" / cohort /
                        f"overlap_{ratio:.1f}_K_{clusters}_{method}.log",
                        args.threads,
                    )
                    if return_code:
                        print(f"[{cohort}/{ratio:.1f}/{method}] failed", flush=True)
                else:
                    print(
                        f"[{cohort}] overlap={ratio:.1f}, K={clusters}, "
                        f"method={method}: cached result reused",
                        flush=True,
                    )
                rows.append(read_task_result(cohort, ratio, method, clusters, task_dir))

    long_table = pd.DataFrame(rows).sort_values(
        ["cohort", "method", "overlap_ratio"]
    )
    long_output = long_table[
        [
            "cohort", "selected_k", "method", "overlap_ratio",
            "global_logrank_p", "status",
        ]
    ]
    long_path = analysis_root / f"{filename_prefix}_logrank_pvalues_long.csv"
    long_output.to_csv(long_path, index=False)

    pvalues = long_output.pivot(
        index=["cohort", "selected_k", "method"],
        columns="overlap_ratio",
        values="global_logrank_p",
    ).reset_index()
    pvalues.columns = [
        f"p_overlap_{column:.1f}" if isinstance(column, (float, np.floating))
        else str(column)
        for column in pvalues.columns
    ]
    expected_columns = [
        "cohort", "selected_k", "method",
        *(f"p_overlap_{ratio:.1f}" for ratio in args.ratios),
    ]
    for column in expected_columns:
        if column not in pvalues.columns:
            pvalues[column] = np.nan
    pvalues = pvalues[expected_columns].sort_values(["cohort", "method"])
    final_path = analysis_root / f"{filename_prefix}_logrank_pvalues.csv"
    pvalues.to_csv(final_path, index=False)
    print(f"Selected K table: {selected_path}", flush=True)
    print(f"Log-rank p-value table: {final_path}", flush=True)


def execute_imgf_pvalues(
    args: argparse.Namespace, sources: list[Path], output_root: Path
) -> None:
    execute_plot_free_pvalues(
        args, sources, output_root, ["IMGF"],
        IMGF_PVALUE_SUBDIR, "imgf",
    )


def execute_pvalue_comparison(
    args: argparse.Namespace, sources: list[Path], output_root: Path
) -> None:
    execute_plot_free_pvalues(
        args, sources, output_root, list(args.methods),
        PVALUE_COMPARISON_SUBDIR, "method_comparison",
    )


def write_experiment_manifest(args: argparse.Namespace, sources: list[Path], root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "summaries").mkdir(parents=True, exist_ok=True)
    payload = {
        "data_directory": str(args.data_dir.resolve()),
        "cohorts": [path.stem for path in sources],
        "rdata_files": [str(path.resolve()) for path in sources],
        "output_root": str(root.resolve()),
        "stages": {
            "k_selection": "fixed overlap mask -> IMGF -> second affs union graph -> es.num.graph -> local minimum",
            "survival": "fixed selected K -> overlap masks -> four methods -> global log-rank p",
            "imgf_pvalues": "existing overlap-0.8 K curves -> K in requested range -> one complete IMGF run per requested overlap -> global log-rank p only",
            "pvalues": "existing overlap-0.8 K curves -> K in requested range -> each selected method once per cohort and overlap -> global log-rank p only",
        },
        "parameters": {
            "top_features_per_modality": args.top_features,
            "candidate_k": [args.k_min, args.k_max],
            "k_selection_overlap_ratio": args.k_selection_ratio,
            "overlap_ratios": args.ratios,
            "methods": ["IMGF"] if args.stage == "imgf-pvalues" else args.methods,
            "fixed_pvalue_k": FIXED_PVALUE_K,
            "seed": args.seed,
            "fusion_iterations": args.iterations,
            "fusion_knn": args.fusion_knn,
            "dm_components": args.dm_components,
            "integrao_epochs": args.integrao_epochs,
        },
    }
    write_json(root / "experiment_manifest.json", payload)


def run_parent(args: argparse.Namespace) -> None:
    data_dir = args.data_dir.resolve()
    output_root = args.output_root.resolve()
    sources = resolve_sources(data_dir, args.cohorts)
    write_experiment_manifest(args, sources, output_root)

    prepared_sources: list[Path] = []
    for source in sources:
        cohort = source.stem
        print(f"[{cohort}] preparing top-variable features and survival data", flush=True)
        try:
            prepare_cohort(
                source,
                output_root / "prepared" / cohort,
                args.top_features,
                args.rscript,
                output_root / "logs" / "preparation" / f"{cohort}.log",
                args.force,
            )
            prepared_sources.append(source)
        except Exception as exc:
            print(f"[{cohort}] preparation failed: {exc}", flush=True)
    if not prepared_sources:
        raise RuntimeError("No cohort was prepared successfully")

    reference_path = update_reference_k(output_root, prepared_sources)
    print(f"Reference K table: {reference_path}", flush=True)

    if args.stage in ("k-selection", "all"):
        execute_k_selection(args, prepared_sources, output_root)
    if args.stage in ("survival", "all"):
        execute_survival(args, prepared_sources, output_root)
    if args.stage == "imgf-pvalues":
        execute_imgf_pvalues(args, prepared_sources, output_root)
    if args.stage == "pvalues":
        execute_pvalue_comparison(args, prepared_sources, output_root)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fixed-overlap K selection followed by pan-cancer survival comparison."
    )
    parser.add_argument(
        "--stage",
        choices=(
            "prepare", "k-selection", "survival", "imgf-pvalues", "pvalues", "all"
        ),
        default="prepare",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("D:/Mysoftware/R/data"))
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cohorts", nargs="+", help="RData stems; default uses every RData file")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--ratios", nargs="+", type=float, default=[0.4, 0.6, 0.8])
    parser.add_argument("--top-features", type=int, default=2000)
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=15)
    parser.add_argument("--k-selection-ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--fusion-knn", type=int, default=20)
    parser.add_argument("--dm-components", type=int, default=3)
    parser.add_argument("--kmeans-n-init", type=int, default=50)
    parser.add_argument("--integrao-epochs", type=int, default=1000)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--msne-k", type=int, default=20)
    parser.add_argument("--msne-num-walks", type=int, default=40)
    parser.add_argument("--msne-walk-length", type=int, default=18)
    parser.add_argument("--msne-embed-size", type=int, default=60)
    parser.add_argument("--msne-window-size", type=int, default=10)
    parser.add_argument("--rscript", type=Path, default=Path("D:/Mysoftware/R/R-4.3.1/bin/Rscript.exe"))
    parser.add_argument("--force", action="store_true", help="Recompute and replace this experiment's artifacts")

    parser.add_argument(
        "--worker-kind", choices=("k-selection", "survival", "pvalue"),
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--cohort", help=argparse.SUPPRESS)
    parser.add_argument("--prepared-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--task-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--ratio-root", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--ratio", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--method", choices=METHODS, help=argparse.SUPPRESS)
    parser.add_argument("--clusters", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--reference-k", help=argparse.SUPPRESS)
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.top_features < 1:
        raise ValueError("--top-features must be positive")
    if args.k_min < 2 or args.k_max <= args.k_min:
        raise ValueError("Require 2 <= --k-min < --k-max")
    if not 0 < args.k_selection_ratio <= 1:
        raise ValueError("--k-selection-ratio must be in (0, 1]")
    if any(not 0 < ratio <= 1 for ratio in args.ratios):
        raise ValueError("Every overlap ratio must be in (0, 1]")
    if len(set(args.ratios)) != len(args.ratios):
        raise ValueError("Overlap ratios must be unique")
    if len(set(args.methods)) != len(args.methods):
        raise ValueError("Methods must be unique")
    if not args.rscript.is_file():
        raise FileNotFoundError(f"Rscript was not found: {args.rscript}")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    validate_args(args)
    os.chdir(ROOT)
    if args.worker_kind == "k-selection":
        run_k_selection_worker(args)
    elif args.worker_kind == "survival":
        run_survival_worker(args)
    elif args.worker_kind == "pvalue":
        run_survival_worker(args, pvalue_only=True)
    else:
        run_parent(args)


if __name__ == "__main__":
    main()
