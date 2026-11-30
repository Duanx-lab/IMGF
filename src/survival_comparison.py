"""Local-input preparation and workers for the formal survival comparison."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/vendor")]
from pipeline import predict

METHODS = ("IMGF", "IntegrAO", "MSNE", "NEMO")
MODALITIES = ("mRNA", "Methylation", "miRNA")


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


def run_survival_worker(args: argparse.Namespace) -> None:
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

    command = [
        str(args.rscript.resolve()), "--vanilla", "src/survival_logrank_pvalue_only.R",
        project_relative(task_dir / "survival_table.csv"),
        project_relative(task_dir / "logrank_summary.csv"),
    ]
    log_path = task_dir / "logrank_pvalue.log"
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


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rscript", type=Path, default=Path("D:/Mysoftware/R/R-4.3.1/bin/Rscript.exe"))
    for name, default in {"seed": 42, "iterations": 5, "fusion-knn": 20, "dm-components": 3,
                          "kmeans-n-init": 50, "integrao-epochs": 1000, "threads": 2,
                          "msne-k": 20, "msne-num-walks": 40, "msne-walk-length": 18,
                          "msne-embed-size": 60, "msne-window-size": 10}.items():
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--worker-kind", choices=["pvalue"])
    parser.add_argument("--cohort")
    for name in ("prepared-dir", "task-dir", "ratio-root"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--ratio", type=float)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--clusters", type=int)
    parser.set_defaults(force=False)
    return parser


def prepare_crc(directory: Path, config_path: Path) -> None:
    if all(p.is_file() for p in expected_prepared_files(directory)):
        return
    from real_cohort_analysis import load_crc, select_variable_features, validate_inputs
    config = json.loads(config_path.read_text(encoding="utf-8"))
    omics, clinical, reference, source = load_crc(config)
    validate_inputs(omics, clinical, reference, list(MODALITIES))
    directory.mkdir(parents=True, exist_ok=True)
    select_variable_features(omics, list(MODALITIES), 2000, directory)
    pd.DataFrame({
        "sample_id": clinical.index.astype(str),
        "time": pd.to_numeric(clinical["futime"], errors="coerce").to_numpy(),
        "event": normalize_event(clinical["fustat"]).to_numpy(),
    }).to_csv(directory / "survival.csv", index=False)
    pd.DataFrame({"sample_id": reference.index.astype(str),
                  "reference_class": reference.astype("string").to_numpy()}).to_csv(
        directory / "reference_labels.csv", index=False)
    pd.DataFrame([{"cohort": "CRC", "samples": len(clinical),
                   "source": "standalone CRC CSV tables", "top_variable_features": 2000}]).to_csv(
        directory / "preparation_metadata.csv", index=False)


def normalize_event(values: pd.Series) -> pd.Series:
    text = values.astype("string").str.strip().str.casefold()
    numeric = pd.to_numeric(text, errors="coerce")
    numeric.loc[text.isin({"dead", "deceased", "death", "event", "yes", "true"})] = 1
    numeric.loc[text.isin({"alive", "living", "censored", "no", "false"})] = 0
    numeric.loc[~numeric.isin([0, 1])] = np.nan
    return numeric


if __name__ == "__main__":
    os.chdir(ROOT)
    run_survival_worker(build_parser().parse_args())
