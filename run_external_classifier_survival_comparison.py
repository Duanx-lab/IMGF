"""Compare external survival predictions across classifiers."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "external_classifier_survival_comparison"
CLASSIFIERS = ("RF", "SVM", "XGBoost", "MLP", "KNN")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def safe_print(line: str) -> None:
    encoding = sys.stdout.encoding or "utf-8"
    print(
        line.encode(encoding, errors="replace").decode(encoding, errors="replace"),
        end="",
        flush=True,
    )


def model_paths(output_root: Path, cohort: str, classifier: str) -> dict[str, Path]:
    model_root = output_root / cohort / classifier
    return {
        "root": model_root,
        "config": model_root / "effective_config.json",
        "results": model_root / "results",
        "figures": model_root / "figures",
        "logs": model_root / "logs",
        "reports": model_root / "reports",
    }


def build_config(
    cohort: str, classifier: str, output_root: Path
) -> tuple[dict, dict[str, Path]]:
    paths = model_paths(output_root, cohort, classifier)
    base_path = ROOT / cohort / "config" / "downstream.json"
    config = deepcopy(read_json(base_path))
    if cohort == "BRCA":
        config["external_validation"]["classifier"] = classifier
        config["external_validation"]["classifier_selection"] = {
            "selection": "Controlled classifier sensitivity comparison; external survival outcomes do not select the formal model",
            "evaluated_classifier": classifier,
        }
        config["output"] = {
            "results_dir": str(paths["results"]),
            "figures_dir": str(paths["figures"]),
            "logs_dir": str(paths["logs"]),
            "reports_dir": str(paths["reports"]),
        }
    else:
        config["external_validation"]["selected_classifier"] = classifier
        config["output"] = {
            "data_dir": str(output_root / cohort / "shared_data"),
            "results_dir": str(paths["results"]),
            "figures_dir": str(paths["figures"]),
            "logs_dir": str(paths["logs"]),
            "reports_dir": str(paths["reports"]),
        }
    return config, paths


def prepare_crc_classifier_metrics(paths: dict[str, Path]) -> None:
    source = ROOT / "CRC" / "results" / "downstream" / "classifiers" / "classifier_metrics.csv"
    if not source.is_file():
        raise FileNotFoundError(
            "CRC classifier metrics are missing; run the CRC classifiers stage first: "
            f"{source}"
        )
    target = paths["results"] / "classifiers" / "classifier_metrics.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def run_subprocess(
    cohort: str, config_path: Path, log_path: Path, *, dry_run: bool
) -> None:
    script = ROOT / "src" / (
        "brca_downstream.py" if cohort == "BRCA" else "crc_downstream.py"
    )
    command = [
        sys.executable,
        "-B",
        str(script),
        "--config",
        str(config_path),
        "--stage",
        "external",
    ]
    if dry_run:
        print("[dry-run] " + subprocess.list2cmdline(command), flush=True)
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update(
        {
            "PYTHONIOENCODING": "utf-8",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
    )
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=environment,
        )
        assert process.stdout is not None
        for line in process.stdout:
            log.write(line)
            log.flush()
            safe_print(line)
        return_code = process.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)


def output_files(cohort: str, paths: dict[str, Path]) -> dict[str, Path]:
    result = paths["results"] / "external_validation"
    figure = paths["figures"] / "external_validation"
    if cohort == "BRCA":
        return {
            "summary": result / "summary.json",
            "predictions": result / "metabric_predictions.csv",
            "survival": result / "metabric_dfs_table.csv",
            "curve": figure / "metabric_dfs_kaplan_meier.pdf",
        }
    return {
        "summary": result / "summary.json",
        "predictions": result / "gse39582_predictions.csv",
        "survival": result / "gse39582_os_table.csv",
        "curve": figure / "gse39582_os_kaplan_meier.pdf",
    }


def completed(cohort: str, paths: dict[str, Path]) -> bool:
    files = output_files(cohort, paths)
    if not all(path.is_file() for path in files.values()):
        return False
    return read_json(files["summary"]).get("status") == "success"


def retain_survival_pdf_only(paths: dict[str, Path], curve_path: Path) -> None:
    figures = paths["figures"]
    if not figures.exists():
        return
    resolved_curve = curve_path.resolve()
    for entry in figures.rglob("*"):
        if entry.is_file() and entry.resolve() != resolved_curve:
            entry.unlink()


def collect_result(
    cohort: str,
    classifier: str,
    paths: dict[str, Path],
    curves_dir: Path,
) -> tuple[dict, list[dict]]:
    files = output_files(cohort, paths)
    summary = read_json(files["summary"])
    predictions = pd.read_csv(files["predictions"])
    survival = pd.read_csv(files["survival"])
    curve_name = (
        f"BRCA_{classifier}_METABRIC_DFS.pdf"
        if cohort == "BRCA"
        else f"CRC_{classifier}_GSE39582_OS.pdf"
    )
    curves_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(files["curve"], curves_dir / curve_name)
    retain_survival_pdf_only(paths, files["curve"])

    expected_clusters = 5 if cohort == "BRCA" else 4
    time_column = "dfs_month" if cohort == "BRCA" else "os_time_month"
    event_column = "dfs_event" if cohort == "BRCA" else "os_event"
    group_rows: list[dict] = []
    for cluster in range(1, expected_clusters + 1):
        predicted_count = int((predictions["predicted_cluster"] == cluster).sum())
        subset = survival[survival["predicted_cluster"] == cluster]
        group_rows.append(
            {
                "cohort": cohort,
                "classifier": classifier,
                "cluster": cluster,
                "predicted_samples": predicted_count,
                "survival_samples": int(len(subset)),
                "events": int(pd.to_numeric(subset[event_column], errors="coerce").sum()),
                "maximum_follow_up": (
                    float(pd.to_numeric(subset[time_column], errors="coerce").max())
                    if len(subset) else None
                ),
            }
        )
    populated = int((predictions["predicted_cluster"].value_counts() > 0).sum())
    row = {
        "cohort": cohort,
        "classifier": classifier,
        "status": summary.get("status"),
        "external_cohort": "METABRIC" if cohort == "BRCA" else "GSE39582",
        "endpoint": "DFS" if cohort == "BRCA" else "OS",
        "samples": summary.get("samples"),
        "survival_samples": summary.get("survival_samples"),
        "events": summary.get("events"),
        "populated_clusters": populated,
        "expected_clusters": expected_clusters,
        "global_logrank_p": summary.get("global_logrank_p"),
        "curve_pdf": str((curves_dir / curve_name).resolve()),
    }
    return row, group_rows


def write_readme(output_root: Path) -> None:
    content = """# External-cohort classifier survival comparison

Survival curves for external patient assignments predicted by RF, SVM, XGBoost, MLP and KNN.

- BRCA uses the formal K=5 labels for training and METABRIC mRNA for DFS validation.
- CRC uses the formal K=4 labels for training and GSE39582 mRNA for OS validation.
- All classifiers share the training labels, external patients, feature selection, DM dimensions, random seed and survival truncation settings.
- `survival_curves` contains the final survival PDFs.
- `classifier_survival_summary.csv` records global log-rank P-values.
- `classifier_cluster_counts.csv` records patient and event counts by predicted cluster.
- `BRCA` and `CRC` contain the run configurations, result tables and logs.

These classifier sensitivity runs do not overwrite the formal external validation results.
"""
    (output_root / "README.md").write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run BRCA/CRC external survival validation with every supported "
            "classifier and collect the PDF curves in one directory."
        )
    )
    parser.add_argument("--cohort", choices=("all", "BRCA", "CRC"), default="all")
    parser.add_argument(
        "--classifiers",
        nargs="+",
        choices=CLASSIFIERS,
        default=list(CLASSIFIERS),
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    output_root = args.output_dir.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    write_readme(output_root)
    cohorts = ("BRCA", "CRC") if args.cohort == "all" else (args.cohort,)
    summary_rows: list[dict] = []
    group_rows: list[dict] = []
    failures: list[str] = []
    curves_dir = output_root / "survival_curves"

    for cohort in cohorts:
        for classifier in args.classifiers:
            config, paths = build_config(cohort, classifier, output_root)
            if args.force and paths["root"].exists():
                shutil.rmtree(paths["root"])
                config, paths = build_config(cohort, classifier, output_root)
            for name in ("root", "results", "figures", "logs", "reports"):
                paths[name].mkdir(parents=True, exist_ok=True)
            write_json(paths["config"], config)
            if cohort == "CRC":
                prepare_crc_classifier_metrics(paths)
            print(f"[{cohort}] {classifier}: " + ("checking" if args.dry_run else "running"), flush=True)
            try:
                if not completed(cohort, paths) or args.force:
                    run_subprocess(
                        cohort,
                        paths["config"],
                        paths["logs"] / "external_validation.log",
                        dry_run=args.dry_run,
                    )
                else:
                    print(f"[{cohort}] {classifier}: cached", flush=True)
                if not args.dry_run:
                    row, groups = collect_result(
                        cohort, classifier, paths, curves_dir
                    )
                    summary_rows.append(row)
                    group_rows.extend(groups)
            except Exception as error:
                failures.append(f"{cohort}/{classifier}: {error}")
                summary_rows.append(
                    {
                        "cohort": cohort,
                        "classifier": classifier,
                        "status": "failed",
                        "error": str(error),
                    }
                )
                print(f"[{cohort}] {classifier}: failed: {error}", flush=True)

    if not args.dry_run:
        pd.DataFrame(summary_rows).to_csv(
            output_root / "classifier_survival_summary.csv", index=False
        )
        pd.DataFrame(group_rows).to_csv(
            output_root / "classifier_cluster_counts.csv", index=False
        )
        write_json(
            output_root / "run_status.json",
            {
                "status": "partial" if failures else "success",
                "cohorts": list(cohorts),
                "classifiers": list(args.classifiers),
                "failures": failures,
            },
        )
    if failures:
        raise RuntimeError("Some classifier runs failed: " + "; ".join(failures))


if __name__ == "__main__":
    main()
