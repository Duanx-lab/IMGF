"""Update the survival comparison with proxy-ID CRC data."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import run_pancancer_survival_comparison as benchmark  # noqa: E402
from real_cohort_analysis import (  # noqa: E402
    load_crc,
    select_variable_features,
    validate_inputs,
)


METHODS = ("IMGF", "IntegrAO", "MSNE", "NEMO")
RATIOS = (0.4, 0.6, 0.8)
CLUSTERS = 4
OUTPUT_ROOT = (
    ROOT / "pancancer_survival_comparison" /
    "pvalue_only_comparison_crc_self_id"
)
BASE_TABLE = (
    ROOT / "pancancer_survival_comparison" / "pvalue_only_comparison" /
    "method_comparison_logrank_pvalues.csv"
)


def normalize_event(values: pd.Series) -> pd.Series:
    text = values.astype("string").str.strip().str.casefold()
    numeric = pd.to_numeric(text, errors="coerce")
    numeric.loc[text.isin({"dead", "deceased", "death", "event", "yes", "true"})] = 1
    numeric.loc[text.isin({"alive", "living", "censored", "no", "false"})] = 0
    numeric.loc[~numeric.isin([0, 1])] = np.nan
    return numeric


def prepare_proxy_crc(force: bool) -> Path:
    prepared = OUTPUT_ROOT / "prepared" / "CRC"
    expected = benchmark.expected_prepared_files(prepared)
    if not force and all(path.is_file() for path in expected):
        return prepared
    if force and prepared.exists():
        shutil.rmtree(prepared)
    prepared.mkdir(parents=True, exist_ok=True)

    config_path = ROOT / "CRC" / "config" / "default.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    omics, clinical, reference, source_info = load_crc(config)
    audit = validate_inputs(omics, clinical, reference, list(benchmark.MODALITIES))
    selected = select_variable_features(
        omics, list(benchmark.MODALITIES), 2000, prepared
    )

    survival = pd.DataFrame({
        "sample_id": clinical.index.astype(str),
        "time": pd.to_numeric(clinical["futime"], errors="coerce").to_numpy(),
        "event": normalize_event(clinical["fustat"]).to_numpy(),
    })
    survival.to_csv(prepared / "survival.csv", index=False)
    pd.DataFrame({
        "sample_id": reference.index.astype(str),
        "reference_class": reference.astype("string").to_numpy(),
    }).to_csv(prepared / "reference_labels.csv", index=False)

    metadata = pd.DataFrame([
        {"field": "cohort", "value": "CRC"},
        {"field": "sample_id_strategy", "value": source_info["sample_id_strategy"]},
        {"field": "samples", "value": len(survival)},
        {"field": "top_variable_features", "value": 2000},
        {"field": "source", "value": "standalone CRC CSV tables"},
    ])
    metadata.to_csv(prepared / "preparation_metadata.csv", index=False)

    preparation_audit = {
        "sample_id_strategy": source_info["sample_id_strategy"],
        "source_files": [str(path.resolve()) for path in source_info["source_files"]],
        "modalities": audit["modalities"],
        "clinical": audit["clinical"],
        "selected_shapes": {
            name: [int(frame.shape[0]), int(frame.shape[1])]
            for name, frame in selected.items()
        },
    }
    (prepared / "preparation_audit.json").write_text(
        json.dumps(preparation_audit, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    missing = [path for path in expected if not path.is_file()]
    if missing:
        raise RuntimeError(f"Proxy-ID preparation did not create: {missing}")
    return prepared


def worker_command(
    prepared: Path,
    ratio_root: Path,
    task_dir: Path,
    ratio: float,
    method: str,
    force: bool,
) -> list[str]:
    command = [
        sys.executable, "-B", str(ROOT / "run_pancancer_survival_comparison.py"),
        "--worker-kind", "pvalue",
        "--cohort", "CRC",
        "--prepared-dir", str(prepared),
        "--ratio-root", str(ratio_root),
        "--task-dir", str(task_dir),
        "--ratio", str(ratio),
        "--method", method,
        "--clusters", str(CLUSTERS),
        "--rscript", "D:/Mysoftware/R/R-4.3.1/bin/Rscript.exe",
        "--seed", "42",
        "--iterations", "5",
        "--fusion-knn", "20",
        "--dm-components", "3",
        "--k-selection-ratio", "0.8",
        "--kmeans-n-init", "50",
        "--integrao-epochs", "1000",
        "--threads", "2",
        "--msne-k", "20",
        "--msne-num-walks", "40",
        "--msne-walk-length", "18",
        "--msne-embed-size", "60",
        "--msne-window-size", "10",
    ]
    if force:
        command.append("--force")
    return command


def run_crc_methods(prepared: Path, force: bool) -> pd.DataFrame:
    rows: list[dict] = []
    for ratio in RATIOS:
        ratio_root = OUTPUT_ROOT / "runs" / "CRC" / f"overlap_{ratio:.1f}"
        for method in METHODS:
            task_dir = ratio_root / f"K_{CLUSTERS}" / method
            summary_path = task_dir / "logrank_summary.csv"
            if force or not summary_path.is_file():
                print(
                    f"[CRC proxy IDs] overlap={ratio:.1f}, K={CLUSTERS}, "
                    f"method={method}",
                    flush=True,
                )
                command = worker_command(
                    prepared, ratio_root, task_dir, ratio, method, force
                )
                return_code = benchmark.run_isolated(
                    command,
                    OUTPUT_ROOT / "logs" / "CRC" /
                    f"overlap_{ratio:.1f}_K_{CLUSTERS}_{method}.log",
                    threads=2,
                )
                if return_code:
                    raise subprocess.CalledProcessError(return_code, command)
            else:
                print(
                    f"[CRC proxy IDs] overlap={ratio:.1f}, K={CLUSTERS}, "
                    f"method={method}: cached result reused",
                    flush=True,
                )
            result = benchmark.read_task_result(
                "CRC", ratio, method, CLUSTERS, task_dir
            )
            if result["status"] != "success":
                raise RuntimeError(
                    f"Missing successful result for CRC/{ratio:.1f}/{method}"
                )
            rows.append(result)
    return pd.DataFrame(rows)


def assemble_tables(crc_long: pd.DataFrame) -> Path:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    long_columns = [
        "cohort", "selected_k", "method", "overlap_ratio",
        "global_logrank_p", "status",
    ]
    crc_long = crc_long[long_columns].sort_values(["method", "overlap_ratio"])
    crc_long.to_csv(
        OUTPUT_ROOT / "crc_self_id_logrank_pvalues_long.csv", index=False
    )

    crc_wide = crc_long.pivot(
        index=["cohort", "selected_k", "method"],
        columns="overlap_ratio", values="global_logrank_p",
    ).reset_index()
    crc_wide.columns = [
        f"p_overlap_{column:.1f}" if isinstance(column, (float, np.floating))
        else str(column)
        for column in crc_wide.columns
    ]



    base = pd.read_csv(BASE_TABLE, dtype=str, keep_default_na=False)
    if len(base) != 40 or (base["cohort"] == "CRC").sum() != len(METHODS):
        raise ValueError("The reviewed ten-cohort table has an unexpected structure")
    combined = pd.concat(
        [base.loc[base["cohort"] != "CRC"], crc_wide], ignore_index=True
    ).sort_values(["cohort", "method"])
    output = OUTPUT_ROOT / "method_comparison_logrank_pvalues_crc_self_id.csv"
    combined.to_csv(output, index=False)

    provenance = {
        "base_table": str(BASE_TABLE.resolve()),
        "replacement": "CRC only",
        "crc_sample_id_strategy": "CRC_0001 through CRC_0297 in source row order",
        "crc_source": "standalone CRC CSV tables without patient ID columns",
        "crc_k": CLUSTERS,
        "overlap_ratios": list(RATIOS),
        "methods": list(METHODS),
        "other_nine_cohorts": "copied unchanged from the reviewed ten-cohort table",
    }
    (OUTPUT_ROOT / "provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return output


def plot_table(table: Path) -> None:
    output_prefix = (
        OUTPUT_ROOT / "figures" /
        "method_comparison_logrank_bars_crc_self_id"
    )



    table_argument = str(table.resolve().relative_to(ROOT.resolve()))
    output_argument = str(output_prefix.resolve().relative_to(ROOT.resolve()))
    command = [
        "D:/Mysoftware/R/R-4.3.1/bin/Rscript.exe", "--vanilla",
        "src/plot_pancancer_pvalue_comparison.R",
        table_argument, output_argument,
    ]
    completed = subprocess.run(command, cwd=ROOT, check=False)
    if completed.returncode:
        raise subprocess.CalledProcessError(completed.returncode, command)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=("all", "prepare", "run", "plot"), default="all"
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)

    prepared = prepare_proxy_crc(force=args.force and args.stage in {"all", "prepare"})
    if args.stage == "prepare":
        print(f"Prepared proxy-ID CRC data: {prepared}", flush=True)
        return

    table = OUTPUT_ROOT / "method_comparison_logrank_pvalues_crc_self_id.csv"
    if args.stage in {"all", "run"}:
        crc_long = run_crc_methods(prepared, force=args.force)
        table = assemble_tables(crc_long)
        print(f"Updated comparison table: {table}", flush=True)
    if args.stage in {"all", "plot"}:
        if not table.is_file():
            raise FileNotFoundError(f"Run --stage run before plotting: {table}")
        plot_table(table)
        print(f"Figure directory: {OUTPUT_ROOT / 'figures'}", flush=True)


if __name__ == "__main__":
    main()
