"""Run the adopted six-cohort survival comparison from local input data."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent
COHORTS = ("ACC", "BRCA1", "CRC", "GBM", "CGGA_LGG", "HNSC")
METHODS = ("IMGF", "MSNE", "NEMO")
RATIOS = (0.4, 0.5, 0.6, 0.7)


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if tuple(config["cohorts"]) != COHORTS or tuple(config["methods"]) != METHODS or tuple(config["ratios"]) != RATIOS:
        raise ValueError("The comparison requires the adopted six cohorts, three methods and four overlap ratios.")
    if config["selected_k"] != dict(zip(COHORTS, (8, 5, 4, 6, 5, 6))):
        raise ValueError("Formal K values differ from the reviewed protocol.")
    return config


def assemble(rows: list[dict], config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = pd.DataFrame(rows)
    expected = {(cohort, ratio, method) for cohort in COHORTS for ratio in RATIOS for method in METHODS}
    if len(data) != len(expected) or set(zip(data.cohort, data.overlap_ratio, data.method)) != expected:
        raise ValueError(f"All {len(expected)} unique cohort/overlap/method results are required.")
    p = pd.to_numeric(data.global_logrank_p, errors="raise")
    if not p.map(lambda value: math.isfinite(value) and 0 < value <= 1).all():
        raise ValueError("Every log-rank P value must be finite and in (0,1].")
    if not data.apply(lambda row: int(row.selected_k) == config["selected_k"][row.cohort], axis=1).all():
        raise ValueError("A result has a different K from the frozen protocol.")
    data["neg_log10_p"] = p.map(lambda value: -math.log10(value))
    wide = data.pivot(index=["cohort", "selected_k", "method"], columns="overlap_ratio", values="global_logrank_p").reset_index()
    wide.columns = [f"p_overlap_{column:.1f}" if isinstance(column, (int, float)) else column for column in wide.columns]
    order = {(cohort, method): i * len(METHODS) + j for i, cohort in enumerate(COHORTS) for j, method in enumerate(METHODS)}
    wide = wide.iloc[sorted(range(len(wide)), key=lambda i: order[(wide.iloc[i].cohort, wide.iloc[i].method)])]
    return data, wide


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "pvalues", "assemble", "all"), default="all")
    parser.add_argument("--config", type=Path, default=ROOT / "config/formal_survival_comparison.json")
    parser.add_argument("--output-root", type=Path, default=ROOT / "formal_survival_comparison")
    parser.add_argument("--prepared-root", type=Path, help="Use <directory>/<cohort> instead of configured prepared paths.")
    parser.add_argument("--prepared-map", type=Path, help="JSON object mapping cohort names to prepared directories.")
    parser.add_argument("--data-dir", type=Path, default=Path("D:/Mysoftware/R/data"))
    parser.add_argument("--rscript", type=Path, default=Path("D:/Mysoftware/R/R-4.3.1/bin/Rscript.exe"))
    parser.add_argument("--dry-run", action="store_true", help="Describe the frozen protocol without fitting or writing results.")
    args = parser.parse_args()
    config = load_config(args.config)
    prepared = {name: (ROOT / config["prepared_paths"][name]).resolve() for name in COHORTS}
    if args.prepared_root:
        prepared = {name: (args.prepared_root / name).resolve() for name in COHORTS}
    if args.prepared_map:
        overrides = json.loads(args.prepared_map.read_text(encoding="utf-8"))
        if set(overrides) - set(COHORTS):
            raise ValueError("Prepared-path overrides contain an unrecognized cohort.")
        prepared.update({name: (ROOT / path).resolve() for name, path in overrides.items()})
    if args.dry_run:
        print(json.dumps({"cohorts": COHORTS, "selected_k": config["selected_k"], "ratios": RATIOS,
                          "methods": METHODS, "tasks": len(COHORTS) * len(RATIOS) * len(METHODS), "prepared": {n: str(p) for n, p in prepared.items()},
                          "stage": args.stage, "model_fitting": False}, indent=2))
        return
    sys.path.insert(0, str(ROOT / "src"))
    import survival_comparison as benchmark
    settings = benchmark.build_parser().parse_args([])
    for name in ("seed", "iterations", "fusion_knn", "dm_components", "kmeans_n_init", "threads"):
        setattr(settings, name, config[name])
    settings.rscript = args.rscript.resolve()
    for name, value in config["msne"].items():
        setattr(settings, "msne_" + name, value)
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    table_path = output / "method_comparison_logrank_pvalues.csv"
    if args.stage in {"prepare", "all"}:
        for cohort, directory in prepared.items():
            if cohort == "CRC":
                benchmark.prepare_crc(directory, ROOT / config["crc_config"])
            else:
                benchmark.prepare_cohort(args.data_dir / f"{cohort}.RData", directory, 2000,
                                         settings.rscript, output / "logs" / f"prepare_{cohort}.log", False)
    if args.stage in {"pvalues", "all"}:
        inputs = {}
        for name, directory in prepared.items():
            for path in benchmark.expected_prepared_files(directory):
                inputs[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
            survival = pd.read_csv(directory / "survival.csv")
            if len(survival) != config["expected_patients"][name]:
                raise ValueError(f"Unexpected patient count in {name}")
            if name == "CRC" and not survival.sample_id.astype(str).str.fullmatch(r"CRC_\d{4}").all():
                raise ValueError("CRC must use the reviewed self-numbered patient IDs.")
            if name == "CGGA_LGG" and int(survival.event.sum()) != config["CGGA_expected_deaths"]:
                raise ValueError("CGGA-LGG does not match the adopted 42-death cohort.")
        code_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted((ROOT / "src").rglob("*")) if p.is_file() and p.suffix.lower() in {".py", ".r"}}
        code_hashes[Path(__file__).name] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

        manifest = {"protocol": config, "inputs": inputs, "code": code_hashes, "rscript": str(settings.rscript)}
        marker = output / "run_manifest.json"
        if marker.exists() and json.loads(marker.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Inputs, code or protocol changed; use a separate output root.")
        benchmark.write_json(marker, manifest)
        def run_cohort(cohort):
            for ratio in RATIOS:
                ratio_root = output / "runs" / cohort / f"overlap_{ratio:.1f}"
                for method in METHODS:
                    task = ratio_root / f"K_{config['selected_k'][cohort]}" / method
                    if (task / "logrank_summary.csv").is_file():
                        continue
                    command = benchmark.worker_command_base(settings) + [
                        "--worker-kind", "pvalue", "--cohort", cohort,
                        "--prepared-dir", str(prepared[cohort]), "--ratio-root", str(ratio_root),
                        "--task-dir", str(task), "--ratio", str(ratio), "--method", method,
                        "--clusters", str(config["selected_k"][cohort]),
                    ]
                    print(f"[{cohort}] overlap={ratio:.1f}, {method}", flush=True)
                    status = benchmark.run_isolated(command, output / "logs" / f"{cohort}_{ratio:.1f}_{method}.log", settings.threads)
                    if status:
                        raise RuntimeError(f"Worker failed: {cohort}/{ratio}/{method}; see logs.")
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(run_cohort, COHORTS))
    if args.stage in {"pvalues", "assemble", "all"}:
        rows = []
        for cohort in COHORTS:
            for ratio in RATIOS:
                for method in METHODS:
                    task = output / "runs" / cohort / f"overlap_{ratio:.1f}" / f"K_{config['selected_k'][cohort]}" / method
                    rows.append(benchmark.read_task_result(cohort, ratio, method, config["selected_k"][cohort], task))
        long, wide = assemble(rows, config)
        long.to_csv(output / "logrank_results_long.csv", index=False)
        wide.to_csv(table_path, index=False)
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
