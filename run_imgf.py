"""Run IMGF simulation experiments."""
from pathlib import Path
import argparse
import contextlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "42":
    os.environ["PYTHONHASHSEED"] = "42"
    raise SystemExit(subprocess.call([sys.executable, "-B", str(Path(__file__).resolve()), *sys.argv[1:]]))

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/vendor")]
os.chdir(ROOT)
for name, directory in {"TMP": "tmp", "TEMP": "tmp", "TMPDIR": "tmp", "MPLCONFIGDIR": "cache/matplotlib",
                        "NUMBA_CACHE_DIR": "cache/numba", "TORCH_HOME": "cache/torch",
                        "XDG_CACHE_HOME": "cache", "NATURE_FIGURE_CONFIG": "config/figure_backend.json"}.items():
    target = ROOT / directory
    if name != "NATURE_FIGURE_CONFIG": target.mkdir(parents=True, exist_ok=True)
    os.environ[name] = str(target)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONHASHSEED"] = "42"
os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["LC_ALL"] = "English_United States.utf8"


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


def setup(config):
    for name in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        os.environ[name] = str(config["threads"])
    for key, default in (("results_dir", "results"), ("figures_dir", "figures"),
                         ("logs_dir", "logs"), ("reports_dir", "reports")):
        configured_path(config, key, default).mkdir(parents=True, exist_ok=True)


def generate(config):
    from pipeline import fingerprint, save_json
    folder = configured_path(config, "simulation_dir", "data/simulated")
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "generation.json"
    key = fingerprint(config["simulation"], [ROOT / "src/generate_data.R"])
    if manifest.exists():
        prior = json.loads(manifest.read_text())
        from pipeline import sha256
        same_parameters = prior.get("parameters") == config["simulation"]
        valid_files = prior.get("hashes") and all(
            (folder/f).exists() and sha256(folder/f) == h for f, h in prior["hashes"].items())
        if (prior.get("key") == key or same_parameters) and valid_files:
            return folder
    s = config["simulation"]
    screening = config.get("output_profile") == "screening"
    log_path = configured_path(config, "logs_dir", "logs") / ("run.log" if screening else "generate_data.log")
    try:
        r_output = folder.relative_to(ROOT)
    except ValueError:
        r_output = folder
    command = [config["rscript"], "--vanilla", str(ROOT / "src/generate_data.R"), str(r_output),
               str(s["n"]), str(s["clusters"]), str(s["delta"]), str(s["p_dmp"]), str(s["seed"])]
    if "cluster_proportions" in s:
        command.append(",".join(str(value) for value in s["cluster_proportions"]))
    with log_path.open("a" if screening else "w", encoding="utf-8") as log:
        if screening:
            log.write("\n=== Simulated data generation ===\n")
        subprocess.run(command,
                       cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    from pipeline import sha256
    save_json(manifest, {"key": key, "parameters": s,
                        "hashes": {p.name: sha256(p) for p in folder.glob("*.txt")}})
    return folder


def prepare_data(config):
    """Resolve a read-only existing dataset or generate a configured simulation."""
    if config.get("input_mode", "generate") == "existing":
        folder = configured_path(config, "simulation_dir", "data/simulated")
        required = [folder / name for name in ("omics1.txt", "omics2.txt", "omics3.txt", "clusters.txt")]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Existing dataset is incomplete: {missing}")
        return folder
    if config.get("input_mode", "generate") != "generate":
        raise ValueError("input_mode must be 'generate' or 'existing'")
    return generate(config)


def run_screening_suite(datasets, truth, cases, methods, config, base_key, suite, results_root):
    """Run a delta screen while retaining only one metrics table and one combined log."""
    import pandas as pd
    from pipeline import split_views, predict, evaluate

    metrics_path = results_root / f"{suite}_metrics.csv"
    columns = ["scenario", "ratio", "method", "status", "NMI", "ARI", "seconds",
               "n_union", "n_common", "actual_ratio", "error", "input_hash"]
    records = {}
    if metrics_path.exists():
        prior = pd.read_csv(metrics_path)
        if "input_hash" in prior.columns:
            for row in prior.to_dict("records"):
                records[(str(row["scenario"]), float(row["ratio"]), str(row["method"]))] = row


    detailed_root = results_root / suite
    if detailed_root.exists():
        shutil.rmtree(detailed_root)

    log_path = configured_path(config, "logs_dir", "logs") / "run.log"
    temp_suite = ROOT / "tmp" / "delta_screening" / suite

    def save_metrics():
        ordered = [records[key] for key in sorted(records, key=lambda x: (x[0], x[1], x[2]))]
        frame = pd.DataFrame(ordered)
        for column in columns:
            if column not in frame:
                frame[column] = None
        frame[columns].to_csv(metrics_path, index=False)

    for scenario, ratio in cases:
        task_key_prefix = f"{base_key}:{scenario}:{ratio}"
        case_temp = temp_suite / f"{scenario}_{ratio:.1f}"
        if case_temp.exists():
            shutil.rmtree(case_temp)
        inputs = case_temp / "input"
        inputs.mkdir(parents=True, exist_ok=True)
        views, mask = split_views(datasets, scenario, ratio, config["seed"])
        for i, view in enumerate(views, 1):
            view.to_csv(inputs / f"view{i}.tsv", sep="\t")
        stats = {"n_union": len(mask), "n_common": int(mask.all(axis=1).sum()),
                 "actual_ratio": float(mask.all(axis=1).mean())}
        try:
            for method in methods:
                task = (scenario, float(ratio), method)
                input_hash = f"{task_key_prefix}:{method}"
                cached = records.get(task)
                if cached and cached.get("input_hash") == input_hash and cached.get("status") == "success":
                    print(f"Cached {suite} {scenario} {ratio:.1f} {method}", flush=True)
                    continue
                output = case_temp / method
                output.mkdir(parents=True, exist_ok=True)
                record = {"scenario": scenario, "ratio": ratio, "method": method,
                          "status": "running", "NMI": None, "ARI": None, "seconds": None,
                          **stats, "error": "", "input_hash": input_hash}
                records[task] = record
                save_metrics()
                print(f"Running {suite} {scenario} {ratio:.1f} {method}", flush=True)
                start = time.perf_counter()
                try:
                    with log_path.open("a", encoding="utf-8") as log:
                        log.write(f"\n=== {suite} {scenario} {ratio:.1f} {method} ===\n")
                        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                            ids, pred, _ = predict(method, views, inputs, output, config)
                    record.update(evaluate(ids, pred, truth))
                    record.update(status="success", seconds=time.perf_counter() - start)
                except Exception as error:
                    record.update(status="failed", error=str(error), seconds=time.perf_counter() - start)
                    with log_path.open("a", encoding="utf-8") as log:
                        traceback.print_exc(file=log)
                finally:
                    if output.exists():
                        shutil.rmtree(output)
                save_metrics()
                print(f"  {record['status']}: NMI={record['NMI']} elapsed={record['seconds']:.1f}s" +
                      (f" reason={record['error']}" if record["status"] == "failed" else ""), flush=True)
        finally:
            if case_temp.exists():
                shutil.rmtree(case_temp)
    if temp_suite.exists():
        shutil.rmtree(temp_suite)


def run_network_visualization(data_dir, config):
    """Plot the second-affs graph for each missingness scenario and ratio."""
    import numpy as np
    import pandas as pd
    from pipeline import load_data, split_views, predict, evaluate, save_json

    settings = config.get("network_visualization", {})
    scenarios = settings.get("scenarios", config.get("scenarios", []))
    expected_scenarios = [
        "mRNA_complete", "Protein_complete", "Methyl_complete", "all_missing"
    ]
    if list(scenarios) != expected_scenarios:
        raise ValueError(
            "network_visualization.scenarios must be mRNA_complete, "
            "Protein_complete, Methyl_complete, and all_missing in that order"
        )
    configured_ratios = settings.get("ratios")
    if configured_ratios is None:
        configured_ratios = [settings.get("ratio", 0.7)]
    ratios = [float(value) for value in configured_ratios]
    if not ratios:
        raise ValueError("network_visualization.ratios must contain at least one ratio")
    top_k = int(settings.get("top_k", 3))
    datasets, truth = load_data(data_dir)
    results_root = configured_path(config, "results_dir", "results")
    figures_root = configured_path(config, "figures_dir", "figures")
    panel_titles = [
        "mRNA complete",
        "Protein complete",
        "Methylation complete",
        "All omics partially missing",
    ]
    figure_paths = []
    for ratio in ratios:
        graph_paths = []
        prediction_paths = []
        case_records = []
        ratio_root = results_root / "network_visualization" / f"overlap_{ratio:.1f}"
        for scenario in scenarios:
            views, mask = split_views(datasets, scenario, ratio, config["seed"])
            case_root = results_root / "network_visualization" / f"{scenario}_{ratio:.1f}"
            inputs = case_root / "input"
            output = case_root / "IMGF"
            inputs.mkdir(parents=True, exist_ok=True)
            output.mkdir(parents=True, exist_ok=True)
            for number, view in enumerate(views, 1):
                view.to_csv(inputs / f"view{number}.tsv", sep="\t")
            mask.to_csv(inputs / "missingness.csv")
            truth.to_csv(inputs / "truth.csv", header=True)

            ids, prediction, timing = predict("IMGF", views, inputs, output, config)
            scores = evaluate(ids, prediction, truth)
            predictions_path = output / "predictions.csv"
            pd.DataFrame({
                "sample_id": ids,
                "cluster": np.asarray(prediction, dtype=int) + 1,
                "true_cluster": truth.loc[ids].to_numpy(),
            }).to_csv(predictions_path, index=False)
            final_graph = output / "union_graph.csv.gz"
            if not final_graph.exists():
                raise FileNotFoundError(
                    f"Second-affs graph was not generated for {scenario} at {ratio:g}"
                )
            graph_paths.append(final_graph)
            prediction_paths.append(predictions_path)
            case_status = {
                "status": "success",
                "scenario": scenario,
                "ratio": ratio,
                "n_union": len(mask),
                "n_common": int(mask.all(axis=1).sum()),
                "modality_sample_counts": {
                    name: int(len(view))
                    for name, view in zip(["mRNA", "Protein", "Methylation"], views)
                },
                "dm_components": int(config["dm_components"]),
                "clustering": "kmeans_on_aligned_merged_dm_coordinates",
                "clustering_input": "dm_embedding.csv",
                "network_source": "union_graph.csv.gz from the second affs call",
                **scores,
                "timing": timing,
            }
            save_json(case_root / "status.json", case_status)
            case_records.append(case_status)

        figure_path = figures_root / f"final_similarity_networks_overlap_{ratio:.1f}.png"
        metadata_path = ratio_root / "network_figure_metadata.json"
        plot_command = [
            sys.executable, "-B", str(ROOT / "src/network_plot.py"),
            "--graphs", *[str(path) for path in graph_paths],
            "--output", str(figure_path),
            "--label-files", *[str(path) for path in prediction_paths],
            "--label-column", "cluster",
            "--top-k", str(top_k),
            "--seed", str(config["seed"]),
            "--title", ("Patient similarity networks\n"
                        f"Second affs graphs; overlap ratio = {ratio:g}"),
            "--panel-titles", *panel_titles,
            "--edge-table", str(ratio_root / "displayed_edges.csv"),
            "--metadata", str(metadata_path),
        ]
        subprocess.run(plot_command, cwd=ROOT, check=True)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        save_json(ratio_root / "status.json", {
            "status": "success",
            "ratio": ratio,
            "panels": case_records,
            "figure": str(figure_path),
            "visualization": metadata,
        })
        figure_paths.append(figure_path)
    return figure_paths


def run_suite(data_dir, suite, config, smoke=False):
    import pandas as pd
    from pipeline import load_data, split_views, fingerprint, save_json, predict, evaluate, sha256
    datasets, truth = load_data(data_dir)
    if len(truth.unique()) != config["simulation"]["clusters"]:
        raise ValueError("Configured cluster count does not match the simulated data")
    source_files = [ROOT / "src" / name for name in
                    ("pipeline.py", "legacy_fusion.py", "baselines_local.py", "code_integrao_fusion.R")]
    source_files += sorted((ROOT / "src/vendor").rglob("*.py")) + [ROOT / "run_imgf.py"]
    data_files = [Path(data_dir)/f for f in ["omics1.txt", "omics2.txt", "omics3.txt", "clusters.txt"]]
    base_key = fingerprint(config, source_files + data_files)
    if suite == "old_review":
        cases = [("complete", 1.0)] + [(s, .7) for s in config["scenarios"]]
        methods = ["IMGF", "LegacyFusion"]
    else:
        cases = [(s, r) for s in config["scenarios"] for r in config["ratios"]]
        methods = config["methods"]
    if smoke:
        cases, methods = [("all_missing", .7)], ["IMGF", "NEMO"]
    results_root = configured_path(config, "results_dir", "results")
    if config.get("output_profile") == "screening" and suite == "benchmark":
        return run_screening_suite(datasets, truth, cases, methods, config, base_key, suite, results_root)
    rows = []
    for scenario, ratio in cases:
        case = results_root / suite / f"{scenario}_{ratio:.1f}"
        inputs = case / "input"
        inputs.mkdir(parents=True, exist_ok=True)
        views, mask = split_views(datasets, scenario, ratio, config["seed"])
        mask.to_csv(inputs / "missingness.csv")
        truth.to_csv(inputs / "truth.csv", header=True)
        for i, view in enumerate(views, 1): view.to_csv(inputs / f"view{i}.tsv", sep="\t")
        stats = {"n_union": len(mask), "n_common": int(mask.all(axis=1).sum()),
                 "actual_ratio": float(mask.all(axis=1).mean()),
                 "view_sizes": [len(v) for v in views]}
        save_json(inputs / "split.json", stats)
        for method in methods:
            out = case / method
            out.mkdir(exist_ok=True)
            status_path = out / "status.json"
            key = f"{base_key}:{scenario}:{ratio}:{method}"
            if status_path.exists():
                cached = json.loads(status_path.read_text())
                if cached.get("key") == key and cached.get("status") == "success" and all(
                        (out/f).exists() and sha256(out/f) == h for f, h in cached.get("artifacts", {}).items()):
                    rows.append(cached)
                    print(f"Cached {suite} {scenario} {ratio:.1f} {method}", flush=True)
                    continue
            record = {"suite": suite, "scenario": scenario, "ratio": ratio, "method": method,
                      "key": key, **stats, "status": "running", "NMI": None, "ARI": None}
            save_json(status_path, record)
            if (out / "predictions.csv").exists():
                (out / "predictions.csv").unlink()
            print(f"Running {suite} {scenario} {ratio:.1f} {method}", flush=True)
            start = time.perf_counter()
            try:
                with (out / "method.log").open("w", encoding="utf-8") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    ids, pred, timing = predict(method, views, inputs, out, config)
                elapsed = time.perf_counter()-start
                record.update(evaluate(ids, pred, truth))
                pd.DataFrame({"sample_id": ids, "cluster": pred, "true_cluster": truth.loc[ids].values}).to_csv(out / "predictions.csv", index=False)
                record.update(timing)
                record["status"] = "success"
                record["seconds"] = elapsed
            except Exception as error:
                record.update(status="failed", error=str(error), seconds=time.perf_counter()-start)
                (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
                timing_file = out / "timing_components.json"
                if timing_file.exists(): record.update(json.loads(timing_file.read_text()))
            record["artifacts"] = {str(p.relative_to(out)): sha256(p) for p in out.iterdir()
                                   if p.is_file() and p.name != "status.json"}
            save_json(status_path, record)
            rows.append(record)
            pd.DataFrame([{k: v for k, v in r.items() if k not in ("artifacts", "key", "view_sizes")} for r in rows]).to_csv(results_root / f"{suite}_metrics.csv", index=False)
            print(f"  {record['status']}: NMI={record['NMI']} elapsed={record['seconds']:.1f}s" +
                  (f" reason={record['error']}" if record['status'] == "failed" else ""), flush=True)
    pd.DataFrame([{k: v for k, v in r.items() if k not in ("artifacts", "key", "view_sizes")} for r in rows]).to_csv(results_root / f"{suite}_metrics.csv", index=False)


def audit_sources(config):
    from pipeline import sha256, save_json
    before = json.loads((ROOT / "reports/source_hashes_before.json").read_text())
    changed = [path for path, digest in before.items() if not Path(path).exists() or sha256(path) != digest]
    reports_root = configured_path(config, "reports_dir", "reports")
    integrity = {"checked": len(before), "changed": changed, "passed": not changed}
    if config.get("output_profile") == "screening":
        report_path = reports_root / "run_manifest.json"
        manifest = json.loads(report_path.read_text()) if report_path.exists() else {"config": config}
        manifest.update(status="complete" if not changed else "failed", source_integrity=integrity)
        save_json(report_path, manifest)
    else:
        save_json(reports_root / "source_integrity.json", integrity)
    if changed: raise RuntimeError("Original source files changed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "new", "generate", "smoke", "old", "benchmark", "network", "figures", "audit"], default="all")
    parser.add_argument("--config", type=Path, default=ROOT / "config/default.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    setup(config)
    from pipeline import save_json
    reports_root = configured_path(config, "reports_dir", "reports")
    packages = ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "umap-learn", "torch", "torch-geometric", "snfpy"]
    environment = {"python": sys.version, "executable": sys.executable,
                   "packages": {p: importlib.metadata.version(p) for p in packages},
                   "device": "cpu", "threads": config["threads"]}
    if config.get("output_profile") == "screening":
        save_json(reports_root / "run_manifest.json",
                  {"status": "running", "config": config, "environment": environment})
    else:
        save_json(reports_root / "effective.json", config)
        save_json(reports_root / "environment.json", environment)
    if args.stage in ("all", "new", "generate", "benchmark", "network"):
        generated = prepare_data(config)
    if args.stage == "smoke": run_suite((ROOT / config["old_data"]).resolve(), "smoke", config, smoke=True)
    if args.stage in ("all", "old"): run_suite((ROOT / config["old_data"]).resolve(), "old_review", config)
    if args.stage in ("all", "new", "benchmark"): run_suite(generated, "benchmark", config)
    if args.stage == "network":
        figure_paths = run_network_visualization(generated, config)
        for figure_path in figure_paths:
            print(f"Network figure saved: {figure_path}", flush=True)
    if args.stage in ("all", "new", "figures"):
        from plotting import render_all
        render_all(config)
    audit_sources(config)
    print("Stage completed; original source integrity verified.", flush=True)


if __name__ == "__main__":
    main()
