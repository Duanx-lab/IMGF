"""Run IMGF simulation experiments."""
from pathlib import Path
import argparse
import contextlib
import json
import os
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
for name, directory in {"TMP": "tmp", "TEMP": "tmp", "TMPDIR": "tmp",
                        "NUMBA_CACHE_DIR": "cache/numba", "TORCH_HOME": "cache/torch"}.items():
    target = ROOT / directory
    target.mkdir(parents=True, exist_ok=True)
    os.environ[name] = str(target)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONHASHSEED"] = "42"
os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["LC_ALL"] = "English_United States.utf8"


def configured_path(config, key, default):
    bases = {"simulation_dir": "data", "results_dir": "results",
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
    for key, default in (("results_dir", "results"),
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


def run_suite(data_dir, suite, config, smoke=False):
    import pandas as pd
    from pipeline import load_data, split_views, fingerprint, save_json, predict, evaluate, sha256
    datasets, truth = load_data(data_dir)
    if len(truth.unique()) != config["simulation"]["clusters"]:
        raise ValueError("Configured cluster count does not match the simulated data")
    source_files = [ROOT / "src" / name for name in
                    ("pipeline.py", "baselines_local.py", "code_integrao_fusion.R")]
    source_files += sorted((ROOT / "src/vendor").rglob("*.py")) + [ROOT / "run_imgf.py"]
    data_files = [Path(data_dir)/f for f in ["omics1.txt", "omics2.txt", "omics3.txt", "clusters.txt"]]
    base_key = fingerprint(config, source_files + data_files)
    cases = [(s, r) for s in config["scenarios"] for r in config["ratios"]]
    methods = config["methods"]
    if smoke:
        cases, methods = [("all_missing", .7)], ["IMGF", "NEMO"]
    results_root = configured_path(config, "results_dir", "results")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", "generate", "benchmark"], default="all")
    parser.add_argument("--config", type=Path, default=ROOT / "config/default.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    setup(config)
    data_dir = prepare_data(config)
    if args.stage in ("all", "benchmark"):
        run_suite(data_dir, "benchmark", config)


if __name__ == "__main__":
    main()
