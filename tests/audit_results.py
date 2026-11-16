"""Audit completion, stored scores, missingness, failures, and source integrity."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pipeline import evaluate, sha256, save_json


def main():
    config_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "config/default.json"
    config = json.loads(config_path.read_text())
    simulation = config.get("simulation", {})
    if simulation.get("cluster_design"):
        delta = f"{float(simulation['delta']):g}"
        experiment = Path("simulations") / f"cluster_{simulation['cluster_design']}" / \
            f"delta_{delta}" / f"seed_{simulation['seed']}"
    else:
        experiment = None
    results_root = Path(config["results_dir"]) if "results_dir" in config else \
        Path("results") / experiment if experiment else Path("results")
    reports_root = Path(config["reports_dir"]) if "reports_dir" in config else \
        Path("reports") / experiment if experiment else Path("reports")
    if not results_root.is_absolute(): results_root = ROOT / results_root
    if not reports_root.is_absolute(): reports_root = ROOT / reports_root
    reports_root.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(results_root / "benchmark_metrics.csv")
    assert len(metrics) == 144
    assert not metrics.duplicated(["scenario", "ratio", "method"]).any()
    checks = []
    for _, row in metrics.iterrows():
        case = results_root / "benchmark" / f"{row.scenario}_{row.ratio:.1f}"
        out = case / row.method
        status = json.loads((out / "status.json").read_text())
        assert status["status"] == row.status and row.status in ["success", "failed"]
        assert all(sha256(out/name) == digest for name, digest in status["artifacts"].items())
        mask = pd.read_csv(case / "input/missingness.csv", index_col=0)
        assert len(mask) == config["simulation"]["n"] and mask.any(axis=1).all()
        assert mask.all(axis=1).sum() == round(row.ratio * len(mask))
        for i in range(3):
            data = pd.read_csv(case / "input" / f"view{i+1}.tsv", sep="\t", index_col=0)
            assert set(data.index) == set(mask.index[mask.iloc[:,i]])
        if row.status == "success":
            pred = pd.read_csv(out / "predictions.csv")
            truth = pd.read_csv(case / "input/truth.csv", index_col=0).iloc[:,0]
            computed = evaluate(pred.sample_id.tolist(), pred.cluster.values, truth)
            assert np.isclose(computed["NMI"], row.NMI, atol=1e-12)
            assert np.isclose(computed["ARI"], row.ARI, atol=1e-12)
        else:
            assert pd.isna(row.NMI) and pd.isna(row.ARI)
            assert not (out / "predictions.csv").exists()
            assert (out / "error.txt").exists()
        checks.append({"case": case.name, "method": row.method, "passed": True})
    before = json.loads((ROOT / "reports/source_hashes_before.json").read_text())
    assert all(sha256(path) == digest for path, digest in before.items())
    save_json(reports_root / "result_audit.json", {"passed": True, "combinations": len(checks),
              "successful": int((metrics.status == "success").sum()),
              "failed": int((metrics.status == "failed").sum()),
              "source_hashes_verified": len(before), "checks": checks})
    print("PASS: all 144 statuses, artifacts, scores, masks, prediction IDs, and source hashes")


if __name__ == "__main__": main()
