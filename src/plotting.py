"""Launch plotting in a fresh process before importing numerical ML libraries."""
from pathlib import Path
import os
import subprocess
import sys
import json


def render_all(config):
    root = Path(__file__).resolve().parents[1]
    screening = config.get("output_profile") == "screening"
    if screening:
        reports_path = root / "tmp"
    elif "reports_dir" in config:
        reports_path = Path(config["reports_dir"])
    elif config.get("simulation", {}).get("cluster_design"):
        simulation = config["simulation"]
        delta = f"{float(simulation['delta']):g}"
        reports_path = Path("reports/simulations") / f"cluster_{simulation['cluster_design']}" / \
            f"delta_{delta}" / f"seed_{simulation['seed']}"
    else:
        reports_path = Path("reports")
    if not reports_path.is_absolute():
        reports_path = root / reports_path
    reports_path.mkdir(parents=True, exist_ok=True)
    suffix = "screening_plot_config.json" if screening else "plot_effective.json"
    config_path = reports_path / suffix
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    env = os.environ.copy()
    env.pop("LC_ALL", None)
    try:
        command = [sys.executable, "-B", str(root / "src/figure_backend.py"), str(config_path)]
        subprocess.run(command,
                       cwd=root, env=env, check=True)
    finally:
        if screening:
            config_path.unlink(missing_ok=True)
