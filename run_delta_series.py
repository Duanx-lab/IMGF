"""Queue delta-screening runs without changing the default configuration."""
from pathlib import Path
import argparse
import json
import psutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent


def delta_text(value):
    return f"{float(value):g}"


def process_exists(pid):
    return psutil.pid_exists(pid)


def save_state(path, status, deltas, completed, **extra):
    payload = {"status": status, "deltas": deltas, "completed": completed,
               "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"), **extra}
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")
    temporary.replace(path)


def expected_manifest(config, delta):
    simulation = config["simulation"]
    return ROOT / "reports" / "simulations" / f"cluster_{simulation['cluster_design']}" / \
        f"delta_{delta_text(delta)}" / f"seed_{simulation['seed']}" / "run_manifest.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deltas", nargs="+", type=float, required=True)
    parser.add_argument("--wait-pid", action="append", type=int, default=[])
    parser.add_argument("--require-delta", type=float)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "default.json")
    args = parser.parse_args()

    deltas = [delta_text(value) for value in args.deltas]
    if any(not 0 < float(value) <= 1 for value in deltas):
        raise ValueError("Each delta must be in (0, 1]")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config.get("output_profile") != "screening":
        raise ValueError("Delta series requires output_profile='screening'")

    label = "_".join(deltas)
    state_path = ROOT / "reports" / f"delta_series_{label}.json"
    log_path = ROOT / "logs" / f"delta_series_{label}.log"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    completed = []

    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n=== Delta series started {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        if args.wait_pid:
            save_state(state_path, "waiting", deltas, completed, wait_pids=args.wait_pid)
            log.write(f"Waiting for processes: {args.wait_pid}\n")
            log.flush()
            while any(process_exists(pid) for pid in args.wait_pid):
                time.sleep(5)

        if args.require_delta is not None:
            manifest_path = expected_manifest(config, args.require_delta)
            if not manifest_path.exists():
                save_state(state_path, "failed", deltas, completed,
                           error=f"Required manifest is missing: {manifest_path}")
                return 2
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("status") != "complete":
                save_state(state_path, "failed", deltas, completed,
                           error=f"Required delta {delta_text(args.require_delta)} did not complete")
                return 2

        temp_root = ROOT / "tmp" / f"delta_series_{label}"
        temp_root.mkdir(parents=True, exist_ok=True)
        try:
            for delta in deltas:
                run_config = json.loads(json.dumps(config))
                run_config["simulation"]["delta"] = float(delta)
                config_path = temp_root / f"delta_{delta}.json"
                config_path.write_text(json.dumps(run_config, indent=2), encoding="utf-8")
                save_state(state_path, "running", deltas, completed, current_delta=delta)
                log.write(f"\n=== Running delta {delta} ===\n")
                log.flush()
                result = subprocess.run(
                    [sys.executable, "-B", str(ROOT / "run_imgf.py"), "--stage", "new",
                     "--config", str(config_path)],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT
                )
                if result.returncode != 0:
                    save_state(state_path, "failed", deltas, completed, current_delta=delta,
                               return_code=result.returncode)
                    return result.returncode
                completed.append(delta)
                save_state(state_path, "running", deltas, completed)
                config_path.unlink(missing_ok=True)
        finally:
            if temp_root.exists() and not any(temp_root.iterdir()):
                temp_root.rmdir()

        save_state(state_path, "complete", deltas, completed)
        log.write(f"\n=== Delta series completed {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        log.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
