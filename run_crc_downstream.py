"""CRC command-line wrapper."""
from pathlib import Path
import argparse
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compatibility wrapper. New commands should use "
            "run_real_cohorts.py --cohort CRC."
        )
    )
    parser.add_argument(
        "--stage",
        choices=["all", "evaluate", "reference", "classifiers", "external"],
        default="evaluate",
    )
    parser.add_argument(
        "--config", default=str(ROOT / "CRC" / "config" / "downstream.json")
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the unified command without running the analysis.",
    )
    args = parser.parse_args()
    stage_map = {
        "all": "downstream",
        "evaluate": "downstream",
        "reference": "reference",
        "classifiers": "classifiers",
        "external": "external",
    }
    command = [
        sys.executable,
        "-B",
        str(ROOT / "run_real_cohorts.py"),
        "--cohort",
        "CRC",
        "--stage",
        stage_map[args.stage],
        "--downstream-config",
        str(Path(args.config).resolve()),
    ]
    if args.dry_run:
        command.append("--dry-run")
    return_code = subprocess.call(command, cwd=ROOT)
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)


if __name__ == "__main__":
    main()
