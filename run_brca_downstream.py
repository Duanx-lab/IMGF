"""BRCA command-line wrapper."""
from pathlib import Path
import argparse
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compatibility wrapper. New commands should use "
            "run_real_cohorts.py --cohort BRCA."
        )
    )
    parser.add_argument(
        "--stage",
        choices=[
            "all", "refresh-figures", "pam50", "mutation", "classifiers",
            "external",
        ],
        default="all",
    )
    parser.add_argument(
        "--config",
        default=str(ROOT / "BRCA" / "config" / "downstream.json"),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the unified command without running the analysis.",
    )
    args = parser.parse_args()
    stage_map = {
        "all": "downstream",
        "pam50": "reference",
        "mutation": "mutation",
        "classifiers": "classifiers",
        "external": "external",
        "refresh-figures": "refresh-figures",
    }
    command = [
        sys.executable,
        "-B",
        str(ROOT / "run_real_cohorts.py"),
        "--cohort",
        "BRCA",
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
