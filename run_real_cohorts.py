"""Run BRCA and CRC integration and downstream analyses."""
from pathlib import Path
import argparse
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from sync_real_cohort_pdfs import sync_cohort_pdfs  # noqa: E402


COHORTS = ("BRCA", "CRC")
STAGES = (
    "core",
    "recluster",
    "downstream",
    "reference",
    "classifiers",
    "external",
    "mutation",
    "refresh-figures",
    "all",
)


def safe_print(line: str) -> None:
    """Write child-process output without failing on a Windows console codec."""
    console_encoding = sys.stdout.encoding or "utf-8"
    safe_line = line.encode(console_encoding, errors="replace").decode(
        console_encoding, errors="replace"
    )
    print(safe_line, end="", flush=True)


def stream_command(
    command: list[str], log_path: Path, *, append: bool, dry_run: bool
) -> None:
    """Run one isolated stage while mirroring its output to a cohort log."""
    rendered = subprocess.list2cmdline(command)
    if dry_run:
        print(f"[dry-run] {rendered}", flush=True)
        return

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a" if append else "w", encoding="utf-8") as log:
        log.write(f"\n$ {rendered}\n")
        log.flush()
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert process.stdout is not None
        for line in process.stdout:
            log.write(line)
            log.flush()
            safe_print(line)
        return_code = process.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)


def default_config(cohort: str, kind: str) -> Path:
    filename = "default.json" if kind == "analysis" else "downstream.json"
    return ROOT / cohort / "config" / filename


def downstream_stages(cohort: str, requested: str) -> list[str]:
    """Translate the common public stages to cohort-specific stage names."""
    if cohort == "BRCA":
        mapping = {
            "downstream": ["pam50", "mutation", "classifiers", "external"],
            "reference": ["pam50"],
            "classifiers": ["classifiers"],
            "external": ["external"],
            "mutation": ["mutation"],
            "refresh-figures": ["pam50", "classifiers"],
        }
    else:
        mapping = {


            "downstream": ["reference", "classifiers"],
            "reference": ["reference"],
            "classifiers": ["classifiers"],
            "external": ["external"],
            "refresh-figures": ["reference", "classifiers"],
        }
    if requested not in mapping:
        raise ValueError(f"Stage {requested!r} is not available for {cohort}")
    return mapping[requested]


def run_core(
    cohort: str,
    *,
    reuse_upstream: bool,
    config_path: Path,
    dry_run: bool,
) -> None:
    command = [
        sys.executable,
        "-B",
        str(ROOT / "src" / "real_cohort_analysis.py"),
        "--config",
        str(config_path),
    ]
    if reuse_upstream:
        command.append("--downstream-only")
    stream_command(
        command,
        ROOT / cohort / "logs" / "run.log",
        append=False,
        dry_run=dry_run,
    )


def run_specialized_downstream(
    cohort: str,
    requested: str,
    *,
    config_path: Path,
    dry_run: bool,
) -> None:
    script = ROOT / "src" / (
        "brca_downstream.py" if cohort == "BRCA" else "crc_downstream.py"
    )
    log_path = ROOT / cohort / "logs" / "downstream.log"
    first = True
    for stage in downstream_stages(cohort, requested):
        command = [
            sys.executable,
            "-B",
            str(script),
            "--config",
            str(config_path),
            "--stage",
            stage,
        ]
        stream_command(command, log_path, append=not first, dry_run=dry_run)
        first = False
    if not dry_run:
        result = sync_cohort_pdfs(cohort, strict=False)
        print(
            f"[{cohort}] PDF delivery synchronized: "
            f"{len(result['copied'])} copied, "
            f"{len(result['missing'])} missing",
            flush=True,
        )


def validate_overrides(args: argparse.Namespace) -> None:
    if args.cohort == "all" and (args.analysis_config or args.downstream_config):
        raise SystemExit(
            "Configuration overrides require --cohort BRCA or --cohort CRC."
        )
    if args.downstream_only and args.stage not in {"core", "recluster"}:
        raise SystemExit(
            "--downstream-only is a compatibility alias for --stage recluster "
            "and cannot be combined with another stage."
        )
    if args.stage == "mutation" and args.cohort != "BRCA":
        raise SystemExit("The mutation stage is available only for BRCA.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Unified BRCA/CRC entry point. The core stage runs integration, "
            "DM, clustering, survival, pathway analysis, and standard figures."
        )
    )
    parser.add_argument("--cohort", choices=["all", *COHORTS], default="all")
    parser.add_argument(
        "--stage",
        choices=STAGES,
        default="core",
        help=(
            "core: complete cohort analysis; recluster: reuse saved fusion/DM; "
            "downstream: cohort-specific reference/classifier/external stages; "
            "all: core followed by downstream."
        ),
    )
    parser.add_argument(
        "--downstream-only",
        action="store_true",
        help="Compatibility alias for --stage recluster.",
    )
    parser.add_argument(
        "--analysis-config",
        type=Path,
        help="Override the selected cohort's main analysis configuration.",
    )
    parser.add_argument(
        "--downstream-config",
        type=Path,
        help="Override the selected cohort's specialized downstream configuration.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the subprocess commands without running any analysis.",
    )
    args = parser.parse_args()
    validate_overrides(args)

    requested_stage = "recluster" if args.downstream_only else args.stage
    cohorts = list(COHORTS) if args.cohort == "all" else [args.cohort]
    for cohort in cohorts:
        analysis_config = (
            args.analysis_config.resolve()
            if args.analysis_config
            else default_config(cohort, "analysis")
        )
        downstream_config = (
            args.downstream_config.resolve()
            if args.downstream_config
            else default_config(cohort, "downstream")
        )

        if requested_stage in {"core", "recluster", "all"}:
            run_core(
                cohort,
                reuse_upstream=requested_stage == "recluster",
                config_path=analysis_config,
                dry_run=args.dry_run,
            )
        if requested_stage in {
            "downstream",
            "reference",
            "classifiers",
            "external",
            "mutation",
            "refresh-figures",
            "all",
        }:
            public_stage = "downstream" if requested_stage == "all" else requested_stage
            run_specialized_downstream(
                cohort,
                public_stage,
                config_path=downstream_config,
                dry_run=args.dry_run,
            )


if __name__ == "__main__":
    main()
