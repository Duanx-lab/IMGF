"""Render the CRC clinical-feature heatmap from current K=4 labels."""
from __future__ import annotations

from pathlib import Path
import argparse
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from sync_real_cohort_pdfs import sync_cohort_pdfs  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--clinical",
        type=Path,
        default=ROOT / "CRC" / "data" / "clinical_features.csv",
        help="CSV/TSV/RData containing Sex, Age, TNM, MMR, CIMP, BRAF, and KRAS.",
    )
    parser.add_argument(
        "--clinical-object",
        default="auto",
        help="RData object name; auto selects the unique table with all seven fields.",
    )
    parser.add_argument(
        "--alignment",
        choices=("auto", "id", "row-order"),
        default="auto",
        help=(
            "How clinical rows are matched to current predictions. Use row-order "
            "for COADREAD_vv.RData because the current CRC import uses stable "
            "CRC_0001...CRC_0297 proxy IDs in the same source-row order."
        ),
    )
    args = parser.parse_args()
    clinical = args.clinical.resolve()
    if not clinical.is_file():
        raise FileNotFoundError(
            f"CRC clinical feature table is missing: {clinical}. The current "
            "CRC/data/clinical.csv contains only CMS and survival fields."
        )

    command = [
        "D:/Mysoftware/R/R-4.3.1/bin/Rscript.exe", "--vanilla",
        "src/crc_clinical_heatmap.R",
        str(clinical),
        "CRC/results/predictions.csv",
        "CRC/figures/clinical_feature_heatmap_k4.pdf",
        "CRC/results/clinical_heatmap_plot_data.csv",
        args.clinical_object,
        args.alignment,
    ]
    subprocess.run(command, cwd=ROOT, check=True)
    result = sync_cohort_pdfs("CRC", strict=False)
    print(
        f"[CRC] PDF delivery synchronized: {len(result['copied'])} copied, "
        f"{len(result['missing'])} missing",
        flush=True,
    )


if __name__ == "__main__":
    main()
