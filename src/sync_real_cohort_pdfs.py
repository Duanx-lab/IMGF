"""Maintain the small PDF-only BRCA/CRC figure delivery folders."""
from __future__ import annotations

from pathlib import Path
import argparse
import shutil


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PDF_SOURCES: dict[str, dict[str, Path]] = {
    "BRCA": {
        "kaplan_meier.pdf": Path("BRCA/figures/kaplan_meier.pdf"),
        "functional_pathway_heatmaps_k5.pdf": Path(
            "BRCA/figures/functional_pathway_heatmaps_k5.pdf"
        ),
        "cluster_pam50_sankey.pdf": Path(
            "BRCA/figures/downstream/pam50/cluster_pam50_sankey.pdf"
        ),
        "classifier_metrics.pdf": Path(
            "BRCA/figures/downstream/classifiers/classifier_metrics.pdf"
        ),
    },
    "CRC": {
        "kaplan_meier.pdf": Path("CRC/figures/kaplan_meier.pdf"),
        "functional_pathway_heatmaps_k4.pdf": Path(
            "CRC/figures/functional_pathway_heatmaps_k4.pdf"
        ),
        "cluster_cms_sankey.pdf": Path(
            "CRC/figures/downstream/reference/cluster_cms_sankey.pdf"
        ),
        "classifier_metrics-CRC.pdf": Path(
            "CRC/figures/downstream/classifiers/classifier_metrics.pdf"
        ),
    },
}

OPTIONAL_PDF_SOURCES: dict[str, dict[str, Path]] = {
    "BRCA": {
        "cluster_pam50_heatmap.pdf": Path("BRCA/figures/downstream/pam50/cluster_pam50_heatmap.pdf"),
        "unified_dm_embedding.pdf": Path("BRCA/figures/unified_dm_embedding.pdf"),
        "brca_integrated_umap.pdf": Path("BRCA/figures/umap_integrated.pdf"),
        "brca_oncoprint.pdf": Path("BRCA/figures/downstream/mutation/brca_oncoprint.pdf"),
        "metabric_cluster_pam50_heatmap.pdf": Path("BRCA/figures/downstream/external_validation/metabric_cluster_pam50_heatmap.pdf"),
        "metabric_dfs_kaplan_meier.pdf": Path("BRCA/figures/downstream/external_validation/metabric_dfs_kaplan_meier.pdf"),
    },
    "CRC": {
        "crc_integrated_umap.pdf": Path("CRC/figures/umap_integrated.pdf"),
        "clinical_feature_heatmap_k4.pdf": Path(
            "CRC/figures/clinical_feature_heatmap_k4.pdf"
        ),
        "gse39582_cluster_cms_heatmap.pdf": Path(
            "CRC/figures/downstream/external_validation/"
            "gse39582_cluster_cms_heatmap.pdf"
        ),
        "gse39582_os_kaplan_meier.pdf": Path(
            "CRC/figures/downstream/external_validation/"
            "gse39582_os_kaplan_meier.pdf"
        ),
    },
}


def sync_cohort_pdfs(cohort: str, strict: bool = False) -> dict[str, list[str]]:
    """Copy current deliverables and keep the cohort folder PDF-only."""
    cohort = cohort.upper()
    if cohort not in PDF_SOURCES:
        raise ValueError(f"Unsupported cohort: {cohort}")

    destination = PROJECT_ROOT / cohort / "figures" / cohort
    destination.mkdir(parents=True, exist_ok=True)
    expected = set(PDF_SOURCES[cohort]) | set(OPTIONAL_PDF_SOURCES[cohort])

    for entry in destination.iterdir():
        if entry.is_dir():
            raise RuntimeError(
                f"Unexpected directory in PDF-only delivery folder: {entry}"
            )
        if entry.suffix.lower() != ".pdf" or entry.name not in expected:
            entry.unlink()

    copied: list[str] = []
    missing: list[str] = []
    for target_name, relative_source in PDF_SOURCES[cohort].items():
        source = PROJECT_ROOT / relative_source
        target = destination / target_name
        if source.is_file():
            shutil.copy2(source, target)
            copied.append(target_name)
        else:
            target.unlink(missing_ok=True)
            missing.append(str(source))

    for target_name, relative_source in OPTIONAL_PDF_SOURCES[cohort].items():
        source = PROJECT_ROOT / relative_source
        target = destination / target_name
        if source.is_file():
            shutil.copy2(source, target)
            copied.append(target_name)
        else:
            target.unlink(missing_ok=True)

    if strict and missing:
        raise FileNotFoundError(
            f"Missing {cohort} PDF source files: " + ", ".join(missing)
        )
    if cohort == "BRCA":
        from sync_brca_formal_collection import sync_brca_collection
        sync_brca_collection()
    return {"copied": copied, "missing": missing}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Synchronize the PDF-only BRCA/CRC delivery folders."
    )
    parser.add_argument("--cohort", choices=["BRCA", "CRC", "all"], default="all")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    cohorts = ["BRCA", "CRC"] if args.cohort == "all" else [args.cohort]
    for cohort in cohorts:
        result = sync_cohort_pdfs(cohort, strict=args.strict)
        print(
            f"[{cohort}] PDF delivery synchronized: "
            f"{len(result['copied'])} copied, {len(result['missing'])} missing",
            flush=True,
        )


if __name__ == "__main__":
    main()
