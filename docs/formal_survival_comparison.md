# Formal six-cohort survival comparison

The adopted comparison contains ACC, BRCA1, CRC, GBM, CGGA-LGG and HNSC. The overlap ratios are 0.4, 0.5, 0.6 and 0.7. Their reviewed cluster counts are 8, 5, 4, 6, 5 and 6, respectively. K is fixed before survival evaluation; the cluster-number diagnostics use overlap 0.8 and review local minima within K=3-8.

CGGA-LGG replaces the former TCGA-LGG cohort that was locally labelled GBMLGG. These are different patient cohorts, not alternate names for one dataset. The formal CGGA cohort contains 86 WHO II/III patients with three matched omics profiles and usable clinical records, including 42 deaths. It uses the official [CGGA](https://cgga.org.cn/download.jsp) mRNA-array_301, methyl_159 and microRNA_198 releases dated 2020-05-06. Original data and historical result tables are not distributed in this repository.

## Prepare inputs

Prepare the four TCGA RData inputs using the existing importer:

```bash
python -B run_pancancer_survival_comparison.py --stage prepare --data-dir /path/to/RData --cohorts ACC BRCA1 GBM HNSC --rscript /path/to/Rscript
```

CRC keeps the reviewed self-numbered identifiers CRC_0001 through CRC_0297. Configure its original CSV inputs in `CRC/config/default.json`, then prepare them without running survival models:

```bash
python -B run_crc_selfid_pvalue_comparison.py --stage prepare
```

Download and prepare CGGA-LGG:

```bash
python -B prepare_cgga_lgg.py
```

This downloads six official archives, matches the clinical tables, retains WHO II/III patients with complete OS/event/age/sex/grade, and verifies the adopted 86-patient, 42-death cohort. Per omic, at most 2000 finite, nonconstant features are selected by variance; the miRNA array contributes its 829 available features. Official gene-level values are used without an additional log transformation or imputation. Existing method-specific standardization remains unchanged. Verified prepared files are reused.

## Run the comparison

Inspect the final configuration without fitting models:

```bash
python -B run_formal_survival_comparison.py --dry-run
```

Run all 96 cohort/overlap/method combinations and export the PDF:

```bash
python -B run_formal_survival_comparison.py --stage all --rscript /path/to/Rscript
```

`--stage pvalues` computes and assembles P values without plotting. `--stage assemble` reads completed workers. `--stage plot` redraws the saved table. `--prepared-root` selects a directory containing one subdirectory per cohort; `--prepared-map` accepts a JSON mapping for individual path overrides. The final protocol is in `config/formal_survival_comparison.json`.

All methods receive the same mask within a cohort and overlap setting. The runner calls the existing benchmark workers and leaves the fusion, DM, alignment, clustering and baseline implementations unchanged. Seed=42, DM dimensions=3, fusion KNN=20, fusion iterations=5 and KMeans n_init=50. IntegrAO uses 1000 epochs. A run manifest guards cache reuse against input, code or protocol changes; use a separate output directory when those change.

## Outputs and interpretation

Generated files remain below `formal_survival_comparison/`, which is excluded from Git:

- A wide P-value table and a long table with all 96 raw global log-rank P values and their negative base-10 logarithms.
- Patient masks, labels, intermediate method outputs, survival tables and logs.
- One two-by-two PDF with dashed method lines, method-specific colours and shapes, a shared linear 0-10 y axis, and red P=0.05 reference lines.

Each point represents one fixed-seed run. P values are unadjusted and describe within-cohort subtype-survival associations. Their magnitudes do not directly measure cross-cohort clustering accuracy. CGGA MSNE can produce very small groups; no patient or method result is removed to improve the display.

The old bar renderer and its plotting command have been removed. Historical numerical records are retained locally and are not uploaded.
