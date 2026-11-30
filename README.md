# IMGF

IMGF integrates partially overlapping multi-omics data through affinity graph fusion, diffusion maps and clustering. This repository contains the final computation code for simulations, BRCA/CRC analyses and the six-cohort method comparison.

Plotting, download scripts, sensitivity tests, figure maintenance, historical tables and local audit records are not distributed.

## Installation

Use Python 3.10 and R 4.3. Install the R packages listed in `R-packages.txt`, and the Python dependencies:

```sh
python -m pip install -r requirements-baselines.txt
```

Set the Rscript executable and local input paths in the JSON configuration files. Data must already be present locally; the programs do not download data. IntegrAO is bundled under its MIT license. NEMO and MSNE use local implementations; see `THIRD_PARTY_NOTICES.md`.

## Three main entry points

| File | Computation |
| --- | --- |
| `run_imgf.py` | Generate the simulation, construct missingness scenarios, run four methods and calculate NMI/ARI. |
| `run_real_cohorts.py` | Run formal BRCA/CRC integration, clustering, survival statistics, pathway enrichment, reference-subtype association, classifier evaluation and external prediction. |
| `run_formal_survival_comparison.py` | Prepare local inputs and calculate the formal six-cohort log-rank P-value comparison. |

## Simulation

```sh
python -B run_imgf.py --config config/default.json --stage all
```

The final design uses 500 samples, 15 imbalanced classes, delta 0.8, four missingness scenarios and overlap ratios 0.1 through 0.9. The data-generation seed is 20260929; the analysis seed is 42. The `simulation_dir`, `results_dir`, `logs_dir` and `reports_dir` configuration keys can override output paths.

Outputs include missingness masks, per-method labels, NMI/ARI, fused graphs, diffusion-map coordinates and the IMGF final `union_graph.csv.gz`.

## Formal BRCA and CRC analyses

```sh
python -B run_real_cohorts.py --cohort BRCA --stage all
python -B run_real_cohorts.py --cohort CRC --stage all
python -B run_real_cohorts.py --cohort CRC --stage external
```

| Setting | BRCA | CRC |
| --- | --- | --- |
| Overlap ratio | 0.6 | 0.7 |
| Clusters | 5 | 4 |
| DM dimensions | 3 | 3 |
| Reference subtypes | PAM50 | CMS |
| External cohort | METABRIC | GSE39582 |
| Selected external classifier | KNN | SVM |
| External survival endpoint | DFS | OS |

Configure inputs in `BRCA/config/default.json`, `CRC/config/default.json` and their corresponding `downstream.json` files. BRCA uses local `BRCA1.RData`, reference labels, PAM50/clinical annotations, a mutation table and METABRIC expression/clinical data. CRC uses standalone mRNA, methylation, miRNA and clinical CSV tables, plus GSE39582 RData. Preserve the reviewed CRC self-numbered patient IDs and row correspondence. Pathway analysis requires a local GMT gene-set file.

The `core` stage computes fusion, coordinates, labels, survival statistics and enrichment. The `downstream` stage computes reference associations and five-classifier/seven-omics-combination evaluation; BRCA also prepares mutation summaries and runs its selected external classifier. For CRC, run `--stage external` after reviewing classifier results. The `all` stage runs core followed by downstream. Individual stages are listed by `--help`.

External prediction uses mRNA features shared with the external cohort; it does not reconstruct unobserved methylation or miRNA measurements. Outputs are numeric tables, labels, matrices, embeddings, classifier metrics and external predictions. No figures are rendered.

## Six-cohort comparison

Place the local files together, for example under `D:/Mysoftware/R/data`: `ACC.RData`, `BRCA1.RData`, `GBM.RData`, `CGGA_LGG.RData` and `HNSC.RData`. Each file must contain numeric patient-by-feature matrices `mydatGE`, `mydatME` and `mydatMI`, plus a `survival` table in matching patient order. The CGGA-LGG input contains the adopted 86 WHO grade II/III patients and 42 deaths; OS time is in days.

CRC is prepared from the same standalone CSV input configured for formal CRC analysis. The separate TCGA-ID CRC dataset is not substituted.

```sh
python -B run_formal_survival_comparison.py --stage prepare --data-dir D:/Mysoftware/R/data
python -B run_formal_survival_comparison.py --stage pvalues
```

Prepared inputs use `formal_survival_comparison/prepared/<cohort>/`. K is fixed before survival evaluation: ACC=8, BRCA1=5, CRC=4, GBM=6, CGGA_LGG=5 and HNSC=6. Four methods are evaluated at overlap ratios 0.4, 0.5, 0.6 and 0.7, producing 96 nominal global log-rank P values. Methods share a missingness mask within each cohort and ratio. These are single-seed analyses.

Use `--stage assemble` to rebuild long/wide tables from completed tasks. `--dry-run` describes the protocol without running models. If inputs, code or settings change, use a new `--output-root` to avoid mixing cached computations.

## Core modules

| File | Role |
| --- | --- |
| `src/code_integrao_fusion.R` | Standardization, affinity construction, stable normalization, KNN sparsification and partial-overlap graph fusion. |
| `src/pipeline.py` | Missingness, DM, Procrustes alignment, patient-ID merging, clustering and method dispatch. |
| `src/real_cohort_analysis.py` | BRCA/CRC preprocessing, formal IMGF computation and survival/reference statistics. |
| `src/brca_downstream.py` | PAM50/mutation summaries, classifier training, DM projection and METABRIC prediction. |
| `src/crc_downstream.py` | CMS association, classifier evaluation and GSE39582 prediction; reuses shared DM/classifier functions. |
| `src/functional_analysis.R` | Differential-expression ranking and limma/fgsea enrichment. |
| `src/survival_comparison.py` | Local input preparation, shared masks and isolated six-cohort workers. |
| `src/es_num_graph.R` | Supplied rotation-cost K estimator. |
| `src/select_k_from_union_graph.R` | Numeric K scores and local-minimum suggestions from the final affinity matrix. |
| `src/baselines_local.py`, `src/vendor/integrao/` | Comparator implementations. |

Shared defaults: fifth non-self neighbor affinity scale, fusion KNN=20, five fusion iterations, three DM dimensions and K-means with 50 initializations. K-means uses unified DM coordinates; the second-affinity graph supports K assessment.
