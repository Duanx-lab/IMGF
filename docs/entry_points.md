# Entry points

| Command | Purpose |
|---|---|
| `run_imgf.py` | Generate simulations, run benchmarks, export networks and plot metrics. |
| `run_real_cohorts.py` | Run BRCA/CRC integration, clustering and downstream analyses. |
| `run_brca_downstream.py` | Compatibility wrapper for BRCA downstream stages. |
| `run_crc_downstream.py` | Compatibility wrapper for CRC downstream stages. |
| `run_delta_series.py` | Compare simulation settings across delta values. |
| `run_brca_overlap_survival.py` | Evaluate BRCA survival across overlap ratios. |
| `run_brca_overlap_survival_isolated.py` | BRCA survival sensitivity with temporary integration artifacts. |
| `run_crc_overlap_survival.py` | Evaluate CRC survival across overlap ratios. |
| `run_pancancer_survival_comparison.py` | Prepare cohorts, select K and compare survival P-values. |
| `run_crc_selfid_pvalue_comparison.py` | Prepare self-numbered CRC inputs or update historical numerical tables; no plotting stage. |
| `prepare_cgga_lgg.py` | Acquire and prepare the adopted 86-patient CGGA-LGG cohort. |
| `run_formal_survival_comparison.py` | Run the final six-cohort, four-overlap comparison and export the line figure. |
| `run_external_classifier_survival_comparison.py` | Evaluate external survival predictions for each classifier. |
| `run_crc_clinical_heatmap.py` | Draw the CRC clinical annotation heatmap. |
| `run_cohort_figure_refresh.py` | Refresh BRCA figures using archived CRC layout checks. |

The last two figure-maintenance commands and collection synchronization depend on local result tables or archive manifests. They do not reconstruct missing historical artifacts. Inspect `--help` for each command's arguments.

## Core modules

| Module | Role |
|---|---|
| `src/code_integrao_fusion.R` | Affinity kernel, normalization, sparsification and fusion. |
| `src/pipeline.py` | Missingness, diffusion maps, alignment, merging and clustering. |
| `src/real_cohort_analysis.py` | Cohort preparation, integration, survival and pathway stages. |
| `src/brca_downstream.py` | PAM50, mutation, classifier and METABRIC analyses. |
| `src/crc_downstream.py` | CMS, classifier and GSE39582 analyses. |
| `src/es_num_graph.R` | Rotation-cost cluster-number score. |
| `src/functional_heatmaps.R` | Pathway enrichment and heatmap data. |
| `src/baselines_local.py` | Local NEMO and MSNE implementations. |
| `src/plot_formal_survival_comparison.R` | Final 0.4/0.5/0.6/0.7 six-cohort line figure; PDF only. |

K-means uses the aligned, merged DM coordinates. The second-affinity graph does not replace that clustering input. Classifier evaluation retains the original preprocessing and split order; the independent validation experiments are not included in this source export.
