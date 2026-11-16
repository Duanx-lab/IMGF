# Input files

Data are supplied separately. Keep raw measurements and patient identifiers unchanged when reproducing an existing analysis.

| Analysis | Required input |
|---|---|
| Simulation | InterSIM generates `omics1.txt`, `omics2.txt`, `omics3.txt` and `clusters.txt`. Existing simulation mode requires the same files. |
| BRCA | RData objects `mydatGE`, `mydatME`, `mydatMI` and `survival`; configured reference labels and gene sets. |
| CRC | mRNA, methylation and miRNA CSV matrices; the configured survival/clinical CSV and gene sets. |
| PAM50 | Clinical CSV with the sample, data-source and PAM50 fields configured in `BRCA/config/downstream.json`. |
| BRCA mutations | Mutation CSV with sample, gene and variant-class columns. |
| METABRIC | Expression RData object `metabric_exp` and the configured clinical CSV with DFS time/event fields. |
| GSE39582 | External expression/clinical RData selected in the CRC downstream configuration. |
| Pan-cancer comparison | A directory of cohort RData files compatible with `src/prepare_survival_comparison_rdata.R`. |

The cohort configurations define object names, column mappings, time conversions and output locations. Core processing writes patient-by-feature tables to each cohort's `data/processed` directory. Downstream stages consume saved predictions and processed tables from the core analysis.

No raw data, clinical records, mutation data, generated labels or fitted models are included in this repository.
