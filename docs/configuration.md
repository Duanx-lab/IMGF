# Configuration

## Paths

The source release contains the reviewed integration implementation and final analysis configurations. Before running on another machine, set the R executable, R library and input paths.

```bash
python scripts/configure_paths.py --rscript /absolute/path/to/Rscript --r-library /absolute/path/to/R/library --input-map config/paths.example.json
```

This command prints proposed replacements. Add `--write` to apply them to this checkout. It changes only the specified path strings; it does not install packages, copy input data or run an analysis. Edit the example mapping to point to the actual input files. Keys are existing input basenames or directory suffixes, and values are replacement paths.

The R reference source is required only by the original-source audit and equivalence test. The active fusion implementation is bundled as `src/code_integrao_fusion.R`.

For the standalone formal figure renderer, set `IMGF_R_LIBRARY` when packages are installed outside R's default libraries.

## Existing-run settings

BRCA's default configuration includes `fixed_predictions` and `downstream_upstream` paths for the promoted overlap-0.6 group. Those files are not bundled. To reproduce that exact group, restore the referenced labels and upstream artifacts. For a new integration run, use a separate copy of the configuration without those two reuse keys. Retain the scientific settings if reproducing the same experiment.

`src/sync_brca_formal_collection.py` checks an existing archive manifest before replacing collected figures. `run_cohort_figure_refresh.py` also checks archived CRC reference hashes. These checks are retained; they require the local archives and are not bypassed by this export. A missing archive can therefore stop the delivery step even after analysis outputs have been written.

The `all` simulation stage includes historical comparisons and an original-source audit. Use `benchmark` for the configured InterSIM comparison without those historical inputs.

## External classifier selection

The final external-validation settings are:

- BRCA: KNN, METABRIC, DFS.
- CRC: SVM, GSE39582, OS.

These defaults match the adopted formal external-validation results. The five-classifier comparison remains available as a separate command.

## Reproducibility

The simulation and cohort settings retain their seeds, overlap rules, DM dimensions, K values and classifier hyperparameters. Cleaning source comments changes file hashes, so cached tasks that fingerprint source files may run again in this checkout. Existing result directories are not copied or modified.
