# IMGF

Multi-omics graph fusion for partially overlapping samples.

IMGF builds an affinity graph for each omics view, transfers information through shared samples, computes diffusion maps, aligns the view-specific coordinates, and clusters their merged representation. A second affinity graph supports network visualization and cluster-number assessment.

## Installation

Use Python 3.10 and R 4.3.1 for the recorded environment.

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

For the IntegrAO baseline, install the additional dependencies:

```bash
python -m pip install -r requirements-baselines.txt
```

R package requirements are listed in [R-packages.txt](R-packages.txt). MOSD is required for the formal Kaplan-Meier figure style.

This is a source export of the existing analysis. Machine-specific executable and input paths remain unchanged. Review [configuration](docs/configuration.md) before running. The optional path configurator previews changes before writing them.

## Main commands

Simulation benchmark:

```bash
python -B run_imgf.py --stage benchmark
```

BRCA or CRC analysis:

```bash
python -B run_real_cohorts.py --cohort BRCA --stage core
python -B run_real_cohorts.py --cohort CRC --stage core
python -B run_real_cohorts.py --cohort BRCA --stage classifiers
python -B run_real_cohorts.py --cohort CRC --stage classifiers
```

External prediction is a separate stage:

```bash
python -B run_real_cohorts.py --cohort BRCA --stage external
python -B run_real_cohorts.py --cohort CRC --stage external
```

The final six-cohort survival comparison has its own entry point:

```bash
python -B run_formal_survival_comparison.py --dry-run
```

It uses ACC, BRCA1, CRC, GBM, CGGA-LGG and HNSC at overlap ratios 0.4, 0.5, 0.6 and 0.7. See [formal comparison](docs/formal_survival_comparison.md) for input preparation, fixed K values and execution. The previous bar renderer is removed; the final figure uses dashed method lines in a two-by-two layout.

Use `--dry-run` with `run_real_cohorts.py` to inspect commands without executing the analysis. Commands that reuse existing labels, figures or fused graphs require those local artifacts.

## Configuration

| Analysis | Overlap | Clusters | DM dimensions | Fusion neighbors | Iterations |
|---|---:|---:|---:|---:|---:|
| Simulation | 0.1-0.9 | 15 | 3 | 20 | 5 |
| BRCA | 0.6 | 5 | 3 | 20 | 5 |
| CRC | 0.7 | 4 | 3 | 20 | 5 |

The core integration settings and figure typography follow the reviewed implementation. External validation uses KNN for BRCA and SVM for CRC, matching the formal results.

## Repository

```text
run_imgf.py                 Simulation entry point
run_real_cohorts.py         BRCA/CRC entry point
run_formal_survival_comparison.py  Final six-cohort comparison
prepare_cgga_lgg.py         Official CGGA-LGG input preparation
run_*.py                   Comparison and compatibility commands
src/                       Python and R modules
src/vendor/                Bundled IntegrAO source and license
config/                    Simulation and figure configuration
BRCA/config/               BRCA configuration
CRC/config/                CRC configuration
tests/                     Regression tests
scripts/                   Local path setup
docs/                      Inputs, entry points and configuration
```

See [entry points](docs/entry_points.md) and [input files](docs/data.md). Patient data, generated results, caches, manuscripts and exploratory analysis directories are excluded.

Raw P-value tables, historical audits, temporary scripts and experiment history are kept locally and are not included in this source release.

## Tests

```bash
python -B -m unittest discover -s tests -p "test_*.py" -v
```

For the R regression check, provide the original reference implementation:

```bash
Rscript --vanilla tests/test_code_integrao.R . /path/to/code_integrao.R
```

The bundled IntegrAO source retains its [MIT license](src/vendor/LICENSE). No new license is assigned to the remaining source files in this export.
