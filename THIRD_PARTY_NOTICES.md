# Third-party software

## IntegrAO

`src/vendor/integrao/` contains the bundled IntegrAO implementation. Its copyright notice and MIT license are retained in `src/vendor/LICENSE`. The vendor files are unchanged.

## Cluster-number estimator

`src/es_num_graph.R` retains the supplied `es.num.graph` rotation-cost method. The affinity input checks and discretisation/scoring expressions are unchanged by this source cleanup.

## Baselines

`src/baselines_local.py` contains the project's local NEMO/MSNE implementations. They are not presented as unmodified official packages.

InterSIM, MOSD and the packages listed in the dependency files are external dependencies, not bundled copies.
