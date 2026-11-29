# MorphTree benchmarks

The benchmark records cover distinct evaluation scopes. Results must be interpreted within their recorded protocols; no universal predictive or computational advantage is established.

| Scope | Evidence |
|---|---|
| Historical reference | 36 results on four datasets and nine methods; previously exposed evaluation. |
| Direct exploratory comparison | Six methods, 248 allocations, 127 sources; 1,462 of 1,488 scores measured on FIT/SEARCH. |
| Prospective EVAL comparison | Ten methods, 234 complete common allocations; 744 of 3,370 planned main slots were not frozen. |

## Methodology and results

- [Complete benchmark report](../BENCHMARKS.md)
- [Preliminary reference results](results/README.md) and [protocol](protocol.json)
- [Direct comparison data](results/direct_no_optuna_20261129.json), [CSV](results/direct_no_optuna_20261129.csv) and [exclusions](results/direct_exclusions_20261129.csv)
- [Prospective EVAL scope](P9_SCOPE.md), [summary](results/p9_prospective_summary_20261129.json) and [common-case ranks](results/p9_prospective_ranks_20261129.csv)
- [Historical capacity comparison](../docs/CAPACITY.md) and [qualification](../docs/QUALIFICATION.md)

## Figures

- [Direct comparison: first places](results/direct_first_places.svg)
- [Direct comparison: mean rank](results/direct_mean_rank.svg)
- [Historical predictive loss](results/predictive_loss.svg)
- [Historical worker wall time](results/worker_wall_time.svg)
- [Historical process private memory (private commit)](results/private_commit.svg)

The repository includes recorded metrics and figure-generation scripts. Raw datasets, individual target values, fitted models, private paths and research runners are not distributed. Figure regeneration does not reproduce the original training experiments. See the [benchmark report](../BENCHMARKS.md) for instructions and scope.
