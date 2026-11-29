# MorphTree 2.2.0 - candidate for owner release review

MorphTree 2.2.0 extends Boost and Bag with applicable structural Frontier/partitions32 and typed compositions, maintaining screening, SEARCH-based acceptance, rollback, structural freeze before optional Optuna, refit and persistence. Fold-local preprocessing, explicit class order, public APIs and scoped standalone export remain governed by their recorded contracts.

The [direct benchmark](BENCHMARKS.md) recorded 1,462 scores among 1,488 terminal six-method slots without external tuning. The separate prospective [P9 study](benchmarks/P9_SCOPE.md) froze 2,626/3,370 ten-method slots and evaluated 234 all-ten allocations. It did **not** prove MorphTree superiority; the original P9 was **not** reproduced. On 2026-11-29 the owner explicitly accepted closure of the prospective study **with declared limitations**, thereby revising the scientific scope required for this release.

Six private hosted Windows/Linux × CPython 3.12-3.14 distribution profiles passed wheel/sdist, native and synthetic installed-training checks on source SHA-256 `1b81e95faf5c666f681f09fef4132eeb78dcc2412eaa7fe7f14c83d0e683f2d6` (CI run 46286171597). This document reconciles those results without changing learner or native C sources. The changed documentation produces a different reviewed source manifest and sdist, so **fresh same-commit official CI, review and separate owner publication approval remain required**.

[Release checklist](release/RELEASE_CHECKLIST.md) | [Qualification](docs/QUALIFICATION.md) | [Final evidence](docs/FINAL_RELEASE_RECONCILIATION_20261129.md)
