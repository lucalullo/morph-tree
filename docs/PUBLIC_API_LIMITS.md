# Data and resource limits

## Inputs

`MorphTreeClassifier` and `MorphTreeRegressor` accept dense tabular data.
Keep prediction columns aligned with the fitted schema. Categorical columns
use a vocabulary learned during fitting. Missing values and unseen categories
follow the encoder's routing rules. Sparse matrices and unsupported scalar
or schema types are rejected.

Use ordinary dense arrays. The scalable estimators and their exported
predictors reject NumPy `MaskedArray` inputs. Replace masked numeric features
with `NaN` explicitly, for example `X.astype(float).filled(np.nan)` for
a numeric masked matrix. Supply complete targets and group identifiers.
Never strip a mask with `np.asarray` or pass individual masked scalars.
Older exported programs and standalone trainers require the same input
preparation and may not detect masks.

The scalable classes estimate work and memory from the input shape and
available resources. The fixed input caps on legacy wrappers do not apply
to the scalable classes. Loading a historical model preserves its original
decoder and inference limits until a new fit succeeds.

## Training

`time_budget` is measured in seconds and `memory_budget` in bytes. Automatic
values depend on the input and the available resources. Estimates and
cooperative checks cannot guarantee a hard operating system limit.

The initial split, out-of-fold preprocessing and Bag sampling are part of
training. With `refit_full=True`, the final refit uses all eligible rows.
A candidate can be rejected or stopped before its requested work completes.
Inspect `stop_reason_` and `cost_report()` for the recorded outcome.

## Prediction and storage

Prediction uses internal blocks and preserves input order. The returned
array still requires memory for all rows, and classification probabilities
require one column per class. Save and load also require working memory.
Measure peak memory on representative data before sizing a deployment.

A successful shape or resource check does not demonstrate that a complete
fit will finish on the same data. The library makes no universal claim
about maximum rows, columns, cardinality, throughput or memory use.

[API](API.md) | [Capacity](CAPACITY.md) | [Architecture](ARCHITECTURE.md)
