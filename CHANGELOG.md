# Changelog

## 2.3.0

- Discover a training program with `discover(X, y)`, save it and fit new weights
  with `algorithm=program`. Discovery preserves any fitted model on the estimator.
- Inspect feature usage, shared tree paths and permutation importance. Explain
  predictions relative to reference rows and plot the results.
- Choose a selection metric and inspect search decisions, numerical trials
  and resource use in the training report.
- Export reports to HTML, CSV or JSON. Request structured save receipts or keep
  the default SHA-256 return value.
- Reduce copying during loss aggregation and speed up prediction on dense
  NumPy arrays.
- Preserve string labels in exported predictors and improve R² accuracy for
  tightly clustered targets with large offsets.
- Reject masked NumPy arrays at the estimator boundary. Resolve the mask
  explicitly before passing data to the estimator.
- Support Python 3.12-3.15. See the [migration guide](docs/MIGRATION.md).

## 2.2.0

- Expanded automatic structural search with Frontier, partitions32 and typed
  compositions for supported Boost regression programs.
- Fitted preprocessing inside each training fold and extended autonomous
  training exports to qualified parameter families.

## 2.1.0

- Added native C kernels for histograms and tree traversal alongside the
  Python learning engine. Extended resource planning and model inspection.

## 2.0.0

- Introduced task-specific classifier and regressor interfaces, array
  predictions and compatibility with earlier saved models.

## 1.0.0

- Introduced adaptive tree fitting, model persistence, prediction exports
  and command-line inference for tabular data.
