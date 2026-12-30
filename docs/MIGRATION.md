# Migrating to MorphTree 2.3.0

Existing applications can keep calling `fit()`, `predict()` and, for
classification, `predict_proba()`. The task classes retain their names.

## Loading existing models

Keep the original file and its SHA-256. Use `morphtree.load_model()` to
restore the learned weights and class order. Check predictions on known
rows before replacing a deployment. Calling `fit()` again trains a new
model. Older artifacts can lack inspection fields introduced later.

The default `save(path)` still returns a SHA-256 string. With
`return_format="result"`, read the digest from the receipt's `sha256`
attribute. Use structured reports in application code. Text and HTML
summaries are formatted for interactive use.

## Reusing a learning program

Use `discover(X, y)` when you need the learning rules instead of fitted
weights. The descriptor can be passed as `algorithm=` to an estimator for
a compatible task. A new fit learns its own preprocessing and weights.
For cross-validation, repeat discovery inside each training fold.

`export_python()` and `export_standalone()` write a fitted predictor.
For supported programs, `export_algorithm()` writes a trainer for new raw
data. Check `export_options()` before requesting it. Regenerate a
runtime-bound training fragment when its runtime identity changes.

[Installation](INSTALLATION.md) | [API](API.md) |
[Autonomous export](AUTONOMOUS_EXPORT.md)
