# Migrating from MorphTree 2.1.0 to 2.2.0

The public task classes retain their names, constructor interface, prediction
array shapes and class-column ordering. Use a fresh environment for a reviewed
wheel, then verify the installed version and import location. Preserve the
original model files and their checksums. [Installation](INSTALLATION.md)

## Fitting and loading

A fresh `fit(X, y)` in 2.2.0 defaults to `operators="auto"`. Screening still
compares Boost and Bag. On applicable inputs, the engine can nominate
Frontier/partitions32 or typed compositions alongside the ordinary grammar.
SEARCH can accept a child or roll back. Set `operators=None` explicitly to use
the previous ordinary grammar with the current runtime. Loading a supported
historical model retains its saved weights and predictions. A subsequent
`fit()` learns a new model. [Public API](API.md)

## Reusing an algorithm

`export_python()` and `export_standalone()` write a fitted predictor.
For a certified frozen learner, `export_algorithm()` writes a module with a
raw-data `fit(X, y)` that runs independently of MorphTree. Call
`export_training_fragment()` for the runtime-bound encoded-data interface and
regenerate that fragment when its runtime identity changes. Retain the
qualified environment and the exported file's SHA-256 with each delivery.
[Supported trainer contracts](AUTONOMOUS_EXPORT.md)

## Historical package identities

The historical Python-only reference and native 2.1.0 release share a version
label. The native package superseded the temporary `3.0.0rc1` label. Match
historical references by their source or artifact hashes and preserve the
original tag and release assets. Package version, native ABI and serialized
model schema have separate identities. [Versioning](../release/VERSIONING.md)
