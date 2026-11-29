# Public API and compatibility

`MorphTreeClassifier` handles binary and multiclass classification;
`MorphTreeRegressor` handles numeric regression. Both expose `fit`, `predict`,
`score`, `get_params`, `set_params`, `save`, `load`, `report`, `get_search_report`,
`get_algorithm_program`, `get_recipe`, `get_diagnostics`, `get_mutation_history`,
`cost_report`, `available_variants`, `save_recipe`, `export_python`,
`export_standalone`, `export_algorithm`, `export_training_fragment` and
`get_program_descriptor`. Classification also has `predict_proba`.
`score` returns accuracy or R². `load_model` chooses the correct public task class.

`predict(X)` returns a NumPy ndarray of shape `(n_samples,)` for classification
and regression. Numeric class IDs retain exact identity, including large integers;
object dtype is used when coercion would lose identity. `predict_proba(X)` is a
float64 ndarray shaped `(n_samples,n_classes)`. Column j corresponds to
`classes_[j]`; all values are finite and in [0,1], and rows sum to one within
floating-point tolerance. The boundary validates without clipping or renormalizing.
`model.predict_proba(X)[:,1]` works directly. A single observation retains the
sample dimension. Public historical-model facades use the same array contract.
Low-level learner outputs, JSON serialization, reports, recipes and the CLI keep
their existing documented formats. NumPy is an explicit runtime dependency.

The package-level classes resolve to `morphtree.scalable`, not the legacy
`morphtree.estimators` wrappers. The legacy input caps do not apply to the
scalable task classes. See [public API and resource limits](PUBLIC_API_LIMITS.md)
for resource admission, historical-model limits and the scope of large-data tests.

Defaults are `random_state=None`, `verbosity=0`, `use_optuna=True`,
`max_mutations=2`, `n_trials='auto'`, `n_jobs=1`, `mode='adaptive'`,
`operators='auto'`, `capacity=None`, `time_budget='auto'`, `memory_budget='auto'`,
`refit_full=True`, `checkpoint_dir='auto'`. Explicit integer seeds are repeatable;
None draws a fresh seed for each fit and records it as `effective_seed` in the
report. The constructor parameter remains None, including after save/load.
Optuna and the autonomous trainer require resolved seeds in `[0, 2**32)`.
With Optuna enabled, an incompatible seed is rejected before input access or
training. The Python learner still accepts other integer seeds when Optuna is
explicitly disabled; its fitted predictor remains exportable, but autonomous
training export then fails explicitly rather than emitting an unusable trainer.
With `capacity=None`, initial screening/evolution uses two rounds; the final
numerical domain is resource-dependent and may select a larger round count.
Explicit `capacity={"n_estimators": 8}` fixes that profile's round capacity,
including final numerical search; it is not a promise of a higher capacity than
the automatic policy. Two Optuna trials are startup trials, not evidence of
adaptive TPE improvement. [Capacity comparisons](CAPACITY.md) document why
classifier and regressor defaults remain unchanged after the 2/4/8 pilot.

`n_jobs='auto'` selects the supported serial scheduler. It never spawns extra
workers outside the resource plan. `n_trials='auto'` resolves to two trials.

The mutation budget is a maximum attempt count. Default `operators='auto'`
keeps genuine family screening and nominates only applicable ordinary,
Frontier/partitions32 or typed structural programs. An applicability witness is
not a forecast of future predictive benefit. Explicit `operators=None` retains
the previous ordinary grammar. Accepted children can become parents of later
generations; SEARCH can reject every child. `max_mutations=0` is the static
control with the configured family screening. Final Optuna remains post-freeze.
The whole adaptive search/guard policy has no qualified autonomous trainer;
`export_algorithm` concerns a qualified frozen learner. See
[AUTONOMOUS_EXPORT.md](AUTONOMOUS_EXPORT.md) and [QUALIFICATION.md](QUALIFICATION.md).

`get_params(deep=False)` preserves constructor object identity. Deep access is
defensive. Empty `set_params()` preserves fitted state; invalid updates are
transactional; valid changes reset fitted state. A new fit after load is a new
complete training. A failed refit preserves the prior usable model and records
the failed attempt separately. Saved artifact destinations are not restored as
automatic output paths.

`load(path, sha256=None, workdir=None, memory_budget='auto')` validates typed JSON,
model graphs and recorded integrity. `workdir` accepts an existing local directory
path or PathLike with no link/reparse ancestors. The historical decoder uses it
for its cache; the current in-memory decoder needs no additional disk cache.
Historical 2.0.0 models are real subclasses of the current public task classes,
with original weights, state, reports and inference. They retain their historical
engine limits until a new scalable fit succeeds. No old weights are fabricated
or silently converted into a new model.

`stop_reason_` reports the recorded stop reason for the retained model. A
completed adaptive fit reports the structural stop reason when available and
uses `PLANNED_SEARCH_COMPLETE` as its fallback. Other recorded states include `FROZEN_PROGRAM_TRAINING_COMPLETE` for frozen trainers,
`PRESERVED_VERIFIED_TRAIN_ANCHOR_NOT_FINAL_REFIT` for recovered TRAIN anchors,
or `LEGACY_STOP_REASON_NOT_RECORDED` when no old reason was recorded. Historical
recorded reasons are preserved. A failed attempt does not replace the previous
model's reason. These are operational reasons, not proofs of optimality.

`save(path)` preserves genuine available variants. `selected` is the active
model, normally refitted on all eligible input. `pure` is the evolved TRAIN
model before numerical search. `tuned` exists only for a retained numerical TRAIN
winner. Neither alternate implies a second full-input refit. Explicit
`variant='selected'/'pure'/'tuned'` selects that actual state for save, recipes,
program inspection and inference export. Missing weights raise before writing
and never trigger training. `load_checkpoint(directory, stage='current'/'selected')`
recovers validated checkpoints; it does not resume training automatically.
Checkpoint numbering has a minimum of four digits; later sequence numbers remain
loadable. Recovery verifies the saved model hash, call identity and actual
TRAIN/TRAIN_FULL role, and rejects a missing mandatory model.

`export_standalone(path)` exports a fitted standard-library predictor with its
documented Python-list results. `export_standalone(path, output_format='numpy')`
and `export_python(path, output_format='numpy')` instead export an independent
predictor returning the public NumPy shapes/dtypes, with NumPy as its only extra
dependency and no MorphTree import. Both default to `output_format='python'` to
preserve the dependency-free export contract. Training exports are separate.

`export_algorithm(path)` exports the supported frozen native Boost/Bag learner,
including its preprocessing learning rules. The generated module provides
`EvolvedClassifier` or `EvolvedRegressor`, with `fit(X, y)`, `predict`,
classification `predict_proba`, `save` and `load`, without a MorphTree runtime:

```python
model.export_algorithm("learner.py")
from learner import EvolvedClassifier  # EvolvedRegressor for regression
trainer = EvolvedClassifier()
trainer.fit(X_new, y_new)
```

This is a new training operation on new data. It does not repeat family screening,
introspective discovery, SEARCH or Optuna. Read `EXPORT_MANIFEST` and the returned
export result: source support and authentic isolated parity qualification are
different claims. Public `export_algorithm()` checks the actual program, parameters, seed,
primitives and runtime against the certificate registry. It can match an
individually certified configuration or a certified parameter-family contract.
A family contract specifies the allowed geometry, numerical domain and
environment. An out-of-scope configuration raises before the file is written.
`training_source_supported` in program/variant inspection describes whether its
native source is representable; `training_qualified` and `training_program_export`
describe the qualified public training export. A source-only private research
artifact is explicitly unqualified and is not a replacement for that certificate.
The fitted predictor remains a separate export. Unsupported geometry or seed is
rejected; no executable rule is silently replaced or omitted.

`get_program_descriptor()` returns the versioned frozen-program identity with
explicit genome, every numerical parameter and the resolved seed. It does not
contain fitted weights. Missing numerical fields are rejected rather than filled
from implicit defaults; legacy model decoding is a separate unchanged contract.
Native save/load and predictor export also reject a foreign executable family
without its own faithful format, rather than writing an artifact whose behavior
would silently become that of a native Family.

`export_training_fragment(path)` exports a runtime-dependent training fragment,
with resolved seed, parameters, encoder and classes, bound to the exact runtime
manifest. Its `train_encoded` method accepts compact encoded TRAIN data, internal
numeric targets and exact provenance. It performs a new native training operation:

```python
identity = {
    "data": data_identity(encoded.source, targets, "TRAIN"),
    "preprocessing_sha256": encoder_digest(encoder),
}
trained = exported.train_encoded(encoded, targets, identity=identity)
```

The advanced helpers are `Encoder`, `Table`, `Input` in `morphtree.scalable_data`,
`detect_target` in `morphtree.scalable_target`, and `data_identity`/`encoder_digest`
in `morphtree.scalable_receipts`. Use `Encoder.from_state(SPEC['encoder'], resources)`
and transform the TRAIN table; classification targets use native I/Q buffers,
regression uses d. Signed q classification buffers remain accepted after range
validation. The fragment provides finite resource checks and an optional `check`
callback. It does not repeat screening, OOF, evolution or Optuna. The historical
2.0.0 exporter retains its original admitted-Session fragment contract.

Classification `evaluate()` reports class support and descriptive reliability
alongside accuracy, log-loss and class-vector Brier loss. Missing classes in an
evaluation group do not create observations: unavailable balanced accuracy/AUC
are reported as `None`. Brier is calculated in bounded blocks without changing
its definition, probabilities or selection rules.

Optional `as_sklearn()` supplies parameter routing for supported sklearn
Pipeline/scorers; the base estimator already returns NumPy predictions.
No universal `check_estimator`, sparse input, sample weights,
metadata routing or cross-validation qualification is claimed.

The console commands `morphtree inspect`, `predict`, and `export` accept
`--model` and optional `--sha256`; prediction takes `--input`, export takes
`--output`. `python -m morphtree` offers the same interface. Input JSON can be
positional rows or `{"columns": [...], "rows": [...]}`. The CLI uses the unified
loader and resource admission, including input beyond the historical 2 MiB cap.
