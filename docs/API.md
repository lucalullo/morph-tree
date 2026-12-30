# Public API and compatibility

`MorphTreeClassifier` handles binary and multiclass classification.
`MorphTreeRegressor` handles single-target numeric regression. Both support
`fit(X, y)`, `predict(X)` and `score(X, y)`. The classifier returns accuracy
from `score` and the regressor returns R². For targets with a large common
offset and very small variance, the regressor uses exact accumulation to
avoid losing precision when centering the targets.

Resolve NumPy masks before passing an array to the estimator. For example,
use `X.astype(float).filled(np.nan)` for masked numeric features if masked
entries represent missing values. For masked targets, remove the affected
rows from all aligned inputs before fitting.

| To do this | Start with |
| --- | --- |
| Control [training](#training-options) | `get_params()`, `set_params()`, `fit()` |
| Examine [selection and cost](#selection-and-cost) | `get_search_report()`, `get_mutation_history()`, `cost_report()` |
| Inspect [features and predictions](#model-inspection) | `get_feature_report()`, `permutation_importance()`, `explain_prediction()` |
| Generate [reports and plots](#reports-and-plots) | `training_report()`, `plot_importance()`, `plot_tree()` |
| [Save or load a model](#model-files-and-checkpoints) | `save()`, `load()`, `morphtree.load_model()` |
| [Reuse a program](#reusing-a-learning-program) | `discover()`, `save_algorithm()`, `morphtree.load_algorithm()` |
| [Export a predictor or trainer](#standalone-exports) | `export_options()`, `export_standalone()`, `export_algorithm()` |

## Prediction outputs

`predict(X)` returns a NumPy ndarray of shape `(n_samples,)` for classification
and regression. Numeric class IDs retain exact identity, including large integers;
object dtype is used when coercion would lose identity. `predict_proba(X)` is a
float64 ndarray shaped `(n_samples,n_classes)`. Column j corresponds to
`classes_[j]`. All values are finite and in [0,1], and rows sum to one within
floating-point tolerance. The output check does not clip or renormalize them.
A single observation retains the sample dimension.

For binary classification, `model.predict_proba(X)[:, 1]` gives the probability
of `classes_[1]`. At exactly 0.5, `predict()` selects `classes_[1]`. In a
multiclass tie, it selects the first class with the highest probability.
Use `predict()` to reproduce the estimator's label decisions.

The public loader preserves these array shapes for historical models.
Low-level learner outputs, JSON serialization, reports, recipes and the CLI keep
their existing documented formats. NumPy is an explicit runtime dependency.

The package-level classes come from `morphtree.scalable`. The fixed input
caps in the legacy `morphtree.estimators` wrappers apply only to those
wrappers. See [data and resource limits](PUBLIC_API_LIMITS.md) for sizing
large fits and working with historical models.

## Training options

Defaults are `random_state=None`, `verbosity=0`, `use_optuna=True`,
`max_mutations=2`, `n_trials='auto'`, `n_jobs=1`, `mode='adaptive'`,
`operators='auto'`, `capacity=None`, `time_budget='auto'`, `memory_budget='auto'`,
`refit_full=True`, `checkpoint_dir='auto'`. Pass an integer seed to repeat
the random choices in the same environment. With `random_state=None`, each
fit draws a fresh seed and records it as `effective_seed` in the report.
The constructor parameter remains `None` after saving and loading.
Optuna and the autonomous trainer require resolved seeds in `[0, 2**32)`.
With Optuna enabled, an incompatible seed is rejected before input access or
training. The Python learner still accepts other integer seeds when Optuna is
explicitly disabled; its fitted predictor remains exportable, but autonomous
training export then fails explicitly rather than emitting an unusable trainer.

With `capacity=None`, screening and structural search start with two rounds.
Numerical tuning can select more rounds within the available time and memory.
An explicit `capacity={"n_estimators": 8}` fixes the count at eight, including
during numerical tuning. The automatic policy can select more or fewer rounds.
Two Optuna trials cover only the startup stage. See [choosing capacity](CAPACITY.md)
to compare automatic settings and fixed round counts.

Explicit `capacity` values for `l2` and `min_samples_leaf` also stay fixed
during numerical search. Optuna samples only the remaining free parameters.
When none are free, the estimator records zero trials and retains the frozen
configuration for finalization.

For Boost, `learning_rate` sets the step size. Each Bag member is a one-round
learner with a step size of 1, and `n_estimators` sets the number of members.

`n_jobs='auto'` selects the supported serial scheduler. It never spawns extra
workers outside the resource plan. `n_trials='auto'` proposes up to two trials.
For automatic Bag search, the remaining receipt allowance can admit fewer
trials while reserving the configured refit. An explicit trial count still
requires its full allowance.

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

## Model files and checkpoints

`morphtree.load_model(path, sha256=...)` selects the correct public task class.
The estimator method `load(path, sha256=None, workdir=None, memory_budget='auto')` validates typed JSON,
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
Local Windows paths can exceed 260 characters, including when a checkpoint
filename extends a shorter parent path beyond that length.
Checkpoint numbering has a minimum of four digits; later sequence numbers remain
loadable. Recovery verifies the saved model hash, call identity and actual
TRAIN/TRAIN_FULL role, and rejects a missing mandatory model.

## Standalone exports

`export_standalone(path)` exports a fitted standard-library predictor with its
documented Python-list results. `export_standalone(path, output_format='numpy')`
and `export_python(path, output_format='numpy')` instead export an independent
predictor returning the public NumPy shapes/dtypes, with NumPy as its only extra
dependency and no MorphTree import. Both default to `output_format='python'` to
preserve the dependency-free export contract. Training exports are separate.

`export_algorithm(path)` exports the supported frozen native Boost/Bag learner,
including its preprocessing learning rules. The generated module provides
`EvolvedClassifier` or `EvolvedRegressor`, with `fit(X, y)`, `predict`,
classification `predict_proba`, `save` and `load`. Check availability on the
fitted model before writing the trainer.

```python
options = model.export_options()
if options["trainer_supported"]:
    model.export_algorithm("learner.py")
else:
    print(options["reason"])
```

After a successful classifier export, import `EvolvedClassifier` from
`learner` and call `EvolvedClassifier().fit(X_new, y_new)`. The trainer
learns weights on the new data. It skips family selection, structural
discovery, SEARCH and Optuna. See [autonomous export](AUTONOMOUS_EXPORT.md)
for supported environments and an example.

`export_algorithm()` checks the actual program, parameters, seed,
primitives and runtime against the certificate registry. It can match an
individually certified configuration or a certified parameter-family contract.
A family contract specifies the allowed geometry, numerical domain and
environment. An out-of-scope configuration raises before the file is written.
`training_source_supported` in program/variant inspection describes whether its
native source is representable. `training_qualified` and `training_program_export`
describe the qualified public training export. An unavailable trainer can
still have a supported fitted predictor. Check `options["predictor_supported"]`.

## Reusing a learning program

`get_program_descriptor()` returns the versioned frozen-program identity with
explicit genome, every numerical parameter and the resolved seed. It does not
contain fitted weights. Missing numerical fields are rejected rather than filled
from implicit defaults; legacy model decoding is a separate unchanged contract.
Native save/load and predictor export also reject a foreign executable family
without its own faithful format, rather than writing an artifact whose behavior
would silently become that of a native Family.

`model.save_algorithm(path)` saves the frozen
program from a completed fit and returns the SHA-256 of the file.
`morphtree.load_algorithm(path, sha256=...)` verifies and returns the descriptor.
The descriptor carries the task, family, genome, numeric parameters and seed.
It contains no fitted encoder, class vocabulary or weights. Use `model.save()`
and `load_model()` to restore predictions, or `export_algorithm()` to obtain
a qualified autonomous trainer where supported.

A loaded historical model keeps its original fitted state. Its recorded recipe
and report remain available. A current program descriptor requires a
compatible freeze and training contract. When the saved model does not carry
that evidence, `get_program_descriptor()` and `save_algorithm()` raise an
explicit error.

`model.discover(X, y)` uses the ordinary structural discovery path and
returns the program at the structural freeze, with its pre-Optuna numerical
parameters. Discovery can train and compare native candidates. It leaves the
estimator's fitted state intact and records the work in `last_discovery_`.
Use `morphtree.save_algorithm(program, path)` to save this returned descriptor.
An ordinary `model.fit(X, y)` performs the full automatic training cycle.

Pass a descriptor as `MorphTreeClassifier(algorithm=program)` or
`MorphTreeRegressor(algorithm=program)` to train that exact learner. A fixed
program supplies the family, structural rules, numerical parameters and seed.
`fit(X, y)` learns fresh preprocessing, classes and weights from the supplied
training data. The fixed path skips screening, discovery, Optuna and refit.
Capacity overrides and conflicting seeds raise an error. For cross-validation,
choose the fixed program independently of every validation fold, or use ordinary
`fit()` to repeat discovery inside each fold.

## Selection and cost

`selection_metric="auto"` uses squared error for regression and log loss for
classification. Set `"mae"` for regression or `"brier"` or `"roc_auc"` for
classification to score screening, structural comparisons and post-freeze
Optuna trials on SEARCH. Brier compares the predicted probability vector with
the observed class vector. The ROC-AUC option minimizes `1 - ROC-AUC` using
`classes_[1]` as the binary positive class and unweighted macro one-vs-rest
averaging for multiclass. Ties receive half credit. Every fitted class must
appear in SEARCH. ROC-AUC ranks all SEARCH rows together and requires additional
memory for the scores and ranks. The native learner objective and OOF diagnosis
keep their existing definitions. The same SEARCH loss is minimized throughout selection.
The option applies to discovery and ordinary training with public controls.

Completed calls record non-overlapping elapsed and process CPU times for the
stages they run.
`cost_report()` separates preparation, discovery, numerical selection, refit,
fixed training and finalization where applicable. Discovery includes training
its candidate models. `process_cpu_seconds_by_stage` accounts for the Python
process and its threads, so concurrent work in the same process can contribute
to the measurement. The native-component durations are a separate breakdown
and can overlap these stages. A checkpoint records the time reached before its
write. A completed in-memory fit includes checkpoint finalization and training
state cleanup. For discovery-only calls, use `last_discovery_` for timing and
the sampled process memory observations. Historical models retain only the
measurements recorded when they were produced.

`model.inference_cost(X)` measures one call to `predict(X)`. For a
classifier, `model.inference_cost(X, method="predict_proba")` measures the
probability API. The report gives elapsed and process CPU time, the shape and
buffer size of the returned NumPy array, and process memory snapshots before
and after inference. The snapshots describe the boundaries of that call.
Training costs remain in `cost_report()`. Run measurements in separate
processes if initialization or other threads would affect the comparison.

## Training fragments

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

## Evaluation and diagnostics

Classification `evaluate()` reports class support and descriptive reliability
alongside accuracy, log-loss and class-vector Brier loss. Missing classes in an
evaluation group do not create observations: unavailable balanced accuracy/AUC
are reported as `None`. Brier is calculated in bounded blocks without changing
its definition, probabilities or selection rules.

`model.get_diagnostics()` returns the diagnostics retained during fitting.
Use `model.get_diagnostics(X, y, groups=groups)` to summarize a labeled set of
observations supplied by the caller. Provide one group identifier per row.
The report includes the mean loss and the row count and loss sum for each
observed tree, leaf, group and target class. Regression reports squared error
with a null class value. Classification reports log loss.

Leaf IDs belong to a specific tree in the fitted model. The same row contributes
once to each tree, so sum the rows and loss across cells within a tree only.
The diagnostic reads observations in bounded blocks within the estimator's
resource allowances. It counts every supplied row. Group identifiers describe
the observations and do not establish statistical independence.

Historical models support caller-labeled diagnostics through their fitted
encoder and original trees, within their original input limits. The no-argument
call returns an empty mapping when current-format fit diagnostics are absent.
Original fit evidence remains available through `report()`.

Optional `as_sklearn()` supplies parameter routing for supported sklearn
Pipeline/scorers; the base estimator already returns NumPy predictions.
No universal `check_estimator`, sparse input, sample weights,
metadata routing or cross-validation qualification is claimed.

## Command line

The console commands `morphtree inspect`, `predict`, and `export` accept
`--model` and optional `--sha256`; prediction takes `--input`, export takes
`--output`. `python -m morphtree` offers the same interface. Input JSON can be
positional rows or `{"columns": [...], "rows": [...]}`. The CLI uses the unified
loader and resource admission, including input beyond the historical 2 MiB cap.

## Model inspection

After fitting or loading a current classifier or regressor, display the model
in Jupyter, or use `print(model)` in a terminal. To follow a fit, pass
`verbosity=1` for stage messages or `2` for more detail on stderr, including
recorded mutations and completed Optuna trials. The default `0` suppresses
progress messages. Jupyter displays the last expression separately.
Assign it to a variable to suppress that output. Use `model.set_html_display(False)`
to switch off the model's HTML view.

### Structure and validation

The [worked notebook](../examples/scalable_notebook.ipynb) uses a training
split for fitting and reference rows, and a separate validation split for
importance. Reserve any final test partition for evaluation.

```python
structure = model.get_feature_report()
print(structure["features"][:10])
pairs = model.get_feature_interactions()
importance = model.permutation_importance(X_val, y_val, n_repeats=5, random_state=42)
print(importance["features"][:10])
explanation = model.explain_prediction(X_val[:1], reference=X_train[:3], n_orders=4)
print(explanation["baseline"], explanation["predictions"][0])
```

- `feature_importances_` gives normalized split counts in training column order,
  all zero for constant trees. `get_feature_importance(method="split")` returns the
  ranked structural report. Root counts, tree counts and mean depths describe
  usage across members. Multiclass reports also group trees by output.
  A binary classifier has a single underlying score.
- For each split, `ancestor_descendant_count` counts one occurrence per
  distinct *other* feature among its ancestors. Each unordered pair can occur
  several times in one tree. Its `tree_count` counts that tree once. Two
  features used only on separate branches contribute no pair. These counts
  describe tree structure and do not establish a predictive interaction.
- `get_feature_importance(X_val, y_val, method="permutation")` is equivalent to
  `permutation_importance`. Each score is the mean increase in MSE or log-loss
  over shuffles, even if training used another selection metric. Negative
  values mean the loss decreased. Each row has `values` for the individual
  changes and `std` for their population standard deviation. For classification,
  `by_class` conditions on the true label. Missing classes have no estimate.
  Pass `groups` to shuffle only within each group.
  Use an appropriate validation split. Correlated features can mask one another.
- A local explanation averages signed changes along randomly ordered paths
  from explicit reference rows to each observation. The baseline plus the
  contributions summed over features reconstructs the output, within numerical
  tolerance. Contributions have shape (rows, features, outputs) in regression
  or class probability space. Classifier outputs follow `classes_`. Regression
  has one output. Results depend on the references and on the sampled orders.
  They are neither exact TreeSHAP values nor causal effects.
- Supply `variant="pure"` or `"tuned"` to inspect retained alternatives.
  Use small explicit batches for perturbations. These operations need predictions
  but never refit. Keep labels and input rows aligned, including for pandas.

Use an integer `random_state` to reproduce the inspection (default `0`).
For a model that splits on *p* distinct features, permutation takes up to
`p * n_repeats` perturbed batch predictions. The default is 5 repeats, with a
range of 1–100. Local explanations sample `n_orders` feature orders per
reference row (default 8, range 1–64). Each order requires up to `p - 1`
intermediate batch predictions when *p* is positive. Limit the reference
set or repetitions to stay within the 4,096 perturbation or intermediate
prediction limit. Memory and time budgets also apply.

### Reports and plots

`model.training_report()` summarizes the original search, mutations, numerical
trials and recorded costs. Internal SEARCH values are selection measurements
before refitting. Use `model.training_report().export("training.html")` for a standalone
report, or choose `.json` or `.csv` (section, key, JSON value). Targets are
created exclusively unless you specify `overwrite=True`.

Install Matplotlib separately for charts. Each method returns an Axes and
accepts `ax=` for composition. Use `plot_importance()` for split shares or
`plot_importance(report=importance)` for the permutation result. Use
`plot_interactions()`, `plot_explanation(explanation, row=0, output=0)`,
`plot_training()`, `plot_evolution()` and `plot_optimization()` to inspect
the respective reports. Plot indices are zero-based. `plot_tree(tree_index=0,
member=0, max_depth=3)` shows encoded split bins, missing-value directions
and leaf weights. An ellipsis indicates a truncated branch. Choose a depth
from 0 to 6 and supply wider axes for large trees.

The original `model.export_report(path)` still writes the full JSON audit.

### Saving and portability

`model.save(path)` returns the SHA-256 string as before. Use
`receipt = model.save(path, return_format="result")` for a structured
receipt with `size_bytes`, `path`, `serialized_variants`, `selected_variant`
and `sha256`. Keep the expected digest in a trusted location and pass it
to `load(path, sha256=receipt.sha256)` when restoring the model.
Use `model.export_options()` to inspect the reason a trainer may be
unavailable before writing files. When the current environment lacks a
qualified autonomous trainer, keep the fitted predictor for inference or
use `model.save_algorithm(path)` with MorphTree installed to train again.
