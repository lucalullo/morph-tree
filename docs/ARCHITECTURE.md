# MorphTree 2.3.0 architecture

An ordinary `fit()` performs structural search, then freezes the learning
program before optional numerical tuning and refit. `discover()` returns a
descriptor at that freeze. Passing the descriptor as `algorithm=` to a new
estimator lets `fit()` learn preprocessing and weights directly from new
data. The [API reference](API.md) describes the two training paths.

After fitting, inspection reads the retained scalar trees, encoder and
training history. Structural reports count splits and feature pairs along
paths. Perturbation reports invoke the selected variant's prediction routine
on caller-supplied rows. They use a separate random generator. Reports and
plots are optional views over the results. They play no role in selecting a
model or deciding which mutations to accept.

## Learning engine

Python implements the Boost and Bag learners and decides which changes to
accept. Two compiled C kernels accelerate histogram construction and tree
traversal. The build compiles them in advance.

## One public fit, one final program

1. Learn preprocessing on the internal TRAIN partition. Compare the eligible
   families on SEARCH, the partition reserved for internal model selection.
2. Diagnose errors in the selected model. With `operators='auto'`, consider
   changes compatible with its task, family and split rules.
3. Fit the proposed child on TRAIN and compare it with its parent on SEARCH.
   The winner becomes the parent for the next generation, if any.
4. Record the stop reason and freeze the selected structure. A stop because
   the budget ran out leaves open the possibility of further improvement.
5. If enabled, tune numerical parameters with Optuna and refit on the full
   training set. Retain the selected model, program, ancestry and cost report.

When scoring a candidate requires only the mean loss, the small-input
path feeds each loss directly to the exact mean. Diagnostics that need
individual errors still retain them. ROC-AUC ranks all SEARCH rows together.

## Structural learning

Frontier lookahead evaluates a limited set of split combinations.
`partitions32` uses a shortlist of possible root splits. Typed compositions
combine predefined operations for supported Boost regression configurations
with three observed numeric features. The engine checks whether each
operation applies before proposing it for evaluation.

Use `max_mutations=0` to retain family screening without structural
changes. Use `mode="baseline"` to fit the Boost baseline. See the
[comparison guide](COMPARISON.md) for a matched evaluation.

## State and resource contracts

Saved models record preprocessing, missing-value and category routing, split
rules, weights, class order, constructor settings and ancestry. The loader
checks the JSON structure and verifies an expected digest when supplied.
The memory estimate determines whether a request can run. Actual resident
memory can differ. A checkpoint restores a fitted state. A new search can
repeat work and does not resume a tree partway through training.

Python remains the authority for mutable learning rules. C errors are not hidden
by silent fallback. Native loading and exact arithmetic qualification depend on
the operating system, interpreter and binary. Source builds compile the
kernels for the target system. Platform wheels include the compiled library.

## Automatic numerical capacity and reported cost

With default capacity, screening starts at two estimators, five leaves and
depth three. After freeze, the automatic policy allows up to two numerical trials.
An explicit `capacity={"n_estimators": 8}` fixes the estimator count.
Otherwise the planner sets the numerical upper bound from input shape and
available memory and time, up to 4,096 estimators. It uses 45% of the initial
time allowance for numerical candidates and refit. Automatic time starts at a
minimum of 150 seconds. Extending the forecast leaves the chosen domain fixed.

`report()["scalar_trees"]` totals the scalar trees reserved by all training
phases. `cost_report()["completed_scalar_trees"]` totals recorded completions.
The two agree in a completed fit. A multiclass round contributes one scalar
tree per class. The final model can therefore contain far fewer trees than the
reported cumulative work. Its parameters appear in `best_params_` and
`get_recipe()`. Use `available_variants()` to inspect retained states.
`save(path, variant="selected")` writes only the selected state. The default
bundle also stores available pure/tuned variants, deduplicated weight packets
and training history. [Capacity comparisons](CAPACITY.md)

## Native arithmetic and inference

The native binding validates buffer types, sizes, indices and tree graphs.
It checks the library and source identities before calling the C kernels.
The binding uses `ctypes.PyDLL`. A lock protects its 4 MiB packed-tree cache,
whose keys include the bitwise node contents. Batches below 128 rows use
Python traversal. Supported larger native batches use the C kernel.
The build uses MSVC `/fp:strict` or GCC `-fno-fast-math -ffp-contract=off`.
Historical exact-arithmetic comparisons use the same OS and interpreter.
Differences between platform math libraries can affect cross-OS results.
[Platform checks](QUALIFICATION.md)

## Numeric split scoring

The Python histogram backend evaluates the exact program
`OBJECTIVE_GAIN BALANCE MUL` directly for numeric features. It multiplies
the regularized gain by `2 * min(left_count, right_count) / parent_count`
before the minimum-gain check. A tie at 12 decimal places still selects the
first eligible cut and missing-value direction. Nominal features keep their
own scoring path.

Standalone trainers retain the original interpreter and its source identity.
Export checks both kernel identities. The same program, platform and parity
requirements apply to both paths.

## Dense prediction input

For numeric schemas, prediction can read NumPy float32 and float64 matrices
directly into the model's double-precision column buffers. Blocks of at least
32 rows use bounded vector operations. The reader preserves signed zeros,
normalizes missing values and rejects infinities. Smaller blocks and training
retain the scalar reader. Categorical columns use the fitted vocabulary.

## Two different exports

`export_python()` writes a fitted predictor. Both predictor formats store
DataFrame column names as plain strings, including NumPy string labels.
Named inputs are matched by column name at prediction time.

`export_algorithm()` writes a qualified frozen learning algorithm that can
train without MorphTree. Exporting
that algorithm does not export the adaptive discovery, Optuna or refit-selection
policy. Applicability and fidelity checks remain mandatory; see
[AUTONOMOUS_EXPORT.md](AUTONOMOUS_EXPORT.md).
