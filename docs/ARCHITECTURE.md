# MorphTree 2.2.0 architecture

The existing Python+C architecture is preserved. Python owns the native Boost
and Bag learning procedures, dataset analysis, screening, diagnosis, executable
mutations, SEARCH, rollback, generations, freeze, final Optuna and refit. The C
ABI accelerates verified histograms and tree traversal; it is not a vendor
learner and it never compiles at runtime.

## One public fit, one final program

1. Fit preprocessing on the permitted TRAIN partition and compare the native
   families under the configured plan. Select the real P0; do not force Boost.
2. Diagnose the current program. `operators='auto'` nominates only compatible
   implemented transformations. `operators=None` is the previous ordinary policy.
3. Train the genuine child. SEARCH either accepts it or retains the parent.
   A new accepted parent can provide a new diagnosis and further generations.
4. Stop with a recorded reason. A budget or rollback does not prove structural
   optimality. Freeze the selected program before numerical Optuna.
5. Select numerical parameters, perform the configured refit and retain one
   final model, programme, ancestry and resource report.

## New structural learning capability

Frontier lookahead evaluates a bounded joint split program beyond a greedy
single-split opportunity. `partitions32` is a root-selection strategy with a
bounded shortlist. Exact quadrature/applicability witnesses are checked before
nomination. Typed compositions are available only in their exact supported
Boost-regression/three-observed-numeric-feature capacity context. They are not
arbitrary algorithm generation or a universal oblique learner.

The normal fit has genuinely executed automatic Frontier2 ACCEPT then
Frontier3 ACCEPT on Wine. Log-loss on 25 SEARCH rows fell from 0.239278 to 0.207830 and then 0.187053.
The integrated source check subsequently completed both Optuna trials after
freeze and the full refit on 106 SOURCE rows. The winning numerical trial
selected 884 estimators with SEARCH log-loss 0.112189. The final model and
exports were saved. Independent predictive performance remains unmeasured in
this check. [Qualification](QUALIFICATION.md) · [Wine evidence](WINE_QUALIFICATION.json)

## State and resource contracts

Preprocessing, native missing/category routing, selected structural rules,
weights, class order, constructor state and genealogy are explicit. JSON models
are checksum-bound and validated before allocation/decoding. Memory forecasts
are admission bounds, not process RSS. Checkpoint evidence qualifies recovery
and deterministic cold restart; incremental continuation without recalculation
is not claimed.

Python remains the authority for mutable learning rules. C errors are not hidden
by silent fallback. Native loading and exact arithmetic qualification depend on
the actual OS, interpreter, library and administrative approval. This source
checkout deliberately contains no new prebuilt DLL.

## Automatic numerical capacity and reported cost

With default capacity, screening starts at two estimators, five leaves and
depth three. After freeze, two numerical trials are the automatic default.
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
[Historical measurements](NATIVE_MEASUREMENTS.json)

## Two different exports

`export_python()` writes a fitted predictor. `export_algorithm()` writes a
qualified frozen learning algorithm that can train without MorphTree. Exporting
that algorithm does not export the adaptive discovery, Optuna or refit-selection
policy. Applicability and fidelity checks remain mandatory; see
[AUTONOMOUS_EXPORT.md](AUTONOMOUS_EXPORT.md).
