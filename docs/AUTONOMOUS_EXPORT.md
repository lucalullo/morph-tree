# Autonomous learning-algorithm export

`model.export_algorithm(path)` exports the selected frozen native learner,
preprocessing rules, structure/growth program, aggregation and numerical
parameters. The resulting module provides `EvolvedClassifier` or
`EvolvedRegressor`, with `fit`, prediction, JSON persistence and reload. Its
runtime dependencies are NumPy and the Python standard library. Exporting
the program leaves its training data and fitted weights behind.

First, check whether your fitted model can export a trainer.

```python
options = model.export_options()
if options["trainer_supported"]:
    model.export_algorithm("learned_algorithm.py")
else:
    print(options["reason"])
```

After a successful classifier export, place `learned_algorithm.py` in
your working directory. You can now fit a classifier in an environment
with NumPy installed and no MorphTree installation.

```python
from learned_algorithm import EvolvedClassifier

algorithm = EvolvedClassifier().fit(X_new, y_new)
probabilities = algorithm.predict_proba(X_query)
algorithm.save('new-weights.json')
```

The standalone learner uses fixed defaults of 150 seconds and 1 GiB. Set
`time_budget` in seconds and `memory_budget` in bytes when constructing
the learner for larger workloads. These limits apply to the exported
learner's own fit. MorphTree's automatic resource planning applies during
discovery in the original estimator.

On Windows, if a local model path exceeds the interpreter's ordinary path
limit, give the exported learner's `save()` and `load()` methods an absolute
extended-length path such as `r"\\?\C:\models\weights.json"`. The same path
spelling works for an already certified export and preserves the exact model
bytes. These methods still enforce their usual model integrity checks.

Use `EvolvedRegressor` and `predict()` for regression. Calling
`export_algorithm()` on an unsupported configuration raises `ValueError`
before the file is written. Check `options["predictor_supported"]` separately
if you need predictions with the original weights.

The public gate consults the 36 named profiles, four supplementary keys,
four benchmark keys and the parameter-family registry. The completed V2
study comprises 36 ordinary, 24 Frontier and 20 typed native/autonomous
pairs. It verified preprocessing, model structure, weights, outputs and
standalone persistence within the frozen cases. Classification cases also
verified classes and probabilities.

The product source ships the validated registry with 24 ordinary, 12 Frontier
and five typed V2 descriptors. Call the same public method for each family.
The V2 gate checks the structural and numerical domain and the qualified
environment (64-bit Windows, CPython 3.12.10, NumPy 2.5.4, explicit Python).

## Generated programs and qualified trainer domains

The native planner can select Boost or Bag for regression, binary
classification or multiclass classification. Ordinary growth can combine
leafwise or depthwise growth with objective gain or objective gain times
balance. Applicable auto operators can also propose partition Frontier or
typed Boost-regression compositions. Every proposal still needs to pass
SEARCH. The chosen structure is frozen before numerical selection.

| V2 trainer domain | Registered contracts | Structural envelope |
|---|---:|---|
| Ordinary | 24 | Six task/family combinations with two growth policies and two split scores |
| Partition Frontier | 12 | Six task/family combinations with Frontier2 or Frontier3 using partitions32. The input contract allows one to 64 numerical or nominal columns and native missing-value handling. |
| Typed | 5 | Boost regression with one tree and three finite numerical features without missing values. Includes atomic2, atomic3, compose with three or four leaves, and extend with four leaves. An extend program requires an executable two-cut prefix. |

Within those envelopes, V2 requires the exact fixed parameters in each
descriptor. The common variable ranges are `l2` from 0.1 to 10,
`min_samples_leaf` from 2 to 8, and an integer seed from 0 to 2³²−1.
Ordinary and Frontier V2 vary from one to 4,096 estimators. Typed V2 fixes
one estimator. The registry records the remaining settings, including
`max_bins=15` and `learning_rate=1.0` for these V2 contracts.

The three retained V1 parameter descriptors are historical records. The
current primitive bundle differs from their recorded identity. For programs
in those three domains, the gate can use the corresponding qualified V2
descriptor. Exact historical certificates require their own executable
identity checks.

The search can produce valid models outside these trainer domains, including
models with a different bin count or learning rate. Those models may still
export a fitted predictor. The trainer gate checks the saved program
individually and refuses unsupported cases before writing trainer source.

## Export from a saved model

For a supported environment, select the Python backend when loading and
exporting a saved model.

```python
from morphtree import load_model, python_backend_scope

with python_backend_scope():
    model = load_model("model.json")
    options = model.export_options()
    if options["trainer_supported"]:
        result = model.export_algorithm("learned_algorithm.py")
        print(result.path, result.sha256)
    else:
        print(options["reason"])
```

The context applies to calls in the block. It also selects Python when the
original fit is run inside that block. The V2 certificate describes the
exported Python learning program. A C backend requires its own qualification.

To check applicability before writing a trainer, inspect
`model.available_variants()`. Read `training_qualified` and
`training_export_block_reason` on the entry marked `is_selected`.
If the export succeeds, the returned result includes the generated path
and SHA-256. If it is unavailable, you can still save the fitted model and
its recipe. Check the predictor and trainer options separately.

A trainer learns new weights for a fixed program. Repeating family selection,
diagnosis, mutation search, numerical tuning and refit selection requires
a new MorphTree search. Compare both approaches on held-out data before
choosing a reuse strategy.

[API reference](API.md) | [Qualification scope](QUALIFICATION.md)
