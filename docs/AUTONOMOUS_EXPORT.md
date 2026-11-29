# Autonomous learning-algorithm export

`model.export_algorithm(path)` exports the selected frozen native learner,
preprocessing rules, structure/growth program, aggregation and numerical
parameters. The resulting module provides `EvolvedClassifier` or
`EvolvedRegressor`, with `fit`, prediction, JSON persistence and reload. Its
runtime dependencies are NumPy and the standard library, not MorphTree, Optuna,
scikit-learn or a competing learner. Export itself does not train.

```python
model.export_algorithm('learned_algorithm.py')
# In a separate environment that does not contain MorphTree:
from learned_algorithm import EvolvedClassifier
algorithm = EvolvedClassifier().fit(X_new, y_new)
probabilities = algorithm.predict_proba(X_query)
algorithm.save('new-weights.json')
```

Use `EvolvedRegressor` for regression. Apply this example only after the public
export gate has accepted the actual selected program. Unsupported/unqualified
forms raise ValueError; a saved predictor is not evidence of a qualified trainer.

The public gate retains the 36 named profiles, four supplementary keys, four
benchmark keys and three V1 parameter-family contracts. The completed V2
study comprises 36 ordinary, 24 Frontier and 20 typed native/autonomous
pairs. It verified preprocessing, model structure, weights, outputs and
standalone persistence within the frozen cases. Classification cases also
verified classes and probabilities.

The product source ships the validated registry with 24 ordinary, 12 Frontier
and five typed V2 descriptors. Call the same public method for each family.
The V2 gate checks the structural and numerical domain and the qualified
environment (64-bit Windows, CPython 3.12.10, NumPy 2.5.4, explicit Python).
Installed pre-editorial wheel and sdist tests completed 12 autonomous retrainings within the certified Windows Python 3.12 scope; outside that scope, 30 expected trainer refusals were retained. Final reviewed distribution checks remain pending. [Qualification evidence](QUALIFICATION.md)

To export a saved model using the qualified Python backend:

```python
from morphtree import load_model, python_backend_scope

with python_backend_scope():
    model = load_model("model.json")
    result = model.export_algorithm("learned_algorithm.py")
print(result.path, result.sha256)
```

The context applies to calls in the block. It also selects Python when the
original fit is run inside that block. The V2 certificate describes the
exported Python learning program. A C backend requires its own qualification.

To check applicability before writing a trainer, inspect
`model.available_variants()`. Read `training_qualified` and
`training_export_block_reason` on the entry marked `is_selected`.
For example, three synthetic regression programs had certified grammar
structures but used `l2=0` and `max_bins=5`. Their applicable V2 descriptors
require `l2 >= 0.1` and `max_bins=15`. All three predictors exported. The gate
declined all three trainers. For an admitted profile the returned result
contains the generated path and SHA-256. [Recorded cases](QUALIFICATION.md)

The algorithm export does not reproduce the whole adaptive family search,
introspection, candidate selection, Optuna or SOURCE refit guard. Repeating that
whole discovery procedure and retraining a frozen algorithm have different
costs. Existing measured economic comparisons are in the benchmark JSON and
retain losses as well as time differences. Missing timings remain UNKNOWN.

Exact case identities, measured pair costs and receipt hashes remain in
the owner-held qualification evidence. The public [qualification summary](QUALIFICATION.md)
describes the validated scope without publishing raw datasets or models.
