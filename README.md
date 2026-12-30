<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lucalullo/morph-tree/main/docs/assets/branding/logo-dark.svg">
    <img alt="MorphTree" src="https://raw.githubusercontent.com/lucalullo/morph-tree/main/docs/assets/branding/logo.png" width="420">
  </picture>
</h1>

[![PyPI version](https://img.shields.io/pypi/v/morphtree)](https://pypi.org/project/morphtree/)

**Adaptive tree learning for tabular data in Python.**

MorphTree 2.3.0 supports binary classification, multiclass classification
and single-target regression. Call `fit()` to learn how to preprocess your
data, grow trees and combine their predictions. Use `predict()` on new rows
or `predict_proba()` for class probabilities.

## Why MorphTree?

MorphTree can change the rules it uses to build trees. For example, it
can try a different way to score a split and compare the resulting model
with its parent. You can inspect each decision and reuse the selected rules
on another training set.

### Project status

Version 2.3.0 adds tools to inspect feature usage and training costs,
measure permutation importance on validation data and explain individual
predictions relative to reference rows. Training reports are available in
Jupyter and as HTML, CSV or JSON files.
See the [release notes](https://github.com/lucalullo/morph-tree/blob/main/RELEASE_NOTES.md)
and [qualification scope](https://github.com/lucalullo/morph-tree/blob/main/docs/QUALIFICATION.md).

### When to use it

Use MorphTree when you want to compare boosting and bagging on the same
task, trace how an ensemble changed during training, or train fresh weights
with a program you already selected.

### When to consider alternatives

If you need a fixed training procedure or have a tight time budget, consider
a conventional tree ensemble. MorphTree evaluates additional candidates and
can retain the initial program when none improves the selection metric.

## Install

Install MorphTree from [PyPI](https://pypi.org/project/morphtree/).

```bash
pip install morphtree
```

To pin the current release, use `pip install morphtree==2.3.0`.
MorphTree 2.3.0 requires Python 3.12-3.15. Windows x64 and Linux x86-64
wheels include the native backend. Source builds require a C compiler. See the
[installation guide](https://github.com/lucalullo/morph-tree/blob/main/docs/INSTALLATION.md)
for compatibility and build requirements.

## Quick start

Run the examples in order. Install scikit-learn (`pip install scikit-learn`)
for the sample data and split utility. Keep a validation set for inspecting
the model and a separate test set for the final score.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from morphtree import MorphTreeClassifier

dataset = load_breast_cancer()
X, y = dataset.data, dataset.target
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25, random_state=42, stratify=y_dev
)
model = MorphTreeClassifier(random_state=42).fit(X_train, y_train)
print("Validation accuracy:", model.score(X_val, y_val))
```

For class labels, call `model.predict(X_val)`. The columns returned by
`model.predict_proba(X_val)` follow `model.classes_`. The same classifier
accepts multiclass targets. Use `MorphTreeRegressor` for regression.
See [examples](https://github.com/lucalullo/morph-tree/tree/main/examples/).

## Structural evolution

By default, `fit()` compares eligible Boost and Bag models. It uses the
selected model's errors to propose changes to growth and split rules. Each
candidate must pass the selection checks on an internal partition called
SEARCH. If a candidate fails, MorphTree keeps the parent.

Once the structure is fixed, MorphTree can tune numerical parameters with
Optuna and refit on the full training set. Prediction uses the fitted
weights directly.

Use `max_mutations=0` to skip structural changes while retaining family
selection, `mode="baseline"` for a Boost baseline, or `use_optuna=False`
to skip numerical tuning. See [architecture](https://github.com/lucalullo/morph-tree/blob/main/docs/ARCHITECTURE.md)
and the [API reference](https://github.com/lucalullo/morph-tree/blob/main/docs/API.md).

## Inspect and reuse

Which features does the model use most often? Count how often each
feature appears in a split.

```python
print(model.training_report())
for row in model.get_feature_report()["features"][:5]:
    print(dataset.feature_names[row["index"]], row["split_count"], sep="  ")
```

Which features matter most for predictions? Shuffle one validation column
at a time and rank the mean increases in log-loss. A negative value means
the shuffled predictions had lower loss. Correlated features can mask
each other's contribution.

```python
importance = model.permutation_importance(X_val, y_val, n_repeats=3, random_state=42)
for row in importance["features"][:5]:
    print(f"{dataset.feature_names[row['index']]}  {row['importance']:+.4f}")
```

In a notebook, display `model` for a summary of the fitted learner. Set
`verbosity=1` when constructing the estimator to follow training stages.
Use `model.get_mutation_history()` to see which changes were accepted or
rejected. For a standalone report, run
`model.training_report().export("training.html")`.

With Matplotlib installed, `model.plot_importance()` shows split shares
and `model.plot_importance(report=importance)` shows changes in
validation loss. See the [inspection guide](https://github.com/lucalullo/morph-tree/blob/main/docs/API.md#model-inspection)
and [worked notebook](https://github.com/lucalullo/morph-tree/blob/main/examples/scalable_notebook.ipynb).

Save the fitted model to reproduce predictions. Use a fresh path for each
file and verify its digest when loading it.

```python
receipt = model.save("morphtree-model.json", return_format="result")
restored = MorphTreeClassifier.load("morphtree-model.json", sha256=receipt.sha256)
print("Test accuracy:", restored.score(X_test, y_test))
```

To train new weights with the same learning rules, save the program from
the completed fit. The example uses the same training split. You can also
use new data for a compatible task.

```python
import morphtree

digest = model.save_algorithm("morphtree-program.json")
program = morphtree.load_algorithm("morphtree-program.json", sha256=digest)
reused = MorphTreeClassifier(algorithm=program).fit(X_train, y_train)
print(reused.predict(X_val[:5]))
```

To run a separate search and get the program before numerical tuning,
use `discover(X_train, y_train)`. For cross-validation, keep discovery
inside each training fold. A program
chosen using validation rows would leak information into the comparison.

For deployment, `export_standalone()` writes a predictor with the fitted
weights. For a model fitted on a DataFrame, pass the same column names
to the predictor in any order. For supported programs and environments,
`export_algorithm()` writes a trainer that learns new weights using only
NumPy and the Python standard library. Check `model.export_options()` for availability and the
reason a trainer may be unavailable.
See [autonomous export](https://github.com/lucalullo/morph-tree/blob/main/docs/AUTONOMOUS_EXPORT.md)
and the [API reference](https://github.com/lucalullo/morph-tree/blob/main/docs/API.md).

## Limitations

- Structural changes can all be rejected. Comparing candidates still takes time.
- SEARCH influences model selection. Measure performance on a separate test set after refitting.
- Time and memory requirements depend on the data, program and search budget.
- A model that can export a fitted predictor may be outside the supported trainer profiles.

For context on the evaluation protocol and its limitations, see the [benchmark overview](https://github.com/lucalullo/morph-tree/blob/main/benchmarks/README.md),
[comparison guide](https://github.com/lucalullo/morph-tree/blob/main/docs/COMPARISON.md),
[capacity guide](https://github.com/lucalullo/morph-tree/blob/main/docs/CAPACITY.md),
and [benchmark methodology](https://github.com/lucalullo/morph-tree/blob/main/BENCHMARKS.md).

## Documentation

- [Installation](https://github.com/lucalullo/morph-tree/blob/main/docs/INSTALLATION.md)
- [API reference](https://github.com/lucalullo/morph-tree/blob/main/docs/API.md)
- [Architecture](https://github.com/lucalullo/morph-tree/blob/main/docs/ARCHITECTURE.md)
- [Data and resource limits](https://github.com/lucalullo/morph-tree/blob/main/docs/PUBLIC_API_LIMITS.md)
- [Examples](https://github.com/lucalullo/morph-tree/tree/main/examples/)
- [Autonomous export](https://github.com/lucalullo/morph-tree/blob/main/docs/AUTONOMOUS_EXPORT.md)
- [Qualification](https://github.com/lucalullo/morph-tree/blob/main/docs/QUALIFICATION.md)
- [Release notes](https://github.com/lucalullo/morph-tree/blob/main/RELEASE_NOTES.md)
- [Changelog](https://github.com/lucalullo/morph-tree/blob/main/CHANGELOG.md)
- [Roadmap](https://github.com/lucalullo/morph-tree/blob/main/ROADMAP.md)
- [Contributing](https://github.com/lucalullo/morph-tree/blob/main/CONTRIBUTING.md)

## License

MorphTree is released under the [MIT License](https://github.com/lucalullo/morph-tree/blob/main/LICENSE).
Copyright (c) 2026 Luca Lullo. Third-party packages retain their respective
licenses. See [Dependencies](https://github.com/lucalullo/morph-tree/blob/main/DEPENDENCIES.md).

## Author

Created by [Luca Lullo](https://github.com/lucalullo).

[Portfolio](https://www.lucalullo.dev/) · [Kaggle](https://www.kaggle.com/lucalullo) · [GitHub](https://github.com/lucalullo)
