# MorphTree

[![PyPI version](https://img.shields.io/pypi/v/morphtree)](https://pypi.org/project/morphtree/)

**Adaptive tree learning for tabular data, with structural evolution and a simple Python API.**

## Why MorphTree?

MorphTree learns tree-based models for binary classification, multiclass classification and single-target regression. It screens Boost and Bag families, selects a parent and evaluates changes to the rules used to learn its trees. A descendant replaces its parent only when it satisfies the internal selection criterion. Numerical and categorical inputs are encoded during fitting and the learned preprocessing is reused for predictions.

## Project status

Version **2.2.0** extends structural evolution with Frontier split search and supported compositions of split rules. Fitted predictors and qualified frozen learning programs can be exported for reuse. Structural evolution has not demonstrated a general predictive advantage. This source is a release candidate; final distribution checks and publication approval are pending. See the [release notes](https://github.com/lucalullo/morph-tree/blob/main/RELEASE_NOTES.md).

## Install

```bash
python -m pip install morphtree
```

The command installs the latest compatible release published on PyPI. The current source requires Python 3.12-3.14. Prebuilt wheels include native components on supported platforms; source builds require a C compiler. See the [installation guide](https://github.com/lucalullo/morph-tree/blob/main/docs/INSTALLATION.md) for compatibility and build requirements.

## Quick start

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from morphtree import MorphTreeClassifier

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model = MorphTreeClassifier(random_state=42).fit(X_train, y_train)
print("Test accuracy:", model.score(X_test, y_test))
```

The example uses scikit-learn (`python -m pip install scikit-learn`). The classifier also supports multiclass targets. For regression, use `MorphTreeRegressor` with a numerical target. See [usage and examples](https://github.com/lucalullo/morph-tree/tree/main/examples/). This example demonstrates the API, not the benchmark protocol.

## Highlights

- Binary and multiclass classification; single-target regression.
- Automatic numerical and categorical encoding and supported missing-value handling.
- Native tree-learning primitives and resource-aware training and prediction.
- Diagnostic structural evolution of Boost and Bag learning rules, with parent retention when changes are rejected.
- Optional final numerical optimization with Optuna after structural search.
- Inspectable learning programs and mutation histories (`get_algorithm_program`, `get_mutation_history`).
- Model persistence (`save`, `load`), standalone predictor export and qualified autonomous trainer export (`export_algorithm`).

## Benchmarks

| Scope | Evidence |
|---|---|
| Exploratory comparison | Six methods without external tuning; 248 allocations from 127 sources, evaluated on FIT/SEARCH rather than independent EVAL. |
| Coverage | 1,462 of 1,488 planned scores measured; MorphTree completed 222/248 allocations. |
| Prospective evaluation | Separate ten-method EVAL study; 234 complete common allocations. MorphTree mean rank 5.389 versus CatBoost 3.855. No systematic advantage over the static parent or prior MorphTree was established. |
| Technical evidence | Structural execution, persistence and scoped export qualification; separate from predictive benchmarks. |

The [benchmark overview](https://github.com/lucalullo/morph-tree/blob/main/benchmarks/README.md) links the methodology, measured results, figures, failures and numerical data. The exploratory and EVAL comparisons use different protocols and must be interpreted separately.

## When to use it

Use it when exploring adaptive tree-learning rules, inspecting structural decisions or reusing a qualified frozen learning program across training runs. A fitted model can predict directly without an export step.

## When to consider alternatives

Consider conventional tree ensembles when fast training or extensively validated predictive performance is the priority. MorphTree evaluates multiple candidates, and structural search may retain its initial program without improving predictive quality.

## Limitations

- No universal predictive, timing or memory advantage is established.
- Improvement on the internal SEARCH partition does not establish independent predictive benefit.
- Screening and descendant training add computational cost; refit can improve or worsen held-out predictions.
- Autonomous trainer export is limited to qualified structural, numerical and environment contracts.
- Performance and resource requirements depend on the dataset, program and search budget. See the [qualification scope](https://github.com/lucalullo/morph-tree/blob/main/docs/QUALIFICATION.md).

## Documentation

- [Usage and examples](https://github.com/lucalullo/morph-tree/tree/main/examples/)
- [API reference](https://github.com/lucalullo/morph-tree/blob/main/docs/API.md)
- [Installation](https://github.com/lucalullo/morph-tree/blob/main/docs/INSTALLATION.md)
- [Architecture](https://github.com/lucalullo/morph-tree/blob/main/docs/ARCHITECTURE.md)
- [Data and resource limits](https://github.com/lucalullo/morph-tree/blob/main/docs/PUBLIC_API_LIMITS.md)
- [Autonomous export](https://github.com/lucalullo/morph-tree/blob/main/docs/AUTONOMOUS_EXPORT.md)
- [Benchmarks](https://github.com/lucalullo/morph-tree/blob/main/benchmarks/README.md)
- [Qualification](https://github.com/lucalullo/morph-tree/blob/main/docs/QUALIFICATION.md)
- [Release notes](https://github.com/lucalullo/morph-tree/blob/main/RELEASE_NOTES.md)
- [Changelog](https://github.com/lucalullo/morph-tree/blob/main/CHANGELOG.md)
- [Contributing](https://github.com/lucalullo/morph-tree/blob/main/CONTRIBUTING.md)

## License

MorphTree is created by Luca Lullo and released under the [MIT License](https://github.com/lucalullo/morph-tree/blob/main/LICENSE), Copyright (c) 2026 Luca Lullo.

## Author

Created by [Luca Lullo](https://github.com/lucalullo).
