# Choosing model capacity

With `capacity=None`, MorphTree 2.3.0 starts screening at two rounds.
After the structure is selected, the numerical search may choose a larger
capacity within the time and memory budget. An explicit estimator count
stays fixed during numerical tuning.

```python
from morphtree import MorphTreeClassifier

model = MorphTreeClassifier(random_state=42, capacity={"n_estimators": 8})
```

For Boost the count controls sequential rounds. For Bag it controls the
number of members. A multiclass round can require several scalar trees.
Use `best_params_` to inspect the selected settings and `cost_report()`
to see the cumulative work, including candidates that were discarded.

## Choosing between automatic and fixed capacity

Test the automatic estimator alongside a small set of explicit capacities
on the same validation splits. Evaluate the selected configuration only
once on a separate test set. For classification, consider probability
quality as well as accuracy. For regression, compare errors in the same
target units.

An earlier six-dataset pilot compared 2, 4 and 8 explicit rounds. The
effect depended on the dataset and metric. It had no fully automatic
control, so it could not establish which setting was best for the default
API. Two startup trials also cannot establish a benefit from adaptive
numerical search.

[Example](../examples/capacity8.py) | [Resource limits](PUBLIC_API_LIMITS.md)
