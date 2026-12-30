# Comparing training procedures

Choose the control that answers your question. These settings change
different parts of a fit.

| Question | Control | Keep fixed |
| --- | --- | --- |
| Do structural mutations help? | `max_mutations=0` keeps family screening and disables mutation attempts. | Split, seed, capacity, tuning and refit |
| How does the Boost baseline perform? | `mode="baseline"` uses Boost without family competition or structural evolution. | Data and resource limits |
| What does numerical tuning add? | `use_optuna=False` skips the final numerical search. | Starting program and training data |
| Does reusing a program help? | Fit with `algorithm=program` on new training data. | Task, schema, held-out rows and evaluation metric |

For a structural comparison, start with the following pair and give each
estimator the same training split.

```python
from morphtree import MorphTreeClassifier

settings = dict(random_state=42, use_optuna=False)
adaptive = MorphTreeClassifier(**settings)
control = MorphTreeClassifier(**settings, max_mutations=0)
```

Record which family each estimator selected. Check the mutation history
for accepted and rejected changes. If every change was rejected, the two
paths can produce the same predictions at different training costs.

Evaluate the selected models on held-out data using the same metric. An
improvement in SEARCH can disappear after refit. When comparing execution
time, include preprocessing, unsuccessful trials, refit and export if those
steps are required in production.

[Methodology](../BENCHMARKS.md) | [Six-dataset results](../benchmarks/README.md) | [Earlier studies](../benchmarks/README.md#earlier-studies)
