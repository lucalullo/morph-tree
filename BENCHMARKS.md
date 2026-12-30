# Benchmark methodology

Evaluate the prediction task you intend to deploy. A model's SEARCH score
is used for selection. Estimate performance on observations that did not
influence the program, its parameters or the preprocessing.

## Design a comparison

1. Define the primary metric, split, random seeds and time and memory limits
   before comparing models. Keep related observations in the same partition.
   For forecasting, use only features available at prediction time.
2. Fit each estimator on the same training rows. Perform discovery inside
   each training fold. Reserve an independent test set for the final estimate.
3. Compare the default estimator with a matched control. Set
   `max_mutations=0` to retain family screening without structural mutations.
   Keep the capacity, tuning and refit policy consistent.
4. To isolate tuning, compare the same frozen program with and without
   numerical optimization. To isolate refitting, evaluate the actual models
   produced by the two refit policies.
5. Report held-out scores, coverage, failed runs, time and memory. For grouped
   data, summarize paired effects by independent group or source.

## Interpret the results

Record the task, library version, hardware, backend and configuration. Separate
the fitted model's size from the work spent on discarded candidates.
Use `cost_report()` for training costs and measure prediction latency on
a fixed batch after loading the saved model.

See [comparison controls](docs/COMPARISON.md), [capacity](docs/CAPACITY.md),
[six-dataset results](benchmarks/README.md) and
[historical study limits](benchmarks/README.md#earlier-studies).
