# Reproduce the six-dataset CPU comparison

[Results and charts](../README.md) · [Main run](results.json) · [Short budget](budget.json)

## Scope and data

Each method receives the same outer training and test rows for a dataset.
The split seed and estimator seed are both **23017**. The test set is
excluded from model fitting, preprocessing and automatic model selection.
These are familiar development datasets. One split per dataset cannot
establish general superiority, significance or behavior under distribution shift.

| Dataset | Source | Features | Train | Test | Split |
| --- | --- | ---: | ---: | ---: | --- |
| Breast Cancer | scikit-learn `load_breast_cancer` | 30 | 426 | 143 | Stratified |
| Banknote | [UCI 267](https://archive.ics.uci.edu/dataset/267/banknote+authentication) | 4 | 1,011 | 337 | Stratified |
| Iris | scikit-learn `load_iris` | 4 | 111 | 38 | Stratified |
| Wine | scikit-learn `load_wine` | 13 | 133 | 45 | Stratified |
| Diabetes | scikit-learn `load_diabetes(scaled=False)` | 10 | 331 | 111 | Shuffled |
| Airfoil | [UCI 291](https://archive.ics.uci.edu/dataset/291/airfoil+self+noise) | 5 | 1,121 | 382 | Grouped |

Outside Airfoil we keep the first occurrence of each feature vector in
source order, then hold out 25% of the remaining rows. Banknote loses 24
duplicate rows and Iris loses one. Repeated vectors have identical targets
in these inputs. For Airfoil, `GroupShuffleSplit` holds out 25% of the 106
distinct combinations of angle, chord and free-stream velocity. No such
combination crosses the outer split. Internal searches retain each method's
usual row handling. Every worker checks its split against a digest over
the features, targets and ordered indices. The results contain no raw rows.

## Two comparisons

**Same settings within MorphTree.** [run.py](run.py) fits both versions
with automatic family and capacity, a 30 s time budget, 1 GiB memory
budget, one job, the same seed and no persistent checkpoints. It uses
the built-in mutation, numerical search and refit defaults. Each family
of other estimators has a fixed recipe. This comparison includes the cost
of MorphTree's search. A hundred boosting iterations, a hundred independent
trees and an automated search can consume very different amounts of CPU.

| Method | Version | Configuration beyond seed and single-thread limits |
| --- | --- | --- |
| MorphTree | 2.3.0 and 2.2.0 | Native Linux kernels, automatic settings above |
| XGBoost | 3.4.1 | CPU histogram method, 100 iterations |
| LightGBM | 4.7.0 | Deterministic column-wise training, 100 iterations |
| CatBoost | 1.2.10 | CPU, 100 iterations, file writing disabled |
| Random Forest | scikit-learn 1.9.1 | 100 trees |
| HistGradientBoosting | scikit-learn 1.9.1 | 100 iterations, early stopping disabled |
| Linear | scikit-learn 1.9.1 | Training-only standardization, logistic regression with at most 2,000 iterations or Ridge with α = 1 |

**Sensitivity to cost.** [budget.py](budget.py) runs only the two
MorphTree versions again at **1 s**, reversing their relative order.
The rule for this follow-up was set before its runs. A pair counts as
close in measured CPU time if both return predictions and the larger
fit CPU time is at most 1.05 times the smaller. We report all six pairs
and flag partial returns separately. This is a descriptive subset, with
no extrapolation to equal cost for the other libraries. The time budget
is cooperative. An operation in progress may take a little longer.

## Measurement

- The host CPU was an AMD Ryzen 7 255. Linux x86-64 ran in a network-isolated
  Debian Bookworm container with a one-CPU quota, 5 GiB RAM and no swap.
  Each fit runs in a fresh process, sequentially, with one numerical thread.
  The main run reverses method order on alternating datasets.
- `fit_s` measures elapsed time inside `fit` and `fit_cpu_s` measures
  process CPU time. Imports, dataset preparation and serialization fall
  outside those timers. Each model is trained once per setting.
- `predict_ms` is the median of seven warm calls on the whole test batch,
  including conversion to float64. Classification uses `predict_proba`,
  regression uses `predict`. `predict_us_row` divides batch time by row
  count. It estimates per-row time within that batch.
- `before_mib` and `peak_mib` are process high-water marks from Linux
  `ru_maxrss` before fitting and after prediction. They include imports,
  arrays and native libraries. Their difference cannot isolate model RAM.
- The main run records selected MorphTree JSON size in bytes. Other
  estimators use protocol 5 pickle, including the scaler for linear models.
  Format differences affect size. Each reload uses only bytes written by
  that worker. The worker checks exact prediction arrays and class labels.
- Accuracy and balanced accuracy use `predict`. ROC AUC uses class 1 for
  binary tasks and macro one-vs-rest for multiclass. Log loss uses natural
  logarithms. Regression reports RMSE, MAE and R² in the original target
  space. Compare errors within a dataset. Lower loss, RMSE and MAE are better.
- scikit-learn issued probability-sum warnings during the classification
  runs. The runner retained the original outputs, checked nonnegativity
  and finiteness, and required row sums within 0.000011 of one. Within
  that tolerance, normalizing a row can change its log loss by at most
  0.000011001 in absolute value. No failed check is counted as a score.
- `partial` denotes a usable model with incomplete training. The JSON
  records the reported training status, completed tuning events
  and selected round count. A retained parent need not include a
  final refit. `error` means a worker or validation failed.

## Local reproduction

Use Linux with CPython 3.12.3, a C compiler and the OpenMP runtime. Run
from the root of a disposable copy of the source tree. The wheel hook
compiles the kernel and updates native manifests in that copy. The commands
use a local wheel directory and a temporary virtual environment. Put the
2.2.0 Linux wheel and the dependencies, including Hatchling 1.27.0 and its
build requirements, in that directory. Save the original UCI ZIP files in
`$DATA` as `banknote+authentication.zip` and `airfoil_self_noise.zip`.
[run.py](run.py) checks their exact SHA-256 digests before reading them.

```sh
export WHEELS=/path/to/wheels DATA=/path/to/data
export PIP_NO_INDEX=1 PIP_FIND_LINKS="$WHEELS" PYTHONHASHSEED=0
WORK=$(mktemp -d)
python3.12 -m venv "$WORK/env"
. "$WORK/env/bin/activate"
python -m pip install numpy==2.5.4 scipy==1.17.1 scikit-learn==1.9.1 \
    optuna==5.0.0 threadpoolctl==3.8.0 xgboost==3.4.1 lightgbm==4.7.0 \
    catboost==1.2.10 pandas==3.1.0 joblib==1.6.0
python -m pip install --no-deps --target "$WORK/old" morphtree==2.2.0
python -m pip wheel --no-deps --wheel-dir "$WORK/wheel" .
python -m pip install --no-deps --target "$WORK/current" "$WORK"/wheel/*.whl
set -- --data "$DATA" --mt220-root "$WORK/old" --mt230-root "$WORK/current" --out "$WORK/out"
python -BsP benchmarks/quick/run.py "$@"
python -BsP benchmarks/quick/budget.py "$@"
python -BsP benchmarks/quick/chart_bench.py "$WORK/out/results.csv" "$WORK/out/figures"
printf '%s\n' "$WORK/out"
```

Check the version, split and prediction digests in the output, along with
training status. Time limits, compiler settings and hardware can affect
the selected model and timings. The comparison used the 2.2.0 Linux wheel
with SHA-256 `a5fbca676965ab150eee4c6f2da9fbf9b1213cb3b90d10a711a39643f98aada6`.
For 2.3.0 the Python modules came from this source tree. The Linux kernel
and platform descriptor came from a locally built wheel with SHA-256
`397f1ec2cc1dd31f68cf596f5f56aec424409857cacae287afb010e09fff09a5`
after matching ABI, C sources, loader and runtime files. The temporary
runtime inventory included the native binary. Both kernel hashes appear
in the JSON. The unchanged `python/SOURCE_MANIFEST.json` digest is
`5203a8b0faae7b26be79e361689c774c6e46a7d538540ca445230393e7d32825`.

