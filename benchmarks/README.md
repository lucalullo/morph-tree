# MorphTree benchmarks

Use the [evaluation protocol](../BENCHMARKS.md) to compare MorphTree 2.3.0
on your own task. See the [comparison guide](../docs/COMPARISON.md) for
controls and [capacity guide](../docs/CAPACITY.md) for round counts.

## Six datasets on one CPU

[Method and reproduction](quick/README.md) · [CSV](quick/results.csv) · [Full JSON](quick/results.json) · [One-second run](quick/budget.json)

MorphTree 2.3.0 and 2.2.0 returned **identical test prediction arrays on
all six splits**. Both selected Boost throughout. The median time for a warm
batch fell on every dataset with 2.3.0. The reductions ranged from 10.2%
to 67.6%. Process peak memory increased slightly on every split.

Of 48 runs, 44 completed training. On Iris and Wine both versions of
MorphTree retained a valid parent near the 30-second limit. An asterisk
marks these four partial results. All 48 returned models reproduced their
predictions exactly after saving and loading.

### Where the models differed

- **Breast Cancer.** Both MorphTree versions had the highest ROC AUC
  (0.98784). Logistic regression had the lowest log loss (0.12865).
- **Banknote.** Both versions tied XGBoost on accuracy, with 336 correct
  predictions out of 337. XGBoost had lower log loss (0.01249 vs 0.01849).
- **Iris and Wine.** CatBoost classified all 38 Iris test rows correctly.
  Logistic regression classified all 45 Wine test rows correctly.
- **Diabetes.** Ridge reached an RMSE of 57.63 against 65.99 for MorphTree.
- **Airfoil.** MorphTree had the second-lowest distinct RMSE (3.39),
  behind CatBoost (3.24). Its MAE of 2.47 was higher than the other
  tree baselines. The choice of error metric matters here.

The charts use a separate horizontal scale for each dataset. A shorter
line indicates lower log loss or RMSE. The other columns show accuracy
or MAE, followed by elapsed fit time in seconds.

| Breast Cancer · binary | Banknote · binary |
| --- | --- |
| ![Breast Cancer results](quick/figures/breast-cancer.svg) | ![Banknote results](quick/figures/banknote.svg) |
| **Iris · multiclass** | **Wine · multiclass** |
| ![Iris results, partial for both MorphTree versions](quick/figures/iris.svg) | ![Wine results, partial for both MorphTree versions](quick/figures/wine.svg) |
| **Diabetes · regression** | **Airfoil · regression** |
| ![Diabetes results](quick/figures/diabetes.svg) | ![Airfoil results](quick/figures/airfoil.svg) |

### Classification

Each cell gives **accuracy / log loss**. See the [CSV](quick/results.csv) for unrounded values.

| Estimator | Breast Cancer | Banknote | Iris | Wine |
| --- | ---: | ---: | ---: | ---: |
| MorphTree 2.3.0 | 95.80% / 0.1627 | 99.70% / 0.0185 | 94.74% / 0.1627\* | 93.33% / 0.2824\* |
| MorphTree 2.2.0 | 95.80% / 0.1627 | 99.70% / 0.0185 | 94.74% / 0.1627\* | 93.33% / 0.2824\* |
| XGBoost | 95.10% / 0.1975 | 99.70% / 0.0125 | 94.74% / 0.0708 | 93.33% / 0.1713 |
| LightGBM | 95.10% / 0.2595 | 99.41% / 0.0343 | 94.74% / 0.1172 | 93.33% / 0.2222 |
| CatBoost | 96.50% / 0.1482 | 99.41% / 0.0358 | 100.00% / 0.0419 | 95.56% / 0.1450 |
| Random Forest | 96.50% / 0.3749 | 99.41% / 0.0370 | 97.37% / 0.1010 | 95.56% / 0.1637 |
| HistGradientBoosting | 95.10% / 0.2362 | 99.41% / 0.0453 | 97.37% / 0.1024 | 91.11% / 0.3075 |
| Linear | 95.80% / 0.1286 | 99.11% / 0.0433 | 97.37% / 0.1650 | 100.00% / 0.0597 |

Each cell below gives **balanced accuracy / ROC AUC**. Multiclass AUC uses macro one-vs-rest.

| Estimator | Breast Cancer | Banknote | Iris | Wine |
| --- | ---: | ---: | ---: | ---: |
| MorphTree 2.3.0 | 94.34% / 0.98784 | 99.73% / 0.99989 | 94.66% / 0.99791\* | 93.52% / 0.98832\* |
| MorphTree 2.2.0 | 94.34% / 0.98784 | 99.73% / 0.99989 | 94.66% / 0.99791\* | 93.52% / 0.98832\* |
| XGBoost | 93.40% / 0.98176 | 99.73% / 0.99989 | 94.44% / 1.00000 | 94.44% / 0.99430 |
| LightGBM | 93.40% / 0.98092 | 99.46% / 0.99954 | 94.44% / 0.99791 | 94.44% / 0.99267 |
| CatBoost | 95.28% / 0.98595 | 99.46% / 0.99996 | 100.00% / 1.00000 | 96.30% / 0.99710 |
| Random Forest | 95.28% / 0.97809 | 99.46% / 0.99975 | 97.22% / 1.00000 | 96.30% / 0.99857 |
| HistGradientBoosting | 93.78% / 0.98176 | 99.40% / 0.99900 | 97.22% / 0.99581 | 91.67% / 0.99115 |
| Linear | 95.12% / 0.98763 | 99.19% / 0.99989 | 97.22% / 1.00000 | 100.00% / 1.00000 |

### Regression

Lower RMSE and MAE are better. Higher R² is better.

| Estimator | Diabetes RMSE | MAE | R² | Airfoil RMSE | MAE | R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MorphTree 2.3.0 | 65.9920 | 52.5581 | 0.3571 | 3.3917 | 2.4747 | 0.7938 |
| MorphTree 2.2.0 | 65.9920 | 52.5581 | 0.3571 | 3.3917 | 2.4747 | 0.7938 |
| XGBoost | 70.6784 | 55.8272 | 0.2625 | 3.4572 | 2.3235 | 0.7858 |
| LightGBM | 63.7528 | 49.2625 | 0.4000 | 3.4631 | 2.3529 | 0.7851 |
| CatBoost | 63.4054 | 50.7415 | 0.4065 | 3.2358 | 2.1913 | 0.8124 |
| Random Forest | 66.9759 | 52.4304 | 0.3378 | 3.4048 | 2.3955 | 0.7922 |
| HistGradientBoosting | 64.6455 | 50.1431 | 0.3830 | 3.4638 | 2.3603 | 0.7850 |
| Linear | 57.6349 | 47.0540 | 0.5096 | 4.9117 | 3.7954 | 0.5676 |

### Resource use

These are medians over six datasets, including the partial results.
Each model used one CPU thread. Fit times include automatic search where
applicable. The methods used different amounts of computation. Warm
prediction time per row is the batch median divided by its row count.
Peak RSS includes data and imports. Model size uses selected JSON for
MorphTree and protocol 5 pickle for the other estimators.

| Estimator | Fit (s) | Predict (µs/row) | Peak RSS (MiB) | Saved (KiB) |
| --- | ---: | ---: | ---: | ---: |
| MorphTree 2.3.0 | 1.7172 | 16.41 | 165.8 | 94.35 |
| MorphTree 2.2.0 | 2.8211 | 28.68 | 163.3 | 94.12 |
| XGBoost | 0.0195 | 1.87 | 166.2 | 232.46 |
| LightGBM | 0.0215 | 5.86 | 163.0 | 257.14 |
| CatBoost | 0.1035 | 3.79 | 189.3 | 117.54 |
| Random Forest | 0.0925 | 27.67 | 160.9 | 326.18 |
| HistGradientBoosting | 0.0651 | 7.52 | 160.9 | 211.76 |
| Linear | 0.0028 | 1.15 | 158.1 | 1.21 |

### Same settings across releases

Both MorphTree versions used automatic search under a 30 s time limit and
a 1 GiB memory budget. The table shows elapsed fit time and warm batch
prediction time. Each reduction compares the two batch medians on the
same rows. The model size increased slightly in four of six cases.

| Dataset | Rounds | Fit 2.2 (s) | Fit 2.3 (s) | Batch 2.2 (ms) | Batch 2.3 (ms) | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Breast Cancer | 45 | 3.040 | 1.853 | 9.011 | 3.693 | 59.0% |
| Banknote | 243 | 1.733 | 1.581 | 13.180 | 11.837 | 10.2% |
| Iris\* | 2 | 30.019 | 30.023 | 0.847 | 0.591 | 30.3% |
| Wine\* | 2 | 30.017 | 30.024 | 1.578 | 0.777 | 50.7% |
| Diabetes | 2 | 2.602 | 1.572 | 2.094 | 0.678 | 67.6% |
| Airfoil | 101 | 1.038 | 0.955 | 7.870 | 5.458 | 30.7% |

### Similar measured CPU cost

In a second run both versions received a one-second budget. They again
returned identical test predictions to each other on each split. The
scores below apply to **both versions**. A “Yes” in the last column means
the higher fit CPU time was within 5% of the lower one.

| Dataset | Metric | 30 s score | 1 s score | 1 s CPU 2.2 (s) | 1 s CPU 2.3 (s) | Within 5% |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Breast Cancer | Log loss | 0.16273 | 0.18032 | 0.657 | 0.549 | No |
| Banknote | Log loss | 0.01849 | 0.02515 | 0.306 | 0.351 | No |
| Iris\* | Log loss | 0.16271 | 0.16271 | 1.012 | 1.017 | Yes |
| Wine\* | Log loss | 0.28242 | 0.28242 | 1.010 | 1.018 | Yes |
| Diabetes | RMSE | 65.99203 | 65.28861 | 0.397 | 0.333 | No |
| Airfoil | RMSE | 3.39170 | 4.37515 | 0.304 | 0.298 | Yes |

Airfoil was the only completed pair within that CPU tolerance at one
second. Its RMSE increased with the shorter budget. Diabetes moved in the
opposite direction. Iris and Wine returned partial models again. No
equal-cost ranking of all eight methods follows from these results.

This exploratory comparison uses one public development split per dataset.
Repeated warm predictions measure timing variability within one fit.
They cannot quantify variation across training seeds or datasets.

## Earlier studies

These results concern earlier versions. They do not measure MorphTree 2.3.0.

| Study | Coverage | Interpretation |
| --- | --- | --- |
| Preliminary reference | 36 results on four datasets with nine methods | The evaluation data had been seen before. |
| Direct comparison | 1,462 of 1,488 planned scores across six methods | FIT and SEARCH were used for this exploratory analysis. |
| Prospective comparison | 234 complete ten-method comparisons on held-out data | 744 of 3,370 planned main runs did not reach the model freeze. |

The prospective comparison did not show a systematic advantage over the
static parent or the earlier MorphTree model. It did not complete the
original protocol. The 2.2.0 source history contains the associated
protocols, figures and result tables.

[Software qualification](../docs/QUALIFICATION.md) covers a different question:
whether the documented interfaces and artifacts behave as expected.
