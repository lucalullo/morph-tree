# Authentic preliminary reference results

These are 36 recorded fits of the previous qualified reference, not a final benchmark of the newly assembled engine. One fixed seed; previously exposed evaluation. All methods and adverse results are retained.

## diabetes

| Rank | Method | Loss | Fit wall s | Worker wall s | Job private MiB | Inference batch ms |
|---:|---|---:|---:|---:|---:|---:|
| 1 | morphtree_static_parent | 3655.94 | 39.8406 | 46.9646 | 139.336 | 441.027 |
| 2 | catboost | 3667.68 | 6.02473 | 14.0112 | 166.023 | 1.3133 |
| 3 | random_forest | 3681.54 | 3.36868 | 22.1593 | 219.016 | 5.5666 |
| 4 | morphtree_210 | 3869.61 | 52.6151 | 59.1703 | 125.941 | 381.52 |
| 4 | morphtree_220 | 3869.61 | 34.4293 | 40.1778 | 126.707 | 232.439 |
| 4 | morphtree_blind | 3869.61 | 55.2659 | 61.9778 | 128.32 | 382.998 |
| 7 | hist_gradient_boosting | 3928.4 | 4.21738 | 22.8664 | 219.332 | 1.222 |
| 8 | lightgbm | 4004.81 | 4.42347 | 21.9563 | 216.539 | 1.1051 |
| 9 | xgboost | 4952.2 | 4.23426 | 22.2329 | 217.207 | 1.5468 |

## breast_cancer

| Rank | Method | Loss | Fit wall s | Worker wall s | Job private MiB | Inference batch ms |
|---:|---|---:|---:|---:|---:|---:|
| 1 | lightgbm | 0.101893 | 2.74937 | 15.2096 | 215.969 | 2.0053 |
| 2 | catboost | 0.102871 | 12.3328 | 18.998 | 167.766 | 2.0803 |
| 3 | morphtree_210 | 0.11723 | 17.8021 | 21.1381 | 126.891 | 33.813 |
| 3 | morphtree_220 | 0.11723 | 17.9413 | 21.5579 | 128.086 | 32.9012 |
| 5 | hist_gradient_boosting | 0.121044 | 2.7524 | 16.0178 | 220.461 | 1.8627 |
| 6 | xgboost | 0.131587 | 5.01151 | 24.4726 | 221.004 | 3.1299 |
| 7 | morphtree_blind | 0.157361 | 14.2908 | 18.0876 | 129.457 | 40.3502 |
| 8 | morphtree_static_parent | 0.194988 | 13.2234 | 16.7716 | 128.449 | 34.0822 |
| 9 | random_forest | 0.403352 | 2.72641 | 16.0314 | 220.066 | 6.2131 |

## iris

| Rank | Method | Loss | Fit wall s | Worker wall s | Job private MiB | Inference batch ms |
|---:|---|---:|---:|---:|---:|---:|
| 1 | random_forest | 0.170528 | 2.78759 | 16.1108 | 218.41 | 5.8661 |
| 2 | xgboost | 0.186997 | 4.7081 | 21.4494 | 219.562 | 3.1771 |
| 3 | catboost | 0.208459 | 4.85186 | 12.8305 | 166.109 | 1.5197 |
| 4 | hist_gradient_boosting | 0.460829 | 2.70052 | 16.116 | 218.645 | 2.6983 |
| 5 | lightgbm | 0.552321 | 4.26384 | 22.8614 | 215.91 | 2.0228 |
| 6 | morphtree_210 | 0.670419 | 10.919 | 14.939 | 126.125 | 144.939 |
| 6 | morphtree_220 | 0.670419 | 17.6882 | 22.6417 | 127.078 | 222.488 |
| 6 | morphtree_blind | 0.670419 | 11.0184 | 15.3122 | 128.621 | 147.097 |
| 6 | morphtree_static_parent | 0.670419 | 15.5169 | 20.477 | 127.531 | 221.63 |

## wine

| Rank | Method | Loss | Fit wall s | Worker wall s | Job private MiB | Inference batch ms |
|---:|---|---:|---:|---:|---:|---:|
| 1 | morphtree_static_parent | 0.0169878 | 20.2648 | 24.0225 | 127.609 | 97.6696 |
| 2 | lightgbm | 0.0185837 | 4.04297 | 20.8003 | 216.434 | 1.7791 |
| 3 | hist_gradient_boosting | 0.0474866 | 4.07437 | 21.8252 | 218.621 | 4.0046 |
| 4 | catboost | 0.113725 | 9.03657 | 16.7311 | 166.211 | 1.8459 |
| 5 | xgboost | 0.144894 | 5.36891 | 22.9864 | 218.664 | 2.5446 |
| 6 | random_forest | 0.152701 | 4.23184 | 21.9624 | 219.137 | 12.3909 |
| 7 | morphtree_210 | 0.156285 | 29.169 | 32.9451 | 125.957 | 111.598 |
| 7 | morphtree_220 | 0.156285 | 29.1513 | 33.0633 | 126.719 | 108.413 |
| 7 | morphtree_blind | 0.156285 | 29.1519 | 32.9437 | 127.816 | 106.433 |

Pointwise paired block-bootstrap intervals and economic comparisons are retained in the JSON. They are exploratory, conditional on the frozen blocks and not corrected for multiplicity. UNKNOWN values are not replaced with zeros.
