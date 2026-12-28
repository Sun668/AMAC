# Grouped evaluation

Each triple follows arrivals one, two and three. We combine the five held-out folds within each seed before taking the ratio of hits to issued labels and then average across seeds. Error is one minus accuracy. Coverage is the proportion with a reported label. The six orders reuse the same clips. T, A and V denote text, audio and vision.

Latest returns the newest channel's top class. Mean averages the probability vectors received so far. Fixed gates the mean with a threshold estimated on the calibration groups, retaining the last issued label below the gate and forcing a first report at the deadline. Pool averages the learned local outputs. AMAC adds quality and hidden features, recursive score updates and auxiliary supervision. The comparison measures the whole method.

Compulsory prediction evaluates the leading candidate even when the policy would wait. Fixed then reduces to Mean. Paired intervals in comparisons.json use 2,000 grouped bootstrap draws, retaining all seeds and orders per sampled group. They are pointwise intervals conditional on the fitted models. The supplement reports complete observations and order-by-seed checks. A group split does not guarantee unseen speakers or programs.

## What a revision changes

The locked comparison keeps the first visible label until the third arrival. A path that first reports at the third arrival contributes zero. Each method retains its original reporting time, so methods can start from different levels of accuracy. All percentages use every path. A correction changes a wrong label to a correct one. A new error changes a correct label to a wrong one. A change between two wrong labels contributes zero to the net gain. Intermediate switches that return to the first label are also neutral at the endpoint.

Each `revision.json` includes endpoint change rates, counts, gains and the paired difference between AMAC and Pool. The three elements of an interval field are the estimate and its 2.5th and 97.5th bootstrap percentiles. Files ending in `_groups.csv` contain anonymous counts by recording group or video identifier. Files ending in `_orders.csv` contain counts by order, seed and method. The column `spoiled` counts new errors. Sum the counts before dividing. Use the same group draws for all methods. The [verification code](../reproducibility/revision.py) recomputes intervals from these counts.

## EmotionTalk

19,250 clips in 15 groups. Minimum second-step coverage for AMAC across folds and seeds was 93.119%.

[Fold counts and orders](emotiontalk/result.json) · [Paired comparisons](emotiontalk/comparisons.json) · [Sensitivity checks](emotiontalk/supplement.json) · [Validation](emotiontalk/validator.json)

| Method | Accuracy (%) | Error (%) | Coverage (%) |
|---|---:|---:|---:|
| AMAC | 63.556 / 61.557 / 64.990 | 36.444 / 38.443 / 35.010 | 50.278 / 94.180 / 100.000 |
| Latest | 45.477 / 45.477 / 45.477 | 54.523 / 54.523 / 54.523 | 100.000 / 100.000 / 100.000 |
| Mean | 45.477 / 52.272 / 56.348 | 54.523 / 47.728 / 43.652 | 100.000 / 100.000 / 100.000 |
| Fixed | 47.103 / 52.535 / 56.006 | 52.897 / 47.465 / 43.994 | 91.718 / 98.071 / 100.000 |
| Pool | 59.234 / 57.881 / 60.237 | 40.766 / 42.119 / 39.763 | 49.896 / 93.969 / 100.000 |

### First report and final report

[Revision estimates](emotiontalk/revision.json) · [Grouped counts](emotiontalk/revision_groups.csv) · [Order and seed counts](emotiontalk/revision_orders.csv)

| Method | Locked (%) | Final (%) | Corrected (%) | New errors (%) | Gain (pp) | 95% interval (pp) |
|---|---:|---:|---:|---:|---:|---:|
| AMAC | 58.49 | 64.99 | 10.87 | 4.38 | +6.50 | [5.98, 7.05] |
| Latest | 45.48 | 45.48 | 19.87 | 19.87 | 0.00 | [0.00, 0.00] |
| Mean | 45.48 | 56.35 | 17.87 | 7.00 | +10.87 | [10.11, 11.67] |
| Fixed | 46.88 | 56.01 | 15.21 | 6.09 | +9.12 | [8.40, 9.90] |
| Pool | 54.88 | 60.24 | 9.71 | 4.35 | +5.36 | [4.81, 5.90] |

The paired AMAC minus Pool difference in net gains was +1.14 pp (95% interval [0.38, 1.87]). Differences use unrounded inputs.

### Compulsory prediction

| Method | Accuracy at steps 1 / 2 / 3 (%) |
|---|---:|
| Latest | 45.477 / 45.477 / 45.477 |
| Mean | 45.477 / 52.272 / 56.348 |
| AMAC | 51.259 / 59.733 / 64.990 |
| Pool | 48.547 / 56.331 / 60.237 |

### Accuracy by order at steps 1 / 2 / 3 (%)

| Order | AMAC | Latest | Mean | Fixed | Pool | AMAC revision gain (pp) |
|---|---:|---:|---:|---:|---:|---:|
| TAV | 61.536 / 59.571 / 65.287 | 45.278 / 46.603 / 44.551 | 45.278 / 53.200 / 56.348 | 45.919 / 53.044 / 56.151 | 54.145 / 55.948 / 60.237 | +8.28 |
| TVA | 61.536 / 63.782 / 65.261 | 45.278 / 44.551 / 46.603 | 45.278 / 50.795 / 56.348 | 45.919 / 51.140 / 56.078 | 54.145 / 58.161 / 60.237 | +6.37 |
| ATV | 63.910 / 59.503 / 65.020 | 46.603 / 45.278 / 44.551 | 46.603 / 53.200 / 56.348 | 51.253 / 54.027 / 56.135 | 60.715 / 56.052 / 60.237 | +7.68 |
| AVT | 63.910 / 61.571 / 64.795 | 46.603 / 44.551 / 45.278 | 46.603 / 52.821 / 56.348 | 51.253 / 54.060 / 56.016 | 60.715 / 59.372 / 60.237 | +6.72 |
| VTA | 65.167 / 63.537 / 64.876 | 44.551 / 45.278 / 46.603 | 44.551 / 50.795 / 56.348 | 44.891 / 50.600 / 55.834 | 64.120 / 58.343 / 60.237 | +4.34 |
| VAT | 65.167 / 61.303 / 64.700 | 44.551 / 46.603 / 45.278 | 44.551 / 52.821 / 56.348 | 44.891 / 52.465 / 55.823 | 64.120 / 59.413 / 60.237 | +5.60 |

## CH-SIMS v2

4,403 clips in 145 groups. Minimum second-step coverage for AMAC across folds and seeds was 90.957%.

[Fold counts and orders](chsimsv2/result.json) · [Paired comparisons](chsimsv2/comparisons.json) · [Sensitivity checks](chsimsv2/supplement.json) · [Validation](chsimsv2/validator.json)

| Method | Accuracy (%) | Error (%) | Coverage (%) |
|---|---:|---:|---:|
| AMAC | 78.250 / 74.302 / 77.108 | 21.750 / 25.698 / 22.892 | 49.597 / 93.766 / 100.000 |
| Latest | 44.371 / 44.371 / 44.371 | 55.629 / 55.629 / 55.629 | 100.000 / 100.000 / 100.000 |
| Mean | 44.371 / 57.249 / 63.866 | 55.629 / 42.751 / 36.134 | 100.000 / 100.000 / 100.000 |
| Fixed | 44.583 / 57.239 / 63.866 | 55.417 / 42.761 / 36.134 | 98.524 / 99.826 / 100.000 |
| Pool | 73.382 / 69.500 / 72.572 | 26.618 / 30.500 / 27.428 | 50.299 / 93.955 / 100.000 |

### First report and final report

[Revision estimates](chsimsv2/revision.json) · [Grouped counts](chsimsv2/revision_groups.csv) · [Order and seed counts](chsimsv2/revision_orders.csv)

| Method | Locked (%) | Final (%) | Corrected (%) | New errors (%) | Gain (pp) | 95% interval (pp) |
|---|---:|---:|---:|---:|---:|---:|
| AMAC | 72.06 | 77.11 | 7.90 | 2.85 | +5.05 | [4.42, 5.61] |
| Latest | 44.37 | 44.37 | 25.18 | 25.18 | 0.00 | [0.00, 0.00] |
| Mean | 44.37 | 63.87 | 27.00 | 7.50 | +19.49 | [17.92, 21.23] |
| Fixed | 44.66 | 63.87 | 26.53 | 7.32 | +19.21 | [17.65, 20.95] |
| Pool | 67.91 | 72.57 | 8.09 | 3.43 | +4.66 | [3.77, 5.63] |

The paired AMAC minus Pool difference in net gains was +0.39 pp (95% interval [-0.41, 1.18]). Differences use unrounded inputs.

### Compulsory prediction

| Method | Accuracy at steps 1 / 2 / 3 (%) |
|---|---:|
| Latest | 44.371 / 44.371 / 44.371 |
| Mean | 44.371 / 57.249 / 63.866 |
| AMAC | 64.454 / 72.311 / 77.108 |
| Pool | 60.767 / 67.848 / 72.572 |

### Accuracy by order at steps 1 / 2 / 3 (%)

| Order | AMAC | Latest | Mean | Fixed | Pool | AMAC revision gain (pp) |
|---|---:|---:|---:|---:|---:|---:|
| TAV | 80.937 / 75.316 / 77.069 | 63.593 / 46.991 / 22.530 | 63.593 / 64.342 / 63.866 | 63.624 / 64.365 / 64.002 | 75.829 / 73.824 / 72.572 | +3.10 |
| TVA | 80.937 / 78.018 / 77.258 | 63.593 / 22.530 / 46.991 | 63.593 / 62.548 / 63.866 | 63.624 / 62.531 / 63.843 | 75.829 / 72.640 / 72.572 | +1.88 |
| ATV | 76.049 / 75.614 / 77.001 | 46.991 / 63.593 / 22.530 | 46.991 / 64.342 / 63.866 | 47.316 / 64.334 / 63.888 | 71.560 / 73.760 / 72.572 | +4.71 |
| AVT | 76.049 / 69.474 / 76.993 | 46.991 / 22.530 / 63.593 | 46.991 / 44.856 / 63.866 | 47.316 / 45.099 / 63.797 | 71.560 / 61.350 / 72.572 | +8.99 |
| VTA | 76.021 / 77.897 / 77.258 | 22.530 / 63.593 / 46.991 | 22.530 / 62.548 / 63.866 | 22.487 / 62.509 / 63.888 | 69.314 / 72.713 / 72.572 | +3.19 |
| VAT | 76.021 / 69.211 / 77.069 | 22.530 / 46.991 / 63.593 | 22.530 / 44.856 / 63.866 | 22.487 / 44.485 / 63.775 | 69.314 / 61.428 / 72.572 | +8.44 |
