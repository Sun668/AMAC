# Grouped evaluation

Each triple follows arrivals one, two and three. We combine the five held-out folds within each seed before taking the ratio of hits to issued labels and then average across seeds. Error is one minus accuracy. Coverage is the proportion with a reported label. The six orders reuse the same clips. T, A and V denote text, audio and vision.

Latest returns the newest channel's top class. Mean averages the probability vectors received so far. Fixed gates the mean with a threshold estimated on the calibration groups, retaining the last issued label below the gate and forcing a first report at the deadline. Pool averages the learned local outputs. AMAC adds quality and hidden features, recursive score updates and auxiliary supervision. The comparison measures the whole method.

Compulsory prediction evaluates the leading candidate even when the policy would wait. Fixed then reduces to Mean. Paired intervals in comparisons.json use 2,000 grouped bootstrap draws, retaining all seeds and orders per sampled group. They are pointwise intervals conditional on the fitted models. The supplement reports complete observations and order-by-seed checks. A group split does not guarantee unseen speakers or programs.

## EmotionTalk

19,250 clips in 15 groups. Minimum second-step coverage for AMAC across folds and seeds was 93.057%.

[Fold counts and orders](emotiontalk/result.json) · [Paired comparisons](emotiontalk/comparisons.json) · [Sensitivity checks](emotiontalk/supplement.json) · [Validation](emotiontalk/validator.json)

| Method | Accuracy (%) | Error (%) | Coverage (%) |
|---|---:|---:|---:|
| AMAC | 63.564 / 61.564 / 64.944 | 36.436 / 38.436 / 35.056 | 50.325 / 94.146 / 100.000 |
| Latest | 45.477 / 45.477 / 45.477 | 54.523 / 54.523 / 54.523 | 100.000 / 100.000 / 100.000 |
| Mean | 45.477 / 52.272 / 56.348 | 54.523 / 47.728 / 43.652 | 100.000 / 100.000 / 100.000 |
| Fixed | 47.103 / 52.535 / 56.006 | 52.897 / 47.465 / 43.994 | 91.718 / 98.071 / 100.000 |
| Pool | 59.353 / 57.981 / 60.532 | 40.647 / 42.019 / 39.468 | 50.012 / 94.112 / 100.000 |

### Compulsory prediction

| Method | Accuracy at steps 1 / 2 / 3 (%) |
|---|---:|
| latest | 45.477 / 45.477 / 45.477 |
| mean | 45.477 / 52.272 / 56.348 |
| AMAC | 51.246 / 59.715 / 64.944 |
| Pool | 48.541 / 56.454 / 60.532 |

### Accuracy by order at steps 1 / 2 / 3 (%)

| Order | AMAC | Latest | Mean | Fixed | Pool |
|---|---:|---:|---:|---:|---:|
| TAV | 61.484 / 59.633 / 65.200 | 45.278 / 46.603 / 44.551 | 45.278 / 53.200 / 56.348 | 45.919 / 53.044 / 56.151 | 54.291 / 55.927 / 60.532 |
| TVA | 61.484 / 63.735 / 65.203 | 45.278 / 44.551 / 46.603 | 45.278 / 50.795 / 56.348 | 45.919 / 51.140 / 56.078 | 54.291 / 58.354 / 60.532 |
| ATV | 63.934 / 59.440 / 65.015 | 46.603 / 45.278 / 44.551 | 46.603 / 53.200 / 56.348 | 51.253 / 54.027 / 56.135 | 60.768 / 56.060 / 60.532 |
| AVT | 63.934 / 61.596 / 64.753 | 46.603 / 44.551 / 45.278 | 46.603 / 52.821 / 56.348 | 51.253 / 54.060 / 56.016 | 60.768 / 59.477 / 60.532 |
| VTA | 65.212 / 63.540 / 64.817 | 44.551 / 45.278 / 46.603 | 44.551 / 50.795 / 56.348 | 44.891 / 50.600 / 55.834 | 64.101 / 58.556 / 60.532 |
| VAT | 65.212 / 61.365 / 64.674 | 44.551 / 46.603 / 45.278 | 44.551 / 52.821 / 56.348 | 44.891 / 52.465 / 55.823 | 64.101 / 59.511 / 60.532 |

## CH-SIMS v2

4,403 clips in 145 groups. Minimum second-step coverage for AMAC across folds and seeds was 91.336%.

[Fold counts and orders](chsimsv2/result.json) · [Paired comparisons](chsimsv2/comparisons.json) · [Sensitivity checks](chsimsv2/supplement.json) · [Validation](chsimsv2/validator.json)

| Method | Accuracy (%) | Error (%) | Coverage (%) |
|---|---:|---:|---:|
| AMAC | 78.280 / 74.300 / 77.165 | 21.720 / 25.700 / 22.835 | 49.446 / 93.690 / 100.000 |
| Latest | 44.371 / 44.371 / 44.371 | 55.629 / 55.629 / 55.629 | 100.000 / 100.000 / 100.000 |
| Mean | 44.371 / 57.249 / 63.866 | 55.629 / 42.751 / 36.134 | 100.000 / 100.000 / 100.000 |
| Fixed | 44.583 / 57.239 / 63.866 | 55.417 / 42.761 / 36.134 | 98.524 / 99.826 / 100.000 |
| Pool | 73.289 / 68.892 / 72.481 | 26.711 / 31.108 / 27.519 | 50.291 / 93.940 / 100.000 |

### Compulsory prediction

| Method | Accuracy at steps 1 / 2 / 3 (%) |
|---|---:|
| latest | 44.371 / 44.371 / 44.371 |
| mean | 44.371 / 57.249 / 63.866 |
| AMAC | 64.441 / 72.337 / 77.165 |
| Pool | 59.788 / 67.229 / 72.481 |

### Accuracy by order at steps 1 / 2 / 3 (%)

| Order | AMAC | Latest | Mean | Fixed | Pool |
|---|---:|---:|---:|---:|---:|
| TAV | 80.942 / 75.400 / 77.114 | 63.593 / 46.991 / 22.530 | 63.593 / 64.342 / 63.866 | 63.624 / 64.365 / 64.002 | 76.124 / 73.933 / 72.481 |
| TVA | 80.942 / 78.031 / 77.334 | 63.593 / 22.530 / 46.991 | 63.593 / 62.548 / 63.866 | 63.624 / 62.531 / 63.843 | 76.124 / 72.826 / 72.481 |
| ATV | 76.286 / 75.560 / 76.993 | 46.991 / 63.593 / 22.530 | 46.991 / 64.342 / 63.866 | 47.316 / 64.334 / 63.888 | 70.991 / 73.854 / 72.481 |
| AVT | 76.286 / 69.418 / 77.076 | 46.991 / 22.530 / 63.593 | 46.991 / 44.856 / 63.866 | 47.316 / 45.099 / 63.797 | 70.991 / 59.302 / 72.481 |
| VTA | 75.938 / 77.771 / 77.311 | 22.530 / 63.593 / 46.991 | 22.530 / 62.548 / 63.866 | 22.487 / 62.509 / 63.888 | 68.577 / 72.827 / 72.481 |
| VAT | 75.938 / 69.340 / 77.160 | 22.530 / 46.991 / 63.593 | 22.530 / 44.856 / 63.866 | 22.487 / 44.485 / 63.775 | 68.577 / 59.296 / 72.481 |
