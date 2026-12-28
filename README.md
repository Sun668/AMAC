# AMAC

**Revisable multimodal affect recognition across arrival orders**

[Versioned release](https://github.com/Sun668/AMAC/tree/amac-access-20261228-r2) · [Accuracy and coverage](results/README.md) · [Reproduce the experiments](reproducibility/README.md) · [Citation](CITATION.cff)

AMAC updates class scores as text, audio and visual observations arrive in any order. A 48-unit GELU multilayer perceptron scores each channel independently. A learned update uses the preceding class scores and the new evidence. After the first report, each arrival can preserve or revise the visible label. We tested the same architecture on seven emotion classes in EmotionTalk and three sentiment classes in CH-SIMS v2. Each dataset has its own training folds, weights, temperatures and thresholds. These results measure architecture reuse with local supervision. They do not establish transfer of frozen weights between datasets.

## Results

Each cell shows **accuracy among reported labels / coverage**, in percent. Accuracy counts the current label after each arrival, including any revision. Waiting paths count only toward the coverage denominator.

| Dataset | Method | First | Second | Third |
|---|---|---:|---:|---:|
| EmotionTalk | AMAC | 63.56 / 50.28 | 61.56 / 94.18 | 64.99 / 100.00 |
| EmotionTalk | Latest | 45.48 / 100.00 | 45.48 / 100.00 | 45.48 / 100.00 |
| EmotionTalk | Mean | 45.48 / 100.00 | 52.27 / 100.00 | 56.35 / 100.00 |
| EmotionTalk | Fixed | 47.10 / 91.72 | 52.54 / 98.07 | 56.01 / 100.00 |
| EmotionTalk | Pool | 59.23 / 49.90 | 57.88 / 93.97 | 60.24 / 100.00 |
| CH-SIMS v2 | AMAC | 78.25 / 49.60 | 74.30 / 93.77 | 77.11 / 100.00 |
| CH-SIMS v2 | Latest | 44.37 / 100.00 | 44.37 / 100.00 | 44.37 / 100.00 |
| CH-SIMS v2 | Mean | 44.37 / 100.00 | 57.25 / 100.00 | 63.87 / 100.00 |
| CH-SIMS v2 | Fixed | 44.58 / 98.52 | 57.24 / 99.83 | 63.87 / 100.00 |
| CH-SIMS v2 | Pool | 73.38 / 50.30 | 69.50 / 93.95 | 72.57 / 100.00 |

The three probability rules use the same calibrated channel probabilities. AMAC also uses encoder representations, quality measurements and training-only single-channel annotations. Pool is the learned first-stage comparison. [Compulsory predictions, error rates and order breakdowns](results/README.md) help interpret the different early coverage levels.

## Can later evidence correct an early report?

We replayed the same held-out paths twice, keeping each first label and its reporting time identical. The locked policy shows that label until the deadline. The original policy allows later updates.

| Dataset | AMAC locked (%) | AMAC final (%) | Net gain (pp) | 95% group interval (pp) |
|---|---:|---:|---:|---:|
| EmotionTalk | 58.49 | 64.99 | +6.50 | [5.98, 7.05] |
| CH-SIMS v2 | 72.06 | 77.11 | +5.05 | [4.42, 5.61] |

All six orders showed more corrections than new errors on both tasks. Pool also benefited. The extra gain over Pool was 1.14 points on EmotionTalk and 0.39 on CH-SIMS v2. The interval for the latter includes zero. See the [paired counts, intervals and order breakdowns](results/README.md#what-a-revision-changes). Each method has its own first reporting time.

## Run a streaming example

Python, NumPy and SciPy are enough for verification and synthetic inference. Run from the repository root.

```sh
python3 -m pip install numpy==2.0.2 scipy==1.13.1
python3 verify_release.py
python3 -m examples.replay weights/emotiontalk/fold_0/AMAC1.npz
python3 -m examples.replay weights/chsimsv2/fold_0/AMAC1.npz
```

Use one [AMAC instance](models/stream.py) per stream. Call `observe_logits(channel, logits, metadata, features)` once per arrival. Supply channel logits in the checkpoint label order, three quality measurements, and a hidden vector. The model applies its fitted temperature. Use `observe` for already calibrated probabilities. Call `reset()` before a new clip.

- `scores` is the class distribution. `candidate` is its maximum-probability class index.
- `reported` is the label index visible to the caller, or −1 while waiting. Map nonnegative indices through `model.labels`.
- The first report uses calibrated gates on steps one and two and is compulsory by step three. Once a report exists, the leading class can change after each arrival. Exact ties retain the reported class.

## What is included

- [Frozen encoder settings](configs/sensors.json) and [local extraction](reproducibility/encode.py) for text, speech and faces.
- [Feature construction and recurrent fusion](reproducibility/model.py), [training, calibration and evaluation](reproducibility/train.py), plus [NumPy inference](models/stream.py).
- [30 AMAC and 30 Pool checkpoints](weights/README.md) with the original per-fold calibration records.
- [Aggregate evidence](results/) for five grouped folds, three seeds, six arrival orders and three steps. Raw data and upstream assets must be obtained separately under the [providers' terms](NOTICE.md).

## Cite this release

Sun and Zhang. *AMAC for Revisable Multimodal Affect Recognition Across Arrival Orders*. Software and experimental artifacts, [amac-access-20261228-r2](https://github.com/Sun668/AMAC/tree/amac-access-20261228-r2).

The [previous local encoder and weights](https://github.com/Sun668/AMAC/tree/amac-access-20261228) use a zero-state GRU cell. The streaming API can still read those AMAC checkpoints. Use that tagged runner for reproducing the earlier training protocol.

The previous research protocol remains available at [amac-access-20261028-r2](https://github.com/Sun668/AMAC/tree/amac-access-20261028-r2). Its software and weights belong to that protocol.
