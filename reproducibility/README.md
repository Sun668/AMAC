# Reproduction guide

## Environment

We verified CPU fitting on Apple silicon with Python 3.9.6 and the [pinned numerical packages](../requirements.txt). GPU execution was not used. Arithmetic and decoder versions can affect exact matches. Run from the repository root. Use fresh output directories and keep licensed material outside Git.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r reproducibility/requirements-media.txt
python verify_release.py
```

Media extraction also requires FFmpeg on PATH. Obtain the six upstream files listed in [sensors.json](../configs/sensors.json) from the pinned providers, using the specified local filenames under `assets/`. The extractor validates each SHA-256. It reads the text representation before the classifier, hidden speech frames from emotion2vec+ base and FER+ activations from faces detected by YuNet. The models run locally.

## Prepare the licensed data

Use [EmotionTalk](https://huggingface.co/datasets/BAAI/Emotiontalk) and the supervised [CH-SIMS v2 collection](https://huggingface.co/datasets/tamb2203579/CH-SIMSv2) under the applicable terms. Prepare two local UTF-8 JSON Lines manifests per dataset in the same row order as the source annotations. Give each example a unique integer or string ID of a consistent type. The manifests are separate so the encoder never receives the reference labels.

- Each media row has fields `id`, `text` (the transcript) and `media` (a path to a clip relative to the manifest). Keep one row per utterance. Use the original clip for both audio and video.
- Each annotation row has fields `id`, `group`, `label` (the integrated class name), `mono` (a dictionary of single-channel class names keyed by T, A and V) and `reliability` (a dictionary of numerical weights keyed the same way).
- EmotionTalk uses the 19,250 utterances and integer recording groups 1–15. Use the seven class names in [the protocol](../configs/emotiontalk.json). Weight each single-channel judgment by its agreement times confidence.
- CH-SIMS v2 uses all 4,403 rows, with the original `video_id` string as group. Read `Raw/{video_id}/{clip_id}.mp4` and the corresponding `text`. Map the signs of `label`, `label_T`, `label_A` and `label_V` to negative, neutral and positive. Use unit reliability. The [protocol](../configs/chsimsv2.json) gives the logit grouping and all 145 video IDs. Sum evidence via log-sum-exp within each target group, omitting surprise. The one undetected face contributes uniform probabilities and zero features. It remains in the evaluation.

Set TASK to either `emotiontalk` or `chsimsv2`. Repeat separately for the other task.

```sh
TASK=emotiontalk
P=configs/$TASK.json
D=data/$TASK
python reproducibility/encode.py "$P" assets "$D/media.jsonl" "$D/features.npz"
python reproducibility/pack.py "$P" "$D/features.npz" "$D/annotations.jsonl" "$D/input.npz"
```

The packed arrays are `ids`, `z`, `g`, `y`, `mono` and `human`. Each row of z has three channel vectors, ordered T, A, V. Each vector contains K logits, three quality measurements and 2,048 hidden features with right zero padding. Text uses 768 values and an alphanumeric count. Audio uses 1,536 values, waveform sample count and discarded probability mass. Vision uses 2,048 values, face count, multiple-face frame count and discarded mass. See [encode.py](encode.py) for the exact positions. Integrated and auxiliary labels are zero-based indices in protocol order.

## Replay or fit

```sh
python reproducibility/train.py "$P" "$D/input.npz" "outputs/$TASK-replay" --weights "weights/$TASK"
python reproducibility/train.py "$P" "$D/input.npz" "outputs/$TASK-refit"
python reproducibility/compare.py "results/$TASK" "outputs/$TASK-replay"
python reproducibility/compare.py "results/$TASK" "outputs/$TASK-refit"
```

The first command loads the original fold models and thresholds. The second trains each fold from scratch with [the same schedule](../configs/training.json). Fitting uses only training groups. The integrated label supervises all three arrivals. During the second fit, a weighted auxiliary loss supervises the first observation. Gate calibration uses separate groups without labels. Test groups supply the reported scores. The three rules and learned models see the same six orders per item. Each fit uses the protocol's group split, independent of the providers' standard partitions.

Each run writes fold predictions locally and produces aggregate result and comparison files. The comparison checks counts, rates, paired intervals and order-specific summaries. Original validation metadata and execution hashes refer to the archived run. The public runner omits those administrative fields. The original individual predictions and calibration inputs are withheld.

## Local encoder and paired revision experiment

The first fit learns a single hidden GELU layer with 48 units and a shared linear head. Pool averages the hidden vectors for the channels seen so far. The second fit freezes this map and uses each unpooled score in the sequential update. The historical experiment aligned second-stage initialization and dropout across encoder variants. The training code advances a separate random generator state through the reference GRU cell and head initialization to reproduce that position. Those reference tensors receive no data and are discarded before fitting.

Both commands regenerate `revision.json`, `revision_groups.csv` and `revision_orders.csv` from the same held-out trajectories. The comparison script checks all three. The deadline and first report are fixed within each pair. The analysis measures the net change in endpoint accuracy. It does not assign a cost to switching labels. Run `python verify_release.py` to recompute the paired intervals from the released counts without accessing any individual observations.

We checked replay and refitting from the original packed features for both datasets. This check covers the local MLP, sequential update, calibration, reported and compulsory predictions, and the revision analysis. Re-extraction from media depends on the upstream assets and decoder versions.
