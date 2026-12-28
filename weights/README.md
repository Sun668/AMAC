# Checkpoints

Choose the task, then the fold and seed. Each directory contains three AMAC files, three Pool files and one frozen calibration record. The suffix in `AMAC12.npz` denotes seed 12. Each fit uses its own local feature statistics. The evaluation averages scores at the metric level across the three fits. There is no seed ensemble or single model trained on the complete test corpus.

The NumPy archives contain numeric tensors and, for AMAC, the label and channel vocabulary, temperatures, first-report thresholds and deadline. Load with `allow_pickle=False`. Pool uses the temperature and gap thresholds in the corresponding `frozen.json`. The same file contains the Fixed rule's threshold.

The hash inventories for [EmotionTalk](../results/emotiontalk/checkpoints.json) and [CH-SIMS v2](../results/chsimsv2/checkpoints.json) link the files to the evaluated fits. The [protocols](../configs/) identify the held-out group for each fold. Only use the corresponding held-out checkpoint when scoring a corpus observation.

The current local map uses a 48-unit GELU hidden layer. For each seed and fold the AMAC encoder, offset, readout and origin are exactly the matching Pool model's first-layer weights, first-layer bias, head weights and head bias. The release verifier checks these arrays and all 70 model and calibration files. Previous checkpoint sets remain available under their original tags.
