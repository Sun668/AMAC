# Checkpoints

Choose the task, then the fold and seed. Each directory contains three AMAC files, three Pool files and one frozen calibration record. The suffix in `AMAC12.npz` denotes seed 12. Each fit uses its own local feature statistics. The evaluation averages scores at the metric level across the three fits. There is no seed ensemble or single model trained on the complete test corpus.

The NumPy archives contain numeric tensors and, for AMAC, the label and channel vocabulary, temperatures, first-report thresholds and deadline. Load with `allow_pickle=False`. Pool uses the temperature and gap thresholds in the corresponding `frozen.json`. The same file contains the Fixed rule's threshold.

The hash inventories for [EmotionTalk](../results/emotiontalk/checkpoints.json) and [CH-SIMS v2](../results/chsimsv2/checkpoints.json) link the files to the evaluated fits. The [protocols](../configs/) identify the held-out group for each fold. Only use the corresponding held-out checkpoint when scoring a corpus observation.
