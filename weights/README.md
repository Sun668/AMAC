# Released weights

- chsimsv2_correctness_ensemble.pt: five frozen CH-SIMS v2 correctness MLPs.
- chsimsv2_masked_fusion.pt: frozen full masked-fusion backbone, fold metadata,
  modality scalers, and five correctness MLPs.
- emotiontalk_correctness_ensemble.pt: five frozen annotation-derived
  EmotionTalk correctness MLPs.
- chsimsv2_nested_fold0_correctness.pt through
  chsimsv2_nested_fold4_correctness.pt: five independently evaluated correctness
  members per outer source-prefix fold, from nested_source_revocable_v2.

The primary Ridge backbones have no original serialized checkpoint. They are
deterministically refit from the restricted official CH-SIMS v2 feature
container by models.training.fit_ridge_backbones. No reconstructed or post-hoc
Ridge weight is presented as an original artifact.

The nested files require the matching fold's upstream predictions and selected
seed-specific threshold/margin. They do not include Ridge backbones. The paper
reports the mean of individual-seed policies, not a policy over mean scores.
All 23 files have source runs and SHA-256 entries in manifest.json and
SHA256SUMS. The five nested full files were released with amac-access-20261028.
The fifteen information-block files are added in amac-access-20261028-r2;
full and zero-margin controls reuse the five nested full files.

PyTorch checkpoints can execute Python during deserialization. Load only files
whose hashes match SHA256SUMS.

Nonfull filenames are `chsimsv2_information_{block}_fold{0..4}_correctness.pt`,
where block is prediction, prediction_stage or availability. They originate
from information_blocks_v1. Their opt-in architecture.input_mask_indices list
retains those coordinates and enforces pre-scaling masking in the public loader.
All members require the matching fold's upstream predictions; these weights do
not establish metadata benefit. The primary ablation outcome was null.
