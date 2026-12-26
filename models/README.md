# AMAC model release

This directory contains reusable implementation rather than experiment
orchestration.

- architectures.py: correctness MLP and masked-fusion Transformer.
- features.py: CH-SIMS v2 and EmotionTalk prefix feature construction.
- training.py: deterministic Ridge fitting and neural training functions.
- checkpoints.py: loaders and inference helpers for the weights directory.
- infer.py: minimal correctness-checkpoint CLI.
- export_information.py: validated-run export of the fifteen nonfull checkpoints.
- go/: stateful WAIT, COMMIT, HOLD, and REVISE Agent contract and JSON tool.

CH-SIMS correctness models consume the frozen 25-dimensional event feature.
EmotionTalk models consume the 15-dimensional annotation-derived feature.
Exact ablations and policy thresholds are in
paper/evidence/<run-id>/parameters.json.

Restricted datasets and official feature containers are not redistributed.

The release includes five full nested fold checkpoints and fifteen nonfull
information-block checkpoints (three blocks, five folds). Full and zero-margin
policies reuse the same five full checkpoints. Use `aggregate=False` and each
seed's selected parameters; averaged scores define a different policy.

New nonfull checkpoints opt into `architecture.input_mask_indices`: a list of
RETAINED coordinates. `predict_correctness` zeros every omitted coordinate
before scaling, without mutating caller inputs. `apply_information_block`
exposes the same frozen four-block mapping. Missing metadata preserves all
historical checkpoint behavior; generic top-level `active_indices` is provenance
only. The loader rejects duplicate, noninteger and out-of-range coordinates.
Ten release tests cover hash identity, training-score references and invariance
to arbitrary omitted inputs. Original eight checkpoint hashes remain unchanged.

After the information-ablation reproduction has passed its validator and closed
snapshot, export its fifteen nonfull checkpoints into a new directory from the
repository root:

```sh
python3 -m models.export_information --condition-dir /path/to/outputs/your_ablation_run --output-dir /path/to/new_checkpoint_directory
```

Any validated information-ablation run ID is accepted. The exporter verifies
parameter, validator, decision and artifact hashes, the four frozen blocks,
five folds and five H0 seeds. It copies original member tensors and fitted
scalers, adds the automatic retained-coordinate mask and source provenance, and
writes `manifest.json` plus `SHA256SUMS`. It never overwrites an output directory
or replaces the existing five full checkpoints. Reproduced archive bytes and
hashes may differ because serialization and run provenance differ; learned
tensors, fitted scalers and loader predictions are the equivalence targets.
