# Guide to the reported results

Each link below points to an archived record. The parameter snapshots and file hashes identify the conditions used for the manuscript. Some original manifests also list artifacts retained by the researchers, including large per-path files that are excluded here. An execution record can say `completed_unvalidated` because it predates the independent check. Read `validator.json` and `decision.json` for the outcome of that check.

## Nested source-prefix comparison

[Results](../paper/evidence/nested_source_revocable_v2/result.json) · [Validation](../paper/evidence/nested_source_revocable_v2/validator.json) · [Selected parameters](../paper/evidence/nested_source_revocable_v2/selected_parameters.json)

The analysis used 4,403 clips, 145 source-prefix groups and six arrival orders per clip. Error counts incorrect committed states among all committed states before the final arrival. Revisions count changes per 100 paths. Coverage measures how often a state was committed by the specified stage.

| Policy | Committed error | Revisions per 100 paths | Stage 1 coverage | Stage 2 coverage |
| --- | ---: | ---: | ---: | ---: |
| B4 | 44.40% | 39.19 | 68.52% | 90.88% |
| H0 | 32.58% | 26.07 | 71.57% | 91.11% |
| LR | 32.52% | 25.86 | 70.83% | 90.80% |

The paired B4 minus H0 difference in error was 11.82 percentage points. The conditional 95% source-group interval was [10.87, 12.80]. Stage-one coverage differed. The groups were identified by clip prefixes, so the results do not establish independence across speakers or environments.

## Additional conditions

- **Revision cost.** The [fixed-cost follow-up](../paper/evidence/nested_source_positive_cost_v1/result.json) sets the revision cost to 0.25. The native revocable comparator and the comparator forced to use the complete-input prediction have different endpoints. The native comparator achieved a lower reference final-decision cost than H0.
- **Go policy.** The [independent replay check](../paper/evidence/current_go_nested_replay_v1/validator.json) found zero state or action mismatches across 26,418 sessions and 79,254 observations. The inputs were reconstructed from out-of-fold LR predictions. The [earlier replay](../paper/evidence/affect_contract_replay_v1/replay.json) used a separate set of 6,204 sessions.
- **Information blocks.** In the [planned primary contrast](../paper/evidence/information_blocks_v1_validated/result.json), prediction-only H0 minus full H0 gave −0.0166 percentage points of committed error, with a conditional 95% interval of [−0.2046, 0.1733]. This comparison did not detect a benefit from adding the explicit stage and modality inputs. [Validation report](../paper/evidence/information_blocks_v1_validated/validator.json)
- **Portable reproduction.** The [archived consistency check](../paper/evidence/portable_release_validation_20261028_r2/reproduction_check.json) records the comparison between the four portable runs and their original conditions. New runs generate their own timestamps, hashes and run identifiers.

## Numerical checks

On the reference macOS environment, matrix multiplication in the comparator or scikit-learn may emit runtime warnings. Check the independent validation report for each new run and inspect the saved numeric arrays for non-finite values before interpreting the results. The [archived numerical audit](../paper/evidence/nested_release_compatibility_20261027/numerical_finite_audit.json) records the checks performed for the reference comparator.

## Earlier experiments

| Evidence | Interpretation |
| --- | --- |
| [CH-SIMS v2 official split](../paper/evidence/chsimsv2_test_v1_recovery/metrics.json) and [source overlap](../paper/evidence/p0_robustness_v2/source_split_audit.json) | Official train and test splits share source prefixes. |
| [Matched-feature comparisons](../paper/evidence/competitive_baselines_v1/metrics.json) | The results do not establish an advantage specific to the MLP architecture. |
| [Robustness](../paper/evidence/p0_robustness_v2/metrics.json), [cluster statistics](../paper/evidence/cluster_statistics_v3/metrics.json) and [masked fusion](../paper/evidence/masked_fusion_test_v1/metrics.json) | These runs use separate estimators or analysis protocols. |
| [EmotionTalk](../paper/evidence/emotiontalk_external_v1_recovery/metrics.json) and [group audit](../paper/evidence/emotiontalk_group_audit_v1/metrics.json) | A descriptive check over three held-out groups used annotation-derived features. |

The [portable runner](../reproducibility/README.md) covers the nested comparison and its three supplementary conditions. The earlier records are provided for inspection. Access to [EmotionTalk](https://github.com/NKU-HLT/EmotionTalk) is governed by the dataset provider.
