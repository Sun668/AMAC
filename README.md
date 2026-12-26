# AMAC

**Risk-Aware Commitment under Asynchronous Modality Arrival for Multimodal Affective Agents**

Shumao Sun and Tao Zhang · Software and experimental artifacts · `amac-access-20261028-r2`

When an agent receives text, audio and video at different times, its initial estimate can change as more evidence arrives. The Anytime Multimodal Affect Contract (AMAC) separates the current estimate from the state exposed to the agent. It can **wait**, **commit**, **hold** or **revise**. On the last arrival, the committed state always matches the prediction from all three modalities.

[Results and evidence](results/README.md) · [Reproduction guide](reproducibility/README.md) · [Python models](models/README.md) · [Go contract](models/go/README.md) · [Citation](CITATION.cff)

## Try the policy without a dataset

Run from the repository root. The Go example uses two synthetic sessions. Each observation supplies the prediction and correctness estimate available at that stage.

```sh
git clone https://github.com/Sun668/AMAC.git
cd AMAC
python3 verify_release.py
demo=$(mktemp -d)
(cd models/go && go run ./cmd/replay --input ../../examples/replay.jsonl --output "$demo/actions.jsonl")
cat "$demo/actions.jsonl"
```

| Session | Arrival order | Decisions | What happens |
| --- | --- | --- | --- |
| 1 | Text → audio → video | WAIT → COMMIT → REVISE | The first estimate falls below the threshold. The complete input changes the committed state. |
| 2 | Video → text → audio | COMMIT → HOLD → HOLD | The second prediction changes but its score falls below the revision threshold. The final prediction confirms the first state. |

The verifier needs only the Python standard library. It checks file hashes, model provenance and the links between stored parameter snapshots and validation reports. It does not train models or load checkpoint objects.

## Test the models

The reference environment used macOS on Apple silicon, CPython 3.9.6 and Go 1.26.3. The lock file records this environment. Install the dependencies in a separate environment. Numerical equivalence across platforms has not been established.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m unittest models.test_models
(cd models/go && go test ./... && go vet ./...)
```

The [23 checkpoint files](weights/README.md) cover the correctness models, masked-fusion backbone and nested information-block experiments. The Ridge backbones are refitted from the licensed features. The following example uses a synthetic 25-dimensional vector and reports one score for each fitted seed.

```sh
python -m models.infer weights/chsimsv2_nested_fold0_correctness.pt \
  --features '[-0.4,0.4,0,0,0,0,0,0,1,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0]'
```

For the paper's metrics, apply the policy separately for each seed before averaging results. The mean score from this example is an inspection aid.

## Reproduce the supplementary experiments

Obtain the official CH-SIMS v2 processed features under the [dataset provider's terms](https://thuiar.github.io/sims.github.io/chsims). Follow the [step-by-step commands](reproducibility/README.md) in a fresh directory outside this repository. The runner checks the input digest, freezes the parameters and validates each run independently.

| Condition | Required input | Archived evidence |
| --- | --- | --- |
| Nested source-prefix comparison | CH-SIMS v2 features | [Results](paper/evidence/nested_source_revocable_v2/result.json) |
| Fixed positive revision cost | Same features | [Results](paper/evidence/nested_source_positive_cost_v1/result.json) |
| Go replay | Validated nested predictions | [State and action checks](paper/evidence/current_go_nested_replay_v1/validator.json) |
| Information-block ablation and zero-margin controls | Validated nested predictions | [Results](paper/evidence/information_blocks_v1_validated/result.json) |

The [evidence index](results/README.md) also covers earlier experiments on the official split and EmotionTalk. Those records document the reported results. The portable runner covers the four supplementary conditions only. Raw media, restricted input containers and individual prediction records are excluded.

## Attribution

See [CITATION.cff](CITATION.cff) for the authors and software version. [NOTICE.md](NOTICE.md) describes the original materials, third-party code and dataset access.
