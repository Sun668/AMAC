# Minimal supplementary reproduction — amac-access-20261028-r2

This directory reproduces the supplementary nested source-prefix comparison,
positive-revision-cost follow-up, current Go replay, and prespecified information-block / zero-margin controls. It retains only the
used fitting/decision code, independent validators, frozen scientific protocol
templates, and the MIT author-code reference used by the comparator. It omits
exploratory conditions, NAS utilities, recovered development programs and tests
of experimental scaffolding. Core model/API regression tests remain in models/.
The older official-split and EmotionTalk evidence is archived separately; this
entry point does not claim to retrain those historical experiments.

Use CPython 3.9.6, the included macOS arm64 dependency lock, and Go 1.26.3.
Cross-platform bitwise equivalence is unverified. Install dependencies into a
separate environment. No language-model API, cloud rental, or paid endpoint is
used. The frozen limit is one numerical worker, 1,800 seconds and 8 GiB RSS per
condition. The original measured nested runs each took about 41–42 seconds on
the checked machine; this is not a hardware-independent runtime guarantee.

## Input

Obtain CH-SIMS v2 `unaligned.pkl` under the dataset's terms. The expected SHA-256 is
`c5327d86ff1521395935d7b2929a3d3a56a9770a32edeb1feb16eac89177f8c5`
(3,620,390,413 bytes). Official processed-feature location:
https://drive.google.com/drive/folders/12OSoUvd45wlqg7SZENhhLzzcLyJY76mg
The recovered mirror and exact identity are documented in
`paper/evidence/nested_release_compatibility_20261027/data_recovery.json`.
The input hash is checked before unpickling. Restricted inputs and row-level
results are excluded from Git and the manuscript source archive.

## Reproduce

Run these commands from this directory, replacing the two example input/work
paths with local paths. The work directory must not exist and must be outside
this source directory. Initialization references the original input through a
read-only symlink, then creates pooled features and source-group partitions.
An optional `--pooled-dir` accepts the exact SHA-verified recovered cache.

```sh
python -m pip install -r requirements-lock.txt
python reproduce.py init --work-dir /tmp/amac-reproduce --input /path/to/unaligned.pkl
python reproduce.py freeze --work-dir /tmp/amac-reproduce --condition nested --run-id nested_reproduction
python reproduce.py run --work-dir /tmp/amac-reproduce --run-id nested_reproduction
python reproduce.py validate --work-dir /tmp/amac-reproduce --run-id nested_reproduction
python reproduce.py freeze --work-dir /tmp/amac-reproduce --condition positive-cost --run-id positive_reproduction
python reproduce.py run --work-dir /tmp/amac-reproduce --run-id positive_reproduction
python reproduce.py validate --work-dir /tmp/amac-reproduce --run-id positive_reproduction
python reproduce.py freeze --work-dir /tmp/amac-reproduce --condition replay --run-id replay_reproduction --source-run nested_reproduction
python reproduce.py run --work-dir /tmp/amac-reproduce --run-id replay_reproduction
python reproduce.py validate --work-dir /tmp/amac-reproduce --run-id replay_reproduction
python reproduce.py freeze --work-dir /tmp/amac-reproduce --condition ablation --run-id ablation_reproduction --source-run nested_reproduction
python reproduce.py run --work-dir /tmp/amac-reproduce --run-id ablation_reproduction
python reproduce.py validate --work-dir /tmp/amac-reproduce --run-id ablation_reproduction
```

Each freeze writes a new parameter snapshot and exact source archive. Execution
checks source/input hashes and refuses an existing output directory. Validation
independently recomputes state transitions, metrics and group intervals, checks
every native Economy-K path against the author's functions, and archives the
closed run. Never change scientific templates after examining a new result.
The protocol profile is `protocols/governance.json`; the optional Research
Experiment Governor preflight can check each frozen run before execution.
The runner's own identity and overwrite checks do not depend on that plugin.

Outputs live only in the separate work directory. A fresh source binding is
expected: this curated release replaces the historical operational source set
and has a new snapshot hash. `provenance.json` lists unchanged runner hashes and
unchanged historical function extracts. Fresh runs must be compared by arrays,
parameters and metrics rather than by timestamps or serialized checkpoint bytes.

The comparator is a three-stage adaptation of author Economy-K code, not the
original Economy-gamma benchmark. Source-prefix isolation is retrospective and
does not establish speaker/environment independence. Native and forced-TAV
comparators have different endpoints; the native method has lower reference
final-decision cost in the reported comparison.

## Information-block protocol and result boundary

The ablation condition consumes the independently validated nested run, binds
every upstream artifact, reuses its frozen predictions, then refits four
correctness inputs and reselects policies on the same non-test pools. Omitted
coordinates are zeroed before scaling. Full-score zero-margin controls reselect
only the threshold. The primary prediction-only minus full H0 error contrast
did not detect an incremental benefit of explicit stage/modality inputs; a
negative result is valid and is not a reason to retune. The nine planned
contrasts, proper-score definitions and coverage rule are frozen in the protocol.
Other intervals are nominal/descriptive. Probabilities are not guaranteed risks.
