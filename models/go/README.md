# Go Agent contract

This module is the executable AMAC state machine used by the paper. It exposes
WAIT, COMMIT, HOLD, and REVISE decisions and preserves the terminal
full-modality prediction.

The package is independent from application UI and transport code. JSON tool
responses contain code and message, matching the original agent contract.

## Request and session rules

- `start` requires explicit numeric `threshold` and `margin`. Zero is valid;
  omission and `null` are rejected. A session ID already in use returns code
  409 without changing its parameters or observations. Call `reset` before
  starting a new session with that ID.
- `observe` requires `modality`, a nonblank `provisional_state`, and an explicit
  numeric `correctness_probability`. Failed validation leaves the session
  unchanged, including the set of already seen modalities.
- `reset` is idempotent. Observing a session that does not exist returns 404.
- Requests must be a single JSON object with known fields. Validation failures
  return code 400. All responses include numeric `code` and Chinese `message`;
  failures also preserve a non-nil Go error with the same Chinese message.
  Code 500 is reserved for response serialization failure.
- Successful observations use WAIT, COMMIT, HOLD, or REVISE. The third distinct
  modality always sets the terminal state, even with probability zero.

```json
{"operation":"start","session_id":"example","threshold":0.5,"margin":0.05}
```

```json
{"operation":"observe","session_id":"example","modality":"T","provisional_state":"positive","correctness_probability":0.8}
```

## Release checks

From this module directory:

```sh
go test -race -cover ./...
go vet ./...
go test ./internal/tools -run '^$' -fuzz '^FuzzExecuteReturnsJSON$' -fuzztime=5s -parallel=2
```

These are unit, concurrency, and parser checks. They do not replace the missing
original 6,204-session / 18,612-observation dataset replay. Changing this code
requires a new replay source identity; historical replay reports remain frozen.

The current source revision has a separate full replay on newly reconstructed
source-group-out-of-fold LR input: 26,418 sessions, 79,254 observations, zero
state or action mismatches, all four actions observed, and 100% terminal
identity. See paper/evidence/current_go_nested_replay_v1 in the repository root.
The replay used a byte-identical copy of this module with a separate harness.
It does not recover the historical JSONL or establish live-system latency.

## Published replay entry point

`go run ./cmd/replay --input INPUT.jsonl --output OUTPUT.jsonl` executes the
frozen session format used by the supplementary replay. The portable
`reproducibility/reproduce.py` entry point builds this source and validates
states and all four actions independently. Inputs and per-session outputs are
kept outside the publication checkout.
