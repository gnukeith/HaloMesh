# Department J, D56: streaming conditional-vector verifier

Local CPU-only prototype. It is a separate verifier for full-size recorded
conditional probability evidence. It does not modify or replace D53's
`replay_gate.py`, and it does not implement D53's outer recipe, trace, batch,
or termination policy.

## Pre-experiment hypothesis

Written before running the prototype or the full-size generator.

D53 stores prompt tokens per observation and all conditional vectors in
memory, with a 64 MiB JSON document cap and an 8,000,000-entry work cap. J63
review calculated that eight sessions, two arms, two repeats, 409,600 prompt
tokens, vocabulary 129,280, and two output positions need 21,381,184 work
units and at least 82,083,840 conservative JSON bytes. Even one full output
position per record cannot fit D53's caps.

Hypothesis: if unique prompt histories are length-framed and hashed once,
records reference those histories by ordinal, and aligned conditional vector
pairs are streamed as interleaved element pairs grouped by identical prefix
hashes, the same full-size case can be checked in one pass with O(1) vector
state and bounded per-record metadata. The streaming verifier should:

- reject every counterexample listed below, including balanced per-entry
  shifts that pass only the 1e-6 per-entry bound while failing total variation;
- finish the full 8-history, 2-arm, 2-repeat, 409,600-token, vocabulary
  129,280, 2-position case on one pinned CPU core;
- keep peak RSS below 350 MiB and use no evidence-file disk scratch (generate
  the stream into a pipe);
- never emit a global `PASS`, because outer evidence is not checked here.

Falsification: any accepted counterexample, peak RSS at or above 350 MiB,
evidence scratch at or above 160 MiB, or a requirement to materialize the
whole evidence document or whole vector history rejects the hypothesis.

## Counterexample first

Before implementation, tests were authored for these failure classes:

1. Baseline `[0.25, 0.25, 0.25, 0.25]` and candidate
   `[0.2500008, 0.2499992, 0.2500008, 0.2499992]`. Maximum per-entry
   difference is `8e-7`, inside `1e-6`, but total variation is `1.6e-6`,
   outside `1e-6`. A per-entry-only checker accepts this incorrectly.
2. Missing, duplicate, and reordered history, pair, record, and vector events.
3. Suffix divergence: completion tokens differ at token index `d`. Vectors at
   positions `0..d` share identical prefixes and are compared; vectors after
   `d` have different prefixes and are validated but not compared.
4. Unexpected ends: truncated history, truncated vector, truncated event
   header, and trailing bytes after the expected final event.
5. Normalization, finite/nonpositive logprob, identity, length, vocabulary,
   digest, and manifest duplicate-key checks.

## External manifest

The manifest is a separate small JSON input supplied by the caller. It is the
only authority for identities, vocabulary, output length, repeats, and the two
arms. Unknown or duplicate JSON keys, nonfinite constants, wrong types, and
out-of-range values are invalid.

```json
{
  "schema": "halomesh.stream.manifest.v1",
  "vocab_size": 129280,
  "output_positions": 2,
  "repeats": 2,
  "arms": ["arm-a", "arm-b"],
  "histories": [
    {
      "history_id": "hist-0",
      "token_count": 409600,
      "history_sha256": "64 lowercase hex chars"
    }
  ]
}
```

Rules:

- `vocab_size` is 1 to 2,000,000; all history and completion token IDs must be
  below it.
- `output_positions` is 1 to 1,000,000 and is fixed for every record.
- `repeats` is 1 to 4,096.
- `arms` has exactly two unique nonempty identities, in canonical order.
- `histories` has 1 to 4,096 entries in canonical order. History identities and
  digests must be unique, token counts are 1 to 1,000,000, and each digest is
  64 lowercase hex characters.
- Manifest file size is capped at 8 MiB.

## Binary evidence stream

All integers are big-endian unsigned. All floats are big-endian IEEE 754
binary64. The stream is generated on demand into a pipe or read from a file.
The format never stores a history more than once.

Header (28 bytes):

```text
magic b"HMSV1\0\0\0"
u32 vocab_size
u32 output_positions
u32 history_count
u32 repeats
u32 arm_count (= 2)
```

Every header field is compared with the manifest. Mismatch is invalid.

### History blocks

Written once each, in manifest order. No record may repeat a history block.

```text
u8  tag = 0x48 ("H")
u32 history_ordinal
u32 id_byte_length
bytes id_utf8
u64 token_count
u32[token_count] token_ids
```

The history digest is SHA-256 over the unambiguous length-framed bytes:

```text
b"halomesh.stream.history.v1\0"
u32be(len(id_utf8)) || id_utf8
u64be(token_count)
u32be(token_0) || ... || u32be(token_{n-1})
```

The verifier hashes while streaming token chunks, validates every token is in
the manifest vocabulary, and compares the digest and declared identity/length
with the external manifest. No raw token or identity is printed in the verdict.

### Pair and record blocks

Canonical order is history ordinal ascending, then repeat ascending, then arm
ordinal ascending (`0`, then `1`).

```text
Pair:
u8  tag = 0x50 ("P")
u32 history_ordinal
u32 repeat

Record (arm 0, then arm 1):
u8  tag = 0x52 ("R")
u32 arm_ordinal
u32 history_ordinal
u32 repeat
u32 output_count
u32[output_count] completion_token_ids
```

Pair and record ordinals must equal the next expected canonical position.
Declared output counts must equal `output_positions`. Completion tokens are
validated against the manifest vocabulary.

### Prefix groups and conditional vectors

For each pair, prefix keys are computed from the verified history digest and
the completion tokens of each arm:

```text
prefix_key(k) = SHA-256(
  b"halomesh.stream.prefix.v1\0" ||
  history_digest_bytes ||
  u32be(completion_0) || ... || u32be(completion_{k-1}) ||
  u32be(k)
)
```

Position `k` is conditioned on the history plus completion tokens `[0, k)`.
The verifier derives the two arms' prefix keys independently and compares
them. It does not trust any prefix identity from the stream.

For each position `k` in `0..output_positions-1`:

- If the two prefix keys are identical, the group is aligned. Evidence must be
  one pair-vector event:

```text
u8  tag = 0x41 ("A")
u32 history_ordinal
u32 repeat
u32 position_index
u32 value_count
(value_count times) float64 logprob_arm0, float64 logprob_arm1
```

- If the prefix keys differ, this is the unaligned suffix after completion
  divergence. Evidence must be two single-vector events, arm 0 then arm 1:

```text
u8  tag = 0x53 ("S")
u32 arm_ordinal
u32 history_ordinal
u32 repeat
u32 position_index
u32 value_count
(value_count times) float64 logprob
```

`value_count` must equal `vocab_size`. Vectors are dense in token-ID order.
Aligned elements are interleaved so comparison uses O(1) vector state. Every
element is consumed from the stream.

For every single or paired vector:

- every logprob must be finite and `<= 0.0`;
- `abs(sum(exp(logprob)) - 1.0) <= 1e-6`, checked per vector with compensated
  summation;
- for aligned pairs, maximum per-entry
  `abs(exp(lp0) - exp(lp1)) <= 1e-6` and total variation
  `0.5 * sum(abs(exp(lp0) - exp(lp1))) <= 1e-6`;
- unaligned suffix vectors are length-, value-, and normalization-validated,
  but not compared to a different prefix.

After the last expected vector, the stream must end exactly. Any extra byte is
invalid. EOF at any expected structure is `INCOMPLETE`, unless a mismatch was
already observed, which remains `MISMATCH`.

## Verdict and scope

Statuses:

- `CONDITIONAL_MATCH`: all externally bound histories, pairs, records, and
  vectors were present in canonical order and every aligned vector passed all
  checks. This is not a global pass.
- `MISMATCH`: at least one aligned pair exceeded the per-entry or total
  variation bound. Observed mismatches are preserved even if later data is
  missing or truncated.
- `INCOMPLETE`: stream ended early, or suffix divergence left unaligned
  conditional pairs. No mismatch was observed.
- `INVALID`: malformed stream or manifest, identity/length/hash mismatch,
  duplicate or reordered structure, unexpected trailing data, invalid logprob,
  or normalization failure.

Every verdict has:

```json
{
  "scope": "streamed_conditional_vectors_only",
  "global_verdict": "NOT_ISSUED",
  "outer_policy_evidence": "NOT_EVALUATED",
  "sampled_law_proof": "NOT_ASSESSED",
  "checked": ["..."],
  "unassessed": ["..."]
}
```

The status is never the word `PASS`. The verdict reports counts, ordinal
positions, and computed maximum differences only. It never reports raw prompt
tokens, completion tokens, logprob values, history identities, arm identities,
or file paths. CLI exit codes are 0 for `CONDITIONAL_MATCH`, 1 for `MISMATCH`,
2 for `INVALID`, and 3 for `INCOMPLETE`.

## Reproduction

All commands are run from the repository root and pinned to CPU core 13.
`taskset` and `/usr/bin/time` (GNU time) are used only by the reproduction; the
verifier itself needs only the Python standard library.

```sh
# Unit, edge-case, and full-scale test suite, pinned to core 13.
taskset -c 13 python3 -m unittest discover -s work/d56-stream -p 'test_*.py' -v

# Generate only the small manifest, then generate the evidence stream into a
# pipe (no evidence file on disk). The manifest write must finish first.
tmp="$(mktemp -d)"
taskset -c 13 python3 work/d56-stream/generate_stream.py \
  --manifest "$tmp/manifest.json" --emit manifest
taskset -c 13 bash -c '
  exec /usr/bin/time -f "verifier_max_rss_kib=%M elapsed_s=%e exit=%x" \
    python3 work/d56-stream/verify_stream.py "$1" - \
    < <(python3 work/d56-stream/generate_stream.py --manifest "$1" --emit stream)
' sh "$tmp/manifest.json"
rm -rf "$tmp"
```

The generator defaults are 8 histories, 409,600 tokens per history, 2 arms, 2
repeats, vocabulary 129,280, and 2 output positions. `--seed` must match
between the manifest and stream invocations; the default is fixed. Dimension
flags (`--histories`, `--tokens`, `--vocab`, `--positions`, `--repeats`) apply
when writing the manifest; stream mode reads dimensions from the manifest.
The synthetic vector distribution requires vocabulary at least 4 (the verifier
itself accepts vocabulary 1 through 2,000,000). Each history uses an
independent seeded xorshift64* token stream, and manifest generation refuses
duplicate history digests. The full stream is about 79.3 MB (75.6 MiB) if
saved, but the reproduction pipes it and keeps only the small manifest on
disk.

For a manifest-only regeneration after a crash, run only the first generator
command; it recomputes the history digests from the same CLI defaults.

## Limitations

- This is a streamed diagnostic for complete recorded conditional vectors
  under identical verified prefixes. It is not a proof of a sampled law, and it
  does not establish finite-sample distribution correctness, engine
  performance, deployment safety, or approval.
- It does not validate emitted-token greedy argmax or sampled effective support,
  sampling controls, termination reasons, usage, traces, batch profiles,
  model/weights/tokenizer identity, or D53's expected recipe. Those remain
  outer checks or unassessed; hence no global verdict is issued.
- Output length is pinned globally by the manifest. A record that declares a
  different output length is invalid evidence, not suffix divergence.
- Evidence must arrive in canonical manifest order. Reordered evidence is
  rejected rather than buffered and sorted, which is what keeps memory bounded.
- Dense vector element order is assumed to be token-ID order. A simultaneous
  identical permutation of elements in both arms is not detectable without
  per-element token IDs.
- History and prefix comparisons rely on SHA-256 collision resistance and the
  length framing above. They do not resolve tokens back to text and never log
  prompt or identity strings.
- The synthetic full case uses the same emitted completion tokens for both
  arms within a repeat, so every output position is aligned. Divergent suffix
  behavior is covered by small fixture tests.
- The generator's synthetic vector distributions are deliberately simple
  nonuniform distributions (three weighted hot tokens and a uniform remainder).
  This tests streaming, normalization, alignment, and resource behavior, not
  model quality or realistic logprob tails.
- Manifest bounds cap total work implied by a valid stream. A hostile stream
  cannot exceed those declared dimensions, but this is not a general-purpose
  untrusted network service and has no wall-clock timeout.

## Observed results

The pre-experiment hypothesis above is unchanged. Measurements below were
taken on the local dev machine with all pipeline processes pinned to CPU core
13.

- Counterexample-first red run: before implementation, the test module failed
  to import the missing verifier modules.
- Test suite: 25 tests passed in 3.21 s after the last code change on core 13,
  including the balanced per-entry/total-variation counterexample and the
  full-size pipe case.
- Mutation check: temporarily removing the total-variation disjunct from the
  verifier made the balanced-shift counterexample fail with
  `CONDITIONAL_MATCH`; restoring it made the test pass again.
- Full-size case (8 distinct histories, 409,600 tokens each, 2 arms, 2 repeats,
  vocabulary 129,280, 2 output positions): verifier max RSS 19,124 KiB,
  elapsed 2.44 s, exit 0; generator max RSS 19,192 KiB, elapsed 0.71 s
  writing the stream to `/dev/null`; manifest plus verdict scratch 4,051 bytes;
  the evidence stream was piped, not stored.
- Full-size verdict: `CONDITIONAL_MATCH`, `global_verdict=NOT_ISSUED`, 8
  histories verified with 8 distinct digests, 3,276,800 history tokens
  streamed, 16 pairs, 32 records, 64 vectors, 8,273,920 vector elements,
  32 aligned pair positions, 0 unaligned, 0 mismatched, maximum per-entry and
  total variation differences 0.0. No raw identity strings appeared in the
  verdict.
