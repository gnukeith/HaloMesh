# D101 review report: causal token replay

Status: preliminary review only. No approval, merge, deployment, or compute-node action. No actual codec, tokenizer model, private trace, network, or service was accessed. All new files are under `work/d101`.

## Verdict

No future-token leakage was found in the supplied causal replay. The child proposer receives one committed token at a time, the scorer indexes records by prefix length, and an artificial shared-prefix test produced identical proposals for different futures while a deliberately leaky positive control was detected.

The supplied scoring and binding logic passed independent artificial-codec checks over small exhaustive domains. That does not justify an acceptance, matching, cost, or speedup claim. The replay has several interpretation and comparison biases: terminal tail tokens are charged as waste while the summary omits them, copy timing is charged for skipped positions, cap-sweep costs are measured at full horizon, structure proposals are filtered more strictly than copy proposals, partial UTF-8 and EOF paths suppress structure text proposals, and long self-overlaps truncate copy drafts. Details and counterexamples follow.

## Verification run

Command:

```sh
ulimit -f 16384
taskset -c 7 python3 -B work/d101/verify_replay.py
```

Observed output summary:

```text
bind_byte checked=5332 accepted=836 empty_with_single_token_extension=756 breakdown_special=144 partial_utf8=612 other=0
bind_merge checked=8600 accepted=5564 empty_with_single_token_extension=1144 breakdown_special=104 pure_merge=1040 example=((0,), b'b', 1, 1)
bind_specials merge_cross=() special_horizon=()
score_oracle checked=23914 terminal_witness=offers:8,matches:1,waste:7,tail_unscored:7,end_cut:1
copy_oracle checked=6015 token_long_overlap_lengths={1: 1, 2: 2, 3: 3, 10: 8} byte_long_overlap_lengths={1: 1, 2: 2, 3: 3, 10: 10}
end_to_end_artificial score_rows_checked=10647
causality actual_prefix_signatures_equal=True leakage_positive_control_detected=True
dictionary_isolation chunk_boundary=True reset_names=True reset_copy_index=True
utf8_partial before=structural_nonempty partial=raw_true_bound_empty completed=text_guard_equal_no_draft
eof python_finish_wired=False
special_prefix_skip_decode raw_true_bound_empty=True
cost_accounting copy_all_record_tc=111100 pass_start_only_tc=100 cap1_bind_ns=150 cap2_bind_ns=150
RESULT: PASS
```

The verifier imports only the allowed pure Python modules from `cycle/blind-code`, supplies artificial in-memory codecs, and never instantiates `common.Codec` or starts `proposer.py`. It covers special markers, partial UTF-8 bytes, EOF wiring, long overlaps, a future-divergence test, and a leakage-positive control.

## Findings

### 1. Terminal tail tokens are hidden in `waste` and omitted from the summary

`replay.py:61-69` counts every offered token, including tokens beyond the end of the fixed history, in `offers` and `waste = len(draft) - hit`. `tail_unscored` and `end_cut` are tracked separately, but `analyze.py:12` returns only `arm, cap, tokens, passes, offered, matched, waste, advance, us/pass, c1, c3, c5`. It drops the final-partial-iteration fields.

Witness from the verifier: for a two-token history whose final proposal offers eight tokens and matches the last token, `offers=8`, `matches=1`, `waste=7`, `tail_unscored=7`, `end_cut=1`. The seven discarded tokens include seven unscoreable tail positions, not rejected proposals. Any summary that prints only `waste` cannot distinguish real disagreement waste from horizon truncation. This is a terminal bias against arms that propose long drafts near the end of a fixed history. `PLAN.md:5` explicitly asks to distinguish full horizon from final partial iteration.

### 2. Cost accounting mixes update and query work and is cap-independent

- `replay.py:78-83` sums `all_prefix_copy_ns` over `r[3]` for every record. `proposer.py:37-50` measures `tc` around the entire `copy(token)` call, which includes both index update and suffix lookup (`proposer.py:18-33`). Records skipped by a variable-length advance are still charged for lookup. The comment at `replay.py:79` says prefix-only readout timings are charged at selected pass starts, which the code does not do for copy. Verifier witness: five records, two passes, `all_prefix_copy_ns=111100` while pass-start records sum to `100`.
- `proposer.py:28` always builds up to eight copied tokens and `proposer.py:48` always binds with `k=8`. `replay.py:50-51` only slices the frozen output by `cap`; `replay.py:95` then evaluates caps 1, 3, 5, and 8 on the same timing fields. Cap 1 and cap 2 therefore report the same query-bind time (verifier witness: both `150`) even though a cap-aware implementation could stop earlier. Cap-sweep cost comparisons are full-horizon work charged to smaller caps.
- `analyze.py:11-12` computes `c_s = (n/s - p) / q`. This is a threshold on the effective cost per offered token row if path cost is modeled as `p + c*q`, with `p` anchor passes and `q` offered tokens. Zero marginal cost (`c=0`, free proposals beyond anchors) requires `c_s >= 0`, equivalently `n/p >= s`, which is the zero-added-cost mean-advance condition in `PLAN.md:7`. A full anchor-equivalent verification row per offered token (`c=1`) requires `c_s >= 1`; that is impossible for `s > 1` because `c_s < c1 = (matches - end_cut) / offers <= 1`. The `PLAN.md:7` phrase "charge one verification row per proposal plus the anchor" therefore needs a precise cost convention before anyone reads `c3` or `c5` as a speed claim. The summary columns are thresholds, not measured speed, and proposal CPU time `us/pass` is not included in `c_s`.
- Timing scope is narrower than an integration measurement: `tq` and `tb` wrap Python and codec-pipe calls inside the child (`proposer.py:40-49`), while JSON and pipe IPC, source tokenization outside freeze, target verification compute, extra speculation, memory traffic, and hardware are outside the timer. `bench.py` timers are byte-level diagnostics on a separate CPU path, not end-to-end replay timing. None of these numbers establish hardware speed.

### 3. Copy and structure arms do not have the same proposal admissibility

Copy returns raw ordinary token IDs copied from committed history (`proposer.py:18-33`, `replay.py:50-51`). Structure proposals pass through `bind` (`proposer.py:47-48`, `proposal.py:146-174`), which requires valid UTF-8 prefix and draft bytes, canonical encode identity `joined[:len(ids)] == ids`, full decode round-trip, all extension tokens ordinary, and a decoded strict text extension. This is a deliberate exact-binding guard, but it means the arms are not measuring acceptance over the same token continuations.

Concrete witnesses from the artificial merge codec:

- Prefix token 0 decodes to `a`, token 1 decodes to `b`, and merged token 3 decodes to `ab`. For `ids=(0,)`, `draft=b"b"`, `k=1`, token 1 is an ordinary valid text extension; `decode((0,1)) == b"ab"`. `bind` returns `()`, because `encode(b"ab")` is `(3,)` and fails the canonical prefix identity check.
- The exhaustive merge check found `1040` empty results with a single-token basic text extension that did not involve the special marker or special prefix token.

Additional asymmetries:

- Special markers: `ordinary` excludes special IDs (`common.py:20-21`), `bind` rejects any extension containing a nonordinary token (`proposal.py:163-165`), and copy stops at the first nonordinary follower (`proposer.py:28-31`). For `ids=(a,)`, `draft=b"b<|S|>"`, `k=1`, the first extension token `b` would be safe, but `bind` rejects the whole draft because a special token appears after the requested horizon.
- Partial UTF-8: after a prefix ending in token byte `0xC3`, full decode produces replacement text while the incremental stream holds the byte. `proposer.py:47` suppresses binding because full decode does not equal `pred.text`; the verifier observed `raw=True` and `proposed=()`. Copy still operates on token IDs and can propose across such a boundary. This makes the structure arm systematically abstain at token boundaries inside a UTF-8 code point.

These are conservative guards, so they do not leak future information. They do understate structure relative to raw token-level continuations on BPE merges, special text, and UTF-8-sensitive code. Any comparison of copy versus structure row counts must state this difference.

### 4. Partial UTF-8, EOF, and incremental decode are not fully wired or tested

- `proposer.py:40-48` compares full `decode(prefix)` with incremental `self.text`. Partial byte-split tokens produce replacement text in full decode and no emitted text in the incremental stream, so binding is suppressed. The verifier confirmed that a prior structure proposal exists, then `raw=True` with `proposed=()` after appending byte `0xC3`; after completing `0xA9`, the text guard is equal again, though the changed line suffix no longer produces a draft in the test.
- `codec.rs:56-59` implements operation `F` calling `IncrementalDetokenizer::finish`, but the Python wrapper exposes no finish method (`common.py:37-47`), `proposer.py:53-65` never sends `F`, and `Driver.freeze` resets after each input (`replay.py:27-35`). EOF flushing is therefore dead in the replay. The verifier checks that the Python codec class has no `finish` method.
- `tokenizer.rs:189-206` computes `finish` by slicing full decoded text at `emitted_len` and advancing to the next character boundary. It never verifies that the streamed prefix equals the full decoded prefix, and it returns an empty string on a full-decode error without setting `self.error`. If stream and full decode ever diverge earlier, for example through special-token handling, normalization, or replacement behavior, the suffix can be duplicated, dropped, or silently empty. This review did not run the real tokenizer, so this is an algorithm-level risk, not an observed real-tokenizer failure.
- `tokenizer.rs:217-245` tests incremental versus full decode only for ordinary text and returns early without assertions when `HALOMESH_TOKENIZER_PATH` is absent (`fixture_tokenizer()?`). It does not test `push_tokens` (the path used by `codec.rs:51-54`), special token IDs, partial-UTF-8 endings, EOF error behavior, or stream/full divergence. `codec.rs:35-66` also contains `S`, `F`, and `B` operations that the Python wrapper never uses; `encode_verified_boundaries` and `finish` are dead from the replay's perspective.

### 5. Long self-overlaps truncate copy proposals

The token copy implementation (`proposer.py:18-33`) and the byte copy diagnostic (`bench.py:21-32`) both copy from a previous occurrence whose continuation can overlap the current suffix. Because the returned slice ends at the current prefix end, the draft length is limited by the overlap tail, not by the horizon.

Exhaustive comparison against an independent suffix oracle passed `6015` checks. In the long-overlap checks:

- Token copy final draft lengths for repeating periods 1, 2, 3, and 10 were 1, 2, 3, and 8 with the eight-token horizon.
- Byte copy final draft lengths for periods 1, 2, 3, and 10 were 1, 2, 3, and 10 with its sixteen-byte horizon.

On a short-period repeat, the copy arm proposes tokens already present in the committed overlap window. It can match the next future tokens only when the future continues the same periodic pattern, and it cannot fill the nominal eight-token horizon. This is not future leakage. It is a matching and repetitive-control limitation: repetitive controls can show high consecutive matches from periodic coincidence while the horizon is effectively the period.

### 6. The supplied public replay lacks explicit special, partial-UTF-8, EOF, and future-change controls

`bench.py:58-73` generates only arithmetic, schema, edit, and noise controls. `replay.py:100-127` uses those plus four source groups and skips noise. `PLAN.md:5` asks for literal special text, UTF-8, and future-change controls. The public path trims an incomplete trailing UTF-8 byte sequence (`replay.py:117-122`) and checks whole-file decode round-trip (`replay.py:123-124`); it has no deterministic control for literal special marker text, token boundaries inside a UTF-8 code point, EOF flush behavior, or two histories sharing a prefix and diverging in the future. Source inputs may contain some of these by accident, which is not a control. The independent verifier adds all of these cases with artificial codecs.

### 7. Debug-only assertions can disappear under optimization

`replay.py:101`, `proposer.py:54`, `bench.py:118`, and the invariant checks use Python `assert`. Running Python with `-O` removes the `assert __debug__` guard itself and all scoring, identity, and freeze checks. If those checks are meant as safety gates, use an explicit `if not __debug__: raise RuntimeError(...)` and runtime checks that are not removed by optimization.

## Positive checks

- Causality: `replay.py:27-35` sends only `ids[:-1]` one line at a time to the child. `proposer.py` has no source environment variable or file access, and copy/session state use only committed tokens. Artificial shared-prefix histories with different futures produced identical signatures; the `LeakyProposer` positive control changed with the future and was detected.
- Dictionary isolation: `proposal.py:119-143` has per-instance `tail` and `names`. A chunk split inside a word still enters the dictionary after the boundary; a fresh `Session` does not propose a previous session's name; a fresh `Predictor` clears both the copy index and text dictionary. One caveat: `Predictor.__init__` resets the shared codec incremental stream (`proposer.py:10-12`), so this protocol assumes one predictor per codec object. The driver satisfies that.
- Scoring: `replay.score` matched an independent oracle on `23914` artificially generated small cases over `ids` lengths 1 to 3, draft lengths 0 to 3, caps 0 to 3, copy and structure arms, plus hybrid/target cases. `analyze.summarize` invariants held on every compared row. This verifies accounting consistency, not real acceptance.
- Binding: all `836` accepted byte-codec bindings and `5564` accepted merge-codec bindings satisfied ordinary-token, UTF-8, strict text-extension, raw-prefix, and canonical-identity invariants. No incorrect accepted binding was found in the exhaustive artificial domains.
- End-to-end artificial replay: `10647` rows from `Predictor.observe` plus `replay.score` over artificial token sequences including special and partial UTF-8 tokens matched the independent oracle.

## Rejected or unsupported claims

- Fixed-history consecutive exact token matches are not sampled acceptance, target distribution agreement, task success, or a hardware throughput measurement. No target model, sampled law, hidden logit, or genuine target-generated tokens were used.
- The `c1`, `c3`, and `c5` columns are conditional cost thresholds, not measured speedups. They ignore proposal CPU overhead and target verification cost structure; a positive threshold is necessary at best, not sufficient for 3x or 5x.
- `us/pass` is proposal-side development CPU time, not end-to-end latency or tok/s. Copy timings include skipped-position lookups and cap-sweep timings include full-horizon binding work.
- `bench.py:93-114` labels `novel8` and `new_context` from byte substring checks. Those are byte-level diagnostics, not semantic novelty or proof that a context is unseen, and they are separate from the token replay scorer.
- Source groups use only the first `8192` bytes of `12` selected files per group (`bench.py:39-55`). Results do not establish full-file, unseen-workload, long-context, concurrency, tool, or task-completion behavior.

## Limitations

- The verifier uses wholly artificial in-memory codecs. It cannot establish the real tokenizer crate's special-token, normalization, decode-stream, or partial-UTF-8 behavior. In particular, the `IncrementalDetokenizer::finish` risk is conditional and was not exercised against a real tokenizer.
- No actual codec binary, tokenizer model, private trace, source content, or hardware was run or read. All quantitative outputs above come from the artificial verifier.
- The verifier tests the supplied pure Python modules directly but does not execute `Driver.freeze` across a real subprocess; the record-alignment logic was read and mirrored in `freeze_like_driver`.

## Minimal next experiments before any stronger claim

1. Report `tail_unscored` and `end_cut` separately in the summary and exclude tail tokens from rejection waste, or show both totals and rejection-only waste.
2. Separate copy index-update time from pass-start query time; measure cap-matched binding cost instead of slicing a full-horizon record.
3. State the row-cost model explicitly for `c1/c3/c5`, include proposal overhead separately, and reject any 3x/5x claim until the target verification cost is measured on appropriate hardware.
4. Add deterministic controls for literal special marker text, token boundaries inside UTF-8 code points, EOF finish, and shared-prefix/future-divergence histories. Wire EOF flush or document that it is intentionally absent.
5. Decide whether structure should be compared under canonical encode binding only, or also under a text-extension-only policy; report both so merge and special-marker guards are not mistaken for absence of useful continuations.
6. Replace debug-only assertion guards with explicit runtime checks if invariant failures must be fail-closed under optimized Python.

## Artifacts and checksums

Relative artifact paths:

- `work/d101/PLAN.md`
- `work/d101/verify_replay.py`

SHA-256 checksums of the allowed input files and review artifacts:

```text
55eefe56181488d6abd69405024a8b444cca23b3527b451dd68af983b2d72bf9  cycle/blind-code/analyze.py
e27b747281e573d0d4f92e367f8ff2124db20f073888f82a9f878e76f97e5a2c  cycle/blind-code/replay.py
fa210daa4b04a318b19ae937d7ba89d91d67dd3d1e303345c897fb9fc9042b91  cycle/blind-code/proposer.py
dac40f62ddac9ab24133e46286926b9191e498d0eeddc33d2c71b550eeabbf67  cycle/blind-code/common.py
9fdde4a17f17ae471cc5b9409b8705992fccd6ec92639ecacec7d978b12a8286  cycle/blind-code/codec.rs
29a1485477a5b0a0a58602ff0e5826f514a58f2d4dd880ca546ea9490bcdc930  cycle/blind-code/PLAN.md
0bb61fd0ecdb87632afa0a6dd6fa15a7fda2091b4ff02de9df99f3c42da5aae4  cycle/blind-code/bench.py
efa1632b811f3c75d4794857d5717c4a88e595a3eff9ba4b1a20997fa7a7bbfa  cycle/blind-code/proposal.py
2f30e7315d2ffbc67d734cdd25fee9196c312f64f49cb4c46e097fe9ed0820e1  ../reference-v8/control-plane/src/tokenizer.rs
7bc7a38f95950c2b5714d4d8600bbb5018ec45ff77e1d267a6aed8c4120d327b  work/d101/PLAN.md
4cf5b3f3bfb054ac00a0380f05e2ed476a5968d8b92439948da112bc69d2f94d  work/d101/verify_replay.py
```

Verifier stdout SHA-256 from a passing run:

```text
360eed7753e3e17888c61532f0be36d26c52ff92197f4ae0779f1eafec41f753
```

Cleanup: no generated outputs or temporary files were retained. No supplied input was modified. Required artifacts kept: `work/d101/PLAN.md`, `work/d101/verify_replay.py`, and this report.
