# A06 report — reusable target state after partial speculative rejection

[Local workflow details omitted.]
network. CPU core 5 only. Everything below is about `../reference-v8`, read-only.

## 1. Verdict

**Falsified as a performance lever.** A transactional prefix-commit protocol is
implementable and provably exact — the differential simulator shows it matches the
reference rollback bit-for-bit in 688 scripted cases — but the work it removes is
0.02 % to 0.5 % of one decode step. There is no replay to eliminate "across all
layers": the 40-layer part of the rollback is a bounded **copy**, not a recompute, and
the only recompute in the whole target model is a 3-compressor state replay that
turns out not to be recurrent at all.

## 2. What target state is exactly reusable after a partial rejection

With `count = V` verify rows and `valid` committed rows:

- **Reusable:** every row in `[0, valid)`. Its KV ring rows, its paged sparse latents,
  its compressor pair outputs, its Engram history contribution and its drafter
  predecessor contribution. reference-v8 already keeps all of it.
- **Not reusable:** every row in `[valid, V)`. The token at position `p0+valid` is
  replaced by the target's own correction token, and every later position is
  conditioned on it, so its KV, its latents, its compressor contribution and its
  Engram n-gram ids all change. No rejected row's state can be salvaged, and no
  rejected row's logits can be reused.
- **Consequence:** the next step legitimately recomputes positions `>= p0+valid`.
  That is not a replay of the rejected suffix; it is the first and only computation of
  those positions under the corrected prefix.

## 3. Trace of the actual reference-v8 path

| Stage | Where | What happens |
|---|---|---|
| Draft resolution | `spec.cpp:1228` | Deferred offers resolved before any target row or snapshot, so a resized plan cannot invalidate a snapshot. |
| Checkpoint | `forward.cpp:2835-2852` | Per decode slot with `count > 1`: host `SpecPages` copy, host `eng_hist[3]`, one 24,576 B device copy of `comp_state`. |
| Journal | `runtime_ops.hip:1188-1222`, `1448-1460` | Every row saves the ring value it is about to displace: `[40][576][528]` = 12,165,120 B of workspace. |
| Ring write | `runtime_ops.hip:1218` (multi, last 128 rows only) and `1455` (single run, all rows) | Two different write sets, one invariant. |
| Compressor save | `forward.cpp:896`, `1208` | Per row, per compressor: 2 x 512 FP32 saved for the rollback. |
| Verification | `forward.cpp:3047-3239` | Greedy `greedy_commit_count`, or sampled accept/reject with residual sampling; `valid = spec_valid_rows(V, emitted)`. |
| Rollback | `forward.cpp:3242-3279` | Ring restore of `min(V-valid,128)` rows x 40 layers x 528 B; `comp_state` restore plus `compression_step` replay of `valid` rows x 3; `SpecPages::rollback`; `eng_hist_rollback`. |
| DSpine / DFly / DSpark save | `forward.cpp:3280-3292`, `3312-3320`, `dspine2.cpp:1114` | **After** verification, for exactly `valid` rows. Nothing is saved for rejected rows, so there is no drafter rollback at all. |
| Suffix | `spec.cpp:1134-1201` | The rejected suffix is not recomputed. `processed += valid`; the next step re-drafts from the correction token. |

Two other things I checked and found clean: `valid_spec_batch` (`engine.cpp:1568`)
caps a multi verify batch at 576 rows, so the `kSpecCompMaxRows` guard on the
compressor save can never fire while a rollback is pending; and sparse-index reads are
masked by `group < (pos+1)/cr` (`runtime_ops.hip:1040`), which is what keeps stale
rejected latents in a partially written page from ever being read.

The only place reference-v8 re-feeds a target row is the parked continuation
(`engine.cpp:1853-1900`), which re-runs the final emitted token when a caller resumes
at `history.end`. That is unrelated to speculative rejection.

## 4. The one replay, and why it is not recurrent

`k_compress_step` (`runtime_ops.hip:812-843`) writes the state from **only the last
two rows** of the step:

```
if (g == 0) for (unsigned r = rows > 1 ? rows-2 : 0; r < rows; ++r) {
    unsigned slot = ((start_pos+r)&1u)*kKVDim+d;
    state_kv[slot] = kv[r*kKVDim+d];  state_gate[slot] = gate[r*kKVDim+d];
}
```

So the committed compressor state is a pure function of rows `valid-2` and
`valid-1`, plus, when `valid == 1`, the pre-step value of the parity slot that row 0
does not write. Snapshot, restore and replay are therefore all removable by an exact
two-row rewrite. The host `eng_hist` replay (`math.cpp:699`) is 3 int64 and stays.

## 5. Protocol T, and the differential result

Protocol T (transactional prefix commit):
1. Pre-forward: keep the `SpecPages` copy and `eng_hist` copy; keep a `comp_state`
   snapshot (or the single untouched parity slot).
2. Forward: do **not** write the ring. Retain the step's packed rows instead (nothing
   inside a step reads ring slots at positions `>= p0`).
3. After verification: commit rows `[valid-128, valid)` into the ring (the last
   accepted row per ring slot), rewrite the compressor state from rows `valid-2` and
   `valid-1`, restore the untouched parity slot only when `valid == 1`, roll back
   pages, replay `eng_hist`. No journal, no ring restore, no compressor replay.

Pages cannot be made transactional: latent writes are read by later rows of the same
step, so they must happen during the forward.

`a06_state_sim.cpp` models the persistent per-sequence state (ring, host and device
page tables, page contents, three compressor registers, Engram history, drafter
predecessor state, token history) with 64-bit content tags and runs the same scripted
steps through A (reference-v8), T, and an oracle C that re-executes the step with
`count = valid`. Every read of the ring and of the sparse latents is checked against
the committed token at that position.

```
cases=296 fails=0                       (A==C and T==C, all read checks clean)
tail-only ring write variant: 296 fails=0
multi-sequence isolation: 96 fails=0
```

Coverage: accepted counts 0..K for K in {1,2,4,7,63,127,128,255,256,512}; window, page
and 4x-wrap boundaries (`p0` in {0,1,126,127,128,129,255,256,257,383,384,385},
`count` in {2,4,129,513}); greedy and sampled; EOS on an accepted row; `max_tokens`
truncation; the last legal step at `HM_CONTEXT_MAX-4`; a rejected step at
`HM_CONTEXT_MAX-3` (state must stay untouched); two sequences sharing one journal
with no page sharing and no refcount leak; both ring-write variants.

Controls — four mutants, all caught, so the test discriminates:

| Mutant | Caught |
|---|---|
| T forgets the untouched parity slot | 76/296 |
| A restores one row too many | 43/296 |
| T commits the first rejected row | 225/296 |
| T commits every accepted row in decreasing order | 57/296 |

## 6. Work actually removed, and metadata cost

Device traffic of the rollback path only (the rejected rows' own forward work is
identical in both and is not counted). Per step, K=3 (`count=4`):

| committed rows | A bytes | T bytes | delta | A device ops | T device ops | A replay rows |
|---|---|---|---|---|---|---|
| 1 | 393,984 | 212,736 | T -181,248 | 6 | 3 | 3 |
| 2 | 351,744 | 254,976 | T -96,768 | 6 | 3 | 6 |
| 3 | 309,504 | 297,216 | T -12,288 | 6 | 3 | 9 |
| 4 (nothing rejected) | 242,688 | 314,880 | **T +72,192** | 1 | 2 | 0 |

Closed form: `T - A = 42,240*(min(valid,128) - min(V-valid,128)) - 21,120*V - 12,288`.
For `V <= 128` that is **T wins iff `valid < 0.75*V + 0.146`**, i.e. iff at least a
quarter of the rows are rejected. For `V > 128` T always wins. At `V=513, valid=1`
A moves 33.4 MB and T moves 17.2 MB. T never removes the `V*12,288` B compressor
save, because `valid` is unknown when the save happens.

Aggregate over the 295 non-capacity cases (not a workload; the mix is arbitrary):
A 3,040,721,664 B / 1,593 device ops / 43,026 replayed compressor rows,
T 2,051,236,224 B / 988 device ops / **0** replayed rows.

Metadata cost, unchanged by T: `spec_snap` reserves 25,534,464 B of device workspace
(journal 12,165,120 + 256 x 24,576 snapshot + 7,077,888 compressor saves). T needs the
same 12.2 MB for retained rows, so it saves no memory; it only stops writing the
journal and stops restoring the ring.

Why this does not qualify: for scale, `count=4` writes 84,480 B of packed KV per step,
so the rollback path (302,592 B at `valid=2`) is ~3.6x the step's own packed-KV write
traffic — but packed KV is not the bottleneck. Using the coordinator's archived solo
prose figure of 39.37 tok/s (about 25.4 ms per step, from the brief, not measured by
me), 352 KB at any plausible unified-memory bandwidth above 50 GB/s is under 8
microseconds, i.e. **under 0.03 % of a step**. Even the worst case (`V=513`, 33.4 MB)
is ~0.3 % of a step that itself takes far longer than 25 ms. A 3x decode target cannot
come from here.

## 7. Minimal host patch

`a06_comp_commit.patch` (34 diff lines, no new kernel, applies with
`patch -p1` to a v8 tree, verified by dry run): in the rollback block, restore the
compressor snapshot **only when
`valid_rows == 1`**, and replace the three `compression_step` replays of
`valid_rows` rows with one call per compressor over rows
`[valid_rows-2, valid_rows)`. The state transition is exactly the one the simulator
validates as T. It removes one 24,576 B device copy whenever `valid_rows >= 2` and
reduces each compressor launch from `valid_rows` rows to 2 rows.

It is **not** a speed patch and must not be presented as one: no benchmark was
possible, so it carries no gate, no median and no ceiling. Its case is that it deletes
the only recompute in the target model and makes the rollback easier to reason about.
[Local workflow details omitted.]
device tests, an independent review and a noise-aware A/B gate before anyone claims
anything about it.

I deliberately did **not** patch the ring. The deferred-commit variant only wins when
more than a quarter of the rows are rejected, needs a 12.2 MB retained-row buffer, and
would change three fused kernels on the hot path for a fraction of a percent.

## 8. Limitations

- The simulator is a *model* of reference-v8 built from the cited lines. `A == C`
  validates my model, not silicon. No device execution, no HIP, no RDMA.
- Acceptance is scripted, not sampled from a real acceptance distribution. The
  workload-weighted benefit of T is therefore unknown; only the per-outcome table and
  the break-even rule are established. A measured acceptance histogram at K=3 would be
  enough to settle it, and the answer would almost certainly still be "too small".
- Byte counts assume each modelled write is a real 528 B row. In reference-v8 the ring
  write and the journal write are fused into the attention kernel with the data already
  in registers, so their true cost per byte is lower than T's separate commit pass.
  The byte comparison therefore *overstates* T's advantage.
- Cross-rank agreement on `valid_rows` is not modelled. If ranks ever disagreed, both
  protocols would diverge identically; that is a separate question from this one.
- Not covered: image/vision rows, YOCO span splitting inside a verify step, dual-pipe
  prefill, and the `spec_replay` plan flag (no producer in the reference-v8 gateway).

## 9. Command and artifacts

```
cd work/a06
g++ -O2 -std=c++20 -Wall -Wextra a06_state_sim.cpp -o a06_state_sim
taskset -c 5 ./a06_state_sim --quiet > results.txt
```

| Artifact | sha256 |
|---|---|
| `work/a06/PLAN.md` | 64c214351794d4e96e3f338beeebf330ca0d8bb569b913f9e60116a29e3c7aef |
| `work/a06/a06_state_sim.cpp` | e5b164a6370461f2d33a28e1e85acf5f3f69b8e97d3dd9aaceedbf0177bd32e3 |
| `work/a06/a06_comp_commit.patch` | e83bfe07c171744dd29f6e8ce7166a31768d4e7900d83642de8556d76410a703 |
| `work/a06/results.txt` | 4d5ff968a6105d1b4a48dae2c15f5d2dfc2b7e65ef573cbd5fc1733cbca53d26 |

The diff was taken from a private scratch copy of `forward.cpp` that was removed
after the patch was verified. Nothing outside `work/a06/` was written, and the
compiled simulator binary was removed after `results.txt` was produced.
