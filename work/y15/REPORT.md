# y15 REPORT — GREEDY DSpine2 tail: owner-only shortlist gather

**Status: preliminary implementation + CPU differential. Not approved, not merged, not deployed.
No timing claim is made anywhere in this report.**

## 1. Outcome

A production-shaped patch replaces the greedy DSpine2 tail's dense `bs*k_cand` FP32 score
allreduce with a **one-round byte-slice gather of only the candidate positions this rank owns**,
packed in original (slot-major, candidate-minor) shortlist order and delivered to rank 0, which
rebuilds the stock score vector **bit-for-bit** and then runs the **existing**
`dspine2_select_token`. The native sharded head kernel, the weights, the precision, the sampler
and the entire sampled path are untouched. No replica, no distributed `exp` estimate.

CPU differential: **4102 checks passed, 0 failed** over 132 randomised shapes plus crafted
exactness cases, negative controls, fault injection and a 3-rank call-site model.

## 2. What ships

| Artifact | Role |
|---|---|
| `patch/dspine2_greedy_tail.hpp` | pure half: canonicalisation, ownership, counts, pack, reconstruct, layout digest |
| `patch/dspine2_greedy_tail_engine.hpp` | Engine half: once-per-engine head agreement, eligibility, step driver |
| `patch/y15.patch` | unified diff against `../reference-v8/kernels` (598 lines, applies clean) |
| `tools/make_patch.py` | regenerates the diff; every edit asserted to match exactly once |
| `tools/extract_v8.py` + `gen/*` | verbatim extraction of 12 reference functions with per-function sha256 |
| `src/y15_shim.hpp`, `src/y15_main.cpp` | CPU shim + differential harness |
| `run.sh` | one-job build+run, `taskset -c 6`, `ulimit -v` 800 MiB, `ulimit -f` 16 MiB |

Touched files in the patch: `runtime/src/dspine2.cpp` (call site), `runtime/src/collectives.cpp`
(one adapter), `runtime/src/runtime_internal.hpp` (one include, one Engine field, one
declaration), plus the two new headers. Verified with `patch -p1 --dry-run` against a pristine
copy of the three reference files: **exit 0, all five files check**.

## 3. Exactness

Stock oracle = the verbatim `scalar_reduce<float,float>` from `transport/src/reduce3.hpp`
over three dense local vectors built to the kernel contract read from
`runtime_ops.hip:4526-4551` and `dspine2.cpp:2004-2013` (`-INFINITY` for `id >= kVocab`,
`0.f` for an id outside this rank's shard, the dot otherwise), followed by the verbatim
`dspine2_select_token`.

| Case | Stock | Gather | Control |
|---|---|---|---|
| `-0.0f` owned value | `00000000` | `00000000` | identity canonicalisation gives `80000000` — **must differ** |
| sNaN `7f800001` owned by rank 2 | `7fc00001` | `7fc00001` | unquieted `7f800001` — **must differ** |
| `+-inf` owned | `inf / -inf` | identical | — |
| `id >= kVocab` | `-inf` | `-inf` | `+0.0f` fill — **must differ** |
| valid id no shard owns | `+0.0f` | `+0.0f` | — |
| value tie `{7,9,9}` at 5.0 | token `7` | token `7` | `>=` mutant gives `9` — **must differ** |
| duplicate ids, malformed ids | bit-identical | bit-identical | — |

Reconstruction reproduces the *pinned* expression `rank_add(rank_add(a,b),c)` with `v` at the
owner and `+0.0f` elsewhere, which is exactly what the shipped allreduce computes at a
singly-owned position. The pinned order is load-bearing in general: the control
`((a+b)+c)` vs `((b+a)+c)` on two different-payload NaNs yields `7fc00001` vs `7fc00002`.

Non-finite owned values are **carried, not rejected**. `dspine2_cand_score_shard` only returns
`hipGetLastError()` (`runtime_ops.hip:4903`) and never reads the device reject flag, so a
non-finite dot reaches the host today and `dspine2_select_token` skips it
(`dspine2.cpp:331`). Rejecting it would have changed observable behaviour.

## 4. Negative finding: the first layout digest was insufficient

The per-step digest originally covered only the table (counts + offsets + total). A negative
control that gave rank 2 a **permuted** shard view — same slice lengths, different ownership —
was **accepted once in 16 seeds**, which would have gathered values into the wrong positions
with no error. The digest now also mixes `view.off[]` and `view.rows[]`. After the fix:
**0 accepted, 16 caught** (15 by the transport's own length check, 1 by the digest). The
permuted-ownership case is not reachable through the agreed path, but the control is now in the
artifact and it is the reason the digest has its current shape.

## 5. Malformed input, transport status, partial packets, fallback

| Case | Result |
|---|---|
| `bs` 0 / >16, `k_cand` 0 / >1024 | `HM_ENGINE_E_INVALID` (shape checked before eligibility) |
| overlapping shards | not agreed → gather disabled **before the run** |
| shard past `kVocab`, zero-row shard | not agreed |
| one rank incapable (`!rdma_zero_copy`) | not capable → stock path, decided before the run |
| capability changes after the cached vote | `HM_ENGINE_E_PROTOCOL` (no silent divergence) |
| broken `peer_link` map, wrong vote tag | `HM_ENGINE_E_PROTOCOL` |
| peer reports non-OK status | that status is returned |
| **short peer slice** | transport latches `HM_TRANSPORT_E_RDMA_TAG_MISMATCH` → `HM_ENGINE_E_RDMA`; no token produced |
| **occupied slot** | refused, `HM_ENGINE_E_RDMA`; the adapter retires the next slot first |
| oversized plan | refused before the round, `HM_ENGINE_E_CAPACITY` |
| empty slices | still one round (readiness notice), result exact |
| no active slot | `total_bytes == 0`, collective is a no-op, no round consumed |

Fallback is decided **once**, before the tail loop, from replicated data plus a once-per-engine
agreed capability vote, and is never re-decided per step. When false, the tail executes the stock
statements unchanged. The sampled path is gated off entirely.

## 6. Resource accounting vs stock (bs 1/2/4/8/16, `k_cand`=1024)

Stock figures are **analytic from the transport source** (one-round posts the whole vector to
both peers, `rdma_fabric.cpp:3864-3905`; two-round uses `hm_rdma_shard_bounds` thirds in two
phases, `rdma_fabric.cpp:3927-4130`). New figures are **measured** from the simulated wire.

| bs | active | stock mode | stock tx/rank | stock tx total | phases | new tx/rank | new tx total | phases | total ratio |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | one-round | 8 192 | 24 576 | 1 | 2 888 | 8 040 | 1 | 3.06x |
| 2 | 2 | one-round | 16 384 | 49 152 | 1 | 5 688 | 16 096 | 1 | 3.05x |
| 4 | 4 | one-round | 32 768 | 98 304 | 1 | 10 872 | 32 176 | 1 | 3.06x |
| 8 | 8 | one-round | 65 536 | 196 608 | 1 | 21 792 | 64 600 | 1 | 3.04x |
| 16 | 16 | **two-round** | 87 424 | 262 144 | **2** | 43 728 | 128 696 | **1** | 2.04x |
| 4 | 1 (ragged) | one-round | 32 768 | 98 304 | 1 | 2 768 | 8 080 | 1 | **12.16x** |
| 16 | 8 (ragged) | two-round | 87 424 | 262 144 | 2 | 21 904 | 64 632 | 1 | 4.06x |

Ragged batches win hardest because stock sizes the payload from `bs`, not from the slots still
active at step `j` (`dspine2.cpp:2033` skips every other slot). No shape is worse than stock.

**Falsifiable condition for >=3x on stage-4 bytes:** holds iff `A(j) <= pad` and the shard split
is balanced, where `A(j)` is the number of valid in-shard positions among active slots. It held
in every measured full-batch shape; it fails only if a shard owns a heavily skewed share of the
shortlist.

## 7. Disproof of naive primitive reuse

* **D1 — no reusable primitive without a new exchange.** `hm_rdma_allgather_bytes` requires
  identical `rank_offsets`/`rank_bytes` on all ranks (`halomesh_transport.h:510-519`), and
  `e.w.head_off/head_rows` are per-rank model-index data (`loader.cpp:1741-1742`). A rank that
  guesses its peers' slice sizes produces a table the verbatim prologue **accepts**
  (`rc=0`); the wire length check is what kills it (`rank0_rc=14`, `fatal=1`). Measured:
  agreed `[12 12 8]` vs guessed `[12 12 12]`. So the once-per-engine bounds exchange is
  load-bearing, not optional.
* **D2 — the inline control path cannot carry the payload.** `HM_RDMA_INLINE_MAX_BYTES = 96`
  versus a **measured** 64 700-byte payload at bs=16: **674x over**.
* **D3 — the shipped allreduce cannot be narrowed.** Its payload is a dense `(bs*k_cand+31)&~31`
  vector regardless of `ran_mask`.

## 8. What is verbatim and what is modelled

**Verbatim, compiled and executed:** `dspine2_select_token`, `dspine2_mix64`,
`exact_exp_into`, `build_distribution`, `sample_distribution`, `Rng::next/uniform01/exponential`,
`rank_add`, `scalar_reduce`, `hm_rdma_shard_bounds`, the validation prologue of
`hm_rdma_allgather_bytes`, and **both y15 patch headers** (the files that would ship).

**Modelled, not executed:** the body of `exchange_byte_slices` (a CPU wire following
`rdma_fabric.cpp:4722-4910`: refuse while in flight, no-op when empty, memcpy into the tx slot,
post to both peers, validate each peer slice length, latch a fatal mismatch); the head kernel's
output (a model of its documented per-position contract); the adapter's `retire_next_slot`
(a HIP event wait); the call-site glue (restated in `call_site_model()`, shipped as the diff).

## 9. Limitations

1. **No timing.** The win is wire bytes and phases. The new path adds two host memcpys per rank
   per step (own slice into the tx slot, peer slices into `full_dst`, `rdma_fabric.cpp:4814`
   and `:4895`) that the one-round allreduce does not pay, because there the kernel writes the
   registered buffer directly. On a link-bound step this is a clear win; on a memcpy-bound step it
   is not. Unmeasured.
2. **Allgather, not root-gather.** `hm_rdma_allgather_bytes` delivers every slice to every rank;
   ranks 1 and 2 receive bytes they never read. A true root gather would be another **~1.49x**
   smaller (measured column). No root-gather primitive exists in the public API.
3. **Kernel destination change (unmeasured).** In gather mode the head kernel writes
   `e.dspine2_step_scores_pin` (the `hipHostMalloc(..., hipHostMallocCoherent)` slab,
   `dspine2.cpp:927-947`) instead of the registered slot buffer. No slot is acquired, because an
   acquired-but-unrun collective would leave `in_flight` set and the byte-slice exchange would
   refuse.
4. **No HIP, Cargo, network, device or service use**, as instructed. Consequently no ISA audit, no
   build, no hardware number, and no cross-patch timing inference.
5. **Non-owner ranks no longer compute the decision or the stopping mask.** Their local
   `active_mask` is stale and is discarded by the existing agreement. `cum_prob[]` is
   owner-only and is not agreed; nothing outside `dspine2_update_greedy_active` reads it.
6. **Inactive rows are not transferred.** They are defined as `+0.0f`; stock computes them and
   never reads them (`dspine2.cpp:2033`).

## 10. Smallest next discriminating step

**One node, loopback fabric, greedy tail only, bs = 1/2/4/8/16 and one ragged `ran_mask`:
measure stage-4 wall time and wire bytes for (a) stock `F32HostReduction`, (b) this gather, and
(c) the same kernel writing to the registered slot buffer vs the pinned slab.** That single A/B
separates the two live counterarguments — added host memcpy versus removed wire bytes, and the
kernel-destination change — and it is the only measurement that can turn the 2.0x–12.2x byte
reduction into a time claim. Nothing else should be built first.

## 11. Reproduction

```
cd work/y15 && ./run.sh          # -> RESULTS.txt, exit 0 on success
```
`g++ -O2 -std=c++20 -Wall -Wextra -fno-fast-math -ffp-contract=off`, one job, `taskset -c 6`,
`ulimit -v 819200`, `ulimit -f 16384`. Observed: `y15: checks passed=4102 failed=0`.

| File | sha256 |
|---|---|
| `PLAN.md` | `16c2d43f23ff60e86e1552bc8a3cfed611ba912b0b09e247927b00fc33dac736` |
| `patch/dspine2_greedy_tail.hpp` | `e9b42e28a35bec6002824f0f558ecb414f77482f15bb0d9794b8f964e645b2c5` |
| `patch/dspine2_greedy_tail_engine.hpp` | `5182db9d84dc4f945d9c2f00a9c822ba2914cec6fcc0442113c00d9c4978b00b` |
| `patch/y15.patch` | `4133131b302a4ccc33ae4089852e6331228a3ae483b899c29d14ad5e6ddda085` |
| `src/y15_shim.hpp` | `05b426931edd54790999d21d2353ce840c00ea6cf722cb858d3c23bde40e8147` |
| `src/y15_main.cpp` | `85f5ae0fd10801c5ae054b4c8767690b8adf248231c8c6552d2e5475c2dd1a22` |
| `tools/extract_v8.py` | `afc0eee6b0a94bb6dff64cf96824e86cad1922bb66d153530fa76e6a4abd3697` |
| `tools/make_patch.py` | `7b710a800f6f5cd9bc8facc4cedf59a17fbd9a5cd9a8e9b010bf235f61bd3ebc` |
| `run.sh` | `7dddbc3ec537fc4d154865b616c14f458802775e081dcce1aa97d080eb343196` |
| `RESULTS.txt` | `681b6909b44100332dd23f6262000d948451124e4a6750dba2fe4e27472417c9` |
| `gen/v8_extracted.manifest` | `7502458cec5985cd525ffb4d37a1ee13f6af93ca6ceef482a5783575d51e4ba6` |

## 12. Retention

Keep only if a hardware run shows no stage-4 regression. Independent paired review under
`review policy` remains mandatory; this report is not an approval and confers none.
