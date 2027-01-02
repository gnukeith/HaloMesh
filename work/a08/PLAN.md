# A08 | Bounded positive top-k compact exchange for speculative P and Q

Preliminary L1 math + L3 host candidate. No HIP, no device, no target, no network, no repo edit, no
[Local workflow details omitted.]

## 1. Current full path and cost

Sources are relative to the supplied read-only `reference-v8/kernels` (pinned by SHA-256 in `run.sh`).

| Path | Native site | Row movement today |
|---|---|---|
| Target P (speculative verify) | `runtime/src/forward.cpp:3137` `build_distribution(p_raw,kVocab,sp.temperature,sp.top_k,sp.top_p,p_probs)` | `gather_full_logits_batch_owned` (`collectives.cpp:787-822`) stages **all** `g` rows and **all-gathers** them; the owner keeps only rows `j ≡ owner (mod 3)` |
| Draft Q (dense CPU) | `runtime/src/spec.cpp:645` `build_distribution(...)` + `:650` `sample_distribution(prob,rng)` | `gather_full_logits_batch` (`collectives.cpp:824-827` = owned gather with `owner_rank=0, world=1`) all-gathers every live row at every depth |
| Direct filtered draw (non-speculative decode) | `runtime/src/forward.cpp:575` `sample_logits(full.data(),kVocab,...)` after `gather_full_logits` | one full-row all-gather per row |

`hm_rdma_allgather_bytes` sends each rank's block to **both** peers, so one vocabulary row costs
`8*V = 8*129280 = 1,034,240` application bytes summed over directed links, in one blocking phase.
Staging is `n_rows*V*4` bytes per rank (`collectives.cpp:805`), bounded by `kGatherBytes` which is
what caps `kMaxBatchLogitsRows` at 20 (`runtime_internal.hpp:139-141`).

## 2. Work to remove

For a **strict** cap `0 < k < V`, the native `build_distribution` / `sample_logits` results depend on
the row only through (a) `maxv`, (b) the global first-`k` entries under the native total order
`(double(logit)*inv_t descending, id ascending)`, and (c) the parameters. `sum_all` is *not* read when
`keep < n` (`math.cpp:528-574` never accumulates it; `math.cpp:292-318` is the same for
`sample_logits`). So the full row can be replaced by the union of per-shard top-`min(k,width)`
entries. The candidate sends `8 + 6*min(k,wmax)` bytes per row per directed link instead of
`4*width`, keeping the same symmetric all-gather primitive and the same phase count.

## 3. Assumptions

* `0 < top_k < kVocab` for the row, `temperature > 0` (otherwise the row is declined, see §7).
* Bit-identical `inv_t = 1.0/double(max(T,1e-5f))` on all ranks (same shared plan, same build flags).
* Shard widths come from `split32_extents` and stay below 65536 so a `uint16` local offset is exact.
* Draft rows use `s->offer.sp`, target rows use live `s->sp` (`spec.cpp:1310`); the two may differ and
  the candidate therefore decides per row, never per sequence.

## 4. Conditional end-to-end opportunity

Bytes per vocabulary row fall from `1,034,240` to `48 + 36*k`. At `k=64` that is 2,352 (439x). The
per-rank staging buffer for a 20-row gather falls from 10,342,400 B to 23,520 B. This is a byte and
memory result only. It qualifies as a decode win **only if** the vocabulary all-gather is a material
fraction of a decode cycle; §5 says it is not, at the archived shapes.

## 5. Counterargument (the reason this is not a 3x lever)

At the archived shapes the vocabulary exchange is not the bottleneck. One solo cycle moves
11 rows (5 Q + 6 P) = 11,376,640 B; at a 25 GB/s link that is ~0.45 ms of a ~150 ms cycle
(39.37 tok/s solo prose), i.e. <=0.3%. The same phase count remains, so latency is unchanged. The
3x decode target must come from somewhere else. I expect the measured win to be inside noise and I
will report it as such rather than claim a speedup.

## 6. Minimal disproof

A single row where the compact union disagrees with the native full-row call by one bit, or where the
branch selection (`hot.size() >= keep`) differs. Both are checked directly by the harness.

## 7. Exactness

Claims to be tested, not asserted:

1. `|hot_union| >= k  <=>  |hot_full| >= k`, so the native hot branch and the fallback branch are
   selected identically.
2. The first `k` of the union under `(key desc, id asc)` equals the global first `k`; every global
   top-`k` entry is inside its own shard's local top-`k`.
3. Duplicates, `-0.0` vs `+0.0`, and ties that straddle a shard boundary resolve by ascending global
   id exactly as native.
4. `top_p` with strict `k` uses `total_for_p` over the first `lim` sorted entries in both paths.
5. The union must never be passed with `n == k`; when the union has exactly `k` entries the
   candidate appends inert `-inf` entries so `keep < n` still selects the native truncation branch.
6. Non-finite local entries other than `-inf` (`NaN`, `+inf`) are detected **before** any prefix is
   selected and raise a collective exception that sends the row down the original path.
7. Inactive rows are transmitted with a fixed header and consume no RNG and no probabilities.

## 8. Independent validation

Red/green differential against the **unmodified native helpers** (the real `math.cpp` is compiled in,
the real `forward.cpp:3133-3201` verify lambda and `forward.cpp:496-506` / `spec.cpp:12-19` mixers are
extracted by `sed` at pinned hashes). Compared artifacts: raw probability bytes, drawn token, RNG
state, first-rejection index, commit sequence. Control mutations that must fail are included so the
test is proven to discriminate.

## 9. Future isolated hardware protocol (not authorized here)

Measure, on one authorized target, the exposed time of the vocabulary phase with the full gather and
with the compact exchange, interleaved, at 1/2/4/8 streams, cold/warm/queued, plus p50/p99 ITL and the
slowest rolling ten seconds. Only if that phase is material does this become a speed item. A later
device-side top-k would also remove the unchanged 517,120 B/row host read, but it must reproduce the
FP64 key exactly or it is contract-breaking.

## 10. Retention and fallback experiment

Keep the candidate only if it is bit-exact on every tested state. If any state diverges, retain the
negative finding and the original path. `run.sh` deletes all generated artifacts on exit.
