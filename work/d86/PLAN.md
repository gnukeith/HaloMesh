# D86 independent review plan (Department A)

## Scope and inputs
- Read-only inputs: `a77/{test.cpp,run.sh,cost.py,inputs.sha256}` and `../reference-v8/kernels`.
- Original hypothesis under review: ordered rank hand-off or interval certificates can recover exact full-support temperature draws and speculative correction without all-gather of per-rank vocabulary logits.
- Role: first independent review (read-only). Do not modify candidate or inputs. All writes under `work/d86/`.

## Current full path/cost (from actual reference-v8 source)
- Dense path in `forward.cpp` `verify_one_row` (lines 3133-3201) + non-cyclic loop (3216-3235) and `spec.cpp` draft sampling (648-650) gathers full-vocabulary FP32 logits with `gather_full_logits[_batch]` (`collectives.cpp` 770-823, Block32 column allgather, kVocab=129280, W rank-0/1=43104, rank-2=43072), then runs host scalar `build_distribution` (math.cpp 428-672) and `sample_distribution` (674-687) in binary64.
- Production sharded path already exists (`forward.cpp` 2352-2728, `spec.cpp` 68-186, `collectives.cpp` 928-1128): GPU float softmax stats (256-thread block reductions over FP32), RDMA inline exchange of float max/sum (8 bytes/row), float shard sampling scan, residual sums, owner select. It is approximate versus the scalar CPU reference (test_runtime.cpp 6569-6800 only requires <=1e-6 max error and >=90/100 token matches).
- Transport: `exchange_inline` payload cap HM_RDMA_INLINE_MAX_BYTES=96, synchronous all-to-all; dense allgather sends rank-local slice (W*4 bytes/row) to both peers.

## Work to remove
- Candidate a77 test's idealization `Shards` assumes unmodified binary64 shard folds (`Shards::fold`, `normalize`) and bitwise-equality `compare` against CPU scalar build_distribution; this is not what production sharded kernels produce.
- Candidate's `certificate` guard 2^-29 vs grouped/sequential fold difference; verify bound and hostile cases.
- Candidate's `cost.py` transport accounting vs actual production payloads/phases and omitted device/host work.
- Candidate's reliance on extracted `ref.hpp`: verify sed extraction matches production dense scalar path bit-for-bit including `exact_exp_into` multithreaded reduction (`ExpPool`, math.cpp 338-425).

## Assumptions
- `run.sh` extraction of ref.hpp/verify.inc/commit.inc/draft.inc is faithful to reference-v8 source, except intentionally scalarized exact_exp_into. Verify each line range.
- Candidate test only covers full-support temperature>0, top_k=0, top_p=1 (`build_distribution` full branch) and 4-row verify with 3 drafts; no filters, no sparse Q, no kVocab != V in production.
- No GPU/device/network available; kernel semantics can be simulated from runtime_ops.hip source on CPU for numerical counterexamples (label as source-faithful simulation, not hardware measurement).

## Conditional end-to-end opportunity and counterargument
- Opportunity: if per-rank exact binary64 normalization stats and exact sequential fold order can be reproduced (or certified), interval certificates or ordered handoff might avoid all-gather bytes (~3.6MB/stream/verify batch) and get exact scalar parity.
- Counterargument: exact scalar `build_distribution` uses double products/exp and sequential double summation across the full 129280 entry row; exact residual uses double `max(p-q,0)` and sequential sum. Production sharded path keeps logits on GPU in FP32 and uses tree float reductions/expf/float scan, so binary64 exchanges alone do not recover the exact reference unless logits and exp/sums are recomputed in matching double scalar order. Cost.py also omits these compute/sync costs.

## Minimal disproof
1. Run the candidate test in a copy under work/d86 (verify its own controls pass/fail).
2. Verify ref.hpp extraction against production lines; check `ExpPool` bit-parity and full-size paths.
3. Hostile scalar-double tests of certificate/ordered on a77 model: boundary within guard, underflow/subnormal totals, zero residual, exact u*total==boundary, large sum / cancellation? (probabilities nonnegative; test sum<=2 guard bound), multi-interval margin.
4. Source-faithful CPU simulation of production GPU kernels (float max/sum 256-thread reductions, expf, float shard scan, select_sharded_owner float local_target) on concrete full-size (V=129280) hostile logits, compared with scalar `build_distribution`+`sample_distribution`; exhibit exact token mismatch (with seed or explicit u).
5. Transport/ reachability audit: compare cost.py phases/bytes to production exchange calls (draft 3 depths, verify stats, residual sum, sample exchange) and production `exchange_inline` 96-byte cap/packing; check missing paths (filtered, sparse Q, >3 streams, count limits, `spec_unfiltered`), omitted GPU kernels/D2H syncs, dense phase count.

## Exactness
- Distinguish ideal binary64 model vs finite-precision production. Candidate's own guard analysis must hold for all nonnegative double vectors with n<=129280; production exactness must match scalar dense path bitwise for probabilities and RNG draws/tokens.

## Independent validation and future isolated hardware protocol
- Independent tests live in work/d86; single core taskset 12, one job, <=512 MiB resident, no network/devices.
- Future hardware protocol (not run now): on isolated dev/build + gfx1151 test later, compare dense vs proposed exact sharded token-for-token on fixed seeds across full-vocab rows and hostile near-boundary logits, measure four-dimensional contract (TTFT, decode, prefill, parity) and transport bytes/phases; rollback to dense path if parity differs.

## Retention and fallback experiment
- Retain only independent test harness, scripts, checksums, REPORT.md in work/d86; delete build artifacts/temp. Fallback: if exact double scalar parity cannot be proven/enforced on GPU path, keep dense all-gather or label sharded path approximate (do not claim lossless exactness).
