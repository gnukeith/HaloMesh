# LD-DEC31: `w2_bm64_v2` -> `w2_bm64_v2b` (routed W2 `src` fix + counterexample)

One-line upstream fix: delete `if (row < tile.rows) src = p.jobs[src] / 6;` from `grouped_w2_cut`. `w2_bm64_v2_bench.hip` and `w2_bm64_v2_spec.hpp` copied byte-identical; GPU kernels/LDS/host harness untouched. All commands pinned `taskset -c 5`; no tracked/global/study edits; no `hipcc`/GPU/`ssh`/`scp`/`cargo`/`hw-runs/`.

## Patch diff vs v2

Only the bug line is removed (plus hunk line counts `+149 -> +148`, second hunk `+1943 -> +1942`; 7,161 B). `grouped_w2_cut` body extracted from the applied patch:

| Tree / state | Body bytes | Body SHA-256 | `p.jobs[src]` | `/ 6` | `src` line |
|---|---:|---|---:|---:|---|
| v2 buggy (`old_t1`) | 4,727 | `5ff70950ff81044f4af67c9d07e07f2a188b4698012e9a6374aba679c2639e7f` | 1 | 1 | direct overwritten |
| v2b standalone Track 1 | 4,679 | `7b180d4765ae9d0502d952b5fa2250ae2cf34edc4aba22c342dc9e16d9d448eb` | **0** | **0** | `size_t src = tile.begin + row;` |
| v2b standalone Track 2 | 4,679 | `7b180d4765ae9d0502d952b5fa2250ae2cf34edc4aba22c342dc9e16d9d448eb` | **0** | **0** | same |
| v2b Track 1 W13->W2 | 4,679 | `7b180d4765ae9d0502d952b5fa2250ae2cf34edc4aba22c342dc9e16d9d448eb` | **0** | **0** | same |
| v2b Track 1 W2->W13 | 4,679 | `7b180d4765ae9d0502d952b5fa2250ae2cf34edc4aba22c342dc9e16d9d448eb` | **0** | **0** | same |
| v2b Track 2 W13->W2 | 4,679 | `7b180d4765ae9d0502d952b5fa2250ae2cf34edc4aba22c342dc9e16d9d448eb` | **0** | **0** | same |
| v2b Track 2 W2->W13 | 4,679 | `7b180d4765ae9d0502d952b5fa2250ae2cf34edc4aba22c342dc9e16d9d448eb` | **0** | **0** | same |

Only remaining `p.jobs` use in `grouped_w2_cut` is the output scatter `size_t row_base = size_t(p.jobs[pos]) * p.k + col + lane;` (stock epilogue).

## Raw FP4 + U2 parity vs stock `grouped_tile<false,false,64,Panel::padded>`

For `First=false, Shared=false, Rows=64, Layout=padded`: `workers=256`, `bn=64`, `columns=2`, `loaders=4`, `depth=4` (stock) / `3` (cut), `base=(wave/2)*16`, `bc=(wave%2)*32`, `col=start+bc`.

| Stage | Stock | `grouped_w2_cut` | Raw | U2 |
|---|---|---|---|---|
| Input row | `src = tile.begin + row` (`linear.hip:1582`) | `src = tile.begin + row` | match | match |
| Activation loads | `row<tile.rows && z+b<blocks`, `i=src*blocks+z+b`, `s.mid + i*32 + 8*strip`, `s.mid_scale[i]` | identical | match | match |
| Weight fetch | `fetch_weight<false,4>(w.w2, start+wc, …, z)` with `WeightPanel.block=t%4` | same call, `slot=t%4 < 3`; chunks step 3 cover every `b` once | raw `code=w.scales[c*blocks+b]` | U2 `code=w.scales.codes[i/16]` |
| Format branch | `if constexpr (requires { w.w1.scales.codes; })` | `if constexpr (requires { w.w2.scales.codes; })` | both false (`hm_expert` has `hm_weights` pointers; `.codes` absent) | both true (`hm_expert_u2` has `hm_weights_u2` for w1/w3/w2) |
| U2 unpack | `b=z+slot`, `index=(start+c)*blocks+b`, guard `start+c<n && b<blocks`, `unpack_scale2(w.w2.scales, index, code)` | identical, same guard + `unpack_scale2` | skipped | identical |
| 255 reject + scale | `code==255 -> reject`; `scale(code)`; `tile.scale[c]` | `code==255 -> reject`; `scale(code)` at `c ^ 8*slot` (read back with same XOR) | every `b` visited once in both | every `b` visited once in both |
| Decode | `stage_weight<false,true>` -> `decode_weight<false,true>` lo/hi halves | same `decode_weight<false,true>`, `w2_put` halves at strip XOR `2*slot` | match | match |
| Barrier/schedule | `if(z) sync_lds()`; stage; `sync_lds()`; fetch `z+depth`; skip inactive `base>=rows||col>=n` | same order, `z+=3` | match | match |
| Compute | `lo/hi`, `c0/c1`, `wmma lo->hi`, `rintf`, `*sx`, `fmaf(..., sw0/1, result)` | identical order/ops, WMMA operands via `w2_get` XOR | match | match |
| Epilogue | `col>=n return`; `r=base+2d+half`; `row_base=jobs[tile.begin+r]*k+col+lane`; BF16 `store` | identical (`jobs[pos]` scatter) | match | match |

Dispatch: `!First && !Shared && Rows==64 && Layout==padded` matches both raw padded down (`launch_grouped` `mode==padded`) and U2 (`!Shared && routed` forces padded), same `bn=64`, same `blockIdx.y<count` guard/grid. XOR stage layout was already cleared by both reviewers.

## Patch apply checks (`git apply --check -C3 --whitespace=error`)

All 6/6 PASS on scratch copies of `cand-c-v4b-cross/src` and `spellbreak-c-v2-cross/src`: W2 standalone, W13->W2, W2->W13. Actual sequential apply in both orders exits 0 and yields byte-identical `linear.hip` per track: T1 `1081be48...`, T2 `2f63d441...`.

## Regression test + red->green

New `test_routed_src_lookup_regression` (`test_w2_bm64_v2.cpp:497-548`, +8 checks): `make_problem(384,768,64,6,{64x6},22)`, offsets `64*e`, `jobs[64*e+t]=6*t+e` (verified permutation), tile 1 `{id=1,begin=64,rows=64}`:

- direct `src=tile.begin+row`: **0 / 4,096** mismatches vs stock W2 (plus full `compare_cta` parity/raw/lifetime/error pass);
- buggy `jobs[src]/6` input remap: **4,087 / 4,096** mismatches (64/64 tile rows map to wrong source row);
- probe output: `direct=0/4096 buggy=4087/4096`.

Red proof (scratch spec cut-arm mutated to `if (row<rows) src=p.jobs[src]/6;`, run `g++ -O2 -Wall -Wextra -Werror`): exit 1, `routed_src_lookup_regression FAIL`, `FAIL :513: par.parity_ok (counterexample stock vs direct cut)`, `FAIL :531: direct_mism == 0 (src = tile.begin + row: 0/4096 mismatches)`; total 89 failures. Old patch body scan: `p.jobs[src]=1`, `/ 6=1` (above table). Green after fix: all 9 builds PASS.

## 9-build verification (CPU 5)

Env: `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:abort_on_error=1`, `UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`. Flags: `-std=c++20 -Wall -Wextra -Werror`; GCC `-O2`; Clang `-O1/-O2 -g -fsanitize=address,undefined -fno-omit-frame-pointer` (no `-ffp-contract=off` CLI flag; only test pragma). Upstream adds `-DW2_SPEC_USE_UPSTREAM -I<track>/kernels/include -I<track>/kernels/hip`.

| Build | Checks | Failures | Warnings / diagnostics | Regression |
|---|---:|---:|---|---|
| GCC 16.2.1 `-O2` standalone | 34,880 | 0 | 0 / 0 | PASS |
| Clang 23.1.8 `-O1` ASan+UBSan standalone | 34,880 | 0 | 0 / 0 | PASS |
| Clang 23.1.8 `-O2` ASan+UBSan standalone | 34,880 | 0 | 0 / 0 | PASS |
| GCC 16.2.1 `-O2` Track 1 upstream | 120,552 | 0 | 0 / 0 | PASS |
| Clang 23.1.8 `-O1` ASan+UBSan Track 1 | 120,552 | 0 | 0 / 0 | PASS |
| Clang 23.1.8 `-O2` ASan+UBSan Track 1 | 120,552 | 0 | 0 / 0 | PASS |
| GCC 16.2.1 `-O2` Track 2 upstream | 120,552 | 0 | 0 / 0 | PASS |
| Clang 23.1.8 `-O1` ASan+UBSan Track 2 | 120,552 | 0 | 0 / 0 | PASS |
| Clang 23.1.8 `-O2` ASan+UBSan Track 2 | 120,552 | 0 | 0 / 0 | PASS |

(`+8` checks vs v2: standalone 34,872 -> 34,880; upstream 120,544 -> 120,552.)

## Integrity (SHA-256)

`cmp -s` against `w2_bm64_v2/`: `w2_bm64_v2_bench.hip` byte-identical, `w2_bm64_v2_spec.hpp` byte-identical.

| File | Bytes | SHA-256 |
|---|---:|---|
| `w2_bm64_lds_cut_vs_cand_c_v4b.patch` | 7,161 | `7619dfbc9f1ef3066c3a42a317d877b8f52aa0f1fc0f9bc22c707af19e900180` |
| `w2_bm64_v2_bench.hip` | 45,275 | `ca3b2e746645b8a8e5cc6b3bd39ba469debf0c18634bca41dfd2fc8d39281d11` |
| `w2_bm64_v2_spec.hpp` | 47,443 | `f7174a5d48d6e5703721aadfd7c1cb8f6e0ca1df66ee069767a2b0403af81fd4` |
| `test_w2_bm64_v2.cpp` | 34,848 | `d7a2564aa7f2c55019082624b4db68d006ef482625fec59b5079baeb40cd3b64` |

Cleanup: `/tmp/halomesh/w2bm64v2b` removed, `TMP_ABSENT_OK`; git tracked tree clean (only untracked `work/w2-bm64-v2b/`). Not run per containment: `hipcc`/GPU bench (bench source unchanged `ca3b2e74...`, v2 binary source still exact).
