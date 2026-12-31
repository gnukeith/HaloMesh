# HALO-28 — standalone gfx1151 wide-dedup MoE prototype

Status: **standalone dev prototype + host verification only.** Zero shared runtime/kernel files were edited; no GPU, cluster, deploy, or PR. The prototype implements the HALO-19 `wide-dedup-design.md` kernel family in isolation so its arithmetic, ISA, and dataflow can be reviewed before any Lucy runtime integration.

Base tree: installed release snapshot `1f4fec33` (`e8c43d42`), worktree branch `halo28/wide-dedup` on top of HALO-19 commit `898fd0d2`.

## Design implemented

- **Schedule** (`dedup_wide_schedule_and_quant`): one 512-thread block validates the live `ids[6*M]`/`routes[6*M]`, computes `expert_order` bits per row (unchanged `selection.hpp` routine), counts live jobs per expert, and emits a flat job list grouped by expert (`jobs[6*M]`, deterministic ascending flat index within each expert). Every expert emits `ceil(c_e / 64)` slab records `{id, begin, count<=64}`; there are no padding/dummy jobs (`jobs_total = 6*M`). The remaining blocks quantize the live input rows with `quant_group` exactly as installed dedup.
- **Routed projection** (`dedup_wide_project<First,false,64>`): one CTA per `(column block, slab)`. The slab expert's weight group is decoded **once into registers per z/lane** (`decode_group`), then reused across all live jobs in the slab. Jobs are streamed through LDS in 16-job sub-slabs using the installed `dedup_long` pattern (`consume<0/16/32/48>`); the runtime `rows = slab.count` mask plus `Full` template parameter disables only inactive jobs, never synthesizing rows.
- **Shared projection** (`dedup_wide_project<First,true,64>`): `ceil(M/64)` CTAs of 64 rows each, same lane/dot/sum order as routed; raw FP8 shared expert is covered. Native BF16 shared matrices are rejected with `HM_INVALID_ARGUMENT` (out of scope; dispatch must fall back).
- **Reduce** (`dedup_wide_reduce`): installed `dedup_reduce` order generalized to M — six routed partials in ascending expert ID order (`order[r]`), then the shared partial last, FP32 store.
- **U2**: routed U2 weights supported through `hm_moe_decode_dedup_wide_u2` (same decode path as installed U2); raw FP8 shared.
- **Exact per-row arithmetic**: each job accumulates the same four-chain `fdot2` order, `sum_wave` butterfly, `finish_hidden`, `quant_group`, and ascending-ID reduce as the m=1 `persistent_fast` reference; slab order, job order, other live rows, and M do not enter a row's arithmetic.

Prototype bounds and validation (`hm_moe_decode_dedup_wide_scratch_bytes` / launch):

- `2 <= m <= 576`, `topk == 6`, `6 <= experts <= 384`, `k`/`hidden` multiples of 32 up to 65536; otherwise scratch query returns 0 and launch returns `HM_INVALID_ARGUMENT`.
- Scratch formula: `21200 + 7*m*k*2 + ((7*m*hidden + m*k)/32)*68` bytes. Values: M=2 `209,168`; M=64 `6,036,176`; M=65 `6,130,160`; M=576 `54,155,984` (~51.7 MiB) per lane.
- Rejects duplicate/out-of-range expert IDs, non-finite route weights, invalid expert descriptors, unaligned inputs/scratch, and native BF16 shared matrices.
- `m=1` is not accepted by the wide kernel; dispatch keeps the existing `hm_moe_persistent_fast[_route][_u2]` reference for M=1.

## Files

| File | Purpose |
|---|---|
| `dedup_wide.hip` | Full standalone kernel: schedule+quant, routed/shared First/W2 project, reduce, launch validation, `extern "C"` entry points. |
| `dedup_wide.h` | Standalone public declarations (not added to the shared ABI): `hm_moe_decode_dedup_wide_scratch_bytes`, `hm_moe_decode_dedup_wide`, `hm_moe_decode_dedup_wide_u2`, optional `hm_moe_decode_dedup_wide_l128` under `HM_WIDE_ENABLE_LIMIT128`. |
| `wide_dedup_helpers.hpp` | Verbatim subset of the installed `linear.hip` helpers (`Group`, `decode_group`, `group_product`, `sum_wave`, `finish_hidden`, `quant_group`, `expert_order`, etc.) so the prototype compiles against the frozen tree without touching shared files. |
| `verify_wide_dataflow.py` | Full-CFG reaching-definition ISA dataflow verifier for the compiled gfx1151 disassembly; proves job count, arithmetic order, weight reuse, `sum_wave` order, reduce order, and zero FP64. |
| `wide_dedup_oracle.cpp` | Bit-exact host oracle for router, schedule, scratch, decode, wide vs m=1 reference, permutations, U2, real geometry, grouped/dedup boundary. |
| `do-ffn-dispatch-proposal.md` | Reviewed proposal (no shared edits) for `do_ffn` dispatch, API, workspace, fallbacks, tests, and the Rias verify-width correction. |
| `akame-silicon-parity-spec.md` | Silicon parity test specification for Akame HALO-6 on gfx1151 (M set, fixtures, bitwise comparisons, safety, pass/fail rules). |
| `README.md` | This file. |

## Reproduction

All commands run on `fedora`; keep `TMPDIR` off `/tmp` (`/tmp` quota caused compile failure in this environment). Set:

```bash
WT=$(git rev-parse --show-toplevel)  # run from the HaloMesh worktree
WORK=$HOME/.local/share/halomesh/work/HALO-28
export TMPDIR=$WORK/tmp
mkdir -p "$TMPDIR" "$WORK/build" "$WORK/isa" "$WORK/logs"
```

Clean gfx1151 build (exit 0, no warnings):

```bash
/usr/bin/hipcc --offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG -Wall -Wextra \
  -fPIC -fvisibility=hidden -Ikernels/include -Ikernels/hip -Itools/wide-dedup \
  -DHM_TARGET_ARCH='"gfx1151"' -DHM_TARGET_WGPS=20 -DHM_TIER1_EAGER_FUSIONS=1 \
  -shared tools/wide-dedup/dedup_wide.hip -o "$WORK/build/libhalo28_wide.so"
```

ISA spill/FP64/cooperative audit (uses the HALO-16 script; PASS on the default build):

```bash
python3 ~/.local/share/halomesh/artifacts/HALO-16/tools/audit_isa.py \
  -v gfx1151 "$WORK/build/libhalo28_wide.so"
```

Full disassembly for the dataflow verifier:

```bash
cd "$WORK/isa"
llvm-objdump --offloading copy "$WORK/build/libhalo28_wide.so"
llvm-objdump -d --mcpu=gfx1151 \
  copy.0.hipv4-amdgcn-amd-amdhsa--gfx1151 > "$WORK/isa/final.dis"
python3 "$WT/tools/wide-dedup/verify_wide_dataflow.py" "$WORK/isa/final.dis"
```

Host oracle build/run:

```bash
cd "$WT"
g++ -O3 -ffp-contract=off -fno-fast-math -std=c++20 -pthread \
  -I kernels/include -I kernels/hip tools/wide-dedup/wide_dedup_oracle.cpp \
  -o "$WORK/build/wide_dedup_oracle"
"$WORK/build/wide_dedup_oracle"
```

Optional Limit=128 register-pressure probe (rejected, see below):

```bash
/usr/bin/hipcc --offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG -Wall -Wextra \
  -fPIC -fvisibility=hidden -Ikernels/include -Ikernels/hip -Itools/wide-dedup \
  -DHM_TARGET_ARCH='"gfx1151"' -DHM_TARGET_WGPS=20 -DHM_TIER1_EAGER_FUSIONS=1 \
  -DHM_WIDE_ENABLE_LIMIT128=1 -shared tools/wide-dedup/dedup_wide.hip \
  -o "$WORK/build/limit128/libhalo28_wide_l128.so"
python3 ~/.local/share/halomesh/artifacts/HALO-16/tools/audit_isa.py \
  -v gfx1151 "$WORK/build/limit128/libhalo28_wide_l128.so"
```

## Results (frozen prototype)

### Build and ISA audit

- Default build: clean exit 0, no warnings; `audit_isa.py -v gfx1151` PASSES.
- 9 device kernels, wave32; zero spills, zero scratch, zero FP64, zero WMMA/BPERMUTE/BFI; host ELF has no cooperative symbols/strings and only `hipLaunchKernel`/`__hipPush/PopCallConfiguration` runtime calls.
- Register/LDS table (raw VGPR / SGPR / LDS bytes):

| Kernel | VGPR | SGPR | LDS |
|---|---:|---:|---:|
| `dedup_wide_reduce` | 9 | 15 | 0 |
| `dedup_wide_schedule_and_quant` (raw / U2) | 18 | 55 / 57 | 15,372 |
| `dedup_wide_project<First,routed,64>` (raw / U2) | 133 / 140 | 107 / 107 | 45,184 |
| `dedup_wide_project<First,shared,64>` (raw) | 132 | 97 | 45,184 |
| `dedup_wide_project<W2,routed,64>` (raw / U2) | 130 / 127 | 94 / 104 | 9,248 |
| `dedup_wide_project<W2,shared,64>` (raw) | 130 | 86 | 9,248 |

### ISA dataflow audit

`verify_wide_dataflow.py final.dis` → `== RESULT: PASS ==` on all 6 project kernels + reduce. Verified from full CFG reaching definitions (1006 blocks in First routed raw):

- 64 `v_fmac_f32_e32` job sites per project kernel (one per live-slab slot), each `fmac(acc, weight_scale, mul(x_scale, dot_tree))`; activation pairs from matching `ds_load_2addr` groups; 16 pair indices 0..15 per site.
- Four ascending dot2 chains per site (pair sets `{0,4,8,12}`, `{1,5,9,13}`, `{2,6,10,14}`, `{3,7,11,15}`), exact `(p0+p1)/(p2+p3)` tree, zero-initialised accumulators; 1024 dot2 and 512 pair loads fully accounted.
- 16 distinct weight registers, each defined once per z-loop iteration (16 defs; `v_perm_b32` for raw routed/U2, `v_pk_mul_f16` for shared FP8), each used exactly 64 times (1024 uses total), single def block, inside the z-loop; loop contains all sites and no inner loop around weight defs. Loop loads: routed raw/U2 `flat_load_b128`:1 + `flat_load_d16_u8`:1 (+ `flat_load_b32`:4 U2) + `global_load_b32`:8 + `ds_store_b32`:4; shared `flat_load_b128`:2 + `flat_load_d16_u8`:1 + `global_load_b32`:4 + `ds_store_b32`:4.
- `sum_wave`: 64 sites per kernel with exact butterfly (32-lane includes `permlanex16 0xfedcba98` + `SWAP,8/4` + `quad_perm[2,3,0,1]`/`[1,0,3,2]`; 8-lane `SWAP,4` + both `quad_perm`s); First kernels also have the one `v_max_f32_dpp` `maximum<32>` for quant scale; inputs equal the 64 fmac accumulator registers.
- Reduce: one backedge over 6 slots, order loaded from schedule `order` (offset 16), `order & 7`, `order >>= 3`; shared last; one FP32 store; exactly two `v_add_f32` in the kernel.

### Host oracle

`wide_dedup_oracle` → **28/28 PASS in 10.8 s** (`== RESULT: PASS (pass=28 fail=0) ==`). Coverage:

- Router: deterministic bitwise ids/routes, 6 distinct in-range ids, weight bits `raw/(total+1e-20)*1.5`, min-ID tie-break, non-finite reject, `expert_order` matches header + ascending, duplicate/out-of-range reject.
- Schedule/scratch: slab splits `ceil(c_e/64)` for c_e = 63/64/65/66/128/129; duplicate/out-of-range/nonfinite rejected; scratch formula matches the compiled library (2/64/65/576 as above; invalid m/topk/experts/k rejected); decode rejects scale=255 and FP8 NaN bytes.
- G1 geometry k=256, hidden=256, experts=16, M=576: schedule valid (`jobs_total=3456`, slabs ≤438, no dummy jobs); wide vs m=1 reference `jobs=4032`, mid/partial/output bit-exact; exhaustive sweep M=1..576 `rows_checked=166,176` bit-exact per-row output; slab-order and job-order permutations bit-identical at M={2,8,16,40,64,65,72,136,264,513,576}; fresh recompute live-row mask bit-exact at M={2,8,64,65,72,136}.
- G2 lane-complete k=1024, hidden=256, experts=16, M=72: mid/partial/output bit-exact; prefix M={2,64,65,72} invariant.
- G3 multi-z k=2048, hidden=512, experts=16, M=65 (2 z iterations both projections, hot expert c=65 → 2 slabs): bit-exact; prefix M={2,65} invariant.
- U2 M=65: scale2 codes/lut/pages bit-exact vs reference; U2 bits differ from raw sanity.
- G4 real geometry k=5120, hidden=768, experts=384, M=3 procedural weights: bit-exact; prefix M={2,3}; real-shape schedule invariants at M={1,2,8,16,40,64,65,72,136,264,513,576}.
- Boundary: structural grouped WMMA/`rintf` arithmetic differs from dedup bits; wide avoids grouped divergence at M=65.

### Limit=128 rejected

Building with `-DHM_WIDE_ENABLE_LIMIT128=1` compiles cleanly, but `audit_isa.py -v gfx1151` fails on `dedup_wide_project<First,routed,128>` with `sgpr_spill_count=72`. The default `Limit=64` is retained. Note the prototype's schedule builder still emits 64-job slabs in this build; the Limit=128 build was only a register-pressure probe, and it is rejected on the spill check before any further work.

## Limitations

- **No silicon run**: no GPU/cluster access by this thread. Device-vs-device parity is specified in `akame-silicon-parity-spec.md`.
- **Host oracle transcendentals**: the oracle models `expf`/`log2f` via host libm for both wide and reference paths (`formats.hpp` host path); router bits and per-row FFN arithmetic are exact on host, while device transcendental bit parity is left to the silicon test.
- **Grouped boundary witness is structural**: grouped WMMA/`rintf` arithmetic is not bit-emulated on host; the oracle shows the arithmetic difference structurally and checks that wide/dedup avoids the grouped path at M=65.
- **Prototype constraints**: topk=6, experts≤384, 2≤M≤576; native BF16 shared expert rejected; image rows (`bias_vl`) not handled by the kernel (dispatch fallback); m=1 uses existing `persistent_fast`.
- **Not integrated**: no shared header/runtime/kernel edits; dispatch proposal is a document only. `tools/wide-dedup/` is the entire worktree change.
