# Reviewer B — Fast Stage 4 Provenance & ISA Re-Check (`micro11e-sec`)

## Verdict: **APPROVE**

All pinned artifacts reproduce byte-for-byte, `audit.log` reproduces exactly, the
read-only lock holds, and there is zero drift. The prior micro11d in-place
`llvm-objcopy` blocker is closed.

## Scope & containment

- Study dir (read-only): `research128/flash/round-aa-cross/flash_combined_layer_v4/`
- Dev checks pinned with `taskset -c 4`; no ssh/scp/hipcc, GPU execution, weights,
  or study-path writes. All audit/bundle scratch used `mktemp -d /tmp/...` with a
  `trap rm -rf EXIT` cleanup.
- Only untracked output created: `work/review-micro11e-sec/REPORT.md`.

## 1. Start provenance & lock

Pinned binary: `715,952` B, mode `0555`; dir mode `0555`; remaining 7 files `0444`
(9 entries total, no extra files).

| File | Start SHA-256 | Matches pinned |
|---|---|---|
| `flash_combined_layer_v4_bench` | `7c2c184397a616bdce259920d5bf1c343354e02b396cf5187580070709f26675` | YES |
| `flash_combined_layer_v4_spec.hpp` | `83dc7343c7005c5bd6c8035757858071eac6d48fb7a6e75e768b83ce469222c1` | YES |
| `flash_combined_layer_v4_gfx1151.hip` | `2738857bd7ed2f09ebb19fb70ea247ce259997a5950c263dd33f9ce991fdd66d` | YES |
| `flash_combined_layer_v4_bench.hip` | `ac40151bbd2f0b42548639a1c472c070b5714128cedad4908c98cfda2f6493e9` | YES |
| `test_flash_combined_layer_v4.cpp` | `170c798c3dc4179c2763e6aab6f86aab061937a5e7fabd9a213faf033b8e9fef` | YES |

`sha256sum -c SHA256SUMS` -> **5/5 OK** (all five lines).

## 2. ISA re-audit, linkage, strings

Command:

```
PATH="/usr/lib64/rocm/llvm/bin:/opt/rocm/bin:$PATH" \
  python3 /workspace/HaloMesh-dspine2/kernels/tests/audit_isa.py \
  -v gfx1151 .../flash_combined_layer_v4_bench
```

- Exit 0; 52 stdout lines (header + 50 kernel rows + summary).
- `diff -u audit.log <fresh output>` -> **EXACT MATCH** (empty diff).
- Summary line reproduces exactly:
  `gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 50, 'images': 1, 'wmma': 0, 'bpermute': 415, 'bfi': 48}`
- Independent note/disassembly census on the extracted `gfx1151` bundle:
  - `1` AMDGPU bundle; `50` `.args` kernel entries.
  - `wavefront_size`: 50x `32`
  - `uses_dynamic_stack`: 50x `false`
  - `vgpr_spill_count`: 50x `0`; `sgpr_spill_count`: 50x `0`
  - `private_segment_fixed_size`: 50x `0`
  - `_f64` opcode/symbol hits: 0; `v_wmma_`: 0; `ds_bpermute_b32`: 415; `v_bfi_b32`: 48.
- `ldd`: resolves cleanly to system ROCm/libc libs (`libamdhip64.so.7`,
  `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`, plus transitive
  `libhsa-runtime64`/`libdrm`/`libelf`/`libnuma`/`libz`/`libzstd`); **no RPATH/RUNPATH entries**.
- `strings -a` PII/path scan: **0 hits** for `/home/`, `/Users/`, `/root/`,
  `user`, `dspine`, `experiment/worktrees`, `halomesh`, emails, `10.x`, `192.168.x`,
  `172.16-31.x`. (Total 10,698 strings; only benign kernel symbol names matched the
  loose `@...` symbol regex.)

## 3. End provenance / zero drift

Re-hashed all 5 pinned files after audit/ldd/strings/readelf:

- All 5 end SHA-256 values are **identical to start** (table above).
- Dir still `0555` / `378` B, binary still `0555` / `715,952` B, mtimes unchanged
  (`dir`/`bench` `2026-12-30 02:38:53 UTC`).
- Directory listing unchanged (9 entries, no audit bundles or scratch left behind).
- Repo: no tracked edits; only untracked report at
  `work/review-micro11e-sec/REPORT.md`.
