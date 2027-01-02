# Reviewer B — Stage 4 re-review of fixed `df11_bench` (micro3b)

**Scope:** `df11_bench` only, after `lut_used = view.lut.used`, `blob.shrink_to_fit()`, and `-Wall -Wextra -Werror`.
**Artifact dir:** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/df11/`
**Date:** 2026-12-29

## Verdict: APPROVE

All four gates pass. LUT `used` is sourced from `validate()` at runtime (not a zero-init), the shrink is emitted before the raw mirror, the ISA/image audit is clean, the build is warning-clean, and the framework-3 run is 96/96 bit-exact with `lut_bytes=1024`.

---

## 1. SHA-256 — exact match

```
expected: 271d193f1addddcfd41c0b1eb90e6bffc9a7a0929274651201a574acfc6fbff3
actual:   271d193f1addddcfd41c0b1eb90e6bffc9a7a0929274651201a574acfc6fbff3
file:     .../round-aa-cross/df11/df11_bench (70440 B)
```

## 2. ISA/image audit (`audit_isa.py gfx1151 df11_bench -v`, pinned CPU 2)

Exit 0. Output:

```
VGPR SGPR LDS WMMA BPERMUTE BFI KERNEL
4 6 0 0 0 0 (anonymous namespace)::evict(unsigned int*)
34 17 4096 0 20 0 void df11::gemv4<true>(unsigned int const*, unsigned short const*, unsigned int, float const*, float*, unsigned int*, unsigned int, unsigned int)
28 16 2048 0 20 0 void df11::gemv4<false>(unsigned int const*, unsigned short const*, unsigned int, float const*, float*, unsigned int*, unsigned int, unsigned int)
df11_bench gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 3, 'images': 1, 'wmma': 0, 'bpermute': 40, 'bfi': 0}
```

- 3 kernels, 1 image, wave32, 0 spills, 0 scratch, 0 FP64, 0 WMMA, 0 BFI, 40 `ds_bpermute_b32`, 34 VGPRs packed / 28 VGPRs raw, LDS 4096 B packed (2 KiB LUT + 2 KiB `xs`) / 2048 B raw.
- Matches checked-in `audit.log` exactly.

## 3. x86 disassembly — `lut_used` is genuinely live (no 0 self-init)

Source: `df11_bench.hip:104` `const uint16_t lut_used = view.lut.used;` → `:105` range check → `:106` `Buffer<uint16_t> lut(lut_used, view.lut.entries)` → `:127` `gemv4<true>(..., lut.p, lut_used, ...)` → `:158` printf `2*lut_used`.

Verified in the linked binary `df11_bench` (`View` at `[rsp+0x3f0]`: data `+0`, rows `+8` = `0x3f8`, cols `+12` = `0x3fc`, raw `+16` = `0x400`, `lut.entries` `+20` = `0x404..0xc03`, `lut.used` `+0xc04`):

| x86 site (linked binary) | Instruction | Meaning |
|---|---|---|
| `0x96f2` | `movzx ebp, WORD PTR [rsp+0xc04]` | loads `view.lut.used` into `rbp` (NOT 0) |
| `0x96fa`–`0x9702` | `lea eax,[rbp-0x1]; cmp eax,0x400; jae throw` | `require(0 < lut_used <= 1024)` |
| `0x9718`–`0x972b` | `rsi=rbp; rdx=&[rsp+0x404]; call Buffer<uint16_t>::Buffer` | `hipMalloc(lut_used*2)` + `hipMemcpy` from LUT entries |
| `0x98d8` | `mov QWORD PTR [rsp+0xe0], rbp` | spills `lut_used` across the loop |
| `0x9d67`–`0x9d76` | `rax=[rsp+0xe0]; mov DWORD PTR [rsp+0xcc], eax` | kernel arg #3 `used` = `lut_used` (arg ptr set at `0x9dbe`) |
| `0x9e50`–`0x9e68` | `rdi = gemv4<true>`; `call hipLaunchKernel` | packed launch with `{packed.p, lut.p, lut_used, dx, dy, errors, rows, 5632}` |
| `0x9bf1` | `mov DWORD PTR [rsp+0xcc], 0` | raw launch passes `0` (correct, separate path) |
| `0xa1db` | `mov rbp, [rsp+0xe0]` | reloads `lut_used` for summary |
| `0xc00b` | `lea ecx, [rbp+rbp*1]` | `2*lut_used` = `lut_bytes` arg to summary printf (`0xc03e`, fmt at `0x17ee`) |

No local-init path exists: `view` is returned by `validate` (`0x96ab call validate`, struct return write at `[rsp+0x3f0]`) and `0xc04` is read only after that call. Runtime output confirms `lut_bytes:1024` on all four shapes (not 0, not 2048).

`blob.shrink_to_fit()` codegen in the linked binary: `pack` returns at `0x9596`; inline shrink runs `0x95a3`–`0x965f` (capacity check `0x95ca`, exact-size `_Znwm` 0x95ee, old blob `_ZdlPvm` 0x965f); `Buffer<uint16_t> raw` ctor call at `0x9677` (inlined `hipMalloc`+`hipMemcpy` in `cac6`–`cad9`); `w` freed at `0x9687`; `validate` at `0x96ab`; `Buffer lut` ctor at `0x972b`; packed `hipMalloc` 0x9757 / `hipMemcpy` 0x9781; `blob` freed 0x97bd; flush 0x97db, errors 0x9801, dx 0x9827/0x9849, dy 0x9875. Host `.s`: `.LBB0_69 # shrink_to_fitEv.exit.i` sits before `Buffer raw` ctor and `validate` — shrink is not elided.

## 4. Exact explicit host+GPU peak after `blob.shrink_to_fit()`

Deterministic inputs (`mt19937(318+n)`, `normal(0,0.03)`); host replication of the exact RNG+`pack`+`validate` matched the framework-3 run to the last digit for all 4 shapes:

| rows n | blob_words | bits/weight (run = host) | lut_used / bytes | GPU steady | host+GPU steady | post-shrink peak (window) |
|---:|---:|---:|---:|---:|---:|---:|
| 5,632 | 10,582,861 | 10.676472 | 512 / 1024 B | 165.0433 MiB | 165.3011 MiB | **165.3011 MiB** (final steady) |
| 7,168 | 13,468,848 | 10.676276 | 512 / 1024 B | 192.5759 MiB | 192.8806 MiB | **205.6843 MiB** (raw mirror + `w`) |
| 8,192 | 15,393,220 | 10.676450 | 512 / 1024 B | 210.9324 MiB | 211.2683 MiB | **235.0564 MiB** (raw mirror + `w`) |
| 22,528 | 42,331,090 | 10.676383 | 512 / 1024 B | 467.9110 MiB | 468.6844 MiB | **646.2537 MiB** (raw mirror + `w`) |

**Global peak after shrink = 646.2537 MiB (677,646,152 B) at n=22,528**, at line 99 `Buffer<uint16_t> raw(w_count, w.data())` (before line 100 releases `w`):
- Host: `w` 242.0000 MiB (uint16 N·K) + shrunk `blob` 161.4802 MiB (42,331,090 × 4 B) + `expected` 0.34375 MiB (16n) + `x` 0.0859375 MiB (90,112 B) + `y` 0.34375 MiB = **404.2537 MiB**.
- GPU: `raw` = 242.0000 MiB (hipMalloc during copy; `lut` not allocated yet) → **242.0000 MiB**.
- Total = **646.2537 MiB** (677,646,152 B).

After `w` and `blob` are freed (steady-state wrappers live), n=22,528 is **468.6844 MiB** = GPU 467.9110 MiB (`raw` 242 + `packed` 161.4802 + `lut` 0.00098 + `flush` 64 + `errors` 4 B + `dx` 0.08594 + `dy` 0.34375) + host 0.7734 MiB (`expected`+`x`+`y`). Mid-`Buffer packed` overlap (host `blob` + GPU `packed` + `raw` + `lut`) is 565.735 MiB, below the 646.254 MiB peak.

## 5. `-Wall -Wextra -Werror` — clean build

Rebuilt in `/tmp` with the documented flags (`hipcc --offload-arch=gfx1151 -std=c++20 -O3 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math df11_bench.hip`, plus `-L/usr/lib64 -lamdhip64` only because local linker needs the explicit lib): **exit 0, 0-byte compiler output** (no warnings). `main` size identical to shipped binary (`0x42e9`), `.rodata`/`.data` byte-identical.

## 6. Hardware run (framework-3, gfx1151, CPU 2, idle GPU)

Held-out SHA rechecked on node (`REMOTE_SHA=271d193...ff3`), exit 0, wall 5,144 ms. Full log: `research128/hw-runs/df11_bench_micro3b_b/run.log`.

- 96/96 per-rep JSON lines `"correct":true`, no stderr, hash parity per shape (`5e395cd345b45602`, `0e590ba14de181e9`, `2cb766846559ddb8`, `13b33bbdb9a7d49a`), both paths identical, all `lut_bytes:1024`.
- Summary: n=5632 raw 0.6072 ms / df11 0.5896 ms (1.0298×); n=7168 0.7078 / 0.7075 (1.0005×); n=8192 0.7962 / 0.7902 (1.0076×); n=22528 1.8688 / 1.9343 (**0.9662×**, df11 3.4% slower at largest shape). All `bits_per_weight` match host replication exactly.
- Local host is not gfx1151: direct invoke fails fast with `DF11 benchmark failed: requires gfx1151 wave32` (exit 1), no silent fallback.

## Safe CLI

```sh
# one-shot pinned remote run (checks SHA before/after, GPU idle/mem guard)
research128/hw-runs/run_micro_on_fw3.sh df11_bench_micro3b_b \
  research128/flash/round-aa-cross/df11/df11_bench \
  271d193f1addddcfd41c0b1eb90e6bffc9a7a0929274651201a574acfc6fbff3 \
  ReviewerA ReviewerB 180

# pinned local checks
nice -n 19 ionice -c 3 taskset -c 2 env PATH=/usr/lib64/rocm/llvm/bin:$PATH \
  python3 scratch/native/src/kernels/tests/audit_isa.py gfx1151 \
  research128/flash/round-aa-cross/df11/df11_bench -v
```

**APPROVE.**
