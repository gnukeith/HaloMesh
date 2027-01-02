# Reviewer B Re-Check: `halomesh-control-plane-spellbreak-c-v1-clean` (Remapped Artifact)

- **Verdict: `APPROVE`**
- Target: `research128/cp-release-bins/halomesh-control-plane-spellbreak-c-v1-clean` + unchanged paired `build-runtime/libhalomesh_runtime.so`, `build-kernels/libhalomesh_kernels.so`.
- Date: 2026-12-30. All CPU work pinned to CPU 2 (`taskset -c 2`). Source dirs read-only; ELF/strings/ldd run on `/tmp/rev-sbc1b-sec/` copies; scratch removed.

## 1. Pins and perms (start == end == pinned)

| Artifact | Mode | SHA-256 |
|---|---:|---|
| `cp-release-bins/halomesh-control-plane-spellbreak-c-v1-clean` (9,857,264 B) | **0555** | `20bed2cbe57e356e58f804b932bc4d0f467ca2a63e475f4941a26af042dd1d86` |
| `spellbreak-c-v1-cross/build-runtime/libhalomesh_runtime.so` | **0555** | `e1291e19b940674cd91c01c53d5ebf45161ef0d4b767aecc613c0e9433c4711c` |
| `spellbreak-c-v1-cross/build-kernels/libhalomesh_kernels.so` | **0555** | `4a2c4be003e0d2d405a5dbc13d4308cf32ec6fa878c3734354257b0981c29098` |

- All three match the task pins exactly. Control-plane hash also matches Reviewer B's own clean remap rebuild from `LDU-REV-SPELLBREAK-C1` (`20bed2cb...`, 9,857,264 B), so the binary is byte-identical to the reproducible remap recipe.

## 2. Hygiene on `/tmp` copies (`strings -a`)

| Check | `cp-clean` | `runtime.so` | `kernels.so` |
|---|---:|---:|---:|
| `/home/` | **0** | **0** | **0** |
| `/root/`, `/Users/`, `user` | **0** | **0** | **0** |
| emails / private IPv4+IPv6 | **0** / **0** | **0** / **0** | **0** / **0** |
| secret literals (`hm1_`, `AKIA`, PEM, gh/gl/slack/OpenAI/Google keys) | **0 secret values** (4 prefix strings, below) | **0** | **0** |
| other abs user/local paths (`/opt/local`, `/mnt/...`, `/srv/...`) | **0** | n/a | n/a |

- Remap landed: `/build/.cargo/...` = **345** (exactly the 345 `/home/user/.cargo/...` hits from the old `-c-v1` binary), `/tmp/` = **0**, `sb-c-v1` = **0**. `password` and `api_key` literals = 0.
- The 4 `hm1_` strings are key-prefix validation/format fragments only: `hm1_`, `:hm1_t`, `8hm1_`, and `HALOMESH_ADMIN_KEY must start with hm1_ and be at least 32 characters...`. No key material.

## 3. ELF / dynamic deps

- `readelf -d`: **no RPATH and no RUNPATH** on all 3 ELFs.
- `cp-clean`: NEEDED = `libgcc_s.so.1`, `libm.so.6`, `libc.so.6`, `ld-linux-x86-64.so.2`. `ldd` resolves all under `/lib64`, no missing, no `/home` paths.
- `runtime.so`: NEEDED = `libamdhip64.so.7`, `libibverbs.so.1`, `libcrypto.so.4`, `libstdc++.so.6`, `libm`, `libgcc_s`, `libc`, `ld-linux`; SONAME `libhalomesh_runtime.so`. `ldd` clean (all `/lib64`).
- `kernels.so`: NEEDED = `libamdhip64.so.7`, `libstdc++.so.6`, `libm`, `libgcc_s`, `libc`, `ld-linux`; SONAME `libhalomesh_kernels.so`. `ldd` clean (all `/lib64`).
- PIE, not stripped, Build ID `a012c59c73f2d3a9b1463b8a59ae0c29f666908e`.

## 4. `sources.sha256`

- `sha256sum -c ../sources.sha256` from `spellbreak-c-v1-cross/src`: **456/456 OK**, rc 0, 0 failures.
- File untouched: mode `444`, SHA-256 `92b3e7a02e0c55673e5900a3f85bce535975a94c8f47027288a68906319157d3`.
- `artifacts.sha256` untouched (`6b2fe6fde147f370105569771879a78475342f1b38c5c93b55f94020451fd79e`), both `.so` lines match. Its control-plane line still records the old `halomesh-control-plane-spellbreak-c-v1` (`cded...`); expected, since the `-clean` binary is pinned separately in the task, not a blocker.

## Cleanup

Removed `/tmp/rev-sbc1b-sec/` and `/tmp/rev-sbc1b-src-check.txt`; locked bin/cross dirs untouched; worktree only adds `work/review-spellbreak-c1b-sec/REPORT.md`. End re-hash and modes equal start pins.
