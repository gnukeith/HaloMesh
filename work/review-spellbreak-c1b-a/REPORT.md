# Provenance & Hygiene Review: `halomesh-control-plane-spellbreak-c-v1-clean` (LN-REV-SPELLBREAK-C1B)

[Local workflow details omitted.]
- **Date (UTC):** 2026-12-30
- **Scope:** Quick security & provenance re-check of the `--remap-path-prefix` rebuilt control-plane binary and its paired pre-approved C++/HIP shared libraries for drained 3-node Spellbreak A/B benchmarking (`HALOMESH_GROUPED_BM128=0`).
- **Verdict:** **APPROVE**

## What this change does

`halomesh-control-plane-spellbreak-c-v1-clean` is a path-remapped release rebuild of the already-audited `spellbreak-c-v1` control-plane binary from the exact same frozen `spellbreak-c-v1-cross/src/control-plane` source tree (`RUSTFLAGS="--remap-path-prefix=$HOME=/build --remap-path-prefix=/tmp/sb-c-v1-cp-build=/src/control-plane"`). The rebuild removes all 345 `/home/<user>/.cargo/...` path strings that leaked into `.rodata` in `halomesh-control-plane-spellbreak-c-v1` without altering compiled functions, dynamic imports, or FFI symbols.

## Verdict

**APPROVE** for drained 3-node Spellbreak A/B benchmarking (`HALOMESH_GROUPED_BM128=0`). Zero blocking or non-blocking findings. Every pinned SHA-256 matched at start and end, all three runtime artifacts are regular `0555` files, all 345 `/home/` and username hits were eliminated and replaced 1-for-1 with `/build/.cargo/`, compiled `.text` and function symbols match the audited `spellbreak-c-v1` binary exactly, and all 456 frozen source files still pass `sources.sha256`.

## Findings

- **Blocking:** None.
- **Should fix:** None.
- **Nits:** None.

## Verification Evidence (CPU 1, read-only on artifacts, ELF tools run on `/tmp/rev-sbc1b/` copy)

### 1. Artifact Integrity & Mode (Start == End == Pinned)

| Artifact | Mode / Type / Size | Pinned SHA-256 | Start == End Match |
|---|---|---|---|
| `halomesh-control-plane-spellbreak-c-v1-clean` | `0555` regular, 9,857,264 B | `20bed2cbe57e356e58f804b932bc4d0f467ca2a63e475f4941a26af042dd1d86` | PASS (exact match) |
| `libhalomesh_runtime.so` | `0555` regular, 13,027,472 B | `e1291e19b940674cd91c01c53d5ebf45161ef0d4b767aecc613c0e9433c4711c` | PASS (exact match; `artifacts.sha256` OK) |
| `libhalomesh_kernels.so` | `0555` regular, 11,163,184 B | `4a2c4be003e0d2d405a5dbc13d4308cf32ec6fa878c3734354257b0981c29098` | PASS (exact match; `artifacts.sha256` OK) |

`artifacts.sha256` passed `5/5` entries (`sha256sum -c`, exit 0).

### 2. Binary Hygiene, ELF Security & Linkage (`clean-bin` copy)

- **Path & PII scan (`strings -a` and raw byte `grep -a`):**
  - `/home/`: **0** hits in `clean` (down from 345 in `spellbreak-c-v1`).
  - Build username: **0** hits in `clean` (down from 345 in `spellbreak-c-v1`).
  - `/build/.cargo/`: **345** hits in `clean` (exact 1-for-1 remap of the 345 cargo registry paths; 0 non-`.cargo` `/build/` hits).
  - `/tmp/`, `sb-c-v1`, `DSpine`, `research128`, `Projects/`, `/root/`, `/Users/`: **0** hits in both `strings -a` and raw bytes. Control-plane source references use crate-relative paths (`src/ffi.rs`, `src/http.rs`, `src/main.rs`, etc.), so 0 `/src/control-plane` or `/tmp/sb-c-v1-cp-build` strings appear.
  - Private IPv4 (RFC1918, CGNAT/Tailscale, link-local), IPv6 ULA/link-local, email addresses, `.ts.net`/`.local`/`.lan`/hostnames, SSH key markers, and secret/token patterns (`AKIA*`, `ghp_*`, `gho_*`, `sk-*`, `PRIVATE KEY`): **0** hits.
- **ELF linkage & hardening (`file`, `readelf -h -lW -dW -SW`, `ldd`):**
  - Type: ELF 64-bit LSB PIE executable, x86-64 (`ET_DYN`), `BuildID[sha1]=a012c59c73f2d3a9b1463b8a59ae0c29f666908e`, `rustc 1.100.0` / `LLD 23.1.5`.
  - Dynamic deps (`DT_NEEDED` / `ldd`): standard system libs only (`libgcc_s.so.1`, `libm.so.6`, `libc.so.6`, `ld-linux-x86-64.so.2`, plus `linux-vdso.so.1`).
  - `RPATH` / `RUNPATH`: **0** entries.
  - Hardening: PIE (`FLAGS_1: NOW PIE`), full RELRO (`GNU_RELRO` + `BIND_NOW`), non-executable stack (`GNU_STACK RW`), 0 `.debug_*` sections.

### 3. Build Provenance & Code/Symbol Parity vs Audited `spellbreak-c-v1`

- **Build log diff (`spellbreak-c-v1-clean.build.log` vs `spellbreak-c-v1-cross/rust-release.log`):**
  - All 147 `Compiling` crate lines and versions match identically, both finishing `release` profile `[optimized]`.
  - The only diff is the local crate path (`halomesh_core` and `halomesh-control-plane` built from `/tmp/sb-c-v1-cp-build` instead of `.../spellbreak-c-v1-cross/src/control-plane`). Confirmed `/tmp/sb-c-v1-cp-build` no longer exists.
- **ELF code & symbol parity (`clean` vs audited `spellbreak-c-v1`):**
  - `.text` section size: identical to the byte (`0x474898` bytes in both).
  - `.dynsym`: **0** diffs.
  - `.symtab`: **21,140** entries in both; **0** diffs across all **10,488** `FUNC` symbols in `(size, type, bind, normalized name)` and **0** diffs across all non-anonymous `OBJECT` symbols. Only `.rodata` (shrank by `0x12d0` bytes from shorter `/build/` paths), `.relro_padding`, and `.strtab` changed.
  - Required audited symbols verified present and matching:
    - `hm_engine_revoke_scope`: present in `.rodata` FFI lookup & error strings; full `hm_engine_*` FFI symbol set (16 entries) is identical.
    - `hm_engine_get_parked_state`: present in `.rodata` FFI lookup string.
    - `SessionDiscardGuard`: `core::ptr::drop_glue::<halomesh_control_plane::http::SessionDiscardGuard>` present at symbol `#2818` (`FUNC LOCAL`, exact `179` bytes in both binaries).
  - `HALOMESH_*` environment variable string set: identical between `spellbreak-c-v1` and `clean`.

### 4. Frozen Source Tree Integrity

- `spellbreak-c-v1-cross/sources.sha256`: **456/456** files passed `sha256sum -c` (exit 0).
- File-set completeness check on `spellbreak-c-v1-cross/src/` (excluding pre-existing Cargo build cache `./control-plane/target/`): **456/456** exact match (`0` extra, `0` missing, `0` symlinks).

## Coverage & Containment Notes

- **Audit depth:** Quick provenance, binary hygiene, and parity re-check anchored to the already-audited `spellbreak-c-v1` binary and frozen `sources.sha256` manifest (no source-code logic re-audit performed, as `0` source files changed).
- **Tools run:** `stat`, `sha256sum`, `file`, `readelf`, `ldd`, `nm`, `objcopy`, `strings`, `grep`, `diff`, `find` (all pinned to CPU 1 via `taskset -c 1`).
- **Not run / out of scope:** Live binary execution, cluster/SSH/GPU checks, and static source scanners (`cargo audit`/`semgrep`) per strict read-only provenance re-check containment rules.
- **Cleanup verified:** `/tmp/rev-sbc1b/` removed and confirmed absent; zero tracked files modified; read-only targets verified unchanged via end SHA-256.
