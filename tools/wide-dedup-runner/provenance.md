# HALO-46 build and toolchain provenance

Revision: standalone gfx1151 parity and benchmark runner for the frozen HALO-28 wide-dedup MoE
kernel (`dedup_wide.hip`, commit `f15c6ee9`), authored under `tools/wide-dedup-runner/`.
This file records the compiler/toolchain identity, the exact versioned build and verification
commands with target arch and flags, and the resulting artifact hashes from the dev-host
qualification run on `fedora`. Raw command output lives in `logs/` (`logs/build.log`,
`logs/hipcc_version.log`, `logs/gxx_version.log`, `logs/rocm_version.log`,
`logs/python_version.log`, `logs/toolchain_provenance.log`, `logs/qualification.log`).

## 1. Host and toolchain identity

| Item | Value |
| --- | --- |
| Host | `fedora` (dev machine), `Linux 7.3.8-300.fc45.x86_64 x86_64` |
| Dev GPU | `gfx1201` (wrong-arch negative control only; **no gfx1151 device on fedora**) |
| Target arch | `gfx1151` (offload compile, wave32; no silicon execution on this host) |
| HIP compiler | `/usr/bin/hipcc`, HIP version `7.2.53211-9999`, `clang version 22.0.0.rocm` (`Target: x86_64-redhat-linux-gnu`, `InstalledDir: /usr/lib64/rocm/llvm/bin`) |
| ROCm version | `hipconfig --version` = `7.2.53211-9999` |
| Host C++ compiler | `/usr/bin/g++`, `g++ (GCC) 16.2.1 20261029 (Red Hat 16.2.1-3)` |
| Python | `Python 3.15.2` (tools run with `python3 -I`) |

The toolchain block is captured fresh on every `build.sh` run (step "toolchain versions"); see
`logs/toolchain_provenance.log` for the timestamped record. Dev-host limitation: `fedora` has no
`gfx1151` GPU, so the runner is compiled for `gfx1151`, ISA-audited, and device-code-compared
against the frozen HALO-28 reference, but it has never executed on `gfx1151` silicon. No silicon
result or speedup claim is made here; that requires Akame on a `gfx1151` node.

## 2. Exact build commands (from `build.sh`, defaults shown)

Environment defaults: `HIPCC=/usr/bin/hipcc`, `CXX=g++`, `LLVM_PATH=/usr/lib64/rocm/llvm/bin`,
`HALO28_REF=$HOME/.local/share/halomesh/work/HALO-28/build/libhalo28_wide.so`,
`HALO26_REF=$HOME/.local/share/halomesh/work/HALO-26/build/linear.o`, `TMPDIR=$PWD/tmp`.

Compile/link (all C++20; host helpers use `g++ -O2` with exact-arithmetic flags; device code
uses `hipcc --offload-arch=gfx1151 -O3 -DNDEBUG`):

```
g++ -std=c++20 -O2 -fPIC -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math \
    -Isrc -Ipinned/kernels -Ipinned/kernels/include -c src/wide_host.cpp -o build/wide_host.o

hipcc --offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG -Wall -Wextra -fPIC \
    -Isrc -Ipinned/halo28 -Ipinned/kernels/include -c src/wide_runner.cpp -o build/wide_runner.o

hipcc --offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG -Wall -Wextra -fPIC -fvisibility=hidden \
    -Ipinned/kernels/include -DHM_TARGET_ARCH='"gfx1151"' -DHM_TARGET_WGPS=20 \
    -DHM_TIER1_EAGER_FUSIONS=1 -c pinned/kernels/linear.hip -o build/linear.o

hipcc --offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG -Wall -Wextra -fPIC -fvisibility=hidden \
    -Ipinned/kernels -Ipinned/kernels/include -Ipinned/halo28 \
    -DHM_TARGET_ARCH='"gfx1151"' -DHM_TARGET_WGPS=20 \
    -DHM_TIER1_EAGER_FUSIONS=1 -c pinned/halo28/dedup_wide.hip -o build/dedup_wide.o

hipcc --offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG -Wall -Wextra -fPIC -fvisibility=hidden \
    -Ipinned/kernels/include -DHM_TARGET_ARCH='"gfx1151"' -DHM_TARGET_WGPS=20 \
    -DHM_TIER1_EAGER_FUSIONS=1 -c pinned/kernels/ops.hip -o build/ops.o

hipcc --offload-arch=gfx1151 build/wide_runner.o build/wide_host.o build/linear.o \
    build/dedup_wide.o build/ops.o -lamdhip64 -o build/halo_wide_dedup_runner

g++ -std=c++20 -O2 -fPIC -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math \
    -Isrc -Ipinned/kernels -Ipinned/kernels/include tests/test_wide_host.cpp \
    build/wide_host.o -pthread -o build/test_wide_host

g++ -O3 -ffp-contract=off -fno-fast-math -std=c++20 -pthread \
    -Ipinned/kernels/include -Ipinned/kernels -Ipinned/halo28 \
    pinned/halo28/wide_dedup_oracle.cpp -o build/wide_dedup_oracle
```

Compile result: 0 warnings (`logs/build.log`), `BUILD PASS`. The `gfx1151` runner and pinned
kernel objects are always built with `-O3 -DNDEBUG`; the `-O2` host builds are host-side fixture
and oracle helpers compiled with `-ffp-contract=off -fno-fast-math` for exact reference arithmetic
(flagged `DEBUG_BUILD` in the static scan and dispositioned as false positive in
`logs/static_scans/disposition.tsv`).

## 3. Verification and qualification commands

Run order (each step is fail-closed in `build.sh`):

1. Pin check: `python3 -I tools/verify_pinned.py --pinned-dir pinned [--halo28-ref ...] [--halo26-ref ...]`
   (18/18 checks; 15 runner pins + oracle pin + 2 reference-object hashes
   `HALO28_REF_SHA=14e67aa5...09e6`, `HALO26_REF_SHA=beaf48ac...acb0`).
2. Toolchain capture: `hipcc --version`, `g++ --version`, `python3 --version`,
   `hipconfig --version` (logs listed above).
3. Compile/link (section 2).
4. Host fixtures: `./build/test_wide_host` (148/148 pass).
5. HALO-28 host oracle: `./build/wide_dedup_oracle` (28/28 pass).
6. Checker/tool hashes: `sha256sum tools/*.py tests/test_receipt_schema.py` (`logs/checker_hashes.log`).
7. Validator/tool tests: `python3 -I tests/test_receipt_schema.py` (38 tests OK).
8. ISA audits: `PATH="$LLVM_PATH:$PATH" python3 -I tools/audit_isa.py -v gfx1151
   build/halo_wide_dedup_runner` (417 kernels, 3 images, wave32, zero spills/scratch/FP64) and
   `... -v gfx1151 build/ops.o`; target-kernel checks via
   `python3 -I tools/check_target_kernels.py logs/isa_audit.log --section halo_wide_dedup_runner`
   and `--section ops.o` (16/16 target rows; 9 `halo28::dedup_wide_*` rows).
9. No-cooperative check: `python3 -I tools/check_no_cooperative.py --object build/dedup_wide.o
   --source pinned/halo28/dedup_wide.hip` (no cooperative launch or grid-sync symbols).
10. Device-code comparison: `python3 -I tools/verify_device_code.py --label ... --ours ... --ref ...
    --ref-sha256 ...` with fresh `mkdtemp` extraction: `build/dedup_wide.o` vs HALO-28
    `libhalo28_wide.so` (9/9 kernels, 53,816 encodings identical) and `build/linear.o` vs HALO-26
    `linear.o` (398/398 kernels, 850,910 encodings identical).
11. Dry-run receipt: `./build/halo_wide_dedup_runner --dry-run --pinned-dir pinned --output
    build/dry_run_receipt.json` (exit 2, schema check pass) and the wrong-arch guard negative
    control (`./build/halo_wide_dedup_runner --pinned-dir pinned --output
    build/wrong_arch_receipt.json` on the `gfx1201` dev host; exit 2, `wrong_arch` logged,
    schema check pass).
12. Tampered-pin negative control: copy `pinned/` to `tmp/pinned_tamper`, append a line to
    `halo28/dedup_wide.hip`, run the runner (exit 2, no receipt, `SHA-256 mismatch`) and
    `verify_pinned.py` (exit 1).
13. Artifact hashes: `sha256sum` of binaries, objects, and receipts (`logs/artifact_hashes.log`).
14. Static scans over the authored runner delta (`src`, `tests`, `tools`, `build.sh`, `README.md`,
    `provenance.md`, `PRIOR_OBJECTIONS.md`):
    `python3 -I <skills>/engine-perf-integrity/scripts/perf_redflag_scan.py --files ...`,
    `python3 -I <skills>/ml-integrity/scripts/ml_redflag_scan.py --files ...`,
    `python3 -I <skills>/cleanup/scripts/find_litter.py ...`; logs in `logs/static_scans/`, with
    `logs/static_scans/disposition.tsv` covering every hit 1:1 (checked inline by `build.sh`).
15. Privacy scan: `python3 -I tools/privacy_scan.py src tests tools pinned README.md build.sh
    provenance.md PRIOR_OBJECTIONS.md` and `python3 -I tools/privacy_scan.py logs build`
    (0 hits, 0 secret bytes).
16. Gated silicon command (not run on fedora; requires gfx1151 node and Akame clearance): the
    runner is launched under `python3 -I tools/memwatch.py` with `--admission-required-bytes` from
    the receipt (`4,971,957,144` for `g-small`, `10,068,466,920` for `g-real`), `--admission-samples 3`,
    live abort floor `3 GiB + 64 MiB` (`3,288,334,336` B), bounded stop, and post-run idle check;
    see README section 6 for the full command template.

## 4. Artifact SHA-256 (dev-host build)

| Artifact | SHA-256 |
| --- | --- |
| `build/halo_wide_dedup_runner` | `271ef90ec811757e3d9ef91996d3e8390be1bc1cca28a8db666a55fe390ad57f` |
| `build/wide_runner.o` | `a025cb415c3116e6841279838ef09065a8a123720454417889af069022d7eb54` |
| `build/wide_host.o` | `a79058c99f007042c02d85251f8a21e8b3e6a2c6991c61e9288999358d46bfad` |
| `build/linear.o` | `e74c2653d183602f3514a436dae76862719b56967af6db135a8527db5f00f897` |
| `build/dedup_wide.o` | `4ebcffff8da568692d355ad228381ecd9195b7911c8f822c7e78c058b7782a6f` |
| `build/ops.o` | `58bc38efe5ba926f72e17ae1c7a2063da231375496b72b8d55fe594c649bbdd6` |
| `build/test_wide_host` | `d8de552fd9e33607992373afd98585f593e2e80f389dbafcdf1439ad47052b5c` |
| `build/wide_dedup_oracle` | `ea8b46f65811dc0960b1395f6c8d2fabf0ce8ac82b435c1d8d2019068cd3d3a5` |
| `build/dry_run_receipt.json` | `a5ce51bef7f1ee5add3110177e514215dbb1326bc8092326494eb594a539b6ef` |
| `build/wrong_arch_receipt.json` | `6634996d70e1bf332582e7dcf911682a73c28fbff9a32571fb6ffc16c1d9d622` |

Authored tool/test hashes (also in `logs/checker_hashes.log`):

| File | SHA-256 |
| --- | --- |
| `tools/check_receipt_schema.py` | `0e5100b1b7a98fad68e352b2ecb6933e2710dc99a747756fd4952309dd9031a6` |
| `tools/verify_device_code.py` | `1596bb3f548fa75e94bf05a1cbfd653c64917ad8c0bf35885fe44e31ddd5266c` |
| `tools/verify_pinned.py` | `1bf2c7295270f54f8f319549a4df80dd93dc65718450d91cd7d9bf4ec94dfa77` |
| `tools/check_target_kernels.py` | `fd4fb615aea96b7a1b4bca1ce549b5576206e086854463ac300710125f82d183` |
| `tools/check_no_cooperative.py` | `f767a0f11edeff37db0cdfb9f09d81e30d0c1abfb48e8f1df7f87c6b9b297af1` |
| `tools/audit_isa.py` | `42823c2de20cc224dde00833e45b771b31b72c950a672fa5bc52ed740f099c2d` |
| `tools/privacy_scan.py` | `6cdd9ec463de1c7eba4d2fdbdb59f7002066e9134a5bf20ce3ecf9d2ed76f935` |
| `tools/memwatch.py` | `7b67d2edfb7783ab45e7c3fc2c34758b1e3696ff3b33fc688c034dfff1ee4fe9` |
| `tests/test_receipt_schema.py` | `4fe2fef095f2b9dbb05aff944fc8bea0b66573b4b023e061c049fbcc28cfb18a` |
