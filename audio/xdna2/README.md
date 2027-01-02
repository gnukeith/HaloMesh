# HaloMesh XDNA 2 Audio Backend (`libhalomesh_audio_xdna2.so`)

Standalone C++20 NPU audio plug-in for `CohereLabs/cohere-transcribe-2.0-nano` on AMD XDNA 2 (AIE2p), implementing both the v1 (`hm_audio_xdna2_backend`) and v2 (`hm_audio_xdna2_backend_v2`) C ABI vtables with strict fail-closed semantics and zero CPU or GPU inference fallback.

Powered by [FastFlowLM](https://github.com/ROCm/FastFlowLM) (v1.0.17 MIT design references and pinned AIE2p toolchain contract).

## Design Summary

- **Pure Native BF16 (`mac_elem_64` -> FP32):** Defaults strictly to `bf16_mac_elem_64` with untouched read-only BF16 `model.safetensors`. Rejects BFP16/INT8/W4A8 overrides fail-closed.
- **Multi-Bucket Static Plan (`1/2/4/8/16/35 s`):** Maps mel frames `[2..3501]` to exact 3x stride-2 subsampled encoder frame counts (`13/26/51/101/201/438`), tracks 4.0 MiB (3.5 MiB usable) MemTile L2 KV residency, and accounts reconciled BF16 bytes (`151,025,664 B` active decoder step, `18,350,080 B` once-per-chunk bridge + cross K/V, `715,698,176 B` encoder, `23,016,170 B` `aux_ctc.heads.8`).
- **Exact `aux_ctc.heads.8` K=8 Lossless CTC-Spec:** Collapses Layer-8 CTC argmax frames, maps `alignment_tokenizer` to decoder vocab (`14,716/14,716` exact overlap), resyncs causally by normalized alphanumeric character offset (with sliding 6-char suffix recovery for `HM_AUDIO_CLEAN` dropped fillers and `<|pnc|>` capitalization rules), verifies up to 7 draft tokens in one K=8 pass with atomic KV rollback, and auto-disables drafting if rolling `tau < 1.5`.
- **Linux `amdxdna` Runtime & Bounded `SYNC_BO`:** Uses `<drm/amdxdna_accel.h>` directly for `/dev/accel/accel0` char-device validation, firmware `>= 1.1.0.0` gating, `DRM_AMDXDNA_HW_CONTEXT_ALL` fatal-error health checks, GPU-active DPM0 / 1-2 column thermal pacing, `AMDXDNA_BO_SHMEM` creation, `explicit_bzero` privacy scrubbing on `bo_destroy`, and overflow-safe pre-ioctl range validation (`size > 0 && offset <= bo_size && size <= bo_size - offset`) for CVE-2026-89978 and CVE-2026-139671.
- **Strict Fail-Closed Execution:** Missing `/dev/accel/accel0`, old firmware, missing or tampered AOT `manifest.json` / `.xclbin` / `.switches`, or missing host XRT 2.25.0 dev libraries fail fast with diagnostic status codes and never fall back to CPU or GPU.

## Pinned Dev-PC Toolchain Contract

Defined in `toolchain.lock.cmake` and verified against `FastFlowLM v1.0.17` (`4ea2b6c71d697e6b8514b27a2c655684e220766f`, MIT):

- AOT Kernel Build Image: `ghcr.io/rocm/fastflowlm/aie-build@sha256:1a97324957a81178be1882570e40228aba1934e07fad8cfc2b12220a6908fc4c`
- `mlir-aie`: `ngdxzy/mlir-aie` (`flm_build`) @ `4143812c93bf205250a9b762fb09147410e87558`
- Peano (`llvm-aie`): `22.0.0.2026090201+a36c62b9`
- XRT utilities / host dev: `2.25.0` (`1:2.25.0-4~noble1`)

Note: the official `aie-build` image builds AIE2p `.o`, `.mlir`, `.xclbin`, and `.switches` bitstreams (`kernels/Makefile`, `kernels/build_xclbins_in_container.sh`) using `libxrt-utils` (`xclbinutil`), and does not ship `libxrt-dev`. Host compilation of XRT execution in `libhalomesh_audio_xdna2.so` links statically against the pinned XRT 2.25.0 archives (`libxrt_coreutil.a`, `libxrt_core.a`, `libaiebu.a`, `libcert_dtrace.a`) when `-DHALOMESH_XDNA2_XRT_ROOT=/path/to/xrt-root` is supplied (using `compat/uuid/uuid.h` if the dev host lacks `libuuid-devel` while providing `libuuid.so.1`). Compute nodes still require the matching XRT 2.25.0 XDNA runtime shim (`libxrt_driver_xdna.so.2.25.00`) alongside kernel `amdxdna` and firmware `>= 1.1.0.0`. Never compile on compute nodes.

## Dev-PC Build & Test

Standalone fail-closed build (without XRT SDK):

```bash
cmake -S audio -B out/audio-rel -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build out/audio-rel -j1
HALOMESH_COHERE_MODEL=/path/to/CohereLabs__cohere-transcribe-2.0-nano \
  ctest --test-dir out/audio-rel --output-on-failure -j1
```

Build against pinned XRT 2.25.0 sysroot:

```bash
cmake -S audio -B out/audio-xrt225 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DHALOMESH_XDNA2_XRT_ROOT=/path/to/xrt-root
cmake --build out/audio-xrt225 -j1
HALOMESH_COHERE_MODEL=/path/to/CohereLabs__cohere-transcribe-2.0-nano \
  ctest --test-dir out/audio-xrt225 --output-on-failure -j1
```

For ASan + UBSan verification (Clang):

```bash
cmake -S audio -B out/audio-san -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=clang++ -DHALOMESH_AUDIO_SANITIZE=ON \
  -DHALOMESH_XDNA2_XRT_ROOT=/path/to/xrt-root
cmake --build out/audio-san -j1
HALOMESH_COHERE_MODEL=/path/to/CohereLabs__cohere-transcribe-2.0-nano \
  ctest --test-dir out/audio-san --output-on-failure -j1
```
