# Audio Plane (`halomesh-audio-tinyasr`)

## Scope
Owns the isolated, low-latency, native-streaming Speech-to-Text worker powered by `TelegramMessenger/TinyASR` (`dkaraush/tinyasr`). Runs on CPU SIMD (AVX-512 VNNI / AVX-VNNI / AVX2 / ARM NEON) with zero GPU VRAM or GPU bandwidth contention, communicating with the MIT-licensed `control-plane/` exclusively over a private (`0600`) local Unix domain socket (`HMA1` binary framing).

## Always / Never Rules
- **License Isolation:** `TelegramMessenger/TinyASR` and its model packs are licensed under `GPL-3.0-or-later`. Keep `audio/` as a standalone process/crate and NEVER add `tinyasr` as a Cargo dependency inside the MIT `control-plane/`.
- **Zero GPU Contention:** Never allocate GPU memory, launch GPU kernels, or touch GPU/RDMA buffers from `audio/`. Keep model footprint compact (~40-46 MB RAM per loaded language pack) and pin CPU affinity (`HALOMESH_AUDIO_CPU_AFFINITY`) away from Control Plane / Tool Armor cores on dedicated cluster nodes.
- **Exact Native Published Weights:** Run the published INT4 `.tzf`, `silero_vad.onnx`, `tinylid.bin`, and optional `tinypar.tpar` files untouched with SHA-256 verification (`ops/download-tinyasr.py`). Never re-quantize or mutate weights.
- **Flat O(1) Streaming Memory:** Keep `tinypar` detached from live `Session` models and keep the Silero-VAD pre-roll ring + 5 s post-speech silence recycle active so multi-hour live streams stay strictly O(1) in RAM across both continuous speech and extended silence; attach `tinypar` only to `Transcription` (file mode) when explicitly configured.
- **Fail Closed:** Reject malformed IPC frames, oversized payloads (>4 MiB/frame), unsupported sample rates/formats, truncated WAV/PCM inputs, unidentifiable `language=auto`, unknown languages, or concurrency overflow explicitly with typed `ERROR` frames. Never silently fall back to another model or drop errors.

## Exact Commands (Run on Dev/Build Machine Only, from Repo Root)
- Build portable release: `cargo build --release --manifest-path audio/Cargo.toml`
- Build Zen 5 AVX-512 VNNI release: `RUSTFLAGS="-C target-cpu=znver5" cargo build --release --manifest-path audio/Cargo.toml`
- Run unit tests: `cargo test --manifest-path audio/Cargo.toml`
- Run real-model end-to-end gate (fails if fixtures missing): `HALOMESH_REQUIRE_REAL_AUDIO=1 HALOMESH_TEST_TINYASR_DIR=<model-dir> HALOMESH_TEST_TINYASR_WAV=<wav> cargo test --manifest-path control-plane/Cargo.toml --test audio_streaming -- --nocapture`
- Format & lint: `cargo fmt --manifest-path audio/Cargo.toml --check && cargo clippy --manifest-path audio/Cargo.toml --all-targets -- -D warnings`
- Download models: `python3 ops/download-tinyasr.py --out-dir <model-dir> --packs en-es-it-pt`
- Benchmark streaming latency & RTF: `audio/target/release/halomesh-audio-tinyasr bench --model-dir <model-dir> --lang en`
