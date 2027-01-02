# HaloMesh Audio Plane (TinyASR Native Streaming)

Standalone, zero-bloat Rust STT worker (`halomesh-audio-tinyasr`) wrapping `TelegramMessenger/TinyASR` (`dkaraush/tinyasr`, v10) behind a private (`0600`) local Unix domain socket.

## Why This Design

- **Native streaming & sub-second responsiveness:** Streams audio in 40 ms frames into TinyASR's causal Zipformer2 / Zapformer encoder (320 ms chunk step) with built-in Silero VAD and neural end-of-turn (EOU) detection, emitting `partial`, `commit`, and `eou` events immediately.
- **Handles arbitrarily long speech and silence:** Live sessions stay O(1) in RAM across hours of continuous speech or silence. During pre-speech silence, after 5 s of unbroken VAD silence, and at the next clean sentence pause after 5 min of continuous speech (with a 20 min nonstop ceiling), the worker flushes and recycles the active TinyASR `Session` behind a per-pack Silero VAD hysteresis gate and 1.0 s (64 KiB) circular pre-roll ring while preserving exact timeline timestamps, and keeps `tinypar` off live sessions so committed history is never buffered in RAM. File uploads stream chunk-by-chunk through TinyASR's bounded sliding-window `Transcription`.
- **Zero GPU contention:** Each published INT4 language pack uses ~40-46 MB RAM and executes on CPU AVX-512 VNNI / AVX2 SIMD kernels without touching GPU VRAM or GPU memory bandwidth.
- **Clean MIT / GPL-3.0 boundary:** `TelegramMessenger/TinyASR` (runtime + model packs) is licensed under `GPL-3.0-or-later`. Running it as an isolated Unix-socket worker keeps `control-plane/` 100% MIT and crash-isolated with low local IPC latency (measured `PING`/`PONG` RTT: ~4.5-5.1 us median, 11.2-17.2 us p99 over 1,000 local frames).

## Quick Start

1. Download and verify models (pre-decompressed for instant startup):

```bash
python3 ops/download-tinyasr.py --out-dir /path/to/tinyasr-models --packs en-es-it-pt
```

2. Build (for Zen 5 / Strix Halo hosts, enable `target-cpu=znver5` for full compile-time AVX-512 VNNI):

```bash
RUSTFLAGS="-C target-cpu=znver5" cargo build --release --manifest-path audio/Cargo.toml
```

3. Start the private Unix-socket worker:

```bash
audio/target/release/halomesh-audio-tinyasr serve \
  --model-dir /path/to/tinyasr-models \
  --socket /run/halomesh/audio.sock \
  --default-lang en \
  --threads 4 \
  --beam 4
```

4. Point `halomesh-control-plane` at the socket:

```bash
export HALOMESH_AUDIO_SOCKET=/run/halomesh/audio.sock
```

## Control-Plane Endpoints

- **Real-time WebSocket streaming:** `GET /v1/audio/transcriptions/stream`
  - Auth: `Authorization: Bearer <api-key>` (verified before WebSocket upgrade).
  - Query params (all optional): `language=en|auto`, `format=pcm16le|f32le|wav`, `sample_rate=16000`, `channels=1`, `beam=1..8`, `low_cpu=false`, `prompt=...`
  - Send raw binary audio frames (e.g., 20–40 ms chunks of 16 kHz or 48 kHz PCM16 LE).
  - Send `{"type":"finish"}` (text frame) when finished.
  - Receive immediate JSON frames: `ready`, `partial`, `commit`, `eou`, `done`, or `error`.
- **OpenAI-compatible file transcription (JSON & SSE streaming):** `POST /v1/audio/transcriptions`
  - Multipart fields: `file` (WAV or raw PCM), optional `model`, `language`, `prompt`, `beam`, `response_format` (`json`, `text`, `verbose_json`), `stream` (`true` for incremental SSE `transcript.text.delta` + `transcript.text.done`).
  - Supports long uploads (`HALOMESH_AUDIO_MAX_BODY_BYTES`, default 256 MiB), bounded concurrent in-flight upload admission (`HALOMESH_AUDIO_MAX_INFLIGHT_BYTES`, default 512 MiB), and large transcripts (`HALOMESH_AUDIO_MAX_TEXT_BYTES`, default 16 MiB; batch returns HTTP 413 if exceeded, while SSE continues streaming all deltas and flags `truncated: true` on the summary `transcript.text.done` event).

## Release-Gate Verification

Run real-model end-to-end verification (WebSocket streaming, HTTP `verbose_json` with `tinylid` auto-detection, SSE streaming, Unix-socket RTT, and 600 s silence O(1) RSS soak) with `HALOMESH_REQUIRE_REAL_AUDIO=1` so missing fixtures fail closed:

```bash
HALOMESH_REQUIRE_REAL_AUDIO=1 \
HALOMESH_TEST_TINYASR_DIR=/path/to/tinyasr-models \
HALOMESH_TEST_TINYASR_WAV=/path/to/sample-16k.wav \
cargo test --manifest-path control-plane/Cargo.toml --test audio_streaming -- --nocapture
```

## License

This `audio/` worker links `dkaraush/tinyasr` and is distributed under `GPL-3.0-or-later`. Model packs downloaded from `TelegramMessenger/TinyASR` are also `GPL-3.0-or-later` (Silero VAD is MIT).
