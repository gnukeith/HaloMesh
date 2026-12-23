# HaloMesh Audio Plane (XDNA 2 NPU)

Host-side C ABI for `CohereLabs/cohere-transcribe-2.0-nano` on the XDNA 2 NPU, kept separate from `kernels/` and `armor/`. Header: `include/halomesh_audio.h`.

## Hardware contract

- The worker checks `/dev/accel/accel0` and the XDNA 2 backend plug-in at open time. Missing device or backend returns `HM_AUDIO_ERR_NPU_UNAVAILABLE` with a diagnostic. There is no CPU or GPU fallback.
- The backend plug-in (`hm_audio_npu_vtable_t`, symbol `hm_audio_xdna2_backend`) owns the NPU context and performs encoder, decoder, and alignment-head compute. The host performs WAV decode, chunk splitting, the 16 kHz log-mel frontend, and text assembly.
- Model files are never modified or re-quantized. `hm_audio_validate_model` parses `config.json`, `processor_config.json`, and the safetensors header, and rejects any floating weight that is not BF16. The only non-BF16 tensors allowed are the 24 `I64` batch-norm step counters.
- No TTS model is selected or deployed. `hm_tts_synthesize` returns `HM_AUDIO_ERR_UNSUPPORTED` until a future `hm_tts_vtable_t` is supplied.

## Frontend

`compute_mel` matches the Cohere ASR feature extractor: 16 kHz mono, `n_fft=512`, `win_length=400`, `hop_length=160`, preemphasis `0.97`, symmetric Hann window centered in the FFT frame, Slaney mel filterbank (`128 x 257`), `log(mel + 2^-24)`, and per-mel-bin normalization over the valid frames (the trailing STFT frame is masked). The computed filterbank and window match the checkpoint's stored BF16 `preprocessor.featurizer.fb` and `preprocessor.featurizer.window` tensors. Dither uses a deterministic stream seeded by clip length; it is not bit-identical to PyTorch's RNG, and its amplitude is `1e-5` from the model config.

Long audio is split at the quietest 0.1 s window in the 30 to 35 s boundary window, matching the checkpoint `max_audio_clip_s=35` and `overlap_chunk_second=5` settings. Streaming buffers PCM and emits chunks through the same splitter.

## Build and test

```bash
cmake -B audio/build -S audio -DCMAKE_BUILD_TYPE=Release
cmake --build audio/build -j
ctest --test-dir audio/build --output-on-failure
HALOMESH_COHERE_MODEL=/path/to/CohereLabs/cohere-transcribe-2.0-nano ./audio/build/test_audio
```

The unit test checks WAV and PCM bounds handling, exact mel frontend math against an independent reference and the checkpoint filterbank/window tensors, real safetensors header validation, chunk splitting, the TTS hook, and fail-closed behavior when the NPU is absent.

```bash
./audio/build/halomesh_audio_cli validate /path/to/CohereLabs/cohere-transcribe-2.0-nano
./audio/build/halomesh_audio_cli probe
```
