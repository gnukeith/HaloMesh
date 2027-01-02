/* HaloMesh audio plane: Cohere Transcribe 2.0 Nano on the XDNA 2 NPU.
 *
 * Hardware contract: audio runs only on /dev/accel/accel0 through the XDNA 2
 * backend plug-in. Missing NPU/device/backend fails fast; weights on disk stay
 * 100% untouched BF16; there is no CPU or GPU fallback.
 */
#ifndef HALOMESH_AUDIO_H
#define HALOMESH_AUDIO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define HM_AUDIO_API
#else
#define HM_AUDIO_API __attribute__((visibility("default")))
#endif

#define HM_AUDIO_SAMPLE_RATE 16000
#define HM_AUDIO_MEL_BINS 128
#define HM_AUDIO_ABI_VERSION 1u

typedef enum {
    HM_AUDIO_OK = 0,
    HM_AUDIO_ERR_INVALID = -1,
    HM_AUDIO_ERR_NPU_UNAVAILABLE = -2,
    HM_AUDIO_ERR_BACKEND = -3,
    HM_AUDIO_ERR_MODEL = -4,
    HM_AUDIO_ERR_IO = -5,
    HM_AUDIO_ERR_WEIGHTS = -6,
    HM_AUDIO_ERR_UNSUPPORTED = -7
} hm_audio_status_t;

typedef enum {
    HM_AUDIO_VERBATIM = 0,
    HM_AUDIO_CLEAN = 1
} hm_audio_transcript_mode_t;

typedef struct {
    const char *model_dir;       /* CohereLabs/cohere-transcribe-2.0-nano directory */
    const char *npu_backend_lib; /* optional XDNA 2 plug-in .so; env HALOMESH_AUDIO_NPU_BACKEND */
    const char *device_path;     /* optional; defaults to /dev/accel/accel0 */
} hm_audio_config_t;

typedef struct {
    const char *language; /* two-letter code or NULL for auto-detect */
    hm_audio_transcript_mode_t transcript_mode;
} hm_audio_options_t;

typedef struct {
    size_t total_tensors;
    size_t bf16_tensors;
    size_t i64_counters;
    uint64_t file_size;
    int sample_rate;
    int mel_bins;
    int encoder_layers;
    int decoder_layers;
    double max_audio_clip_s;
} hm_audio_model_info_t;

typedef struct hm_audio_worker hm_audio_worker_t;
typedef struct hm_audio_stream hm_audio_stream_t;

/* XDNA 2 STT backend plug-in contract. The plug-in owns the NPU context. */
typedef struct {
    uint32_t abi_version; /* must equal HM_AUDIO_ABI_VERSION */
    hm_audio_status_t (*load)(const char *model_dir, void **ctx, char *err, size_t err_len);
    void (*unload)(void *ctx);
    /* log_mel is [valid_frames, 128], normalized by the host frontend;
     * mask marks valid frames. Returns UTF-8 transcript in out_text. */
    hm_audio_status_t (*transcribe_features)(void *ctx, const float *log_mel, int frames,
                                             const uint8_t *frame_mask, int num_mels,
                                             const char *language, int transcript_mode,
                                             char *out_text, size_t out_text_cap,
                                             char *err, size_t err_len);
} hm_audio_npu_vtable_t;

/* Future TTS model plug-in hook (no TTS model is selected or deployed). */
typedef struct {
    uint32_t abi_version; /* must equal HM_AUDIO_ABI_VERSION */
    void *ctx;
    hm_audio_status_t (*synthesize)(void *ctx, const char *text, const char *language,
                                    float *out_pcm, size_t out_sample_cap,
                                    size_t *out_samples, char *err, size_t err_len);
} hm_tts_vtable_t;

typedef void (*hm_audio_text_cb)(void *user, const char *text, int chunk_index);

/* Probe /dev/accel/accel0 and the XDNA 2 backend without opening the model. */
HM_AUDIO_API hm_audio_status_t hm_audio_probe_npu(const char *device_path,
                                                  const char *backend_lib,
                                                  char *err, size_t err_len);

/* Read-only validation of config, processor and the untouched BF16 safetensors. */
HM_AUDIO_API hm_audio_status_t hm_audio_validate_model(const char *model_dir,
                                                       hm_audio_model_info_t *info,
                                                       char *err, size_t err_len);

/* Opens the NPU worker. Fails fast if the NPU device or backend is absent. */
HM_AUDIO_API hm_audio_status_t hm_audio_worker_open(const hm_audio_config_t *cfg,
                                                    hm_audio_worker_t **out,
                                                    char *err, size_t err_len);
HM_AUDIO_API void hm_audio_worker_close(hm_audio_worker_t *worker);

/* One-shot transcription: WAV (16 kHz mono PCM16/float32) or raw float PCM. */
HM_AUDIO_API hm_audio_status_t hm_audio_transcribe_wav(hm_audio_worker_t *worker,
                                                       const char *wav_path,
                                                       const hm_audio_options_t *opts,
                                                       char *out_text, size_t out_text_len,
                                                       size_t *out_text_used,
                                                       char *err, size_t err_len);
HM_AUDIO_API hm_audio_status_t hm_audio_transcribe_pcm(hm_audio_worker_t *worker,
                                                       const float *pcm, size_t n_samples,
                                                       const hm_audio_options_t *opts,
                                                       char *out_text, size_t out_text_len,
                                                       size_t *out_text_used,
                                                       char *err, size_t err_len);

/* Low-latency streaming: push 16 kHz mono PCM, chunks emit at quiet points <=35 s. */
HM_AUDIO_API hm_audio_status_t hm_audio_stream_begin(hm_audio_worker_t *worker,
                                                     hm_audio_text_cb cb, void *user,
                                                     hm_audio_stream_t **out,
                                                     char *err, size_t err_len);
HM_AUDIO_API hm_audio_status_t hm_audio_stream_push(hm_audio_stream_t *stream,
                                                    const float *pcm, size_t n_samples,
                                                    char *err, size_t err_len);
HM_AUDIO_API hm_audio_status_t hm_audio_stream_finish(hm_audio_stream_t *stream,
                                                      char *out_text, size_t out_text_len,
                                                      size_t *out_text_used,
                                                      char *err, size_t err_len);
HM_AUDIO_API void hm_audio_stream_free(hm_audio_stream_t *stream);

/* Low-latency streaming options (additive; legacy hm_audio_stream_begin stays 35 s / no VAD).
 * All-zero fields select the low-latency defaults when passed to hm_audio_stream_begin_ex.
 */
#define HM_AUDIO_STREAM_DEFAULT_TARGET_CHUNK_MS 3000
#define HM_AUDIO_STREAM_DEFAULT_AUTO_LID_TARGET_CHUNK_MS 5000
#define HM_AUDIO_STREAM_DEFAULT_SILENCE_MS 350
#define HM_AUDIO_STREAM_DEFAULT_MIN_SPEECH_MS 400
#define HM_AUDIO_STREAM_DEFAULT_SILENCE_RMS 0.01f

typedef struct {
    /* Hard chunk cap after the quietest quiet-point split; 0 = default
     * (5000 ms for auto language detection so quiet-point lookback stays >= 3 s;
     * 3000 ms when an explicit language is set).
     * Valid range: 1500..35000 ms and <= max_audio_clip_s from processor_config.json. */
    int target_chunk_ms;
    /* Trailing silence that ends an utterance once min_speech_ms of speech was seen.
     * 0 = default 350 ms; < 0 disables VAD endpointing; >= 50 ms and <= target_chunk_ms. */
    int silence_ms;
    /* Per-10 ms frame RMS below this is silence; 0 = default 0.01; valid (0, 1]. */
    float silence_rms_threshold;
    /* Minimum speech before a silence pause can end a chunk; 0 = default 400 ms.
     * Valid range: 50..target_chunk_ms ms. */
    int min_speech_ms;
    /* Optional language / verbatim-clean option forwarded to the NPU backend. */
    const hm_audio_options_t *options;
} hm_audio_stream_options_t;

/* Low-latency streaming with VAD endpointing and a configurable chunk cap. */
HM_AUDIO_API hm_audio_status_t hm_audio_stream_begin_ex(hm_audio_worker_t *worker,
                                                        const hm_audio_stream_options_t *opts,
                                                        hm_audio_text_cb cb, void *user,
                                                        hm_audio_stream_t **out,
                                                        char *err, size_t err_len);
/* Force-emit currently buffered audio as a chunk without closing the stream. */
HM_AUDIO_API hm_audio_status_t hm_audio_stream_flush(hm_audio_stream_t *stream,
                                                     char *err, size_t err_len);

/* Future TTS hook: returns HM_AUDIO_ERR_UNSUPPORTED until a vtable is supplied. */
HM_AUDIO_API hm_audio_status_t hm_tts_synthesize(const hm_tts_vtable_t *vtable,
                                                 const char *text, const char *language,
                                                 float *out_pcm, size_t out_sample_cap,
                                                 size_t *out_samples, char *err, size_t err_len);

#ifdef __cplusplus
}
#endif

#endif /* HALOMESH_AUDIO_H */
