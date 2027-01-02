#include "halomesh_audio.h"
#include "mel.hpp"
#include "validate.hpp"
#include "wav.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <sys/stat.h>
#include <utility>
#include <vector>

namespace {

constexpr const char *kDeviceDefault = "/dev/accel/accel0";
constexpr const char *kBackendDefault = "libhalomesh_audio_xdna2.so";
constexpr const char *kBackendSymbol = "hm_audio_xdna2_backend";

void set_err(char *err, size_t n, const std::string &msg) {
    if (!err || n == 0) return;
    size_t c = std::min(msg.size(), n - 1);
    std::memcpy(err, msg.data(), c);
    err[c] = '\0';
}

struct LoadedBackend {
    void *dl = nullptr;
    const hm_audio_npu_vtable_t *vt = nullptr;
};

hm_audio_status_t load_backend(const char *device_path, const char *backend_lib,
                               LoadedBackend &out, std::string &err) {
    std::string dev = (device_path && *device_path) ? device_path : kDeviceDefault;
    struct stat st {};
    if (::stat(dev.c_str(), &st) != 0) {
        err = "XDNA 2 NPU unavailable: " + dev + " not found; refusing CPU/GPU fallback";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    if (!S_ISCHR(st.st_mode)) {
        err = "XDNA 2 NPU device " + dev + " is not a character device; refusing CPU/GPU fallback";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    const char *lib = backend_lib;
    if (!lib || !*lib) lib = std::getenv("HALOMESH_AUDIO_NPU_BACKEND");
    std::string path = (lib && *lib) ? lib : kBackendDefault;
    void *dl = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
        const char *de = ::dlerror();
        err = "XDNA 2 NPU backend unavailable (" + path + "): " +
              (de ? de : "dlopen failed") + "; refusing CPU/GPU fallback";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    void *sym = ::dlsym(dl, kBackendSymbol);
    if (!sym) {
        ::dlclose(dl);
        err = "XDNA 2 NPU backend lacks symbol " + std::string(kBackendSymbol);
        return HM_AUDIO_ERR_BACKEND;
    }
    const auto *vt = static_cast<const hm_audio_npu_vtable_t *>(sym);
    if (vt->abi_version != HM_AUDIO_ABI_VERSION || !vt->load || !vt->unload || !vt->transcribe_features) {
        ::dlclose(dl);
        err = "XDNA 2 NPU backend ABI mismatch or incomplete vtable";
        return HM_AUDIO_ERR_BACKEND;
    }
    out.dl = dl;
    out.vt = vt;
    return HM_AUDIO_OK;
}

} // namespace

struct hm_audio_worker {
    std::string model_dir;
    hm::audio::MelConfig mel;
    std::shared_ptr<const hm::audio::MelPlan> plan;
    LoadedBackend backend;
    void *ctx = nullptr;
    std::mutex mu;
    std::atomic<size_t> refs{1};
    std::atomic<bool> closing{false};
};

struct hm_audio_stream {
    hm_audio_worker_t *worker = nullptr;
    hm_audio_text_cb cb = nullptr;
    void *user = nullptr;
    std::vector<float> buf; // active audio is buf[head..buf.size()); no per-push front erase
    size_t head = 0;
    std::string text;
    int chunks = 0;
    bool finished = false;
    std::string language;
    bool has_language = false;
    hm_audio_transcript_mode_t transcript_mode = HM_AUDIO_VERBATIM;
    size_t max_samples = 0;
    size_t target_samples = 0;
    size_t lookback_samples = 0;
    size_t min_mel_samples = 0;
    bool vad_enabled = false;
    size_t vad_frame_samples = 0;
    size_t silence_samples = 0;
    size_t min_speech_samples = 0;
    float rms_threshold = 0.0f;
    size_t vad_scanned = 0;
    size_t speech_samples = 0;
    size_t trailing_silence = 0;
    double trailing_min_rms = 0.0;
    size_t trailing_min_rms_pos = 0;
};

namespace {

void worker_release(hm_audio_worker_t *worker) {
    if (!worker) return;
    if (worker->refs.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        if (worker->backend.vt && worker->ctx) worker->backend.vt->unload(worker->ctx);
        if (worker->backend.dl) ::dlclose(worker->backend.dl);
        delete worker;
    }
}

hm_audio_status_t transcribe_chunk(hm_audio_worker_t *w, const float *pcm, size_t n,
                                   const hm_audio_options_t *opts, std::string &text,
                                   std::string &err) {
    hm::audio::MelResult mel;
    if (!hm::audio::compute_mel(*w->plan, pcm, n, mel, err)) return HM_AUDIO_ERR_INVALID;
    char buf[16384] = {0};
    char backend_err[512] = {0};
    hm_audio_status_t st = HM_AUDIO_ERR_BACKEND;
    {
        std::lock_guard<std::mutex> lk(w->mu);
        st = w->backend.vt->transcribe_features(
            w->ctx, mel.data.data(), mel.frames, mel.mask.data(), mel.bins,
            (opts && opts->language) ? opts->language : nullptr,
            opts ? int(opts->transcript_mode) : 0, buf, sizeof(buf),
            backend_err, sizeof(backend_err));
    }
    if (st != HM_AUDIO_OK) {
        backend_err[sizeof(backend_err) - 1] = '\0';
        if (backend_err[0] != '\0') {
            err = backend_err;
        } else if (err.empty()) {
            err = "XDNA 2 NPU transcribe failed";
        }
        return st;
    }
    buf[sizeof(buf) - 1] = '\0';
    text = buf;
    return HM_AUDIO_OK;
}

void append_text(std::string &dst, const std::string &piece) {
    if (piece.empty()) return;
    if (!dst.empty() && dst.back() != ' ' && piece.front() != ' ') dst.push_back(' ');
    dst += piece;
}

void write_text(const std::string &text, char *out_text, size_t out_text_len, size_t *used,
                std::string &err, bool &ok) {
    ok = true;
    if (used) *used = text.size();
    if (!out_text || out_text_len == 0) { ok = false; err = "output text buffer required"; return; }
    if (text.size() + 1 > out_text_len) {
        ok = false;
        err = "output text buffer too small (need " + std::to_string(text.size() + 1) + " bytes)";
        return;
    }
    std::memcpy(out_text, text.data(), text.size());
    out_text[text.size()] = '\0';
}

double frame_rms(const float *pcm, size_t n) {
    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double v = pcm[i];
        acc += v * v;
    }
    return std::sqrt(acc / double(n));
}

void reset_vad(hm_audio_stream_t *s) {
    s->vad_scanned = 0;
    s->speech_samples = 0;
    s->trailing_silence = 0;
    s->trailing_min_rms = 0.0;
    s->trailing_min_rms_pos = 0;
}

// Drop consumed front samples in one amortized O(active) move instead of an O(N) erase per push.
void compact_stream(hm_audio_stream_t *s) {
    if (s->head == 0) return;
    if (s->head < 8192 || s->head * 2 < s->buf.size()) return;
    const size_t remaining = s->buf.size() - s->head;
    if (remaining > 0)
        std::memmove(s->buf.data(), s->buf.data() + s->head, remaining * sizeof(float));
    s->buf.resize(remaining);
    s->head = 0;
}

hm_audio_status_t emit_stream_chunk(hm_audio_stream_t *s, size_t len, std::string &err) {
    if (len == 0) return HM_AUDIO_OK;
    hm_audio_options_t opts{s->has_language ? s->language.c_str() : nullptr, s->transcript_mode};
    std::string piece, e;
    hm_audio_status_t st =
        transcribe_chunk(s->worker, s->buf.data() + s->head, len, &opts, piece, e);
    if (st != HM_AUDIO_OK) { err = e; return st; }
    append_text(s->text, piece);
    if (s->cb) s->cb(s->user, piece.c_str(), s->chunks);
    ++s->chunks;
    return HM_AUDIO_OK;
}

hm_audio_status_t stream_begin_impl(hm_audio_worker_t *worker,
                                    const hm_audio_stream_options_t *opts, bool legacy,
                                    hm_audio_text_cb cb, void *user, hm_audio_stream_t **out,
                                    char *err, size_t err_len) {
    if (!worker || !out) {
        set_err(err, err_len, legacy ? "invalid stream_begin arguments"
                                     : "invalid stream_begin_ex arguments");
        return HM_AUDIO_ERR_INVALID;
    }
    *out = nullptr;
    {
        std::lock_guard<std::mutex> lk(worker->mu);
        if (worker->closing.load(std::memory_order_acquire) || !worker->backend.vt ||
            !worker->ctx || !worker->plan) {
            set_err(err, err_len,
                    worker->closing.load(std::memory_order_acquire)
                        ? "audio worker is closing"
                        : (legacy ? "invalid stream_begin arguments"
                                  : "invalid stream_begin_ex arguments"));
            return HM_AUDIO_ERR_INVALID;
        }
        worker->refs.fetch_add(1, std::memory_order_relaxed);
    }
    struct WorkerRefGuard {
        hm_audio_worker_t *w;
        ~WorkerRefGuard() { worker_release(w); }
    } worker_ref{worker};

    const hm::audio::MelConfig &cfg = worker->mel;
    const double sr = double(cfg.sampling_rate);
    const size_t max_samples =
        std::max<size_t>(1, size_t(std::llround(cfg.max_audio_clip_s * sr)));
    int target_ms = HM_AUDIO_STREAM_DEFAULT_TARGET_CHUNK_MS;
    int silence_ms = HM_AUDIO_STREAM_DEFAULT_SILENCE_MS;
    int min_speech_ms = HM_AUDIO_STREAM_DEFAULT_MIN_SPEECH_MS;
    float rms_threshold = HM_AUDIO_STREAM_DEFAULT_SILENCE_RMS;
    bool vad_enabled = true;
    bool has_language = false;
    std::string language;
    hm_audio_transcript_mode_t transcript_mode = HM_AUDIO_VERBATIM;
    if (legacy) {
        target_ms = int(std::llround(cfg.max_audio_clip_s * 1000.0));
        vad_enabled = false;
    } else if (opts) {
        if (opts->target_chunk_ms < 0) {
            set_err(err, err_len, "target_chunk_ms must be 0 (default) or 1500..35000");
            return HM_AUDIO_ERR_INVALID;
        }
        if (opts->target_chunk_ms > 0) {
            if (opts->target_chunk_ms < 1500 || opts->target_chunk_ms > 35000) {
                set_err(err, err_len, "target_chunk_ms must be 0 (default) or 1500..35000");
                return HM_AUDIO_ERR_INVALID;
            }
            target_ms = opts->target_chunk_ms;
        }
        if (double(target_ms) > cfg.max_audio_clip_s * 1000.0 + 1e-9) {
            set_err(err, err_len, "target_chunk_ms exceeds max_audio_clip_s");
            return HM_AUDIO_ERR_INVALID;
        }
        if (opts->min_speech_ms < 0) {
            set_err(err, err_len, "min_speech_ms must be 0 (default) or 50..target_chunk_ms");
            return HM_AUDIO_ERR_INVALID;
        }
        if (opts->min_speech_ms > 0) {
            if (opts->min_speech_ms < 50 || opts->min_speech_ms > target_ms) {
                set_err(err, err_len, "min_speech_ms must be 0 (default) or 50..target_chunk_ms");
                return HM_AUDIO_ERR_INVALID;
            }
            min_speech_ms = opts->min_speech_ms;
        }
        if (!std::isfinite(opts->silence_rms_threshold) || opts->silence_rms_threshold < 0.0f ||
            opts->silence_rms_threshold > 1.0f) {
            set_err(err, err_len, "silence_rms_threshold must be 0 (default) or in (0, 1]");
            return HM_AUDIO_ERR_INVALID;
        }
        if (opts->silence_rms_threshold > 0.0f) rms_threshold = opts->silence_rms_threshold;
        if (opts->silence_ms < 0) {
            vad_enabled = false;
        } else if (opts->silence_ms > 0) {
            if (opts->silence_ms < 50 || opts->silence_ms > target_ms) {
                set_err(err, err_len, "silence_ms must be < 0 (off), 0 (default), or 50..target_chunk_ms");
                return HM_AUDIO_ERR_INVALID;
            }
            silence_ms = opts->silence_ms;
        }
        if (opts->options) {
            if (opts->options->transcript_mode != HM_AUDIO_VERBATIM &&
                opts->options->transcript_mode != HM_AUDIO_CLEAN) {
                set_err(err, err_len, "invalid transcript_mode");
                return HM_AUDIO_ERR_INVALID;
            }
            transcript_mode = opts->options->transcript_mode;
            if (opts->options->language) {
                if (std::strlen(opts->options->language) > 32) {
                    set_err(err, err_len, "language code too long");
                    return HM_AUDIO_ERR_INVALID;
                }
                if (opts->options->language[0] != '\0') {
                    language = opts->options->language;
                    has_language = true;
                }
            }
        }
    }
    // Auto-LID (< 3 s suffers a +2.29 pp WER cliff on Cohere Transcribe 2.0 Nano):
    // when no explicit target_chunk_ms and no explicit language are given, lift
    // the default cap to 5000 ms so the 20% quiet-point lookback still emits >= 4 s.
    if (!legacy && (!opts || opts->target_chunk_ms == 0) && !has_language) {
        const int clip_ms = int(std::llround(cfg.max_audio_clip_s * 1000.0));
        target_ms = std::min(HM_AUDIO_STREAM_DEFAULT_AUTO_LID_TARGET_CHUNK_MS,
                             std::max(target_ms, clip_ms));
    }
    const size_t target_samples =
        legacy ? max_samples
               : std::min(max_samples,
                          std::max<size_t>(1, size_t(std::llround(double(target_ms) * sr / 1000.0))));
    const int minwin = std::max(1, cfg.min_energy_window_samples);
    const size_t overlap =
        std::max<size_t>(1, size_t(std::llround(cfg.overlap_chunk_second * sr)));
    size_t lookback = overlap;
    if (target_samples < max_samples) {
        const size_t scaled = std::max<size_t>(size_t(minwin), target_samples / 5);
        lookback = std::min(overlap, scaled);
    }
    lookback = std::min(lookback, target_samples);

    auto *s = new (std::nothrow) hm_audio_stream_t();
    if (!s) { set_err(err, err_len, "out of memory"); return HM_AUDIO_ERR_INVALID; }
    s->worker = worker;
    s->cb = cb;
    s->user = user;
    s->language = std::move(language);
    s->has_language = has_language;
    s->transcript_mode = transcript_mode;
    s->max_samples = max_samples;
    s->target_samples = target_samples;
    s->lookback_samples = std::max<size_t>(1, lookback);
    s->min_mel_samples = size_t(std::max(1, cfg.hop_length)) * 2;
    s->vad_enabled = vad_enabled;
    if (vad_enabled) {
        s->vad_frame_samples = std::max<size_t>(1, size_t(cfg.sampling_rate / 100)); // 10 ms
        s->silence_samples =
            std::max<size_t>(1, size_t(std::llround(double(silence_ms) * sr / 1000.0)));
        s->min_speech_samples =
            std::max<size_t>(1, size_t(std::llround(double(min_speech_ms) * sr / 1000.0)));
        s->rms_threshold = rms_threshold;
        reset_vad(s);
    }
    s->buf.reserve(std::min(max_samples, target_samples + size_t(cfg.sampling_rate)));
    worker_ref.w = nullptr;
    *out = s;
    if (err && err_len) err[0] = '\0';
    return HM_AUDIO_OK;
}

} // namespace

extern "C" {

HM_AUDIO_API hm_audio_status_t hm_audio_probe_npu(const char *device_path,
                                                  const char *backend_lib,
                                                  char *err, size_t err_len) {
    LoadedBackend lb;
    std::string e;
    hm_audio_status_t st = load_backend(device_path, backend_lib, lb, e);
    if (st != HM_AUDIO_OK) set_err(err, err_len, e);
    if (lb.dl) ::dlclose(lb.dl);
    return st;
}

HM_AUDIO_API hm_audio_status_t hm_audio_validate_model(const char *model_dir,
                                                       hm_audio_model_info_t *info,
                                                       char *err, size_t err_len) {
    if (!model_dir || !*model_dir) {
        set_err(err, err_len, "model_dir required");
        return HM_AUDIO_ERR_INVALID;
    }
    std::string e;
    hm_audio_status_t st = hm::audio::validate_model(model_dir, info, e);
    if (st != HM_AUDIO_OK) set_err(err, err_len, e);
    return st;
}

HM_AUDIO_API hm_audio_status_t hm_audio_worker_open(const hm_audio_config_t *cfg,
                                                    hm_audio_worker_t **out,
                                                    char *err, size_t err_len) {
    if (!cfg || !cfg->model_dir || !*cfg->model_dir || !out) {
        set_err(err, err_len, "invalid worker_open arguments");
        return HM_AUDIO_ERR_INVALID;
    }
    *out = nullptr;
    LoadedBackend lb;
    std::string e;
    hm_audio_status_t st = load_backend(cfg->device_path, cfg->npu_backend_lib, lb, e);
    if (st != HM_AUDIO_OK) { set_err(err, err_len, e); return st; }

    hm_audio_model_info_t info{};
    st = hm::audio::validate_model(cfg->model_dir, &info, e);
    if (st != HM_AUDIO_OK) {
        ::dlclose(lb.dl);
        set_err(err, err_len, e);
        return st;
    }
    hm::audio::ModelConfig mc;
    if (!hm::audio::load_model_config(cfg->model_dir, mc, e)) {
        ::dlclose(lb.dl);
        set_err(err, err_len, e);
        return HM_AUDIO_ERR_MODEL;
    }
    auto *w = new (std::nothrow) hm_audio_worker_t();
    if (!w) { ::dlclose(lb.dl); set_err(err, err_len, "out of memory"); return HM_AUDIO_ERR_INVALID; }
    w->model_dir = cfg->model_dir;
    w->mel = mc.mel;
    w->plan = hm::audio::get_mel_plan(mc.mel);
    if (!w->plan || !w->plan->valid) {
        ::dlclose(lb.dl);
        delete w;
        set_err(err, err_len, "unsupported mel config");
        return HM_AUDIO_ERR_MODEL;
    }
    w->backend = lb;
    if (lb.vt->load(cfg->model_dir, &w->ctx, err, err_len) != HM_AUDIO_OK) {
        ::dlclose(lb.dl);
        delete w;
        if (err && err_len && !*err) set_err(err, err_len, "NPU backend load failed");
        return HM_AUDIO_ERR_BACKEND;
    }
    *out = w;
    return HM_AUDIO_OK;
}

HM_AUDIO_API void hm_audio_worker_close(hm_audio_worker_t *worker) {
    if (!worker) return;
    if (worker->closing.exchange(true, std::memory_order_acq_rel)) return;
    worker_release(worker);
}

HM_AUDIO_API hm_audio_status_t hm_audio_transcribe_pcm(hm_audio_worker_t *worker,
                                                       const float *pcm, size_t n_samples,
                                                       const hm_audio_options_t *opts,
                                                       char *out_text, size_t out_text_len,
                                                       size_t *out_text_used,
                                                       char *err, size_t err_len) {
    if (!worker || !worker->backend.vt || !worker->ctx || !pcm || n_samples == 0) {
        set_err(err, err_len, "invalid transcribe_pcm arguments");
        return HM_AUDIO_ERR_INVALID;
    }
    if (worker->closing.load(std::memory_order_acquire)) {
        set_err(err, err_len, "audio worker is closing");
        return HM_AUDIO_ERR_INVALID;
    }
    if (opts && opts->transcript_mode != HM_AUDIO_VERBATIM && opts->transcript_mode != HM_AUDIO_CLEAN) {
        set_err(err, err_len, "invalid transcript_mode");
        return HM_AUDIO_ERR_INVALID;
    }
    std::string combined, e;
    std::vector<hm::audio::PcmChunk> chunks =
        hm::audio::split_pcm_chunks(pcm, n_samples, worker->mel);
    for (const auto &c : chunks) {
        std::string piece;
        hm_audio_status_t st = transcribe_chunk(worker, pcm + c.begin, c.end - c.begin, opts, piece, e);
        if (st != HM_AUDIO_OK) { set_err(err, err_len, e); return st; }
        append_text(combined, piece);
    }
    bool ok = false;
    write_text(combined, out_text, out_text_len, out_text_used, e, ok);
    if (!ok) { set_err(err, err_len, e); return HM_AUDIO_ERR_INVALID; }
    if (err && err_len) err[0] = '\0';
    return HM_AUDIO_OK;
}

HM_AUDIO_API hm_audio_status_t hm_audio_transcribe_wav(hm_audio_worker_t *worker,
                                                       const char *wav_path,
                                                       const hm_audio_options_t *opts,
                                                       char *out_text, size_t out_text_len,
                                                       size_t *out_text_used,
                                                       char *err, size_t err_len) {
    if (!worker || !wav_path || !*wav_path) {
        set_err(err, err_len, "invalid transcribe_wav arguments");
        return HM_AUDIO_ERR_INVALID;
    }
    hm::audio::WavData wav;
    std::string e;
    if (!hm::audio::read_wav(wav_path, wav, e)) {
        set_err(err, err_len, e);
        return HM_AUDIO_ERR_INVALID;
    }
    return hm_audio_transcribe_pcm(worker, wav.pcm.data(), wav.pcm.size(), opts, out_text,
                                   out_text_len, out_text_used, err, err_len);
}

HM_AUDIO_API hm_audio_status_t hm_audio_stream_begin(hm_audio_worker_t *worker,
                                                     hm_audio_text_cb cb, void *user,
                                                     hm_audio_stream_t **out,
                                                     char *err, size_t err_len) {
    return stream_begin_impl(worker, nullptr, true, cb, user, out, err, err_len);
}

HM_AUDIO_API hm_audio_status_t hm_audio_stream_begin_ex(hm_audio_worker_t *worker,
                                                        const hm_audio_stream_options_t *opts,
                                                        hm_audio_text_cb cb, void *user,
                                                        hm_audio_stream_t **out,
                                                        char *err, size_t err_len) {
    return stream_begin_impl(worker, opts, false, cb, user, out, err, err_len);
}

HM_AUDIO_API hm_audio_status_t hm_audio_stream_push(hm_audio_stream_t *stream,
                                                    const float *pcm, size_t n_samples,
                                                    char *err, size_t err_len) {
    if (!stream || stream->finished || !pcm || n_samples == 0) {
        set_err(err, err_len, "invalid stream_push arguments");
        return HM_AUDIO_ERR_INVALID;
    }
    hm_audio_worker_t *w = stream->worker;
    if (n_samples > stream->max_samples * 2) {
        set_err(err, err_len, "stream_push chunk exceeds 70 s cap");
        return HM_AUDIO_ERR_INVALID;
    }
    stream->buf.insert(stream->buf.end(), pcm, pcm + n_samples);
    std::string e;
    for (;;) {
        const size_t active_n = stream->buf.size() - stream->head;
        if (active_n == 0) break;
        const float *active = stream->buf.data() + stream->head;
        if (stream->vad_enabled) {
            bool emitted = false;
            const size_t cap = stream->target_samples;
            while (stream->vad_scanned + stream->vad_frame_samples <= active_n &&
                   stream->vad_scanned + stream->vad_frame_samples <= cap) {
                const size_t frame_start = stream->vad_scanned;
                const double rms = frame_rms(active + frame_start, stream->vad_frame_samples);
                stream->vad_scanned += stream->vad_frame_samples;
                if (rms < double(stream->rms_threshold)) {
                    if (stream->trailing_silence == 0 || rms < stream->trailing_min_rms) {
                        stream->trailing_min_rms = rms;
                        stream->trailing_min_rms_pos = frame_start;
                    }
                    stream->trailing_silence += stream->vad_frame_samples;
                } else {
                    stream->speech_samples += stream->vad_frame_samples;
                    stream->trailing_silence = 0;
                    stream->trailing_min_rms = 0.0;
                    stream->trailing_min_rms_pos = 0;
                }
                if (stream->speech_samples >= stream->min_speech_samples &&
                    stream->trailing_silence >= stream->silence_samples) {
                    size_t cut = stream->trailing_min_rms_pos;
                    if (cut == 0 || cut > active_n) cut = std::min(active_n, stream->vad_scanned);
                    hm_audio_status_t st = emit_stream_chunk(stream, cut, e);
                    if (st != HM_AUDIO_OK) { set_err(err, err_len, e); return st; }
                    // Emit through the quietest pause frame; drop the rest of the confirmed pause.
                    stream->head += stream->vad_scanned;
                    reset_vad(stream);
                    compact_stream(stream);
                    emitted = true;
                    break;
                }
            }
            if (emitted) continue;
        }
        // Hard chunk cap (target_samples <= max_samples is enforced at begin).
        if (active_n > stream->target_samples) {
            size_t split = hm::audio::pick_quiet_split(active, active_n, stream->target_samples,
                                                       stream->lookback_samples,
                                                       w->mel.min_energy_window_samples);
            split = std::max<size_t>(1, std::min(split, active_n));
            hm_audio_status_t st = emit_stream_chunk(stream, split, e);
            if (st != HM_AUDIO_OK) { set_err(err, err_len, e); return st; }
            stream->head += split;
            reset_vad(stream);
            compact_stream(stream);
            continue;
        }
        break;
    }
    if (err && err_len) err[0] = '\0';
    return HM_AUDIO_OK;
}

HM_AUDIO_API hm_audio_status_t hm_audio_stream_flush(hm_audio_stream_t *stream,
                                                     char *err, size_t err_len) {
    if (!stream || stream->finished) {
        set_err(err, err_len, "invalid stream_flush arguments");
        return HM_AUDIO_ERR_INVALID;
    }
    const size_t active_n = stream->buf.size() - stream->head;
    if (active_n == 0) {
        if (err && err_len) err[0] = '\0';
        return HM_AUDIO_OK;
    }
    std::string e;
    if (active_n < stream->min_mel_samples) {
        if (stream->vad_enabled) {
            stream->buf.clear();
            stream->head = 0;
            reset_vad(stream);
            if (err && err_len) err[0] = '\0';
            return HM_AUDIO_OK;
        }
        set_err(err, err_len, "buffered audio too short to transcribe");
        return HM_AUDIO_ERR_INVALID;
    }
    hm_audio_status_t st = emit_stream_chunk(stream, active_n, e);
    if (st != HM_AUDIO_OK) { set_err(err, err_len, e); return st; }
    stream->head += active_n;
    reset_vad(stream);
    compact_stream(stream);
    if (err && err_len) err[0] = '\0';
    return HM_AUDIO_OK;
}

HM_AUDIO_API hm_audio_status_t hm_audio_stream_finish(hm_audio_stream_t *stream,
                                                      char *out_text, size_t out_text_len,
                                                      size_t *out_text_used,
                                                      char *err, size_t err_len) {
    if (!stream || stream->finished) {
        set_err(err, err_len, "invalid stream_finish arguments");
        return HM_AUDIO_ERR_INVALID;
    }
    stream->finished = true;
    const size_t active_n = stream->buf.size() - stream->head;
    if (active_n > 0) {
        bool skip = false;
        if (stream->vad_enabled) {
            // Residual with no detected speech (or below one mel frame pair) is silence.
            if (stream->speech_samples == 0 || active_n < stream->min_mel_samples) skip = true;
        }
        if (!skip) {
            std::string e;
            hm_audio_status_t st = emit_stream_chunk(stream, active_n, e);
            if (st != HM_AUDIO_OK) { set_err(err, err_len, e); return st; }
        }
        stream->buf.clear();
        stream->head = 0;
        reset_vad(stream);
    }
    bool ok = false;
    std::string e;
    write_text(stream->text, out_text, out_text_len, out_text_used, e, ok);
    if (!ok) { set_err(err, err_len, e); return HM_AUDIO_ERR_INVALID; }
    if (err && err_len) err[0] = '\0';
    return HM_AUDIO_OK;
}

HM_AUDIO_API void hm_audio_stream_free(hm_audio_stream_t *stream) {
    if (!stream) return;
    hm_audio_worker_t *worker = stream->worker;
    delete stream;
    worker_release(worker);
}

HM_AUDIO_API hm_audio_status_t hm_tts_synthesize(const hm_tts_vtable_t *vtable,
                                                 const char *text, const char *language,
                                                 float *out_pcm, size_t out_sample_cap,
                                                 size_t *out_samples, char *err, size_t err_len) {
    if (!vtable) {
        set_err(err, err_len, "no TTS model is selected or deployed; supply an hm_tts_vtable_t");
        return HM_AUDIO_ERR_UNSUPPORTED;
    }
    if (vtable->abi_version != HM_AUDIO_ABI_VERSION || !vtable->synthesize) {
        set_err(err, err_len, "invalid TTS vtable");
        return HM_AUDIO_ERR_INVALID;
    }
    if (!text || !*text || !out_pcm || !out_samples) {
        set_err(err, err_len, "invalid TTS arguments");
        return HM_AUDIO_ERR_INVALID;
    }
    return vtable->synthesize(vtable->ctx, text, language, out_pcm, out_sample_cap, out_samples,
                              err, err_len);
}

} // extern "C"
