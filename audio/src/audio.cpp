#include "halomesh_audio.h"
#include "mel.hpp"
#include "validate.hpp"
#include "wav.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <new>
#include <string>
#include <sys/stat.h>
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
    LoadedBackend backend;
    void *ctx = nullptr;
};

struct hm_audio_stream {
    hm_audio_worker_t *worker = nullptr;
    hm_audio_text_cb cb = nullptr;
    void *user = nullptr;
    std::vector<float> buf;
    std::string text;
    int chunks = 0;
    bool finished = false;
};

namespace {

hm_audio_status_t transcribe_chunk(hm_audio_worker_t *w, const float *pcm, size_t n,
                                   const hm_audio_options_t *opts, std::string &text,
                                   std::string &err) {
    hm::audio::MelResult mel;
    if (!hm::audio::compute_mel(pcm, n, w->mel, mel, err)) return HM_AUDIO_ERR_INVALID;
    char buf[16384] = {0};
    hm_audio_status_t st = w->backend.vt->transcribe_features(
        w->ctx, mel.data.data(), mel.frames, mel.mask.data(), mel.bins,
        (opts && opts->language) ? opts->language : nullptr,
        opts ? int(opts->transcript_mode) : 0, buf, sizeof(buf), nullptr, 0);
    if (st != HM_AUDIO_OK) {
        if (!err.empty()) return st;
        err = "XDNA 2 NPU transcribe failed";
        return st;
    }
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
    if (worker->backend.vt && worker->ctx) worker->backend.vt->unload(worker->ctx);
    if (worker->backend.dl) ::dlclose(worker->backend.dl);
    delete worker;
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
    if (!worker || !worker->backend.vt || !worker->ctx || !out) {
        set_err(err, err_len, "invalid stream_begin arguments");
        return HM_AUDIO_ERR_INVALID;
    }
    *out = nullptr;
    auto *s = new (std::nothrow) hm_audio_stream_t();
    if (!s) { set_err(err, err_len, "out of memory"); return HM_AUDIO_ERR_INVALID; }
    s->worker = worker;
    s->cb = cb;
    s->user = user;
    size_t chunk_samples = size_t(worker->mel.max_audio_clip_s * worker->mel.sampling_rate);
    s->buf.reserve(chunk_samples);
    *out = s;
    return HM_AUDIO_OK;
}

HM_AUDIO_API hm_audio_status_t hm_audio_stream_push(hm_audio_stream_t *stream,
                                                    const float *pcm, size_t n_samples,
                                                    char *err, size_t err_len) {
    if (!stream || stream->finished || !pcm || n_samples == 0) {
        set_err(err, err_len, "invalid stream_push arguments");
        return HM_AUDIO_ERR_INVALID;
    }
    hm_audio_worker_t *w = stream->worker;
    const size_t chunk_samples = size_t(w->mel.max_audio_clip_s * w->mel.sampling_rate);
    if (n_samples > chunk_samples * 2) {
        set_err(err, err_len, "stream_push chunk exceeds 70 s cap");
        return HM_AUDIO_ERR_INVALID;
    }
    stream->buf.insert(stream->buf.end(), pcm, pcm + n_samples);
    std::string e;
    // Retain at least 1 sample of lookahead before cutting at chunk_samples so packet
    // boundaries at exactly 35.0 s cannot alter quiet-point segmentation.
    while (stream->buf.size() > chunk_samples) {
        auto chunks = hm::audio::split_pcm_chunks(stream->buf.data(), stream->buf.size(), w->mel);
        if (chunks.empty()) break;
        size_t end = chunks[0].end;
        std::string piece;
        hm_audio_options_t opts{nullptr, HM_AUDIO_VERBATIM};
        hm_audio_status_t st = transcribe_chunk(w, stream->buf.data(), end, &opts, piece, e);
        if (st != HM_AUDIO_OK) { set_err(err, err_len, e); return st; }
        append_text(stream->text, piece);
        if (stream->cb) stream->cb(stream->user, piece.c_str(), stream->chunks);
        ++stream->chunks;
        stream->buf.erase(stream->buf.begin(), stream->buf.begin() + std::ptrdiff_t(end));
    }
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
    if (!stream->buf.empty()) {
        std::string piece, e;
        hm_audio_options_t opts{nullptr, HM_AUDIO_VERBATIM};
        hm_audio_status_t st = transcribe_chunk(stream->worker, stream->buf.data(),
                                                stream->buf.size(), &opts, piece, e);
        if (st != HM_AUDIO_OK) { set_err(err, err_len, e); return st; }
        append_text(stream->text, piece);
        if (stream->cb) stream->cb(stream->user, piece.c_str(), stream->chunks);
        ++stream->chunks;
        stream->buf.clear();
    }
    bool ok = false;
    std::string e;
    write_text(stream->text, out_text, out_text_len, out_text_used, e, ok);
    if (!ok) { set_err(err, err_len, e); return HM_AUDIO_ERR_INVALID; }
    return HM_AUDIO_OK;
}

HM_AUDIO_API void hm_audio_stream_free(hm_audio_stream_t *stream) { delete stream; }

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
