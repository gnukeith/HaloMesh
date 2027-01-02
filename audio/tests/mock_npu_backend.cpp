// Test-only XDNA 2 plug-in: exercises the real worker/stream paths without a GPU or CPU
// inference fallback. Production still fails closed when /dev/accel/accel0 or the real
// libhalomesh_audio_xdna2.so is absent.
#include "halomesh_audio.h"

#include <atomic>
#include <cmath>
#include <cstring>
#include <new>
#include <string>

namespace {

std::atomic<int> g_unloads{0};
std::atomic<int> g_transcribe_calls{0};
std::atomic<int> g_transcribe_after_unload{0};

void set_err(char *err, size_t err_len, const char *msg) {
    if (!err || err_len == 0) return;
    const size_t n = std::strlen(msg);
    const size_t c = n < err_len - 1 ? n : err_len - 1;
    std::memcpy(err, msg, c);
    err[c] = '\0';
}

struct MockCtx {
    int token = 1;
};

hm_audio_status_t mock_load(const char *, void **ctx, char *, size_t) {
    if (!ctx) return HM_AUDIO_ERR_INVALID;
    g_unloads.store(0);
    g_transcribe_calls.store(0);
    g_transcribe_after_unload.store(0);
    *ctx = new (std::nothrow) MockCtx();
    return *ctx ? HM_AUDIO_OK : HM_AUDIO_ERR_BACKEND;
}

void mock_unload(void *ctx) {
    g_unloads.fetch_add(1);
    delete static_cast<MockCtx *>(ctx);
}

hm_audio_status_t mock_transcribe(void *, const float *log_mel, int frames, const uint8_t *mask,
                                  int num_mels, const char *language, int transcript_mode,
                                  char *out_text, size_t out_text_cap, char *err, size_t err_len) {
    g_transcribe_calls.fetch_add(1);
    if (g_unloads.load() != 0) g_transcribe_after_unload.fetch_add(1);
    if (!log_mel || !mask || frames < 2 || num_mels != HM_AUDIO_MEL_BINS) {
        set_err(err, err_len, "mock backend: bad feature shape");
        return HM_AUDIO_ERR_BACKEND;
    }
    if (mask[0] != 1 || mask[frames - 1] != 0) {
        set_err(err, err_len, "mock backend: bad frame mask");
        return HM_AUDIO_ERR_BACKEND;
    }
    for (int t = 0; t < frames - 1; ++t) {
        if (mask[t] != 1) {
            set_err(err, err_len, "mock backend: unset valid mask frame");
            return HM_AUDIO_ERR_BACKEND;
        }
        for (int m = 0; m < num_mels; ++m) {
            if (!std::isfinite(log_mel[size_t(t) * size_t(num_mels) + size_t(m)])) {
                set_err(err, err_len, "mock backend: non-finite mel");
                return HM_AUDIO_ERR_BACKEND;
            }
        }
    }
    for (int m = 0; m < num_mels; ++m) {
        if (log_mel[size_t(frames - 1) * size_t(num_mels) + size_t(m)] != 0.0f) {
            set_err(err, err_len, "mock backend: masked frame not zero");
            return HM_AUDIO_ERR_BACKEND;
        }
    }
    if (language && std::strcmp(language, "mock-error") == 0) {
        set_err(err, err_len, "mock backend injected deterministic failure");
        return HM_AUDIO_ERR_BACKEND;
    }
    const std::string piece = "F" + std::to_string(frames) + ":" +
                              ((language && *language) ? language : "auto") + ":" +
                              std::to_string(transcript_mode);
    if (!out_text || out_text_cap < piece.size() + 1) {
        set_err(err, err_len, "mock backend: output buffer too small");
        return HM_AUDIO_ERR_BACKEND;
    }
    std::memcpy(out_text, piece.data(), piece.size());
    out_text[piece.size()] = '\0';
    return HM_AUDIO_OK;
}

} // namespace

extern "C" __attribute__((visibility("default"))) const hm_audio_npu_vtable_t
    hm_audio_xdna2_backend = {
        HM_AUDIO_ABI_VERSION,
        mock_load,
        mock_unload,
        mock_transcribe,
};

extern "C" __attribute__((visibility("default"))) int hm_mock_unload_count() {
    return g_unloads.load();
}

extern "C" __attribute__((visibility("default"))) int hm_mock_transcribe_count() {
    return g_transcribe_calls.load();
}

extern "C" __attribute__((visibility("default"))) int hm_mock_transcribe_after_unload_count() {
    return g_transcribe_after_unload.load();
}
