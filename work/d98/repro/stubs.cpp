#include "runtime_internal.hpp"
#include "probe_state.hpp"

#include <cstring>

namespace probe {
uintptr_t index_base = 0;
uintptr_t group_base = 0;
size_t index_words = 0;

uint64_t linear_attempts = 0;
uint64_t linear_calls = 0;
int linear_mode = 0;
int64_t fail_attempt = -1;
uint32_t last_linear_rows = 0;
uint32_t last_linear_width = 0;

uint64_t gather_calls = 0;
uint64_t gather_bad = 0;
uint64_t gather_last_offset = 0;
uint64_t gather_last_count = 0;

uint64_t argmax_calls = 0;
uint64_t argmax_null = 0;
uint64_t argmax_oob = 0;
uint64_t argmax_rows_sum = 0;

uint64_t sample_calls = 0;
uint64_t sample_null = 0;
uint64_t sample_oob = 0;

uint64_t batch_calls = 0;
uint64_t batch_null = 0;
uint64_t batch_oob = 0;
uint64_t batch_last_offset = 0;
uint64_t batch_last_rows = 0;
uint64_t batch_rows_sum = 0;

uint64_t gemv_calls = 0;
uint64_t readback_calls = 0;
uint32_t tag_seed = 0;
bool inject_early_ok = false;

void reset(void) {
    linear_attempts = 0;
    linear_calls = 0;
    linear_mode = 0;
    fail_attempt = -1;
    last_linear_rows = 0;
    last_linear_width = 0;
    gather_calls = 0;
    gather_bad = 0;
    gather_last_offset = 0;
    gather_last_count = 0;
    argmax_calls = 0;
    argmax_null = 0;
    argmax_oob = 0;
    argmax_rows_sum = 0;
    sample_calls = 0;
    sample_null = 0;
    sample_oob = 0;
    batch_calls = 0;
    batch_null = 0;
    batch_oob = 0;
    batch_last_offset = 0;
    batch_last_rows = 0;
    batch_rows_sum = 0;
    gemv_calls = 0;
    readback_calls = 0;
    inject_early_ok = false;
}

static bool ptr_offset(const void *p, uintptr_t base, size_t words, size_t &out) {
    if (!p) return false;
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    if (a < base) return false;
    const uintptr_t d = a - base;
    if (d % sizeof(uint32_t) != 0) return false;
    out = d / sizeof(uint32_t);
    return out <= words;
}
} // namespace probe

namespace hmrt {
hm_engine_status_t linear_bf16_to_f32(Engine &, const uint16_t *, const TensorRef &w,
                                      uint32_t rows, float *out, unsigned) {
    const uint64_t attempt = probe::linear_attempts++;
    if (probe::linear_mode != 0 ||
        (probe::fail_attempt >= 0 && attempt == uint64_t(probe::fail_attempt)))
        return HM_ENGINE_E_HIP;
    if (!out || !rows || !w.rows) return HM_ENGINE_E_LOAD;
    const uint64_t call = ++probe::linear_calls;
    probe::last_linear_rows = rows;
    probe::last_linear_width = w.rows;
    const uint32_t limit = w.rows <= 1024u ? rows : 1u;
    for (uint32_t r = 0; r < limit; ++r) {
        const uint32_t tag = (probe::tag_seed << 20) |
                             (uint32_t(call & 0xfffu) << 8) | r;
        std::memcpy(out + size_t(r) * w.rows, &tag, sizeof(tag));
    }
    return HM_ENGINE_OK;
}

hm_engine_status_t readback_args(Engine &e, uint32_t rows) {
    ++probe::readback_calls;
    if (!e.arg_host_buf || !e.tmp_u32 || rows > uint32_t(kMaxRows)) return HM_ENGINE_E_PROTOCOL;
    std::memcpy(e.arg_host_buf, e.tmp_u32, size_t(rows) * 2u * sizeof(uint32_t));
    return HM_ENGINE_OK;
}

hm_engine_status_t inline_pick_batch(Engine &, const float *, const uint32_t *tokens,
                                     uint32_t count, uint32_t *chosen) {
    if (count && tokens && chosen) std::memcpy(chosen, tokens, size_t(count) * sizeof(uint32_t));
    return HM_ENGINE_OK;
}

hm_engine_status_t sample_row(Engine &e, const float *local_logits, uint32_t n_local,
                              uint32_t, const SampleParams &, uint64_t, uint32_t,
                              uint32_t, uint32_t *token_out) {
    ++probe::sample_calls;
    size_t off = 0;
    if (!local_logits) {
        ++probe::sample_null;
        return HM_ENGINE_E_PROTOCOL;
    }
    if (!probe::ptr_offset(local_logits, reinterpret_cast<uintptr_t>(e.index_logits),
                           probe::index_words, off) ||
        off + n_local > probe::index_words) {
        ++probe::sample_oob;
        return HM_ENGINE_E_PROTOCOL;
    }
    if (token_out) *token_out = 0;
    return HM_ENGINE_OK;
}

hm_engine_status_t gather_full_logits_batch(Engine &e, const float *local_dev, uint32_t n_rows,
                                            uint32_t n_local, uint32_t, float *) {
    ++probe::batch_calls;
    probe::batch_last_rows = n_rows;
    probe::batch_rows_sum += n_rows;
    size_t off = 0;
    if (!local_dev) {
        ++probe::batch_null;
        return HM_ENGINE_E_PROTOCOL;
    }
    if (!n_rows || !n_local ||
        !probe::ptr_offset(local_dev, reinterpret_cast<uintptr_t>(e.index_logits),
                           probe::index_words, off) ||
        off + size_t(n_rows) * n_local > probe::index_words) {
        ++probe::batch_oob;
        return HM_ENGINE_E_PROTOCOL;
    }
    probe::batch_last_offset = off;
    return HM_ENGINE_OK;
}

namespace ops {
void gather_rows_bf16(const uint16_t *, uint32_t, const uint32_t *rows, uint32_t count,
                      uint16_t *) {
    ++probe::gather_calls;
    probe::gather_last_count = count;
    if (!rows) {
        ++probe::gather_bad;
        return;
    }
    const uintptr_t a = reinterpret_cast<uintptr_t>(rows);
    if (a < probe::group_base) {
        ++probe::gather_bad;
        return;
    }
    probe::gather_last_offset = (a - probe::group_base) / sizeof(uint32_t);
}

void logits_local_argmax(const float *logits, uint32_t rows, uint32_t n_local, uint32_t,
                         uint32_t *tokens, float *vals, const uint32_t *) {
    ++probe::argmax_calls;
    probe::argmax_rows_sum += rows;
    size_t off = 0;
    if (!logits) {
        ++probe::argmax_null;
    } else if (!probe::ptr_offset(logits, probe::index_base, probe::index_words, off) ||
               off + size_t(rows) * n_local > probe::index_words) {
        ++probe::argmax_oob;
    }
    // Keep prepare's later bounds check and pick exchange well-defined.
    for (uint32_t r = 0; r < rows; ++r) {
        if (tokens) tokens[r] = 0;
        if (vals) vals[r] = 0.f;
    }
}

hm_engine_status_t head_gemv_local_argmax(const TensorRef &, const uint16_t *, uint32_t,
                                          uint32_t, uint32_t *, float *, uint32_t *,
                                          const float *, const uint32_t *) {
    ++probe::gemv_calls;
    return HM_ENGINE_OK;
}
} // namespace ops
} // namespace hmrt
