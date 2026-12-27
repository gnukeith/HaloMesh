#include "crop_batch.hpp"

#include "../layout/src/thread_pool.hpp"
#include "kernels.hpp"
#include "scrub.hpp"
#include "speculative.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <utility>

namespace hm::ocr {

namespace {

constexpr uint64_t kMaxRawDim = 16384ull;
constexpr uint64_t kMaxRawPixels = 16ull * 1024ull * 1024ull;

template <typename T>
void scrub_vec(std::vector<T> &v) {
    if (!v.empty()) {
        ::explicit_bzero(v.data(), v.size() * sizeof(T));
        v.clear();
    }
}

template <typename T>
void scrub_resize(std::vector<T> &v, size_t new_size) {
    if (new_size < v.size()) {
        ::explicit_bzero(v.data() + new_size, (v.size() - new_size) * sizeof(T));
    }
    v.resize(new_size);
}

struct ScrubNestedInt32OnExit {
    std::vector<std::vector<int32_t>> &data;
    ~ScrubNestedInt32OnExit() {
        for (auto &v : data) {
            if (!v.empty()) ::explicit_bzero(v.data(), v.size() * sizeof(int32_t));
        }
    }
};

void scrub_string(std::string &s) {
    if (!s.empty()) {
        ::explicit_bzero(s.data(), s.size());
        s.clear();
    }
}

bool valid_aspect(uint32_t w, uint32_t h) {
    return std::max(w, h) < 200ull * std::min(w, h);
}

bool valid_task(hm_ocr_task_t t) {
    return t >= HM_OCR_TASK_OCR && t <= HM_OCR_TASK_SEAL;
}

bool valid_pixfmt(hm_ocr_pixel_format_t f) {
    return f == HM_OCR_PIXFMT_RGB8 || f == HM_OCR_PIXFMT_ENCODED;
}

// Mirrors ocr_api.cpp's boundary validation so the optional batch entry can fail closed
// when called directly, before any KV output or result state is touched.
hm_ocr_status_t validate_crop_input(const hm_ocr_crop_input_t &in, std::string &err) {
    if (in.struct_size != sizeof(hm_ocr_crop_input_t)) {
        err = "crop input struct_size mismatch";
        return HM_OCR_ERR_INVALID;
    }
    if (!valid_task(in.task) || !valid_pixfmt(in.format)) {
        err = "invalid crop task or pixel format";
        return HM_OCR_ERR_INVALID;
    }
    if (in.flags & ~(HM_OCR_CROP_FLAG_CONVERT_OTSL_HTML | HM_OCR_CROP_FLAG_DISABLE_SPEC)) {
        err = "unsupported crop flags";
        return HM_OCR_ERR_UNSUPPORTED;
    }
    if (!in.data || in.data_len == 0) {
        err = "crop input data is null or empty";
        return HM_OCR_ERR_INVALID;
    }
    if (in.format == HM_OCR_PIXFMT_RGB8) {
        if (!valid_aspect(in.width, in.height) || in.width > kMaxRawDim ||
            in.height > kMaxRawDim ||
            static_cast<uint64_t>(in.width) * in.height > kMaxRawPixels) {
            err = "RGB8 crop dimensions out of bounds";
            return HM_OCR_ERR_INVALID;
        }
        const uint64_t min_stride = static_cast<uint64_t>(in.width) * 3ull;
        const uint64_t stride =
            in.stride_bytes ? static_cast<uint64_t>(in.stride_bytes) : min_stride;
        if (stride < min_stride) {
            err = "RGB8 stride smaller than width * 3";
            return HM_OCR_ERR_INVALID;
        }
        const uint64_t needed = (static_cast<uint64_t>(in.height) - 1ull) * stride + min_stride;
        if (in.data_len < needed) {
            err = "RGB8 data_len smaller than required image bytes";
            return HM_OCR_ERR_INVALID;
        }
    }
    return HM_OCR_OK;
}

void pace_dram_bytes(double bytes_read, float cap_gbps, const std::atomic<bool> *cancel_flag,
                     std::chrono::steady_clock::time_point deadline) {
    if (cap_gbps <= 0.0f || bytes_read <= 0.0) return;
    const double target_ms = (bytes_read / (static_cast<double>(cap_gbps) * 1e9)) * 1e3;
    if (target_ms <= 0.05) return;
    const auto now = std::chrono::steady_clock::now();
    const auto until = target_ms >= std::chrono::duration<double, std::milli>(deadline - now).count()
                           ? deadline
                           : now + std::chrono::microseconds(static_cast<int64_t>(target_ms * 1000.0));
    while (std::chrono::steady_clock::now() < until) {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) break;
        const auto rem = until - std::chrono::steady_clock::now();
        const auto step =
            std::min<std::chrono::steady_clock::duration>(rem, std::chrono::milliseconds(2));
        if (step > std::chrono::steady_clock::duration::zero()) {
            std::this_thread::sleep_for(step);
        }
    }
}

// ---------------------------------------------------------------------------
// Isolated per-row projection seam.
//
// The batched path never reimplements per-row BF16 dot-product arithmetic: it
// calls the same row-invariant kernels as run_llm_forward with M = active rows
// so every row is bit-identical to an M=1 baseline call while each weight matrix
// is streamed once per batch step. Any single-row projection change only needs
// to be rebased here (packed/direct selection + weight-byte accounting), not in
// the layer orchestration below.
// ---------------------------------------------------------------------------
void project_rows_bf16(const uint16_t *a_bf16, const uint32_t *ap_m12, const uint16_t *raw_w,
                       const std::vector<uint16_t> *packed_w, float *out, int m, int n, int k,
                       int threads, bool decoding, CropBatchForwardStats *stats) {
    if (stats) ++stats->projection_calls;
    const bool use_packed = packed_w && !packed_w->empty() && ap_m12;
    if (use_packed) {
        if (stats) {
            stats->weight_source_bytes +=
                static_cast<uint64_t>(packed_w->size()) * sizeof(uint16_t);
        }
        kernels::matmul_bf16_packed_n32(ap_m12, packed_w->data(), nullptr, out, m, n, k, threads,
                                        decoding);
    } else {
        if (stats) {
            stats->weight_source_bytes +=
                static_cast<uint64_t>(n) * static_cast<uint64_t>(k) * sizeof(uint16_t);
        }
        kernels::matmul_bf16_direct(a_bf16, raw_w, nullptr, out, m, n, k, threads, decoding);
    }
    // Match run_linear_no_bias in llm.cpp: observed projection output is BF16.
    kernels::round_bf16_inplace(out, static_cast<size_t>(m) * static_cast<size_t>(n));
}

struct BatchScratch {
    std::vector<float> hidden, norm_f32, q_buf, k_buf, v_buf, attn_out, proj_buf, gate_buf,
        up_buf, scores, final_norm;
    std::vector<uint16_t> act_bf16;
    std::vector<uint32_t> ap_buf;
    MropeTable mrope;

    ~BatchScratch() { scrub(); }

    void ensure(size_t rows, size_t max_seq, const ModelConfig &cfg, bool use_packed) {
        const size_t H = cfg.hidden_size;
        const size_t I = cfg.intermediate_size;
        const size_t Q = static_cast<size_t>(cfg.num_attention_heads) * cfg.head_dim;
        const size_t KV = static_cast<size_t>(cfg.num_key_value_heads) * cfg.head_dim;
        const size_t max_k = std::max({H, I, Q});
        if (hidden.size() < rows * H) hidden.resize(rows * H);
        if (norm_f32.size() < rows * H) norm_f32.resize(rows * H);
        if (q_buf.size() < rows * Q) q_buf.resize(rows * Q);
        if (k_buf.size() < rows * KV) k_buf.resize(rows * KV);
        if (v_buf.size() < rows * KV) v_buf.resize(rows * KV);
        if (attn_out.size() < rows * Q) attn_out.resize(rows * Q);
        if (proj_buf.size() < rows * H) proj_buf.resize(rows * H);
        if (gate_buf.size() < rows * I) gate_buf.resize(rows * I);
        if (up_buf.size() < rows * I) up_buf.resize(rows * I);
        if (scores.size() < max_seq) scores.resize(max_seq);
        if (final_norm.size() < rows * H) final_norm.resize(rows * H);
        if (act_bf16.size() < rows * max_k) act_bf16.resize(rows * max_k);
        if (use_packed) {
            const size_t need =
                kernels::packed_a_u32_elems_m12k2(static_cast<int>(rows), static_cast<int>(max_k));
            if (ap_buf.size() < need) ap_buf.resize(need);
        }
    }

    void scrub() {
        scrub_vec(hidden);
        scrub_vec(norm_f32);
        scrub_vec(q_buf);
        scrub_vec(k_buf);
        scrub_vec(v_buf);
        scrub_vec(attn_out);
        scrub_vec(proj_buf);
        scrub_vec(gate_buf);
        scrub_vec(up_buf);
        scrub_vec(scores);
        scrub_vec(final_norm);
        scrub_vec(act_bf16);
        scrub_vec(ap_buf);
        mrope.scrub();
    }
};

hm_ocr_status_t validate_packed_llm(const RecognitionModel &model, const PackedLlmWeights *packed,
                                    std::string &err) {
    if (!packed || !packed->enabled) return HM_OCR_OK;
    const auto &c = model.config();
    const int H = static_cast<int>(c.hidden_size);
    const int I = static_cast<int>(c.intermediate_size);
    const int Q = static_cast<int>(c.num_attention_heads * c.head_dim);
    const int KV = static_cast<int>(c.num_key_value_heads * c.head_dim);
    const int V = static_cast<int>(c.vocab_size);
    const auto &layers = model.llm_layers();
    if (packed->layers.size() != layers.size()) {
        err = "packed LLM layer count mismatch";
        return HM_OCR_ERR_MODEL;
    }
    auto check = [&](const std::vector<uint16_t> &v, int n, int k) -> bool {
        if (v.empty()) return true;
        return v.size() == kernels::packed_bf16_elems_n32k2(n, k);
    };
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto &pl = packed->layers[i];
        if (!check(pl.q_w, Q, H) || !check(pl.k_w, KV, H) || !check(pl.v_w, KV, H) ||
            !check(pl.o_w, H, Q) || !check(pl.gate_w, I, H) || !check(pl.up_w, I, H) ||
            !check(pl.down_w, H, I)) {
            err = "packed LLM weight shape mismatch";
            return HM_OCR_ERR_MODEL;
        }
    }
    if (!check(packed->lm_head_w, V, H)) {
        err = "packed LLM lm_head shape mismatch";
        return HM_OCR_ERR_MODEL;
    }
    return HM_OCR_OK;
}

void scrub_kv_span(KvCache &kv, uint32_t start_pos, uint32_t count,
                   uint32_t num_layers, uint32_t kv_dim) {
    const uint32_t end_pos = std::min(kv.max_seq_len(), start_pos + count);
    if (start_pos >= end_pos) return;
    const size_t bytes = static_cast<size_t>(end_pos - start_pos) * kv_dim * sizeof(uint16_t);
    for (uint32_t l = 0; l < num_layers; ++l) {
        ::explicit_bzero(kv.k_ptr(l, start_pos), bytes);
        ::explicit_bzero(kv.v_ptr(l, start_pos), bytes);
    }
}

struct KvRollbackGuard {
    struct Entry {
        KvCache *kv = nullptr;
        uint32_t start = 0u;
        uint32_t count = 1u;
    };
    std::vector<Entry> entries;
    bool committed = true;
    const bool *touched = nullptr;
    uint32_t layers = 0u;
    uint32_t kv_dim = 0u;

    ~KvRollbackGuard() {
        if (committed) return;
        for (const auto &e : entries) {
            if (!e.kv) continue;
            if (e.kv->seq_len() > e.start) {
                e.kv->rollback(e.start);
            } else if (touched && *touched && e.start < e.kv->max_seq_len()) {
                scrub_kv_span(*e.kv, e.start, e.count, layers, kv_dim);
            }
        }
    }
};

struct BatchTokenSpan {
    KvCache *kv = nullptr;
    uint32_t start_pos = 0u;
    size_t row_offset = 0u;
    uint32_t token_count = 0u;
};

hm_ocr_status_t gather_decode_embedding(const RecognitionModel &model, int32_t tid, float *dst,
                                        std::string &err) {
    const auto &c = model.config();
    if (tid < 0 || static_cast<uint32_t>(tid) >= c.vocab_size) {
        err = "token ID out of vocab bounds: " + std::to_string(tid);
        return HM_OCR_ERR_INVALID;
    }
    if (static_cast<uint32_t>(tid) == c.image_token_id) {
        err = "image placeholder exceeds provided visual_embeds";
        return HM_OCR_ERR_INVALID;
    }
    const uint16_t *row =
        model.embed_tokens_w().data + static_cast<size_t>(tid) * c.hidden_size;
    kernels::bf16_to_f32_vec(row, dst, c.hidden_size);
    return HM_OCR_OK;
}

void scrub_decoded_result(CropBatchDecodeResult &r) {
    scrub_vec(r.tokens);
    r.hit_eos = false;
    r.hit_max_tokens = false;
    r.forward_steps = 0u;
    r.spec_proposed = 0u;
    r.spec_accepted = 0u;
    r.decode_ms = 0.0;
}

// Shared multi-region forward pass used by both 1-token-per-row batch decode
// and multi-token batched speculative verification. Every span holds distinct
// KV cache pointers; consecutive tokens within a span attend causally to that
// span's KV history plus earlier tokens in the same span.
hm_ocr_status_t run_llm_grouped_forward(const RecognitionModel &model,
                                        const PackedLlmWeights *packed,
                                        const BatchTokenSpan *spans, size_t n_spans,
                                        const float *embeds, size_t total_rows,
                                        const int32_t *pt, const int32_t *ph, const int32_t *pw,
                                        bool decoding, int threads,
                                        const std::atomic<bool> *cancel_flag,
                                        std::vector<float> &out_logits,
                                        CropBatchForwardStats &stats, std::string &err) {
    const auto &c = model.config();
    const uint32_t H = c.hidden_size;
    const uint32_t I = c.intermediate_size;
    const uint32_t NH = c.num_attention_heads;
    const uint32_t NKV = c.num_key_value_heads;
    const uint32_t HD = c.head_dim;
    const uint32_t Q_DIM = NH * HD;
    const uint32_t KV_DIM = NKV * HD;
    const uint32_t GQA_GROUP = NH / NKV;
    const size_t num_layers = model.llm_layers().size();
    const bool use_packed = packed && packed->enabled;
    const float rms_eps = static_cast<float>(c.rms_norm_eps);
    const float attn_scale = static_cast<float>(1.0 / std::sqrt(HD));
    const int nt = std::max(1, threads);

    auto clear_output = [&]() {
        if (!out_logits.empty()) {
            ::explicit_bzero(out_logits.data(), out_logits.size() * sizeof(float));
            out_logits.clear();
        }
        stats = CropBatchForwardStats{};
    };

    size_t max_kv_len = 0u;
    for (size_t s = 0; s < n_spans; ++s) {
        max_kv_len = std::max(max_kv_len,
                              static_cast<size_t>(spans[s].start_pos) + spans[s].token_count);
    }

    BatchScratch scratch;
    scratch.ensure(total_rows, max_kv_len, c, use_packed);
    scratch.mrope.build(static_cast<uint32_t>(total_rows), HD, c.mrope_section, c.rope_theta,
                        pt, ph, pw, true);
    std::memcpy(scratch.hidden.data(), embeds, total_rows * H * sizeof(float));

    bool touched = false;
    KvRollbackGuard guard;
    guard.committed = false;
    guard.touched = &touched;
    guard.layers = static_cast<uint32_t>(num_layers);
    guard.kv_dim = KV_DIM;
    guard.entries.reserve(n_spans);
    for (size_t s = 0; s < n_spans; ++s) {
        guard.entries.push_back({spans[s].kv, spans[s].start_pos, spans[s].token_count});
    }
    auto cleanup = [&]() {
        guard.committed = true;
        if (touched) {
            for (size_t s = 0; s < n_spans; ++s) {
                KvCache &kv = *spans[s].kv;
                if (kv.seq_len() > spans[s].start_pos) {
                    kv.rollback(spans[s].start_pos);
                } else if (spans[s].start_pos < kv.max_seq_len()) {
                    scrub_kv_span(kv, spans[s].start_pos, spans[s].token_count,
                                  static_cast<uint32_t>(num_layers), KV_DIM);
                }
            }
        }
        clear_output();
    };
    auto fail_with = [&](hm_ocr_status_t st, std::string message) -> hm_ocr_status_t {
        cleanup();
        err = std::move(message);
        return st;
    };

    for (size_t li = 0; li < num_layers; ++li) {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            return fail_with(HM_OCR_ERR_CANCELLED, "LLM forward cancelled by owner purge");
        }
        const auto &L = model.llm_layers()[li];
        const auto *PL = use_packed ? &packed->layers[li] : nullptr;

        for (size_t r = 0; r < total_rows; ++r) {
            kernels::rmsnorm_f32(scratch.hidden.data() + r * H, L.input_ln_w.data,
                                 scratch.norm_f32.data() + r * H, static_cast<int>(H),
                                 rms_eps, true);
        }
        kernels::f32_to_bf16_vec(scratch.norm_f32.data(), scratch.act_bf16.data(),
                                 total_rows * H);
        if (use_packed) {
            kernels::pack_a_m12k2_bf16(scratch.act_bf16.data(), scratch.ap_buf.data(),
                                       static_cast<int>(total_rows), static_cast<int>(H));
        }
        project_rows_bf16(scratch.act_bf16.data(),
                          use_packed ? scratch.ap_buf.data() : nullptr, L.q_w.data,
                          PL ? &PL->q_w : nullptr, scratch.q_buf.data(),
                          static_cast<int>(total_rows), static_cast<int>(Q_DIM),
                          static_cast<int>(H), nt, decoding, &stats);
        project_rows_bf16(scratch.act_bf16.data(),
                          use_packed ? scratch.ap_buf.data() : nullptr, L.k_w.data,
                          PL ? &PL->k_w : nullptr, scratch.k_buf.data(),
                          static_cast<int>(total_rows), static_cast<int>(KV_DIM),
                          static_cast<int>(H), nt, decoding, &stats);
        project_rows_bf16(scratch.act_bf16.data(),
                          use_packed ? scratch.ap_buf.data() : nullptr, L.v_w.data,
                          PL ? &PL->v_w : nullptr, scratch.v_buf.data(),
                          static_cast<int>(total_rows), static_cast<int>(KV_DIM),
                          static_cast<int>(H), nt, decoding, &stats);

        apply_mrope_3d_with_table(scratch.q_buf.data(), static_cast<uint32_t>(total_rows), NH, HD,
                                  scratch.mrope, true);
        apply_mrope_3d_with_table(scratch.k_buf.data(), static_cast<uint32_t>(total_rows), NKV, HD,
                                  scratch.mrope, true);

        touched = true;
        for (size_t s = 0; s < n_spans; ++s) {
            const auto &sp = spans[s];
            for (uint32_t j = 0; j < sp.token_count; ++j) {
                const size_t r = sp.row_offset + j;
                const uint32_t pos = sp.start_pos + j;
                kernels::f32_to_bf16_vec(scratch.k_buf.data() + r * KV_DIM,
                                         sp.kv->k_ptr(static_cast<uint32_t>(li), pos), KV_DIM);
                kernels::f32_to_bf16_vec(scratch.v_buf.data() + r * KV_DIM,
                                         sp.kv->v_ptr(static_cast<uint32_t>(li), pos), KV_DIM);
            }
        }

        std::fill_n(scratch.attn_out.data(), total_rows * Q_DIM, 0.0f);
        for (size_t s = 0; s < n_spans; ++s) {
            const auto &sp = spans[s];
            KvCache &kv = *sp.kv;
            for (uint32_t j = 0; j < sp.token_count; ++j) {
                const size_t r = sp.row_offset + j;
                const uint32_t kv_len = sp.start_pos + j + 1u;
                for (uint32_t qh = 0; qh < NH; ++qh) {
                    const uint32_t kvh = qh / GQA_GROUP;
                    const float *qvec = scratch.q_buf.data() + r * Q_DIM + qh * HD;
                    for (uint32_t kp = 0; kp < kv_len; ++kp) {
                        const uint16_t *krow =
                            kv.k_ptr(static_cast<uint32_t>(li), kp) + kvh * HD;
                        scratch.scores[kp] = kernels::dot_f32_bf16_vec(qvec, krow, HD);
                    }
                    if (!kernels::attention_probabilities(scratch.scores.data(), kv_len,
                                                          attn_scale, true)) {
                        return fail_with(HM_OCR_ERR_NUMERIC,
                                         "non-finite attention softmax in ERNIE layer " +
                                             std::to_string(li));
                    }
                    float *ovec = scratch.attn_out.data() + r * Q_DIM + qh * HD;
                    for (uint32_t step = 0; step < kv_len; ++step) {
                        const uint32_t kp = (step ^ 1u) < kv_len ? (step ^ 1u) : step;
                        const uint16_t *vrow =
                            kv.v_ptr(static_cast<uint32_t>(li), kp) + kvh * HD;
                        kernels::axpy_f32_bf16_vec(ovec, scratch.scores[kp], vrow, HD);
                    }
                }
            }
        }

        kernels::f32_to_bf16_vec(scratch.attn_out.data(), scratch.act_bf16.data(),
                                 total_rows * Q_DIM);
        if (use_packed) {
            kernels::pack_a_m12k2_bf16(scratch.act_bf16.data(), scratch.ap_buf.data(),
                                       static_cast<int>(total_rows), static_cast<int>(Q_DIM));
        }
        project_rows_bf16(scratch.act_bf16.data(),
                          use_packed ? scratch.ap_buf.data() : nullptr, L.o_w.data,
                          PL ? &PL->o_w : nullptr, scratch.proj_buf.data(),
                          static_cast<int>(total_rows), static_cast<int>(H),
                          static_cast<int>(Q_DIM), nt, decoding, &stats);
        for (size_t i = 0; i < total_rows * H; ++i) {
            scratch.hidden[i] = kernels::round_bf16(scratch.hidden[i] + scratch.proj_buf[i]);
        }

        for (size_t r = 0; r < total_rows; ++r) {
            kernels::rmsnorm_f32(scratch.hidden.data() + r * H, L.post_attn_ln_w.data,
                                 scratch.norm_f32.data() + r * H, static_cast<int>(H),
                                 rms_eps, true);
        }
        kernels::f32_to_bf16_vec(scratch.norm_f32.data(), scratch.act_bf16.data(),
                                 total_rows * H);
        if (use_packed) {
            kernels::pack_a_m12k2_bf16(scratch.act_bf16.data(), scratch.ap_buf.data(),
                                       static_cast<int>(total_rows), static_cast<int>(H));
        }
        project_rows_bf16(scratch.act_bf16.data(),
                          use_packed ? scratch.ap_buf.data() : nullptr, L.gate_w.data,
                          PL ? &PL->gate_w : nullptr, scratch.gate_buf.data(),
                          static_cast<int>(total_rows), static_cast<int>(I),
                          static_cast<int>(H), nt, decoding, &stats);
        project_rows_bf16(scratch.act_bf16.data(),
                          use_packed ? scratch.ap_buf.data() : nullptr, L.up_w.data,
                          PL ? &PL->up_w : nullptr, scratch.up_buf.data(),
                          static_cast<int>(total_rows), static_cast<int>(I),
                          static_cast<int>(H), nt, decoding, &stats);
        for (size_t i = 0; i < total_rows * I; ++i) {
            scratch.act_bf16[i] = kernels::f32_to_bf16(
                kernels::round_bf16(kernels::silu_f32(scratch.gate_buf[i])) *
                scratch.up_buf[i]);
        }
        if (use_packed) {
            kernels::pack_a_m12k2_bf16(scratch.act_bf16.data(), scratch.ap_buf.data(),
                                       static_cast<int>(total_rows), static_cast<int>(I));
        }
        project_rows_bf16(scratch.act_bf16.data(),
                          use_packed ? scratch.ap_buf.data() : nullptr, L.down_w.data,
                          PL ? &PL->down_w : nullptr, scratch.proj_buf.data(),
                          static_cast<int>(total_rows), static_cast<int>(H),
                          static_cast<int>(I), nt, decoding, &stats);
        for (size_t i = 0; i < total_rows * H; ++i) {
            scratch.hidden[i] = kernels::round_bf16(scratch.hidden[i] + scratch.proj_buf[i]);
        }
    }

    for (size_t s = 0; s < n_spans; ++s) {
        spans[s].kv->set_seq_len(spans[s].start_pos + spans[s].token_count);
    }

    for (size_t r = 0; r < total_rows; ++r) {
        kernels::rmsnorm_f32(scratch.hidden.data() + r * H, model.llm_norm_w().data,
                             scratch.final_norm.data() + r * H, static_cast<int>(H),
                             rms_eps, true);
    }
    kernels::f32_to_bf16_vec(scratch.final_norm.data(), scratch.act_bf16.data(),
                             total_rows * H);
    if (use_packed) {
        kernels::pack_a_m12k2_bf16(scratch.act_bf16.data(), scratch.ap_buf.data(),
                                   static_cast<int>(total_rows), static_cast<int>(H));
    }
    scrub_resize(out_logits, total_rows * c.vocab_size);
    project_rows_bf16(scratch.act_bf16.data(), use_packed ? scratch.ap_buf.data() : nullptr,
                      model.lm_head_w().data, use_packed ? &packed->lm_head_w : nullptr,
                      out_logits.data(), static_cast<int>(total_rows),
                      static_cast<int>(c.vocab_size), static_cast<int>(H), nt, decoding,
                      &stats);
    if (!kernels::is_all_finite(out_logits.data(), out_logits.size())) {
        return fail_with(HM_OCR_ERR_NUMERIC, "non-finite ERNIE logits detected");
    }
    guard.committed = true;
    return HM_OCR_OK;
}

} // namespace

hm_ocr_status_t run_llm_batch_forward(const RecognitionModel &model,
                                      const PackedLlmWeights *packed,
                                      const CropBatchForwardRow *rows, size_t n_rows,
                                      int threads, const std::atomic<bool> *cancel_flag,
                                      std::vector<float> &out_logits,
                                      CropBatchForwardStats &stats, std::string &err) {
    scrub_vec(out_logits);
    stats = CropBatchForwardStats{};
    auto clear_output = [&]() {
        if (!out_logits.empty()) {
            ::explicit_bzero(out_logits.data(), out_logits.size() * sizeof(float));
            out_logits.clear();
        }
        stats = CropBatchForwardStats{};
    };
    try {
        if (!model.is_loaded() || !rows || n_rows == 0) {
            err = "invalid batch forward arguments";
            return HM_OCR_ERR_INVALID;
        }
        const auto &c = model.config();
        const uint32_t H = c.hidden_size;
        const uint32_t NH = c.num_attention_heads;
        const uint32_t NKV = c.num_key_value_heads;
        const uint32_t HD = c.head_dim;
        if (H == 0 || c.intermediate_size == 0 || NH == 0 || NKV == 0 || HD == 0 ||
            c.vocab_size == 0 || NH % NKV != 0) {
            err = "invalid model shape for batch forward";
            return HM_OCR_ERR_INVALID;
        }
        const uint32_t KV_DIM = NKV * HD;
        const size_t num_layers = model.llm_layers().size();
        if (num_layers == 0 || num_layers != c.num_hidden_layers) {
            err = "invalid model layer count for batch forward";
            return HM_OCR_ERR_MODEL;
        }
        hm_ocr_status_t pst = validate_packed_llm(model, packed, err);
        if (pst != HM_OCR_OK) return pst;

        const uint64_t owner = rows[0].owner_id;
        if (owner == 0u) {
            err = "batch forward requires a non-zero owner_id";
            return HM_OCR_ERR_INVALID;
        }
        std::vector<const KvCache *> seen_kv;
        std::vector<uint32_t> seen_ids;
        seen_kv.reserve(n_rows);
        seen_ids.reserve(n_rows);
        bool saw_prefill = false;
        bool saw_decode = false;
        for (size_t i = 0; i < n_rows; ++i) {
            const auto &row = rows[i];
            if (row.owner_id != owner) {
                err = "mixed-owner batch forward rejected";
                return HM_OCR_ERR_INVALID;
            }
            if (!row.kv || !row.input_embed) {
                err = "batch forward row missing KV cache or input embedding";
                return HM_OCR_ERR_INVALID;
            }
            if (row.kv->num_layers() != num_layers || row.kv->kv_dim() != KV_DIM ||
                row.kv->max_seq_len() == 0u) {
                err = "batch forward row KV cache shape mismatch";
                return HM_OCR_ERR_INVALID;
            }
            if (row.kv->seq_len() > row.kv->max_seq_len()) {
                err = "KV cache sequence length exceeded";
                return HM_OCR_ERR_OOM;
            }
            if (static_cast<uint64_t>(row.kv->seq_len()) + 1ull > row.kv->max_seq_len()) {
                err = "KV cache sequence length exceeded";
                return HM_OCR_ERR_OOM;
            }
            if (std::find(seen_kv.begin(), seen_kv.end(), row.kv) != seen_kv.end()) {
                err = "batch forward rows must not share a KV cache";
                return HM_OCR_ERR_INVALID;
            }
            if (std::find(seen_ids.begin(), seen_ids.end(), row.row_id) != seen_ids.end()) {
                err = "batch forward duplicate row_id";
                return HM_OCR_ERR_INVALID;
            }
            seen_kv.push_back(row.kv);
            seen_ids.push_back(row.row_id);
            if (row.kv->seq_len() == 0u) {
                saw_prefill = true;
            } else {
                saw_decode = true;
            }
        }
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            err = "LLM forward cancelled by owner purge";
            return HM_OCR_ERR_CANCELLED;
        }
        // run_llm_forward selects its K-block accumulation order once from start_pos != 0.
        // One shared projection pass can preserve row-exact parity only when every row
        // selects the same order. Mixed prefill/decode positions fail closed.
        if (saw_prefill && saw_decode) {
            err = "batch forward cannot mix prefill and decode KV positions";
            return HM_OCR_ERR_UNSUPPORTED;
        }
        const bool decoding = saw_decode;
        std::vector<float> embeds(n_rows * H);
        ScrubOnExit wipe_embeds{embeds};
        std::vector<int32_t> pt(n_rows), ph(n_rows), pw(n_rows);
        std::vector<BatchTokenSpan> spans(n_rows);
        for (size_t i = 0; i < n_rows; ++i) {
            std::memcpy(embeds.data() + i * H, rows[i].input_embed,
                        static_cast<size_t>(H) * sizeof(float));
            pt[i] = rows[i].pos_t;
            ph[i] = rows[i].pos_h;
            pw[i] = rows[i].pos_w;
            spans[i] = {rows[i].kv, rows[i].kv->seq_len(), i, 1u};
        }
        return run_llm_grouped_forward(model, packed, spans.data(), n_rows, embeds.data(), n_rows,
                                       pt.data(), ph.data(), pw.data(), decoding, threads,
                                       cancel_flag, out_logits, stats, err);
    } catch (const std::bad_alloc &) {
        clear_output();
        err = "out of memory in batch LLM forward";
        return HM_OCR_ERR_OOM;
    } catch (const std::exception &e) {
        clear_output();
        err = e.what();
        return HM_OCR_ERR_MODEL;
    } catch (...) {
        clear_output();
        err = "batch LLM forward failed";
        return HM_OCR_ERR_MODEL;
    }
}

hm_ocr_status_t batch_decode_greedy_exact(const RecognitionModel &model,
                                          const PackedLlmWeights *packed, const Tokenizer &tok,
                                          const CropBatchDecodeRow *rows, size_t n_rows,
                                          int threads, const std::atomic<bool> *cancel_flag,
                                          std::chrono::steady_clock::time_point deadline,
                                          CropBatchDecodeResult *out_rows,
                                          CropBatchDecodeStats &stats, std::string &err,
                                          bool enable_speculative, uint32_t draft_k,
                                          const std::vector<int32_t> *owner_history) {
    stats = CropBatchDecodeStats{};
    if (!out_rows || n_rows == 0) {
        err = "invalid batch decode output arguments";
        return HM_OCR_ERR_INVALID;
    }
    for (size_t i = 0; i < n_rows; ++i) scrub_decoded_result(out_rows[i]);
    if (!model.is_loaded() || !rows) {
        err = "invalid batch decode arguments";
        return HM_OCR_ERR_INVALID;
    }
    try {
        const auto &c = model.config();
        const uint32_t H = c.hidden_size;
        const uint32_t NKV = c.num_key_value_heads;
        const uint32_t HD = c.head_dim;
        if (H == 0 || NKV == 0 || HD == 0 || c.vocab_size == 0) {
            err = "invalid model shape for batch decode";
            return HM_OCR_ERR_INVALID;
        }
        const uint32_t KV_DIM = NKV * HD;
        const size_t num_layers = model.llm_layers().size();
        if (num_layers == 0 || num_layers != c.num_hidden_layers) {
            err = "invalid model layer count for batch decode";
            return HM_OCR_ERR_MODEL;
        }
        hm_ocr_status_t pst = validate_packed_llm(model, packed, err);
        if (pst != HM_OCR_OK) return pst;

        const uint64_t owner = rows[0].owner_id;
        if (owner == 0u) {
            err = "batch decode requires a non-zero owner_id";
            return HM_OCR_ERR_INVALID;
        }
        std::vector<const KvCache *> seen_kv;
        std::vector<uint32_t> seen_ids;
        seen_kv.reserve(n_rows);
        seen_ids.reserve(n_rows);
        for (size_t i = 0; i < n_rows; ++i) {
            const auto &row = rows[i];
            if (row.owner_id != owner) {
                err = "mixed-owner batch decode rejected";
                return HM_OCR_ERR_INVALID;
            }
            if (!row.kv || row.kv->num_layers() != num_layers || row.kv->kv_dim() != KV_DIM ||
                row.kv->max_seq_len() == 0u) {
                err = "batch decode row KV cache shape mismatch";
                return HM_OCR_ERR_INVALID;
            }
            if (row.kv->seq_len() > row.kv->max_seq_len()) {
                err = "batch decode KV seq_len exceeds max_seq_len";
                return HM_OCR_ERR_INVALID;
            }
            if (std::find(seen_kv.begin(), seen_kv.end(), row.kv) != seen_kv.end()) {
                err = "batch decode rows must not share a KV cache";
                return HM_OCR_ERR_INVALID;
            }
            if (std::find(seen_ids.begin(), seen_ids.end(), row.row_id) != seen_ids.end()) {
                err = "batch decode duplicate row_id";
                return HM_OCR_ERR_INVALID;
            }
            if (row.max_new_tokens > 0u &&
                (row.first_token < 0 ||
                 static_cast<uint32_t>(row.first_token) >= c.vocab_size)) {
                err = "invalid first_token for decode";
                return HM_OCR_ERR_INVALID;
            }
            seen_kv.push_back(row.kv);
            seen_ids.push_back(row.row_id);
        }

        KvRollbackGuard guard;
        guard.committed = false;
        guard.entries.reserve(n_rows);
        for (size_t i = 0; i < n_rows; ++i) {
            guard.entries.push_back({rows[i].kv, rows[i].kv->seq_len()});
        }
        struct RowState {
            const CropBatchDecodeRow *spec = nullptr;
            std::vector<int32_t> tokens;
            bool active = false;
            bool done = false;
            bool hit_eos = false;
            bool hit_max_tokens = false;
            uint32_t steps = 0u;
            uint32_t spec_proposed = 0u;
            uint32_t spec_accepted = 0u;
            uint32_t init_seq_len = 0u;
            ~RowState() {
                if (!tokens.empty()) ::explicit_bzero(tokens.data(), tokens.size() * sizeof(int32_t));
            }
        };
        std::vector<RowState> state(n_rows);
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < n_rows; ++i) {
            state[i].spec = &rows[i];
            state[i].init_seq_len = rows[i].kv->seq_len();
            if (rows[i].max_new_tokens == 0u) {
                state[i].done = true;
            } else {
                state[i].tokens.push_back(rows[i].first_token);
                if (tok.is_eos(rows[i].first_token)) {
                    state[i].done = true;
                    state[i].hit_eos = true;
                } else if (state[i].tokens.size() >= rows[i].max_new_tokens) {
                    state[i].done = true;
                    state[i].hit_max_tokens = true;
                } else {
                    state[i].active = true;
                }
            }
        }

        auto rollback_all = [&]() {
            for (auto &s : state) {
                if (!s.spec || !s.spec->kv) continue;
                if (s.spec->kv->seq_len() > s.init_seq_len) {
                    s.spec->kv->rollback(s.init_seq_len);
                }
            }
        };
        auto fail_with = [&](hm_ocr_status_t st, std::string message) -> hm_ocr_status_t {
            rollback_all();
            stats = CropBatchDecodeStats{};
            err = std::move(message);
            return st;
        };

        CropBatchDecodeStats local_stats{};
        const uint32_t eff_draft_k =
            enable_speculative ? std::min<uint32_t>(draft_k, HM_OCR_MAX_SPEC_DRAFT_K) : 0u;
        const std::vector<int32_t> empty_history;
        const std::vector<int32_t> &history = owner_history ? *owner_history : empty_history;
        LosslessProposer proposer(tok);
        std::vector<std::vector<int32_t>> drafts;
        std::vector<int32_t> pt, ph, pw;
        std::vector<BatchTokenSpan> spans;
        std::vector<float> embeds;
        std::vector<float> logits;
        ScrubNestedInt32OnExit wipe_drafts{drafts};
        ScrubOnExit wipe_pt{pt};
        ScrubOnExit wipe_ph{ph};
        ScrubOnExit wipe_pw{pw};
        ScrubOnExit wipe_embeds{embeds};
        ScrubOnExit wipe_logits{logits};
        const size_t max_step_tokens = n_rows * (1u + static_cast<size_t>(eff_draft_k));
        drafts.reserve(n_rows);
        pt.reserve(max_step_tokens);
        ph.reserve(max_step_tokens);
        pw.reserve(max_step_tokens);
        while (true) {
            bool any_active = false;
            for (const auto &s : state) any_active = any_active || s.active;
            if (!any_active) break;
            if (std::chrono::steady_clock::now() >= deadline) {
                return fail_with(HM_OCR_ERR_TIMEOUT, "decode timed out");
            }
            if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
                return fail_with(HM_OCR_ERR_CANCELLED, "decode cancelled by owner purge");
            }

            std::vector<size_t> active_idx;
            active_idx.reserve(n_rows);
            bool saw_prefill = false;
            bool saw_decode = false;
            for (size_t i = 0; i < n_rows; ++i) {
                auto &s = state[i];
                if (!s.active) continue;
                if (s.spec->kv->seq_len() >= s.spec->kv->max_seq_len()) {
                    s.active = false;
                    s.done = true;
                    s.hit_max_tokens = true;
                    continue;
                }
                if (s.spec->kv->seq_len() == 0u) saw_prefill = true;
                else saw_decode = true;
                active_idx.push_back(i);
            }
            if (active_idx.empty()) break;
            if (saw_prefill && saw_decode) {
                return fail_with(HM_OCR_ERR_UNSUPPORTED,
                                 "batch decode cannot mix prefill and decode KV positions");
            }
            const bool decoding = saw_decode;

            const size_t n_active = active_idx.size();
            for (size_t j = n_active; j < drafts.size(); ++j) scrub_vec(drafts[j]);
            drafts.resize(n_active);
            spans.resize(n_active);
            scrub_vec(pt);
            scrub_vec(ph);
            scrub_vec(pw);
            size_t total_tokens = 0u;
            for (size_t j = 0; j < n_active; ++j) {
                const auto &s = state[active_idx[j]];
                const uint32_t start_pos = s.spec->kv->seq_len();
                const uint32_t rem_tokens =
                    s.spec->max_new_tokens - static_cast<uint32_t>(s.tokens.size());
                const uint32_t rem_kv = s.spec->kv->max_seq_len() - start_pos;
                const uint32_t max_k_now = std::min<uint32_t>(
                    {eff_draft_k, rem_tokens > 0u ? rem_tokens - 1u : 0u,
                     rem_kv > 0u ? rem_kv - 1u : 0u});
                scrub_vec(drafts[j]);
                if (eff_draft_k > 0u) drafts[j].reserve(eff_draft_k);
                if (max_k_now > 0u && !s.spec->disable_spec) {
                    proposer.propose(s.spec->task, s.tokens, history, max_k_now, drafts[j]);
                    if (drafts[j].size() > max_k_now) scrub_resize(drafts[j], max_k_now);
                }
                const uint32_t span_len = 1u + static_cast<uint32_t>(drafts[j].size());
                spans[j] = {s.spec->kv, start_pos, total_tokens, span_len};
                total_tokens += span_len;
            }

            scrub_resize(embeds, total_tokens * H);
            pt.reserve(total_tokens);
            ph.reserve(total_tokens);
            pw.reserve(total_tokens);
            for (size_t j = 0; j < n_active; ++j) {
                const auto &s = state[active_idx[j]];
                const auto &sp = spans[j];
                hm_ocr_status_t est = gather_decode_embedding(
                    model, s.tokens.back(), embeds.data() + sp.row_offset * H, err);
                if (est != HM_OCR_OK) return fail_with(est, err);
                const int32_t p0 = static_cast<int32_t>(sp.start_pos) + s.spec->rope_delta;
                pt.push_back(p0);
                ph.push_back(p0);
                pw.push_back(p0);
                for (uint32_t t = 0; t < static_cast<uint32_t>(drafts[j].size()); ++t) {
                    est = gather_decode_embedding(
                        model, drafts[j][t], embeds.data() + (sp.row_offset + 1u + t) * H, err);
                    if (est != HM_OCR_OK) return fail_with(est, err);
                    const int32_t pd =
                        static_cast<int32_t>(sp.start_pos + 1u + t) + s.spec->rope_delta;
                    pt.push_back(pd);
                    ph.push_back(pd);
                    pw.push_back(pd);
                }
            }

            CropBatchForwardStats fstats{};
            hm_ocr_status_t fst = run_llm_grouped_forward(
                model, packed, spans.data(), n_active, embeds.data(), total_tokens, pt.data(),
                ph.data(), pw.data(), decoding, threads, cancel_flag, logits, fstats, err);
            if (fst != HM_OCR_OK) return fail_with(fst, err);
            if (local_stats.weight_source_bytes_per_forward == 0u) {
                local_stats.weight_source_bytes_per_forward = fstats.weight_source_bytes;
            }
            const uint64_t per_forward = fstats.weight_source_bytes;
            ++local_stats.batch_forward_steps;
            local_stats.row_forward_steps += n_active;
            local_stats.batched_weight_bytes_read += per_forward;
            local_stats.baseline_weight_bytes_read += per_forward * n_active;

            for (size_t j = 0; j < n_active; ++j) {
                auto &s = state[active_idx[j]];
                const auto &sp = spans[j];
                const auto &draft = drafts[j];
                const uint32_t k = static_cast<uint32_t>(draft.size());
                s.steps += 1u;
                s.spec_proposed += k;

                uint32_t accepted_this_step = 0u;
                bool rejected = false;
                bool stopped = false;
                for (uint32_t t = 0; t < k; ++t) {
                    const float *lrow = logits.data() + (sp.row_offset + t) * c.vocab_size;
                    const int32_t target = argmax_logits_f32(lrow, c.vocab_size);
                    if (target < 0) {
                        return fail_with(HM_OCR_ERR_NUMERIC,
                                         "non-finite logits during batch decode");
                    }
                    if (target == draft[t]) {
                        s.tokens.push_back(target);
                        ++accepted_this_step;
                        ++s.spec_accepted;
                        if (tok.is_eos(target)) {
                            s.hit_eos = true;
                            s.spec->kv->rollback(sp.start_pos + 1u + accepted_this_step);
                            stopped = true;
                            break;
                        }
                        if (s.tokens.size() >= s.spec->max_new_tokens) {
                            s.hit_max_tokens = true;
                            s.spec->kv->rollback(sp.start_pos + 1u + accepted_this_step);
                            stopped = true;
                            break;
                        }
                    } else {
                        s.tokens.push_back(target);
                        s.spec->kv->rollback(sp.start_pos + 1u + accepted_this_step);
                        if (tok.is_eos(target)) {
                            s.hit_eos = true;
                            stopped = true;
                        } else if (s.tokens.size() >= s.spec->max_new_tokens) {
                            s.hit_max_tokens = true;
                            stopped = true;
                        }
                        rejected = true;
                        break;
                    }
                }
                if (stopped) {
                    s.active = false;
                    s.done = true;
                    continue;
                }
                if (!rejected) {
                    const float *brow = logits.data() + (sp.row_offset + k) * c.vocab_size;
                    const int32_t bonus = argmax_logits_f32(brow, c.vocab_size);
                    if (bonus < 0) {
                        return fail_with(HM_OCR_ERR_NUMERIC,
                                         "non-finite logits during batch decode");
                    }
                    s.tokens.push_back(bonus);
                    if (tok.is_eos(bonus)) {
                        s.hit_eos = true;
                        s.active = false;
                        s.done = true;
                    } else if (s.tokens.size() >= s.spec->max_new_tokens) {
                        s.hit_max_tokens = true;
                        s.active = false;
                        s.done = true;
                    }
                }
            }
        }
        for (auto &d : drafts) scrub_vec(d);

        const double elapsed_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count();
        for (size_t i = 0; i < n_rows; ++i) {
            auto &o = out_rows[i];
            o.tokens = std::move(state[i].tokens);
            o.hit_eos = state[i].hit_eos;
            o.hit_max_tokens = state[i].hit_max_tokens;
            o.forward_steps = state[i].steps;
            o.spec_proposed = state[i].spec_proposed;
            o.spec_accepted = state[i].spec_accepted;
            o.decode_ms = state[i].steps > 0u ? elapsed_ms : 0.0;
        }
        stats = local_stats;
        guard.committed = true;
        return HM_OCR_OK;
    } catch (const std::bad_alloc &) {
        for (size_t i = 0; i < n_rows; ++i) scrub_decoded_result(out_rows[i]);
        stats = CropBatchDecodeStats{};
        err = "out of memory in batch decode";
        return HM_OCR_ERR_OOM;
    } catch (const std::exception &e) {
        for (size_t i = 0; i < n_rows; ++i) scrub_decoded_result(out_rows[i]);
        stats = CropBatchDecodeStats{};
        err = e.what();
        return HM_OCR_ERR_MODEL;
    } catch (...) {
        for (size_t i = 0; i < n_rows; ++i) scrub_decoded_result(out_rows[i]);
        stats = CropBatchDecodeStats{};
        err = "batch decode failed";
        return HM_OCR_ERR_MODEL;
    }
}

namespace {

struct PreparedCrop {
    hm_ocr_task_t task = HM_OCR_TASK_OCR;
    uint32_t crop_flags = 0u;
    uint32_t max_new = 0u;
    int32_t rope_delta = 0;
    int32_t first_token = -1;
    uint32_t prompt_tokens = 0u;
    SmartResizeResult geom{};
    double vision_ms = 0.0;
    double prefill_ms = 0.0;
    std::unique_ptr<KvCache> kv;
};

hm_ocr_status_t prepare_crop_one(const CropBatchEngineView &engine,
                                 const hm_ocr_crop_input_t &crop,
                                 const std::atomic<bool> *cancel_flag,
                                 std::chrono::steady_clock::time_point deadline,
                                 std::unique_ptr<PreparedCrop> &out, std::string &err) {
    out.reset();
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
        err = "crop cancelled by owner purge";
        return HM_OCR_ERR_CANCELLED;
    }
    if (std::chrono::steady_clock::now() >= deadline) {
        err = "crop timed out before vision";
        return HM_OCR_ERR_TIMEOUT;
    }
    const auto &model = *engine.model;
    const auto &mc = model.config();

    std::vector<uint8_t> decoded_rgb;
    ScrubOnExit wipe_rgb{decoded_rgb};
    const uint8_t *rgb = crop.data;
    uint32_t src_w = crop.width;
    uint32_t src_h = crop.height;
    uint32_t src_stride = crop.stride_bytes ? crop.stride_bytes : (crop.width * 3u);
    if (crop.format == HM_OCR_PIXFMT_ENCODED) {
        hm_ocr_status_t st =
            decode_encoded_image_rgb8(crop.data, crop.data_len, decoded_rgb, src_w, src_h, err);
        if (st != HM_OCR_OK) return st;
        rgb = decoded_rgb.data();
        src_stride = src_w * 3u;
    }

    const uint32_t max_px =
        crop.max_pixels_override
            ? crop.max_pixels_override
            : (crop.task == HM_OCR_TASK_SPOTTING ? HM_OCR_SPOTTING_MAX_PIXELS : engine.max_pixels);
    const uint32_t min_px = std::min(engine.min_pixels, max_px);
    const uint32_t max_new = crop.max_new_tokens ? crop.max_new_tokens : engine.max_new_tokens;
    if (max_new > mc.max_position_embeddings) {
        err = "generation exceeds model context";
        return HM_OCR_ERR_INVALID;
    }
    const int threads = static_cast<int>(engine.threads_per_worker);

    VisionOutput vout{};
    hm_ocr_status_t st =
        run_vision_encoder(model, engine.packed_vision, rgb, src_w, src_h, src_stride, min_px,
                           max_px, threads, cancel_flag, vout, err, deadline);
    if (st != HM_OCR_OK) {
        if (!vout.visual_embeds.empty()) {
            ::explicit_bzero(vout.visual_embeds.data(),
                             vout.visual_embeds.size() * sizeof(float));
            vout.visual_embeds.clear();
        }
        return st;
    }
    if (std::chrono::steady_clock::now() >= deadline) {
        if (!vout.visual_embeds.empty()) {
            ::explicit_bzero(vout.visual_embeds.data(),
                             vout.visual_embeds.size() * sizeof(float));
        }
        err = "crop timed out after vision";
        return HM_OCR_ERR_TIMEOUT;
    }

    std::vector<int32_t> prompt_ids;
    st = engine.tokenizer->build_task_prompt(crop.task, vout.geom.num_visual_tokens, prompt_ids,
                                             err);
    if (st != HM_OCR_OK) {
        if (!vout.visual_embeds.empty()) {
            ::explicit_bzero(vout.visual_embeds.data(),
                             vout.visual_embeds.size() * sizeof(float));
        }
        return st;
    }
    std::vector<int32_t> pos_t, pos_h, pos_w;
    int32_t rope_delta = 0;
    st = build_mrope_positions(prompt_ids, mc.image_token_id, vout.geom.merged_h,
                               vout.geom.merged_w, pos_t, pos_h, pos_w, rope_delta, err);
    if (st != HM_OCR_OK) {
        if (!vout.visual_embeds.empty()) {
            ::explicit_bzero(vout.visual_embeds.data(),
                             vout.visual_embeds.size() * sizeof(float));
        }
        return st;
    }

    std::vector<float> pref_embeds;
    ScrubOnExit wipe_pref{pref_embeds};
    st = gather_input_embeddings(model, prompt_ids.data(),
                                 static_cast<uint32_t>(prompt_ids.size()),
                                 vout.visual_embeds.data(), vout.geom.num_visual_tokens,
                                 pref_embeds, err);
    if (!vout.visual_embeds.empty()) {
        ::explicit_bzero(vout.visual_embeds.data(), vout.visual_embeds.size() * sizeof(float));
        vout.visual_embeds.clear();
    }
    if (st != HM_OCR_OK) return st;

    const uint32_t kv_dim = mc.num_key_value_heads * mc.head_dim;
    if (prompt_ids.size() > mc.max_position_embeddings - max_new) {
        err = "prompt and generation exceed model context";
        return HM_OCR_ERR_INVALID;
    }
    const uint32_t max_seq = static_cast<uint32_t>(prompt_ids.size()) + max_new;
    auto kv = std::make_unique<KvCache>();
    if (!kv->init(mc.num_hidden_layers, max_seq, kv_dim)) {
        err = "failed to allocate per-crop KV cache";
        return HM_OCR_ERR_OOM;
    }
    LlmWorkspace ws;
    const auto t_pref0 = std::chrono::steady_clock::now();
    std::vector<float> pref_logits;
    ScrubOnExit wipe_logits{pref_logits};
    st = run_llm_forward(model, engine.packed_llm, *kv, ws, pref_embeds.data(),
                         static_cast<uint32_t>(prompt_ids.size()), pos_t.data(), pos_h.data(),
                         pos_w.data(), 1, threads, cancel_flag, pref_logits, err);
    if (!pref_embeds.empty()) {
        ::explicit_bzero(pref_embeds.data(), pref_embeds.size() * sizeof(float));
        pref_embeds.clear();
    }
    if (st != HM_OCR_OK) return st;
    const auto t_pref1 = std::chrono::steady_clock::now();

    const int32_t first_tok = argmax_logits_f32(pref_logits.data(), mc.vocab_size);
    if (!pref_logits.empty()) {
        ::explicit_bzero(pref_logits.data(), pref_logits.size() * sizeof(float));
        pref_logits.clear();
    }
    if (first_tok < 0) {
        err = "non-finite prefill logits";
        return HM_OCR_ERR_NUMERIC;
    }

    if (engine.dram_cap_gbps > 0.0f) {
        pace_dram_bytes(static_cast<double>(model.info().payload_bytes), engine.dram_cap_gbps,
                        cancel_flag, deadline);
    }
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
        err = "crop cancelled by owner purge";
        return HM_OCR_ERR_CANCELLED;
    }
    if (std::chrono::steady_clock::now() >= deadline) {
        err = "crop timed out before decode";
        return HM_OCR_ERR_TIMEOUT;
    }

    auto prep = std::make_unique<PreparedCrop>();
    prep->task = crop.task;
    prep->crop_flags = crop.flags;
    prep->max_new = max_new;
    prep->rope_delta = rope_delta;
    prep->first_token = first_tok;
    prep->prompt_tokens = static_cast<uint32_t>(prompt_ids.size());
    prep->geom = vout.geom;
    prep->vision_ms = vout.elapsed_ms;
    prep->prefill_ms =
        std::chrono::duration<double, std::milli>(t_pref1 - t_pref0).count();
    prep->kv = std::move(kv);
    out = std::move(prep);
    return HM_OCR_OK;
}

void scrub_result_item(CropBatchResultItem &it) {
    scrub_string(it.text);
    scrub_vec(it.tokens);
    ::explicit_bzero(&it.stats, sizeof(it.stats));
    ::explicit_bzero(&it.region, sizeof(it.region));
    it.has_region = false;
}

struct ItemScrubGuard {
    std::vector<CropBatchResultItem> &items;
    ~ItemScrubGuard() {
        for (auto &it : items) scrub_result_item(it);
    }
};

struct DecodedScrubGuard {
    std::vector<CropBatchDecodeResult> &rows;
    ~DecodedScrubGuard() {
        for (auto &r : rows) {
            if (!r.tokens.empty()) {
                ::explicit_bzero(r.tokens.data(), r.tokens.size() * sizeof(int32_t));
                r.tokens.clear();
            }
            r.hit_eos = false;
            r.hit_max_tokens = false;
            r.forward_steps = 0u;
            r.decode_ms = 0.0;
        }
    }
};

} // namespace

hm_ocr_status_t run_crop_batch_greedy(const CropBatchEngineView &engine, uint64_t owner_id,
                                      const hm_ocr_crop_input_t *crops, size_t n_crops,
                                      const hm_ocr_layout_region_t *regions_opt,
                                      const std::vector<std::vector<uint32_t>> &groups,
                                      std::chrono::steady_clock::time_point deadline,
                                      std::atomic<bool> *cancel_flag,
                                      std::vector<CropBatchResultItem> &out_items,
                                      std::string &err, CropBatchRequestStats *stats) {
    for (auto &it : out_items) scrub_result_item(it);
    out_items.clear();
    if (stats) *stats = CropBatchRequestStats{};
    try {
        if (!engine.model || !engine.model->is_loaded() || !engine.tokenizer ||
            !engine.tokenizer->is_loaded()) {
            err = "invalid batch OCR engine view";
            return HM_OCR_ERR_INVALID;
        }
        if (engine.max_new_tokens == 0u || engine.min_pixels == 0u ||
            engine.max_pixels < engine.min_pixels || engine.worker_slots == 0u ||
            engine.threads_per_worker == 0u) {
            err = "invalid batch OCR engine parameters";
            return HM_OCR_ERR_INVALID;
        }
        if (owner_id == 0u) {
            err = "batch OCR requires a non-zero owner_id";
            return HM_OCR_ERR_INVALID;
        }
        if (!crops || n_crops == 0u) {
            err = "invalid batch OCR crop arguments";
            return HM_OCR_ERR_INVALID;
        }
        if (groups.empty()) {
            err = "empty crop batch plan";
            return HM_OCR_ERR_INVALID;
        }
        for (size_t i = 0; i < n_crops; ++i) {
            hm_ocr_status_t vst = validate_crop_input(crops[i], err);
            if (vst != HM_OCR_OK) return vst;
        }
        std::vector<uint8_t> covered(n_crops, 0u);
        for (const auto &group : groups) {
            if (group.empty()) {
                err = "empty crop batch group";
                return HM_OCR_ERR_INVALID;
            }
            for (uint32_t idx : group) {
                if (idx >= n_crops || covered[idx] != 0u) {
                    err = "malformed crop batch groups";
                    return HM_OCR_ERR_INVALID;
                }
                covered[idx] = 1u;
            }
        }
        for (uint8_t v : covered) {
            if (v == 0u) {
                err = "crop batch groups do not cover every crop";
                return HM_OCR_ERR_INVALID;
            }
        }
        hm_ocr_status_t pst = validate_packed_llm(*engine.model, engine.packed_llm, err);
        if (pst != HM_OCR_OK) return pst;

        std::vector<CropBatchResultItem> local(n_crops);
        ItemScrubGuard guard{local};
        std::atomic<bool> local_cancel{false};
        std::atomic<bool> *effective_cancel = cancel_flag ? cancel_flag : &local_cancel;
        std::mutex err_mu;
        hm_ocr_status_t first_err = HM_OCR_OK;
        std::string first_msg;
        auto fail = [&](hm_ocr_status_t st, std::string msg) {
            std::lock_guard<std::mutex> lock(err_mu);
            if (first_err == HM_OCR_OK) {
                first_err = st;
                first_msg = std::move(msg);
            }
            effective_cancel->store(true, std::memory_order_release);
        };
        auto check_first = [&]() -> bool {
            std::lock_guard<std::mutex> lock(err_mu);
            return first_err != HM_OCR_OK;
        };

        CropBatchRequestStats acc{};
        const auto &mc = engine.model->config();
        const double decode_step_bytes =
            static_cast<double>(mc.num_hidden_layers) *
                (2.0 * mc.num_attention_heads * mc.head_dim * mc.hidden_size +
                 2.0 * mc.num_key_value_heads * mc.head_dim * mc.hidden_size +
                 3.0 * mc.intermediate_size * mc.hidden_size) *
                2.0 +
            static_cast<double>(mc.vocab_size) * mc.hidden_size * 2.0;

        for (const auto &group : groups) {
            if (check_first()) break;
            if (effective_cancel->load(std::memory_order_acquire)) {
                fail(HM_OCR_ERR_CANCELLED, "crop cancelled by owner purge");
                break;
            }
            const size_t gsz = group.size();
            std::vector<std::unique_ptr<PreparedCrop>> preps(gsz);
            std::atomic<size_t> next_idx{0};
            const size_t nthreads =
                std::min<size_t>(gsz, static_cast<size_t>(std::max(1u, engine.worker_slots)));
            auto prep_worker = [&]() {
                for (;;) {
                    if (effective_cancel->load(std::memory_order_acquire)) return;
                    const size_t j = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (j >= gsz) return;
                    try {
                        std::string lerr;
                        std::unique_ptr<PreparedCrop> prep;
                        const hm_ocr_status_t st = prepare_crop_one(
                            engine, crops[group[j]], effective_cancel, deadline, prep, lerr);
                        if (st != HM_OCR_OK) {
                            fail(st, lerr.empty() ? "crop preparation failed" : lerr);
                            return;
                        }
                        preps[j] = std::move(prep);
                    } catch (const std::bad_alloc &) {
                        fail(HM_OCR_ERR_OOM, "out of memory in crop preparation");
                        return;
                    } catch (...) {
                        fail(HM_OCR_ERR_MODEL, "crop preparation failed");
                        return;
                    }
                }
            };
            {
                auto lease = hm::ocr_pool::acquire_slot(hm::ocr_pool::PoolRole::CropPrep,
                                                        static_cast<uint32_t>(nthreads));
                lease.parallel_for(static_cast<int>(nthreads), [&](int, int, int) { prep_worker(); });
            }
            if (check_first()) break;
            if (effective_cancel->load(std::memory_order_acquire)) {
                fail(HM_OCR_ERR_CANCELLED, "crop cancelled by owner purge");
                break;
            }
            bool missing = false;
            for (const auto &p : preps) missing = missing || !p;
            if (missing) {
                fail(HM_OCR_ERR_MODEL, "crop preparation incomplete");
                break;
            }

            std::vector<CropBatchDecodeRow> drow(gsz);
            for (size_t j = 0; j < gsz; ++j) {
                auto &r = drow[j];
                r.owner_id = owner_id;
                r.row_id = group[j];
                r.kv = preps[j]->kv.get();
                r.first_token = preps[j]->first_token;
                r.rope_delta = preps[j]->rope_delta;
                r.max_new_tokens = preps[j]->max_new;
                r.task = preps[j]->task;
                r.disable_spec = (preps[j]->crop_flags & HM_OCR_CROP_FLAG_DISABLE_SPEC) != 0u;
            }
            std::vector<CropBatchDecodeResult> decoded(gsz);
            DecodedScrubGuard decoded_guard{decoded};
            CropBatchDecodeStats dstat{};
            std::string derr;
            const hm_ocr_status_t dst = batch_decode_greedy_exact(
                *engine.model, engine.packed_llm, *engine.tokenizer, drow.data(), gsz,
                static_cast<int>(engine.threads_per_worker), effective_cancel, deadline,
                decoded.data(), dstat, derr, engine.enable_speculative,
                engine.speculative_draft_k, engine.owner_history);
            if (dst != HM_OCR_OK) {
                fail(dst, derr.empty() ? "crop batch decode failed" : derr);
                break;
            }
            ++acc.batch_groups;
            acc.batch_forward_steps += dstat.batch_forward_steps;
            acc.row_forward_steps += dstat.row_forward_steps;
            if (acc.weight_source_bytes_per_forward == 0u) {
                acc.weight_source_bytes_per_forward = dstat.weight_source_bytes_per_forward;
            }
            acc.batched_weight_bytes_read += dstat.batched_weight_bytes_read;
            acc.baseline_weight_bytes_read += dstat.baseline_weight_bytes_read;

            if (engine.dram_cap_gbps > 0.0f && dstat.batch_forward_steps > 0u) {
                pace_dram_bytes(decode_step_bytes *
                                    static_cast<double>(dstat.batch_forward_steps),
                                engine.dram_cap_gbps, effective_cancel, deadline);
            }
            if (effective_cancel->load(std::memory_order_acquire)) {
                fail(HM_OCR_ERR_CANCELLED, "crop cancelled by owner purge");
                break;
            }

            for (size_t j = 0; j < gsz; ++j) {
                if (check_first()) break;
                const uint32_t idx = group[j];
                auto &prep = *preps[j];
                if (effective_cancel->load(std::memory_order_acquire)) {
                    fail(HM_OCR_ERR_CANCELLED, "crop cancelled by owner purge");
                    break;
                }
                std::vector<int32_t> content = decoded[j].tokens;
                ScrubOnExit wipe_content{content};
                while (!content.empty() && engine.tokenizer->is_eos(content.back())) {
                    content.pop_back();
                }
                const bool hit_rep = truncate_repetitive_tokens(content);
                const bool skip_special =
                    !Tokenizer::task_preserves_special_tokens(prep.task);
                std::string text = engine.tokenizer->decode(content, skip_special);
                if (prep.task == HM_OCR_TASK_TABLE &&
                    (prep.crop_flags & HM_OCR_CROP_FLAG_CONVERT_OTSL_HTML) != 0u) {
                    std::string html = convert_otsl_to_html(text);
                    scrub_string(text);
                    text = std::move(html);
                }
                auto &item = local[idx];
                item.text = std::move(text);
                item.tokens = std::move(decoded[j].tokens);
                auto &s = item.stats;
                s = hm_ocr_crop_stats_t{};
                s.status = HM_OCR_OK;
                s.resized_width = prep.geom.resized_w;
                s.resized_height = prep.geom.resized_h;
                s.grid_h = prep.geom.grid_h;
                s.grid_w = prep.geom.grid_w;
                s.visual_tokens = prep.geom.num_visual_tokens;
                s.prompt_tokens = prep.prompt_tokens;
                s.generated_tokens = static_cast<uint32_t>(item.tokens.size());
                s.spec_proposed = decoded[j].spec_proposed;
                s.spec_accepted = decoded[j].spec_accepted;
                s.spec_verify_steps = decoded[j].forward_steps;
                s.hit_eos = decoded[j].hit_eos ? 1u : 0u;
                s.hit_max_tokens = decoded[j].hit_max_tokens ? 1u : 0u;
                s.hit_repetition_guard = hit_rep ? 1u : 0u;
                s.vision_ms = prep.vision_ms;
                s.prefill_ms = prep.prefill_ms;
                s.decode_ms = decoded[j].decode_ms;
                if (regions_opt) {
                    item.has_region = true;
                    item.region = regions_opt[idx];
                    item.region.rectified_rgb = nullptr;
                } else {
                    item.has_region = false;
                    item.region = hm_ocr_layout_region_t{};
                }
                preps[j].reset();
            }
        }

        if (first_err == HM_OCR_OK && effective_cancel->load(std::memory_order_acquire)) {
            fail(HM_OCR_ERR_CANCELLED, "owner cancelled before publication");
        }
        if (first_err == HM_OCR_OK && std::chrono::steady_clock::now() >= deadline) {
            fail(HM_OCR_ERR_TIMEOUT, "request timed out");
        }
        if (first_err != HM_OCR_OK) {
            err = first_msg.empty() ? "crop batch execution failed" : first_msg;
            if (stats) *stats = CropBatchRequestStats{};
            return first_err;
        }
        out_items.resize(n_crops);
        for (size_t i = 0; i < n_crops; ++i) out_items[i] = std::move(local[i]);
        if (stats) *stats = acc;
        return HM_OCR_OK;
    } catch (const std::bad_alloc &) {
        for (auto &it : out_items) scrub_result_item(it);
        out_items.clear();
        if (stats) *stats = CropBatchRequestStats{};
        err = "out of memory in crop batch execution";
        return HM_OCR_ERR_OOM;
    } catch (const std::exception &e) {
        for (auto &it : out_items) scrub_result_item(it);
        out_items.clear();
        if (stats) *stats = CropBatchRequestStats{};
        err = e.what();
        return HM_OCR_ERR_MODEL;
    } catch (...) {
        for (auto &it : out_items) scrub_result_item(it);
        out_items.clear();
        if (stats) *stats = CropBatchRequestStats{};
        err = "crop batch execution failed";
        return HM_OCR_ERR_MODEL;
    }
}

} // namespace hm::ocr
