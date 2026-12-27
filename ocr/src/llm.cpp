#include "llm.hpp"
#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__AVX512BF16__) && defined(__AVX512F__) && defined(__AVX512VL__)
#include <immintrin.h>
#define HM_OCR_HAS_AVX512BF16 1
#else
#define HM_OCR_HAS_AVX512BF16 0
#endif

namespace hm::ocr {

using kernels::round_bf16;

namespace {

#if HM_OCR_HAS_AVX512BF16
__m512 load_bf16x16(const uint16_t *p) {
    const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p));
    return _mm512_cvtpbh_ps(reinterpret_cast<__m256bh>(v));
}

// Adjacent query heads in the same group share each widened K/V vector.
// Keep the two FMA chains per dot and high-first value order of the generic kernels.
bool attention_pair_128(const float *q, const uint16_t *keys, const uint16_t *values,
                        size_t stride, uint32_t len, float scale, float *scores, float *out) {
    float *other = scores + len;
    for (uint32_t p = 0; p < len; ++p) {
        __m512 a[2]{}, b[2]{};
        for (int i = 0; i < 8; ++i) {
            const __m512 k = load_bf16x16(keys + p * stride + 16 * i);
            a[i % 2] = _mm512_fmadd_ps(_mm512_loadu_ps(q + 16 * i), k, a[i % 2]);
            b[i % 2] = _mm512_fmadd_ps(_mm512_loadu_ps(q + 128 + 16 * i), k, b[i % 2]);
        }
        scores[p] = _mm512_reduce_add_ps(_mm512_add_ps(a[0], a[1]));
        other[p] = _mm512_reduce_add_ps(_mm512_add_ps(b[0], b[1]));
    }
    if (!kernels::attention_probabilities(scores, len, scale, true) ||
        !kernels::attention_probabilities(other, len, scale, true)) return false;

    __m512 a[8]{}, b[8]{};
    for (uint32_t step = 0; step < len; ++step) {
        const uint32_t p = (step ^ 1u) < len ? (step ^ 1u) : step;
        const __m512 x = _mm512_set1_ps(scores[p]);
        const __m512 y = _mm512_set1_ps(other[p]);
        for (int i = 0; i < 8; ++i) {
            const __m512 v = load_bf16x16(values + p * stride + 16 * i);
            a[i] = _mm512_fmadd_ps(x, v, a[i]);
            b[i] = _mm512_fmadd_ps(y, v, b[i]);
        }
    }
    for (int i = 0; i < 8; ++i) {
        _mm512_storeu_ps(out + 16 * i, a[i]);
        _mm512_storeu_ps(out + 128 + 16 * i, b[i]);
    }
    return true;
}
#endif

template <typename T>
void scrub_vec(std::vector<T> &v) {
    if (!v.empty()) ::explicit_bzero(v.data(), v.size() * sizeof(T));
}

void run_linear_no_bias(const uint16_t *a_bf16, const uint32_t *ap_m12, const uint16_t *raw_w,
                        const std::vector<uint16_t> *packed_w, float *out, int m, int n, int k,
                        int threads, bool decoding) {
    if (packed_w && !packed_w->empty() && ap_m12) {
        kernels::matmul_bf16_packed_n32(ap_m12, packed_w->data(), nullptr, out, m, n, k, threads, decoding);
    } else {
        kernels::matmul_bf16_direct(a_bf16, raw_w, nullptr, out, m, n, k, threads, decoding);
    }
    kernels::round_bf16_inplace(out, static_cast<size_t>(m) * n);
}

} // namespace

void PackedLlmWeights::build(const RecognitionModel &model) {
    clear();
    const auto &c = model.config();
    const int lh = static_cast<int>(c.hidden_size);
    const int li = static_cast<int>(c.intermediate_size);
    const int lq = static_cast<int>(c.num_attention_heads * c.head_dim);
    const int lkv = static_cast<int>(c.num_key_value_heads * c.head_dim);
    const int lv = static_cast<int>(c.vocab_size);

    auto pack_one = [](const Bf16TensorView &v, int n, int k, std::vector<uint16_t> &dst) {
        dst.resize(kernels::packed_bf16_elems_n32k2(n, k));
        kernels::pack_bf16_n32k2(v.data, dst.data(), n, k);
    };

    layers.resize(model.llm_layers().size());
    for (size_t i = 0; i < model.llm_layers().size(); ++i) {
        const auto &src = model.llm_layers()[i];
        auto &dst = layers[i];
        pack_one(src.q_w, lq, lh, dst.q_w);
        pack_one(src.k_w, lkv, lh, dst.k_w);
        pack_one(src.v_w, lkv, lh, dst.v_w);
        pack_one(src.o_w, lh, lq, dst.o_w);
        pack_one(src.gate_w, li, lh, dst.gate_w);
        pack_one(src.up_w, li, lh, dst.up_w);
        pack_one(src.down_w, lh, li, dst.down_w);
    }
    pack_one(model.lm_head_w(), lv, lh, lm_head_w);
    enabled = true;
}

void PackedLlmWeights::clear() {
    enabled = false;
    layers.clear();
    lm_head_w.clear();
}

bool KvCache::init(uint32_t num_layers, uint32_t max_seq_len, uint32_t kv_dim) {
    scrub_and_release();
    if (num_layers == 0 || max_seq_len == 0 || kv_dim == 0) return false;
    const size_t total =
        static_cast<size_t>(num_layers) * static_cast<size_t>(max_seq_len) * kv_dim;
    k_data_.assign(total, 0u);
    v_data_.assign(total, 0u);
    num_layers_ = num_layers;
    max_seq_len_ = max_seq_len;
    kv_dim_ = kv_dim;
    seq_len_ = 0;
    return true;
}

void KvCache::reset() {
    scrub_vec(k_data_);
    scrub_vec(v_data_);
    seq_len_ = 0;
}

void KvCache::rollback(uint32_t new_seq_len) {
    if (new_seq_len >= seq_len_) return;
    const uint32_t tail = seq_len_ - new_seq_len;
    const size_t tail_bytes = static_cast<size_t>(tail) * kv_dim_ * sizeof(uint16_t);
    for (uint32_t l = 0; l < num_layers_; ++l) {
        ::explicit_bzero(k_ptr(l, new_seq_len), tail_bytes);
        ::explicit_bzero(v_ptr(l, new_seq_len), tail_bytes);
    }
    seq_len_ = new_seq_len;
}

void KvCache::scrub_and_release() {
    scrub_vec(k_data_);
    scrub_vec(v_data_);
    k_data_.clear();
    v_data_.clear();
    num_layers_ = 0;
    max_seq_len_ = 0;
    kv_dim_ = 0;
    seq_len_ = 0;
}

void LlmWorkspace::ensure_capacity(uint32_t max_batch, uint32_t max_seq, const ModelConfig &cfg,
                                   bool use_packed) {
    const size_t B = max_batch;
    const size_t H = cfg.hidden_size;
    const size_t I = cfg.intermediate_size;
    const size_t Q = static_cast<size_t>(cfg.num_attention_heads) * cfg.head_dim;
    const size_t KV = static_cast<size_t>(cfg.num_key_value_heads) * cfg.head_dim;
    const size_t max_k = std::max({H, I, Q});

    if (hidden.size() < B * H) hidden.resize(B * H);
    if (norm_f32.size() < B * H) norm_f32.resize(B * H);
    if (q_buf.size() < B * Q) q_buf.resize(B * Q);
    if (k_buf.size() < B * KV) k_buf.resize(B * KV);
    if (v_buf.size() < B * KV) v_buf.resize(B * KV);
    if (attn_out.size() < B * Q) attn_out.resize(B * Q);
    if (proj_buf.size() < B * H) proj_buf.resize(B * H);
    if (gate_buf.size() < B * I) gate_buf.resize(B * I);
    if (up_buf.size() < B * I) up_buf.resize(B * I);
    size_t score_count = max_seq;
#if HM_OCR_HAS_AVX512BF16
    if (cfg.head_dim == 128) score_count *= 2;
#endif
    if (scores.size() < score_count) scores.resize(score_count);
    if (final_norm.size() < B * H) final_norm.resize(B * H);
    if (act_bf16.size() < B * max_k) act_bf16.resize(B * max_k);
    if (use_packed) {
        const size_t need =
            kernels::packed_a_u32_elems_m12k2(static_cast<int>(B), static_cast<int>(max_k));
        if (ap_buf.size() < need) ap_buf.resize(need);
    }
}

void MropeTable::build(uint32_t num_tokens, uint32_t hd,
                       const std::array<uint32_t, 3> &mrope_section, double theta,
                       const int32_t *pos_t, const int32_t *pos_h, const int32_t *pos_w,
                       bool bf16) {
    const uint32_t half_dim = hd / 2u;
    const uint32_t sec0 = mrope_section[0];
    const uint32_t sec01 = sec0 + mrope_section[1];
    if (head_dim != hd || rope_theta != theta || inv_freq.size() != half_dim) {
        head_dim = hd;
        rope_theta = theta;
        inv_freq.resize(half_dim);
        for (uint32_t k = 0; k < half_dim; ++k) {
            inv_freq[k] = 1.0f / std::pow(static_cast<float>(theta), float(2u * k) / hd);
        }
    }
    const size_t need = static_cast<size_t>(num_tokens) * half_dim;
    if (cos_tbl.size() < need) cos_tbl.resize(need);
    if (sin_tbl.size() < need) sin_tbl.resize(need);
    for (uint32_t s = 0; s < num_tokens; ++s) {
        const size_t off = static_cast<size_t>(s) * half_dim;
        for (uint32_t k = 0; k < half_dim; ++k) {
            const int32_t coord = (k < sec0) ? pos_t[s] : ((k < sec01) ? pos_h[s] : pos_w[s]);
            const float angle = static_cast<float>(coord) * inv_freq[k];
            cos_tbl[off + k] = bf16 ? round_bf16(std::cos(angle)) : std::cos(angle);
            sin_tbl[off + k] = bf16 ? round_bf16(std::sin(angle)) : std::sin(angle);
        }
    }
}

void MropeTable::scrub() {
    scrub_vec(cos_tbl);
    scrub_vec(sin_tbl);
}

void LlmWorkspace::scrub() {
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

hm_ocr_status_t build_mrope_positions(const std::vector<int32_t> &prompt_ids,
                                      uint32_t image_token_id, uint32_t merged_h,
                                      uint32_t merged_w, std::vector<int32_t> &pos_t,
                                      std::vector<int32_t> &pos_h, std::vector<int32_t> &pos_w,
                                      int32_t &rope_delta, std::string &err) {
    const size_t S = prompt_ids.size();
    pos_t.assign(S, 0);
    pos_h.assign(S, 0);
    pos_w.assign(S, 0);

    const uint32_t expected_v = merged_h * merged_w;
    int32_t cur_max = -1;
    size_t img_spans = 0;

    size_t i = 0;
    while (i < S) {
        if (static_cast<uint32_t>(prompt_ids[i]) != image_token_id) {
            const int32_t p = cur_max + 1;
            pos_t[i] = p;
            pos_h[i] = p;
            pos_w[i] = p;
            cur_max = p;
            ++i;
            continue;
        }
        if (expected_v == 0 || i + expected_v > S) {
            err = "image placeholder token count does not match visual grid";
            return HM_OCR_ERR_INVALID;
        }
        for (uint32_t k = 0; k < expected_v; ++k) {
            if (static_cast<uint32_t>(prompt_ids[i + k]) != image_token_id) {
                err = "non-contiguous image placeholder tokens";
                return HM_OCR_ERR_INVALID;
            }
        }
        const int32_t st_idx = cur_max + 1;
        for (uint32_t mh = 0; mh < merged_h; ++mh) {
            for (uint32_t mw = 0; mw < merged_w; ++mw) {
                const size_t idx = i + static_cast<size_t>(mh) * merged_w + mw;
                pos_t[idx] = st_idx;
                pos_h[idx] = st_idx + static_cast<int32_t>(mh);
                pos_w[idx] = st_idx + static_cast<int32_t>(mw);
            }
        }
        const int32_t max_dim =
            static_cast<int32_t>(std::max<uint32_t>(1u, std::max(merged_h, merged_w)));
        cur_max = st_idx + max_dim - 1;
        i += expected_v;
        ++img_spans;
    }

    if (expected_v > 0 && img_spans == 0) {
        err = "visual grid provided without image placeholder tokens in prompt";
        return HM_OCR_ERR_INVALID;
    }
    rope_delta = (cur_max + 1) - static_cast<int32_t>(S);
    return HM_OCR_OK;
}

void apply_mrope_3d_with_table(float *qk, uint32_t num_tokens, uint32_t num_heads,
                               uint32_t head_dim, const MropeTable &table, bool bf16) {
    const uint32_t half_dim = head_dim / 2u;
    const uint32_t total_dim = num_heads * head_dim;
    for (uint32_t s = 0; s < num_tokens; ++s) {
        const float *cos_v = table.cos_tbl.data() + static_cast<size_t>(s) * half_dim;
        const float *sin_v = table.sin_tbl.data() + static_cast<size_t>(s) * half_dim;
        float *row = qk + static_cast<size_t>(s) * total_dim;
        for (uint32_t h = 0; h < num_heads; ++h) {
            float *v = row + static_cast<size_t>(h) * head_dim;
            for (uint32_t k = 0; k < half_dim; ++k) {
                const float x1 = v[k];
                const float x2 = v[k + half_dim];
                if (bf16) {
                    v[k] = round_bf16(round_bf16(x1 * cos_v[k]) - round_bf16(x2 * sin_v[k]));
                    v[k + half_dim] = round_bf16(round_bf16(x2 * cos_v[k]) + round_bf16(x1 * sin_v[k]));
                } else {
                    v[k] = x1 * cos_v[k] - x2 * sin_v[k];
                    v[k + half_dim] = x2 * cos_v[k] + x1 * sin_v[k];
                }
            }
        }
    }
}

void apply_mrope_3d_inplace(float *qk, uint32_t num_tokens, uint32_t num_heads, uint32_t head_dim,
                            const std::array<uint32_t, 3> &mrope_section, double rope_theta,
                            const int32_t *pos_t, const int32_t *pos_h, const int32_t *pos_w,
                            bool bf16) {
    MropeTable table;
    table.build(num_tokens, head_dim, mrope_section, rope_theta, pos_t, pos_h, pos_w, bf16);
    apply_mrope_3d_with_table(qk, num_tokens, num_heads, head_dim, table, bf16);
}

hm_ocr_status_t gather_input_embeddings(const RecognitionModel &model, const int32_t *token_ids,
                                        uint32_t num_tokens, const float *visual_embeds,
                                        uint32_t num_visual_tokens,
                                        std::vector<float> &out_embeds, std::string &err) {
    if (!model.is_loaded() || !token_ids || num_tokens == 0) {
        err = "invalid arguments to gather_input_embeddings";
        return HM_OCR_ERR_INVALID;
    }
    const auto &c = model.config();
    const uint32_t H = c.hidden_size;
    out_embeds.resize(static_cast<size_t>(num_tokens) * H);

    uint32_t vis_used = 0;
    for (uint32_t i = 0; i < num_tokens; ++i) {
        const int32_t tid = token_ids[i];
        if (tid < 0 || static_cast<uint32_t>(tid) >= c.vocab_size) {
            err = "token ID out of vocab bounds: " + std::to_string(tid);
            return HM_OCR_ERR_INVALID;
        }
        float *dst = out_embeds.data() + static_cast<size_t>(i) * H;
        if (static_cast<uint32_t>(tid) == c.image_token_id) {
            if (!visual_embeds || vis_used >= num_visual_tokens) {
                err = "image placeholder exceeds provided visual_embeds";
                return HM_OCR_ERR_INVALID;
            }
            std::memcpy(dst, visual_embeds + static_cast<size_t>(vis_used) * H, H * sizeof(float));
            ++vis_used;
        } else {
            const uint16_t *row =
                model.embed_tokens_w().data + static_cast<size_t>(tid) * H;
            kernels::bf16_to_f32_vec(row, dst, H);
        }
    }
    if (vis_used != num_visual_tokens) {
        err = "unused visual embeddings remaining after prompt splice";
        return HM_OCR_ERR_INVALID;
    }
    return HM_OCR_OK;
}

hm_ocr_status_t run_llm_forward(const RecognitionModel &model, const PackedLlmWeights *packed,
                                KvCache &kv, LlmWorkspace &ws, const float *input_embeds,
                                uint32_t num_tokens, const int32_t *pos_t, const int32_t *pos_h,
                                const int32_t *pos_w, uint32_t logits_rows, int threads,
                                const std::atomic<bool> *cancel_flag,
                                std::vector<float> &out_logits, std::string &err) {
    if (!model.is_loaded() || !input_embeds || num_tokens == 0 || !pos_t || !pos_h || !pos_w ||
        logits_rows == 0 || logits_rows > num_tokens) {
        err = "invalid arguments to run_llm_forward";
        return HM_OCR_ERR_INVALID;
    }

    const auto &c = model.config();
    const uint32_t start_pos = kv.seq_len();
    // Verification starts from an existing prompt cache, like greedy decoding.
    const bool decoding = start_pos != 0;
    if (start_pos + num_tokens > kv.max_seq_len()) {
        err = "KV cache sequence length exceeded";
        return HM_OCR_ERR_OOM;
    }

    const uint32_t B = num_tokens;
    const uint32_t H = c.hidden_size;
    const uint32_t I = c.intermediate_size;
    const uint32_t NH = c.num_attention_heads;
    const uint32_t NKV = c.num_key_value_heads;
    const uint32_t HD = c.head_dim;
    const uint32_t Q_DIM = NH * HD;
    const uint32_t KV_DIM = NKV * HD;
    const uint32_t GQA_GROUP = NH / NKV;
    const float rms_eps = static_cast<float>(c.rms_norm_eps);
    const float attn_scale = static_cast<float>(1.0 / std::sqrt(HD));
    const bool use_packed = packed && packed->enabled;

    ws.ensure_capacity(B, start_pos + B, c, use_packed);
    ws.mrope.build(B, HD, c.mrope_section, c.rope_theta, pos_t, pos_h, pos_w, true);
    std::memcpy(ws.hidden.data(), input_embeds, static_cast<size_t>(B) * H * sizeof(float));

    for (uint32_t li = 0; li < c.num_hidden_layers; ++li) {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            err = "LLM forward cancelled by owner purge";
            return HM_OCR_ERR_CANCELLED;
        }
        const auto &L = model.llm_layers()[li];
        const auto *PL = use_packed ? &packed->layers[li] : nullptr;

        // 1. Pre-attention RMSNorm -> BF16 activations.
        for (uint32_t b = 0; b < B; ++b) {
            kernels::rmsnorm_f32(ws.hidden.data() + static_cast<size_t>(b) * H, L.input_ln_w.data,
                                 ws.norm_f32.data() + static_cast<size_t>(b) * H,
                                 static_cast<int>(H), rms_eps, true);
        }
        kernels::f32_to_bf16_vec(ws.norm_f32.data(), ws.act_bf16.data(), static_cast<size_t>(B) * H);
        if (use_packed) {
            kernels::pack_a_m12k2_bf16(ws.act_bf16.data(), ws.ap_buf.data(), static_cast<int>(B),
                                       static_cast<int>(H));
        }

        run_linear_no_bias(ws.act_bf16.data(), use_packed ? ws.ap_buf.data() : nullptr, L.q_w.data,
                           PL ? &PL->q_w : nullptr, ws.q_buf.data(), static_cast<int>(B),
                           static_cast<int>(Q_DIM), static_cast<int>(H), threads, decoding);
        run_linear_no_bias(ws.act_bf16.data(), use_packed ? ws.ap_buf.data() : nullptr, L.k_w.data,
                           PL ? &PL->k_w : nullptr, ws.k_buf.data(), static_cast<int>(B),
                           static_cast<int>(KV_DIM), static_cast<int>(H), threads, decoding);
        run_linear_no_bias(ws.act_bf16.data(), use_packed ? ws.ap_buf.data() : nullptr, L.v_w.data,
                           PL ? &PL->v_w : nullptr, ws.v_buf.data(), static_cast<int>(B),
                           static_cast<int>(KV_DIM), static_cast<int>(H), threads, decoding);

        // ERNIE uses BF16 cos/sin, products and sums in multimodal RoPE.
        apply_mrope_3d_with_table(ws.q_buf.data(), B, NH, HD, ws.mrope, true);
        apply_mrope_3d_with_table(ws.k_buf.data(), B, NKV, HD, ws.mrope, true);

        // 3. Commit K and V into BF16 KV cache BEFORE attention so M=1 and M=K+1 attend over
        //    identical BF16-rounded K/V entries (guaranteeing 0-ULP speculative parity).
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t pos = start_pos + b;
            kernels::f32_to_bf16_vec(ws.k_buf.data() + static_cast<size_t>(b) * KV_DIM,
                                     kv.k_ptr(li, pos), KV_DIM);
            kernels::f32_to_bf16_vec(ws.v_buf.data() + static_cast<size_t>(b) * KV_DIM,
                                     kv.v_ptr(li, pos), KV_DIM);
        }

        // 4. Causal GQA multi-head attention in FP32 (batch-invariant per-query reduction order).
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t kv_len = start_pos + b + 1u;
            for (uint32_t qh = 0; qh < NH; ++qh) {
                const uint32_t kvh = qh / GQA_GROUP;
                const float *qvec = ws.q_buf.data() + static_cast<size_t>(b) * Q_DIM + qh * HD;
                float *ovec = ws.attn_out.data() + static_cast<size_t>(b) * Q_DIM + qh * HD;
#if HM_OCR_HAS_AVX512BF16
                if (HD == 128 && GQA_GROUP % 2 == 0) {
                    if (!attention_pair_128(qvec, kv.k_ptr(li, 0) + kvh * HD,
                                            kv.v_ptr(li, 0) + kvh * HD, kv.kv_dim(),
                                            kv_len, attn_scale, ws.scores.data(), ovec)) {
                        err = "non-finite attention softmax in ERNIE layer " + std::to_string(li);
                        return HM_OCR_ERR_NUMERIC;
                    }
                    ++qh;
                    continue;
                }
#endif
                std::fill_n(ovec, HD, 0.0f);
                for (uint32_t kp = 0; kp < kv_len; ++kp) {
                    const uint16_t *krow = kv.k_ptr(li, kp) + kvh * HD;
                    ws.scores[kp] = kernels::dot_f32_bf16_vec(qvec, krow, HD);
                }
                if (!kernels::attention_probabilities(ws.scores.data(), kv_len, attn_scale, true)) {
                    err = "non-finite attention softmax in ERNIE layer " + std::to_string(li);
                    return HM_OCR_ERR_NUMERIC;
                }
                // The BF16 value product consumes the high half of each
                // pair first. A final unpaired token contributes once.
                for (uint32_t step = 0; step < kv_len; ++step) {
                    const uint32_t kp = (step ^ 1u) < kv_len ? (step ^ 1u) : step;
                    const uint16_t *vrow = kv.v_ptr(li, kp) + kvh * HD;
                    kernels::axpy_f32_bf16_vec(ovec, ws.scores[kp], vrow, HD);
                }
            }
        }

        // 5. Output projection + residual.
        kernels::f32_to_bf16_vec(ws.attn_out.data(), ws.act_bf16.data(),
                                 static_cast<size_t>(B) * Q_DIM);
        if (use_packed) {
            kernels::pack_a_m12k2_bf16(ws.act_bf16.data(), ws.ap_buf.data(), static_cast<int>(B),
                                       static_cast<int>(Q_DIM));
        }
        run_linear_no_bias(ws.act_bf16.data(), use_packed ? ws.ap_buf.data() : nullptr, L.o_w.data,
                           PL ? &PL->o_w : nullptr, ws.proj_buf.data(), static_cast<int>(B),
                           static_cast<int>(H), static_cast<int>(Q_DIM), threads, decoding);
        for (size_t i = 0; i < static_cast<size_t>(B) * H; ++i) ws.hidden[i] = round_bf16(ws.hidden[i] + ws.proj_buf[i]);

        // 6. Post-attention RMSNorm -> SwiGLU MLP -> residual.
        for (uint32_t b = 0; b < B; ++b) {
            kernels::rmsnorm_f32(ws.hidden.data() + static_cast<size_t>(b) * H,
                                 L.post_attn_ln_w.data,
                                 ws.norm_f32.data() + static_cast<size_t>(b) * H,
                                 static_cast<int>(H), rms_eps, true);
        }
        kernels::f32_to_bf16_vec(ws.norm_f32.data(), ws.act_bf16.data(), static_cast<size_t>(B) * H);
        if (use_packed) {
            kernels::pack_a_m12k2_bf16(ws.act_bf16.data(), ws.ap_buf.data(), static_cast<int>(B),
                                       static_cast<int>(H));
        }
        run_linear_no_bias(ws.act_bf16.data(), use_packed ? ws.ap_buf.data() : nullptr,
                           L.gate_w.data, PL ? &PL->gate_w : nullptr, ws.gate_buf.data(),
                           static_cast<int>(B), static_cast<int>(I), static_cast<int>(H), threads, decoding);
        run_linear_no_bias(ws.act_bf16.data(), use_packed ? ws.ap_buf.data() : nullptr, L.up_w.data,
                           PL ? &PL->up_w : nullptr, ws.up_buf.data(), static_cast<int>(B),
                           static_cast<int>(I), static_cast<int>(H), threads, decoding);

        for (size_t i = 0; i < static_cast<size_t>(B) * I; ++i) {
            ws.act_bf16[i] =
                kernels::f32_to_bf16(round_bf16(kernels::silu_f32(ws.gate_buf[i])) * ws.up_buf[i]);
        }
        if (use_packed) {
            kernels::pack_a_m12k2_bf16(ws.act_bf16.data(), ws.ap_buf.data(), static_cast<int>(B),
                                       static_cast<int>(I));
        }
        run_linear_no_bias(ws.act_bf16.data(), use_packed ? ws.ap_buf.data() : nullptr,
                           L.down_w.data, PL ? &PL->down_w : nullptr, ws.proj_buf.data(),
                           static_cast<int>(B), static_cast<int>(H), static_cast<int>(I), threads, decoding);
        for (size_t i = 0; i < static_cast<size_t>(B) * H; ++i) ws.hidden[i] = round_bf16(ws.hidden[i] + ws.proj_buf[i]);
    }

    kv.set_seq_len(start_pos + B);

    // 7. Final RMSNorm + untied lm_head on the last `logits_rows` tokens only.
    const uint32_t row_off = B - logits_rows;
    for (uint32_t r = 0; r < logits_rows; ++r) {
        kernels::rmsnorm_f32(ws.hidden.data() + static_cast<size_t>(row_off + r) * H,
                             model.llm_norm_w().data,
                             ws.final_norm.data() + static_cast<size_t>(r) * H,
                             static_cast<int>(H), rms_eps, true);
    }
    kernels::f32_to_bf16_vec(ws.final_norm.data(), ws.act_bf16.data(),
                             static_cast<size_t>(logits_rows) * H);
    if (use_packed) {
        kernels::pack_a_m12k2_bf16(ws.act_bf16.data(), ws.ap_buf.data(),
                                   static_cast<int>(logits_rows), static_cast<int>(H));
    }

    out_logits.resize(static_cast<size_t>(logits_rows) * c.vocab_size);
    run_linear_no_bias(ws.act_bf16.data(), use_packed ? ws.ap_buf.data() : nullptr,
                       model.lm_head_w().data, use_packed ? &packed->lm_head_w : nullptr,
                       out_logits.data(), static_cast<int>(logits_rows),
                       static_cast<int>(c.vocab_size), static_cast<int>(H), threads, decoding);

    if (!kernels::is_all_finite(out_logits.data(), out_logits.size())) {
        err = "non-finite ERNIE logits detected";
        return HM_OCR_ERR_NUMERIC;
    }
    return HM_OCR_OK;
}

int32_t argmax_logits_f32(const float *logits, uint32_t vocab_size) {
    if (!logits || vocab_size == 0) return -1;
    if (!std::isfinite(logits[0])) return -1;
    float best = logits[0];
    int32_t best_id = 0;
    for (uint32_t i = 1; i < vocab_size; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) return -1;
        if (v > best) {
            best = v;
            best_id = static_cast<int32_t>(i);
        }
    }
    return best_id;
}

} // namespace hm::ocr
