#include "kernels.hpp"
#include "llm.hpp"
#include "model.hpp"
#include "test_common.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

namespace {

using namespace hm::ocr;

void test_mrope_3d_geometry_and_invariance() {
    // Prompt: 5 pre-image tokens + 6 image tokens (2x3 merged grid) + 4 post-image tokens = 15.
    std::vector<int32_t> prompt = {100273, 2969, 93963, 93919, 101305,
                                   100295, 100295, 100295, 100295, 100295, 100295,
                                   101306, 93972, 2497, 23};
    std::vector<int32_t> pt, ph, pw;
    int32_t delta = 0;
    std::string err;
    HM_CHECK(build_mrope_positions(prompt, 100295, 2, 3, pt, ph, pw, delta, err) == HM_OCR_OK);

    // Pre-image: 0..4
    for (int i = 0; i < 5; ++i) HM_CHECK(pt[i] == i && ph[i] == i && pw[i] == i);
    // Image tokens (st_idx = 5, 2x3 grid):
    // (0,0)->(5,5,5), (0,1)->(5,5,6), (0,2)->(5,5,7), (1,0)->(5,6,5), (1,1)->(5,6,6), (1,2)->(5,6,7)
    HM_CHECK(pt[5] == 5 && ph[5] == 5 && pw[5] == 5);
    HM_CHECK(pt[7] == 5 && ph[7] == 5 && pw[7] == 7);
    HM_CHECK(pt[10] == 5 && ph[10] == 6 && pw[10] == 7);
    // Post-image starts at st_idx + max(2,3) = 8: 8, 9, 10, 11.
    HM_CHECK(pt[11] == 8 && ph[11] == 8 && pw[11] == 8);
    HM_CHECK(pt[14] == 11 && ph[14] == 11 && pw[14] == 11);
    // delta = (11 + 1) - 15 = -3 -> decode token at cache_pos=15 gets 15 + (-3) = 12!
    HM_CHECK(delta == -3);

    // Verify 3D relative-position invariance & orthogonality for head_dim=128, mrope=[16,24,24].
    const uint32_t hd = 128, nh = 2;
    const std::array<uint32_t, 3> sec{16, 24, 24};
    std::vector<float> q(4 * nh * hd), k(4 * nh * hd);
    for (uint32_t s = 0; s < 4; ++s) {
        for (uint32_t h = 0; h < nh; ++h) {
            for (uint32_t d = 0; d < hd; ++d) {
                q[(s * nh + h) * hd + d] = std::sin(0.11f * static_cast<float>(d + 1 + h * 3));
                k[(s * nh + h) * hd + d] = std::cos(0.19f * static_cast<float>(d + 2 + h * 5));
            }
        }
    }
    const int32_t t_coords[4] = {2, 5, 6, 9};
    const int32_t h_coords[4] = {3, 7, 5, 9};
    const int32_t w_coords[4] = {1, 4, 8, 11};
    // Note: (s1 - s0) == (3, 4, 3) and (s3 - s2) == (3, 4, 3)!
    double norm0 = 0.0;
    for (uint32_t d = 0; d < hd; ++d) norm0 += double(q[d]) * double(q[d]);

    apply_mrope_3d_inplace(q.data(), 4, nh, hd, sec, 500000.0, t_coords, h_coords, w_coords);
    apply_mrope_3d_inplace(k.data(), 4, nh, hd, sec, 500000.0, t_coords, h_coords, w_coords);

    double norm_after = 0.0;
    for (uint32_t d = 0; d < hd; ++d) norm_after += double(q[d]) * double(q[d]);
    HM_CHECK_NEAR(norm_after, norm0, 1e-4);

    auto dot_at = [&](uint32_t sq, uint32_t sk) {
        const float *qv = q.data() + sq * nh * hd;
        const float *kv = k.data() + sk * nh * hd;
        double acc = 0.0;
        for (uint32_t d = 0; d < hd; ++d) acc += double(qv[d]) * double(kv[d]);
        return acc;
    };
    HM_CHECK_NEAR(dot_at(1, 0), dot_at(3, 2), 1e-4);
    HM_CHECK(std::fabs(dot_at(1, 0) - dot_at(2, 0)) > 1e-2);

    // Negative check: mismatched image placeholder count fails closed.
    HM_CHECK(build_mrope_positions(prompt, 100295, 2, 2, pt, ph, pw, delta, err) ==
             HM_OCR_ERR_INVALID);
    std::cout << "[PASS] 3D mRoPE positions, delta, orthogonality & 3D relative-invariance tests\n";
}

void test_real_ernie_kv_and_0ulp_batch_parity_if_present() {
    const char *dir = std::getenv("HALOMESH_OCR_MODEL_DIR");
    if (!dir || dir[0] == '\0') {
        std::cout << "[SKIP] real ERNIE forward check (set HALOMESH_OCR_MODEL_DIR)\n";
        return;
    }
    RecognitionModel model;
    std::string err;
    HM_CHECK(model.load(dir, false, err) == HM_OCR_OK);
    const auto &c = model.config();

    // Test on a short real text prompt (exact OCR prompt tokens without image):
    // Prefill 5 tokens, then compare:
    //   Path A: 4 step-by-step M=1 decode forwards
    //   Path B: 1 batched M=4 speculative-verify forward with the exact same 4 tokens!
    // Every single logit of all 4 rows MUST be 0-ULP BIT-IDENTICAL (memcmp == 0)!
    const std::vector<int32_t> prefix = {100273, 2969, 93963, 93919, 23};
    const std::vector<int32_t> suffix = {92267, 93963, 23, 2969};

    const uint32_t kv_dim = c.num_key_value_heads * c.head_dim;
    KvCache kv_step, kv_batch;
    HM_CHECK(kv_step.init(c.num_hidden_layers, 32, kv_dim));
    HM_CHECK(kv_batch.init(c.num_hidden_layers, 32, kv_dim));
    LlmWorkspace ws;

    std::vector<float> pref_emb, pref_logits;
    HM_CHECK(gather_input_embeddings(model, prefix.data(), static_cast<uint32_t>(prefix.size()),
                                     nullptr, 0, pref_emb, err) == HM_OCR_OK);
    std::vector<int32_t> ppos = {0, 1, 2, 3, 4};

    // Prefill both caches identically (direct mmap mode).
    HM_CHECK(run_llm_forward(model, nullptr, kv_step, ws, pref_emb.data(), 5, ppos.data(),
                             ppos.data(), ppos.data(), 1, 1, nullptr, pref_logits,
                             err) == HM_OCR_OK);
    std::vector<float> pref_logits_b;
    HM_CHECK(run_llm_forward(model, nullptr, kv_batch, ws, pref_emb.data(), 5, ppos.data(),
                             ppos.data(), ppos.data(), 1, 1, nullptr, pref_logits_b,
                             err) == HM_OCR_OK);
    HM_CHECK(std::memcmp(pref_logits.data(), pref_logits_b.data(),
                         pref_logits.size() * sizeof(float)) == 0);
    const int32_t tok0 = argmax_logits_f32(pref_logits.data(), c.vocab_size);
    HM_CHECK(tok0 >= 0 && static_cast<uint32_t>(tok0) < c.vocab_size);

    // Path A: 4 individual M=1 steps.
    std::vector<float> step_logits_all(4u * c.vocab_size);
    for (uint32_t s = 0; s < 4; ++s) {
        std::vector<float> emb1, log1;
        HM_CHECK(gather_input_embeddings(model, &suffix[s], 1, nullptr, 0, emb1, err) == HM_OCR_OK);
        int32_t pos = static_cast<int32_t>(5 + s);
        HM_CHECK(run_llm_forward(model, nullptr, kv_step, ws, emb1.data(), 1, &pos, &pos, &pos, 1,
                                 1, nullptr, log1, err) == HM_OCR_OK);
        std::memcpy(step_logits_all.data() + static_cast<size_t>(s) * c.vocab_size, log1.data(),
                    static_cast<size_t>(c.vocab_size) * sizeof(float));
    }

    // Path B: 1 single batched M=4 forward (simulating exact speculative verification!).
    std::vector<float> batch_emb, batch_logits;
    HM_CHECK(gather_input_embeddings(model, suffix.data(), 4, nullptr, 0, batch_emb, err) ==
             HM_OCR_OK);
    const int32_t bpos[4] = {5, 6, 7, 8};
    HM_CHECK(run_llm_forward(model, nullptr, kv_batch, ws, batch_emb.data(), 4, bpos, bpos, bpos, 4,
                             1, nullptr, batch_logits, err) == HM_OCR_OK);

    // Assert 0-ULP BIT-IDENTICAL logits across all 4 * 103,424 = 413,696 FP32 values!
    HM_CHECK(batch_logits.size() == step_logits_all.size());
    HM_CHECK(std::memcmp(batch_logits.data(), step_logits_all.data(),
                         batch_logits.size() * sizeof(float)) == 0);

    // Check the final layer against independent heads before BF16 rounding.
    // The four queries cover both odd and even causal lengths.
    const auto hd = c.head_dim;
    const auto nh = c.num_attention_heads;
    const auto layer = c.num_hidden_layers - 1;
    const float scale = static_cast<float>(1.0 / std::sqrt(hd));
    for (size_t row = 0; row < suffix.size(); ++row) {
        const uint32_t len = static_cast<uint32_t>(prefix.size() + row + 1);
        for (uint32_t head = 0; head < nh; ++head) {
            const size_t off = (row * nh + head) * hd;
            const uint32_t kv_off = (head / (nh / c.num_key_value_heads)) * hd;
            std::vector<float> scores(len), expected(hd);
            for (uint32_t p = 0; p < len; ++p)
                scores[p] = kernels::dot_f32_bf16_vec(ws.q_buf.data() + off,
                                                       kv_batch.k_ptr(layer, p) + kv_off, hd);
            HM_CHECK(kernels::attention_probabilities(scores.data(), len, scale, true));
            for (uint32_t p = 0; p < len; p += 2) {
                if (p + 1 < len)
                    kernels::axpy_f32_bf16_vec(expected.data(), scores[p + 1],
                                              kv_batch.v_ptr(layer, p + 1) + kv_off, hd);
                kernels::axpy_f32_bf16_vec(expected.data(), scores[p],
                                          kv_batch.v_ptr(layer, p) + kv_off, hd);
            }
            HM_CHECK(std::memcmp(expected.data(), ws.attn_out.data() + off, hd * sizeof(float)) == 0);
        }
    }

    // Also test KV rollback + re-run reproduces exact same logits!
    kv_batch.rollback(5);
    HM_CHECK(kv_batch.seq_len() == 5u);
    std::vector<float> batch_logits2;
    HM_CHECK(run_llm_forward(model, nullptr, kv_batch, ws, batch_emb.data(), 4, bpos, bpos, bpos, 4,
                             1, nullptr, batch_logits2, err) == HM_OCR_OK);
    HM_CHECK(std::memcmp(batch_logits.data(), batch_logits2.data(),
                         batch_logits.size() * sizeof(float)) == 0);

    std::cout << "[PASS] real 18L ERNIE-4.5-0.3B forward: 4x103424 logits 0-ULP bit-identical "
                 "(M=1 vs M=4 verify + KV rollback), first_pred_id="
              << tok0 << "\n";
}

} // namespace

int main() {
    test_mrope_3d_geometry_and_invariance();
    test_real_ernie_kv_and_0ulp_batch_parity_if_present();
    return 0;
}
