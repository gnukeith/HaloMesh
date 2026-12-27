#include "speculative.hpp"
#include "test_common.hpp"
#include "vision.hpp"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

using namespace hm::ocr;
using hm::ocr::test::render_text_rgb8;

void test_proposer_suffix_otsl_and_owner_isolation() {
    fs::path tmp = fs::temp_directory_path() / "hm_ocr_test_spec_tok.json";
    {
        std::ofstream out(tmp, std::ios::binary);
        out << R"({
            "added_tokens": [
                {"id": 0, "content": "<unk>", "special": true},
                {"id": 2, "content": "</s>", "special": true},
                {"id": 100, "content": "<ecel>", "special": false},
                {"id": 101, "content": "<fcel>", "special": false},
                {"id": 102, "content": "<xcel>", "special": false},
                {"id": 103, "content": "<lcel>", "special": false},
                {"id": 104, "content": "<ucel>", "special": false},
                {"id": 105, "content": "<nl>", "special": false}
            ],
            "model": {
                "type": "BPE",
                "vocab": {"<unk>":0, "</s>":2, "A":10, "B":11, "{":20, "}":21},
                "merges": []
            }
        })";
    }
    Tokenizer tok;
    std::string err;
    HM_CHECK(tok.load(tmp.string(), err) == HM_OCR_OK);
    fs::remove(tmp);

    LosslessProposer prop(tok);
    std::vector<int32_t> draft;

    // 1. Suffix matching on repeating OTSL row structure.
    const std::vector<int32_t> seq = {101, 10, 101, 11, 105, 101, 10};
    prop.propose(HM_OCR_TASK_TABLE, seq, {}, 4, draft);
    HM_CHECK(draft == (std::vector<int32_t>{101, 11, 105, 101}));
    prop.propose(HM_OCR_TASK_TABLE, seq, {}, 3, draft);
    HM_CHECK(draft == (std::vector<int32_t>{101, 11, 105}));

    // 2. Structural OTSL fallback when no 2-gram suffix matches.
    const std::vector<int32_t> struct_seq = {101, 10, 101, 11, 105, 101, 20, 100};
    prop.propose(HM_OCR_TASK_TABLE, struct_seq, {}, 4, draft);
    HM_CHECK(draft == (std::vector<int32_t>{105, 101}));

    // 3. Per-owner history isolation: same-owner history proposes; other owner sees nothing.
    const std::vector<int32_t> owner_a_hist = {10, 11, 20, 21, 10};
    const std::vector<int32_t> short_gen = {10, 11};
    prop.propose(HM_OCR_TASK_OCR, short_gen, owner_a_hist, 4, draft);
    HM_CHECK(draft == (std::vector<int32_t>{20, 21, 10}));

    prop.propose(HM_OCR_TASK_OCR, short_gen, {}, 4, draft);
    HM_CHECK(draft.empty());
    std::cout << "[PASS] suffix proposer, OTSL grammar proposer, & owner-history isolation tests\n";
}

void test_real_vlm_ocr_and_speculative_parity_if_present() {
    const char *dir = std::getenv("HALOMESH_OCR_MODEL_DIR");
    if (!dir || dir[0] == '\0') {
        std::cout << "[SKIP] real VLM OCR + speculative parity check (set HALOMESH_OCR_MODEL_DIR)\n";
        return;
    }
    RecognitionModel model;
    Tokenizer tok;
    std::string err;
    HM_CHECK(model.load(dir, false, err) == HM_OCR_OK);
    HM_CHECK(tok.load(std::string(dir) + "/tokenizer.json", err) == HM_OCR_OK);

    PackedVisionWeights packed_vis;
    PackedLlmWeights packed_llm;
    packed_vis.build(model);
    packed_llm.build(model);

    // Render crisp "HELLO 2026" on a 336x336 white canvas (min_pixels = 112,896, V=144 tokens).
    const auto rgb = render_text_rgb8("HELLO 2026", 336, 336, 4);
    VisionOutput vout{};
    HM_CHECK(run_vision_encoder(model, &packed_vis, rgb.data(), 336, 336, 336 * 3,
                                model.config().min_pixels, model.config().max_pixels, 1, nullptr,
                                vout, err) == HM_OCR_OK);
    HM_CHECK(vout.geom.num_visual_tokens == 144u);

    std::vector<int32_t> prompt_ids;
    HM_CHECK(tok.build_task_prompt(HM_OCR_TASK_OCR, vout.geom.num_visual_tokens, prompt_ids, err) ==
             HM_OCR_OK);
    HM_CHECK(prompt_ids.size() == 157u);

    std::vector<int32_t> pt, ph, pw;
    int32_t rope_delta = 0;
    HM_CHECK(build_mrope_positions(prompt_ids, model.config().image_token_id, vout.geom.merged_h,
                                   vout.geom.merged_w, pt, ph, pw, rope_delta, err) == HM_OCR_OK);

    std::vector<float> pref_emb;
    HM_CHECK(gather_input_embeddings(model, prompt_ids.data(),
                                     static_cast<uint32_t>(prompt_ids.size()),
                                     vout.visual_embeds.data(), vout.geom.num_visual_tokens,
                                     pref_emb, err) == HM_OCR_OK);

    const auto &c = model.config();
    const uint32_t kv_dim = c.num_key_value_heads * c.head_dim;
    KvCache kv_base, kv_spec;
    HM_CHECK(kv_base.init(c.num_hidden_layers, 256, kv_dim));
    HM_CHECK(kv_spec.init(c.num_hidden_layers, 256, kv_dim));
    LlmWorkspace ws;

    std::vector<float> pref_logits;
    HM_CHECK(run_llm_forward(model, &packed_llm, kv_base, ws, pref_emb.data(),
                             static_cast<uint32_t>(prompt_ids.size()), pt.data(), ph.data(),
                             pw.data(), 1, 1, nullptr, pref_logits, err) == HM_OCR_OK);
    const int32_t first_tok = argmax_logits_f32(pref_logits.data(), c.vocab_size);
    HM_CHECK(first_tok >= 0);

    std::vector<float> pref_logits2;
    HM_CHECK(run_llm_forward(model, &packed_llm, kv_spec, ws, pref_emb.data(),
                             static_cast<uint32_t>(prompt_ids.size()), pt.data(), ph.data(),
                             pw.data(), 1, 1, nullptr, pref_logits2, err) == HM_OCR_OK);
    HM_CHECK(argmax_logits_f32(pref_logits2.data(), c.vocab_size) == first_tok);

    // 1. Baseline greedy decode (M=1).
    std::vector<int32_t> toks_base, toks_spec;
    SpeculativeStats st_base{}, st_spec{};
    HM_CHECK(decode_greedy_exact(model, &packed_llm, tok, kv_base, ws, HM_OCR_TASK_OCR, first_tok,
                                 rope_delta, 32, false, 0, {}, 1, nullptr, toks_base, st_base,
                                 err) == HM_OCR_OK);
    const std::string decoded = tok.decode(toks_base, true);
    std::cout << "  [REAL OCR OUTPUT] vision_ms=" << vout.elapsed_ms
              << " base_decode_ms=" << st_base.decode_ms << " tokens=" << toks_base.size()
              << " text=\"" << decoded << "\"\n";
    HM_CHECK(toks_base.size() >= 4u);
    HM_CHECK(decoded.find("HELLO") != std::string::npos);
    HM_CHECK(decoded.find("2026") != std::string::npos);

    // 2. Speculative greedy decode with same-owner history + injected mismatch at token 4 so BOTH
    //    acceptance AND rejection + KV rollback are exercised on real VLM output!
    std::vector<int32_t> owner_hist = toks_base;
    if (owner_hist.size() > 4) owner_hist[4] = 999; // intentional mismatch to test rollback!
    HM_CHECK(decode_greedy_exact(model, &packed_llm, tok, kv_spec, ws, HM_OCR_TASK_OCR, first_tok,
                                 rope_delta, 32, true, 4, owner_hist, 1, nullptr, toks_spec,
                                 st_spec, err) == HM_OCR_OK);
    HM_CHECK(toks_spec == toks_base);
    HM_CHECK(st_spec.proposed > 0u);
    HM_CHECK(st_spec.accepted > 0u);
    HM_CHECK(st_spec.verify_steps < st_base.verify_steps);

    std::cout << "[PASS] real PaddleOCR-VL-1.8 end-to-end OCR + lossless speculative parity: "
              << toks_spec.size() << "/" << toks_base.size()
              << " exact tokens, proposed=" << st_spec.proposed << " accepted=" << st_spec.accepted
              << " steps=" << st_spec.verify_steps << " vs " << st_base.verify_steps
              << " spec_ms=" << st_spec.decode_ms << " vs base_ms=" << st_base.decode_ms << "\n";
}

} // namespace

int main() {
    test_proposer_suffix_otsl_and_owner_isolation();
    test_real_vlm_ocr_and_speculative_parity_if_present();
    return 0;
}
