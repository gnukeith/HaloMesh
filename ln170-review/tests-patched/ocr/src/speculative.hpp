#pragma once

#include "halomesh_ocr.h"
#include "llm.hpp"
#include "tokenizer.hpp"

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace hm::ocr {

struct SpeculativeStats {
    uint32_t proposed = 0;
    uint32_t accepted = 0;
    uint32_t verify_steps = 0;
    bool hit_eos = false;
    bool hit_max_tokens = false;
    double decode_ms = 0.0;
};

// Stateless lossless proposal engine combining longest-suffix matching (current
// crop + strictly same-owner history) and OTSL/structural grammar proposals.
// Never modifies model weights or relaxes greedy target verification.
class LosslessProposer {
public:
    explicit LosslessProposer(const Tokenizer &tok);

    // Proposes up to `max_k` candidate continuation token IDs after `generated.back()`.
    // `owner_history` MUST belong strictly to the same owner_id (or be empty).
    void propose(hm_ocr_task_t task, const std::vector<int32_t> &generated,
                 const std::vector<int32_t> &owner_history, uint32_t max_k,
                 std::vector<int32_t> &out_draft) const;

private:
    bool propose_from_suffix(const std::vector<int32_t> &haystack,
                             const std::vector<int32_t> &needle_src, uint32_t max_k,
                             std::vector<int32_t> &out_draft) const;
    void propose_structural(hm_ocr_task_t task, const std::vector<int32_t> &generated,
                            uint32_t max_k, std::vector<int32_t> &out_draft) const;

    OtslTokenIds ids_;
    int32_t tok_lbrace_ = -1;
    int32_t tok_rbrace_ = -1;
};

// Runs exact greedy decoding from `first_token` (predicted by prefill) up to
// `max_new_tokens` or EOS. When `enable_speculative` is true and `draft_k > 0`,
// proposes up to `draft_k` tokens per step and verifies them in one batched ERNIE
// forward pass, rolling back rejected KV positions cleanly.
// Mathematically guaranteed to emit the exact same token sequence as greedy M=1 decode.
hm_ocr_status_t decode_greedy_exact(const RecognitionModel &model, const PackedLlmWeights *packed,
                                    const Tokenizer &tok, KvCache &kv, LlmWorkspace &ws,
                                    hm_ocr_task_t task, int32_t first_token, int32_t rope_delta,
                                    uint32_t max_new_tokens, bool enable_speculative,
                                    uint32_t draft_k, const std::vector<int32_t> &owner_history,
                                    int threads, const std::atomic<bool> *cancel_flag,
                                    std::vector<int32_t> &out_tokens, SpeculativeStats &stats,
                                    std::string &err, std::chrono::steady_clock::time_point deadline =
                                       std::chrono::steady_clock::time_point::max());

} // namespace hm::ocr
