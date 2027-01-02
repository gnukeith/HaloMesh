#include "speculative.hpp"
#include "scrub.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace hm::ocr {

namespace {

constexpr size_t kMaxSuffixMatchLen = 16;
constexpr size_t kMinSuffixMatchLen = 2;
constexpr size_t kMaxSearchWindow = 4096;

} // namespace

LosslessProposer::LosslessProposer(const Tokenizer &tok) : ids_(tok.special_ids()) {
    tok_lbrace_ = tok.token_id("{");
    tok_rbrace_ = tok.token_id("}");
}

bool LosslessProposer::propose_from_suffix(const std::vector<int32_t> &haystack,
                                           const std::vector<int32_t> &needle_src, uint32_t max_k,
                                           std::vector<int32_t> &out_draft) const {
    if (needle_src.size() < kMinSuffixMatchLen || haystack.size() <= kMinSuffixMatchLen ||
        max_k == 0) {
        return false;
    }

    const bool same_buf = (&haystack == &needle_src);
    const size_t max_len = std::min<size_t>({kMaxSuffixMatchLen, needle_src.size(),
                                             haystack.size() - 1});
    // Exclude the trailing position itself when searching inside the same buffer.
    const size_t search_end = same_buf ? (haystack.size() - 1) : haystack.size();
    const size_t search_start =
        search_end > kMaxSearchWindow ? (search_end - kMaxSearchWindow) : 0;

    for (size_t len = max_len; len >= kMinSuffixMatchLen; --len) {
        if (search_end < len + 1) continue;
        const size_t needle_off = needle_src.size() - len;
        // Scan backwards from most recent valid match so recent local structure wins.
        const size_t last_start = search_end - len - 1;
        const size_t first_start = std::max<size_t>(search_start, 0);
        for (size_t pos = last_start + 1; pos-- > first_start;) {
            if (same_buf && pos + len >= needle_src.size()) continue;
            bool match = true;
            for (size_t j = 0; j < len; ++j) {
                if (haystack[pos + j] != needle_src[needle_off + j]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                const size_t cont = pos + len;
                const size_t avail = std::min<size_t>(max_k, haystack.size() - cont);
                for (size_t j = 0; j < avail; ++j) {
                    const int32_t cand = haystack[cont + j];
                    if (cand == ids_.eos || cand == ids_.end_of_sentence) break;
                    out_draft.push_back(cand);
                }
                if (!out_draft.empty()) return true;
            }
        }
    }
    return false;
}

void LosslessProposer::propose_structural(hm_ocr_task_t task,
                                          const std::vector<int32_t> &generated, uint32_t max_k,
                                          std::vector<int32_t> &out_draft) const {
    if (generated.empty() || max_k == 0) return;

    if (task == HM_OCR_TASK_TABLE && ids_.nl >= 0 && ids_.fcel >= 0) {
        auto is_cell = [&](int32_t id) {
            return id == ids_.fcel || id == ids_.ecel || id == ids_.lcel || id == ids_.ucel ||
                   id == ids_.xcel;
        };
        // Count cells in the most recently completed row and in the current open row.
        uint32_t prev_row_cols = 0;
        uint32_t cur_row_cols = 0;
        bool in_prev = false;
        for (size_t i = generated.size(); i-- > 0;) {
            const int32_t id = generated[i];
            if (id == ids_.nl) {
                if (!in_prev) {
                    in_prev = true;
                } else {
                    break;
                }
            } else if (is_cell(id)) {
                if (!in_prev) ++cur_row_cols;
                else ++prev_row_cols;
            }
        }

        const int32_t last = generated.back();
        if (last == ids_.nl) {
            out_draft.push_back(ids_.fcel);
            return;
        }
        if (prev_row_cols > 0 && cur_row_cols == prev_row_cols &&
            (last == ids_.ecel || last == ids_.lcel || last == ids_.ucel || last == ids_.xcel)) {
            out_draft.push_back(ids_.nl);
            if (out_draft.size() < max_k) out_draft.push_back(ids_.fcel);
            return;
        }
        return;
    }

    if (task == HM_OCR_TASK_FORMULA && tok_lbrace_ >= 0 && tok_rbrace_ >= 0) {
        int depth = 0;
        for (int32_t id : generated) {
            if (id == tok_lbrace_) ++depth;
            else if (id == tok_rbrace_ && depth > 0) --depth;
        }
        if (depth > 0 && generated.back() == tok_rbrace_ && depth >= 1) {
            out_draft.push_back(tok_rbrace_);
        }
    }
}

void LosslessProposer::propose(hm_ocr_task_t task, const std::vector<int32_t> &generated,
                               const std::vector<int32_t> &owner_history, uint32_t max_k,
                               std::vector<int32_t> &out_draft) const {
    out_draft.clear();
    if (generated.empty() || max_k == 0) return;

    // 1. Prefer recent in-crop suffix match (highest locality for tables/formulas/lines).
    if (propose_from_suffix(generated, generated, max_k, out_draft)) return;
    // 2. Fallback to same-owner historical suffix match (strictly isolated per owner_id).
    if (!owner_history.empty() && propose_from_suffix(owner_history, generated, max_k, out_draft)) {
        return;
    }
    // 3. Fallback to lightweight task-specific structural grammar proposal.
    propose_structural(task, generated, max_k, out_draft);
}

hm_ocr_status_t decode_greedy_exact(const RecognitionModel &model, const PackedLlmWeights *packed,
                                    const Tokenizer &tok, KvCache &kv, LlmWorkspace &ws,
                                    hm_ocr_task_t task, int32_t first_token, int32_t rope_delta,
                                    uint32_t max_new_tokens, bool enable_speculative,
                                    uint32_t draft_k, const std::vector<int32_t> &owner_history,
                                    int threads, const std::atomic<bool> *cancel_flag,
                                    std::vector<int32_t> &out_tokens, SpeculativeStats &stats,
                                    std::string &err, std::chrono::steady_clock::time_point deadline) {
    out_tokens.clear();
    stats = SpeculativeStats{};
    if (max_new_tokens == 0) return HM_OCR_OK;
    if (first_token < 0 || static_cast<uint32_t>(first_token) >= model.config().vocab_size) {
        err = "invalid first_token for decode";
        return HM_OCR_ERR_NUMERIC;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t vocab_size = model.config().vocab_size;

    out_tokens.reserve(std::min<uint32_t>(max_new_tokens, 512u));
    out_tokens.push_back(first_token);
    if (tok.is_eos(first_token)) {
        stats.hit_eos = true;
        return HM_OCR_OK;
    }
    if (out_tokens.size() >= max_new_tokens) {
        stats.hit_max_tokens = true;
        return HM_OCR_OK;
    }

    LosslessProposer proposer(tok);
    std::vector<int32_t> draft;
    std::vector<int32_t> batch_ids;
    std::vector<int32_t> batch_pos;
    std::vector<float> batch_embeds;
    std::vector<float> batch_logits;
    ScrubOnExit wipe_embeds{batch_embeds};
    ScrubOnExit wipe_logits{batch_logits};
    ScrubOnExit wipe_draft{draft};
    ScrubOnExit wipe_ids{batch_ids};

    const uint32_t eff_draft_k =
        enable_speculative ? std::min<uint32_t>(draft_k, HM_OCR_MAX_SPEC_DRAFT_K) : 0u;

    while (out_tokens.size() < max_new_tokens) {
        if (std::chrono::steady_clock::now() >= deadline) {
            err = "decode timed out";
            return HM_OCR_ERR_TIMEOUT;
        }
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            err = "decode cancelled by owner purge";
            return HM_OCR_ERR_CANCELLED;
        }
        const uint32_t start_pos = kv.seq_len();
        if (start_pos >= kv.max_seq_len()) {
            stats.hit_max_tokens = true;
            break;
        }

        const uint32_t rem_tokens = max_new_tokens - static_cast<uint32_t>(out_tokens.size());
        const uint32_t rem_kv = kv.max_seq_len() - start_pos;
        const uint32_t max_k_now =
            std::min<uint32_t>({eff_draft_k, rem_tokens > 0 ? rem_tokens - 1u : 0u,
                                rem_kv > 0 ? rem_kv - 1u : 0u});

        draft.clear();
        if (max_k_now > 0) {
            proposer.propose(task, out_tokens, owner_history, max_k_now, draft);
            if (draft.size() > max_k_now) draft.resize(max_k_now);
        }

        const uint32_t k = static_cast<uint32_t>(draft.size());
        const uint32_t B = 1u + k;
        batch_ids.resize(B);
        batch_pos.resize(B);
        batch_ids[0] = out_tokens.back();
        batch_pos[0] = static_cast<int32_t>(start_pos) + rope_delta;
        for (uint32_t j = 0; j < k; ++j) {
            batch_ids[1u + j] = draft[j];
            batch_pos[1u + j] = static_cast<int32_t>(start_pos + 1u + j) + rope_delta;
        }

        hm_ocr_status_t st =
            gather_input_embeddings(model, batch_ids.data(), B, nullptr, 0, batch_embeds, err);
        if (st != HM_OCR_OK) return st;

        st = run_llm_forward(model, packed, kv, ws, batch_embeds.data(), B, batch_pos.data(),
                             batch_pos.data(), batch_pos.data(), B, threads, cancel_flag,
                             batch_logits, err);
        if (st != HM_OCR_OK) return st;

        stats.proposed += k;
        stats.verify_steps += 1u;

        // Exact greedy verification of every proposed draft token against target argmax.
        uint32_t accepted_this_step = 0;
        bool rejected = false;
        bool stopped = false;

        for (uint32_t j = 0; j < k; ++j) {
            const float *row = batch_logits.data() + static_cast<size_t>(j) * vocab_size;
            const int32_t target_tok = argmax_logits_f32(row, vocab_size);
            if (target_tok < 0) {
                err = "non-finite logits during speculative verification";
                return HM_OCR_ERR_NUMERIC;
            }
            if (target_tok == draft[j]) {
                out_tokens.push_back(target_tok);
                ++accepted_this_step;
                ++stats.accepted;
                if (tok.is_eos(target_tok)) {
                    stats.hit_eos = true;
                    kv.rollback(start_pos + 1u + accepted_this_step);
                    stopped = true;
                    break;
                }
                if (out_tokens.size() >= max_new_tokens) {
                    stats.hit_max_tokens = true;
                    kv.rollback(start_pos + 1u + accepted_this_step);
                    stopped = true;
                    break;
                }
            } else {
                // Reject draft[j..k-1], emit exact target_tok, and scrub rejected KV suffix.
                out_tokens.push_back(target_tok);
                kv.rollback(start_pos + 1u + accepted_this_step);
                if (tok.is_eos(target_tok)) {
                    stats.hit_eos = true;
                    stopped = true;
                } else if (out_tokens.size() >= max_new_tokens) {
                    stats.hit_max_tokens = true;
                    stopped = true;
                }
                rejected = true;
                break;
            }
        }

        if (stopped) break;

        if (!rejected) {
            // All k draft tokens matched (including k == 0): emit verified bonus token logits[k].
            const float *bonus_row = batch_logits.data() + static_cast<size_t>(k) * vocab_size;
            const int32_t bonus_tok = argmax_logits_f32(bonus_row, vocab_size);
            if (bonus_tok < 0) {
                err = "non-finite bonus logit during decode";
                return HM_OCR_ERR_NUMERIC;
            }
            out_tokens.push_back(bonus_tok);
            if (tok.is_eos(bonus_tok)) {
                stats.hit_eos = true;
                break;
            }
            if (out_tokens.size() >= max_new_tokens) {
                stats.hit_max_tokens = true;
                break;
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    stats.decode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return HM_OCR_OK;
}

} // namespace hm::ocr
