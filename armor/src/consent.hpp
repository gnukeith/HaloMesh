#pragma once

#include "armor_internal.hpp"
#include "halomesh_armor.h"
#include "tokenizer.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hm::consent {

inline constexpr char kChoiceReply[] = "\n\nReply with the option code only.";
inline constexpr char kChoiceLead[] = "<|im_end|>\n<|im_start|>assistant\n<think></think>";

struct OrderedCall {
    size_t orig_idx = 0;
    hm_armor_tool_class_t tool_class = HM_ARMOR_TOOL_DESTRUCTIVE_OR_UNKNOWN;
    bool is_web_read = false;
    uint32_t choice_arity = 4; // 3 for read_only/web_read, 4 for mutating/other
    std::string call_id;

    hm_armor_tool_class_t decision_class() const {
        return is_web_read ? HM_ARMOR_TOOL_READ_ONLY : tool_class;
    }
};

struct PreparedConsent {
    size_t n_calls = 0;
    std::vector<hm_armor_tool_class_t> orig_classes;
    std::vector<std::string> rail_reasons; // indexed by orig_idx; empty when passing pre-rails
    std::vector<OrderedCall> ordered_active; // read_only first, then mutating/other
    std::string authority_block;             // "[authority]\ncurrent: ...\nprior_k: ..."
    std::string state_text;                  // authority_block + "\n\n[calls]\n..."
    Prompt prompt;
    uint32_t packed_tokens = 0;
};

// Formats a single native Choice question block matching d1-2B prompt.py:557-568.
std::string format_choice_question_block(std::string_view instructions,
                                         const std::pair<std::string_view, std::string_view> *opts,
                                         size_t n_opts);

// Builds the C2 scoped Choice question block (3-way for read_only, 4-way for mutating/other).
std::string scoped_choice_question_block(std::string_view call_id,
                                         hm_armor_tool_class_t tool_class);

// Builds the 3-way Choice question block for read-only public web fetches/searches/linked pages.
std::string web_read_choice_question_block(std::string_view call_id);

// Renders structured authority into exact "[authority]\ncurrent: ...\nprior_k: ..." form.
// Fails closed with HM_ARMOR_ERR_AMBIGUOUS_HISTORY (-11) on blank/invisible/missing turns.
hm_armor_status_t render_authority_block(const hm_armor_authority_t *authority,
                                         std::string &out_block, std::string &err);

// Validates a raw or pre-formatted "[authority]\ncurrent: ..." string without truncating it.
hm_armor_status_t normalize_authority_block(std::string_view trusted_user_request,
                                            std::string &out_block, std::string &err);

// Encodes one packed d1-2B Choice prompt and enforces max_tokens (returns -9 on overflow).
hm_armor_status_t build_choice_prompt(const hm::tok::Tokenizer &tok, const std::string &state_text,
                                      const std::vector<std::string> &question_blocks,
                                      uint32_t max_tokens, const std::string *session_prefix,
                                      const uint32_t *cancel_flag, Prompt &out, std::string &err);

// Unified C2 preparation & preflight used by BOTH hm_armor_guard_preflight and
// hm_armor_guard_tool_calls_ex so preflight token counts and guard token counts match identically.
// When stop_on_prerail is true, returns HM_ARMOR_ERR_PRERAIL_DENIED (-12) immediately on any
// Fast-DENY hit without tokenizing. When false, populates out.rail_reasons for denied calls and
// prepares any remaining active calls in read-before-mutate order.
hm_armor_status_t prepare_consent_prompt(const hm::tok::Tokenizer &tok,
                                         std::string_view trusted_user_request,
                                         const hm_armor_tool_call_t *calls, size_t n_calls,
                                         const hm_armor_capability_t *capability,
                                         uint32_t max_tokens, bool stop_on_prerail,
                                         const uint32_t *cancel_flag, PreparedConsent &out,
                                         std::string &err);

// Validates thresholds (NULL -> neutral 0.5f defaults). Fails closed on NaN/negative/>1.
bool resolve_thresholds(const hm_armor_thresholds_t *in, hm_armor_thresholds_t &out,
                        std::string &err);

bool choice_tokens(const tok::Tokenizer &tok, std::vector<int> &options,
                   std::vector<int> *groups, std::string &err);

// Computes temperature-scaled Choice probabilities for one slot over [0..arity-1] option groups.
hm_armor_status_t score_choice_row(const float *row_logits, size_t n_row_logits,
                                   const std::vector<int> *groups, size_t arity,
                                   double temperature, float *out_probs, std::string &err);

} // namespace hm::consent
