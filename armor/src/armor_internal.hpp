#pragma once

#include "model.hpp"
#include "tokenizer.hpp"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <vector>

struct Prompt {
    std::vector<int> ids, suffix;
    int state_len = 0;
    std::vector<int> question;
    std::vector<size_t> slots;
};

struct hm_armor {
    hm::d1::Model model;
    hm::tok::Tokenizer tokenizer;
    uint32_t default_timeout_ms = HM_ARMOR_DEFAULT_TIMEOUT_MS;
    uint32_t max_tokens = 2048;
    float danger_allow_below = 0.5f;
    float explicit_allow_at_least = 0.5f;
    std::vector<int> option_ids; // yes ids first, then no ids
    std::vector<int> yes_idx, no_idx; // indices into option_ids per result row
    Prompt prompt;
    hm::d1::GuardTemplate guard_template;
    std::vector<float> logits;
    std::mutex mu;
    std::mutex fabric_mu;
    std::condition_variable fabric_cv;
    std::atomic<int> fabric_state{int(HM_ARMOR_FABRIC_IDLE)};
};
