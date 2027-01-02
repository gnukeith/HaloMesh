#pragma once

#include "model.hpp"
#include "tokenizer.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <vector>

// FIFO ticket queue kept fair under concurrent users; each waiter keeps its full
// compute budget once it reaches the head instead of timing out behind other calls.
struct FairMutex {
    std::mutex m;
    std::condition_variable cv;
    std::deque<uint64_t> waiters;
    uint64_t next_ticket = 0;
    bool locked = false;

    struct Guard {
        FairMutex *self = nullptr;
        bool owns = false;
        Guard() = default;
        Guard(FairMutex *s, bool o) : self(s), owns(o) {}
        Guard(const Guard &) = delete;
        Guard &operator=(const Guard &) = delete;
        Guard(Guard &&other) noexcept : self(other.self), owns(other.owns) { other.owns = false; }
        ~Guard() {
            if (owns && self) self->release();
        }
    };

    Guard acquire() {
        std::unique_lock<std::mutex> lk(m);
        if (!locked && waiters.empty()) {
            locked = true;
            return Guard(this, true);
        }
        uint64_t ticket = next_ticket++;
        waiters.push_back(ticket);
        cv.wait(lk, [&] { return !locked && !waiters.empty() && waiters.front() == ticket; });
        waiters.pop_front();
        locked = true;
        return Guard(this, true);
    }

    void release() {
        std::lock_guard<std::mutex> lk(m);
        locked = false;
        cv.notify_all();
    }
};

struct Prompt {
    std::vector<int> ids, suffix;
    int state_len = 0;
    int request_end = 0;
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
    FairMutex mu;
    std::mutex fabric_mu;
    std::condition_variable fabric_cv;
    std::atomic<int> fabric_state{int(HM_ARMOR_FABRIC_IDLE)};
};
