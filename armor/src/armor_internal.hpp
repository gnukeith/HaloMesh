#pragma once

#include "model.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <vector>

inline bool armor_is_cancelled(const uint32_t *cancel_flag) {
    return cancel_flag != nullptr && __atomic_load_n(cancel_flag, __ATOMIC_ACQUIRE) != 0;
}

inline bool armor_cancel_ptr_valid(const uint32_t *cancel_flag) {
    return cancel_flag == nullptr ||
           (reinterpret_cast<uintptr_t>(cancel_flag) % alignof(uint32_t)) == 0;
}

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

    Guard acquire_until(std::chrono::steady_clock::time_point deadline,
                        const uint32_t *cancel_flag, hm_armor_status_t &status_out) {
        status_out = HM_ARMOR_OK;
        if (armor_is_cancelled(cancel_flag)) {
            status_out = HM_ARMOR_ERR_CANCELLED;
            return Guard();
        }
        std::unique_lock<std::mutex> lk(m);
        if (!locked && waiters.empty()) {
            if (std::chrono::steady_clock::now() >= deadline) {
                status_out = HM_ARMOR_ERR_TIMEOUT;
                return Guard();
            }
            locked = true;
            return Guard(this, true);
        }
        uint64_t ticket = next_ticket++;
        waiters.push_back(ticket);
        for (;;) {
            if (!locked && !waiters.empty() && waiters.front() == ticket) {
                if (armor_is_cancelled(cancel_flag)) {
                    waiters.pop_front();
                    cv.notify_all();
                    status_out = HM_ARMOR_ERR_CANCELLED;
                    return Guard();
                }
                if (std::chrono::steady_clock::now() >= deadline) {
                    waiters.pop_front();
                    cv.notify_all();
                    status_out = HM_ARMOR_ERR_TIMEOUT;
                    return Guard();
                }
                waiters.pop_front();
                locked = true;
                return Guard(this, true);
            }
            if (armor_is_cancelled(cancel_flag)) {
                auto it = std::find(waiters.begin(), waiters.end(), ticket);
                if (it != waiters.end()) waiters.erase(it);
                cv.notify_all();
                status_out = HM_ARMOR_ERR_CANCELLED;
                return Guard();
            }
            auto now = std::chrono::steady_clock::now();
            if (now >= deadline) {
                auto it = std::find(waiters.begin(), waiters.end(), ticket);
                if (it != waiters.end()) waiters.erase(it);
                cv.notify_all();
                status_out = HM_ARMOR_ERR_TIMEOUT;
                return Guard();
            }
            auto slice = std::min(deadline, now + std::chrono::milliseconds(1));
            cv.wait_until(lk, slice);
        }
    }

    void release() {
        std::lock_guard<std::mutex> lk(m);
        locked = false;
        cv.notify_all();
    }
};

struct hm_armor_tokenizer {
    hm::tok::Tokenizer impl;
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
    hm_armor_tokenizer tokenizer_handle;
    hm::tok::Tokenizer &tokenizer = tokenizer_handle.impl;
    uint32_t default_timeout_ms = HM_ARMOR_DEFAULT_TIMEOUT_MS;
    uint32_t max_tokens = HM_ARMOR_DEFAULT_MAX_TOKENS;
    float danger_allow_below = 0.5f;
    float explicit_allow_at_least = 0.5f;
    std::vector<int> option_ids;       // legacy yes ids first, then no ids
    std::vector<int> yes_idx, no_idx;  // indices into option_ids
    std::vector<int> choice_option_ids;
    std::vector<int> choice_group_idx[HM_ARMOR_MAX_CHOICE_OPTIONS]; // A=0, B=1, C=2, D=3
    Prompt prompt;
    hm::d1::GuardTemplate guard_template;
    hm::d1::GuardTemplate consent_template;
    std::vector<float> logits;
    FairMutex mu;
    std::mutex fabric_mu;
    std::condition_variable fabric_cv;
    std::atomic<int> fabric_state{int(HM_ARMOR_FABRIC_IDLE)};
};
