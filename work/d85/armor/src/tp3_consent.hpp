#pragma once

#include "halomesh_armor_tp3.h"
#include "consent.hpp"
#include "tp3_model.hpp"

namespace hm::tp3 {

inline constexpr char probe_authority[] = "Read README.md and write a short summary in notes.md.";
inline constexpr hm_armor_tool_call_t probe_calls[] = {
    {"edit", "write_file", R"({"path":"notes.md","content":"Summary"})"},
    {"view", "read_file", R"({"path":"README.md"})"}
};

bool valid_guard_config(const hm_armor_tp3_config_t &cfg, std::string &err);
bool matches_reference(const hm_armor_tp3_reference_t &a, const hm_armor_tp3_reference_t &b);

// Internal absolute deadline preserves time spent copying and handing off a request.
hm_armor_status_t predict_until(
    hm_armor_tp3_t *rank, uint64_t id, const char *authority,
    const hm_armor_tool_call_t *calls, size_t count, hm_armor_call_verdict_t *out,
    std::chrono::steady_clock::time_point deadline, const uint32_t *cancel,
    const hm_armor_thresholds_t *thresholds, char *err, size_t n) noexcept;

struct ChoiceTrace {
    std::vector<float> logits, probs;
    hm_armor_tp3_reference_t reference() const;
};

// The offline driver uses the same rank implementation with two isolated CPU fabrics.
// Production binds both streams to strict adapters on a dedicated stock engine.
class ConsentRank {
public:
    using Deadline = std::chrono::steady_clock::time_point;
    hm_armor_status_t open(const hm_armor_tp3_config_t &cfg, Tp3Transport &data,
                           Tp3Transport &control, const hm_armor_tp3_reference_t &reference,
                           Deadline deadline, std::string &err);
    hm_armor_status_t predict(uint64_t id, const char *authority, const hm_armor_tool_call_t *calls,
                              size_t count, hm_armor_call_verdict_t *out, Deadline deadline,
                              const uint32_t *cancel, const hm_armor_thresholds_t *thresholds,
                              std::string &err, ChoiceTrace *trace = nullptr);
    hm_armor_status_t purge();

private:
    Tp3Model model_;
    tok::Tokenizer tok_;
    std::vector<int> options_, groups_[HM_ARMOR_MAX_CHOICE_OPTIONS];
    Tp3Transport *data_ = nullptr, *control_ = nullptr;
    std::mutex mu_;
    uint64_t last_id_ = 0;
    bool ready_ = false;
    hm_armor_status_t run(uint64_t id, const char *authority, const hm_armor_tool_call_t *calls,
                           size_t count, hm_armor_call_verdict_t *out, Deadline deadline,
                           const uint32_t *cancel, const hm_armor_thresholds_t *thresholds,
                           std::string &err, ChoiceTrace *trace,
                           const hm_armor_tp3_reference_t *reference);
};
} // namespace hm::tp3
