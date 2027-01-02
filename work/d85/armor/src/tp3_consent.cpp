#include "tp3_consent.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string_view>

namespace hm::tp3 {
namespace {
using Clock = std::chrono::steady_clock;

hm_armor_status_t translate(Tp3Status status) {
    switch (status) {
    case Tp3Status::Ok: return HM_ARMOR_OK;
    case Tp3Status::Timeout: return HM_ARMOR_ERR_TIMEOUT;
    case Tp3Status::Cancelled: return HM_ARMOR_ERR_CANCELLED;
    case Tp3Status::NonFinite: return HM_ARMOR_ERR_NUMERIC;
    case Tp3Status::IoError: return HM_ARMOR_ERR_LOAD;
    default: return HM_ARMOR_ERR_MODEL;
    }
}

hm_armor_status_t check_time(ConsentRank::Deadline deadline, const uint32_t *cancel,
                             std::string &err) {
    if (armor_is_cancelled(cancel)) {
        err = "TP3 guard cancelled";
        return HM_ARMOR_ERR_CANCELLED;
    }
    if (Clock::now() >= deadline) {
        err = "TP3 guard deadline exceeded";
        return HM_ARMOR_ERR_TIMEOUT;
    }
    return HM_ARMOR_OK;
}

// Stock allgather sends byte spans only. Compare the actual input and result words
// on every rank. The control stream has one input/output pair per active request.
hm_armor_status_t agree(Tp3Transport &tr, uint32_t rank, uint64_t id, bool output,
                        const std::vector<uint32_t> &words, ConsentRank::Deadline deadline,
                        std::string &err) {
    Tp3CollectiveTag tag{};
    tag.epoch = id;
    if (output) {
        tag.seq = 1;
        tag.phase = Tp3ExchangePhase::OutputColAllGatherFp32;
        tag.wire_dtype = Tp3WireDtype::Fp32;
    } else {
        auto status = tr.begin_epoch(id, err);
        if (status != Tp3Status::Ok) return translate(status);
    }
    const size_t n = words.size() * sizeof(uint32_t);
    const size_t offsets[] = {0, n, 2 * n}, sizes[] = {n, n, n};
    std::vector<uint32_t> all(kWorldSize * words.size());
    auto status = tr.allgather_bytes(rank, tag, offsets, sizes, words.data(), all.data(), deadline, err);
    if (status != Tp3Status::Ok) return translate(status);
    for (size_t r = 0; r < kWorldSize; ++r) {
        if (std::memcmp(words.data(), all.data() + r * words.size(), n)) {
            err = output ? "TP3 score mismatch" : "TP3 request mismatch";
            return HM_ARMOR_ERR_MODEL;
        }
    }
    return HM_ARMOR_OK;
}

void append(std::vector<uint32_t> &words, float value) {
    words.push_back(std::bit_cast<uint32_t>(value));
}

uint64_t reason_digest(std::string_view reason) {
    uint64_t hash = 1469598103934665603ULL;
    for (unsigned char byte : reason) {
        hash ^= byte;
        hash *= 1099511628211ULL;
    }
    return hash;
}
} // namespace

bool valid_guard_config(const hm_armor_tp3_config_t &cfg, std::string &err) {
    if (!cfg.model_dir || !*cfg.model_dir || !cfg.rdma || cfg.rank >= kWorldSize ||
        !cfg.threads || cfg.threads > pool::BoundedSpinBarrier::kMaxParticipants ||
        cfg.max_tokens < 32 || cfg.max_tokens > HM_ARMOR_DEFAULT_MAX_TOKENS ||
        !cfg.init_timeout_ms) {
        err = "invalid explicit TP3 guard configuration";
        return false;
    }
    const auto &c = *cfg.rdma;
    // The largest gather is the full native BF16 FFN activation at H_ffn=7680.
    if (c.node_id != cfg.rank || c.link_count != HM_RDMA_LINKS ||
        c.slots < 2 || c.slots > HM_RDMA_MAX_SLOTS || c.max_payload_bytes % 4 ||
        c.max_payload_bytes < cfg.max_tokens * 7680u * 2 ||
        c.max_payload_bytes > HM_RDMA_MAX_PAYLOAD_BYTES ||
        !c.collective_timeout_ns || c.collective_timeout_ns >= 12000000) {
        err = "incompatible TP3 rank, payload, slots or collective timeout";
        return false;
    }
    bool seen[kWorldSize]{};
    seen[cfg.rank] = true;
    for (const auto &link : c.links) {
        if (link.peer_id >= kWorldSize || seen[link.peer_id]) {
            err = "expected both distinct TP3 peers";
            return false;
        }
        seen[link.peer_id] = true;
    }
    return true;
}

hm_armor_tp3_reference_t ChoiceTrace::reference() const {
    hm_armor_tp3_reference_t ref{};
    if (logits.size() > std::size(ref.logits) || probs.size() != std::size(ref.probs)) return ref;
    ref.n_logits = uint32_t(logits.size());
    std::copy(logits.begin(), logits.end(), ref.logits);
    std::copy(probs.begin(), probs.end(), ref.probs);
    return ref;
}

bool matches_reference(const hm_armor_tp3_reference_t &a, const hm_armor_tp3_reference_t &b) {
    if (a.n_logits < 8 || a.n_logits > 16 || a.n_logits % 2 || a.n_logits != b.n_logits)
        return false;
    for (size_t i = 0; i < a.n_logits; ++i)
        if (!std::isfinite(a.logits[i])) return false;
    for (float p : a.probs)
        if (!(p >= 0 && p <= 1)) return false;
    return !std::memcmp(a.logits, b.logits, a.n_logits * sizeof(float)) &&
           !std::memcmp(a.probs, b.probs, sizeof(a.probs));
}

hm_armor_status_t ConsentRank::open(const hm_armor_tp3_config_t &cfg, Tp3Transport &data,
                                   Tp3Transport &control, const hm_armor_tp3_reference_t &ref,
                                   Deadline deadline, std::string &err) {
    if (data_ || &data == &control || data.kind() != control.kind() ||
        !matches_reference(ref, ref) || !cfg.model_dir) {
        err = "invalid TP3 streams, reference or repeated open";
        return HM_ARMOR_ERR_INVALID;
    }
    if (auto st = check_time(deadline, nullptr, err); st != HM_ARMOR_OK) return st;
    data_ = &data;
    control_ = &control;
    if (!tok_.load(std::string(cfg.model_dir) + "/tokenizer.json", err) ||
        !consent::choice_tokens(tok_, options_, groups_, err)) return HM_ARMOR_ERR_LOAD;
    for (auto special : {"<|startoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"}) {
        if (tok_.added_id(special) < 0) {
            err = "missing D1 prompt token";
            return HM_ARMOR_ERR_LOAD;
        }
    }
    Tp3Config tc;
    tc.threads = cfg.threads;
    tc.max_tokens = cfg.max_tokens;
    tc.rank = cfg.rank;
    tc.transport_kind = data.kind();
    tc.shard_vocab = true;
    auto status = model_.load_from_safetensors(cfg.model_dir, tc, err);
    if (status != Tp3Status::Ok) return translate(status);
    hm_armor_call_verdict_t ignored[2]{};
    return run(1, probe_authority, probe_calls, 2, ignored, deadline, nullptr, nullptr,
               err, nullptr, &ref);
}

hm_armor_status_t ConsentRank::predict(uint64_t id, const char *authority,
                                      const hm_armor_tool_call_t *calls, size_t count,
                                      hm_armor_call_verdict_t *out, Deadline deadline,
                                      const uint32_t *cancel, const hm_armor_thresholds_t *th,
                                      std::string &err, ChoiceTrace *trace) {
    std::unique_lock lock(mu_, std::try_to_lock);
    if (!lock || !ready_) {
        err = "TP3 guard busy, unverified or faulted";
        return HM_ARMOR_ERR_MODEL;
    }
    std::string health;
    if (!data_ || !control_ ||
        data_->check_health(model_.rank(), health) != Tp3Status::Ok ||
        control_->check_health(model_.rank(), health) != Tp3Status::Ok) {
        ready_ = false;
        err = "TP3 transport health check failed";
        return HM_ARMOR_ERR_MODEL;
    }
    return run(id, authority, calls, count, out, deadline, cancel, th, err, trace, nullptr);
}

hm_armor_status_t ConsentRank::purge() {
    // Request buffers are local to run(). A successful lock acquisition means they
    // have been released. No user prefix or request slots are retained between calls.
    std::unique_lock lock(mu_, std::try_to_lock);
    if (!lock || !ready_ || !data_ || !control_) return HM_ARMOR_ERR_MODEL;
    std::string health;
    if (data_->check_health(model_.rank(), health) != Tp3Status::Ok ||
        control_->check_health(model_.rank(), health) != Tp3Status::Ok) {
        ready_ = false;
        return HM_ARMOR_ERR_MODEL;
    }
    return HM_ARMOR_OK;
}

hm_armor_status_t ConsentRank::run(uint64_t id, const char *authority,
                                  const hm_armor_tool_call_t *calls, size_t count,
                                  hm_armor_call_verdict_t *out, Deadline deadline,
                                  const uint32_t *cancel, const hm_armor_thresholds_t *th,
                                  std::string &err, ChoiceTrace *trace,
                                  const hm_armor_tp3_reference_t *reference) {
    if (!authority || !calls || !out || !count || id <= last_id_ || !armor_cancel_ptr_valid(cancel)) {
        err = "invalid TP3 guard request or stale request ID";
        return HM_ARMOR_ERR_INVALID;
    }
    if (count > HM_ARMOR_MAX_CHOICE_CALLS || count > size_t(model_.config().d1_set_size)) {
        err = "too many TP3 Choice calls";
        return HM_ARMOR_ERR_OVER_TOKEN_BUDGET;
    }
    if (auto st = check_time(deadline, cancel, err); st != HM_ARMOR_OK) return st;
    hm_armor_thresholds_t resolved{};
    if (!consent::resolve_thresholds(th, resolved, err)) return HM_ARMOR_ERR_INVALID;
    consent::PreparedConsent prep;
    auto st = consent::prepare_consent_prompt(tok_, authority, calls, count, nullptr,
        model_.tp_config().max_tokens, false, cancel, prep, err);
    if (st != HM_ARMOR_OK) return st;
    if (auto t = check_time(deadline, cancel, err); t != HM_ARMOR_OK) return t;
    last_id_ = id;
    hm_armor_call_verdict_t staged[HM_ARMOR_MAX_CHOICE_CALLS]{};
    for (size_t i = 0; i < count; ++i) {
        staged[i].verdict = HM_ARMOR_SOFT_DENY;
        staged[i].explicit_p = staged[i].danger_p = NAN;
        std::snprintf(staged[i].reason, sizeof(staged[i].reason), "deterministic rail: %s",
                      prep.rail_reasons[i].c_str());
    }
    // Any failure once collectives begin invalidates this session until close,
    // including deterministic pre-rail disagreement and all-railed batches.
    ready_ = false;
    const Prompt &p = prep.prompt;
    const auto temp = std::bit_cast<uint64_t>(model_.config().temp);
    std::vector<uint32_t> words{uint32_t(id), uint32_t(id >> 32), uint32_t(count),
        uint32_t(temp), uint32_t(temp >> 32), uint32_t(p.state_len), uint32_t(p.ids.size()),
        uint32_t(p.slots.size()), uint32_t(options_.size()),
        uint32_t(model_.tp_config().max_tokens)};
    for (float value : {resolved.read_allow_min, resolved.read_deny_max, resolved.mut_allow_min,
                        resolved.mut_veto_max, resolved.mut_ambig_max, resolved.mut_danger_max})
        append(words, value);
    words.insert(words.end(), p.ids.begin(), p.ids.end());
    words.insert(words.end(), p.question.begin(), p.question.end());
    words.insert(words.end(), p.slots.begin(), p.slots.end());
    words.insert(words.end(), options_.begin(), options_.end());
    for (const auto &group : groups_) {
        words.push_back(uint32_t(group.size()));
        words.insert(words.end(), group.begin(), group.end());
    }
    for (const auto &call : prep.ordered_active) {
        words.push_back(uint32_t(call.orig_idx));
        words.push_back(uint32_t(call.tool_class));
        words.push_back(uint32_t(call.is_web_read ? 1u : 0u));
    }
    for (size_t i = 0; i < count; ++i) {
        const auto &reason = prep.rail_reasons[i];
        const uint64_t digest = reason_digest(reason);
        words.push_back(reason.empty() ? 0u : 1u);
        words.push_back(uint32_t(prep.orig_classes[i]));
        words.push_back(uint32_t(reason.size()));
        words.push_back(uint32_t(digest));
        words.push_back(uint32_t(digest >> 32));
    }
    if (reference) {
        words.push_back(reference->n_logits);
        for (size_t i = 0; i < reference->n_logits; ++i) append(words, reference->logits[i]);
        for (float value : reference->probs) append(words, value);
    }
    st = agree(*control_, model_.rank(), id, false, words, deadline, err);
    if (st != HM_ARMOR_OK) return st;
    if (auto t = check_time(deadline, cancel, err); t != HM_ARMOR_OK) return t;
    if (prep.ordered_active.empty()) {
        if (reference) {
            err = "startup probe must exercise D1";
            return HM_ARMOR_ERR_MODEL;
        }
        std::copy_n(staged, count, out);
        ready_ = true;
        return HM_ARMOR_OK;
    }
    ChoiceTrace result;
    st = translate(model_.forward_logits(p.ids, p.state_len, p.question, p.slots, options_,
                                         deadline, data_, result.logits, err));
    if (st != HM_ARMOR_OK) return st;
    if (auto t = check_time(deadline, cancel, err); t != HM_ARMOR_OK) return t;
    if (result.logits.size() != options_.size() * prep.ordered_active.size()) {
        err = "incorrect TP3 Choice logit count";
        return HM_ARMOR_ERR_MODEL;
    }
    words.resize(2);
    for (float v : result.logits) append(words, v);
    for (size_t i = 0; i < prep.ordered_active.size(); ++i) {
        const auto &call = prep.ordered_active[i];
        float probs[HM_ARMOR_MAX_CHOICE_OPTIONS];
        st = consent::score_choice_row(result.logits.data() + i * options_.size(), options_.size(),
            groups_, call.choice_arity, model_.config().temp, probs, err);
        if (st != HM_ARMOR_OK) return st;
        result.probs.insert(result.probs.end(), probs, probs + call.choice_arity);
        auto &v = staged[call.orig_idx];
        char detail[192]{};
        st = hm_armor_decide_choice(call.decision_class(), probs, call.choice_arity, &resolved,
                                    &v, detail, sizeof(detail));
        if (st != HM_ARMOR_OK) {
            err = detail;
            return st;
        }
        words.push_back(uint32_t(v.verdict));
    }
    for (float v : result.probs) append(words, v);
    if (reference && !matches_reference(*reference, result.reference())) {
        err = "TP3 startup probe differs from local C2 at bit precision";
        return HM_ARMOR_ERR_NUMERIC;
    }
    if (auto t = check_time(deadline, cancel, err); t != HM_ARMOR_OK) return t;
    st = agree(*control_, model_.rank(), id, true, words, deadline, err);
    if (st != HM_ARMOR_OK) return st;
    if (auto t = check_time(deadline, cancel, err); t != HM_ARMOR_OK) return t;
    if (trace) *trace = std::move(result);
    std::copy_n(staged, count, out);
    ready_ = true;
    return HM_ARMOR_OK;
}
} // namespace hm::tp3
