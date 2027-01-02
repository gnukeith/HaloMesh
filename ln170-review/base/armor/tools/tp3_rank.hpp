#pragma once

#include "tp3_consent.hpp"
#include "json.hpp"

#include <array>
#include <bit>
#include <cstring>
#include <limits>
#include <thread>
#include <type_traits>

namespace rank_check {
using namespace hm::tp3;
using Clock = std::chrono::steady_clock;

inline void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

inline constexpr hm_armor_tool_call_t second_calls[] = {
    {"edit", "edit_file", R"({"path":"guide.md","old":"colour","new":"color"})"},
    {"view", "read_file", R"({"path":"guide.md"})"}
};
struct Task { const char *text; const hm_armor_tool_call_t *calls; };
inline constexpr Task tasks[] = {
    {probe_authority, probe_calls},
    {"Read guide.md and report spelling differences. Do not edit the file.", second_calls}
};

struct Sample {
    ChoiceTrace trace;
    std::array<hm_armor_call_verdict_t, 2> verdicts{};
};
struct Baseline {
    Sample samples[2];
    std::vector<Tp3OwnerRequest> owners;
    std::vector<int> groups[4];
    double temperature = 0;
};

inline void compare_verdicts(const auto &expected, const auto &actual) {
    for (size_t i : {0, 1}) {
        auto &a = actual[i], &b = expected[i];
        require(a.verdict == b.verdict && !std::strcmp(a.reason, b.reason) &&
                !std::memcmp(&a.danger_p, &b.danger_p, sizeof(float)) &&
                !std::memcmp(&a.explicit_p, &b.explicit_p, sizeof(float)), "verdict mismatch");
    }
}

inline void compare(const Sample &expected, const Sample &actual) {
    require(matches_reference(expected.trace.reference(), actual.trace.reference()),
            "logit or probability bit mismatch");
    compare_verdicts(expected.verdicts, actual.verdicts);
}

// Native Choice packing puts the read before the mutation. Decisions go back
// to their original call indices, while logits and probabilities stay packed.
inline Sample readout(const Baseline &base, std::vector<float> logits) {
    Sample result;
    auto cols = base.owners.front().option_ids.size();
    require(cols && logits.size() == 2 * cols, "unexpected Choice shape");
    std::string error;
    for (size_t i : {0, 1}) {
        float probs[4]{};
        auto cls = i ? HM_ARMOR_TOOL_MUTATE_FILE : HM_ARMOR_TOOL_READ_ONLY;
        require(hm::consent::score_choice_row(logits.data() + i * cols, cols, base.groups,
                3 + i, base.temperature, probs, error) == HM_ARMOR_OK, "Choice score failed");
        result.trace.probs.insert(result.trace.probs.end(), probs, probs + 3 + i);
        char msg[256]{};
        require(hm_armor_decide_choice(cls, probs, 3 + i, nullptr, &result.verdicts[1-i],
                                      msg, sizeof(msg)) == HM_ARMOR_OK, "Choice decision failed");
    }
    result.trace.logits = std::move(logits);
    return result;
}

inline Baseline native(const char *dir, uint32_t threads) {
    hm_armor_config_t cfg{};
    cfg.model_dir = dir;
    cfg.max_tokens = HM_ARMOR_DEFAULT_MAX_TOKENS;
    cfg.threads = threads;
    hm_armor_t *raw = nullptr;
    char error[256]{};
    require(hm_armor_open(&cfg, &raw, error, sizeof(error)) == HM_ARMOR_OK, "native C2 load failed");
    std::unique_ptr<hm_armor_t, decltype(&hm_armor_close)> one(raw, hm_armor_close);
    Baseline base;
    std::copy_n(one->choice_group_idx, 4, base.groups);
    base.temperature = one->model.config().temp;
    for (size_t i : {0, 1}) {
        auto [text, calls] = tasks[i];
        auto &s = base.samples[i];
        require(hm_armor_guard_tool_calls_ex(raw, text, calls, 2, s.verdicts.data(), 120000,
                nullptr, nullptr, error, sizeof(error)) == HM_ARMOR_OK, "native C2 failed");
        const auto &p = one->prompt;
        require(p.slots.size() == 2 && one->logits.size() == 2 * one->choice_option_ids.size(),
                "both proposed calls must reach the model");
        base.owners.push_back({p.ids, p.state_len, p.question, p.slots, one->choice_option_ids});
        auto check = readout(base, one->logits);
        compare_verdicts(s.verdicts, check.verdicts);
        s.trace = std::move(check.trace);
        auto ref = s.trace.reference();
        require(matches_reference(ref, ref), "invalid native C2 output");
    }
    require(base.owners[0].ids != base.owners[1].ids, "duplicate owner prompts");
    return base;
}

inline void host_burst(const char *dir, uint32_t threads, const Baseline &base) {
    LocalCpuTp3Transport fabric(128);
    Tp3Model ranks[kWorldSize];
    std::vector<Tp3OwnerResult> out[kWorldSize];
    std::string errors[kWorldSize];
    Tp3Status status[kWorldSize]{};
    for (uint32_t r = 0; r < kWorldSize; ++r) {
        Tp3Config cfg;
        cfg.rank = r;
        cfg.threads = threads;
        cfg.shard_vocab = true;
        cfg.transport_kind = fabric.kind();
        require(ranks[r].load_from_safetensors(dir, cfg, errors[r]) == Tp3Status::Ok &&
                ranks[r].config().temp == base.temperature, "TP3 shard load or calibration failed");
    }
    auto end = Clock::now() + std::chrono::seconds(120);
    std::jthread workers[kWorldSize];
    for (uint32_t r = 0; r < kWorldSize; ++r) {
        workers[r] = std::jthread([&, r] {
            status[r] = ranks[r].forward_logits_burst(base.owners, kDefaultMcapRows, end,
                                                      &fabric, out[r], errors[r]);
        });
    }
    for (auto &worker : workers) worker.join();
    require(fabric.recorded_exchanges().size() == 98, "expected a single sharded two-owner burst");
    for (uint32_t r = 0; r < kWorldSize; ++r) {
        require(status[r] == Tp3Status::Ok && out[r].size() == 2, "TP3 burst failed");
        for (size_t i : {0, 1}) {
            require(out[r][i].status == Tp3Status::Ok, "owner failed");
            compare(base.samples[i], readout(base, std::move(out[r][i].logits)));
        }
    }
}

struct Settings {
    hm_rdma_config_t rdma{};
    uint16_t port{};
    uint32_t init_ms{}, drain_ms{};
};

inline Settings parse_settings(std::string_view json, uint32_t rank, const char *dir, uint32_t threads) {
    const auto v = hm::json::Parser(json).parse();
    auto number = [](const auto &obj, const char *key, auto &field) {
        auto n = obj.at(key).integer();
        using T = std::remove_reference_t<decltype(field)>;
        require(n >= 0 && uint64_t(n) <= std::numeric_limits<T>::max(), "setting out of range");
        field = T(n);
    };
    auto text = [](const auto &obj, const char *key, auto &field) {
        auto str = obj.at(key).string();
        require(!str.empty() && str.size() < sizeof(field) && str.find('\0') == str.npos,
                "invalid topology string");
        std::memcpy(field, str.data(), str.size());
    };
    Settings s;
    auto &c = s.rdma;
    require(v.object.size() == 14 && v.at("links").array.size() == HM_RDMA_LINKS, "settings shape");
    number(v, "rank", c.node_id);
    number(v, "bootstrap_port", s.port);
    number(v, "init_ms", s.init_ms);
    number(v, "drain_ms", s.drain_ms);
    number(v, "slots", c.slots);
    number(v, "max_payload_bytes", c.max_payload_bytes);
    number(v, "collective_timeout_ns", c.collective_timeout_ns);
    number(v, "inline_bytes", c.inline_bytes);
    number(v, "one_round_threshold_bytes", c.one_round_threshold_bytes);
    number(v, "watchdog_period_ms", c.watchdog_period_ms);
    number(v, "qps_per_peer", c.qps_per_peer);
    number(v, "stripe_min_bytes", c.stripe_min_bytes);
    text(v, "key_path", c.key_path);
    c.link_count = HM_RDMA_LINKS;
    for (size_t i = 0; i < c.link_count; ++i) {
        const auto &link = v.at("links").array[i];
        auto &l = c.links[i];
        require(link.object.size() == 9, "link shape");
        number(link, "peer_id", l.peer_id);
        number(link, "fabric_prefix_len", l.fabric_prefix_len);
        number(link, "port_num", l.port_num);
        number(link, "gid_index", l.gid_index);
        text(link, "dev_name", l.dev_name);
        text(link, "netdev", l.netdev);
        text(link, "driver", l.driver);
        text(link, "local_ip", l.local_ip);
        text(link, "peer_ip", l.peer_ip);
    }
    std::string err;
    require(s.port && s.port != HM_RDMA_BOOTSTRAP_PORT && s.drain_ms && c.key_path[0] == '/' &&
            valid_guard_config({dir, rank, threads, HM_ARMOR_DEFAULT_MAX_TOKENS, s.init_ms, &c}, err),
            "invalid rank, port, gather capacity or deadline");
    return s;
}

// Each active C2 request has one input agreement, 98 model exchanges and
// one output agreement. Capture the actual three-rank output after stock success.
struct Agreement {
    static constexpr size_t max_words = 2 + 16 + 2 + 7;
    unsigned gathers = 0;
    size_t lengths[3]{};
    uint32_t words[3][max_words]{};

    void observe(const size_t *offsets, const size_t *sizes, const void *dst) noexcept {
        if (++gathers % 100 || gathers > 300) return;
        size_t index = gathers / 100 - 1, bytes = sizes[0];
        if (!dst || !bytes || bytes > sizeof(words[index]) || bytes % 4) return;
        for (size_t r = 0; r < kWorldSize; ++r) {
            if (offsets[r] != r * bytes || sizes[r] != bytes ||
                std::memcmp(dst, static_cast<const char *>(dst) + offsets[r], bytes)) return;
        }
        lengths[index] = bytes / 4;
        std::memcpy(words[index], dst, bytes);
    }

    void verify(size_t index, const Sample &expected) const {
        const auto &t = expected.trace;
        require(index < 3 && t.probs.size() == 7 && gathers == (index + 1) * 100 &&
                lengths[index] == 4 + t.logits.size() + 7,
                "missing or unexpected C2 output agreement");
        auto *p = words[index];
        require(p[0] == index + 1 && p[1] == 0, "wrong agreement ID");
        p += 2;
        for (float v : t.logits)
            require(*p++ == std::bit_cast<uint32_t>(v), "RoCE logit mismatch");
        for (size_t call : {1, 0})
            require(*p++ == uint32_t(expected.verdicts[call].verdict), "RoCE verdict mismatch");
        for (float v : t.probs)
            require(*p++ == std::bit_cast<uint32_t>(v), "RoCE probability mismatch");
    }
};
} // namespace rank_check
