// D225 — transplantable integrated decode caller replay (host only).
// Production slices bound from pinned y20 candidate/base by extract.py.
#pragma once

#include "runtime_internal.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <atomic>
#include <cfenv>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace hmrt {
namespace d225 {

struct D328PendingEvent {
    hm_token_event_t event{};
    std::string text;
};

inline double now_ns() {
    using clk = std::chrono::steady_clock;
    return double(std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now().time_since_epoch()).count());
}
enum Stage {
    ST_PROPOSE, ST_PLAN, ST_PLAN_WIRE, ST_GATE, ST_PROJ, ST_PACKET, ST_MERGE,
    ST_SELECT, ST_INNER, ST_TLOGITS, ST_VERIFY, ST_ROLLBACK, ST_COMMIT_CB, ST_COUNT
};
[[maybe_unused]] static const char *kStageName[ST_COUNT] = {
    "propose", "plan", "plan_wire", "gate", "proj_mock", "packet", "merge",
    "select", "inner_agree", "target_logits", "verify", "rollback", "commit_cb"
};

struct Row528 {
    uint32_t w[132]{};
    bool operator==(const Row528 &o) const { return std::memcmp(w, o.w, sizeof(w)) == 0; }
};
inline void row_fill(Row528 &r, uint32_t layer, uint32_t pos, uint32_t tok, uint32_t seq) {
    std::memset(r.w, 0, sizeof(r.w));
    r.w[0] = 0x528u ^ layer;
    r.w[1] = pos;
    r.w[2] = tok;
    r.w[3] = seq;
    r.w[130] = layer * 131u + pos;
    r.w[131] = tok * 2654435761u;
}

struct HexEvent {
    uint64_t step_id = 0;
    uint32_t seq_id = 0, index = 0, flags = 0, slot_index = 0, token_id = 0;
    bool operator==(const HexEvent &) const = default;
};

struct SeqTrack {
    uint32_t seq_id = 0, emitted_base = 0;
    uint64_t next_index = 0, count = 0;
    uint32_t max_tokens = 0;
    uint32_t step_count = 0, last_token_id = 0, last_flags = 0;
    uint64_t final_seq = 0;
    bool sink_rejected = false;
    std::vector<uint32_t> emitted_tokens;
};

struct SlotState {
    SeqState seq;
    std::vector<Row528> ring;
    std::vector<uint8_t> comp;
    std::vector<uint32_t> pages;
    std::map<uint32_t, std::array<uint32_t, 128>> page_rec;
    int64_t eng[3] = {-1, -1, -1};
    uint32_t pred_pos = 0, pred_tok = 0;
    bool pred_valid = false;
    SeqTrack tr;
    std::vector<uint32_t> stream;
    int term = 0; // 0 active, 1 stop, 2 length, 3 err-sink, 4 err-status, 5 err-empty
    uint32_t anchor = 0;
};

struct ScenarioCfg {
    unsigned S = 1, K = 2;
    int mode = 0; // 0 greedy, 1 onehot filtered (sampler change), 2 sparse lossless unfiltered
    float temp = 0.7f, top_p = 0.95f;
    uint32_t top_k = 0;
    uint32_t suffix_limit = 128, suffix_min = 4;
    uint32_t dspine2_k = 2, multi_k = 2, max_active = 8;
    float min_cum_prob = 0.30f;
    bool adaptive = true;
    std::vector<float> ema;
    std::vector<uint32_t> max_tokens;
    std::vector<uint32_t> start_pos;
    std::vector<uint32_t> seeds;
    std::array<int, 3> rounding{FE_TONEAREST, FE_TONEAREST, FE_TONEAREST};
    bool full_history = false;
    uint32_t eos_id = 1;
    int eos_m = -1;
};

inline uint64_t dmix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}
inline uint32_t true_token(uint32_t seq_id, uint32_t m, int eos_m, uint32_t eos_id) {
    if (eos_m >= 0 && int(m) == eos_m) return eos_id;
    constexpr uint32_t base = 86208u; // rank2 vocab shard
    uint64_t z = dmix64(uint64_t(seq_id) * 0x9e3779b97f4a7c15ULL +
                       (uint64_t(m) + 1u) * 0xd6e8feb86659fd93ULL);
    return base + uint32_t(z % uint64_t(kVocab - base));
}
inline uint32_t wrong_token(uint32_t seq_id, uint32_t m) {
    constexpr uint32_t base = 86208u, span = uint32_t(kVocab) - base;
    uint32_t t = true_token(seq_id, m, -1, 0);
    uint32_t w = base + ((t - base + 17u + (m * 13u) % 977u) % span);
    if (w == t) w = base + ((w - base + 1u) % span);
    return w;
}
inline bool plan_ok(const StepPlan &p) {
    if (p.rows.empty() || p.slots.empty()) return false;
    if (!p.spec_verify) {
        if (p.rows.size() != p.slots.size()) return false;
        for (uint32_t i = 0; i < p.slots.size(); ++i) {
            const auto &sm = p.slots[i];
            const auto &r = p.rows[i];
            if (sm.kind || sm.token_count != 1 || r.seq_id != sm.seq_id || r.slot_index != i ||
                r.kind || r.abs_pos != sm.pos || r.token_id >= uint32_t(kVocab))
                return false;
        }
        return true;
    }
    if (p.slots.size() > 1) return valid_spec_batch(p);
    if (p.slots.size() != 1 || p.rows.size() > kSpecMaxRows) return false;
    const auto &sm = p.slots[0];
    if (sm.kind || sm.token_count != p.rows.size()) return false;
    for (uint32_t i = 0; i < p.rows.size(); ++i) {
        const auto &r = p.rows[i];
        if (r.seq_id != sm.seq_id || r.slot_index != 0 || r.kind || r.abs_pos != sm.pos + i ||
            r.token_id >= uint32_t(kVocab) || (i && r.token_id != p.spec_drafts[i - 1]))
            return false;
    }
    return true;
}
inline uint32_t prior_token(uint32_t seq_id, uint32_t t) {
    return 1000u + uint32_t((uint64_t(t) * 131u + uint64_t(seq_id) * 977u) % 60000u);
}

struct Sync3 {
    std::mutex m;
    std::condition_variable cv;
    int arrived = 0, gen = 0;
    void wait() {
        std::unique_lock<std::mutex> l(m);
        int g = gen;
        if (++arrived == 3) {
            arrived = 0;
            ++gen;
            cv.notify_all();
        } else {
            cv.wait(l, [&] { return gen != g; });
        }
    }
};

struct GatherSlot {
    uint64_t id = UINT64_MAX;
    uint8_t mask = 0;
    int left = 0;
    bool done = false;
};
struct GatherBar {
    std::mutex m;
    std::condition_variable cv;
    std::array<GatherSlot, 8> slots{};
    uint64_t next_id = 1;
    double timeout_ms = 100.0;
    unsigned partial = 0;
    unsigned arrive(unsigned rank) {
        std::unique_lock<std::mutex> l(m);
        int idx = -1;
        for (int i = 0; i < 8; ++i) {
            auto &s = slots[i];
            bool free = s.id == UINT64_MAX || (s.done && s.left >= __builtin_popcount(unsigned(s.mask)));
            if (!free && !s.done && !(s.mask & (1u << rank))) { idx = i; break; }
        }
        if (idx < 0) {
            for (int i = 0; i < 8; ++i) {
                auto &s = slots[i];
                bool free = s.id == UINT64_MAX || (s.done && s.left >= __builtin_popcount(unsigned(s.mask)));
                if (free) { s = GatherSlot{}; s.id = next_id++; idx = i; break; }
            }
        }
        if (idx < 0) return 0;
        auto &s = slots[idx];
        s.mask |= uint8_t(1u << rank);
        int pop = __builtin_popcount(unsigned(s.mask));
        if (pop == 3 && !s.done) { s.done = true; cv.notify_all(); }
        else if (!s.done) {
            auto deadline = std::chrono::steady_clock::now() +
                            std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                std::chrono::duration<double, std::milli>(timeout_ms));
            if (!cv.wait_until(l, deadline, [&] { return s.done; })) {
                if (!s.done) { s.done = true; ++partial; cv.notify_all(); }
            }
        }
        unsigned out = s.mask;
        int np = __builtin_popcount(unsigned(s.mask));
        ++s.left;
        cv.notify_all();
        if (s.left < np) cv.wait(l, [&] { return s.left >= np; });
        return out;
    }
};

enum D325FaultType {
    D325_FT_NONE = 0,
    D325_FT_ASYM_AFTER_DATA,
    D325_FT_LATE_DMA,
    D325_FT_ABORT_BEFORE,
    D325_FT_ABORT_AFTER,
    D325_FT_LAUNCH_TIMEOUT,
};

struct D325Fault {
    std::string match = "*";   /* exact label or prefix ending in '*' */
    int channel = -1;           /* 0 allgather, 1 inline, -1 any */
    int rank = 2;
    int type = D325_FT_NONE;
    int phase = -1;             /* gate phase 0 propose, 1 resolve; -1 any */
    int ordinal = -1;           /* gate ordinal; -1 any */
    int skip = 0;               /* matching calls to skip before firing */
    int remaining = 1;          /* matching calls to fire */
};

struct D325Event {
    uint64_t step_tag = 0;
    uint64_t order = 0;
    int rank = 0;
    int channel = 0;            /* 0 allgather, 1 inline */
    uint64_t call_idx = 0;
    uint64_t seq = 0;
    std::string label;
    int status = 0;
    bool posted = false;
    bool data_ready = false;
    std::string fault;
    int gate_phase = -1;
    int gate_ordinal = -1;
    int gate_kind = 0;
    size_t bytes = 0;
    bool late = false;
    bool peer_posted = false;
};

struct GateWire {
    bool enabled = false;
    double timeout_ms = 25.0;
    double late_dma_ms = 0.0;
    std::mutex m;
    std::condition_variable cv;
    bool fatal = false;
    std::array<bool, 3> fatal_r{};
    struct InlBox {
        bool posted = false;
        uint32_t len = 0;
        uint64_t post_ns = 0;
        std::array<uint8_t, HM_RDMA_INLINE_MAX_BYTES> bytes{};
    };
    struct AgBox {
        bool posted = false;
        size_t bytes = 0;
        uint64_t post_ns = 0;
        std::vector<uint8_t> data;
    };
    std::map<uint64_t, std::array<InlBox, 3>> inl_boxes;
    std::map<uint64_t, std::array<AgBox, 3>> ag_boxes;
    uint64_t inl_next[3]{}, ag_next[3]{};
    std::array<uint64_t, 3> ag_call_idx{}, inl_call_idx{};
    /* gate allgather (y23 gate / mb4 body) */
    std::array<uint64_t, 3> ag_ok{}, ag_calls{}, ag_bytes{}, ag_timeouts{};
    /* packet allgather */
    std::array<uint64_t, 3> pkt_ag_ok{}, pkt_ag_calls{}, pkt_ag_bytes{}, pkt_ag_timeouts{};
    /* hybrid inline */
    std::array<uint64_t, 3> inl_ok{}, inl_calls{}, inl_bytes{}, inl_timeouts{};
    /* mb4 gate header inline */
    std::array<uint64_t, 3> ginl_ok{}, ginl_calls{}, ginl_bytes{}, ginl_timeouts{};
    /* inner agreement inline */
    std::array<uint64_t, 3> agree_ok{}, agree_calls{}, agree_bytes{}, agree_timeouts{};
    std::array<uint64_t, 3> ag_fail{}, pkt_ag_fail{}, inl_fail{}, ginl_fail{}, agree_fail{};
    std::array<double, 3> ag_ns{}, pkt_ag_ns{}, inl_ns{}, ginl_ns{}, agree_ns{};
    /* post-step callback authority completion exchange */
    std::array<uint64_t, 3> auth_ok{}, auth_calls{}, auth_bytes{}, auth_timeouts{}, auth_fail{};
    std::array<double, 3> auth_ns{};
    std::array<uint64_t, 3> proj_calls{}, pkt_calls{}, merge_calls{}, hybrid_calls{};
    std::vector<D325Fault> faults;
    std::vector<D325Event> events;
    uint64_t event_order = 0;
    uint64_t step_tag = 0;

    void reset_all() {
        std::lock_guard<std::mutex> l(m);
        fatal = false;
        fatal_r = {};
        inl_boxes.clear();
        ag_boxes.clear();
        inl_next[0] = inl_next[1] = inl_next[2] = 0;
        ag_next[0] = ag_next[1] = ag_next[2] = 0;
        ag_call_idx = {}; inl_call_idx = {};
        ag_ok = {}; ag_calls = {}; ag_bytes = {}; ag_timeouts = {}; ag_ns = {};
        pkt_ag_ok = {}; pkt_ag_calls = {}; pkt_ag_bytes = {}; pkt_ag_timeouts = {};
        pkt_ag_ns = {};
        inl_ok = {}; inl_calls = {}; inl_bytes = {}; inl_timeouts = {}; inl_ns = {};
        ginl_ok = {}; ginl_calls = {}; ginl_bytes = {}; ginl_timeouts = {}; ginl_ns = {};
        agree_ok = {}; agree_calls = {}; agree_bytes = {}; agree_timeouts = {}; agree_ns = {};
        ag_fail = {}; pkt_ag_fail = {}; inl_fail = {}; ginl_fail = {}; agree_fail = {};
        auth_ok = {}; auth_calls = {}; auth_bytes = {}; auth_timeouts = {}; auth_fail = {};
        auth_ns = {};
        proj_calls = {}; pkt_calls = {}; merge_calls = {}; hybrid_calls = {};
        faults.clear();
        events.clear();
        event_order = 0;
        step_tag = 0;
    }
    void add_fault(const D325Fault &f) {
        std::lock_guard<std::mutex> l(m);
        faults.push_back(f);
    }
    void begin_step(uint64_t tag) {
        std::lock_guard<std::mutex> l(m);
        step_tag = tag;
        events.clear();
    }
    void record(const D325Event &ev_in) {
        D325Event ev = ev_in;
        ev.step_tag = step_tag;
        ev.order = event_order++;
        events.push_back(ev);
    }
};

struct D325Tls {
    bool pending_gate_body = false;
    int gate_phase = 0;
    int gate_ordinal = 0;
};
inline thread_local D325Tls g_d325_tls;

inline bool d325_match(const std::string &pat, const std::string &label) {
    if (pat.empty() || pat == "*") return true;
    if (pat.back() == '*') return label.compare(0, pat.size() - 1, pat, 0, pat.size() - 1) == 0;
    return pat == label;
}

inline const char *d325_fault_name(int t) {
    switch (t) {
    case D325_FT_ASYM_AFTER_DATA: return "asym_after_data";
    case D325_FT_LATE_DMA: return "late_dma";
    case D325_FT_ABORT_BEFORE: return "abort_before";
    case D325_FT_ABORT_AFTER: return "abort_after";
    case D325_FT_LAUNCH_TIMEOUT: return "launch_timeout";
    default: return "none";
    }
}

inline int d325_pick_fault(GateWire &f, int rank, int channel, const std::string &label,
                           int gate_phase, int gate_ordinal) {
    for (auto &sp : f.faults) {
        if (sp.rank != rank || sp.remaining <= 0) continue;
        if (sp.channel >= 0 && sp.channel != channel) continue;
        if (sp.phase >= 0 && sp.phase != gate_phase) continue;
        if (sp.ordinal >= 0 && sp.ordinal != gate_ordinal) continue;
        if (!d325_match(sp.match, label)) continue;
        if (sp.skip > 0) { --sp.skip; continue; }
        --sp.remaining;
        return sp.type;
    }
    return D325_FT_NONE;
}

inline std::string d325_classify_ag(int channel, const uint8_t *local, size_t bytes,
                                    int &phase, int &ordinal, int &kind) {
    phase = ordinal = -1; kind = 0;
    if (bytes >= 24u * sizeof(uint32_t)) {
        uint32_t w0 = 0, w2 = 0, w5 = 0, w21 = 0;
        std::memcpy(&w0, local, 4);
        std::memcpy(&w2, local + 2 * 4, 4);
        std::memcpy(&w5, local + 5 * 4, 4);
        std::memcpy(&w21, local + 21 * 4, 4);
        if (w0 == 0x484d4732u) {
            ordinal = int(w2); phase = int(w5 & 1u); kind = int(w21);
            if (kind == 1) return "gate.group.ag";
            if (kind == 2) return "gate.terminal.ag";
            return "gate.other.ag";
        }
    }
    if (channel == 0 && g_d325_tls.pending_gate_body) {
        phase = g_d325_tls.gate_phase;
        ordinal = g_d325_tls.gate_ordinal;
        kind = 1;
        g_d325_tls.pending_gate_body = false;
        return "gate.group.body";
    }
    return "packet";
}

inline std::string d325_classify_inl(const uint8_t *local, size_t len,
                                     int &phase, int &ordinal, int &kind) {
    phase = ordinal = -1; kind = 0;
    if (len >= 24u * sizeof(uint32_t)) {
        uint32_t w0 = 0, w2 = 0, w5 = 0, w21 = 0;
        std::memcpy(&w0, local, 4);
        std::memcpy(&w2, local + 2 * 4, 4);
        std::memcpy(&w5, local + 5 * 4, 4);
        std::memcpy(&w21, local + 21 * 4, 4);
        if (w0 == 0x484d4731u) {
            ordinal = int(w2); phase = int(w5 & 1u); kind = int(w21);
            if (kind == 1) {
                g_d325_tls.pending_gate_body = true;
                g_d325_tls.gate_phase = phase;
                g_d325_tls.gate_ordinal = ordinal;
                return "gate.group.hdr";
            }
            g_d325_tls.pending_gate_body = false;
            if (kind == 2) return "gate.terminal.hdr";
            return "gate.other.hdr";
        }
    }
    uint32_t w0 = 0;
    if (len >= 4) std::memcpy(&w0, local, 4);
    if (len == 12u && w0 == 0x484d4842u) return "authority.ack";
    if (len == 84u && w0 == 0x484d4831u) return "hybrid";
    if (len == 32u) return "hybrid";
    if (len == 20u) return "agree.k";
    if (len == 72u) return "agree.sel";
    return "inline.other";
}

struct InnerRound {
    uint64_t id = UINT64_MAX;
    std::array<unsigned, 3> status{};
    std::array<std::array<uint8_t, 96>, 3> data{};
    std::array<size_t, 3> len{};
    std::array<bool, 3> present{};
    int arrived = 0, consumed = 0, participants = 0, left = 0;
    bool done = false;
    unsigned code = 0;
    std::array<uint8_t, 96> result_data{};
};

struct InnerMsg {
    std::mutex m;
    std::condition_variable cv;
    std::array<InnerRound, 8> slots{};
    uint64_t next_id = 1;
    double timeout_ms = 100.0;
    unsigned rounds = 0, mismatches = 0, partial = 0;
    uint64_t bytes = 0;

    void finish_locked(InnerRound &b, size_t n, bool check_equal, unsigned owner_rank) {
        b.participants = b.arrived;
        unsigned codes[3] = {HM_ENGINE_OK, HM_ENGINE_OK, HM_ENGINE_OK};
        for (unsigned r = 0; r < 3; ++r)
            if (b.present[r]) codes[r] = b.status[r];
        std::sort(codes, codes + 3);
        unsigned code = HM_ENGINE_OK;
        for (unsigned c : codes)
            if (c != HM_ENGINE_OK) { code = c; break; }
        unsigned src = b.present[owner_rank] ? owner_rank : 0;
        if (!b.present[src])
            for (unsigned r = 0; r < 3; ++r)
                if (b.present[r]) { src = r; break; }
        if (code == HM_ENGINE_OK && n) {
            if (b.len[src] != n) code = HM_ENGINE_E_PROTOCOL;
            else std::memcpy(b.result_data.data(), b.data[src].data(), n);
            if (check_equal)
                for (unsigned r = 0; r < 3; ++r) {
                    if (!b.present[r] || r == src) continue;
                    if (b.len[r] != n || std::memcmp(b.data[r].data(), b.data[src].data(), n) != 0) {
                        ++mismatches;

                        break;
                    }
                }
        }
        b.code = code;
        ++rounds;
        bytes += uint64_t(b.participants) * (n + 4u);
    }

    hm_engine_status_t exchange(unsigned rank, hm_engine_status_t local_st, const void *payload,
                                size_t n, void *out, unsigned owner_rank = 0u,
                                bool check_equal = true) {
        if (n > 96) return HM_ENGINE_E_INVALID;
        std::unique_lock<std::mutex> l(m);
        int idx = -1;
        for (int i = 0; i < 8; ++i) {
            auto &b = slots[i];
            bool free = b.id == UINT64_MAX ||
                        (b.done && b.left >= b.participants && b.participants > 0);
            if (!free && !b.done && !b.present[rank] && b.arrived < 3) { idx = i; break; }
        }
        if (idx < 0) {
            for (int i = 0; i < 8; ++i) {
                auto &b = slots[i];
                bool free = b.id == UINT64_MAX ||
                            (b.done && b.left >= b.participants && b.participants > 0);
                if (free) {
                    b = InnerRound{};
                    b.id = next_id++;
                    idx = i;
                    break;
                }
            }
        }
        if (idx < 0) return HM_ENGINE_E_CAPACITY;
        InnerRound &b = slots[idx];

        b.status[rank] = unsigned(local_st);
        b.len[rank] = n;
        b.present[rank] = true;
        if (n) std::memcpy(b.data[rank].data(), payload, n);
        ++b.arrived;
        if (b.arrived == 3 && !b.done) {
            finish_locked(b, n, check_equal, owner_rank);
            b.done = true;
            cv.notify_all();
        } else if (!b.done) {
            auto deadline = std::chrono::steady_clock::now() +
                            std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                std::chrono::duration<double, std::milli>(timeout_ms));
            cv.wait_until(l, deadline, [&] { return b.done; });
            if (!b.done) {
                ++partial;
                finish_locked(b, n, check_equal, owner_rank);
                b.done = true;
                cv.notify_all();
            }
        }
        unsigned code = b.code;

        if (code == HM_ENGINE_OK && n) std::memcpy(out, b.result_data.data(), n);
        int np = b.participants;
        ++b.consumed;
        cv.notify_all();
        if (b.consumed < np) cv.wait(l, [&] { return b.consumed >= np; });
        ++b.left;
        cv.notify_all();
        return hm_engine_status_t(code);
    }
};

struct StepInput {
    uint64_t propose_step = 1, plan_step = 2;
    bool probe_only = false;
    bool swap_rank2 = false;
    bool sampler_change = false;
    std::vector<int> miss_rel; // per slot draft index to corrupt (-1 none)
    int eos_m = -1;
    bool sink_close = false;
    int sink_slot = 0;
    uint32_t sink_at = 0;
    bool cb_bad = false;
    int cb_slot = 0;
    uint32_t cb_at = 0;
    bool missing_rank = false;
    int missing_id = 2;
    bool expect_terminal = false;
    bool late_error_rank2 = false;
    int h_reject_at = -1;
    int anchor_rank = -1;
    int anchor_slot = 0;
    uint32_t anchor_xor = 0;
};

struct StepStats {
    std::array<unsigned, 3> status{};
    std::array<unsigned, 3> entries{};
    std::array<unsigned, 3> commits_r{};
    std::array<unsigned, 3> attempted{};
    std::array<unsigned, 3> rows{};
    std::array<size_t, 3> packet{};
    std::array<size_t, 3> trim{};
    std::array<std::array<double, ST_COUNT>, 3> per_ns{};
    size_t plan_wire_bytes = 0;
    size_t gate_bytes = 0;
    size_t inner_bytes = 0;
    unsigned gate_rounds = 0, gate_timeouts = 0;
    unsigned hybrid_rounds = 0, hybrid_timeouts = 0;
    size_t hybrid_bytes = 0;
    std::array<size_t, 3> gate_bytes_r{}, hybrid_bytes_r{};
    std::array<double, 3> gate_ns_r{}, hybrid_ns_r{};
    unsigned proj_calls = 0, pkt_calls = 0, merge_calls = 0, hybrid_calls = 0;
    unsigned inner_rounds = 0, inner_mismatch = 0;
    unsigned plan_rows = 0, draft_tokens = 0, offered = 0, max_k = 0, plan_slots = 0;
    unsigned plan_count_min = 0, plan_count_max = 0;
    std::vector<unsigned> plan_counts;
    std::array<uint32_t, 3> offer0{};
    std::array<std::vector<std::pair<unsigned, unsigned>>, 3> drafts;
    std::array<std::vector<HexEvent>, 3> events;
    std::array<std::vector<std::vector<uint32_t>>, 3> emitted;
    std::array<std::vector<int>, 3> terms;
    unsigned rollback_slots = 0, rollback_rows = 0, ring_restore_rows = 0;
    unsigned comp_replays = 0, pages_released = 0, page_table_stores = 0;
    uint64_t journal_bytes = 0, ring_bytes = 0, comp_bytes = 0;
    unsigned corrections = 0, bonuses = 0, eos_stops = 0, commits = 0;
    unsigned callbacks = 0, sink_rejects = 0, term_stop = 0, term_len = 0, term_err = 0;
    std::array<double, 3> verify_rank_ns{};
    unsigned auth_rounds = 0, auth_timeouts = 0, auth_calls = 0;
    size_t auth_bytes = 0;
    std::array<size_t, 3> auth_bytes_r{};
    std::array<double, 3> auth_ns_r{};
    unsigned h_callbacks = 0, h_tokens = 0, h_status = 0, h_health = 0;
    bool h_broken = false;
};

// Fixture-shaped mock workspace (set before resolve/commit).
struct RankWorld {
    int rank = 0;
    SlotState *slots = nullptr;
    unsigned nslots = 0;
    const ScenarioCfg *cfg = nullptr;
    const StepInput *in = nullptr;
    StepStats *st = nullptr;
    InnerMsg *inner = nullptr;
    GatherBar *pkt_bar = nullptr;
    std::array<std::vector<uint32_t>, 3> *pkt_ids = nullptr;
    std::array<std::vector<float>, 3> *pkt_vals = nullptr;
    std::vector<uint32_t> local_ids, merged_ids;
    std::vector<float> local_vals, merged_vals;
};

} // namespace d225
} // namespace hmrt

namespace hmrt {
using namespace d225;

struct Fixture {
    d225::GateWire *wire = nullptr;
    unsigned entries = 0, attempted = 0;
    bool refused = false;
    struct { unsigned rank = 0; } cfg;
    /* Real ModelWeights::dspine2 is std::unique_ptr<Dspine2W>; mirror that type so
     * uint32_t(e.w.dspine2) is ill-formed and bool(e.w.dspine2) is required. */
    struct { bool dfly = false; std::unique_ptr<int> dspine2 = std::make_unique<int>(1);
             uint32_t dspark_k = kMtpBlock; uint32_t head_rows = 43093, head_off = 0; } w;
    bool adaptive = true;
    bool rdma_zero_copy = true, tier1_fusions = false;
    void *pipe = nullptr;
    uint64_t spec_q_slab_mask = 0;
#include "types.inc"
    std::vector<SeqState *> slot_seq;
    std::vector<double> p_probs_buf;
    Fabric fabric;
    RankWorld *rw = nullptr;
    struct DraftStat {
        unsigned rows = 0, slots = 0, max_k = 0;
        size_t packet_per_rank = 0, trim_per_rank = 0;
    } ds;
};

using FixtureRunner = hm_engine_status_t(Fixture &, const DraftBatch &, uint64_t);
FixtureRunner run_fixture_drafts;
hm_engine_status_t run_fixture_drafts(Fixture &, const DraftBatch &, uint64_t);
hm_engine_status_t dspine2_draft_batch(Fixture &, const Dspine2Batch &, bool, uint64_t, uint32_t,
                                       Dspine2DraftBudget *);
static hm_engine_status_t wire_allgather(Fixture &e, const void *local, size_t bytes, void *dst) {
    if (!e.fabric.connected || !e.fabric.rdma || !local || !dst || !bytes ||
        bytes * 3u > HM_RDMA_MAX_PAYLOAD_BYTES)
        return HM_ENGINE_E_PROTOCOL;
    GateWire &f = *e.wire;
    const unsigned me = e.cfg.rank;
    int gphase = -1, gord = -1, gkind = 0;
    const std::string label = d325_classify_ag(0, static_cast<const uint8_t *>(local), bytes,
                                               gphase, gord, gkind);
    const bool is_gate = label.rfind("gate.", 0) == 0;
    const bool is_pkt = label == "packet";
    std::unique_lock<std::mutex> lk(f.m);
    const double t0 = now_ns();
    const uint64_t seq = f.ag_next[me];
    const uint64_t call_idx = f.ag_call_idx[me]++;
    D325Event ev;
    ev.rank = int(me); ev.channel = 0; ev.call_idx = call_idx; ev.seq = seq;
    ev.label = label; ev.gate_phase = gphase; ev.gate_ordinal = gord; ev.gate_kind = gkind;
    ev.bytes = bytes;
    if (f.fatal_r[me]) {
        ev.status = int(HM_ENGINE_E_RDMA); ev.fault = "fatal_latched";
        f.record(ev);
        return HM_ENGINE_E_RDMA;
    }
    const int ftype = d325_pick_fault(f, int(me), 0, label, gphase, gord);
    if (is_gate) ++f.ag_calls[me]; else if (is_pkt) ++f.pkt_ag_calls[me];
    const bool post = ftype != D325_FT_ABORT_BEFORE && ftype != D325_FT_LAUNCH_TIMEOUT;
    if (post) {
        auto &box = f.ag_boxes[seq][me];
        box.posted = true; box.bytes = bytes; box.post_ns = uint64_t(now_ns());
        box.data.assign(static_cast<const uint8_t *>(local),
                        static_cast<const uint8_t *>(local) + bytes);
        ev.posted = true;
        f.cv.notify_all();
    }
    if (ftype == D325_FT_ABORT_BEFORE || ftype == D325_FT_LAUNCH_TIMEOUT) {
        f.fatal_r[me] = true; f.fatal = true;
        if (is_gate) ++f.ag_fail[me]; else if (is_pkt) ++f.pkt_ag_fail[me];
        ev.status = int(HM_ENGINE_E_RDMA); ev.fault = d325_fault_name(ftype);
        f.record(ev);
        return HM_ENGINE_E_RDMA;
    }
    const auto start = std::chrono::steady_clock::now();
    const auto deadline = start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                      std::chrono::duration<double, std::milli>(f.timeout_ms));
    double late_ms = 0.0;
    if (ftype == D325_FT_LATE_DMA)
        late_ms = f.late_dma_ms > 0.0 ? f.late_dma_ms : (f.timeout_ms + 5.0);
    const auto late_at = start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                      std::chrono::duration<double, std::milli>(late_ms));
    bool ready = false, len_bad = false;
    for (;;) {
        auto it = f.ag_boxes.find(seq);
        bool all = true, peers_posted = true;
        if (it != f.ag_boxes.end()) {
            for (unsigned r = 0; r < 3; ++r) {
                if (r == me) continue;
                const auto &b = it->second[r];
                if (!b.posted) { all = false; peers_posted = false; continue; }
                if (b.bytes != bytes) { len_bad = true; all = false; }
            }
        } else {
            all = false; peers_posted = false;
        }
        ev.peer_posted = peers_posted;
        if (len_bad) break;
        if (all) {
            if (ftype != D325_FT_LATE_DMA) { ready = true; break; }
            if (std::chrono::steady_clock::now() >= late_at) { ready = true; break; }
        }
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) break;
        auto wake = deadline;
        if (ftype == D325_FT_LATE_DMA && late_at < wake) wake = late_at;
        f.cv.wait_until(lk, wake);
    }
    if (len_bad) {
        f.fatal_r[me] = true; f.fatal = true;
        if (is_gate) ++f.ag_fail[me]; else if (is_pkt) ++f.pkt_ag_fail[me];
        ev.status = int(HM_ENGINE_E_RDMA); ev.fault = "peer_len_mismatch"; ev.late = true;
        f.record(ev);
        return HM_ENGINE_E_RDMA;
    }
    if (!ready) {
        if (is_gate) ++f.ag_timeouts[me]; else if (is_pkt) ++f.pkt_ag_timeouts[me];
        f.fatal_r[me] = true; f.fatal = true;
        if (is_gate) ++f.ag_fail[me]; else if (is_pkt) ++f.pkt_ag_fail[me];
        ev.status = int(HM_ENGINE_E_RDMA);
        ev.fault = ftype == D325_FT_LATE_DMA ? "late_dma_timeout" : "timeout";
        ev.late = ftype == D325_FT_LATE_DMA;
        f.record(ev);
        return HM_ENGINE_E_RDMA;
    }
    auto *out = static_cast<uint8_t *>(dst);
    auto it = f.ag_boxes.find(seq);
    for (unsigned r = 0; r < 3; ++r) {
        if (r == me) std::memcpy(out + size_t(r) * bytes, local, bytes);
        else std::memcpy(out + size_t(r) * bytes, it->second[r].data.data(), bytes);
    }
    if (ftype == D325_FT_ASYM_AFTER_DATA || ftype == D325_FT_ABORT_AFTER) {
        f.fatal_r[me] = true; f.fatal = true;
        if (is_gate) ++f.ag_fail[me]; else if (is_pkt) ++f.pkt_ag_fail[me];
        ev.status = int(HM_ENGINE_E_RDMA); ev.data_ready = true;
        ev.fault = d325_fault_name(ftype);
        f.record(ev);
        return HM_ENGINE_E_RDMA;
    }
    f.ag_next[me] = seq + 1;
    if (is_gate) {
        ++f.ag_ok[me]; f.ag_bytes[me] += bytes; f.ag_ns[me] += now_ns() - t0;
    } else if (is_pkt) {
        ++f.pkt_ag_ok[me]; f.pkt_ag_bytes[me] += bytes; f.pkt_ag_ns[me] += now_ns() - t0;
    }
    ev.status = int(HM_ENGINE_OK); ev.data_ready = true; ev.fault = "none";
    f.record(ev);
    return HM_ENGINE_OK;
}

static hm_engine_status_t wire_inline(Fixture &e, hm_rdma_inline_exchange_t &ex, uint64_t) {
    if (!e.fabric.connected || !e.fabric.rdma) return HM_ENGINE_E_RDMA;
    if (!ex.length || ex.length > HM_RDMA_INLINE_MAX_BYTES) return HM_ENGINE_E_PROTOCOL;
    GateWire &f = *e.wire;
    const unsigned me = e.cfg.rank;
    int gphase = -1, gord = -1, gkind = 0;
    const std::string label = d325_classify_inl(ex.local, ex.length, gphase, gord, gkind);
    const bool is_gate = label.rfind("gate.", 0) == 0;
    const bool is_hyb = label == "hybrid";
    const bool is_agree = label.rfind("agree.", 0) == 0;
    const bool is_auth = label == "authority.ack";
    std::unique_lock<std::mutex> lk(f.m);
    const double t0 = now_ns();
    const uint64_t seq = f.inl_next[me];
    const uint64_t call_idx = f.inl_call_idx[me]++;
    D325Event ev;
    ev.rank = int(me); ev.channel = 1; ev.call_idx = call_idx; ev.seq = seq;
    ev.label = label; ev.gate_phase = gphase; ev.gate_ordinal = gord; ev.gate_kind = gkind;
    ev.bytes = ex.length;
    if (f.fatal_r[me]) {
        ev.status = int(HM_ENGINE_E_RDMA); ev.fault = "fatal_latched";
        f.record(ev);
        return HM_ENGINE_E_RDMA;
    }
    const int ftype = d325_pick_fault(f, int(me), 1, label, gphase, gord);
    if (is_gate) ++f.ginl_calls[me]; else if (is_hyb) ++f.inl_calls[me];
    else if (is_agree) ++f.agree_calls[me]; else if (is_auth) ++f.auth_calls[me];
    const bool post = ftype != D325_FT_ABORT_BEFORE && ftype != D325_FT_LAUNCH_TIMEOUT;
    if (post) {
        auto &box = f.inl_boxes[seq][me];
        box.posted = true; box.len = ex.length; box.post_ns = uint64_t(now_ns());
        std::memcpy(box.bytes.data(), ex.local, ex.length);
        ev.posted = true;
        f.cv.notify_all();
    }
    if (ftype == D325_FT_ABORT_BEFORE || ftype == D325_FT_LAUNCH_TIMEOUT) {
        f.fatal_r[me] = true; f.fatal = true;
        if (is_gate) ++f.ginl_fail[me]; else if (is_hyb) ++f.inl_fail[me];
        else if (is_agree) ++f.agree_fail[me]; else if (is_auth) ++f.auth_fail[me];
        ev.status = int(HM_ENGINE_E_RDMA); ev.fault = d325_fault_name(ftype);
        f.record(ev);
        return HM_ENGINE_E_RDMA;
    }
    const auto start = std::chrono::steady_clock::now();
    const auto deadline = start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                      std::chrono::duration<double, std::milli>(f.timeout_ms));
    double late_ms = 0.0;
    if (ftype == D325_FT_LATE_DMA)
        late_ms = f.late_dma_ms > 0.0 ? f.late_dma_ms : (f.timeout_ms + 5.0);
    const auto late_at = start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                      std::chrono::duration<double, std::milli>(late_ms));
    bool ready = false, len_bad = false;
    for (;;) {
        auto it = f.inl_boxes.find(seq);
        bool all = true, peers_posted = true;
        if (it != f.inl_boxes.end()) {
            for (unsigned r = 0; r < 3; ++r) {
                if (r == me) continue;
                const auto &b = it->second[r];
                if (!b.posted) { all = false; peers_posted = false; continue; }
                if (b.len != ex.length) { len_bad = true; all = false; }
            }
        } else {
            all = false; peers_posted = false;
        }
        ev.peer_posted = peers_posted;
        if (len_bad) break;
        if (all) {
            if (ftype != D325_FT_LATE_DMA) { ready = true; break; }
            if (std::chrono::steady_clock::now() >= late_at) { ready = true; break; }
        }
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) break;
        auto wake = deadline;
        if (ftype == D325_FT_LATE_DMA && late_at < wake) wake = late_at;
        f.cv.wait_until(lk, wake);
    }
    if (len_bad) {
        f.fatal_r[me] = true; f.fatal = true;
        if (is_gate) ++f.ginl_fail[me]; else if (is_hyb) ++f.inl_fail[me];
        else if (is_agree) ++f.agree_fail[me]; else if (is_auth) ++f.auth_fail[me];
        ev.status = int(HM_ENGINE_E_RDMA); ev.fault = "peer_len_mismatch"; ev.late = true;
        f.record(ev);
        return HM_ENGINE_E_RDMA;
    }
    if (!ready) {
        if (is_gate) ++f.ginl_timeouts[me]; else if (is_hyb) ++f.inl_timeouts[me];
        else if (is_agree) ++f.agree_timeouts[me]; else if (is_auth) ++f.auth_timeouts[me];
        f.fatal_r[me] = true; f.fatal = true;
        if (is_gate) ++f.ginl_fail[me]; else if (is_hyb) ++f.inl_fail[me];
        else if (is_agree) ++f.agree_fail[me]; else if (is_auth) ++f.auth_fail[me];
        ev.status = int(HM_ENGINE_E_RDMA);
        ev.fault = ftype == D325_FT_LATE_DMA ? "late_dma_timeout" : "timeout";
        ev.late = ftype == D325_FT_LATE_DMA;
        f.record(ev);
        return HM_ENGINE_E_RDMA;
    }
    auto it = f.inl_boxes.find(seq);
    unsigned link = 0;
    for (unsigned r = 0; r < 3; ++r) {
        if (r == me) continue;
        std::memset(ex.peer[link], 0, HM_RDMA_INLINE_MAX_BYTES);
        std::memcpy(ex.peer[link], it->second[r].bytes.data(), ex.length);
        ++link;
    }
    if (ftype == D325_FT_ASYM_AFTER_DATA || ftype == D325_FT_ABORT_AFTER) {
        f.fatal_r[me] = true; f.fatal = true;
        if (is_gate) ++f.ginl_fail[me]; else if (is_hyb) ++f.inl_fail[me];
        else if (is_agree) ++f.agree_fail[me]; else if (is_auth) ++f.auth_fail[me];
        ev.status = int(HM_ENGINE_E_RDMA); ev.data_ready = true;
        ev.fault = d325_fault_name(ftype);
        f.record(ev);
        return HM_ENGINE_E_RDMA;
    }
    f.inl_next[me] = seq + 1;
    if (is_gate) {
        ++f.ginl_ok[me]; f.ginl_bytes[me] += ex.length; f.ginl_ns[me] += now_ns() - t0;
    } else if (is_hyb) {
        ++f.inl_ok[me]; f.inl_bytes[me] += ex.length; f.inl_ns[me] += now_ns() - t0;
    } else if (is_agree) {
        ++f.agree_ok[me]; f.agree_bytes[me] += ex.length; f.agree_ns[me] += now_ns() - t0;
    } else if (is_auth) {
        ++f.auth_ok[me]; f.auth_bytes[me] += ex.length; f.auth_ns[me] += now_ns() - t0;
    }
    ev.status = int(HM_ENGINE_OK); ev.data_ready = true; ev.fault = "none";
    f.record(ev);
    return HM_ENGINE_OK;
}

hm_engine_status_t exchange_inline(Fixture &e, hm_rdma_inline_exchange_t &ex, uint64_t timeout_ns) {
    return wire_inline(e, ex, timeout_ns);
}

hm_engine_status_t allgather_equal_bytes(Fixture &e, const void *local_src, size_t per_rank_bytes,
                                         void *dst_3x) {
    return wire_allgather(e, local_src, per_rank_bytes, dst_3x);
}
SeqState *seq_lookup(Fixture &e, uint32_t id, bool create) {
    if (create) std::abort();
    if (!id || id > e.slot_seq.size()) return nullptr;
    return e.slot_seq[id - 1];
}
bool apply_external_seed(Fixture &, SeqState &, unsigned) { return false; }

#define run_drafts run_fixture_drafts
#include "consts.inc"
#include "gate.inc"
#include "logic.inc"
#include "math.inc"
#include "forward.inc"
#undef run_drafts

inline hm_engine_status_t run_fixture_drafts(Fixture &e, const DraftBatch &batch, uint64_t step) {
    if (!e.w.dspine2) return HM_ENGINE_E_INVALID;
    Dspine2DraftBudget local{};
    local.active_streams = batch.size;
    uint32_t total = 0;
    for (unsigned i = 0; i < batch.size; ++i) total += 1u + batch.slots[i].count;
    local.global_room = total < kSpecBatchRows ? kSpecBatchRows - total : 0u;
    local.hybrid_reserved = total;
    return run_drafts_budgeted(e, batch, step, local);
}

} // namespace hmrt

namespace hmrt {
namespace d225 {

struct EngineState {
    Fixture fx;
    std::vector<SlotState> slots;
    std::vector<uint32_t> free_pages;
    uint32_t next_page = 0;
    std::vector<Row528> journal;
    uint64_t page_table_stores = 0, page_alloc = 0, page_release = 0;
    uint64_t journal_bytes = 0;
};

inline uint32_t acquire_page(EngineState &es) {
    if (!es.free_pages.empty()) {
        uint32_t p = es.free_pages.back();
        es.free_pages.pop_back();
        ++es.page_alloc;
        return p;
    }
    ++es.page_alloc;
    return es.next_page++;
}
inline void release_page(EngineState &es, uint32_t p) {
    es.free_pages.push_back(p);
    ++es.page_release;
}

inline void comp_write(SlotState &sl, uint32_t pos, uint32_t tok, uint32_t rep = 0) {
    for (uint32_t c = 0; c < 3; ++c) {
        uint32_t parity = pos & 1u;
        size_t off = ((((size_t)c * 2u) + parity) * 2u) * 512u * 4u;
        for (uint32_t half = 0; half < 2; ++half) {
            uint32_t *f = reinterpret_cast<uint32_t *>(sl.comp.data() + off + half * 2048u);
            std::memset(f, 0, 2048u);
            f[0] = 0xC0DE0000u ^ (c << 20) ^ (half << 16) ^ rep;
            f[1] = pos;
            f[2] = tok;
            f[3] = dmix64(uint64_t(pos) * 131u + tok * 17u + c * 7u + half);
            f[511] = tok ^ (pos << 3);
        }
    }
}

inline void write_row(EngineState &es, int si, uint32_t row_index, uint32_t pos, uint32_t tok,
                      bool journal = true) {
    SlotState &sl = es.slots[si];
    uint32_t win = pos % kWindow;
    for (uint32_t layer = 0; layer < (uint32_t)kLayers; ++layer) {
        Row528 &slot = sl.ring[size_t(layer) * kWindow + win];
        if (journal) {
            es.journal[size_t(layer) * kSpecBatchRows + row_index] = slot;
            es.journal_bytes += 528u;
        }
        row_fill(slot, layer, pos, tok, uint32_t(si + 1));
    }
    uint32_t lg = pos / kWindow;
    if (sl.pages[lg] == UINT32_MAX) {
        uint32_t phys = acquire_page(es);
        sl.pages[lg] = phys;
        sl.page_rec[lg].fill(0);
        ++es.page_table_stores;
    }
    sl.page_rec[lg][pos % kWindow] = tok;
    comp_write(sl, pos, tok);
    eng_hist_step(sl.eng, int64_t(tok));
    sl.pred_pos = pos;
    sl.pred_tok = tok;
    sl.pred_valid = true;
}

struct Snap {
    uint32_t start_lg = 0, last_lg = 0;
    std::array<uint32_t, 1 + (kMaxDraftBlock + kWindow - 1) / kWindow> orig{};
    std::array<uint8_t, 24576> comp{};
    int64_t eng[3]{};
};

#ifdef D328_AUTHORITY
using PendingEvent = DeferredTokenEvent;
#else
using PendingEvent = D328PendingEvent;
#endif

struct HView {
    unsigned callbacks = 0, tokens = 0, rejected = 0;
    int reject_at = -1;
    std::vector<HexEvent> events;
};
inline int h_token_cb(void *ctx, const hm_token_event_t *ev) {
    HView &h = *static_cast<HView *>(ctx);
    if (h.rejected || (h.reject_at >= 0 && int(h.callbacks) == h.reject_at)) {
        ++h.rejected;
        return -1;
    }
    ++h.callbacks; ++h.tokens;
    HexEvent e{};
    e.step_id = ev->step_id; e.seq_id = ev->seq_id; e.index = ev->index;
    e.flags = ev->flags; e.slot_index = ev->slot_index; e.token_id = ev->token_id;
    h.events.push_back(e);
    return 0;
}

struct Replay {
    ScenarioCfg cfg;
    std::array<EngineState, 3> eng;
    GateWire gate;
    InnerMsg inner;
    GatherBar pkt_bar;
    std::array<std::vector<uint32_t>, 3> pkt_ids;
    std::array<std::vector<float>, 3> pkt_vals;
    uint64_t kv_generation = 1;
    hm_step_batch_t cur_batch{};
    HView hview;
    std::array<std::vector<PendingEvent>, 3> pending_cb;

    void init(const ScenarioCfg &c);
    void relink(int r);
    void seed_slot(int r, int si);
    void reset_track(int r, int si);
    bool step(const StepInput &in, StepStats &st, double *wall_ns = nullptr);
    bool sequential_oracle(int si, uint32_t M, SlotState &out) const;
    uint64_t state_hash(const SlotState &sl) const;
    std::string term_name(const SlotState &sl) const;
};

inline void Replay::relink(int r) {
    Fixture &fx = eng[r].fx;
    fx.slot_seq.resize(eng[r].slots.size());
    for (size_t i = 0; i < eng[r].slots.size(); ++i) fx.slot_seq[i] = &eng[r].slots[i].seq;
    fx.cfg.rank = r;
    fx.w.dfly = false;
    fx.w.dspine2 = std::make_unique<int>(1);
    fx.w.dspark_k = kMtpBlock;
    fx.adaptive = cfg.adaptive;
    fx.suffix_limit = cfg.suffix_limit;
    fx.suffix_min = cfg.suffix_min;
    fx.dspine2_k = cfg.dspine2_k;
    fx.dspine2_min_cum_prob = cfg.min_cum_prob;
    fx.spec_max_active = cfg.max_active;
    fx.spec_multi_k = cfg.multi_k;
    fx.spec_q_slab_mask = 0;
    fx.w.head_rows = 43093;
    fx.w.head_off = r * 43093u;
    fx.rdma_zero_copy = true;
    fx.tier1_fusions = false;
    fx.pipe = nullptr;
    fx.fabric = Fabric{};
    if (gate.enabled) {
        fx.fabric.connected = true;
        fx.fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(uintptr_t(1));
        /* Link order matches wire_inline's ascending peer copy. */
        for (int p = 0; p < 3; ++p) fx.fabric.peer_link[p] = -1;
        int link = 0;
        for (int p = 0; p < 3; ++p) if (p != r) fx.fabric.peer_link[p] = link++;
    }
    fx.p_probs_buf.clear();
    fx.wire = &gate;
    fx.entries = 0;
    fx.attempted = 0;
    fx.refused = false;
    fx.ds = {};
}

inline void Replay::reset_track(int r, int si) {
    SlotState &sl = eng[r].slots[si];
    sl.tr.seq_id = sl.seq.seq_id;
    sl.tr.max_tokens = sl.seq.sp.max_tokens;
    sl.tr.step_count = 0;
    sl.tr.last_token_id = 0;
    sl.tr.last_flags = 0;
    sl.tr.final_seq = 0;
    sl.tr.sink_rejected = false;
    sl.tr.emitted_tokens.clear();
}

inline void Replay::seed_slot(int r, int si) {
    EngineState &es = eng[r];
    SlotState &sl = es.slots[si];
    SeqState &s = sl.seq;
    const uint32_t seq_id = uint32_t(si + 1);
    const uint32_t P0 = cfg.full_history ? 409600u : (cfg.start_pos.empty() ? 384u + uint32_t(si) : cfg.start_pos[si]);
    s = SeqState{};
    s.seq_id = seq_id;
    s.slot = si;
    s.active = true;
    s.processed = P0;
    s.emitted = cfg.full_history ? 1u : 0u;
    s.sp.temperature = cfg.mode == 0 ? 0.f : cfg.temp;
    s.sp.top_p = cfg.mode == 1 ? cfg.top_p : 1.f;
    s.sp.top_k = cfg.top_k;
    s.sp.seed = cfg.seeds.empty() ? (0x1234ULL + uint64_t(si) * 977u) : cfg.seeds[si];
    s.sp.max_tokens = cfg.max_tokens.empty() ? 8192u : cfg.max_tokens[si];
    s.sp.eos_token_id = cfg.eos_id;
    s.sp.flags = 1;
    s.ema_accept = cfg.ema.empty() ? 3.f : cfg.ema[si];
    s.ema_accept = cfg.ema.empty() ? 3.f : cfg.ema[si];
    sl.ring.assign(size_t(kLayers) * kWindow, Row528{});
    sl.comp.assign(24576, 0);
    sl.pages.assign(kPageTableStride, UINT32_MAX);
    sl.page_rec.clear();
    sl.eng[0] = sl.eng[1] = sl.eng[2] = -1;
    sl.pred_valid = false;
    sl.term = 0;
    sl.stream.clear();
    const bool index = cfg.suffix_limit != 0;
    uint32_t anchor = 0;
    if (cfg.full_history) {
        for (uint32_t t = 0; t < P0; ++t)
            s.history.append(50000u + (t + uint32_t(si) * 97u) % 70000u, index);
        anchor = 100u + uint32_t(si);
        s.history.append(anchor, index);
    } else {
        for (uint32_t t = 0; t < P0; ++t) s.history.append(prior_token(seq_id, t), index);
        anchor = prior_token(seq_id, P0);
        s.history.append(anchor, index);
    }
    sl.anchor = anchor;
    // Pages for the prompt span.
    uint32_t last_lg = P0 ? (P0 - 1u) / kWindow : 0u;
    for (uint32_t lg = 0; lg <= last_lg; ++lg) {
        uint32_t phys = acquire_page(es);
        sl.pages[lg] = phys;
        sl.page_rec[lg].fill(0);
    }
    // Ring/comp/eng/pred for last window positions (cheap suffix state).
    uint32_t start = P0 > uint32_t(kWindow) ? P0 - uint32_t(kWindow) : 0u;
    for (uint32_t p = start; p < P0; ++p) {
        uint32_t tok = cfg.full_history ? (50000u + (p + uint32_t(si) * 97u) % 70000u)
                                        : prior_token(seq_id, p);
        uint32_t win = p % kWindow;
        for (uint32_t layer = 0; layer < (uint32_t)kLayers; ++layer)
            row_fill(sl.ring[size_t(layer) * kWindow + win], layer, p, tok, seq_id);
        sl.page_rec[p / kWindow][win] = tok;
        if (p + 4 >= P0) comp_write(sl, p, tok);
        if (p + 3 >= P0) eng_hist_step(sl.eng, int64_t(tok));
        sl.pred_pos = p;
        sl.pred_tok = tok;
        sl.pred_valid = true;
    }
    sl.tr = SeqTrack{};
    sl.tr.seq_id = seq_id;
    sl.tr.emitted_base = 0;
    sl.tr.next_index = s.emitted;
    sl.tr.count = s.emitted;
    sl.tr.max_tokens = s.sp.max_tokens;
    relink(r);
}

inline void Replay::init(const ScenarioCfg &c) {
    cfg = c;
    gate.reset_all();
    gate.enabled = false;
    gate.timeout_ms = 25.0;
    for (auto &b : inner.slots) b = InnerRound{};
    for (auto &s : pkt_bar.slots) s = GatherSlot{};
    inner.next_id = 1;
    inner.rounds = inner.mismatches = inner.partial = 0;
    inner.bytes = 0;
    kv_generation = 1;
    hview = HView{};
    for (auto &v : pending_cb) v.clear();
    for (int r = 0; r < 3; ++r) {
        eng[r] = EngineState{};
        eng[r].slots.resize(cfg.S);
        eng[r].journal.assign(size_t(kLayers) * kSpecBatchRows, Row528{});
        eng[r].fx = Fixture{};
        for (unsigned si = 0; si < cfg.S; ++si) seed_slot(r, si);
        relink(r);
    }
}

inline uint64_t Replay::state_hash(const SlotState &sl) const {
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&](const void *p, size_t n) {
        const uint8_t *b = static_cast<const uint8_t *>(p);
        for (size_t i = 0; i < n; ++i) {
            h ^= b[i];
            h *= 1099511628211ULL;
        }
    };
    auto mix32 = [&](uint32_t x) { mix(&x, 4); };
    for (const auto &r : sl.ring) mix(r.w, sizeof(r.w));
    mix(sl.comp.data(), sl.comp.size());
    std::vector<uint32_t> present;
    for (uint32_t lg = 0; lg < sl.pages.size(); ++lg)
        if (sl.pages[lg] != UINT32_MAX) present.push_back(lg);
    mix32(uint32_t(present.size()));
    std::array<uint32_t, 128> live{};
    for (uint32_t lg : present) {
        mix32(lg);
        auto it = sl.page_rec.find(lg);
        live.fill(0);
        if (it != sl.page_rec.end()) {
            for (uint32_t i = 0; i < 128u; ++i)
                if (uint64_t(lg) * kWindow + i < sl.seq.processed) live[i] = it->second[i];
        }
        mix(live.data(), live.size() * 4);
    }
    mix(sl.eng, sizeof(sl.eng));
    mix32(sl.seq.processed);
    mix32(sl.seq.emitted);
    mix32(sl.seq.history.end);
    mix32(sl.seq.history.at(sl.seq.history.end - 1));
    mix32(sl.seq.finished ? 1u : 0u);
    mix32(sl.pred_valid ? 1u : 0u);
    mix32(sl.pred_pos);
    mix32(sl.pred_tok);
    mix32(uint32_t(sl.term));
    mix32(uint32_t(sl.tr.count));
    mix32(uint32_t(sl.tr.next_index));
    mix32(sl.tr.last_token_id);
    mix32(sl.tr.last_flags);
    mix(sl.seq.eng_hist, sizeof(sl.seq.eng_hist));
    return h;
}

inline std::string Replay::term_name(const SlotState &sl) const {
    switch (sl.term) {
    case 0: return "active";
    case 1: return "stop";
    case 2: return "length";
    case 3: return "err-sink";
    case 4: return "err-status";
    case 5: return "err-empty";
    default: return "?";
    }
}

inline bool Replay::sequential_oracle(int si, uint32_t M, SlotState &out) const {
    SlotState &sl = out;
    const uint32_t seq_id = uint32_t(si + 1);
    const uint32_t P0 = cfg.full_history ? 409600u : (cfg.start_pos.empty() ? 384u + uint32_t(si) : cfg.start_pos[si]);
    const bool index = cfg.suffix_limit != 0;
    sl = SlotState{};
    sl.seq.seq_id = seq_id;
    sl.seq.slot = si;
    sl.seq.active = true;
    sl.seq.processed = P0;
    sl.seq.emitted = cfg.full_history ? 1u : 0u;
    sl.seq.ema_accept = cfg.ema.empty() ? 3.f : cfg.ema[si];
    sl.ring.assign(size_t(kLayers) * kWindow, Row528{});
    sl.comp.assign(24576, 0);
    sl.pages.assign(kPageTableStride, UINT32_MAX);
    sl.eng[0] = sl.eng[1] = sl.eng[2] = -1;
    uint32_t anchor = 0;
    if (cfg.full_history) {
        for (uint32_t t = 0; t < P0; ++t) sl.seq.history.append(50000u + (t + uint32_t(si) * 97u) % 70000u, index);
        anchor = 100u + uint32_t(si);
        sl.seq.history.append(anchor, index);
    } else {
        for (uint32_t t = 0; t < P0; ++t) sl.seq.history.append(prior_token(seq_id, t), index);
        anchor = prior_token(seq_id, P0);
        sl.seq.history.append(anchor, index);
    }
    uint32_t last_lg = P0 ? (P0 - 1u) / kWindow : 0u;
    for (uint32_t lg = 0; lg <= last_lg; ++lg) {
        sl.pages[lg] = lg; // canonical logical==phys oracle naming; compared by presence/content only
        sl.page_rec[lg].fill(0);
    }
    uint32_t start = P0 > uint32_t(kWindow) ? P0 - uint32_t(kWindow) : 0u;
    for (uint32_t p = start; p < P0; ++p) {
        uint32_t tok = cfg.full_history ? (50000u + (p + uint32_t(si) * 97u) % 70000u)
                                        : prior_token(seq_id, p);
        uint32_t win = p % kWindow;
        for (uint32_t layer = 0; layer < (uint32_t)kLayers; ++layer)
            row_fill(sl.ring[size_t(layer) * kWindow + win], layer, p, tok, seq_id);
        sl.page_rec[p / kWindow][win] = tok;
        if (p + 4 >= P0) comp_write(sl, p, tok);
        if (p + 3 >= P0) eng_hist_step(sl.eng, int64_t(tok));
        sl.pred_pos = p;
        sl.pred_tok = tok;
        sl.pred_valid = true;
    }
    sl.tr = SeqTrack{};
    sl.tr.seq_id = seq_id;
    sl.tr.max_tokens = cfg.max_tokens.empty() ? 8192u : cfg.max_tokens[si];
    sl.tr.next_index = sl.seq.emitted;
    sl.tr.count = sl.seq.emitted;
    // Replay committed output tokens one row per token; page ids canonicalized by logical.
    auto wrow = [&](uint32_t pos, uint32_t tok) {
        uint32_t win = pos % kWindow;
        for (uint32_t layer = 0; layer < (uint32_t)kLayers; ++layer)
            row_fill(sl.ring[size_t(layer) * kWindow + win], layer, pos, tok, seq_id);
        uint32_t lg = pos / kWindow;
        if (sl.pages[lg] == UINT32_MAX) {
            sl.pages[lg] = lg;
            sl.page_rec[lg].fill(0);
        }
        sl.page_rec[lg][win] = tok;
        comp_write(sl, pos, tok);
        eng_hist_step(sl.eng, int64_t(tok));
        sl.pred_pos = pos;
        sl.pred_tok = tok;
        sl.pred_valid = true;
    };
    uint32_t emitted_start = sl.seq.emitted;
    for (uint32_t i = 0; i < M; ++i) {
        uint32_t m = emitted_start + i;
        wrow(sl.seq.processed, anchor);
        uint32_t tok = true_token(seq_id, m, cfg.eos_m, cfg.eos_id);
        sl.seq.processed += 1;
        sl.seq.emitted += 1;
        sl.seq.history.append(tok, index);
        sl.stream.push_back(tok);
        sl.tr.next_index += 1;
        sl.tr.count += 1;
        sl.tr.last_token_id = tok;
        uint32_t flags = (m == 0 ? 1u : 0u) | ((tok == cfg.eos_id && cfg.eos_id != 0) ? 2u : 0u);
        sl.tr.last_flags = flags;
        if (flags & 2u) sl.seq.finished = true;
        anchor = tok;
        if (sl.seq.finished) { sl.term = 1; break; }
        if (sl.tr.max_tokens && sl.tr.count >= sl.tr.max_tokens) { sl.term = 2; break; }
    }
    return true;
}

// ---- mock draft batch ----
inline void push_words(std::vector<uint32_t> &w, uint32_t x) { w.push_back(x); }
inline void push_words64(std::vector<uint32_t> &w, uint64_t x) {
    w.push_back(uint32_t(x));
    w.push_back(uint32_t(x >> 32));
}
inline void push_bits(std::vector<uint32_t> &w, float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    w.push_back(u);
}
inline uint32_t shard_off(unsigned rank) {
    int e[3];
    split32_extents(kVocab, e);
    return rank == 0 ? 0u : rank == 1 ? uint32_t(e[0]) : uint32_t(e[0] + e[1]);
}
inline uint32_t shard_len(unsigned rank) {
    int e[3];
    split32_extents(kVocab, e);
    return uint32_t(e[rank]);
}
inline void fill_rank_topk(uint32_t rank, const SeqState &seq, uint32_t row_j, int miss_j,
                           const ScenarioCfg &cfg, uint32_t *ids, float *vals) {
    const uint32_t off = shard_off(rank), len = shard_len(rank);
    const uint32_t m = seq.emitted + row_j;
    uint32_t want = true_token(seq.seq_id, m, -1, cfg.eos_id);
    if (int(row_j) == miss_j) want = wrong_token(seq.seq_id, m);
    bool owns = want >= off && want < off + len;
    uint32_t w = 0;
    if (owns) {
        ids[w] = want;
        vals[w] = 30.f;
        ++w;
    }
    for (uint32_t id = off; id < off + len && w < kDspine2Pass1TopK; ++id) {
        if (owns && id == want) continue;
        ids[w] = id;
        vals[w] = -200.f;
        ++w;
    }
}

inline hm_engine_status_t dspine2_mock(Fixture &e, const Dspine2Batch &batch, bool greedy,
                                       uint64_t step, uint32_t active, Dspine2DraftBudget *budget) {
    RankWorld &rw = *e.rw;
    StepStats &st = *rw.st;
    const ScenarioCfg &cfg = *rw.cfg;
    const StepInput &in = *rw.in;
    const int rank = rw.rank;
    auto &tm = st.per_ns[rank];
    if (!batch.size || batch.size > kDspine2Slots) return HM_ENGINE_E_INVALID;
    const uint32_t bs = batch.size;
    const uint32_t rows = batch.rows();
    e.attempted = batch.slots[0].count;
    ++e.entries;
    ++e.wire->proj_calls[rank];
    const size_t k = kDspine2Pass1TopK;
    const size_t n = size_t(rows) * k;
    e.ds.rows = rows;
    e.ds.slots = bs;
    e.ds.packet_per_rank = n * 8u;
    uint32_t max_count = 0;
    for (unsigned b = 0; b < bs; ++b) max_count = std::max(max_count, batch.slots[b].count);
    e.ds.trim_per_rank = size_t(bs) * max_count * k * 8u;
    e.ds.max_k = max_count;

    // 1. mock local projection (shard top-1024 per row)
    double t0 = now_ns();
    rw.local_ids.resize(n);
    rw.local_vals.resize(n);
    for (unsigned b = 0; b < bs; ++b) {
        const auto &x = batch.slots[b];
        auto &seq = *e.slot_seq[x.slot];
        int miss = (x.slot < in.miss_rel.size()) ? in.miss_rel[x.slot] : -1;
        for (unsigned j = 0; j < kDspine2Rows; ++j) {
            size_t off = (size_t(b) * kDspine2Rows + j) * k;
            fill_rank_topk(uint32_t(rank), seq, j, miss, cfg, rw.local_ids.data() + off,
                           rw.local_vals.data() + off);
        }
    }
    tm[ST_PROJ] += now_ns() - t0;

    // 2. packet allgather through the real allgather_equal_bytes ordering
    //    (ids[n] then vals[n] per rank, as dspine2_allgather_topk packs them).
    ++e.wire->pkt_calls[rank];
    t0 = now_ns();
    const size_t per_rank = n * (sizeof(uint32_t) + sizeof(float));
    std::vector<uint8_t> local_pkt(per_rank);
    std::memcpy(local_pkt.data(), rw.local_ids.data(), n * sizeof(uint32_t));
    std::memcpy(local_pkt.data() + n * sizeof(uint32_t), rw.local_vals.data(),
                n * sizeof(float));
    std::vector<uint8_t> all_pkt(3u * per_rank);
    hm_engine_status_t agst = allgather_equal_bytes(e, local_pkt.data(), per_rank, all_pkt.data());
    tm[ST_PACKET] += now_ns() - t0;
    if (agst != HM_ENGINE_OK) return agst;
    std::vector<uint32_t> rank_ids(3 * n, UINT32_MAX);
    std::vector<float> rank_vals(3 * n, -INFINITY);
    for (int r = 0; r < 3; ++r) {
        const uint8_t *src = all_pkt.data() + size_t(r) * per_rank;
        std::memcpy(rank_ids.data() + size_t(r) * n, src, n * sizeof(uint32_t));
        std::memcpy(rank_vals.data() + size_t(r) * n, src + n * sizeof(uint32_t),
                    n * sizeof(float));
    }
    // keep packet slices for codegen; rank0 counts bytes once
    if (rank == 0) {
        st.packet[0] = st.packet[1] = st.packet[2] = e.ds.packet_per_rank;
        st.trim[0] = st.trim[1] = st.trim[2] = e.ds.trim_per_rank;
    }

    // 3. y21 unordered merge (same call shape as dspine2_allgather_topk)
    ++e.wire->merge_calls[rank];
    t0 = now_ns();
    rw.merged_ids.resize(n);
    rw.merged_vals.resize(n);
    dspine2_merge_topk(rank_ids.data(), rank_vals.data(), rows, uint32_t(k), uint32_t(k),
                       rw.merged_ids.data(), rw.merged_vals.data(), false);
    tm[ST_MERGE] += now_ns() - t0;

    // 4. production selectors + selector agreement
    struct StepAgree {
        uint32_t active_mask;
        uint32_t toks[kDspine2Slots];
    };
    const double min_cum_prob =
        dspine2_stream_min_cum_prob(double(e.dspine2_min_cum_prob),
                                    active ? active : (budget ? budget->active_streams : bs));
    uint8_t target_k[kDspine2Slots]{};
    for (uint32_t b = 0; b < bs; ++b) target_k[b] = uint8_t(batch.slots[b].count);
    if (!greedy && min_cum_prob > 0.0) {
        t0 = now_ns();
        hm_engine_status_t p1_st = dspine2_pass1_prefix_lengths(
            e, batch, rw.merged_ids.data(), rw.merged_vals.data(), uint32_t(k), min_cum_prob,
            target_k);
        tm[ST_SELECT] += now_ns() - t0;
        uint8_t agreed_k[kDspine2Slots]{};
        t0 = now_ns();
        hm_engine_status_t ast = dspine2_agree_error_and_payload(
            e, p1_st, target_k, kDspine2Slots, agreed_k, 0u);
        tm[ST_INNER] += now_ns() - t0;
        if (ast != HM_ENGINE_OK) return ast;
        for (uint32_t b = 0; b < bs; ++b) {
            if (agreed_k[b] < 1u || agreed_k[b] > batch.slots[b].count) return HM_ENGINE_E_PROTOCOL;
            target_k[b] = agreed_k[b];
        }
    }
    uint32_t eff_max_count = 0;
    for (uint32_t b = 0; b < bs; ++b) eff_max_count = std::max<uint32_t>(eff_max_count, target_k[b]);
    double cum_prob[kDspine2Slots]{}, step_probs[kDspine2Slots]{};
    uint32_t active_mask = 0;
    for (uint32_t b = 0; b < bs; ++b) {
        cum_prob[b] = 1.0;
        step_probs[b] = 1.0;
        if (1u < target_k[b]) active_mask |= (1u << b);
    }
    StepAgree local_agree{}, agreed{};
    hm_engine_status_t sel0_st = HM_ENGINE_OK;
    t0 = now_ns();
    for (uint32_t b = 0; b < bs; ++b) {
        auto &seq = *e.slot_seq[batch.slots[b].slot];
        seq.pending_q_sparse.clear();
        if (!greedy) seq.pending_q_sparse.resize(target_k[b]);
        const size_t s0_off = (size_t(b) * kDspine2Block) * k;
        uint32_t tok0 = 0;
        double p0 = 1.0;
        hm_engine_status_t stt = dspine2_select_token(
            e, seq, rw.merged_ids.data() + s0_off, rw.merged_vals.data() + s0_off, uint32_t(k),
            greedy, step, 0, greedy ? nullptr : &seq.pending_q_sparse[0], &tok0,
            (greedy && min_cum_prob > 0.0) ? &p0 : nullptr);
        if (stt != HM_ENGINE_OK) { sel0_st = stt; break; }
        local_agree.toks[b] = tok0;
        seq.pending_draft_count = 1;
        seq.pending_q_deterministic = greedy;
        step_probs[b] = p0;
    }
    if (greedy && min_cum_prob > 0.0 && sel0_st == HM_ENGINE_OK)
        dspine2_update_greedy_active(bs, batch, 0u, step_probs, min_cum_prob, cum_prob, active_mask);
    local_agree.active_mask = active_mask;
    tm[ST_SELECT] += now_ns() - t0;
    t0 = now_ns();
    hm_engine_status_t ast = dspine2_agree_error_and_payload(
        e, sel0_st, &local_agree, sizeof(local_agree), &agreed, 0u);
    tm[ST_INNER] += now_ns() - t0;
    if (ast != HM_ENGINE_OK) return ast;
    {
        uint32_t allowed = 0;
        for (uint32_t b = 0; b < bs; ++b)
            if (1u < target_k[b]) allowed |= (1u << b);
        if (agreed.active_mask & ~allowed) return HM_ENGINE_E_PROTOCOL;
        active_mask = agreed.active_mask;
        for (uint32_t b = 0; b < bs; ++b) {
            if (agreed.toks[b] >= uint32_t(kVocab)) return HM_ENGINE_E_PROTOCOL;
            auto &seq = *e.slot_seq[batch.slots[b].slot];
            seq.pending_drafts[0] = agreed.toks[b];
        }
    }
    if (eff_max_count > 1u && active_mask) {
        if (eff_max_count > kDspine2Block) return HM_ENGINE_E_PROTOCOL;
        for (uint32_t j = 1u; j < eff_max_count; ++j) {
            if (!active_mask) break;
            const uint32_t ran_mask = active_mask;
            local_agree = {};
            hm_engine_status_t sel_st = HM_ENGINE_OK;
            t0 = now_ns();
            for (uint32_t b = 0; b < bs; ++b) {
                if (j >= target_k[b] || !(ran_mask & (1u << b))) continue;
                auto &seq = *e.slot_seq[batch.slots[b].slot];
                const size_t off = (size_t(b) * kDspine2Block + j) * k;
                uint32_t tok = 0;
                double pj = 1.0;
                hm_engine_status_t stt = dspine2_select_token(
                    e, seq, rw.merged_ids.data() + off, rw.merged_vals.data() + off, uint32_t(k),
                    greedy, step, j, greedy ? nullptr : &seq.pending_q_sparse[j], &tok,
                    (greedy && min_cum_prob > 0.0) ? &pj : nullptr);
                if (stt != HM_ENGINE_OK) { sel_st = stt; break; }
                local_agree.toks[b] = tok;
                seq.pending_draft_count = j + 1u;
                seq.pending_q_deterministic = greedy;
                step_probs[b] = pj;
                if (!greedy && j + 1u >= target_k[b]) active_mask &= ~(1u << b);
            }
            if (greedy && sel_st == HM_ENGINE_OK) {
                if (min_cum_prob > 0.0)
                    dspine2_update_greedy_active(bs, batch, j, step_probs, min_cum_prob, cum_prob,
                                                 active_mask);
                else
                    for (uint32_t b = 0; b < bs; ++b)
                        if (j + 1u >= target_k[b]) active_mask &= ~(1u << b);
            }
            local_agree.active_mask = active_mask;
            tm[ST_SELECT] += now_ns() - t0;
            t0 = now_ns();
            const uint32_t owner = greedy ? 0u : (j % HM_RDMA_WORLD_SIZE);
            ast = dspine2_agree_error_and_payload(
                e, sel_st, &local_agree, sizeof(local_agree), &agreed, owner);
            tm[ST_INNER] += now_ns() - t0;
            if (ast != HM_ENGINE_OK) return ast;
            uint32_t allowed = 0;
            for (uint32_t b = 0; b < bs; ++b)
                if ((ran_mask & (1u << b)) && j + 1u < target_k[b]) allowed |= (1u << b);
            if (agreed.active_mask & ~allowed) return HM_ENGINE_E_PROTOCOL;
            for (uint32_t b = 0; b < bs; ++b) {
                if (j >= target_k[b] || !(ran_mask & (1u << b))) continue;
                if (agreed.toks[b] >= uint32_t(kVocab)) return HM_ENGINE_E_PROTOCOL;
                auto &seq = *e.slot_seq[batch.slots[b].slot];
                seq.pending_drafts[j] = agreed.toks[b];
            }
            active_mask = agreed.active_mask;
        }
    }
    // hybrid suffix extension over the modelled transport
    ++e.wire->hybrid_calls[rank];
    std::vector<uint32_t> pcount_before(bs);
    for (uint32_t b = 0; b < bs; ++b) pcount_before[b] = e.slot_seq[batch.slots[b].slot]->pending_draft_count;
    t0 = now_ns();
    hm_engine_status_t hst = dspine2_hybrid_suffix_extend(e, batch, greedy, nullptr);
    tm[ST_SELECT] += now_ns() - t0;
    if (hst != HM_ENGINE_OK) return hst;
    for (uint32_t b = 0; b < bs; ++b) {
        auto &seq = *e.slot_seq[batch.slots[b].slot];
        if (seq.pending_draft_count != pcount_before[b]) return HM_ENGINE_E_PROTOCOL;
    }
    if (in.late_error_rank2 && rank == 2) return HM_ENGINE_E_PROTOCOL;
    return HM_ENGINE_OK;
}

inline hm_engine_status_t make_plan(Fixture &e, const hm_step_batch_t &batch, StepPlan &plan) {
    bool batch_verify = false;
    uint32_t counts[HM_STEP_MAX_SLOTS]{};
    auto st = batch_draft_counts(e, batch, counts, batch_verify);
    if (st != HM_ENGINE_OK) return st;
    plan = {};
    plan.step_id = batch.step_id + 1;
    plan.kv_generation = batch.kv_generation;
    plan.flags = batch.flags;
    for (unsigned si = 0; si < batch.n_slots; ++si) {
        const auto &slot = batch.slots[si];
        auto *s = seq_lookup(e, slot.seq_id, false);
        if (!s) return HM_ENGINE_E_PROTOCOL;
        unsigned start_pos = s->processed, slot_index = si;
        SlotMeta meta{};
        meta.seq_id = slot.seq_id;
        meta.sp = s->sp;
        meta.flags = 1;
        meta.pos = start_pos;
        meta.token_count = 1;
        const auto *tokens = batch.inline_tokens;
#include "slotplan.inc"
        } else {
            plan.rows.push_back({s->seq_id, s->processed, tokens[slot.token_offset], 0, slot_index,
                                 UINT32_MAX, 3u});
        }
    }
    return HM_ENGINE_OK;
}

inline int deliver_or_buffer_h(Replay &rp, const HexEvent &ev) {
    hm_token_event_t e{};
    e.seq_id = ev.seq_id; e.token_id = ev.token_id; e.index = ev.index;
    e.flags = ev.flags; e.step_id = ev.step_id; e.slot_index = ev.slot_index;
    e.text = nullptr; e.text_len = 0;
#ifdef D328_AUTHORITY
    PendingEvent d;
    d.event = e;
    rp.pending_cb[0].push_back(std::move(d));
    return 0;
#else
    return h_token_cb(&rp.hview, &e);
#endif
}

inline int emit_cb(Replay &rp, int rank, int si, uint64_t step_id, uint32_t tok, bool eos,
                   const StepInput &in, StepStats &st) {
    SlotState &sl = rp.eng[rank].slots[si];
    SeqState &s = sl.seq;
    SeqTrack &tr = sl.tr;
    HexEvent ev{};
    ev.step_id = step_id;
    ev.seq_id = s.seq_id;
    ev.index = s.emitted;
    ev.flags = (s.emitted ? 0u : 1u) | (eos ? 2u : 0u);
    ev.slot_index = uint32_t(si);
    ev.token_id = tok;
    st.events[rank].push_back(ev);
    if (rank == 0) ++st.callbacks;
    uint32_t expected = uint32_t(tr.next_index);
    bool rel_ok = ev.index >= tr.emitted_base && (ev.index - tr.emitted_base) == expected;
    if (!rel_ok || (ev.flags & ~0x0fu) || tr.seq_id != ev.seq_id)
        return -1;
    if (in.cb_bad && int(si) == in.cb_slot && ev.index == in.cb_at) return -1;
    if (rank == 0 && deliver_or_buffer_h(rp, ev) != 0) return -1;
    if (tr.sink_rejected) {
        tr.next_index = expected + 1;
        return 0;
    }
    if (in.sink_close && int(si) == in.sink_slot && ev.index == in.sink_at) {
        tr.sink_rejected = true;
        tr.next_index = expected + 1;
        return 0;
    }
    tr.next_index = expected + 1;
    tr.step_count += 1;
    tr.count += 1;
    tr.last_token_id = tok;
    tr.last_flags = ev.flags;
    tr.emitted_tokens.push_back(tok);
    if ((ev.flags & 2u) || (tr.max_tokens && tr.count >= tr.max_tokens)) tr.final_seq = 9000u + s.seq_id;
    return 0;
}

// One slot verify + rollback + commit + callback. Returns step status (OK unless callback
// protocol fault) and fills emitted tokens.
inline hm_engine_status_t verify_commit_slot(Replay &rp, int rank, uint32_t slot_pos,
                                             const StepPlan &plan, uint32_t row0,
                                             const StepInput &in, StepStats &st,
                                             std::vector<uint32_t> &out_emitted) {
    EngineState &es = rp.eng[rank];
    Fixture &fx = es.fx;
    const ScenarioCfg &cfg = rp.cfg;
    auto &tn = st.per_ns[rank];
    auto &lmeta = plan.slots[slot_pos];
    SeqState *sp_seq = seq_lookup(fx, lmeta.seq_id, false);
    if (!sp_seq) return HM_ENGINE_E_PROTOCOL;
    const int si = sp_seq->slot;
    if (si < 0 || unsigned(si) >= cfg.S) return HM_ENGINE_E_PROTOCOL;
    SlotState &sl = es.slots[si];
    SeqState &s = sl.seq;
    const uint32_t count = lmeta.token_count;
    const uint32_t p0 = lmeta.pos;
    if (!count || row0 + count > plan.rows.size() || p0 != s.processed) return HM_ENGINE_E_PROTOCOL;
    const uint32_t *drafts = plan.spec_drafts + row0;
    std::vector<uint32_t> row_tok(count);
    for (uint32_t r = 0; r < count; ++r) row_tok[r] = plan.rows[row0 + r].token_id;

    Snap snap;
    snap.start_lg = p0 / kWindow;
    snap.last_lg = (p0 + count - 1u) / kWindow;
    for (uint32_t lg = snap.start_lg; lg <= snap.last_lg; ++lg)
        snap.orig[lg - snap.start_lg] = sl.pages[lg];
    std::memcpy(snap.comp.data(), sl.comp.data(), 24576);
    std::memcpy(snap.eng, sl.eng, sizeof(snap.eng));

    uint64_t jb0 = es.journal_bytes;
    for (uint32_t r = 0; r < count; ++r) write_row(es, si, row0 + r, p0 + r, row_tok[r]);
    if (rank == 0) st.journal_bytes += es.journal_bytes - jb0;

    const SampleParams &sp = s.sp;
    if (sp.max_tokens && s.emitted >= sp.max_tokens) return HM_ENGINE_E_PROTOCOL;
    const uint32_t remaining = sp.max_tokens ? sp.max_tokens - s.emitted : UINT32_MAX;
    SpecVerifyMode vmode = spec_verify_mode(sp, s.pending_q_deterministic,
                                            s.pending_q_probs.size(), count,
                                            s.sharded_q_count(), uint32_t(s.pending_q_sparse.size()));
    if (vmode == SpecVerifyMode::Missing) return HM_ENGINE_E_PROTOCOL;
    out_emitted.clear();
    static thread_local std::vector<float> logits;
    static thread_local std::vector<double> p_probs;
    static thread_local std::vector<double> residual;
    if (logits.size() != size_t(kVocab)) logits.assign(kVocab, -200.f);
    auto fill_logits = [&](uint32_t r, uint32_t &tok) {
        double t0 = now_ns();
        uint32_t m = s.emitted + r;
        tok = true_token(s.seq_id, m, in.eos_m, cfg.eos_id);
        std::fill(logits.begin(), logits.end(), -200.f);
        logits[tok] = 30.f;
        tn[ST_TLOGITS] += now_ns() - t0;
    };
    auto argmax_logits = [&]() -> uint32_t {
        uint32_t best = 0;
        float bv = logits[0];
        for (uint32_t i = 1; i < uint32_t(kVocab); ++i)
            if (logits[i] > bv) { bv = logits[i]; best = i; }
        return best;
    };
    double v0 = now_ns();
    if (vmode == SpecVerifyMode::Greedy) {
        uint32_t target[kMaxDraftBlock + 1]{};
        uint32_t limit = std::min(count, remaining);
        for (uint32_t r = 0; r < limit; ++r) {
            uint32_t tok;
            fill_logits(r, tok);
            target[r] = argmax_logits();
            if (target[r] != tok) return HM_ENGINE_E_PROTOCOL;
        }
        uint32_t accepted = greedy_commit_count(target, drafts, count, remaining, sp.eos_token_id);
        out_emitted.assign(target, target + accepted);
    } else if (vmode == SpecVerifyMode::OneHot || count == 1) {
        auto stt = verify_one_hot({drafts, count - 1}, remaining, sp.eos_token_id, out_emitted,
                                  [&](unsigned r, uint32_t *out) -> hm_engine_status_t {
                                      uint32_t tok;
                                      fill_logits(r, tok);
                                      Rng rng = filtered_rng(sp.seed, plan.step_id, s.seq_id,
                                                             s.emitted + r);
                                      *out = sample_logits(logits.data(), kVocab, sp.temperature,
                                                           sp.top_k, sp.top_p, rng);
                                      return HM_ENGINE_OK;
                                  });
        if (stt != HM_ENGINE_OK) return stt;
    } else {
        // Lossless dense/sparse-q verify loop (forward.cpp:3123-3201 transcription).
        uint32_t want = std::min(count, remaining);
        residual.resize(kVocab);
        bool stop = false;
        for (uint32_t r = 0; r < want && !stop; ++r) {
            if (out_emitted.size() >= remaining) break;
            uint32_t tok_target;
            fill_logits(r, tok_target);
            build_distribution(logits.data(), kVocab, sp.temperature, sp.top_k, sp.top_p, p_probs);
            if (p_probs.size() != size_t(kVocab)) return HM_ENGINE_E_HIP;
            uint32_t tok = 0;
            bool acc = false;
            Rng vrng(fwd_mix64(sp.seed ^ (plan.step_id * 0x9e3779b97f4a7c15ULL) ^
                               (uint64_t(s.seq_id) << 32) ^ uint64_t(s.emitted + r) ^
                               0xD1B54A32D192ED03ULL));
            if (r + 1 < count) {
                uint32_t d = drafts[r];
                if (d >= uint32_t(kVocab)) return HM_ENGINE_E_PROTOCOL;
                if (!s.pending_q_sparse.empty()) {
                    if (r >= s.pending_q_sparse.size()) return HM_ENGINE_E_PROTOCOL;
                    const auto &sq = s.pending_q_sparse[r];
                    double qd = 0.0;
                    for (uint32_t ci = 0; ci < sq.count; ++ci)
                        if (sq.ids[ci] == d) { qd = sq.probs[ci]; break; }
                    if (!(qd > 0.0 && qd <= 1.0)) return HM_ENGINE_E_PROTOCOL;
                    double u = vrng.uniform01();
                    if (u * qd < p_probs[d]) {
                        tok = d;
                        acc = true;
                    } else {
                        std::copy(p_probs.begin(), p_probs.end(), residual.begin());
                        for (uint32_t ci = 0; ci < sq.count; ++ci) {
                            uint32_t tid = sq.ids[ci];
                            if (tid < uint32_t(kVocab)) {
                                double rv = residual[tid] - sq.probs[ci];
                                residual[tid] = rv > 0.0 ? rv : 0.0;
                            }
                        }
                        double z = 0.0;
                        for (int t = 0; t < kVocab; ++t) z += residual[t];
                        if (!(z > 0.0) || !std::isfinite(z)) return HM_ENGINE_E_PROTOCOL;
                        tok = sample_distribution(residual, vrng);
                        acc = false;
                    }
                } else {
                    return HM_ENGINE_E_PROTOCOL;
                }
            } else {
                tok = sample_distribution(p_probs, vrng);
                acc = false;
            }
            out_emitted.push_back(tok);
            if (r + 1 < count) {
                if (acc) {
                    if (sp.eos_token_id != 0 && tok == sp.eos_token_id) { stop = true; break; }
                    continue;
                }
                stop = true;
                break;
            }
        }
    }
    tn[ST_VERIFY] += now_ns() - v0;
    if (out_emitted.empty()) return HM_ENGINE_E_PROTOCOL;
    uint32_t valid = spec_valid_rows(count, uint32_t(out_emitted.size()));
    double r0 = now_ns();
    if (valid < count) {
        if (rank == 0) { ++st.rollback_slots; st.rollback_rows += count - valid; }
        uint32_t rej = count - valid;
        uint32_t rr = std::min(rej, uint32_t(kWindow));
        for (uint32_t j = 0; j < rr; ++j) {
            uint32_t pos = p0 + valid + j;
            uint32_t win = pos % kWindow;
            for (uint32_t layer = 0; layer < uint32_t(kLayers); ++layer)
                sl.ring[size_t(layer) * kWindow + win] =
                    es.journal[size_t(layer) * kSpecBatchRows + row0 + valid + j];
            if (rank == 0) { ++st.ring_restore_rows; st.ring_bytes += uint64_t(kLayers) * 528u; }
        }
        std::memcpy(sl.comp.data(), snap.comp.data(), 24576);
        if (rank == 0) st.comp_bytes += 24576;
        for (uint32_t r = 0; r < valid; ++r) comp_write(sl, p0 + r, row_tok[r], 0);
        if (rank == 0) ++st.comp_replays;
        uint32_t last_keep_lg = (p0 + valid - 1u) / kWindow;
        for (uint32_t lg = last_keep_lg + 1u; lg <= snap.last_lg; ++lg) {
            uint32_t orig = snap.orig[lg - (p0 / kWindow)];
            if (orig != UINT32_MAX || sl.pages[lg] == UINT32_MAX) continue;
            release_page(es, sl.pages[lg]);
            sl.pages[lg] = UINT32_MAX;
            sl.page_rec.erase(lg);
            ++es.page_table_stores;
            if (rank == 0) { ++st.page_table_stores; ++st.pages_released; }
        }
        int64_t snap_eng[3] = {snap.eng[0], snap.eng[1], snap.eng[2]};
        std::memcpy(sl.eng, snap_eng, sizeof(sl.eng));
        for (uint32_t r = 0; r < valid; ++r) eng_hist_step(sl.eng, int64_t(row_tok[r]));
    }
    tn[ST_ROLLBACK] += now_ns() - r0;

    double c0 = now_ns();
    sl.anchor = s.history.end ? s.history.at(s.history.end - 1u) : sl.anchor;
    sl.pred_pos = p0 + valid - 1u;
    sl.pred_tok = row_tok[valid - 1u];
    sl.pred_valid = true;
    s.processed += valid;
    s.observe(count, valid);
    rp.reset_track(rank, si);
    bool cb_err = false;
    for (uint32_t k = 0; k < out_emitted.size(); ++k) {
        uint32_t tok = out_emitted[k];
        bool eos = sp.eos_token_id != 0 && tok == sp.eos_token_id;
        if (emit_cb(rp, rank, si, plan.step_id, tok, eos, in, st) != 0) cb_err = true;
        s.emitted += 1;
        s.history.append(tok, cfg.suffix_limit != 0);
        sl.stream.push_back(tok);
        if (eos) s.finished = true;
        if (s.finished) break;
    }
    if (cb_err) {
        sl.term = 4;
    } else if (sl.tr.sink_rejected) {
        sl.term = 3;
    } else if (sl.tr.step_count > 0) {
        if (sl.tr.last_flags & 2u) sl.term = 1;
        else if (sl.tr.max_tokens && sl.tr.count >= sl.tr.max_tokens) sl.term = 2;
    } else {
        sl.term = 5;
    }
    ++st.commits_r[rank];
    if (rank == 0) {
        if (sl.tr.sink_rejected) ++st.sink_rejects;
        if (sl.term == 1) ++st.term_stop;
        if (sl.term == 2) ++st.term_len;
        if (sl.term >= 3) ++st.term_err;
        ++st.commits;
    }
    s.pending_draft_count = 0;
    s.pending_q_probs.clear();
    spec_q_release(fx, s);
    s.pending_q_deterministic = false;
    s.offer = {};
    tn[ST_COMMIT_CB] += now_ns() - c0;
    return cb_err ? HM_ENGINE_E_PROTOCOL : HM_ENGINE_OK;
}

inline void run_ranks(const std::array<int, 3> &rounding, const std::function<void(int)> &fn) {
    std::thread th[3];
    for (int r = 0; r < 3; ++r) {
        th[r] = std::thread([&, r] {
            if (!std::fesetround(rounding[r])) {}
            fn(r);
            (void)std::fesetround(FE_TONEAREST);
        });
    }
    for (int r = 0; r < 3; ++r) th[r].join();
}

inline bool Replay::step(const StepInput &in, StepStats &st, double *wall_out) {
    double wall0 = now_ns();
    st = StepStats{};
    const auto ag_ok0 = gate.ag_ok, ag_bytes0 = gate.ag_bytes, ag_to0 = gate.ag_timeouts;
    const auto ginl_ok0 = gate.ginl_ok, ginl_bytes0 = gate.ginl_bytes, ginl_to0 = gate.ginl_timeouts;
    const auto inl_ok0 = gate.inl_ok, inl_bytes0 = gate.inl_bytes, inl_to0 = gate.inl_timeouts;
    const auto agree_ok0 = gate.agree_ok, agree_bytes0 = gate.agree_bytes;
    const auto ag_ns0 = gate.ag_ns, ginl_ns0 = gate.ginl_ns, inl_ns0 = gate.inl_ns;
    const auto proj0 = gate.proj_calls, pkt0 = gate.pkt_calls;
    const auto merge0 = gate.merge_calls, hyb0 = gate.hybrid_calls;
    const auto auth_ok0 = gate.auth_ok;
    const auto auth_calls0 = gate.auth_calls;
    const auto auth_bytes0 = gate.auth_bytes;
    const auto auth_to0 = gate.auth_timeouts;
    const auto auth_ns0 = gate.auth_ns;
    hview = HView{};
    hview.reject_at = in.h_reject_at;
    for (auto &v : pending_cb) v.clear();
    const unsigned it0 = inner.rounds, im0 = inner.mismatches;
    const uint64_t ib0 = inner.bytes;

    for (int r = 0; r < 3; ++r) relink(r);
    hm_step_batch_t batch{};
    batch.abi_version = HM_ENGINE_ABI_VERSION;
    batch.world_size = HM_ENGINE_WORLD_SIZE;
    batch.step_id = in.propose_step;
    batch.kv_generation = kv_generation;
    batch.n_slots = cfg.S;
    batch.n_inline_tokens = cfg.S;
    for (unsigned si = 0; si < cfg.S; ++si) {
        auto &slot = batch.slots[si];
        slot = hm_step_slot_t{};
        slot.seq_id = si + 1;
        slot.pos = eng[0].slots[si].seq.processed;
        slot.token_offset = uint16_t(si);
        slot.token_count = 1;
        slot.kind = 0;
        slot.flags = 1;
        auto &h0 = eng[0].slots[si].seq.history;
        batch.inline_tokens[si] = h0.end ? h0.at(h0.end - 1u) : eng[0].slots[si].anchor;
    }
    cur_batch = batch;

    struct StepWork {
        Replay *rp = nullptr;
        const StepInput *in = nullptr;
        StepStats *st = nullptr;
        hm_step_batch_t *batch = nullptr;
        RankWorld rw[3];
        std::array<StepPlan, 3> plans;
    } w;
    w.rp = this;
    w.in = &in;
    w.st = &st;
    w.batch = &batch;
    for (int r = 0; r < 3; ++r) {
        auto &rw = w.rw[r];
        rw.rank = r;
        rw.cfg = &cfg;
        rw.in = &in;
        rw.st = &st;
        rw.inner = &inner;
        rw.pkt_bar = &pkt_bar;
        rw.pkt_ids = &pkt_ids;
        rw.pkt_vals = &pkt_vals;
    }
    auto setup_rw = [&](int r) {
        Fixture &fx = eng[r].fx;
        relink(r);
        fx.rw = &w.rw[r];
        w.rw[r].slots = eng[r].slots.data();
        w.rw[r].nslots = cfg.S;
    };

    // phase 1: propose
    run_ranks(cfg.rounding, [&](int r) {
        setup_rw(r);
        Fixture &fx = eng[r].fx;
        if (in.missing_rank && r == in.missing_id) { st.status[r] = 99; return; }
        std::array<SampleParams, 16> saved{};
        bool changed = cfg.mode == 1 && in.sampler_change;
        if (changed) {
            for (unsigned si = 0; si < cfg.S; ++si) {
                saved[si] = fx.slot_seq[si]->sp;
                fx.slot_seq[si]->sp.temperature = 0.f;
                fx.slot_seq[si]->sp.top_p = 1.f;
                fx.slot_seq[si]->sp.top_k = 0;
            }
        }
        DraftRequest req[HM_STEP_MAX_SLOTS];
        for (unsigned si = 0; si < cfg.S; ++si) {
            req[si].seq = fx.slot_seq[si];
            req[si].anchor = batch.inline_tokens[si];
            if (r == in.anchor_rank && int(si) == in.anchor_slot)
                req[si].anchor ^= in.anchor_xor;
        }
        unsigned nreq = cfg.S;
        if (in.swap_rank2 && r == 2 && nreq >= 2) std::swap(req[0], req[1]);
        double t0 = now_ns();
        hm_engine_status_t status = propose_batch(fx, {req, nreq}, cfg.S, in.propose_step);
        st.per_ns[r][ST_PROPOSE] += now_ns() - t0;
        if (changed) {
            for (unsigned si = 0; si < cfg.S; ++si) fx.slot_seq[si]->sp = saved[si];
        }
        st.status[r] = status;
        st.offer0[r] = fx.slot_seq[0]->available_drafts();
        st.entries[r] += fx.entries;
        st.attempted[r] += fx.attempted;
        if (fx.ds.rows) {
            st.rows[r] = fx.ds.rows;
            st.packet[r] = fx.ds.packet_per_rank;
            st.trim[r] = fx.ds.trim_per_rank;
            if (r == 0) st.max_k = std::max(st.max_k, fx.ds.max_k);
        }
    });

    // phase 1.5: owner builds plan + wire broadcast
    auto &owner_plan = w.plans[0];
    std::vector<uint32_t> words;
    {
        double t0 = now_ns();
        hm_engine_status_t pst = make_plan(eng[0].fx, batch, owner_plan);
        if (pst == HM_ENGINE_OK) pst = plan_build_words(owner_plan, words);
        st.per_ns[0][ST_PLAN] += now_ns() - t0;
        st.plan_wire_bytes = words.size() * 4u * 2u;
        st.plan_rows = owner_plan.rows.size();
        st.plan_slots = uint32_t(owner_plan.slots.size());
        st.plan_count_min = owner_plan.slots.empty() ? 0 : UINT32_MAX;
        st.plan_count_max = 0;
        for (const auto &sm : owner_plan.slots) {
            st.plan_count_min = std::min(st.plan_count_min, sm.token_count);
            st.plan_count_max = std::max(st.plan_count_max, sm.token_count);
        }
        for (int r = 0; r < 3; ++r)
            if (st.status[r] == HM_ENGINE_OK && (pst != HM_ENGINE_OK || words.empty()))
                st.status[r] = HM_ENGINE_E_PROTOCOL;
    }

    // phase 2: parse + optional resolve + verify/commit
    run_ranks(cfg.rounding, [&](int r) {
        setup_rw(r);
        Fixture &fx = eng[r].fx;
        RankWorld &rw = w.rw[r];
        (void)rw;
        if (in.missing_rank && r == in.missing_id) { st.status[r] = 99; return; }
        auto &plan_r = w.plans[r];
        plan_r = StepPlan{};
        double t0 = now_ns();
        plan_parse_words(words, plan_r);
        st.per_ns[r][ST_PLAN_WIRE] += now_ns() - t0;

        hm_engine_status_t status = HM_ENGINE_OK;
        if (cfg.suffix_limit > 0) {
            if (st.status[r] != HM_ENGINE_OK) {
                /* Production stops forward_execute when propose_batch fails; do not
                 * run resolve on a rank whose propose already failed. */
                status = hm_engine_status_t(st.status[r]);
            } else if (!plan_ok(plan_r)) {
                status = HM_ENGINE_E_PROTOCOL;
                st.status[r] = status;
            } else {
                auto sum_mock = [&] {
                    double z = 0;
                    for (int q = ST_PROJ; q <= ST_INNER; ++q) z += st.per_ns[r][q];
                    return z;
                };
                double sm0 = sum_mock();
                double tr0 = now_ns();
                status = resolve_drafts(fx, plan_r, run_fixture_drafts);
                double overhead = (now_ns() - tr0) - (sum_mock() - sm0);
                if (overhead > 0) st.per_ns[r][ST_PROPOSE] += overhead;
                st.status[r] = status;
                st.entries[r] += fx.entries;
                st.attempted[r] += fx.attempted;
                if (fx.ds.rows) {
                    st.rows[r] = fx.ds.rows;
                    st.packet[r] = fx.ds.packet_per_rank;
                    st.trim[r] = fx.ds.trim_per_rank;
                    if (r == 0) st.max_k = std::max(st.max_k, fx.ds.max_k);
                }
                if (r == 0 && status == HM_ENGINE_OK && !in.probe_only) {
                    st.plan_rows = uint32_t(plan_r.rows.size());
                    st.plan_slots = uint32_t(plan_r.slots.size());
                    st.plan_count_min = plan_r.slots.empty() ? 0 : UINT32_MAX;
                    st.plan_count_max = 0;
                    st.plan_counts.clear();
                    for (const auto &sm : plan_r.slots) {
                        st.plan_count_min = std::min(st.plan_count_min, sm.token_count);
                        st.plan_count_max = std::max(st.plan_count_max, sm.token_count);
                        st.plan_counts.push_back(sm.token_count);
                    }
                }
            }
        } else {
            if (st.status[r] == HM_ENGINE_OK) {
                if (!plan_ok(plan_r)) st.status[r] = HM_ENGINE_E_PROTOCOL;
            }
            status = hm_engine_status_t(st.status[r]);
        }
        if (status != HM_ENGINE_OK) {
            st.terms[r].assign(cfg.S, 4);
            for (int si = 0; si < int(cfg.S); ++si) eng[r].slots[si].term = 4;
            return;
        }
        if (in.probe_only) {
            st.terms[r].clear();
            for (unsigned si = 0; si < cfg.S; ++si) st.terms[r].push_back(eng[r].slots[si].term);
            return;
        }
        uint32_t row0 = 0;
        hm_engine_status_t st_err = HM_ENGINE_OK;
        for (uint32_t sp = 0; sp < plan_r.slots.size(); ++sp) {
            const uint32_t count = plan_r.slots[sp].token_count;
            if (row0 + count > plan_r.rows.size()) { st_err = HM_ENGINE_E_PROTOCOL; break; }
            if (cfg.suffix_limit > 0) {
                auto *sq = seq_lookup(fx, plan_r.slots[sp].seq_id, false);
                unsigned cnt = sq ? sq->pending_draft_count : 0;
                uint64_t h = 0x9e3779b97f4a7c15ULL;
                if (sq)
                    for (unsigned j = 0; j < cnt && j < kMaxDraftBlock; ++j)
                        h = h * 131u + sq->pending_drafts[j];
                st.drafts[r].push_back({cnt, unsigned(h ^ (h >> 32))});
            } else {
                auto *sq = seq_lookup(fx, plan_r.slots[sp].seq_id, false);
                unsigned cnt = sq ? sq->pending_draft_count : 0;
                uint64_t h = 0x9e3779b97f4a7c15ULL;
                if (sq)
                    for (unsigned j = 0; j < cnt && j < kMaxDraftBlock; ++j)
                        h = h * 131u + sq->pending_drafts[j];
                st.drafts[r].push_back({cnt, unsigned(h ^ (h >> 32))});
            }
            std::vector<uint32_t> em;
            auto one = verify_commit_slot(*this, r, sp, plan_r, row0, in, st, em);
            if (one != HM_ENGINE_OK) { st_err = one; break; }
            if (r == 0 && !em.empty()) {
                uint32_t last = em.back();
                if (cfg.eos_id != 0 && last == cfg.eos_id) ++st.eos_stops;
                else if (em.size() == count) ++st.bonuses;
                else ++st.corrections;
            }
            st.emitted[r].push_back(em);
            row0 += count;
        }
        st.terms[r].clear();
        if (st_err != HM_ENGINE_OK) {
            st.status[r] = st_err;
            for (int si = 0; si < int(cfg.S); ++si)
                if (eng[r].slots[si].term == 0) eng[r].slots[si].term = 4;
        }
        for (unsigned si = 0; si < cfg.S; ++si) st.terms[r].push_back(eng[r].slots[si].term);
    });

#ifdef D328_AUTHORITY
    run_ranks(cfg.rounding, [&](int r) {
        if (st.status[r] != HM_ENGINE_OK) return;
        setup_rw(r);
        Fixture &fx = eng[r].fx;
        hm_rdma_inline_exchange_t ex{};
        uint32_t words[3] = {0x484D4842u, 0u, 0u};
        ex.length = sizeof(words);
        std::memcpy(ex.local, words, sizeof(words));
        hm_engine_status_t ast = exchange_inline(fx, ex, 0);
        if (ast != HM_ENGINE_OK) st.status[r] = ast;
    });
    if (st.status[0] == HM_ENGINE_OK) {
        hm_engine_status_t fst = flush_deferred_callbacks(h_token_cb, &hview, pending_cb[0]);
        if (fst != HM_ENGINE_OK) st.status[0] = fst;
    } else {
        pending_cb[0].clear();
    }
#endif
    auto sum3u = [](const std::array<uint64_t, 3> &a) { return a[0] + a[1] + a[2]; };
    auto sum3d = [](const std::array<double, 3> &a) { return a[0] + a[1] + a[2]; };
    st.gate_rounds = unsigned((sum3u(gate.ag_ok) - sum3u(ag_ok0) +
                               sum3u(gate.ginl_ok) - sum3u(ginl_ok0)) / 3u);
    st.gate_bytes = size_t(sum3u(gate.ag_bytes) - sum3u(ag_bytes0) +
                           sum3u(gate.ginl_bytes) - sum3u(ginl_bytes0));
    st.gate_timeouts = unsigned(sum3u(gate.ag_timeouts) - sum3u(ag_to0) +
                                sum3u(gate.ginl_timeouts) - sum3u(ginl_to0));
    st.hybrid_rounds = unsigned(sum3u(gate.inl_ok) - sum3u(inl_ok0)) / 3u;
    st.hybrid_bytes = size_t(sum3u(gate.inl_bytes) - sum3u(inl_bytes0));
    st.hybrid_timeouts = unsigned(sum3u(gate.inl_timeouts) - sum3u(inl_to0));
    st.proj_calls = unsigned(sum3u(gate.proj_calls) - sum3u(proj0));
    st.pkt_calls = unsigned(sum3u(gate.pkt_calls) - sum3u(pkt0));
    st.merge_calls = unsigned(sum3u(gate.merge_calls) - sum3u(merge0));
    st.hybrid_calls = unsigned(sum3u(gate.hybrid_calls) - sum3u(hyb0));
    for (int r = 0; r < 3; ++r) {
        st.gate_bytes_r[r] = size_t((gate.ag_bytes[r] - ag_bytes0[r]) +
                                    (gate.ginl_bytes[r] - ginl_bytes0[r]));
        st.hybrid_bytes_r[r] = size_t(gate.inl_bytes[r] - inl_bytes0[r]);
        st.gate_ns_r[r] = (gate.ag_ns[r] - ag_ns0[r]) + (gate.ginl_ns[r] - ginl_ns0[r]);
        st.hybrid_ns_r[r] = gate.inl_ns[r] - inl_ns0[r];
    }
    (void)sum3d;
    st.inner_rounds = unsigned((sum3u(gate.agree_ok) - sum3u(agree_ok0)) / 3u);
    st.inner_mismatch = 0;
    st.inner_bytes = size_t(sum3u(gate.agree_bytes) - sum3u(agree_bytes0));
    st.auth_rounds = unsigned((sum3u(gate.auth_ok) - sum3u(auth_ok0)) / 3u);
    for (int r = 0; r < 3; ++r)
        st.auth_calls = std::max(st.auth_calls,
                                 unsigned(gate.auth_calls[r] - auth_calls0[r]));
    st.auth_bytes = size_t(sum3u(gate.auth_bytes) - sum3u(auth_bytes0));
    st.auth_timeouts = unsigned(sum3u(gate.auth_timeouts) - sum3u(auth_to0));
    for (int r = 0; r < 3; ++r) {
        st.auth_bytes_r[r] = size_t(gate.auth_bytes[r] - auth_bytes0[r]);
        st.auth_ns_r[r] = gate.auth_ns[r] - auth_ns0[r];
    }
    st.h_callbacks = hview.callbacks;
    st.h_tokens = hview.tokens;
    st.h_status = st.status[0];
    st.h_health = gate.fatal_r[0] ? unsigned(HM_ENGINE_E_RDMA) : unsigned(HM_ENGINE_OK);
    {
        const int s0 = int(st.status[0]);
        const bool fatal = s0 <= -4 || s0 == HM_ENGINE_E_HIP || s0 == HM_ENGINE_E_RDMA ||
                           s0 == HM_ENGINE_E_NONFINITE;
        st.h_broken = s0 != 0 && (fatal || st.h_health != 0);
    }
    (void)it0; (void)im0; (void)ib0;
    if (wall_out) *wall_out = now_ns() - wall0;
    return true;
}

} // namespace d225

hm_engine_status_t dspine2_draft_batch(Fixture &e, const Dspine2Batch &batch, bool greedy,
                                       uint64_t step, uint32_t active, Dspine2DraftBudget *budget) {
    return d225::dspine2_mock(e, batch, greedy, step, active, budget);
}

} // namespace hmrt
