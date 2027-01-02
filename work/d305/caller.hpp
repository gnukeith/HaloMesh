// D268 — portable host replay of decode + actual verification loop (Y21 selector).
// Production slices bound from pinned y21 candidate/base + y20/v8 controls by extract.py.
#pragma once

#include "runtime_internal.hpp"

#include <array>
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

inline double now_ns() {
    using clk = std::chrono::steady_clock;
    return double(std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now().time_since_epoch()).count());
}
enum Stage {
    ST_PROPOSE, ST_PLAN, ST_PLAN_WIRE, ST_RESOLVE, ST_GATE, ST_PROJ, ST_PACKET, ST_MERGE,
    ST_SELECT, ST_INNER, ST_TLOGITS, ST_VERIFY, ST_ROLLBACK, ST_COMMIT_CB, ST_COUNT
};
[[maybe_unused]] static const char *kStageName[ST_COUNT] = {
    "propose", "plan", "plan_wire", "resolve", "gate", "proj_mock", "packet", "merge",
    "select", "inner_agree", "target_logits", "verify", "rollback", "commit_cb"
};
enum CopyKind {
    CP_PROJ = 0, CP_PACKET, CP_MERGE_OUT, CP_TARGET, CP_JOURNAL, CP_RING_RB,
    CP_COMP_RB, CP_PLAN, CP_PARSE, CP_HIST, CP_COUNT
};
[[maybe_unused]] static const char *kCopyName[CP_COUNT] = {
    "proj_write", "packet_copy", "merge_out", "target_logits_fill", "journal_save",
    "ring_restore", "comp_restore_replay", "plan_build", "plan_parse", "history_append"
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
    int mode = 0; // 0 greedy, 1 filtered sparse lossless, 2 unfiltered sparse lossless
    bool spec_enabled = true; // SampleParams.flags bit0 (H default off)
    int selector = 0;         // 0 = y21 candidate, 1 = y20 control, 2 = v8/base control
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
    if (p.slots.empty()) return false;
    if (!p.spec_verify) {
        uint32_t row = 0;
        for (uint32_t i = 0; i < p.slots.size(); ++i) {
            const auto &sm = p.slots[i];
            if (sm.kind == 3) {
                if (sm.token_count != 0) return false;
                continue;
            }
            if (sm.kind || sm.token_count != 1 || row >= p.rows.size()) return false;
            const auto &r = p.rows[row];
            if (r.seq_id != sm.seq_id || r.slot_index != i || r.kind || r.abs_pos != sm.pos ||
                r.token_id >= uint32_t(kVocab))
                return false;
            ++row;
        }
        return row == p.rows.size();
    }
    if (p.slots.size() > 1) return valid_spec_batch(p);
    if (p.rows.empty() || p.rows.size() > kSpecMaxRows) return false;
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

struct GateRec {
    bool received = false, terminal = true;
    unsigned status = HM_ENGINE_E_PROTOCOL;
    std::vector<uint32_t> words;
};
struct GateResult {
    bool pass = false;
    unsigned status = HM_ENGINE_E_PROTOCOL;
    bool terminal = true;
    bool timeout = false;
};
struct Gate {
    bool enabled = false;
    std::mutex m;
    std::condition_variable cv;
    std::array<GateRec, 3> rec{};
    int arrived = 0;
    bool decided = false;
    GateResult result{};
    double timeout_ms = 25.0;
    unsigned rounds = 0, timeouts = 0;
    uint64_t bytes = 0;

    void reset_step() {
        std::lock_guard<std::mutex> l(m);
        for (auto &r : rec) r = GateRec{};
        arrived = 0;
        decided = false;
        result = GateResult{};
    }
    GateResult decide(unsigned rank, bool terminal, unsigned status, std::vector<uint32_t> words) {
        std::unique_lock<std::mutex> l(m);
        rec[rank] = {true, terminal, status, std::move(words)};
        bytes += rec[rank].words.size() * 4u + 8u;
        if (!decided) {
            ++arrived;
            if (arrived == 3) {
                decide_locked();
                decided = true;
                cv.notify_all();
            } else {
                auto deadline = std::chrono::steady_clock::now() +
                                std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                    std::chrono::duration<double, std::milli>(timeout_ms));
                if (!cv.wait_until(l, deadline, [&] { return decided; })) {
                    if (!decided) {
                        result = GateResult{false, HM_ENGINE_E_PROTOCOL, true, true};
                        decided = true;
                        ++timeouts;
                        cv.notify_all();
                    }
                }
            }
        }
        return result;
    }
    void decide_locked() {
        ++rounds;
        bool same_term = rec[0].terminal == rec[1].terminal &&
                         rec[0].terminal == rec[2].terminal;
        bool same_words = rec[0].words == rec[1].words && rec[0].words == rec[2].words;
        bool ok = rec[0].received && rec[1].received && rec[2].received && same_term &&
                  same_words;
        unsigned codes[3] = {rec[0].status, rec[1].status, rec[2].status};
        for (int i = 0; i < 3; ++i)
            if (!rec[i].received || codes[i] != HM_ENGINE_OK) ok = false;
        std::sort(codes, codes + 3);
        unsigned code = HM_ENGINE_OK;
        for (unsigned c : codes)
            if (c != HM_ENGINE_OK) { code = c; break; }
        if (!same_words && ok) ok = false;
        if (!ok && code == HM_ENGINE_OK) code = HM_ENGINE_E_PROTOCOL;
        result = GateResult{ok, ok ? unsigned(HM_ENGINE_OK) : code, rec[0].terminal, false};
    }
};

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

struct DrawEvent {
    uint64_t step_id = 0, seed = 0;
    uint32_t seq_id = 0, slot_index = 0, r = 0, emitted = 0, token = 0;
    uint64_t w1 = 0, w2 = 0;
    uint8_t draws = 0;
    bool accepted = false;
    bool verify_one_row = false;
    bool operator==(const DrawEvent &) const = default;
};

struct StepInput {
    uint64_t propose_step = 1, plan_step = 2;
    bool probe_only = false;
    int cancel_slot = -1;
    bool no_propose = false;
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
    // d305 stop/carry/arrival seam: compact HM batch+requests to active slots. Inactive
    // slots keep their full state untouched; 0xffffffff is D268-identical.
    uint32_t active_mask = 0xffffffffu;
};

struct StepStats {
    std::array<std::array<uint64_t, CP_COUNT>, 3> copy_rank{};
    std::array<std::vector<DrawEvent>, 3> draws;
    std::array<std::vector<double>, 3> event_ns;
    std::array<double, 3> first_event_ns{};
    double step_start_ns = 0;
    unsigned cancel_pages_released = 0;
    unsigned verify_one_row_calls = 0;
    std::array<unsigned, 3> status{};
    std::array<unsigned, 3> entries{};
    std::array<unsigned, 3> attempted{};
    std::array<unsigned, 3> rows{};
    std::array<size_t, 3> packet{};
    std::array<size_t, 3> trim{};
    std::array<std::array<double, ST_COUNT>, 3> per_ns{};
    size_t plan_wire_bytes = 0;
    size_t gate_bytes = 0;
    size_t inner_bytes = 0;
    unsigned gate_rounds = 0, gate_timeouts = 0;
    unsigned inner_rounds = 0, inner_mismatch = 0;
    unsigned plan_rows = 0, draft_tokens = 0, offered = 0, max_k = 0, plan_slots = 0;
    unsigned plan_spec_verify = 0;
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
};

// Fixture-shaped mock workspace (set before resolve/commit).
struct RankWorld {
    int rank = 0;
    SlotState *slots = nullptr;
    unsigned nslots = 0;
    const ScenarioCfg *cfg = nullptr;
    const StepInput *in = nullptr;
    StepStats *st = nullptr;
    Gate *gate = nullptr;
    InnerMsg *inner = nullptr;
    GatherBar *pkt_bar = nullptr;
    std::array<std::vector<uint32_t>, 3> *pkt_ids = nullptr;
    std::array<std::vector<float>, 3> *pkt_vals = nullptr;
    bool gate_submitted = false;
    uint32_t gate_fail_status = HM_ENGINE_OK;
    std::vector<uint32_t> local_ids, merged_ids;
    std::vector<float> local_vals, merged_vals;
};

} // namespace d225
} // namespace hmrt

namespace hmrt {
using namespace d225;

struct Fixture {
    d225::Gate *gate = nullptr;
    unsigned entries = 0, attempted = 0;
    bool refused = false;
    struct { unsigned rank = 0; } cfg;
    struct { bool dfly = false, dspine2 = true; uint32_t dspark_k = kMtpBlock; } w;
    bool adaptive = true;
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
hm_engine_status_t dspine2_draft_batch(Fixture &, const Dspine2Batch &, bool, uint64_t, uint32_t,
                                       Dspine2DraftBudget *);
hm_engine_status_t run_drafts_budgeted(Fixture &, const DraftBatch &, uint64_t,
                                       Dspine2DraftBudget &);
hm_engine_status_t dspark_draft_batch(Fixture &, const DsparkBatch &, uint64_t);
hm_engine_status_t dfly_draft_batch(Fixture &, const DflyBatch &, bool, uint64_t);
void dspine2_merge_topk_y20(const uint32_t *, const float *, uint32_t, uint32_t, uint32_t,
                            uint32_t *, float *, bool);
void dspine2_merge_topk_v8(const uint32_t *, const float *, uint32_t, uint32_t, uint32_t,
                           uint32_t *, float *, bool);
hm_engine_status_t exchange_inline(Fixture &, hm_rdma_inline_exchange_t &, uint64_t) {
    return HM_ENGINE_E_PROTOCOL;
}
SeqState *seq_lookup(Fixture &e, uint32_t id, bool create) {
    if (create) std::abort();
    if (!id || id > e.slot_seq.size()) return nullptr;
    return e.slot_seq[id - 1];
}
bool apply_external_seed(Fixture &, SeqState &, unsigned) { return false; }

#define run_drafts run_fixture_drafts
#include "consts.inc"
#include "logic.inc"
#include "math.inc"
#include "forward.inc"
#undef run_drafts

inline hm_engine_status_t dspark_draft_batch(Fixture &, const DsparkBatch &, uint64_t) {
    return HM_ENGINE_E_PROTOCOL;
}
inline hm_engine_status_t dfly_draft_batch(Fixture &, const DflyBatch &, bool, uint64_t) {
    return HM_ENGINE_E_PROTOCOL;
}

// Verbatim verify_one_row lambda from V/y21 forward.cpp:3133-3201, bound to
// context names matching forward_execute's capture set and actually invoked.
inline hm_engine_status_t invoke_verify_one_row(
    uint32_t r0, std::vector<float> &batch, const SampleParams &sp, const StepPlan &plan,
    SeqState *s, const uint32_t *drafts, uint32_t count, std::vector<double> &p_probs,
    std::vector<double> &residual, uint32_t j, uint32_t &out_tok, bool &out_accepted) {
#include "verify_one_row.inc"
#line 3202 "forward.cpp"
    return verify_one_row(j, out_tok, out_accepted);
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

inline uint32_t full_token(uint32_t seq_id, uint32_t t) {
    uint64_t z = dmix64(0xF00DCAFE1234ULL ^ (uint64_t(seq_id) * 0x9e3779b97f4a7c15ULL) ^
                        (uint64_t(t) + 1u) * 0xd6e8feb86659fd93ULL);
    return uint32_t(z % uint64_t(kVocab));
}
inline uint32_t full_anchor(uint32_t seq_id) {
    return uint32_t(dmix64(0xA5A5F00DULL ^ uint64_t(seq_id) * 0x100000001b3ULL) % uint64_t(kVocab));
}
struct FullHistoryCache {
    bool built = false;
    std::array<TokenHistory, 8> hist;
    std::array<uint32_t, 8> anchor{};
    std::array<uint64_t, 8> digest{};
};
inline FullHistoryCache &full_hist() {
    static FullHistoryCache c;
    return c;
}
inline void ensure_full_hist() {
    FullHistoryCache &c = full_hist();
    if (c.built) return;
    for (unsigned si = 0; si < 8; ++si) {
        TokenHistory h;
        uint64_t dg = 1469598103934665603ULL;
        for (uint32_t t = 0; t < 409600u; ++t) {
            uint32_t tok = full_token(uint32_t(si + 1), t);
            h.append(tok, true);
            for (unsigned b = 0; b < 4; ++b) {
                dg ^= uint8_t((tok >> (8 * b)) & 0xffu);
                dg *= 1099511628211ULL;
            }
        }
        uint32_t a = full_anchor(uint32_t(si + 1));
        h.append(a, true);
        for (unsigned b = 0; b < 4; ++b) {
            dg ^= uint8_t((a >> (8 * b)) & 0xffu);
            dg *= 1099511628211ULL;
        }
        c.hist[si] = std::move(h);
        c.anchor[si] = a;
        c.digest[si] = dg;
        for (unsigned sj = 0; sj < si; ++sj)
            if (c.digest[sj] == dg) std::abort(); // histories must be distinct
    }
    c.built = true;
}

inline void seed_slot_state(EngineState &es, SlotState &sl, const ScenarioCfg &cfg, unsigned si) {
    const uint32_t seq_id = uint32_t(si + 1);
    const uint32_t P0 = cfg.full_history ? 409600u
                                         : (cfg.start_pos.empty() ? 384u + uint32_t(si) : cfg.start_pos[si]);
    if (cfg.full_history) ensure_full_hist();
    sl = SlotState{};
    SeqState &s = sl.seq;
    s.seq_id = seq_id;
    s.slot = int(si);
    s.active = true;
    s.processed = P0;
    s.emitted = cfg.full_history ? 1u : 0u;
    s.sp.temperature = cfg.mode == 0 ? 0.f : cfg.temp;
    s.sp.top_p = cfg.mode == 1 ? cfg.top_p : 1.f;
    s.sp.top_k = cfg.top_k;
    s.sp.seed = cfg.seeds.empty() ? (0x1234ULL + uint64_t(si) * 977u) : cfg.seeds[si];
    s.sp.max_tokens = cfg.max_tokens.empty() ? 8192u : cfg.max_tokens[si];
    s.sp.eos_token_id = cfg.eos_id;
    s.sp.flags = cfg.spec_enabled ? 1u : 0u;
    s.ema_accept = cfg.ema.empty() ? 3.f : cfg.ema[si];
    sl.ring.assign(size_t(kLayers) * kWindow, Row528{});
    sl.comp.assign(24576, 0);
    sl.pages.assign(kPageTableStride, UINT32_MAX);
    sl.eng[0] = sl.eng[1] = sl.eng[2] = -1;
    uint32_t anchor = 0;
    if (cfg.full_history) {
        sl.seq.history = full_hist().hist[si];
        anchor = full_hist().anchor[si];
    } else {
        for (uint32_t t = 0; t < P0; ++t) sl.seq.history.append(prior_token(seq_id, t), cfg.suffix_limit != 0);
        anchor = prior_token(seq_id, P0);
        sl.seq.history.append(anchor, cfg.suffix_limit != 0);
    }
    sl.anchor = anchor;
    uint32_t last_lg = P0 ? (P0 - 1u) / kWindow : 0u;
    for (uint32_t lg = 0; lg <= last_lg; ++lg) {
        uint32_t phys = acquire_page(es);
        sl.pages[lg] = phys;
        if (!cfg.full_history) sl.page_rec[lg].fill(0);
    }
    uint32_t start = P0 > uint32_t(kWindow) ? P0 - uint32_t(kWindow) : 0u;
    for (uint32_t p = start; p < P0; ++p) {
        uint32_t tok = cfg.full_history ? full_token(seq_id, p) : prior_token(seq_id, p);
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
    sl.tr.next_index = sl.seq.emitted;
    sl.tr.count = sl.seq.emitted;
    sl.tr.max_tokens = sl.seq.sp.max_tokens;
}

inline unsigned cancel_slot_state(EngineState &es, int si) {
    SlotState &sl = es.slots[si];
    uint32_t sid = sl.seq.seq_id;
    unsigned released = 0;
    for (uint32_t p : sl.pages)
        if (p != UINT32_MAX) {
            release_page(es, p);
            ++released;
        }
    sl = SlotState{};
    sl.term = 6;
    sl.seq.seq_id = sid;
    sl.seq.slot = si;
    sl.seq.active = false;
    return released;
}

inline uint64_t slot_state_hash(const SlotState &sl) {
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
    if (!sl.comp.empty()) mix(sl.comp.data(), sl.comp.size());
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
    mix32(sl.seq.history.end ? sl.seq.history.at(sl.seq.history.end - 1) : 0u);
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

struct Replay {
    ScenarioCfg cfg;
    std::array<EngineState, 3> eng;
    Gate gate;
    InnerMsg inner;
    GatherBar pkt_bar;
    std::array<std::vector<uint32_t>, 3> pkt_ids;
    std::array<std::vector<float>, 3> pkt_vals;
    uint64_t kv_generation = 1;
    hm_step_batch_t cur_batch{};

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
    fx.w.dspine2 = true;
    fx.w.dspark_k = kMtpBlock;
    fx.adaptive = cfg.adaptive;
    fx.suffix_limit = cfg.suffix_limit;
    fx.suffix_min = cfg.suffix_min;
    fx.dspine2_k = cfg.dspine2_k;
    fx.dspine2_min_cum_prob = cfg.min_cum_prob;
    fx.spec_max_active = cfg.max_active;
    fx.spec_multi_k = cfg.multi_k;
    fx.spec_q_slab_mask = 0;
    fx.fabric = Fabric{};
    fx.p_probs_buf.clear();
    fx.gate = gate.enabled ? &gate : nullptr;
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
    seed_slot_state(eng[r], eng[r].slots[si], cfg, unsigned(si));
    relink(r);
}

inline void Replay::init(const ScenarioCfg &c) {
    cfg = c;
    gate.enabled = false;
    gate.rec = {};
    gate.arrived = 0;
    gate.decided = false;
    gate.result = GateResult{};
    gate.rounds = gate.timeouts = 0;
    gate.bytes = 0;
    for (auto &b : inner.slots) b = InnerRound{};
    for (auto &s : pkt_bar.slots) s = GatherSlot{};
    inner.next_id = 1;
    inner.rounds = inner.mismatches = inner.partial = 0;
    inner.bytes = 0;
    kv_generation = 1;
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
    return slot_state_hash(sl);
}

inline std::string Replay::term_name(const SlotState &sl) const {
    switch (sl.term) {
    case 0: return "active";
    case 1: return "stop";
    case 2: return "length";
    case 3: return "err-sink";
    case 4: return "err-status";
    case 5: return "err-empty";
    case 6: return "cancelled";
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
        ensure_full_hist();
        sl.seq.history = full_hist().hist[si];
        anchor = full_hist().anchor[si];
    } else {
        for (uint32_t t = 0; t < P0; ++t) sl.seq.history.append(prior_token(seq_id, t), index);
        anchor = prior_token(seq_id, P0);
        sl.seq.history.append(anchor, index);
    }
    uint32_t last_lg = P0 ? (P0 - 1u) / kWindow : 0u;
    for (uint32_t lg = 0; lg <= last_lg; ++lg) {
        sl.pages[lg] = lg; // canonical logical==phys oracle naming; compared by presence/content only
        if (!cfg.full_history) sl.page_rec[lg].fill(0);
    }
    uint32_t start = P0 > uint32_t(kWindow) ? P0 - uint32_t(kWindow) : 0u;
    for (uint32_t p = start; p < P0; ++p) {
        uint32_t tok = cfg.full_history ? full_token(seq_id, p) : prior_token(seq_id, p);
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

// Incremental serial oracle: one ordinary target token per call, exact committed state.
struct SerialModel {
    ScenarioCfg cfg;
    EngineState eng;

    void init(const ScenarioCfg &c) {
        cfg = c;
        eng = EngineState{};
        eng.slots.resize(cfg.S);
        for (unsigned si = 0; si < cfg.S; ++si) seed_slot_state(eng, eng.slots[si], cfg, si);
    }
    void emit_one(int si, uint32_t tok) {
        SlotState &sl = eng.slots[si];
        SeqState &s = sl.seq;
        const bool index = cfg.suffix_limit != 0;
        uint32_t pos = s.processed;
        write_row(eng, si, 0, pos, sl.anchor, false);
        s.processed += 1;
        uint32_t emit_index = s.emitted;
        bool eos = cfg.eos_id != 0 && tok == cfg.eos_id;
        uint32_t flags = (emit_index ? 0u : 1u) | (eos ? 2u : 0u);
        s.emitted += 1;
        s.history.append(tok, index);
        sl.stream.push_back(tok);
        sl.tr.next_index += 1;
        sl.tr.step_count += 1;
        sl.tr.count += 1;
        sl.tr.last_token_id = tok;
        sl.tr.last_flags = flags;
        sl.tr.emitted_tokens.push_back(tok);
        if ((flags & 2u) || (sl.tr.max_tokens && sl.tr.count >= sl.tr.max_tokens))
            sl.tr.final_seq = 9000u + s.seq_id;
        if (eos) s.finished = true;
        sl.anchor = tok;
        if (eos) sl.term = 1;
        else if (sl.tr.max_tokens && sl.tr.count >= sl.tr.max_tokens) sl.term = 2;
        else sl.term = 0;
    }
    void cancel(int si) { (void)cancel_slot_state(eng, si); }
};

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

inline bool gate_admit(Fixture &e, const Dspine2Batch &batch, bool greedy, uint64_t step,
                       unsigned active, Dspine2DraftBudget &budget) {
    RankWorld &rw = *e.rw;
    if (!e.gate) return true;
    std::vector<uint32_t> w;
    push_words64(w, step);
    push_words(w, uint32_t(greedy));
    push_words(w, active);
    push_words(w, batch.size);
    push_words(w, batch.rows());
    push_words(w, budget.active_streams);
    push_words(w, budget.global_room);
    push_words(w, budget.hybrid_used);
    push_words(w, budget.hybrid_reserved);
    push_words(w, uint32_t(budget.has_slot_limits));
    push_words(w, e.suffix_limit);
    push_words(w, e.suffix_min);
    push_bits(w, e.dspine2_min_cum_prob);
    push_words(w, e.dspine2_k);
    push_words(w, e.spec_multi_k);
    push_words(w, e.spec_max_active);
    for (unsigned j = 0; j < batch.size; ++j) {
        const auto &x = batch.slots[j];
        auto &seq = *e.slot_seq[x.slot];
        const auto &sp = seq.sp;
        push_words(w, seq.seq_id);
        push_words(w, x.slot);
        push_words(w, x.pos);
        push_words(w, x.anchor);
        push_words(w, x.count);
        push_words(w, unsigned(x.previous != nullptr));
        push_words(w, unsigned(x.picks != nullptr));
        push_words(w, budget.slot_max_drafts[x.slot]);
        push_bits(w, sp.temperature);
        push_bits(w, sp.top_p);
        push_words(w, sp.top_k);
        push_words64(w, sp.seed);
        push_words(w, sp.max_tokens);
        push_words(w, sp.eos_token_id);
        push_words(w, sp.flags);
    }
    auto gr = e.gate->decide(e.cfg.rank, false, HM_ENGINE_OK, std::move(w));
    rw.gate_submitted = true;
    e.refused = !gr.pass;
    if (!gr.pass) {
        rw.gate_fail_status = gr.status;
        return false;
    }
    return true;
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
    if (!gate_admit(e, batch, greedy, step, active, *budget)) {
        return hm_engine_status_t(rw.gate_fail_status ? rw.gate_fail_status : unsigned(HM_ENGINE_E_PROTOCOL));
    }
    ++e.entries;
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
    st.copy_rank[rank][CP_PROJ] += uint64_t(n) * 8u;

    // 2. packet allgather (3 ranks write own slice, barrier, copy rank-major)
    t0 = now_ns();
    (*rw.pkt_ids)[rank].assign(rw.local_ids.begin(), rw.local_ids.end());
    (*rw.pkt_vals)[rank].assign(rw.local_vals.begin(), rw.local_vals.end());
    st.copy_rank[rank][CP_PACKET] += uint64_t(n) * 8u;
    unsigned mask = rw.pkt_bar->arrive(uint32_t(rank));
    std::vector<uint32_t> rank_ids(3 * n, UINT32_MAX);
    std::vector<float> rank_vals(3 * n, -INFINITY);
    unsigned present = 0;
    for (int r = 0; r < 3; ++r) {
        if (!(mask & (1u << r))) continue;
        ++present;
        if ((*rw.pkt_ids)[r].size() != n || (*rw.pkt_vals)[r].size() != n)
            return HM_ENGINE_E_PROTOCOL;
        std::memcpy(rank_ids.data() + size_t(r) * n, (*rw.pkt_ids)[r].data(), n * sizeof(uint32_t));
        std::memcpy(rank_vals.data() + size_t(r) * n, (*rw.pkt_vals)[r].data(), n * sizeof(float));
    }
    st.copy_rank[rank][CP_PACKET] += uint64_t(present) * n * 8u;
    tm[ST_PACKET] += now_ns() - t0;
    // keep packet slices for codegen; rank0 counts bytes once
    if (rank == 0) {
        st.packet[0] = st.packet[1] = st.packet[2] = e.ds.packet_per_rank;
        st.trim[0] = st.trim[1] = st.trim[2] = e.ds.trim_per_rank;
    }

    // 3. y21 unordered merge (same max_count call shape as dspine2_allgather_topk);
    // Y20 and original v8 controls remain available for selector checks.
    t0 = now_ns();
    rw.merged_ids.assign(n, 0xDEADBEEFu);
    rw.merged_vals.assign(n, 0.f);
    for (size_t q = 0; q < n; ++q) {
        uint32_t poison = 0xDEADBEEFu;
        std::memcpy(&rw.merged_vals[q], &poison, 4);
    }
    if (cfg.selector == 0) {
        dspine2_merge_topk(rank_ids.data(), rank_vals.data(), rows, uint32_t(k), uint32_t(k),
                           rw.merged_ids.data(), rw.merged_vals.data(), false, max_count);
    } else if (cfg.selector == 1) {
        dspine2_merge_topk_y20(rank_ids.data(), rank_vals.data(), rows, uint32_t(k), uint32_t(k),
                               rw.merged_ids.data(), rw.merged_vals.data(), false);
    } else {
        dspine2_merge_topk_v8(rank_ids.data(), rank_vals.data(), rows, uint32_t(k), uint32_t(k),
                              rw.merged_ids.data(), rw.merged_vals.data(), false);
    }
    {
        uint64_t writes = cfg.selector == 0 ? uint64_t(bs) * max_count * k * 8u
                                            : uint64_t(rows) * k * 8u;
        st.copy_rank[rank][CP_MERGE_OUT] += writes;
    }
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
        hm_engine_status_t ast = rw.inner->exchange(rank, p1_st, target_k, kDspine2Slots, agreed_k, 0u,
                                                    false);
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
    hm_engine_status_t ast = rw.inner->exchange(rank, sel0_st, &local_agree, sizeof(local_agree), &agreed);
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
            ast = rw.inner->exchange(rank, sel_st, &local_agree, sizeof(local_agree), &agreed, owner);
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
    // hybrid suffix extension (no fabric exchange in host)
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
        SlotMeta meta{};
        meta.seq_id = slot.seq_id;
        meta.sp = s->sp;
        meta.flags = slot.flags;
        if (slot.kind == 3) {
            meta.kind = 3;
            meta.pos = slot.pos;
            meta.token_count = 0;
            plan.slots.push_back(meta);
            continue;
        }
        unsigned start_pos = s->processed, slot_index = si;
        meta.kind = slot.kind;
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
    {
        double rel = now_ns() - st.step_start_ns;
        if (st.event_ns[rank].empty()) st.first_event_ns[rank] = rel;
        st.event_ns[rank].push_back(rel);
    }
    if (rank == 0) ++st.callbacks;
    uint32_t expected = uint32_t(tr.next_index);
    bool rel_ok = ev.index >= tr.emitted_base && (ev.index - tr.emitted_base) == expected;
    if (!rel_ok || (ev.flags & ~0x0fu) || tr.seq_id != ev.seq_id)
        return -1;
    if (in.cb_bad && int(si) == in.cb_slot && ev.index == in.cb_at) return -1;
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
    st.copy_rank[rank][CP_HIST] += 4u;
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
    st.copy_rank[rank][CP_JOURNAL] += uint64_t(count) * uint64_t(kLayers) * 528u;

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
    auto record_draw = [&](bool vrow, uint64_t seed, uint32_t r, uint32_t tok, bool acc,
                           uint8_t draws) {
        DrawEvent de;
        de.step_id = plan.step_id;
        de.seq_id = s.seq_id;
        de.slot_index = uint32_t(si);
        de.r = r;
        de.emitted = s.emitted + r;
        de.seed = seed;
        de.token = tok;
        de.accepted = acc;
        de.draws = draws;
        de.verify_one_row = vrow;
        Rng probe(seed);
        de.w1 = probe.next();
        if (draws >= 2) de.w2 = probe.next();
        st.draws[rank].push_back(de);
    };
    double v0 = now_ns();
    double fill_acc = 0.0;
    auto fill_logits = [&](uint32_t r, uint32_t &tok) {
        double t0 = now_ns();
        uint32_t m = s.emitted + r;
        tok = true_token(s.seq_id, m, in.eos_m, cfg.eos_id);
        std::fill(logits.begin(), logits.end(), -200.f);
        logits[tok] = 30.f;
        double dt = now_ns() - t0;
        tn[ST_TLOGITS] += dt;
        fill_acc += dt;
        st.copy_rank[rank][CP_TARGET] += uint64_t(kVocab) * 4u;
    };
    auto argmax_logits = [&]() -> uint32_t {
        uint32_t best = 0;
        float bv = logits[0];
        for (uint32_t i = 1; i < uint32_t(kVocab); ++i)
            if (logits[i] > bv) { bv = logits[i]; best = i; }
        return best;
    };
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
                                      uint64_t init_state = rng.state;
                                      *out = sample_logits(logits.data(), kVocab, sp.temperature,
                                                           sp.top_k, sp.top_p, rng);
                                      record_draw(false, init_state, r, *out, false, 1);
                                      return HM_ENGINE_OK;
                                  });
        if (stt != HM_ENGINE_OK) return stt;
    } else {
        // Source-exact forward.cpp:3133-3230 lossless loop invoking verify_one_row.
        uint32_t want = std::min(count, remaining);
        residual.resize(kVocab);
        bool stop = false;
        static thread_local std::vector<float> batch_buf;
        for (uint32_t r0 = 0; r0 < want && !stop;) {
            uint32_t g = std::min<uint32_t>(want - r0, kMaxBatchLogitsRows);
            if (!g) return HM_ENGINE_E_PROTOCOL;
            batch_buf.resize(size_t(g) * kVocab);
            for (uint32_t j = 0; j < g; ++j) {
                double t0 = now_ns();
                uint32_t m = s.emitted + r0 + j;
                uint32_t tok = true_token(s.seq_id, m, in.eos_m, cfg.eos_id);
                float *rowp = batch_buf.data() + size_t(j) * kVocab;
                std::fill(rowp, rowp + kVocab, -200.f);
                rowp[tok] = 30.f;
                double dt = now_ns() - t0;
                tn[ST_TLOGITS] += dt;
                fill_acc += dt;
                st.copy_rank[rank][CP_TARGET] += uint64_t(kVocab) * 4u;
            }
            for (uint32_t j = 0; j < g; ++j) {
                const uint32_t r = r0 + j;
                if (out_emitted.size() >= remaining) { stop = true; break; }
                uint32_t tok = 0;
                bool acc = false;
                double vy0 = now_ns();
                hm_engine_status_t vst = invoke_verify_one_row(
                    r0, batch_buf, sp, plan, &s, drafts, count, p_probs, residual, j, tok, acc);
                double vdt = now_ns() - vy0;
                tn[ST_VERIFY] += vdt;
                if (vst != HM_ENGINE_OK) return vst;
                if (rank == 0) ++st.verify_one_row_calls;
                uint64_t seed = mix64(sp.seed ^ (plan.step_id * 0x9e3779b97f4a7c15ULL) ^
                                      (uint64_t(s.seq_id) << 32) ^ uint64_t(s.emitted + r) ^
                                      0xD1B54A32D192ED03ULL);
                uint8_t draws = (r + 1 < count) ? (acc ? 1 : 2) : 1;
                record_draw(true, seed, r, tok, acc, draws);
                out_emitted.push_back(tok);
                if (r + 1 < count) {
                    if (acc) {
                        if (sp.eos_token_id != 0 && tok == sp.eos_token_id) {
                            stop = true;
                            break;
                        }
                        continue;
                    }
                    stop = true;
                    break;
                }
            }
            r0 += g;
        }
        fill_acc = 0.0; // already excluded from verify time per row
    }
    if (fill_acc > 0.0) {
        double total = now_ns() - v0;
        tn[ST_VERIFY] += total > fill_acc ? total - fill_acc : 0.0;
    }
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
        st.copy_rank[rank][CP_RING_RB] += uint64_t(rr) * uint64_t(kLayers) * 528u;
        std::memcpy(sl.comp.data(), snap.comp.data(), 24576);
        if (rank == 0) st.comp_bytes += 24576;
        st.copy_rank[rank][CP_COMP_RB] += 24576u;
        st.copy_rank[rank][CP_COMP_RB] += uint64_t(valid) * 12288u;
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
    st.step_start_ns = wall0;
    gate.reset_step();
    const uint64_t gr0 = gate.rounds, gb0 = gate.bytes;
    const unsigned gt0 = gate.timeouts;
    const unsigned it0 = inner.rounds, im0 = inner.mismatches;
    const uint64_t ib0 = inner.bytes;

    for (int r = 0; r < 3; ++r) relink(r);
    hm_step_batch_t batch{};
    batch.abi_version = HM_ENGINE_ABI_VERSION;
    batch.world_size = HM_ENGINE_WORLD_SIZE;
    batch.step_id = in.propose_step;
    batch.kv_generation = kv_generation;
    batch.n_slots = 0;
    for (unsigned si = 0; si < cfg.S; ++si) {
        if (!(in.active_mask & (1u << si))) continue;
        unsigned bi = batch.n_slots++;
        auto &slot = batch.slots[bi];
        slot = hm_step_slot_t{};
        slot.seq_id = si + 1;
        slot.pos = eng[0].slots[si].seq.processed;
        slot.token_offset = uint16_t(bi);
        auto &h0 = eng[0].slots[si].seq.history;
        batch.inline_tokens[bi] = h0.end ? h0.at(h0.end - 1u) : eng[0].slots[si].anchor;
        if (int(si) == in.cancel_slot) {
            slot.token_count = 0;
            slot.kind = 3;
            slot.flags = 0;
        } else {
            slot.token_count = 1;
            slot.kind = 0;
            slot.flags = 1;
        }
    }
    batch.n_inline_tokens = batch.n_slots;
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
        rw.gate = &gate;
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
        w.rw[r].gate_submitted = false;
        w.rw[r].gate_fail_status = HM_ENGINE_OK;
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
        unsigned nreq = 0;
        for (unsigned si = 0; si < cfg.S; ++si) {
            if (!(in.active_mask & (1u << si))) continue;
            unsigned bi = nreq++;
            req[bi].seq = fx.slot_seq[si];
            req[bi].anchor = batch.inline_tokens[bi];
        }
        if (in.swap_rank2 && r == 2 && nreq >= 2) std::swap(req[0], req[1]);
        double t0 = now_ns();
        hm_engine_status_t status = HM_ENGINE_OK;
        if (!in.no_propose) status = propose_batch(fx, {req, nreq}, nreq, in.propose_step);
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
        st.copy_rank[0][CP_PLAN] += uint64_t(words.size()) * 4u;
        st.plan_wire_bytes = words.size() * 4u * 2u;
        st.plan_rows = owner_plan.rows.size();
        st.plan_slots = uint32_t(owner_plan.slots.size());
        st.plan_spec_verify = owner_plan.spec_verify;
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
        if (in.missing_rank && r == in.missing_id) { st.status[r] = 99; return; }
        auto &plan_r = w.plans[r];
        plan_r = StepPlan{};
        double t0 = now_ns();
        plan_parse_words(words, plan_r);
        st.per_ns[r][ST_PLAN_WIRE] += now_ns() - t0;
        st.copy_rank[r][CP_PARSE] += uint64_t(words.size()) * 4u;

        hm_engine_status_t status = HM_ENGINE_OK;
        if (cfg.suffix_limit > 0) {
            if (!plan_ok(plan_r)) {
                status = HM_ENGINE_E_PROTOCOL;
            } else if (plan_r.spec_verify) {
                auto sum_mock = [&] {
                    double z = 0;
                    for (int q = ST_PROJ; q <= ST_INNER; ++q) z += st.per_ns[r][q];
                    return z;
                };
                double sm0 = sum_mock();
                double tr0 = now_ns();
                status = resolve_drafts(fx, plan_r, run_fixture_drafts);
                double overhead = (now_ns() - tr0) - (sum_mock() - sm0);
                if (overhead > 0) st.per_ns[r][ST_RESOLVE] += overhead;
            }
            if (fx.gate && !rw.gate_submitted) {
                double gt = now_ns();
                auto gr = fx.gate->decide(uint32_t(r), true, unsigned(status), {});
                st.per_ns[r][ST_GATE] += now_ns() - gt;
                rw.gate_submitted = true;
                if (!gr.pass) status = hm_engine_status_t(gr.status);
            }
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
            if (plan_r.slots[sp].kind == 3) {
                unsigned si = plan_r.slots[sp].seq_id - 1u;
                if (si >= cfg.S) { st_err = HM_ENGINE_E_PROTOCOL; break; }
                unsigned rel = cancel_slot_state(eng[r], int(si));
                if (r == 0) st.cancel_pages_released += rel;
                fx.slot_seq[si] = nullptr;
                st.emitted[r].push_back({});
                continue;
            }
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

    st.gate_rounds = unsigned(gate.rounds - gr0);
    st.gate_bytes = size_t(gate.bytes - gb0);
    st.gate_timeouts = gate.timeouts - gt0;
    st.inner_rounds = inner.rounds - it0;
    st.inner_mismatch = inner.mismatches - im0;
    st.inner_bytes = size_t(inner.bytes - ib0);
    if (wall_out) *wall_out = now_ns() - wall0;
    return true;
}

} // namespace d225

hm_engine_status_t dspine2_draft_batch(Fixture &e, const Dspine2Batch &batch, bool greedy,
                                       uint64_t step, uint32_t active, Dspine2DraftBudget *budget) {
    return d225::dspine2_mock(e, batch, greedy, step, active, budget);
}

} // namespace hmrt
