// D305: causal cost of one miss in the matched 3-rank caller.
// Uses D268 caller.hpp (+ active_mask stop/carry/arrival seam patch).
#include "caller.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <vector>

using namespace hmrt;
using namespace hmrt::d225;

static int g_checks = 0, g_fails = 0;
static uint64_t g_digest = 1469598103934665603ULL;
static void dig_bytes(const void *p, size_t n) {
    const uint8_t *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) {
        g_digest ^= b[i];
        g_digest *= 1099511628211ULL;
    }
}
static void dig_u64(uint64_t v) { dig_bytes(&v, 8); }
#define CHECK(c, ...)                                                                              \
    do {                                                                                           \
        ++g_checks;                                                                                \
        if (!(c)) {                                                                                \
            ++g_fails;                                                                             \
            std::printf("FAIL %d: ", __LINE__);                                                    \
            std::printf(__VA_ARGS__);                                                              \
            std::printf("\n");                                                                     \
        }                                                                                          \
    } while (0)

static double med(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// ---------------- serial/oracle equality (from D268) ----------------
static bool same_live_page(const SlotState &a, const SlotState &b, uint32_t lg, uint32_t processed) {
    auto ia = a.page_rec.find(lg);
    auto ib = b.page_rec.find(lg);
    if (ia == a.page_rec.end() && ib == b.page_rec.end()) return true;
    std::array<uint32_t, 128> la{}, lb{};
    uint64_t base = uint64_t(lg) * kWindow;
    if (ia != a.page_rec.end())
        for (uint32_t i = 0; i < 128u; ++i)
            if (base + i < processed) la[i] = ia->second[i];
    if (ib != b.page_rec.end())
        for (uint32_t i = 0; i < 128u; ++i)
            if (base + i < processed) lb[i] = ib->second[i];
    return la == lb;
}
static bool slot_state_equal(const SlotState &a, const SlotState &b) {
    if (a.ring.size() != b.ring.size()) return false;
    if (!a.ring.empty() &&
        std::memcmp(a.ring.data(), b.ring.data(), a.ring.size() * sizeof(Row528)) != 0)
        return false;
    if (a.comp != b.comp) return false;
    if (a.pages.size() != b.pages.size()) return false;
    if (std::memcmp(a.eng, b.eng, sizeof(a.eng)) != 0) return false;
    if (a.seq.processed != b.seq.processed || a.seq.emitted != b.seq.emitted ||
        a.seq.finished != b.seq.finished || a.seq.history.end != b.seq.history.end)
        return false;
    uint32_t la = a.seq.history.end ? a.seq.history.at(a.seq.history.end - 1) : 0u;
    uint32_t lb = b.seq.history.end ? b.seq.history.at(b.seq.history.end - 1) : 0u;
    if (la != lb) return false;
    if (a.pred_valid != b.pred_valid || a.pred_pos != b.pred_pos || a.pred_tok != b.pred_tok)
        return false;
    if (a.term != b.term || a.tr.count != b.tr.count || a.tr.next_index != b.tr.next_index ||
        a.tr.last_token_id != b.tr.last_token_id || a.tr.last_flags != b.tr.last_flags)
        return false;
    if (std::memcmp(a.seq.eng_hist, b.seq.eng_hist, sizeof(a.seq.eng_hist)) != 0) return false;
    for (uint32_t lg = 0; lg < a.pages.size(); ++lg)
        if ((a.pages[lg] != UINT32_MAX) != (b.pages[lg] != UINT32_MAX)) return false;
    std::set<uint32_t> keys;
    for (const auto &kv : a.page_rec) keys.insert(kv.first);
    for (const auto &kv : b.page_rec) keys.insert(kv.first);
    for (uint32_t lg : keys)
        if (!same_live_page(a, b, lg, a.seq.processed)) return false;
    return a.stream == b.stream;
}

// ---------------- scenario definitions ----------------
enum MissKind { MK_NONE, MK_FIRST, MK_LASTDRAFT, MK_FINALSTEP, MK_STAGGER };
struct ScnDef {
    std::string cond;
    unsigned S = 1, N = 9;
    int sel = 0;      // 0=y21, 1=y20
    int mode = 0;     // 0=greedy, 1=filtered sparse lossless
    bool ordinary = false, no_propose = false;
    std::vector<unsigned> target, arrival;
    MissKind mk = MK_NONE;
    int miss_slot = 0;
    unsigned clean_steps = 0;
};
struct StepSig {
    std::vector<unsigned> ids, counts;
    unsigned rows = 0, spec = 0;
    bool operator==(const StepSig &o) const {
        return ids == o.ids && counts == o.counts && rows == o.rows && spec == o.spec;
    }
};
struct RepRun {
    unsigned steps = 0;
    double wall_ns = 0, post_finish_wall_ns = 0, final_step_wall_ns = 0;
    std::vector<double> own_ns, wait_ns, first_ns;
    std::vector<unsigned> finish_step;
    std::vector<std::vector<uint32_t>> streams;
    unsigned tokens = 0, callbacks = 0, rb_rows = 0, rb_slots = 0, ring_rows = 0, comp_rep = 0;
    unsigned verify_calls = 0, draw_events = 0, pages_rel = 0;
    unsigned plan_changes_total = 0, post_finish_steps = 0, plan_after_finish = 0,
             order_after_finish = 0;
    unsigned gate_rounds = 0, gate_timeouts = 0;
    uint64_t packet = 0, trim = 0, plan_wire = 0, gate = 0, inner = 0, journal = 0, ring = 0,
             comp = 0;
    std::array<uint64_t, CP_COUNT> copies{};
    std::array<double, ST_COUNT> stage{};
    uint64_t det = 1469598103934665603ULL;
};

static void rdig(RepRun &r, const void *p, size_t n) {
    const uint8_t *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) {
        r.det ^= b[i];
        r.det *= 1099511628211ULL;
    }
}
static void rdig64(RepRun &r, uint64_t v) { rdig(r, &v, 8); }

static unsigned expected_count(unsigned active, unsigned remaining, bool spec, bool no_prop) {
    if (!spec || no_prop) return remaining ? 1u : 0u;
    if (!remaining) return 0u;
    unsigned kcap = active <= 1 ? 8u : 2u;
    unsigned k = std::min(remaining - 1u, kcap);
    return std::min(remaining, k + 1u);
}

static ScenarioCfg mk_cfg(const ScnDef &d) {
    ScenarioCfg c;
    c.S = d.S;
    c.K = 0;
    c.mode = d.mode;
    c.spec_enabled = !d.ordinary;
    c.selector = d.sel;
    c.temp = 0.7f;
    c.top_p = d.mode == 1 ? 0.95f : 1.f;
    c.top_k = 0;
    c.suffix_limit = 128;
    c.suffix_min = 4;
    c.dspine2_k = 8;
    c.adaptive = true;
    c.multi_k = 2;
    c.max_active = 8;
    c.min_cum_prob = 0.30f;
    c.ema.assign(d.S, 3.f);
    c.max_tokens.resize(d.S);
    for (unsigned si = 0; si < d.S; ++si) c.max_tokens[si] = d.target[si] + 1u; // e0=1
    c.start_pos.assign(d.S, 409600u);
    c.seeds.resize(d.S);
    for (unsigned si = 0; si < d.S; ++si) c.seeds[si] = 0x1234ULL + uint64_t(si) * 977u;
    c.full_history = true;
    c.eos_id = 1;
    c.eos_m = -1;
    return c;
}

static std::string label_of(const ScnDef &d) {
    return d.cond + "/S" + std::to_string(d.S) + "/N" + std::to_string(d.N) + "/" +
           (d.mode ? "filt" : "greedy") + "/" + (d.sel == 0 ? "Y21" : "Y20");
}

static RepRun run_once(const ScnDef &d, const ScenarioCfg &cfg, bool full) {
    RepRun out;
    out.streams.assign(d.S, {});
    out.finish_step.assign(d.S, UINT32_MAX);
    out.own_ns.assign(d.S, 0.0);
    out.wait_ns.assign(d.S, 0.0);
    out.first_ns.assign(d.S, -1.0);
    Replay rp;
    rp.init(cfg);
    rp.gate.enabled = true;
    SerialModel ser;
    if (full) ser.init(cfg);
    const std::string lbl = label_of(d);
    if (full)
        for (unsigned si = 0; si < d.S; ++si) {
            CHECK(slot_state_equal(rp.eng[0].slots[si], ser.eng.slots[si]) &&
                      slot_state_equal(rp.eng[0].slots[si], rp.eng[1].slots[si]) &&
                      slot_state_equal(rp.eng[0].slots[si], rp.eng[2].slots[si]),
                  "%s initial state mismatch slot %u", lbl.c_str(), si);
        }
    std::vector<bool> missed(d.S, false);
    std::vector<StepSig> sigs;
    std::vector<double> step_walls;
    double cum_ns = 0;
    const unsigned max_steps = 200;
    unsigned forced_total = 0;
    for (unsigned step = 0; step < max_steps; ++step) {
        uint32_t mask = 0;
        std::vector<unsigned> active_ids;
        unsigned active_n = 0;
        for (unsigned si = 0; si < d.S; ++si) {
            bool arrived = step >= d.arrival[si];
            bool done = out.streams[si].size() >= d.target[si];
            if (arrived && !done) {
                mask |= (1u << si);
                active_ids.push_back(si);
                ++active_n;
            }
        }
        if (!mask) break;
        StepInput in;
        in.miss_rel.assign(d.S, -1);
        in.active_mask = mask;
        in.no_propose = d.no_propose;
        in.propose_step = step + 1;
        in.plan_step = step + 2;
        auto set_miss = [&](unsigned si, int idx) {
            if (!(mask & (1u << si))) return;
            if (idx < 0) return;
            in.miss_rel[si] = idx;
            missed[si] = true;
            ++forced_total;
        };
        if (d.mk == MK_FIRST) {
            if (step == 0) set_miss(unsigned(d.miss_slot), 0);
        } else if (d.mk == MK_LASTDRAFT) {
            if (step == 0) {
                unsigned c = expected_count(active_n, d.target[0], cfg.spec_enabled, false);
                set_miss(0, int(c) - 2); // deepest draft row
            }
        } else if (d.mk == MK_FINALSTEP) {
            if (step + 1 == d.clean_steps) set_miss(0, 0);
        } else if (d.mk == MK_STAGGER) {
            for (unsigned si = 0; si < d.S; ++si) {
                if (!(mask & (1u << si)) || missed[si]) continue;
                if (step == (si % d.clean_steps)) set_miss(si, int(si % 2u));
            }
        }
        StepStats st{};
        double wall = 0;
        rp.step(in, st, &wall);

        // --- per-step gate / rank agreement ---
        CHECK(st.status[0] == 0 && st.status[1] == 0 && st.status[2] == 0,
              "%s step %u status %u/%u/%u", lbl.c_str(), step, st.status[0], st.status[1],
              st.status[2]);
        CHECK(st.gate_timeouts == 0, "%s step %u gate timeout", lbl.c_str(), step);
        CHECK(st.gate_rounds >= 1, "%s step %u gate_rounds=%u", lbl.c_str(), step,
              st.gate_rounds);
        CHECK(st.gate_bytes > 0, "%s step %u gate_bytes=0", lbl.c_str(), step);
        CHECK(st.inner_mismatch == 0, "%s step %u inner mismatch %u", lbl.c_str(), step,
              st.inner_mismatch);
        CHECK(st.events[0] == st.events[1] && st.events[1] == st.events[2],
              "%s step %u events rank diverge", lbl.c_str(), step);
        CHECK(st.terms[0] == st.terms[1] && st.terms[1] == st.terms[2],
              "%s step %u terms rank diverge", lbl.c_str(), step);
        CHECK(st.draws[0] == st.draws[1] && st.draws[1] == st.draws[2],
              "%s step %u draw order rank diverge", lbl.c_str(), step);
        CHECK(st.emitted[0] == st.emitted[1] && st.emitted[1] == st.emitted[2],
              "%s step %u emitted rank diverge", lbl.c_str(), step);
        CHECK(st.plan_wire_bytes > 0, "%s step %u plan wire zero", lbl.c_str(), step);
        if (full)
            for (unsigned si = 0; si < d.S; ++si)
                CHECK(slot_state_equal(rp.eng[0].slots[si], rp.eng[1].slots[si]) &&
                          slot_state_equal(rp.eng[0].slots[si], rp.eng[2].slots[si]),
                      "%s step %u slot %u rank state diverge", lbl.c_str(), step, si);

        // --- plan shape/order ---
        StepSig sg;
        sg.ids = active_ids;
        sg.rows = st.plan_rows;
        sg.spec = st.plan_spec_verify;
        CHECK(st.plan_slots == active_n, "%s step %u plan_slots=%u active=%u", lbl.c_str(), step,
              st.plan_slots, active_n);
        CHECK(st.plan_counts.size() == active_n, "%s step %u plan_counts=%zu active=%u",
              lbl.c_str(), step, st.plan_counts.size(), active_n);
        unsigned sum_counts = 0;
        for (unsigned p = 0; p < st.plan_counts.size(); ++p) {
            unsigned si = p < active_ids.size() ? active_ids[p] : 0;
            unsigned rem = d.target[si] - unsigned(out.streams[si].size());
            unsigned cnt = st.plan_counts[p];
            unsigned exp = expected_count(active_n, rem, cfg.spec_enabled, d.no_propose);
            CHECK(cnt == exp, "%s step %u slot %u count=%u want=%u active=%u rem=%u", lbl.c_str(),
                  step, si, cnt, exp, active_n, rem);
            sg.counts.push_back(cnt);
            sum_counts += cnt;
        }
        CHECK(st.plan_rows == sum_counts, "%s step %u plan_rows=%u sum=%u", lbl.c_str(), step,
              st.plan_rows, sum_counts);
        CHECK(st.plan_spec_verify == (sg.counts.end() !=
                                      std::find_if(sg.counts.begin(), sg.counts.end(),
                                                   [](unsigned c) { return c > 1u; })) ,
              "%s step %u spec_verify=%u", lbl.c_str(), step, st.plan_spec_verify);
        CHECK(st.gate_rounds == 1u, "%s step %u gate_rounds=%u spec=%u", lbl.c_str(), step,
              st.gate_rounds, st.plan_spec_verify);

        // --- events / emitted ordinal / token law ---
        std::vector<std::vector<uint32_t>> em(d.S);
        std::vector<double> last_ev_off(d.S, -1.0), first_ev_off(d.S, -1.0);
        std::vector<HexEvent> flat_ev;
        for (size_t ei = 0; ei < st.events[0].size(); ++ei) {
            const HexEvent &ev = st.events[0][ei];
            unsigned si = ev.seq_id - 1u;
            CHECK(si < d.S, "%s step %u bad seq_id %u", lbl.c_str(), step, ev.seq_id);
            if (si >= d.S) continue;
            CHECK(mask & (1u << si), "%s step %u event for inactive slot %u", lbl.c_str(), step, si);
            CHECK(ev.slot_index == si, "%s step %u slot_index=%u seq_id=%u", lbl.c_str(), step,
                  ev.slot_index, ev.seq_id);
            uint32_t m = uint32_t(out.streams[si].size() + em[si].size());
            uint32_t exp_idx = 1u + m; // e0=1 full history
            CHECK(ev.index == exp_idx, "%s step %u slot %u ordinal=%llu want=%u", lbl.c_str(),
                  step, si, (unsigned long long)ev.index, exp_idx);
            uint32_t tok = true_token(si + 1u, exp_idx, -1, cfg.eos_id);
            CHECK(ev.token_id == tok, "%s step %u slot %u token=%u want=%u", lbl.c_str(), step, si,
                  ev.token_id, tok);
            CHECK(ev.flags == 0u, "%s step %u slot %u flags=%u", lbl.c_str(), step, si, ev.flags);
            em[si].push_back(ev.token_id);
            flat_ev.push_back(ev);
            double off = ei < st.event_ns[0].size() ? st.event_ns[0][ei] : 0.0;
            if (first_ev_off[si] < 0) first_ev_off[si] = off;
            last_ev_off[si] = off;
        }
        // flattened st.emitted must match events in active plan order
        size_t flat_pos = 0;
        for (unsigned p = 0; p < active_ids.size(); ++p) {
            unsigned si = active_ids[p];
            if (p >= st.emitted[0].size()) continue;
            for (uint32_t t : st.emitted[0][p]) {
                CHECK(flat_pos < flat_ev.size() && flat_ev[flat_pos].seq_id == si + 1u &&
                          flat_ev[flat_pos].token_id == t,
                      "%s step %u emitted/events mismatch slot %u", lbl.c_str(), step, si);
                ++flat_pos;
            }
        }
        CHECK(flat_pos == flat_ev.size(), "%s step %u emitted count != events", lbl.c_str(), step);

        // --- expected emit, rollback accounting, serial state/carry ---
        unsigned exp_rb_rows = 0, exp_rb_slots = 0, exp_verify = 0;
        for (unsigned p = 0; p < active_ids.size(); ++p) {
            unsigned si = active_ids[p];
            unsigned cnt = p < st.plan_counts.size() ? st.plan_counts[p] : 0;
            unsigned rem = d.target[si] - unsigned(out.streams[si].size());
            unsigned exp_emit = cnt;
            int mj = in.miss_rel[si];
            if (mj >= 0 && unsigned(mj) < cnt - 1u) exp_emit = unsigned(mj) + 1u;
            exp_emit = std::min(exp_emit, rem);
            CHECK(em[si].size() == exp_emit, "%s step %u slot %u emitted=%zu want=%u cnt=%u mj=%d",
                  lbl.c_str(), step, si, em[si].size(), exp_emit, cnt, mj);
            if (exp_emit < cnt) {
                exp_rb_rows += cnt - exp_emit;
                ++exp_rb_slots;
            }
            if (cnt > 1) exp_verify += exp_emit;
            (void)rem;
        }
        CHECK(st.rollback_rows == exp_rb_rows, "%s step %u rollback_rows=%u want=%u", lbl.c_str(),
              step, st.rollback_rows, exp_rb_rows);
        CHECK(st.rollback_slots == exp_rb_slots, "%s step %u rollback_slots=%u want=%u",
              lbl.c_str(), step, st.rollback_slots, exp_rb_slots);
        CHECK(st.ring_restore_rows == exp_rb_rows, "%s step %u ring_restore=%u want=%u",
              lbl.c_str(), step, st.ring_restore_rows, exp_rb_rows);
        CHECK(st.comp_replays == exp_rb_slots, "%s step %u comp_replays=%u want=%u", lbl.c_str(),
              step, st.comp_replays, exp_rb_slots);
        if (d.mode == 1)
            CHECK(st.verify_one_row_calls == exp_verify,
                  "%s step %u filtered verify calls=%u want=%u", lbl.c_str(), step,
                  st.verify_one_row_calls, exp_verify);
        else
            CHECK(st.verify_one_row_calls == 0, "%s step %u greedy verify calls=%u", lbl.c_str(),
                  step, st.verify_one_row_calls);
        if (d.mode == 0)
            CHECK(st.draws[0].empty(), "%s step %u greedy draws", lbl.c_str(), step);
        else
            CHECK(st.draws[0].size() == flat_ev.size(),
                  "%s step %u filtered draws=%zu want=%zu", lbl.c_str(), step, st.draws[0].size(),
                  flat_ev.size());
        if (st.draws[0].size() > 1) {
            bool canon = true;
            for (size_t di = 1; di < st.draws[0].size(); ++di) {
                const auto &a = st.draws[0][di - 1];
                const auto &b = st.draws[0][di];
                if (b.slot_index < a.slot_index) canon = false;
                if (b.slot_index == a.slot_index && b.r <= a.r) canon = false;
            }
            CHECK(canon, "%s step %u draw canonical order", lbl.c_str(), step);
        }
        for (unsigned si = 0; si < d.S; ++si) {
            if (!(mask & (1u << si))) continue;
            if (full) {
                for (uint32_t t : em[si]) ser.emit_one(int(si), t);
                CHECK(slot_state_equal(rp.eng[0].slots[si], ser.eng.slots[si]),
                      "%s step %u slot %u state != serial after emit", lbl.c_str(), step, si);
            }
            if (!em[si].empty() && out.first_ns[si] < 0)
                out.first_ns[si] = cum_ns + first_ev_off[si];
            for (uint32_t t : em[si]) out.streams[si].push_back(t);
            if (out.streams[si].size() == d.target[si] && out.finish_step[si] == UINT32_MAX) {
                out.finish_step[si] = step;
                out.own_ns[si] = cum_ns + (last_ev_off[si] >= 0 ? last_ev_off[si] : 0.0);
            }
        }
        // inactive slots must still match serial (carry)
        if (full)
            for (unsigned si = 0; si < d.S; ++si)
                if (!(mask & (1u << si)))
                    CHECK(slot_state_equal(rp.eng[0].slots[si], ser.eng.slots[si]),
                          "%s step %u inactive slot %u != serial", lbl.c_str(), step, si);

        // --- accumulate deterministic + cost counters ---
        rdig64(out, step);
        for (unsigned si : active_ids) rdig64(out, si);
        for (unsigned c : sg.counts) rdig64(out, c);
        rdig64(out, st.plan_rows);
        rdig64(out, st.plan_spec_verify);
        for (const auto &ev : flat_ev) {
            rdig64(out, ev.seq_id);
            rdig64(out, ev.index);
            rdig64(out, ev.token_id);
            rdig64(out, ev.flags);
        }
        ++out.steps;
        out.tokens += unsigned(flat_ev.size());
        out.callbacks += st.callbacks;
        out.rb_rows += st.rollback_rows;
        out.rb_slots += st.rollback_slots;
        out.ring_rows += st.ring_restore_rows;
        out.comp_rep += st.comp_replays;
        out.verify_calls += st.verify_one_row_calls;
        out.draw_events += unsigned(st.draws[0].size());
        out.pages_rel += st.pages_released;
        out.gate_rounds += st.gate_rounds;
        out.gate_timeouts += st.gate_timeouts;
        out.packet += st.packet[0] * 3u;
        out.trim += st.trim[0] * 3u;
        out.plan_wire += st.plan_wire_bytes;
        out.gate += st.gate_bytes;
        out.inner += st.inner_bytes;
        out.journal += st.journal_bytes;
        out.ring += st.ring_bytes;
        out.comp += st.comp_bytes;
        for (int k = 0; k < CP_COUNT; ++k)
            out.copies[k] += st.copy_rank[0][k] + st.copy_rank[1][k] + st.copy_rank[2][k];
        for (int q = 0; q < ST_COUNT; ++q) out.stage[q] += st.per_ns[0][q];
        if (!sigs.empty() && !(sg == sigs.back())) ++out.plan_changes_total;
        sigs.push_back(std::move(sg));
        step_walls.push_back(wall);
        out.wall_ns += wall;
        cum_ns += wall;
    }
    for (unsigned si = 0; si < d.S; ++si) {
        CHECK(out.streams[si].size() == d.target[si], "%s slot %u final tokens %zu want %u",
              lbl.c_str(), si, out.streams[si].size(), d.target[si]);
        CHECK(out.finish_step[si] != UINT32_MAX, "%s slot %u never finished", lbl.c_str(), si);
        CHECK(out.own_ns[si] > 0 && out.own_ns[si] <= out.wall_ns + 1e5,
              "%s slot %u own_ns=%.0f wall=%.0f", lbl.c_str(), si, out.own_ns[si], out.wall_ns);
        CHECK(out.first_ns[si] > 0 && out.first_ns[si] <= out.own_ns[si],
              "%s slot %u first_ns", lbl.c_str(), si);
        out.wait_ns[si] = out.wall_ns - out.own_ns[si];
        CHECK(out.wait_ns[si] >= -1.0, "%s slot %u negative wait", lbl.c_str(), si);
        if (out.wait_ns[si] < 0) out.wait_ns[si] = 0;
        // final full-history/state equality vs serial
        if (full) {
            SlotState ser_s = ser.eng.slots[si];
            CHECK(slot_state_equal(rp.eng[0].slots[si], ser_s), "%s slot %u final state",
                  lbl.c_str(), si);
            CHECK(rp.eng[0].slots[si].seq.history.tokens == ser_s.seq.history.tokens &&
                      rp.eng[0].slots[si].seq.history.latest == ser_s.seq.history.latest &&
                      rp.eng[0].slots[si].seq.history.previous == ser_s.seq.history.previous,
                  "%s slot %u final history vector", lbl.c_str(), si);
        }
        for (uint32_t t : out.streams[si]) rdig64(out, t);
    }
    // forced miss count / rollback consistency
    if (d.mk == MK_NONE)
        CHECK(forced_total == 0, "%s unexpected miss %u", lbl.c_str(), forced_total);
    else if (d.mk == MK_STAGGER)
        CHECK(forced_total == d.S, "%s stagger misses=%u want=%u", lbl.c_str(), forced_total, d.S);
    else
        CHECK(forced_total == 1, "%s miss count=%u want=1", lbl.c_str(), forced_total);
    CHECK(out.rb_rows > 0 || d.mk == MK_NONE, "%s forced miss produced no rollback", lbl.c_str());
    // plan/order changes strictly after first stream finishes
    unsigned first_finish = UINT32_MAX;
    for (unsigned si = 0; si < d.S; ++si) first_finish = std::min(first_finish, out.finish_step[si]);
    for (unsigned t = first_finish + 1; t < sigs.size(); ++t) {
        ++out.post_finish_steps;
        if (!(sigs[t] == sigs[t - 1])) ++out.plan_after_finish;
        if (sigs[t].ids != sigs[t - 1].ids) ++out.order_after_finish;
    }
    for (unsigned t = first_finish + 1; t < step_walls.size(); ++t)
        out.post_finish_wall_ns += step_walls[t];
    out.final_step_wall_ns = step_walls.empty() ? 0.0 : step_walls.back();
    CHECK(out.tokens == out.callbacks, "%s tokens=%u callbacks=%u", lbl.c_str(), out.tokens,
          out.callbacks);
    rdig64(out, out.steps);
    rdig64(out, out.tokens);
    return out;
}

// ---------------- aggregation + printing ----------------
struct Agg {
    unsigned reps = 0;
    double wall_med = 0, wall_min = 0, wall_max = 0, step_med = 0;
    double first_max_us = 0, own_max_us = 0, own_sum_us = 0, wait_max_us = 0;
    double post_wall_med_us = 0, final_step_med_us = 0, post_wall_min_us = 0, post_wall_max_us = 0;
    std::array<double, ST_COUNT> stage_us{};
    uint64_t det = 0;
    RepRun r; // deterministic fields + med timings per stream
    std::vector<double> own_ns, wait_ns, first_ns;
};
static std::map<std::string, Agg> g_agg;
static std::string key_of(const ScnDef &d) {
    return d.cond + "|" + std::to_string(d.S) + "|" + std::to_string(d.N) + "|" +
           std::to_string(d.sel) + "|" + std::to_string(d.mode);
}

static void print_scen(const ScnDef &d, const Agg &a) {
    const char *mode = d.mode ? "filt" : "greedy";
    std::printf("SCEN\t%s\t%u\t%u\t%d\t%s", d.cond.c_str(), d.S, d.N, d.sel, mode);
    std::printf("\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%u", a.r.steps, a.r.tokens,
                a.r.callbacks, a.r.rb_rows, a.r.rb_slots, a.r.verify_calls, a.r.draw_events,
                a.r.plan_changes_total, a.r.post_finish_steps, a.r.plan_after_finish,
                a.r.order_after_finish, a.r.gate_rounds, a.r.gate_timeouts);
    std::printf("\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu",
                (unsigned long long)a.r.gate, (unsigned long long)a.r.packet,
                (unsigned long long)a.r.trim, (unsigned long long)a.r.plan_wire,
                (unsigned long long)a.r.inner, (unsigned long long)a.r.journal,
                (unsigned long long)a.r.ring, (unsigned long long)a.r.comp,
                (unsigned long long)a.r.copies[CP_MERGE_OUT]);
    std::printf("\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f",
                a.wall_med, a.wall_min, a.wall_max, a.step_med, a.first_max_us, a.own_max_us,
                a.own_sum_us, a.wait_max_us, a.post_wall_med_us, a.final_step_med_us);
    std::printf("\t");
    for (int q = 0; q < ST_COUNT; ++q) std::printf("%s%.1f", q ? "," : "", a.stage_us[q]);
    std::printf("\n");
    for (unsigned si = 0; si < d.S; ++si) {
        std::printf("STREAM\t%s\t%u\t%u\t%d\t%s\t%u\t%u\t%u\t%u\t%.1f\t%.1f\t%.1f\n",
                    d.cond.c_str(), d.S, d.N, d.sel, mode, si, d.target[si], d.arrival[si],
                    a.r.finish_step[si], a.own_ns[si] * 1e-3, a.first_ns[si] * 1e-3,
                    a.wait_ns[si] * 1e-3);
    }
}

static void push_scn(std::vector<ScnDef> &v, const std::string &cond, unsigned S, unsigned N,
                     int sel, int mode, bool ordinary = false, bool no_prop = false,
                     MissKind mk = MK_NONE, int miss_slot = 0,
                     std::vector<unsigned> targets_override = {},
                     std::vector<unsigned> arrival_override = {}) {
    ScnDef d;
    d.cond = cond;
    d.S = S;
    d.N = N;
    d.sel = sel;
    d.mode = mode;
    d.ordinary = ordinary;
    d.no_propose = no_prop;
    d.mk = mk;
    d.miss_slot = miss_slot;
    if (targets_override.empty())
        d.target.assign(S, N);
    else
        d.target = targets_override;
    if (arrival_override.empty())
        d.arrival.assign(S, 0);
    else
        d.arrival = arrival_override;
    d.clean_steps = (S == 1 ? N / 9u : N / 3u);
    v.push_back(d);
}

// deterministic stream/event checker mutation control: prove check sees ordinal/token/law gap
static bool valid_stream_sig(const std::vector<uint32_t> &s, unsigned seq_id) {
    if (s.empty()) return false;
    for (size_t i = 0; i < s.size(); ++i)
        if (s[i] != true_token(seq_id, uint32_t(1 + i), -1, 1)) return false;
    return true;
}

int main() {
    std::vector<ScnDef> scns;
    const char *eq_conds[] = {"clean",      "first_rej",    "last_draft_rej",
                              "final_step_rej", "stagger",  "arrival",
                              "arrival_miss", "no_propose", "ordinary"};
    for (int mode : {0, 1}) {
        for (int sel : {0, 1}) {
            for (unsigned S : {1u, 3u, 8u}) {
                for (unsigned N : {9u, 27u, 81u}) {
                    if (mode == 1) {
                        bool want = false;
                        if (N == 9) want = true;
                        if (N == 27 && S == 3) want = true;
                        if (N == 81 && S == 3) want = true;
                        if (!want) continue;
                    }
                    auto is_filt_cond = [&](const std::string &c) {
                        return c == "clean" || c == "first_rej" || c == "last_draft_rej" ||
                               c == "final_step_rej" || c == "stagger";
                    };
                    for (const char *c : eq_conds) {
                        std::string cs(c);
                        if (mode == 1 && !is_filt_cond(cs)) continue;
                        if (N == 81 && mode == 1 && cs != "clean" && cs != "first_rej") continue;
                        if (mode == 0 && sel == 1 &&
                            (cs == "arrival" || cs == "arrival_miss" || cs == "final_step_rej"))
                            continue;
                        std::vector<unsigned> arr;
                        if (cs == "arrival" || cs == "arrival_miss") {
                            arr.resize(S);
                            for (unsigned si = 0; si < S; ++si) arr[si] = si;
                        }
                        bool ord = cs == "ordinary";
                        bool nop = cs == "no_propose";
                        MissKind mk = MK_NONE;
                        if (cs == "first_rej" || cs == "arrival_miss") mk = MK_FIRST;
                        else if (cs == "last_draft_rej") mk = MK_LASTDRAFT;
                        else if (cs == "final_step_rej") mk = MK_FINALSTEP;
                        else if (cs == "stagger") mk = MK_STAGGER;
                        ScnDef d;
                        d.cond = cs;
                        d.S = S;
                        d.N = N;
                        d.sel = sel;
                        d.mode = mode;
                        d.ordinary = ord;
                        d.no_propose = nop;
                        d.mk = mk;
                        d.miss_slot = 0;
                        d.target.assign(S, N);
                        d.arrival = arr.empty() ? std::vector<unsigned>(S, 0) : arr;
                        d.clean_steps = (S == 1 ? N / 9u : N / 3u);
                        scns.push_back(d);
                    }
                    if (S >= 3 && mode == 0 && sel == 0 && N == 81) {
                        std::vector<unsigned> tg(S);
                        if (S == 3) tg = {9u, 27u, 81u};
                        else tg = {9u, 27u, 81u, 9u, 27u, 81u, 9u, 27u};
                        std::vector<unsigned> zero(S, 0);
                        push_scn(scns, "unequal_clean", S, N, sel, mode, false, false, MK_NONE, 0,
                                 tg, zero);
                        unsigned short_slot = 0, long_slot = 0;
                        for (unsigned si = 1; si < S; ++si) {
                            if (tg[si] < tg[short_slot]) short_slot = si;
                            if (tg[si] > tg[long_slot]) long_slot = si;
                        }
                        push_scn(scns, "unequal_miss_short", S, N, sel, mode, false, false,
                                 MK_FIRST, int(short_slot), tg, zero);
                        push_scn(scns, "unequal_miss_long", S, N, sel, mode, false, false,
                                 MK_FIRST, int(long_slot), tg, zero);
                    }
                }
            }
        }
    }

    const int REPS = 5;
    std::printf("# D305 matched-caller miss compensation (L3 host only; greedy/filtered)\n");
    std::printf("# SCEN cols: cond S N sel mode steps tokens callbacks rb_rows rb_slots verify_calls "
                "draw_events plan_chg post_finish_steps plan_after_finish order_after_finish "
                "gate_rounds gate_timeouts gate_bytes packet3 trim3 plan_wire inner journal ring comp "
                "merge_out_bytes wall_med_us wall_min_us wall_max_us step_med_us first_max_us own_max_us own_sum_us "
                "wait_max_us post_finish_wall_med_us final_step_med_us stage_csv\n");
    std::printf("# STREAM cols: cond S N sel mode si target arrival finish_step own_us first_us "
                "wait_us\n");
    for (const auto &d : scns) {
        ScenarioCfg cfg = mk_cfg(d);
        std::vector<RepRun> runs;
        for (int rep = 0; rep < REPS; ++rep) {
            RepRun r = run_once(d, cfg, rep == 0);
            if (rep > 0)
                CHECK(r.det == runs[0].det, "%s det digest changed rep %d", label_of(d).c_str(),
                      rep);
            runs.push_back(std::move(r));
        }
        if (g_fails) {
            std::printf("STOP failures after %s\n", label_of(d).c_str());
            break;
        }
        Agg a;
        a.reps = REPS;
        a.r = runs[0];
        a.det = runs[0].det;
        std::vector<double> walls, steps_us;
        for (auto &r : runs) {
            walls.push_back(r.wall_ns * 1e-3);
            steps_us.push_back(r.wall_ns * 1e-3 / std::max(1u, r.steps));
        }
        a.wall_med = med(walls);
        a.wall_min = *std::min_element(walls.begin(), walls.end());
        a.wall_max = *std::max_element(walls.begin(), walls.end());
        a.step_med = med(steps_us);
        a.own_ns.assign(d.S, 0);
        a.wait_ns.assign(d.S, 0);
        a.first_ns.assign(d.S, 0);
        for (unsigned si = 0; si < d.S; ++si) {
            std::vector<double> o, w, f;
            for (auto &r : runs) {
                o.push_back(r.own_ns[si]);
                w.push_back(r.wait_ns[si]);
                f.push_back(r.first_ns[si]);
            }
            a.own_ns[si] = med(o);
            a.wait_ns[si] = med(w);
            a.first_ns[si] = med(f);
            a.first_max_us = std::max(a.first_max_us, a.first_ns[si] * 1e-3);
            a.own_max_us = std::max(a.own_max_us, a.own_ns[si] * 1e-3);
            a.own_sum_us += a.own_ns[si] * 1e-3;
            a.wait_max_us = std::max(a.wait_max_us, a.wait_ns[si] * 1e-3);
        }
        for (int q = 0; q < ST_COUNT; ++q) {
            std::vector<double> v;
            for (auto &r : runs) v.push_back(r.stage[q] * 1e-3);
            a.stage_us[q] = med(v);
        }
        {
            std::vector<double> pw, fw;
            for (auto &r : runs) {
                pw.push_back(r.post_finish_wall_ns * 1e-3);
                fw.push_back(r.final_step_wall_ns * 1e-3);
            }
            a.post_wall_med_us = med(pw);
            a.post_wall_min_us = *std::min_element(pw.begin(), pw.end());
            a.post_wall_max_us = *std::max_element(pw.begin(), pw.end());
            a.final_step_med_us = med(fw);
        }
        g_agg[key_of(d)] = a;
        print_scen(d, a);
    }
    for (const auto &kv : g_agg) {
        dig_bytes(kv.first.data(), kv.first.size());
        dig_u64(kv.second.det);
    }

    // ---------------- controls / cross-checks ----------------
    auto find = [&](const std::string &cond, unsigned S, unsigned N, int sel, int mode) -> const Agg * {
        auto it = g_agg.find(cond + "|" + std::to_string(S) + "|" + std::to_string(N) + "|" +
                             std::to_string(sel) + "|" + std::to_string(mode));
        return it == g_agg.end() ? nullptr : &it->second;
    };
    // Y20 == Y21 deterministic digest + plan counts/tokens/state (live merge parity)
    unsigned ycmp = 0;
    for (const auto &kv : g_agg) {
        std::string k = kv.first;
        auto p = k.rfind("|0|");
        if (p != std::string::npos) {
            std::string k1 = k;
            k1[p + 1] = '1';
            auto it = g_agg.find(k1);
            if (it != g_agg.end()) {
                ++ycmp;
                CHECK(kv.second.det == it->second.det, "Y21/Y20 det differ %s", k.c_str());
                CHECK(kv.second.r.steps == it->second.r.steps &&
                          kv.second.r.plan_changes_total == it->second.r.plan_changes_total &&
                          kv.second.r.plan_after_finish == it->second.r.plan_after_finish,
                      "Y21/Y20 shape differ %s", k.c_str());
            }
        }
    }
    // exact no-propose == ordinary (same S,N,mode): streams/steps/plan shapes/state digest
    unsigned npcmp = 0;
    for (const auto &kv : g_agg) {
        std::string k = kv.first;
        if (k.rfind("no_propose|", 0) != 0) continue;
        std::string ko = "ordinary" + k.substr(std::string("no_propose").size());
        auto it = g_agg.find(ko);
        if (it != g_agg.end()) {
            ++npcmp;
            CHECK(kv.second.det == it->second.det, "no_propose != ordinary det %s", k.c_str());
            CHECK(kv.second.r.steps == it->second.r.steps &&
                      kv.second.r.plan_changes_total == it->second.r.plan_changes_total,
                  "no_propose != ordinary shape %s", k.c_str());
        }
    }
    // mutation/negative controls for the ordinal/token/plan checkers
    {
        std::vector<uint32_t> good = {true_token(1, 1, -1, 1), true_token(1, 2, -1, 1),
                                      true_token(1, 3, -1, 1)};
        CHECK(valid_stream_sig(good, 1), "mutation control good");
        auto dup = good;
        dup[1] = dup[0];
        CHECK(!valid_stream_sig(dup, 1), "mutation control dup token missed");
        auto gap = good;
        gap.erase(gap.begin() + 1);
        CHECK(!valid_stream_sig(gap, 1), "mutation control ordinal gap missed");
        StepSig s1{{0, 1}, {3, 3}, 6, 1}, s2{{1, 2}, {3, 3}, 6, 1}, s3{{0, 1}, {3, 1}, 4, 1};
        CHECK(!(s1 == s2) && !(s1 == s3), "mutation control plan/order sig missed");
    }

    // ---------------- summary debt tables ----------------
    std::printf("MISSDEBT\tcond\tS\tN\tsel\tmode\tbase\tsteps\tbase_steps\tdsteps\twall_us\t"
                "base_wall_us\tdwall_us\tmax_own_debt_us\tmax_wait_debt_us\tpost_finish\t"
                "plan_after\trb_rows\tpost_wall_us\tbase_post_wall_us\n");
    struct Pair { const char *c, *b; };
    Pair pairs[] = {{"first_rej", "clean"},       {"last_draft_rej", "clean"},
                    {"final_step_rej", "clean"},  {"stagger", "clean"},
                    {"arrival_miss", "arrival"},  {"unequal_miss_short", "unequal_clean"},
                    {"unequal_miss_long", "unequal_clean"}, {"no_propose", "ordinary"}};
    for (const auto &pr : pairs) {
        for (int mode : {0, 1}) {
            for (int sel : {0, 1}) {
                for (unsigned S : {1u, 3u, 8u}) {
                    for (unsigned N : {9u, 27u, 81u}) {
                        const Agg *a = find(pr.c, S, N, sel, mode);
                        const Agg *b = find(pr.b, S, N, sel, mode);
                        if (!a || !b) continue;
                        unsigned max_own = 0, max_wait = 0;
                        for (unsigned si = 0; si < S; ++si) {
                            max_own = std::max(max_own, unsigned(
                                std::max(0.0, (a->own_ns[si] - b->own_ns[si]) * 1e-3)));
                            max_wait = std::max(max_wait, unsigned(
                                std::max(0.0, (a->wait_ns[si] - b->wait_ns[si]) * 1e-3)));
                        }
                        std::printf(
                            "MISSDEBT\t%s\t%u\t%u\t%d\t%s\t%s\t%u\t%u\t%d\t%.1f\t%.1f\t%.1f\t%u\t%u\t"
                            "%u\t%u\t%u\t%.1f\t%.1f\n",
                            pr.c, S, N, sel, mode ? "filt" : "greedy", pr.b, a->r.steps,
                            b->r.steps, int(a->r.steps) - int(b->r.steps), a->wall_med,
                            b->wall_med, a->wall_med - b->wall_med, max_own, max_wait,
                            a->r.post_finish_steps, a->r.plan_after_finish, a->r.rb_rows,
                            a->post_wall_med_us, b->post_wall_med_us);
                    }
                }
            }
        }
    }
    std::printf("YSEL\tS\tN\tcond\tmode\tY21_wall_us\tY20_wall_us\tdY21_save_us\td_pct\t"
                "Y21_merge_us\tY20_merge_us\tmerge_save_us\n");
    for (int mode : {0, 1}) {
        for (unsigned S : {1u, 3u, 8u}) {
            for (unsigned N : {9u, 27u, 81u}) {
                for (const char *c : {"clean", "first_rej", "last_draft_rej", "stagger"}) {
                    const Agg *y21 = find(c, S, N, 0, mode);
                    const Agg *y20 = find(c, S, N, 1, mode);
                    if (!y21 || !y20) continue;
                    double m21 = y21->stage_us[ST_MERGE], m20 = y20->stage_us[ST_MERGE];
                    std::printf("YSEL\t%u\t%u\t%s\t%s\t%.1f\t%.1f\t%.1f\t%.2f\t%.1f\t%.1f\t%.1f\n",
                                S, N, c, mode ? "filt" : "greedy", y21->wall_med,
                                y20->wall_med, y20->wall_med - y21->wall_med,
                                100.0 * (y20->wall_med - y21->wall_med) / y20->wall_med, m21, m20,
                                m20 - m21);
                }
            }
        }
    }
    std::printf("CONTROLS y21_vs_y20_pairs=%u no_propose_vs_ordinary_pairs=%u "
                "det_digest=%016llx checks=%d failures=%d\n",
                ycmp, npcmp, (unsigned long long)g_digest, g_checks, g_fails);
    std::printf("digest=%016llx checks=%d failures=%d\n", (unsigned long long)g_digest, g_checks,
                g_fails);
    return g_fails ? 1 : 0;
}
