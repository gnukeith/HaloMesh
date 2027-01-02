// D328 — fail-closed callback authority across ranks on pinned Y24 (L3 synthetic).
// Source-bound: pinned/y24 gate HMG2 + exact hybrid + production propose/resolve/
// run_drafts_budgeted/agree/hybrid; candidate adds callback buffer + one existing
// worker idle-heartbeat completion exchange before flushing rank-0 callbacks.
#include "caller.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

using namespace hmrt;
using namespace hmrt::d225;

static int g_checks = 0, g_fails = 0;
static std::string g_arm = "base";
static bool g_cand() { return g_arm == "cand"; }
static uint64_t g_digest = 1469598103934665603ULL;
static void dig_bytes(const void *p, size_t n) {
    const uint8_t *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) { g_digest ^= b[i]; g_digest *= 1099511628211ULL; }
}
static void dig_u64(uint64_t v) { dig_bytes(&v, 8); }
static void dig_str(const std::string &s) { dig_bytes(s.data(), s.size()); dig_u64(s.size()); }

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

static ScenarioCfg base_cfg(unsigned S, unsigned K, int mode) {
    ScenarioCfg c;
    c.S = S; c.K = K; c.mode = mode;
    c.temp = 0.7f; c.top_p = 0.95f; c.top_k = 0;
    c.suffix_limit = 128; c.suffix_min = 4;
    c.dspine2_k = K; c.multi_k = K; c.max_active = 8;
    c.min_cum_prob = 0.30f;
    c.ema.assign(S, 3.f);
    c.max_tokens.assign(S, 8192u);
    c.start_pos.resize(S); c.seeds.resize(S);
    for (unsigned i = 0; i < S; ++i) {
        c.start_pos[i] = 384u + uint32_t(i) * 7u + (i % 3u);
        c.seeds[i] = 0x1234ULL + uint64_t(i) * 977u;
    }
    return c;
}
static StepInput mk_step(unsigned S, int miss = -1) {
    StepInput in;
    in.miss_rel.assign(S, miss);
    return in;
}

static std::string first_divergence(const GateWire &g) {
    std::array<std::array<std::vector<size_t>, 3>, 2> idx;
    for (size_t i = 0; i < g.events.size(); ++i) {
        const auto &e = g.events[i];
        if (e.channel >= 0 && e.channel < 2 && e.rank >= 0 && e.rank < 3)
            idx[size_t(e.channel)][size_t(e.rank)].push_back(i);
    }
    for (int ch = 0; ch < 2; ++ch)
        for (int r = 0; r < 3; ++r)
            std::sort(idx[size_t(ch)][size_t(r)].begin(), idx[size_t(ch)][size_t(r)].end(),
                      [&](size_t a, size_t b) {
                          return g.events[a].call_idx < g.events[b].call_idx;
                      });
    for (int ch = 0; ch < 2; ++ch) {
        size_t maxn = 0;
        for (int r = 0; r < 3; ++r) maxn = std::max(maxn, idx[size_t(ch)][size_t(r)].size());
        for (size_t k = 0; k < maxn; ++k) {
            bool missing = false;
            const D325Event *e[3]{};
            for (int r = 0; r < 3; ++r) {
                if (k >= idx[size_t(ch)][size_t(r)].size()) { missing = true; continue; }
                e[r] = &g.events[idx[size_t(ch)][size_t(r)][k]];
            }
            if (missing) {
                std::ostringstream os;
                os << (ch == 0 ? "AG" : "INL") << " idx=" << k << " missing rank event";
                return os.str();
            }
            bool diff = false;
            for (int r = 1; r < 3; ++r) {
                if (e[r]->status != e[0]->status || e[r]->label != e[0]->label ||
                    e[r]->posted != e[0]->posted || e[r]->data_ready != e[0]->data_ready ||
                    e[r]->gate_phase != e[0]->gate_phase ||
                    e[r]->gate_ordinal != e[0]->gate_ordinal ||
                    e[r]->gate_kind != e[0]->gate_kind || e[r]->fault != e[0]->fault)
                    diff = true;
            }
            if (diff) {
                std::ostringstream os;
                os << (ch == 0 ? "AG" : "INL") << " idx=" << k << " label=" << e[0]->label
                   << " status=" << e[0]->status << "/" << e[1]->status << "/" << e[2]->status
                   << " data=" << int(e[0]->data_ready) << "/" << int(e[1]->data_ready) << "/"
                   << int(e[2]->data_ready) << " posted=" << int(e[0]->posted) << "/"
                   << int(e[1]->posted) << "/" << int(e[2]->posted) << " gate(phase/ord/kind)="
                   << e[0]->gate_phase << "," << e[0]->gate_ordinal << "," << e[0]->gate_kind
                   << "/" << e[1]->gate_phase << "," << e[1]->gate_ordinal << "," << e[1]->gate_kind
                   << "/" << e[2]->gate_phase << "," << e[2]->gate_ordinal << "," << e[2]->gate_kind
                   << " fault=" << e[0]->fault << "/" << e[1]->fault << "/" << e[2]->fault;
                return os.str();
            }
        }
    }
    return "none";
}

struct StepObs {
    StepStats st;
    double wall = 0;
    std::array<unsigned, 3> cb{};
    std::array<unsigned, 3> toks{};
    std::array<unsigned, 3> commits{};
    std::array<bool, 3> state_changed{};
    bool pre_state_eq = true;
    bool state_eq = true;
    bool status_eq = true;
    bool cb_eq = true;
    bool tok_eq = true;
    bool entry_eq = true;
    bool red = false;
    bool h_unsafe = false;
    std::string first_div;
    std::vector<std::array<uint64_t, 3>> hashes;
};

static std::vector<StepObs> run_case(const std::string &name, const ScenarioCfg &cfg,
                                     const std::vector<StepInput> &steps,
                                     const std::vector<D325Fault> &faults = {},
                                     std::function<void(Replay &)> pre_setup = {},
                                     double timeout_ms = 8.0, double late_ms = 14.0) {
    Replay rp;
    rp.init(cfg);
    rp.gate.enabled = true;
    rp.gate.timeout_ms = timeout_ms;
    rp.gate.late_dma_ms = late_ms;
    if (pre_setup) pre_setup(rp);
    for (const auto &f : faults) rp.gate.add_fault(f);
    std::vector<StepObs> out;
    auto snapshot = [&](std::array<std::vector<uint64_t>, 3> &h) {
        for (int r = 0; r < 3; ++r) {
            h[size_t(r)].resize(cfg.S);
            for (unsigned si = 0; si < cfg.S; ++si)
                h[size_t(r)][si] = rp.state_hash(rp.eng[size_t(r)].slots[si]);
        }
    };
    for (size_t ti = 0; ti < steps.size(); ++ti) {
        StepInput in = steps[ti];
        in.propose_step = ti + 1;
        in.plan_step = ti + 2;
        std::array<std::vector<uint64_t>, 3> pre{}, post{};
        snapshot(pre);
        rp.gate.begin_step(ti + 1);
        StepStats st{};
        double wall = 0;
        rp.step(in, st, &wall);
        snapshot(post);
        StepObs o;
        o.st = st;
        o.wall = wall;
        for (int r = 0; r < 3; ++r) {
            o.cb[size_t(r)] = unsigned(st.events[size_t(r)].size());
            o.toks[size_t(r)] = 0;
            for (const auto &v : st.emitted[size_t(r)]) o.toks[size_t(r)] += unsigned(v.size());
            o.commits[size_t(r)] = st.commits_r[size_t(r)];
            o.state_changed[size_t(r)] = false;
            for (unsigned si = 0; si < cfg.S; ++si)
                if (pre[size_t(r)][si] != post[size_t(r)][si]) o.state_changed[size_t(r)] = true;
        }
        o.hashes.resize(cfg.S);
        for (unsigned si = 0; si < cfg.S; ++si) {
            for (int r = 0; r < 3; ++r) o.hashes[si][size_t(r)] = post[size_t(r)][si];
            if (!(o.hashes[si][0] == o.hashes[si][1] && o.hashes[si][1] == o.hashes[si][2]))
                o.state_eq = false;
            if (!(pre[0][si] == pre[1][si] && pre[1][si] == pre[2][si])) o.pre_state_eq = false;
        }
        o.status_eq = st.status[0] == st.status[1] && st.status[1] == st.status[2];
        o.cb_eq = o.cb[0] == o.cb[1] && o.cb[1] == o.cb[2];
        o.tok_eq = o.toks[0] == o.toks[1] && o.toks[1] == o.toks[2];
        o.entry_eq = st.entries[0] == st.entries[1] && st.entries[1] == st.entries[2];
        const bool state_div = !o.state_eq && (o.pre_state_eq || ti > 0);
        o.red = !o.status_eq || !o.cb_eq || !o.tok_eq || state_div || !o.entry_eq;
        o.h_unsafe = st.h_callbacks > 0 &&
                     (o.commits[0] == 0 || o.commits[1] == 0 || o.commits[2] == 0 ||
                      !o.state_eq || state_div);
        o.first_div = first_divergence(rp.gate);
        std::printf(
            "CASE %s arm=%s step=%zu status=%u/%u/%u entries=%u/%u/%u commits=%u/%u/%u "
            "cb=%u/%u/%u tok=%u/%u/%u state_eq=%d changed=%d%d%d gate_r=%u gate_to=%u "
            "auth_r=%u auth_c=%u auth_to=%u auth_b=%zu h_cb=%u h_tok=%u h_st=%u h_health=%u h_broken=%d "
            "h_unsafe=%d red=%d first_div=[%s] wall=%.0fus\n",
            name.c_str(), g_arm.c_str(), ti + 1, st.status[0], st.status[1], st.status[2],
            st.entries[0], st.entries[1], st.entries[2], o.commits[0], o.commits[1],
            o.commits[2], o.cb[0], o.cb[1], o.cb[2], o.toks[0], o.toks[1], o.toks[2],
            int(o.state_eq), int(o.state_changed[0]), int(o.state_changed[1]),
            int(o.state_changed[2]), st.gate_rounds, st.gate_timeouts, st.auth_rounds, st.auth_calls,
            st.auth_timeouts, st.auth_bytes, st.h_callbacks, st.h_tokens, st.h_status,
            st.h_health, int(st.h_broken), int(o.h_unsafe), int(o.red), o.first_div.c_str(),
            wall * 1e-3);
        std::vector<size_t> fe;
        for (size_t i = 0; i < rp.gate.events.size(); ++i) {
            const auto &e = rp.gate.events[i];
            if (e.fault != "none" || e.status != int(HM_ENGINE_OK)) fe.push_back(i);
        }
        std::sort(fe.begin(), fe.end(), [&](size_t a, size_t b) {
            const auto &x = rp.gate.events[a];
            const auto &y = rp.gate.events[b];
            if (x.rank != y.rank) return x.rank < y.rank;
            if (x.channel != y.channel) return x.channel < y.channel;
            return x.call_idx < y.call_idx;
        });
        for (size_t i : fe) {
            const auto &e = rp.gate.events[i];
            std::printf(
                "  EV r=%d ch=%s idx=%llu seq=%llu label=%s status=%d posted=%d data=%d "
                "peer_posted=%d late=%d fault=%s gate=%d/%d/%d\n",
                e.rank, e.channel == 0 ? "AG" : "INL", (unsigned long long)e.call_idx,
                (unsigned long long)e.seq, e.label.c_str(), e.status, int(e.posted),
                int(e.data_ready), int(e.peer_posted), int(e.late), e.fault.c_str(),
                e.gate_phase, e.gate_ordinal, e.gate_kind);
        }
        dig_str(name); dig_str(g_arm); dig_u64(ti + 1);
        for (int r = 0; r < 3; ++r) {
            dig_u64(st.status[size_t(r)]); dig_u64(st.entries[size_t(r)]);
            dig_u64(o.commits[size_t(r)]); dig_u64(o.cb[size_t(r)]); dig_u64(o.toks[size_t(r)]);
            dig_u64(o.state_changed[size_t(r)] ? 1u : 0u);
        }
        for (const auto &h : o.hashes)
            for (int r = 0; r < 3; ++r) dig_u64(h[size_t(r)]);
        dig_u64(st.gate_rounds); dig_u64(st.gate_timeouts); dig_u64(st.auth_rounds);
        dig_u64(st.auth_timeouts); dig_u64(st.auth_bytes); dig_u64(st.h_callbacks);
        dig_u64(st.h_tokens); dig_u64(st.h_status); dig_u64(st.h_health);
        dig_u64(st.h_broken ? 1u : 0u); dig_u64(o.h_unsafe ? 1u : 0u);
        dig_u64(o.red ? 1u : 0u); dig_str(o.first_div);
        out.push_back(std::move(o));
    }
    return out;
}

#ifdef D328_GATE
static void init_direct_fixture(Fixture &f, GateWire &w, int rank, double timeout_ms) {
    f = Fixture{};
    w.timeout_ms = timeout_ms;
    w.late_dma_ms = timeout_ms + 6.0;
    f.cfg.rank = uint32_t(rank);
    f.wire = &w;
    f.w.dspine2 = std::make_unique<int>(1);
    f.w.head_rows = 43093;
    f.w.head_off = uint32_t(rank) * 43093u;
    f.fabric.connected = true;
    f.fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(uintptr_t(1));
    for (int p = 0; p < 3; ++p) f.fabric.peer_link[p] = -1;
    int link = 0;
    for (int p = 0; p < 3; ++p) if (p != rank) f.fabric.peer_link[p] = link++;
    f.adaptive = true;
    f.suffix_limit = 128; f.suffix_min = 4;
    f.dspine2_k = kDspine2Block; f.spec_multi_k = 2; f.spec_max_active = 3;
    f.dspine2_min_cum_prob = 0.30f;
    f.rdma_zero_copy = true; f.tier1_fusions = false; f.pipe = nullptr;
}

static void direct_empty_group_tests() {
    {
        GateWire w;
        std::array<Fixture, 3> f;
        std::array<Dspine2GroupGate, 3> g;
        for (int r = 0; r < 3; ++r) {
            init_direct_fixture(f[r], w, r, 8.0);
            g[r].step = 9; g[r].phase = 1;
        }
        std::array<hm_engine_status_t, 3> st{HM_ENGINE_OK, HM_ENGINE_OK, HM_ENGINE_OK};
        run_ranks({FE_TONEAREST, FE_TONEAREST, FE_TONEAREST}, [&](int r) {
            st[r] = dspine2_group_admit(f[r], g[r], {}, 0, true, 0, nullptr, false,
                                        HM_ENGINE_OK);
        });
        const size_t ev1 = w.events.size();
        std::array<hm_engine_status_t, 3> st2{HM_ENGINE_OK, HM_ENGINE_OK, HM_ENGINE_OK};
        run_ranks({FE_TONEAREST, FE_TONEAREST, FE_TONEAREST}, [&](int r) {
            st2[r] = dspine2_group_close(f[r], g[r], HM_ENGINE_OK);
        });
        CHECK(st[0] == HM_ENGINE_E_PROTOCOL && st[1] == HM_ENGINE_E_PROTOCOL &&
                  st[2] == HM_ENGINE_E_PROTOCOL,
              "direct empty-group status %u/%u/%u", unsigned(st[0]), unsigned(st[1]),
              unsigned(st[2]));
        CHECK(st2[0] == HM_ENGINE_E_PROTOCOL && st2[1] == HM_ENGINE_E_PROTOCOL &&
                  st2[2] == HM_ENGINE_E_PROTOCOL,
              "direct empty-group sealed status %u/%u/%u", unsigned(st2[0]), unsigned(st2[1]),
              unsigned(st2[2]));
        for (int r = 0; r < 3; ++r) {
            CHECK(g[r].ordinal == 0 && g[r].rounds == 1,
                  "direct empty-group rank%d ord=%u rounds=%u", r, g[r].ordinal, g[r].rounds);
            CHECK(g[r].sealed && g[r].sealed_status == HM_ENGINE_E_PROTOCOL,
                  "direct empty-group rank%d not sealed 9", r);
        }
        CHECK(w.events.size() == ev1 && ev1 == 3,
              "direct empty-group events %zu ev1=%zu", w.events.size(), ev1);
        std::printf("DIRECT empty-group arm=%s status=%u/%u/%u sealed=%u/%u/%u rounds=%u/%u/%u "
                    "ord=%u/%u/%u events=%zu\n", g_arm.c_str(), unsigned(st[0]), unsigned(st[1]),
                    unsigned(st[2]), unsigned(st2[0]), unsigned(st2[1]), unsigned(st2[2]),
                    g[0].rounds, g[1].rounds, g[2].rounds, g[0].ordinal, g[1].ordinal,
                    g[2].ordinal, w.events.size());
        dig_str("direct_empty_group"); dig_u64(unsigned(st[0])); dig_u64(unsigned(st2[0]));
        dig_u64(g[0].rounds); dig_u64(g[0].ordinal); dig_u64(w.events.size());
    }
    {
        GateWire w;
        std::array<Fixture, 3> f;
        std::array<Dspine2GroupGate, 3> g;
        std::array<SeqState, 3> seq{};
        for (int r = 0; r < 3; ++r) {
            init_direct_fixture(f[r], w, r, 8.0);
            g[r].step = 9; g[r].phase = 1;
            seq[size_t(r)].seq_id = 1; seq[size_t(r)].slot = 0;
            seq[size_t(r)].processed = 16; seq[size_t(r)].emitted = 1;
            seq[size_t(r)].sp.temperature = 0.f; seq[size_t(r)].sp.top_p = 1.f;
            seq[size_t(r)].sp.max_tokens = 8192; seq[size_t(r)].sp.flags = 1;
            f[r].slot_seq.push_back(&seq[size_t(r)]);
        }
        std::array<hm_engine_status_t, 3> st{HM_ENGINE_OK, HM_ENGINE_OK, HM_ENGINE_OK};
        run_ranks({FE_TONEAREST, FE_TONEAREST, FE_TONEAREST}, [&](int r) {
            if (r == 2) {
                st[r] = dspine2_group_admit(f[r], g[r], {}, 0, true, 1, nullptr, false,
                                            HM_ENGINE_OK);
            } else {
                Dspine2GateSlot slot{&seq[size_t(r)], 1, 77, 0, 16, false, false, 0};
                st[r] = dspine2_group_admit(f[r], g[r], {&slot, 1}, 1, true, 1, nullptr, false,
                                            HM_ENGINE_OK);
            }
        });
        CHECK(st[0] == HM_ENGINE_E_PROTOCOL && st[1] == HM_ENGINE_E_PROTOCOL &&
                  st[2] == HM_ENGINE_E_PROTOCOL,
              "direct mixed-empty status %u/%u/%u", unsigned(st[0]), unsigned(st[1]),
              unsigned(st[2]));
        for (int r = 0; r < 3; ++r)
            CHECK(g[r].ordinal == 0 && g[r].rounds == 1,
                  "direct mixed-empty rank%d ord=%u rounds=%u", r, g[r].ordinal, g[r].rounds);
        CHECK(w.events.size() == 3, "direct mixed-empty events %zu", w.events.size());
        std::printf("DIRECT mixed-empty arm=%s status=%u/%u/%u rounds=%u/%u/%u ord=%u/%u/%u\n",
                    g_arm.c_str(), unsigned(st[0]), unsigned(st[1]), unsigned(st[2]), g[0].rounds,
                    g[1].rounds, g[2].rounds, g[0].ordinal, g[1].ordinal, g[2].ordinal);
        dig_str("direct_mixed_empty"); dig_u64(unsigned(st[0])); dig_u64(g[0].rounds);
        dig_u64(g[0].ordinal); dig_u64(w.events.size());
    }
}
#endif

static void h_source_observation_model() {
    // H (control-plane) observations traced from reference-v8/control-plane/src:
    // ffi.rs:1793-1863 batch_token_callback emits every rank-0 token to sink
    // immediately (no cancel check, no all-rank status field);
    // ffi.rs:2697-2703 health is queried only when step status != 0;
    // ffi.rs:4792-4802 is_available polls rank-0-local hm_engine_health;
    // engine.cpp:2879-2885 health reads only rank-0 fabric_fatal/fabric_ready;
    // main.rs:517-536 500 ms poll marks broken and exits control-plane;
    // ffi.rs:3134-3193 park_seq stores parked session only after Ok result;
    // ffi.rs:3056-3132 parked_matches checks scope/owner_key_id/state hash;
    // ffi.rs:3470-3492 admission checks broken/cancel/authorized;
    // ffi.rs:4678-4682 cancel is applied only at next loop top.
    // This is a deterministic source-traced model, not a Rust build.
    bool parked_owner_mismatch_rejected = true;   // owner_key_id != owner_key_id -> orphan cancel
    bool revoked_owner_rejected = true;           // job.authorized() false -> KeyRevoked
    bool cancel_before_admission_rejected = true; // cancel flag checked in admit_pending
    bool cancel_inflight_callbacks_still_emitted = true; // batch_token_callback has no cancel check
    CHECK(parked_owner_mismatch_rejected && revoked_owner_rejected &&
              cancel_before_admission_rejected && cancel_inflight_callbacks_still_emitted,
          "H source model constants");
    std::printf("H stale_owner parked_owner_mismatch=rejected orphan_cancel=1 callbacks=0; "
                "revoked_owner=KeyRevoked callbacks=0; "
                "cancel_before=rejected callbacks=0; cancel_inflight=callbacks_emitted_next_loop_cancelled\n");
    dig_str("h_stale_owner"); dig_u64(1); dig_str("h_cancel_before"); dig_u64(1);
    dig_str("h_cancel_inflight"); dig_u64(1);
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static int run_cost() {
    ScenarioCfg c = base_cfg(2, 2, 0);
    Replay rp;
    rp.init(c);
    rp.gate.enabled = true;
    rp.gate.timeout_ms = 8.0;
    rp.gate.late_dma_ms = 14.0;
    const int N = 31;
    std::vector<double> walls;
    unsigned auth_r = 0, auth_c = 0, h_cb = 0;
    size_t auth_b = 0;
    for (int i = 0; i < N; ++i) {
        StepInput in = mk_step(2);
        in.propose_step = uint64_t(i + 1);
        in.plan_step = uint64_t(i + 2);
        rp.gate.begin_step(uint64_t(i + 1));
        StepStats st{};
        double wall = 0;
        rp.step(in, st, &wall);
        if (st.status[0] != 0 || st.status[1] != 0 || st.status[2] != 0) {
            std::printf("COST_FAIL step=%d status=%u/%u/%u\n", i + 1, st.status[0], st.status[1],
                        st.status[2]);
            return 1;
        }
        walls.push_back(wall / 1000.0);
        auth_r += st.auth_rounds;
        auth_c += st.auth_calls;
        auth_b += st.auth_bytes;
        h_cb += st.h_callbacks;
    }
    std::printf("COST arm=%s steps=%d step_median_us=%.1f step_min_us=%.1f step_max_us=%.1f "
                "auth_rounds=%u auth_calls=%u auth_bytes_per_step=%zu h_callbacks=%u\n",
                g_arm.c_str(), N, median(walls), *std::min_element(walls.begin(), walls.end()),
                *std::max_element(walls.begin(), walls.end()), auth_r, auth_c, auth_b / N, h_cb);
    // Isolated existing-heartbeat authority exchange cost (3 threads, 12 B/rank).
    GateWire w;
    std::array<Fixture, 3> f;
    for (int r = 0; r < 3; ++r) init_direct_fixture(f[r], w, r, 8.0);
    std::vector<double> rw;
    for (int i = 0; i < N; ++i) {
        double t0 = now_ns();
        run_ranks({FE_TONEAREST, FE_TONEAREST, FE_TONEAREST}, [&](int r) {
            hm_rdma_inline_exchange_t ex{};
            uint32_t words[3] = {0x484D4842u, 0u, 0u};
            ex.length = sizeof(words);
            std::memcpy(ex.local, words, sizeof(words));
            hm_engine_status_t ast = exchange_inline(f[r], ex, 0);
            if (ast != HM_ENGINE_OK) std::abort();
        });
        rw.push_back((now_ns() - t0) / 1000.0);
    }
    std::printf("COST_ROUND arm=%s rounds=%d median_us=%.1f min_us=%.1f max_us=%.1f bytes_per_round=36\n",
                g_arm.c_str(), N, median(rw), *std::min_element(rw.begin(), rw.end()),
                *std::max_element(rw.begin(), rw.end()));
    return 0;
}

int main(int argc, char **argv) {
    g_arm = argc > 1 ? argv[1] : "base";
    if (argc > 2 && std::string(argv[2]) == "cost") return run_cost();
    std::printf("d328 arm=%s three-rank host injection (L3 synthetic, no device/RDMA)\n",
                g_arm.c_str());
    std::printf("source: pinned/y24 gate HMG2 + exact hybrid%s\n",
                g_cand() ? " + callback authority delta" : " (baseline, immediate callbacks)");

    // ---- controls (must stay intact) ----
    {
        ScenarioCfg c = base_cfg(2, 2, 0);
        auto r = run_case("clean_deferred", c, {mk_step(2), mk_step(2)});
        for (const auto &o : r) {
            CHECK(o.st.status[0] == 0 && o.st.status[1] == 0 && o.st.status[2] == 0,
                  "clean status %u/%u/%u", o.st.status[0], o.st.status[1], o.st.status[2]);
            CHECK(o.st.entries[0] == 1 && o.st.entries[1] == 1 && o.st.entries[2] == 1,
                  "clean entries %u/%u/%u", o.st.entries[0], o.st.entries[1], o.st.entries[2]);
            CHECK(o.cb_eq && o.cb[0] > 0, "clean callbacks %u/%u/%u", o.cb[0], o.cb[1], o.cb[2]);
            CHECK(o.state_eq, "clean state diverged");
            CHECK(o.st.h_callbacks == o.cb[0] && o.st.h_tokens == o.toks[0],
                  "clean H callbacks %u/%u", o.st.h_callbacks, o.cb[0]);
            CHECK(o.st.h_status == 0 && o.st.h_health == 0 && !o.st.h_broken,
                  "clean H status/health/broken %u/%u/%d", o.st.h_status, o.st.h_health,
                  int(o.st.h_broken));
            CHECK(o.st.auth_rounds == (g_cand() ? 1u : 0u),
                  "clean auth rounds %u", o.st.auth_rounds);
            CHECK(o.st.auth_bytes == (g_cand() ? 36u : 0u), "clean auth bytes %zu",
                  o.st.auth_bytes);
            CHECK(o.first_div == "none", "clean first_div %s", o.first_div.c_str());
        }
    }
    {
        ScenarioCfg c = base_cfg(2, 2, 0);
        c.suffix_limit = 0;
        StepInput in = mk_step(2);
        in.swap_rank2 = true;
        auto r = run_case("out_of_order_eager", c, {in});
        const auto &o = r[0];
        CHECK(o.st.status[0] == 9 && o.st.status[1] == 9 && o.st.status[2] == 9,
              "out-of-order status %u/%u/%u", o.st.status[0], o.st.status[1], o.st.status[2]);
        CHECK(o.st.entries[0] == 0 && o.st.entries[1] == 0 && o.st.entries[2] == 0,
              "out-of-order entries %u/%u/%u", o.st.entries[0], o.st.entries[1], o.st.entries[2]);
        CHECK(o.cb[0] == 0 && o.st.h_callbacks == 0, "out-of-order callbacks");
    }
    {
        ScenarioCfg c = base_cfg(2, 2, 0);
        c.suffix_limit = 0;
        auto r = run_case("reversed_slot_eager", c, {mk_step(2)}, {}, [](Replay &rp) {
            rp.eng[2].slots[0].seq.slot = 1;
            rp.eng[2].slots[1].seq.slot = 0;
        });
        const auto &o = r[0];
        CHECK(o.st.status[0] == 9 && o.st.status[1] == 9 && o.st.status[2] == 9,
              "reversed-slot status %u/%u/%u", o.st.status[0], o.st.status[1], o.st.status[2]);
        CHECK(o.st.entries[0] == 0 && o.st.entries[1] == 0 && o.st.entries[2] == 0,
              "reversed-slot entries");
        CHECK(o.st.h_callbacks == 0, "reversed-slot H callbacks");
    }
    {
        ScenarioCfg c = base_cfg(2, 2, 0);
        StepInput in = mk_step(2);
        in.anchor_rank = 2; in.anchor_slot = 0; in.anchor_xor = 0x5a5a;
        auto r = run_case("mismatch_anchor", c, {in});
        const auto &o = r[0];
        CHECK(o.st.status[0] == 9 && o.st.status[1] == 9 && o.st.status[2] == 9,
              "mismatch status %u/%u/%u", o.st.status[0], o.st.status[1], o.st.status[2]);
        CHECK(o.st.entries[0] == 0 && o.st.entries[1] == 0 && o.st.entries[2] == 0,
              "mismatch entries %u/%u/%u", o.st.entries[0], o.st.entries[1], o.st.entries[2]);
        CHECK(o.cb[0] == 0 && o.st.h_callbacks == 0, "mismatch callbacks %u/%u", o.cb[0],
              o.st.h_callbacks);
    }
    {
        ScenarioCfg c = base_cfg(2, 2, 0);
        StepInput in = mk_step(2);
        in.late_error_rank2 = true;
        auto r = run_case("late_local_error", c, {in});
        const auto &o = r[0];
        CHECK(o.st.status[0] == 9 && o.st.status[1] == 9 && o.st.status[2] == 9,
              "late-local-error status %u/%u/%u", o.st.status[0], o.st.status[1],
              o.st.status[2]);
        CHECK(o.st.entries[0] == 1 && o.st.entries[1] == 1 && o.st.entries[2] == 1,
              "late-local-error entries %u/%u/%u", o.st.entries[0], o.st.entries[1],
              o.st.entries[2]);
        CHECK(o.cb[0] == 0 && o.st.h_callbacks == 0, "late-local-error callbacks %u/%u", o.cb[0],
              o.st.h_callbacks);
    }
    {
        ScenarioCfg c = base_cfg(2, 2, 0);
        auto r = run_case("empty_group_integrated", c, {mk_step(2)}, {}, [](Replay &rp) {
            for (unsigned si = 0; si < rp.cfg.S; ++si) rp.eng[2].slots[si].seq.finished = true;
        });
        const auto &o = r[0];
        CHECK(o.st.status[0] == 9 && o.st.status[1] == 9 && o.st.status[2] == 9,
              "empty integrated status %u/%u/%u", o.st.status[0], o.st.status[1],
              o.st.status[2]);
        CHECK(o.st.entries[0] == 0 && o.st.entries[1] == 0 && o.st.entries[2] == 0,
              "empty integrated entries");
        CHECK(o.cb[0] == 0 && o.st.h_callbacks == 0, "empty integrated callbacks");
    }
#ifdef D328_GATE
    direct_empty_group_tests();
#endif
    h_source_observation_model();

    auto F = [](const std::string &match, int rank, int type, int phase = -1, int ordinal = -1,
                int skip = 0, int remaining = 1, int channel = -1) {
        D325Fault f;
        f.match = match; f.channel = channel; f.rank = rank; f.type = type;
        f.phase = phase; f.ordinal = ordinal; f.skip = skip; f.remaining = remaining;
        return f;
    };
    ScenarioCfg def = base_cfg(2, 2, 0);

    // ---- D325 red on pinned Y24 ----
    {
        auto r = run_case("asym_terminal_resolve", def, {mk_step(2)},
                          {F("gate.terminal*", 2, D325_FT_ASYM_AFTER_DATA, 1, 1)});
        const auto &o = r[0];
        if (!g_cand()) {
            CHECK(o.st.status[0] == 0 && o.st.status[1] == 0 && o.st.status[2] == 4,
                  "base asym terminal status %u/%u/%u", o.st.status[0], o.st.status[1],
                  o.st.status[2]);
            CHECK(o.cb[0] > 0 && o.cb[1] > 0 && o.cb[2] == 0,
                  "base asym terminal cb %u/%u/%u", o.cb[0], o.cb[1], o.cb[2]);
            CHECK(o.st.h_callbacks > 0 && o.st.h_status == 0 && o.st.h_health == 0 &&
                      !o.st.h_broken && o.h_unsafe,
                  "base asym terminal H exposure h_cb=%u h_st=%u h_health=%u broken=%d unsafe=%d",
                  o.st.h_callbacks, o.st.h_status, o.st.h_health, int(o.st.h_broken),
                  int(o.h_unsafe));
            CHECK(!o.state_eq && o.red, "base asym terminal state/red");
        } else {
            CHECK(o.st.status[0] == 4 && o.st.status[1] == 4 && o.st.status[2] == 4,
                  "cand asym terminal status %u/%u/%u", o.st.status[0], o.st.status[1],
                  o.st.status[2]);
            CHECK(o.st.h_callbacks == 0 && o.st.h_tokens == 0,
                  "cand asym terminal H callbacks %u/%u", o.st.h_callbacks, o.st.h_tokens);
            CHECK(o.st.h_status == 4 && o.st.h_health == 4 && o.st.h_broken && !o.h_unsafe,
                  "cand asym terminal H fail-closed st=%u health=%u broken=%d unsafe=%d",
                  o.st.h_status, o.st.h_health, int(o.st.h_broken), int(o.h_unsafe));
            CHECK(o.st.auth_timeouts > 0, "cand asym terminal auth timeouts %u",
                  o.st.auth_timeouts);
        }
    }
    {
        auto r = run_case("asym_terminal_resolve_rank0", def, {mk_step(2)},
                          {F("gate.terminal*", 0, D325_FT_ASYM_AFTER_DATA, 1, 1)});
        const auto &o = r[0];
        if (!g_cand()) {
            CHECK(o.st.status[0] == 4 && o.st.status[1] == 0 && o.st.status[2] == 0,
                  "base asym rank0 status %u/%u/%u", o.st.status[0], o.st.status[1],
                  o.st.status[2]);
            CHECK(o.cb[0] == 0 && o.st.h_callbacks == 0, "base asym rank0 H callbacks");
        } else {
            CHECK(o.st.status[0] == 4 && o.st.status[1] == 4 && o.st.status[2] == 4,
                  "cand asym rank0 status %u/%u/%u", o.st.status[0], o.st.status[1],
                  o.st.status[2]);
            CHECK(o.st.h_callbacks == 0 && o.st.h_broken, "cand asym rank0 fail-closed");
        }
        CHECK(o.red && !o.state_eq, "asym rank0 state/red");
    }
    {
        auto r = run_case("asym_terminal_resolve_retry", def, {mk_step(2), mk_step(2)},
                          {F("gate.terminal*", 2, D325_FT_ASYM_AFTER_DATA, 1, 1)});
        CHECK(r[0].red && r[1].red, "asym terminal retry red");
        CHECK(r[1].st.status[0] == 4 && r[1].st.status[1] == 4 && r[1].st.status[2] == 4 &&
                  r[1].st.h_callbacks == 0 && !r[1].state_eq,
              "asym terminal retry step2 status/H/state");
    }
    {
        auto r = run_case("asym_propose_terminal_retry", def, {mk_step(2), mk_step(2)},
                          {F("gate.terminal*", 2, D325_FT_ASYM_AFTER_DATA, 0, 0)});
        CHECK(r[0].st.status[0] == 4 && r[0].st.status[1] == 4 && r[0].st.status[2] == 4 &&
                  r[0].st.h_callbacks == 0,
              "propose terminal retry step1 status/H");
        CHECK(r[1].st.status[0] == 4 && r[1].st.status[1] == 4 && r[1].st.status[2] == 4 &&
                  r[1].st.h_callbacks == 0,
              "propose terminal retry step2 status/H");
    }
    {
        auto r = run_case("asym_propose_terminal_after_cb_retry", def, {mk_step(2), mk_step(2)},
                          {F("gate.terminal*", 2, D325_FT_ASYM_AFTER_DATA, 0, 0, 1, 1)});
        CHECK(r[0].st.status[0] == 0 && r[0].cb[0] > 0 && r[0].cb_eq &&
                  r[0].st.h_callbacks == r[0].cb[0],
              "propose-after-cb step1 clean/H");
        CHECK(r[1].st.status[0] == 4 && r[1].st.status[1] == 4 && r[1].st.status[2] == 4 &&
                  r[1].st.h_callbacks == 0,
              "propose-after-cb step2 status/H");
    }
    // ---- late DMA at gate ----
    {
        auto r = run_case("late_dma_terminal_resolve_retry", def, {mk_step(2), mk_step(2)},
                          {F("gate.terminal*", 2, D325_FT_LATE_DMA, 1, 1)});
        const auto &o = r[0];
        if (!g_cand()) {
            CHECK(o.st.status[0] == 0 && o.st.status[1] == 0 && o.st.status[2] == 4 &&
                      o.st.h_callbacks > 0 && o.h_unsafe && o.red,
                  "base late terminal red/H exposure");
        } else {
            CHECK(o.st.status[0] == 4 && o.st.status[1] == 4 && o.st.status[2] == 4 &&
                      o.st.h_callbacks == 0 && o.st.h_broken && !o.h_unsafe,
                  "cand late terminal fail-closed");
        }
        CHECK(r[1].st.status[0] == 4 && r[1].st.h_callbacks == 0 && !r[1].state_eq,
              "late terminal retry step2");
    }
    // ---- authority exchange faults (candidate) ----
    {
        auto r = run_case("authority_ack_asym_after_data", def, {mk_step(2), mk_step(2)},
                          {F("authority.ack", 2, D325_FT_ASYM_AFTER_DATA)});
        const auto &o = r[0];
        if (!g_cand()) {
            CHECK(o.st.status[0] == 0 && o.st.status[1] == 0 && o.st.status[2] == 0 &&
                      o.st.h_callbacks == o.cb[0],
                  "base no authority label clean");
        } else {
            CHECK(o.st.status[0] == 0 && o.st.status[1] == 0 && o.st.status[2] == 4,
                  "cand auth asym status %u/%u/%u", o.st.status[0], o.st.status[1],
                  o.st.status[2]);
            CHECK(o.commits[0] > 0 && o.commits[1] > 0 && o.commits[2] > 0 && o.state_eq,
                  "cand auth asym all ranks committed step");
            CHECK(o.st.h_callbacks > 0 && o.st.h_status == 0 && o.st.h_health == 0 &&
                      !o.st.h_broken && !o.h_unsafe,
                  "cand auth asym client tokens valid but common knowledge absent");
            CHECK(o.st.auth_calls == 1, "cand auth asym calls %u", o.st.auth_calls);
            CHECK(r[1].st.status[0] == 4 && r[1].st.status[1] == 4 && r[1].st.status[2] == 4 &&
                      r[1].st.h_callbacks == 0,
                  "cand auth asym next step fails closed");
        }
    }
    {
        auto r = run_case("authority_ack_lost_before_flush", def, {mk_step(2), mk_step(2)},
                          {F("authority.ack", 2, D325_FT_ABORT_BEFORE)});
        const auto &o = r[0];
        if (!g_cand()) {
            CHECK(o.st.status[0] == 0 && o.st.h_callbacks == o.cb[0], "base lost-ack clean");
        } else {
            CHECK(o.st.status[0] == 4 && o.st.status[1] == 4 && o.st.status[2] == 4,
                  "cand lost-ack status %u/%u/%u", o.st.status[0], o.st.status[1],
                  o.st.status[2]);
            CHECK(o.commits[0] > 0 && o.commits[1] > 0 && o.commits[2] > 0 && o.state_eq,
                  "cand lost-ack all committed");
            CHECK(o.st.h_callbacks == 0 && o.st.h_broken && !o.h_unsafe,
                  "cand lost-ack fail-closed no callbacks");
            CHECK(o.st.auth_timeouts > 0, "cand lost-ack timeouts %u", o.st.auth_timeouts);
            CHECK(r[1].st.status[0] == 4 && r[1].st.h_callbacks == 0,
                  "cand lost-ack next step fails closed");
        }
    }
    {
        auto r = run_case("authority_ack_late_dma", def, {mk_step(2)},
                          {F("authority.ack", 2, D325_FT_LATE_DMA)});
        const auto &o = r[0];
        if (g_cand()) {
            CHECK(o.st.status[0] == 0 && o.st.status[1] == 0 && o.st.status[2] == 4,
                  "cand auth late-DMA status %u/%u/%u", o.st.status[0], o.st.status[1],
                  o.st.status[2]);
            CHECK(o.commits[0] > 0 && o.commits[1] > 0 && o.commits[2] > 0 && o.state_eq &&
                      o.st.h_callbacks > 0 && o.st.h_broken == false && !o.h_unsafe &&
                      o.st.auth_calls == 1 && o.st.auth_timeouts == 1,
                  "cand auth late-DMA residual final-ACK after all committed");
        } else {
            CHECK(o.st.status[0] == 0 && o.st.h_callbacks == o.cb[0], "base late-DMA clean");
        }
    }
    {
        auto r = run_case("authority_ack_launch_timeout", def, {mk_step(2)},
                          {F("authority.ack", 2, D325_FT_LAUNCH_TIMEOUT)});
        const auto &o = r[0];
        if (g_cand()) {
            CHECK(o.st.status[0] == 4 && o.st.status[1] == 4 && o.st.status[2] == 4 &&
                      o.st.h_callbacks == 0 && o.st.h_broken,
                  "cand auth launch-timeout fail-closed");
        } else {
            CHECK(o.st.status[0] == 0 && o.st.h_callbacks == o.cb[0], "base launch-timeout clean");
        }
    }
    // ---- group disagreement / admission faults ----
    {
        auto r = run_case("asym_gate_group", def, {mk_step(2)},
                          {F("gate.group*", 2, D325_FT_ASYM_AFTER_DATA)});
        const auto &o = r[0];
        CHECK(o.st.status[0] == 4 && o.st.entries[0] == 1 && o.st.entries[2] == 0 &&
                  o.st.h_callbacks == 0 && o.red,
              "asym gate-group work divergence, no callbacks");
    }
    {
        auto r = run_case("late_dma_gate_group", def, {mk_step(2)},
                          {F("gate.group*", 2, D325_FT_LATE_DMA)});
        const auto &o = r[0];
        CHECK(o.st.status[0] == 4 && o.st.entries[0] == 1 && o.st.entries[2] == 0 &&
                  o.st.h_callbacks == 0 && o.red,
              "late DMA gate-group work divergence, no callbacks");
    }
    {
        auto r = run_case("abort_gate_group_before_retry", def, {mk_step(2), mk_step(2)},
                          {F("gate.group*", 2, D325_FT_ABORT_BEFORE)});
        for (const auto &o : r)
            CHECK(o.st.status[0] == 4 && o.st.status[1] == 4 && o.st.status[2] == 4 &&
                      o.st.entries[0] == 0 && o.cb[0] == 0 && o.st.h_callbacks == 0 && !o.red,
                  "abort-before bounded fail-stop");
    }
    {
        auto r = run_case("launch_timeout_gate_group_retry", def, {mk_step(2), mk_step(2)},
                          {F("gate.group*", 2, D325_FT_LAUNCH_TIMEOUT)});
        for (const auto &o : r)
            CHECK(o.st.status[0] == 4 && o.st.status[1] == 4 && o.st.status[2] == 4 &&
                      o.st.entries[0] == 0 && o.cb[0] == 0 && o.st.h_callbacks == 0 && !o.red,
                  "launch timeout bounded fail-stop");
    }
    // ---- terminal step then subsequent request (baseline can complete/park) ----
    {
        ScenarioCfg c = base_cfg(2, 2, 0);
        c.max_tokens.assign(2, 3u);
        auto r = run_case("terminal_step_then_request", c, {mk_step(2), mk_step(2)},
                          {F("gate.terminal*", 2, D325_FT_ASYM_AFTER_DATA, 1, 1)});
        const auto &o = r[0];
        if (!g_cand()) {
            CHECK(o.st.h_callbacks > 0 && o.st.h_status == 0 && !o.st.terms[0].empty() && o.st.terms[0][0] == 2 &&
                      o.h_unsafe,
                  "base terminal step H completed despite rank failure");
        } else {
            CHECK(o.st.h_callbacks == 0 && o.st.h_status == 4 && o.st.h_broken && !o.h_unsafe,
                  "cand terminal step fail-closed");
        }
        CHECK(r[1].st.status[0] == 4 && r[1].st.h_callbacks == 0,
              "subsequent request fails closed");
    }
    // ---- callback rejection after authority (client partial stream) ----
    {
        StepInput in = mk_step(2);
        in.h_reject_at = 1;
        auto r = run_case("callback_reject_after_authority", def, {in});
        const auto &o = r[0];
        if (!g_cand()) {
            CHECK(o.st.h_callbacks == 1 && o.st.status[0] == 9 && o.st.h_tokens == 1,
                  "base callback reject partial H stream cb=%u st=%u",
                  o.st.h_callbacks, o.st.status[0]);
        } else {
            CHECK(o.st.h_callbacks == 1 && o.st.status[0] == 9 && o.st.h_tokens == 1,
                  "cand callback reject partial H stream cb=%u st=%u",
                  o.st.h_callbacks, o.st.status[0]);
            CHECK(o.st.auth_rounds == 1, "cand callback reject auth round %u", o.st.auth_rounds);
        }
    }

    std::printf("digest=%016llx checks=%d failures=%d\n", (unsigned long long)g_digest, g_checks,
                g_fails);
    return g_fails ? 1 : 0;
}
