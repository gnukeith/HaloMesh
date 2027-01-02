// D325 — three-rank host injection of real agreement ordering (L3 synthetic).
// Source-bound: pinned y21 (orig), mb4 (two-phase gate), y23 (one-phase gate),
// V runtime/src/{spec,dspine2,forward}.cpp and transport failure ordering.
#include "caller.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace hmrt;
using namespace hmrt::d225;

static int g_checks = 0, g_fails = 0;
static std::string g_arm = "y23";
static bool gated_arm() { return g_arm != "orig"; }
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
        /* Ignore intentional pre_setup state differences on step 1; after step 1
         * a persisting state difference is real divergence. */
        const bool state_div = !o.state_eq && (o.pre_state_eq || ti > 0);
        o.red = !o.status_eq || !o.cb_eq || !o.tok_eq || state_div || !o.entry_eq;
        o.first_div = first_divergence(rp.gate);
        std::printf(
            "CASE %s arm=%s step=%zu status=%u/%u/%u entries=%u/%u/%u commits=%u/%u/%u "
            "cb=%u/%u/%u tok=%u/%u/%u state_eq=%d changed=%d%d%d gate_r=%u gate_to=%u "
            "inner_r=%u proj=%u pkt=%u merge=%u hyb=%u red=%d first_div=[%s] wall=%.0fus\n",
            name.c_str(), g_arm.c_str(), ti + 1, st.status[0], st.status[1], st.status[2],
            st.entries[0], st.entries[1], st.entries[2], o.commits[0], o.commits[1],
            o.commits[2], o.cb[0], o.cb[1], o.cb[2], o.toks[0], o.toks[1], o.toks[2],
            int(o.state_eq), int(o.state_changed[0]), int(o.state_changed[1]),
            int(o.state_changed[2]), st.gate_rounds, st.gate_timeouts, st.inner_rounds,
            st.proj_calls, st.pkt_calls, st.merge_calls, st.hybrid_calls, int(o.red),
            o.first_div.c_str(), wall * 1e-3);
        // Deterministic fault-event lines, sorted by (rank, channel, call_idx).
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
        // Fold deterministic evidence.
        dig_str(name); dig_str(g_arm); dig_u64(ti + 1);
        for (int r = 0; r < 3; ++r) {
            dig_u64(st.status[size_t(r)]); dig_u64(st.entries[size_t(r)]);
            dig_u64(o.commits[size_t(r)]); dig_u64(o.cb[size_t(r)]); dig_u64(o.toks[size_t(r)]);
            dig_u64(o.state_changed[size_t(r)] ? 1u : 0u);
        }
        for (const auto &h : o.hashes)
            for (int r = 0; r < 3; ++r) dig_u64(h[size_t(r)]);
        dig_u64(st.gate_rounds); dig_u64(st.gate_timeouts); dig_u64(st.inner_rounds);
        dig_u64(st.proj_calls); dig_u64(st.pkt_calls); dig_u64(st.merge_calls);
        dig_u64(st.hybrid_calls); dig_u64(o.red ? 1u : 0u); dig_str(o.first_div);
        out.push_back(std::move(o));
    }
    return out;
}

#ifdef D325_GATE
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
    // All ranks publish an empty group record: !bs -> local_st PROTOCOL, all 9,
    // one record, ordinal stays 0, sealed; second close publishes nothing.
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
              "direct empty-group events %zu ev1=%zu (expected 3 then no more)", w.events.size(),
              ev1);
        std::printf("DIRECT empty-group arm=%s status=%u/%u/%u sealed=%u/%u/%u rounds=%u/%u/%u "
                    "ord=%u/%u/%u events=%zu\n", g_arm.c_str(), unsigned(st[0]), unsigned(st[1]),
                    unsigned(st[2]), unsigned(st2[0]), unsigned(st2[1]), unsigned(st2[2]),
                    g[0].rounds, g[1].rounds, g[2].rounds, g[0].ordinal, g[1].ordinal,
                    g[2].ordinal, w.events.size());
        dig_str("direct_empty_group"); dig_u64(unsigned(st[0])); dig_u64(unsigned(st2[0]));
        dig_u64(g[0].rounds); dig_u64(g[0].ordinal); dig_u64(w.events.size());
    }
    // Mixed: rank0/1 publish a real group record, rank2 empty group -> all 9, no work.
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

int main(int argc, char **argv) {
    g_arm = argc > 1 ? argv[1] : "y23";
    std::printf("d325 arm=%s three-rank host injection (L3 synthetic, no device/RDMA)\n",
                g_arm.c_str());
    std::printf("source: pinned/y23 gate HMG2 + exact hybrid; mb4 HMG1 two-phase; y21 no gate\n");

    // ---- controls ----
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
            CHECK(o.first_div == "none", "clean first_div %s", o.first_div.c_str());
        }
    }
    {
        // Preserve known original 0/0/9 and gated symmetric 9/9/9 mismatch.
        ScenarioCfg c = base_cfg(2, 2, 0);
        c.suffix_limit = 0; // eager request-order swap control from d269
        StepInput in = mk_step(2);
        in.swap_rank2 = true;
        auto r = run_case("out_of_order_eager", c, {in});
        const auto &o = r[0];
        if (!gated_arm()) {
            CHECK(o.st.status[0] == 0 && o.st.status[1] == 0 && o.st.status[2] == 0,
                  "orig out-of-order status %u/%u/%u", o.st.status[0], o.st.status[1],
                  o.st.status[2]);
            CHECK(o.st.entries[0] == 1 && o.st.entries[1] == 1 && o.st.entries[2] == 1,
                  "orig out-of-order entries %u/%u/%u", o.st.entries[0], o.st.entries[1],
                  o.st.entries[2]);
        } else {
            CHECK(o.st.status[0] == 9 && o.st.status[1] == 9 && o.st.status[2] == 9,
                  "gated out-of-order status %u/%u/%u", o.st.status[0], o.st.status[1],
                  o.st.status[2]);
            CHECK(o.st.entries[0] == 0 && o.st.entries[1] == 0 && o.st.entries[2] == 0,
                  "gated out-of-order entries %u/%u/%u", o.st.entries[0], o.st.entries[1],
                  o.st.entries[2]);
            CHECK(o.cb[0] == 0 && o.cb[1] == 0 && o.cb[2] == 0, "gated out-of-order cb %u/%u/%u",
                  o.cb[0], o.cb[1], o.cb[2]);
        }
    }
    {
        // Preserve known original 0/0/9: reversed physical slot mapping, eager path.
        ScenarioCfg c = base_cfg(2, 2, 0);
        c.suffix_limit = 0;
        auto r = run_case("reversed_slot_eager", c, {mk_step(2)}, {}, [](Replay &rp) {
            rp.eng[2].slots[0].seq.slot = 1;
            rp.eng[2].slots[1].seq.slot = 0;
        });
        const auto &o = r[0];
        if (!gated_arm()) {
            /* Real allgather makes the two peers time out (4) where d269's
             * partial GatherBar let them continue (0); rank2 still fails 9. */
            CHECK(o.st.status[2] == 9 && o.st.entries[2] == 0,
                  "orig reversed-slot rank2 status/entries %u/%u", o.st.status[2], o.st.entries[2]);
        } else {
            CHECK(o.st.status[0] == 9 && o.st.status[1] == 9 && o.st.status[2] == 9,
                  "gated reversed-slot status %u/%u/%u", o.st.status[0], o.st.status[1],
                  o.st.status[2]);
            CHECK(o.st.entries[0] == 0 && o.st.entries[1] == 0 && o.st.entries[2] == 0,
                  "gated reversed-slot entries %u/%u/%u", o.st.entries[0], o.st.entries[1],
                  o.st.entries[2]);
        }
    }
    {
        ScenarioCfg c = base_cfg(2, 2, 0);
        StepInput in = mk_step(2);
        in.anchor_rank = 2; in.anchor_slot = 0; in.anchor_xor = 0x5a5a;
        auto r = run_case("mismatch_anchor", c, {in});
        const auto &o = r[0];
        if (gated_arm()) {
            CHECK(o.st.status[0] == 9 && o.st.status[1] == 9 && o.st.status[2] == 9,
                  "mismatch status %u/%u/%u", o.st.status[0], o.st.status[1], o.st.status[2]);
            CHECK(o.st.entries[0] == 0 && o.st.entries[1] == 0 && o.st.entries[2] == 0,
                  "mismatch entries %u/%u/%u", o.st.entries[0], o.st.entries[1], o.st.entries[2]);
            CHECK(o.cb[0] == 0 && o.cb[1] == 0 && o.cb[2] == 0, "mismatch cb %u/%u/%u", o.cb[0],
                  o.cb[1], o.cb[2]);
        }
    }
    {
        // Preserve known original 0/0/9 late local error (d269 report): all group
        // collectives complete, then rank2 returns 9 after data; peers commit/callback.
        ScenarioCfg c = base_cfg(2, 2, 0);
        StepInput in = mk_step(2);
        in.late_error_rank2 = true;
        auto r = run_case("late_local_error", c, {in});
        const auto &o = r[0];
        if (!gated_arm()) {
            CHECK(o.st.status[0] == 0 && o.st.status[1] == 0 && o.st.status[2] == 9,
                  "orig late-local-error status %u/%u/%u", o.st.status[0], o.st.status[1],
                  o.st.status[2]);
            CHECK(o.st.entries[0] == 1 && o.st.entries[1] == 1 && o.st.entries[2] == 1,
                  "orig late-local-error entries %u/%u/%u", o.st.entries[0], o.st.entries[1],
                  o.st.entries[2]);
            CHECK(o.cb[0] > 0 && o.cb[1] > 0 && o.cb[2] == 0,
                  "orig late-local-error callbacks %u/%u/%u", o.cb[0], o.cb[1], o.cb[2]);
        } else {
            CHECK(o.st.status[0] == 9 && o.st.status[1] == 9 && o.st.status[2] == 9,
                  "gated late-local-error status %u/%u/%u", o.st.status[0], o.st.status[1],
                  o.st.status[2]);
            CHECK(o.st.entries[0] == 1 && o.st.entries[1] == 1 && o.st.entries[2] == 1,
                  "gated late-local-error entries %u/%u/%u", o.st.entries[0], o.st.entries[1],
                  o.st.entries[2]);
            CHECK(o.cb[0] == 0 && o.cb[1] == 0 && o.cb[2] == 0,
                  "gated late-local-error callbacks %u/%u/%u", o.cb[0], o.cb[1], o.cb[2]);
        }
    }
    {
        ScenarioCfg c = base_cfg(2, 2, 0);
        auto r = run_case("empty_group_integrated", c, {mk_step(2)}, {}, [](Replay &rp) {
            for (unsigned si = 0; si < rp.cfg.S; ++si) rp.eng[2].slots[si].seq.finished = true;
        });
        const auto &o = r[0];
        if (gated_arm()) {
            CHECK(o.st.status[0] == 9 && o.st.status[1] == 9 && o.st.status[2] == 9,
                  "empty integrated status %u/%u/%u", o.st.status[0], o.st.status[1],
                  o.st.status[2]);
            CHECK(o.st.entries[0] == 0 && o.st.entries[1] == 0 && o.st.entries[2] == 0,
                  "empty integrated entries %u/%u/%u", o.st.entries[0], o.st.entries[1],
                  o.st.entries[2]);
            CHECK(o.cb[0] == 0 && o.cb[1] == 0 && o.cb[2] == 0, "empty integrated cb %u/%u/%u",
                  o.cb[0], o.cb[1], o.cb[2]);
        }
    }
#ifdef D325_GATE
    direct_empty_group_tests();
#endif

    // ---- fault matrix ----
    auto F = [](const std::string &match, int rank, int type, int phase = -1, int ordinal = -1,
                int skip = 0, int remaining = 1, int channel = -1) {
        D325Fault f;
        f.match = match; f.channel = channel; f.rank = rank; f.type = type;
        f.phase = phase; f.ordinal = ordinal; f.skip = skip; f.remaining = remaining;
        return f;
    };
    ScenarioCfg def = base_cfg(2, 2, 0);
    // Gate group admission (before group work).
    {
        auto r = run_case("asym_gate_group", def, {mk_step(2)},
                          {F("gate.group*", 2, D325_FT_ASYM_AFTER_DATA)});
        if (g_arm == "y23")
            CHECK(r[0].red && r[0].st.status[0] == 4 && r[0].st.entries[0] == 1 &&
                      r[0].st.entries[2] == 0,
                  "y23 asym gate-group work divergence");
        if (g_arm == "mb4")
            CHECK(!r[0].red && r[0].st.entries[0] == 0,
                  "mb4 asym gate-group header caught before body");
        if (g_arm == "orig")
            CHECK(r[0].st.status[0] == 0 && r[0].st.status[2] == 0,
                  "orig has no gate fault target");
    }
    {
        auto r = run_case("asym_gate_group_body", def, {mk_step(2)},
                          {F("gate.group.body", 2, D325_FT_ASYM_AFTER_DATA)});
        if (g_arm == "mb4")
            CHECK(r[0].red && r[0].st.status[0] == 4 && r[0].st.entries[0] == 1 &&
                      r[0].st.entries[2] == 0,
                  "mb4 asym gate-group body work divergence");
        else
            CHECK(r[0].st.status[0] == 0 && r[0].st.entries[0] == 1,
                  "non-mb4 no gate body target");
    }
    // Group-internal collectives before the terminal gate.
    {
        auto r = run_case("asym_packet", def, {mk_step(2)},
                          {F("packet", 2, D325_FT_ASYM_AFTER_DATA)});
        CHECK(r[0].st.status[0] == 4 && r[0].st.status[1] == 4 && r[0].st.status[2] == 4 &&
                  r[0].cb[0] == 0 && !r[0].red,
              "asym-packet should fail-stop before callbacks");
    }
    {
        auto r = run_case("asym_agree", def, {mk_step(2)},
                          {F("agree.sel", 2, D325_FT_ASYM_AFTER_DATA)});
        CHECK(r[0].st.status[0] == 4 && r[0].st.status[1] == 4 && r[0].st.status[2] == 4 &&
                  r[0].cb[0] == 0 && !r[0].red,
              "asym-agree should fail-stop before callbacks");
    }
    {
        auto r = run_case("asym_hybrid", def, {mk_step(2)},
                          {F("hybrid", 2, D325_FT_ASYM_AFTER_DATA)});
        if (gated_arm()) {
            CHECK(r[0].st.status[0] == 4 && r[0].st.status[1] == 4 && r[0].st.status[2] == 4 &&
                      r[0].cb[0] == 0 && !r[0].red,
                  "gated asym-hybrid should fail-stop before callbacks");
        } else {
            CHECK(r[0].st.status[0] == 0 && r[0].st.status[2] == 4 && r[0].cb[0] > 0 &&
                      r[0].cb[2] == 0 && r[0].red,
                  "orig asym-hybrid leaves peers committed");
        }
    }
    // Final collective: resolve terminal gate before verification/callbacks.
    {
        auto r = run_case("asym_terminal_resolve", def, {mk_step(2)},
                          {F("gate.terminal*", 2, D325_FT_ASYM_AFTER_DATA, 1, 1)});
        if (gated_arm()) {
            CHECK(r[0].st.status[0] == 0 && r[0].st.status[1] == 0 && r[0].st.status[2] == 4,
                  "asym terminal resolve status %u/%u/%u", r[0].st.status[0],
                  r[0].st.status[1], r[0].st.status[2]);
            CHECK(r[0].cb[0] > 0 && r[0].cb[1] > 0 && r[0].cb[2] == 0,
                  "asym terminal resolve cb %u/%u/%u", r[0].cb[0], r[0].cb[1], r[0].cb[2]);
            CHECK(!r[0].state_eq, "asym terminal resolve state should diverge");
            CHECK(r[0].red, "asym terminal resolve should be red");
        }
    }
    {
        auto r = run_case("asym_terminal_resolve_rank0", def, {mk_step(2)},
                          {F("gate.terminal*", 0, D325_FT_ASYM_AFTER_DATA, 1, 1)});
        if (gated_arm()) {
            CHECK(r[0].st.status[0] == 4 && r[0].st.status[1] == 0 && r[0].st.status[2] == 0,
                  "asym terminal rank0 status %u/%u/%u", r[0].st.status[0],
                  r[0].st.status[1], r[0].st.status[2]);
            CHECK(r[0].cb[0] == 0 && r[0].cb[1] > 0 && r[0].cb[2] > 0,
                  "asym terminal rank0 cb %u/%u/%u", r[0].cb[0], r[0].cb[1], r[0].cb[2]);
            CHECK(r[0].red, "asym terminal rank0 should be red");
        }
    }
    {
        auto r = run_case("asym_terminal_resolve_retry", def, {mk_step(2), mk_step(2)},
                          {F("gate.terminal*", 2, D325_FT_ASYM_AFTER_DATA, 1, 1)});
        if (gated_arm()) {
            CHECK(r[0].red && r[1].red, "asym terminal retry should stay red");
            CHECK(r[1].st.status[0] == 4 && r[1].st.status[1] == 4 &&
                      r[1].st.status[2] == 4 && !r[1].state_eq,
                  "asym terminal retry step2 status/state");
        }
    }
    // Propose terminal gate (runs after previous step callbacks in production).
    {
        auto r = run_case("asym_propose_terminal_retry", def, {mk_step(2), mk_step(2)},
                          {F("gate.terminal*", 2, D325_FT_ASYM_AFTER_DATA, 0, 0)});
        if (gated_arm()) {
            CHECK(r[0].first_div.find("status=0/0/4") != std::string::npos,
                  "propose terminal first_div %s", r[0].first_div.c_str());
            CHECK(r[0].cb[0] == 0 && r[0].cb[1] == 0 && r[0].cb[2] == 0,
                  "propose terminal callbacks %u/%u/%u", r[0].cb[0], r[0].cb[1], r[0].cb[2]);
            CHECK(r[1].st.status[0] == 4 && r[1].st.status[1] == 4 &&
                      r[1].st.status[2] == 4,
                  "propose terminal retry step2 status %u/%u/%u", r[1].st.status[0],
                  r[1].st.status[1], r[1].st.status[2]);
        }
    }
    {
        auto r = run_case("asym_propose_terminal_after_cb_retry", def,
                          {mk_step(2), mk_step(2)},
                          {F("gate.terminal*", 2, D325_FT_ASYM_AFTER_DATA, 0, 0, 1, 1)});
        if (gated_arm()) {
            CHECK(r[0].st.status[0] == 0 && r[0].cb[0] > 0 && r[0].cb_eq,
                  "propose-after-cb step1 clean");
            CHECK(r[1].st.status[0] == 4 && r[1].st.status[1] == 4 &&
                      r[1].st.status[2] == 4 && r[1].cb[0] == 0,
                  "propose-after-cb step2 status/cb");
        }
    }
    // Late DMA completion: target observes peer data after deadline; peers succeed.
    run_case("late_dma_gate_group", def, {mk_step(2)},
             {F("gate.group*", 2, D325_FT_LATE_DMA)});
    {
        auto r = run_case("late_dma_terminal_resolve_retry", def, {mk_step(2), mk_step(2)},
                          {F("gate.terminal*", 2, D325_FT_LATE_DMA, 1, 1)});
        if (gated_arm()) {
            CHECK(r[0].st.status[0] == 0 && r[0].st.status[1] == 0 &&
                      r[0].st.status[2] == 4,
                  "late terminal status %u/%u/%u", r[0].st.status[0], r[0].st.status[1],
                  r[0].st.status[2]);
            CHECK(r[0].cb[0] > 0 && r[0].cb[2] == 0 && !r[0].state_eq && r[0].red,
                  "late terminal commit divergence");
            CHECK(r[1].red && !r[1].state_eq, "late terminal retry stays divergent");
        }
    }
    // Aborted group before/after data, and launch timeout (bounded fail-stop).
    {
        auto r = run_case("abort_gate_group_before_retry", def, {mk_step(2), mk_step(2)},
                          {F("gate.group*", 2, D325_FT_ABORT_BEFORE)});
        if (gated_arm()) {
            for (const auto &o : r)
                CHECK(o.st.status[0] == 4 && o.st.status[1] == 4 && o.st.status[2] == 4 &&
                          o.st.entries[0] == 0 && o.cb[0] == 0 && !o.red,
                      "abort-before should be bounded fail-stop");
        }
    }
    {
        auto r = run_case("abort_gate_group_after", def, {mk_step(2)},
                          {F("gate.group*", 2, D325_FT_ABORT_AFTER)});
        if (g_arm == "y23")
            CHECK(r[0].red && r[0].st.entries[0] == 1 && r[0].st.entries[2] == 0,
                  "y23 abort-after gate work divergence");
        if (g_arm == "mb4")
            CHECK(!r[0].red && r[0].st.entries[0] == 0,
                  "mb4 abort-after header caught before body");
    }
    {
        auto r = run_case("launch_timeout_gate_group_retry", def, {mk_step(2), mk_step(2)},
                          {F("gate.group*", 2, D325_FT_LAUNCH_TIMEOUT)});
        if (gated_arm()) {
            for (const auto &o : r)
                CHECK(o.st.status[0] == 4 && o.st.status[1] == 4 && o.st.status[2] == 4 &&
                          o.st.entries[0] == 0 && o.cb[0] == 0 && !o.red,
                      "launch timeout should be bounded fail-stop");
        }
    }
    {
        auto r = run_case("abort_hybrid_before", def, {mk_step(2)},
                          {F("hybrid", 2, D325_FT_ABORT_BEFORE)});
        CHECK(r[0].st.status[0] == 4 && r[0].st.status[1] == 4 && r[0].st.status[2] == 4 &&
                  r[0].st.entries[0] == 1 && r[0].cb[0] == 0 && !r[0].red,
              "abort-hybrid-before bounded fail-stop");
    }

    std::printf("digest=%016llx checks=%d failures=%d\n", (unsigned long long)g_digest, g_checks,
                g_fails);
    return g_fails ? 1 : 0;
}
