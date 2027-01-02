#include "dspine2_group_gate.hpp"

#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <thread>

using namespace hmrt;

struct GateBitReader {
    const uint32_t *w;
    uint32_t bit = 0;
    uint64_t get(unsigned bits) {
        uint64_t v = 0;
        unsigned done = 0;
        while (done < bits) {
            const uint32_t wi = bit >> 5;
            const uint32_t off = bit & 31u;
            const unsigned take = std::min(bits - done, 32u - off);
            const uint32_t mask = take == 32u ? 0xffffffffu : ((uint32_t(1) << take) - 1u);
            v |= uint64_t((w[wi] >> off) & mask) << done;
            done += take;
            bit += take;
        }
        return v;
    }
};

static int g_checks = 0, g_fails = 0;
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

struct Wire {
    static constexpr unsigned kRing = 64;
    struct Buf {
        uint64_t round = UINT64_MAX;
        size_t bytes = 0;
        unsigned mask = 0;
        std::vector<uint8_t> data;
    };
    std::mutex m;
    std::condition_variable cv;
    Buf ag[3][kRing];
    uint64_t next[3]{};
    size_t rounds[3]{}, bytes[3]{};
    bool fatal = false;
    void reset() {
        std::lock_guard<std::mutex> lk(m);
        for (int r = 0; r < 3; ++r) {
            for (auto &b : ag[r]) b = Buf{};
            next[r] = rounds[r] = bytes[r] = 0;
        }
        fatal = false;
    }
};
static Wire g_wire;

namespace hmrt {
hm_engine_status_t allgather_equal_bytes(Engine &e, const void *local_src,
                                         size_t per_rank_bytes, void *dst_3x) {
    if (!local_src || !dst_3x || !per_rank_bytes ||
        per_rank_bytes * 3u > HM_RDMA_MAX_PAYLOAD_BYTES)
        return HM_ENGINE_E_PROTOCOL;
    Wire &f = g_wire;
    std::unique_lock<std::mutex> lk(f.m);
    const unsigned me = e.cfg.rank;
    if (f.fatal) return HM_ENGINE_E_RDMA;
    const uint64_t round = f.next[me];
    for (unsigned r = 0; r < 3; ++r) {
        if (r == me) continue;
        const auto &b = f.ag[r][round % Wire::kRing];
        if (b.round == round && b.bytes != per_rank_bytes) {
            f.fatal = true;
            f.cv.notify_all();
            return HM_ENGINE_E_RDMA;
        }
    }
    auto &box = f.ag[me][round % Wire::kRing];
    box.round = round;
    box.bytes = per_rank_bytes;
    box.mask = 7;
    box.data.assign(static_cast<const uint8_t *>(local_src),
                    static_cast<const uint8_t *>(local_src) + per_rank_bytes);
    f.next[me] = round + 1;
    f.rounds[me] += 1;
    f.bytes[me] += per_rank_bytes;
    f.cv.notify_all();
    for (;;) {
        if (f.fatal) return HM_ENGINE_E_RDMA;
        bool ready = true;
        for (unsigned r = 0; r < 3; ++r) {
            if (r == me) continue;
            const auto &b = f.ag[r][round % Wire::kRing];
            if (b.round != round || b.bytes != per_rank_bytes || !(b.mask & (1u << me))) {
                ready = false;
                break;
            }
        }
        if (ready) break;
        f.cv.wait(lk);
    }
    uint8_t *out = static_cast<uint8_t *>(dst_3x);
    for (unsigned r = 0; r < 3; ++r) {
        if (r == me) std::memcpy(out + size_t(r) * per_rank_bytes, local_src, per_rank_bytes);
        else std::memcpy(out + size_t(r) * per_rank_bytes,
                         f.ag[r][round % Wire::kRing].data.data(), per_rank_bytes);
    }
    return HM_ENGINE_OK;
}
} // namespace hmrt

static void run3(const std::function<void(int)> &fn) {
    std::thread t[3];
    for (int r = 0; r < 3; ++r) t[r] = std::thread([&, r] { fn(r); });
    for (int r = 0; r < 3; ++r) t[r].join();
}

/* Exact copy of D269 corrected 1184 B encoder for comparison. */
static void ref_encode(uint32_t *w, const Engine &e, const Dspine2GroupGate &gate, uint32_t kind,
                       hm_engine_status_t status, const Dspine2GateSlot *slots, uint32_t bs,
                       uint32_t rows, bool greedy, uint32_t active,
                       const Dspine2DraftBudget *budget, bool custom_runner) {
    std::memset(w, 0, 296u * sizeof(uint32_t));
    w[0] = 0x484d4732u;
    w[1] = uint32_t(status);
    w[2] = gate.ordinal;
    w[3] = uint32_t(gate.step);
    w[4] = uint32_t(gate.step >> 32);
    w[5] = gate.phase | (uint32_t(custom_runner) << 8) | (HM_RDMA_WORLD_SIZE << 16);
    w[21] = kind;
    if (kind != 1u || status != HM_ENGINE_OK || !bs) return;
    uint32_t max_count = 0;
    for (uint32_t i = 0; i < bs; ++i) max_count = std::max(max_count, slots[i].count);
    w[6] = bs;
    w[7] = rows;
    w[8] = uint32_t(greedy) | (max_count << 8);
    w[9] = active;
    if (budget) {
        w[10] = budget->global_room;
        w[11] = budget->hybrid_used;
        w[12] = budget->hybrid_reserved;
        w[13] = uint32_t(budget->has_slot_limits);
    }
    w[14] = e.suffix_limit;
    w[15] = e.suffix_min;
    w[16] = std::bit_cast<uint32_t>(e.dspine2_min_cum_prob);
    w[17] = uint32_t(e.adaptive) | (uint32_t(e.rdma_zero_copy) << 1) |
            (uint32_t(e.pipe != nullptr) << 2) | (uint32_t(e.tier1_fusions) << 3) |
            (uint32_t(e.fabric.connected) << 4) | (uint32_t(bool(e.w.dspine2)) << 5) |
            (uint32_t(e.dspine2_k) << 8) | (uint32_t(e.spec_multi_k) << 16) |
            (uint32_t(e.spec_max_active) << 24);
    w[18] = uint32_t(e.w.head_rows <= 65536u) |
            (uint32_t(e.w.head_off <= uint32_t(kVocab)) << 1) |
            (uint32_t(e.w.head_off <= uint32_t(kVocab) &&
                      e.w.head_rows <= uint32_t(kVocab) - e.w.head_off)
             << 2);
    w[20] = bs * 17u;
    for (uint32_t i = 0; i < bs; ++i) {
        uint32_t *o = w + 24u + size_t(i) * 17u;
        const auto &x = slots[i];
        if (!x.seq) continue;
        const auto &s = *x.seq;
        o[0] = s.seq_id;
        o[1] = (x.slot & 0xffu) | ((x.count & 0xffu) << 8) | (uint32_t(x.previous) << 16) |
               (uint32_t(x.picks) << 17) | ((x.slot_max_drafts & 0x3ffu) << 18);
        o[2] = x.pos;
        o[3] = x.anchor;
        o[4] = std::bit_cast<uint32_t>(s.sp.temperature);
        o[5] = std::bit_cast<uint32_t>(s.sp.top_p);
        o[6] = s.sp.top_k;
        o[7] = uint32_t(s.sp.seed);
        o[8] = uint32_t(s.sp.seed >> 32);
        o[9] = s.sp.max_tokens;
        o[10] = s.sp.eos_token_id;
        o[11] = s.sp.flags;
        o[12] = s.pending_draft_count;
        o[13] = s.processed;
        o[14] = s.emitted;
        o[15] = uint32_t(s.suffix_hit) | (uint32_t(s.backed_off()) << 1) |
                (uint32_t(s.finished) << 2) | (uint32_t(s.active) << 3) |
                (uint32_t(s.dfly_prev_valid) << 4);
        o[16] = s.dfly_prev_pos;
    }
}

int main() {
    std::printf("d321 packing/mutation test (mock runtime, explicit-bool w.dspine2)\n");
    Engine ce[3];
    for (int r = 0; r < 3; ++r) ce[r].cfg.rank = unsigned(r);
    SeqState seqs[16]{};
    for (int i = 0; i < 16; ++i) {
        seqs[i].seq_id = uint32_t(i + 1);
        seqs[i].slot = i;
        seqs[i].active = true;
        seqs[i].processed = 409600u + uint32_t(i);
        seqs[i].emitted = 1000u + uint32_t(i);
        seqs[i].sp.temperature = 0.7f;
        seqs[i].sp.top_p = 0.95f;
        seqs[i].sp.top_k = 40;
        seqs[i].sp.seed = 0x123456789abcdef0ULL + uint64_t(i);
        seqs[i].sp.max_tokens = 8192;
        seqs[i].sp.eos_token_id = 1;
        seqs[i].sp.flags = 1;
        seqs[i].pending_draft_count = 1;
        seqs[i].dfly_prev_pos = 123u + uint32_t(i);
        seqs[i].dfly_prev_valid = false;
        seqs[i].suffix_hit = (i & 1) != 0;
        seqs[i].finished = false;
        seqs[i].ema_accept = 2.5f;
        seqs[i].reject_streak = 0;
    }
    Dspine2GateSlot base[16];
    Dspine2DraftBudget budget{};
    budget.global_room = 500;
    budget.hybrid_used = 6;
    budget.hybrid_reserved = 24;
    budget.has_slot_limits = true;
    for (uint32_t i = 0; i < 16; ++i) {
        base[i] = {&seqs[i], 2u + (i % 3u), 77u + i, i, seqs[i].processed, true, true, i};
        budget.slot_max_drafts[i] = i + 1u;
    }
    Dspine2GroupGate gate;
    gate.step = 0x1122334455667788ULL;
    gate.phase = 0;

    /* 1. Compact decoder bit-exact against source for in-range n>3 groups. */
    for (uint32_t bs : {1u, 2u, 4u, 8u, 16u}) {
        Dspine2GroupGate gg = gate;
        uint32_t rows = bs * 8u;
        uint32_t cmp[kDspine2GateWords];
        dspine2_gate_compact(cmp, ce[0], gg, 1u, HM_ENGINE_OK, base, bs, rows, true, 6u, &budget,
                             false);
        CHECK((cmp[1] & 1u) == 0u, "in-range bs=%u unexpectedly wide", bs);
        GateBitReader br{cmp};
        CHECK(br.get(32) == 0u && br.get(1) == 0u, "bs=%u header status/wide", bs);
        CHECK(br.get(16) == gg.ordinal, "ordinal");
        CHECK(br.get(64) == gg.step, "step");
        CHECK(br.get(1) == gg.phase, "phase");
        CHECK(br.get(1) == 0, "custom");
        CHECK(br.get(8) == HM_RDMA_WORLD_SIZE, "world");
        CHECK(br.get(2) == 1u, "kind");
        CHECK(br.get(5) == bs, "bs");
        CHECK(br.get(16) == rows, "rows");
        CHECK(br.get(1) == 1u, "greedy");
        uint32_t mc = 0;
        for (uint32_t i = 0; i < bs; ++i) mc = std::max(mc, base[i].count);
        CHECK(br.get(4) == mc, "max_count");
        CHECK(br.get(9) == 6u, "active");
        CHECK(br.get(10) == budget.global_room, "global_room");
        CHECK(br.get(10) == budget.hybrid_used, "hybrid_used");
        CHECK(br.get(10) == budget.hybrid_reserved, "hybrid_reserved");
        CHECK(br.get(1) == uint32_t(budget.has_slot_limits), "has_slot_limits");
        CHECK(br.get(10) == ce[0].suffix_limit, "suffix_limit");
        CHECK(br.get(4) == ce[0].suffix_min, "suffix_min");
        CHECK(br.get(32) == std::bit_cast<uint32_t>(ce[0].dspine2_min_cum_prob), "min_cum");
        CHECK(br.get(1) == 1u && br.get(1) == 1u && br.get(1) == 0u && br.get(1) == 0u &&
                  br.get(1) == 1u && br.get(1) == 1u,
              "flags bools");
        CHECK(br.get(4) == ce[0].dspine2_k && br.get(4) == ce[0].spec_multi_k &&
                  br.get(9) == ce[0].spec_max_active,
              "config");
        CHECK(br.get(1) == 1u && br.get(1) == 1u && br.get(1) == 1u, "head predicates");
        for (uint32_t i = 0; i < 16; ++i) {
            if (i >= bs) {
                for (unsigned q = 0; q < kDspine2GateSlotBits; q += 32) {
                    unsigned take = std::min(32u, kDspine2GateSlotBits - q);
                    CHECK(br.get(take) == 0u, "pad lane %u nonzero", i);
                }
                continue;
            }
            const auto &x = base[i];
            const auto &s = *x.seq;
            CHECK(br.get(32) == s.seq_id, "seq_id");
            CHECK(br.get(8) == x.slot, "slot");
            CHECK(br.get(4) == x.count, "count");
            CHECK(br.get(1) == uint32_t(x.previous), "prev");
            CHECK(br.get(1) == uint32_t(x.picks), "picks");
            CHECK(br.get(4) == x.slot_max_drafts, "slot_max");
            CHECK(br.get(20) == x.pos, "pos");
            CHECK(br.get(17) == x.anchor, "anchor");
            CHECK(br.get(32) == std::bit_cast<uint32_t>(s.sp.temperature), "temp");
            CHECK(br.get(32) == std::bit_cast<uint32_t>(s.sp.top_p), "top_p");
            CHECK(br.get(32) == s.sp.top_k, "top_k");
            CHECK(br.get(64) == s.sp.seed, "seed");
            CHECK(br.get(32) == s.sp.max_tokens, "max_tokens");
            CHECK(br.get(32) == s.sp.eos_token_id, "eos");
            CHECK(br.get(32) == s.sp.flags, "sp.flags");
            CHECK(br.get(10) == s.pending_draft_count, "pending");
            CHECK(br.get(21) == s.processed, "processed");
            CHECK(br.get(21) == s.emitted, "emitted");
            uint32_t fl = uint32_t(s.suffix_hit) | (uint32_t(s.backed_off()) << 1) |
                          (uint32_t(s.finished) << 2) | (uint32_t(s.active) << 3) |
                          (uint32_t(s.dfly_prev_valid) << 4);
            CHECK(br.get(5) == fl, "slot flags");
            CHECK(br.get(21) == s.dfly_prev_pos, "dfly_pos");
        }
        CHECK(br.get(kDspine2GateBits % 32u) == 0u, "padding bits zero bs=%u", bs);
    }

    /* 2. Ordinary n>3 admit controls: bs=4/8/16 one round, 876 B/rank. */
    for (uint32_t bs : {4u, 8u, 16u}) {
        g_wire.reset();
        std::array<Dspine2GroupGate, 3> g{};
        std::array<std::array<SeqState, 16>, 3> sx{};
        std::array<std::array<Dspine2GateSlot, 16>, 3> sl{};
        std::array<Engine, 3> e{};
        for (int r = 0; r < 3; ++r) {
            e[r] = ce[0];
            e[r].cfg.rank = unsigned(r);
            for (uint32_t i = 0; i < 16; ++i) {
                sx[r][i] = seqs[i];
                e[r].slot_seq.push_back(&sx[r][i]);
                sl[r][i] = {&sx[r][i], base[i].count, base[i].anchor, i, base[i].pos, true, true,
                            i};
            }
        }
        std::array<hm_engine_status_t, 3> st{};
        run3([&](int r) {
            st[r] = dspine2_group_admit(e[r], g[r], {sl[r].data(), bs}, bs * 8u, true, 6u, &budget,
                                        false, HM_ENGINE_OK);
        });
        CHECK(st[0] == 0 && st[1] == 0 && st[2] == 0, "admit bs=%u statuses", bs);
        CHECK(g[0].rounds == 1 && g_wire.rounds[0] == 1 && g_wire.bytes[0] == 876,
              "admit bs=%u rounds/bytes", bs);
        CHECK(g[0].ordinal == 1 && g[1].ordinal == 1 && g[2].ordinal == 1, "ordinal bs=%u", bs);
    }

    /* 3. Terminal error precedence and kind mismatch (one round, atomic decision). */
    {
        g_wire.reset();
        std::array<Dspine2GroupGate, 3> g{};
        for (int r = 0; r < 3; ++r) g[r].step = 9;
        std::array<hm_engine_status_t, 3> st{};
        run3([&](int r) {
            st[r] = dspine2_group_close(ce[r], g[r], r == 1 ? HM_ENGINE_E_CAPACITY : HM_ENGINE_OK);
        });
        CHECK(st[0] == 7 && st[1] == 7 && st[2] == 7, "terminal precedence %u/%u/%u",
              unsigned(st[0]), unsigned(st[1]), unsigned(st[2]));
        CHECK(g_wire.rounds[0] == 1 && g_wire.bytes[0] == 876, "terminal bytes/rounds");
    }
    {
        g_wire.reset();
        std::array<Dspine2GroupGate, 3> gm{};
        for (int r = 0; r < 3; ++r) gm[r].step = 9;
        Dspine2GateSlot one{&seqs[0], 1, 77, 0, 16, false, false, 0};
        std::array<hm_engine_status_t, 3> st{};
        run3([&](int r) {
            st[r] = r == 2 ? dspine2_group_admit(ce[r], gm[r], {&one, 1}, 8u, true, 1u, nullptr,
                                                 false, HM_ENGINE_OK)
                           : dspine2_group_close(ce[r], gm[r], HM_ENGINE_OK);
        });
        CHECK(st[0] == 9 && st[1] == 9 && st[2] == 9, "kind mismatch %u/%u/%u", unsigned(st[0]),
              unsigned(st[1]), unsigned(st[2]));
        CHECK(g_wire.rounds[0] == 1, "kind mismatch rounds");
    }

    /* 4. Mutation of every live field: compact bytes differ; gate returns 9/9/9 at same ordinal. */
    using MutFn = std::function<void(Engine &, Dspine2GroupGate &, Dspine2DraftBudget &,
                                     Dspine2GateSlot *, bool &, uint32_t &, uint32_t &,
                                     uint32_t &)>;
    auto run_mut = [&](const char *name, uint32_t bs, const MutFn &mut) {
        auto build = [&](bool mutate, Engine &e, Dspine2GroupGate &g, Dspine2DraftBudget &b,
                         std::array<SeqState, 16> &sx, std::array<Dspine2GateSlot, 16> &s,
                         uint32_t &rows, bool &greedy, uint32_t &active, uint32_t &custom) {
            e = ce[0];
            e.cfg.rank = 2;
            g = gate;
            b = budget;
            e.slot_seq.clear();
            for (int i = 0; i < 16; ++i) {
                sx[i] = seqs[i];
                e.slot_seq.push_back(&sx[i]);
                s[i] = base[i];
                s[i].seq = &sx[i];
            }
            rows = bs * 8u;
            greedy = true;
            active = 6u;
            custom = 0u;
            if (mutate) mut(e, g, b, s.data(), greedy, rows, active, custom);
        };
        /* Wire run: all 3 ranks publish; rank2 carries mutation. */
        g_wire.reset();
        std::array<Engine, 3> e{};
        std::array<Dspine2GroupGate, 3> g{};
        std::array<Dspine2DraftBudget, 3> b{};
        std::array<std::array<SeqState, 16>, 3> sx{};
        std::array<std::array<Dspine2GateSlot, 16>, 3> s{};
        std::array<uint32_t, 3> rows{}, active{}, custom{};
        std::array<bool, 3> greedy{};
        for (int r = 0; r < 3; ++r) {
            build(r == 2, e[r], g[r], b[r], sx[r], s[r], rows[r], greedy[r], active[r], custom[r]);
            e[r].cfg.rank = unsigned(r);
            g[r].rounds = 0;
        }
        std::array<hm_engine_status_t, 3> st{};
        run3([&](int r) {
            st[r] = dspine2_group_publish(e[r], g[r], s[r].data(), bs, rows[r], greedy[r],
                                          active[r], &b[r], custom[r] != 0,
                                          kDspine2GateKindGroup, HM_ENGINE_OK);
        });
        CHECK(st[0] == 9 && st[1] == 9 && st[2] == 9, "mutation %s statuses %u/%u/%u", name,
              unsigned(st[0]), unsigned(st[1]), unsigned(st[2]));
        CHECK(g_wire.rounds[0] == 1, "mutation %s rounds %zu", name, g_wire.rounds[0]);
        CHECK(g[0].ordinal == 0 && g[1].ordinal == 0, "mutation %s ordinal", name);
        /* Direct bytes: base vs mutated compact and reference differ. */
        Engine e0{}, e2{};
        Dspine2GroupGate g0{}, g2{};
        Dspine2DraftBudget b0{}, b2{};
        std::array<SeqState, 16> sx0{}, sx2{};
        std::array<Dspine2GateSlot, 16> s0{}, s2{};
        uint32_t rows0 = 0, rows2 = 0, act0 = 0, act2 = 0, cus0 = 0, cus2 = 0;
        bool gr0 = false, gr2 = false;
        build(false, e0, g0, b0, sx0, s0, rows0, gr0, act0, cus0);
        build(true, e2, g2, b2, sx2, s2, rows2, gr2, act2, cus2);
        uint32_t c0[kDspine2GateWords], c2[kDspine2GateWords];
        dspine2_gate_compact(c0, e0, g0, 1u, HM_ENGINE_OK, s0.data(), bs, rows0, gr0, act0, &b0,
                             cus0 != 0);
        dspine2_gate_compact(c2, e2, g2, 1u, HM_ENGINE_OK, s2.data(), bs, rows2, gr2, act2, &b2,
                             cus2 != 0);
        CHECK(std::memcmp(c0, c2, kDspine2GateBytes) != 0, "mutation %s compact unchanged", name);
        uint32_t r0[296], r2[296];
        ref_encode(r0, e0, g0, 1u, HM_ENGINE_OK, s0.data(), bs, rows0, gr0, act0, &b0, cus0 != 0);
        ref_encode(r2, e2, g2, 1u, HM_ENGINE_OK, s2.data(), bs, rows2, gr2, act2, &b2, cus2 != 0);
        CHECK(std::memcmp(r0, r2, sizeof(r0)) != 0, "mutation %s ref unchanged", name);
    };

    run_mut("ordinal", 8, [](Engine &, Dspine2GroupGate &g, Dspine2DraftBudget &, Dspine2GateSlot *, bool &, uint32_t &, uint32_t &, uint32_t &) { g.ordinal ^= 1u; });
    run_mut("step", 8, [](Engine &, Dspine2GroupGate &g, Dspine2DraftBudget &, Dspine2GateSlot *, bool &, uint32_t &, uint32_t &, uint32_t &) { g.step ^= 1ull; });
    run_mut("phase", 8, [](Engine &, Dspine2GroupGate &g, Dspine2DraftBudget &, Dspine2GateSlot *, bool &, uint32_t &, uint32_t &, uint32_t &) { g.phase ^= 1u; });
    run_mut("custom", 8, [](Engine &, Dspine2GroupGate &, Dspine2DraftBudget &, Dspine2GateSlot *, bool &, uint32_t &, uint32_t &, uint32_t &c) { c = 1u; });
    run_mut("rows", 8, [](Engine &, Dspine2GroupGate &, Dspine2DraftBudget &, Dspine2GateSlot *, bool &, uint32_t &r, uint32_t &, uint32_t &) { r ^= 8u; });
    run_mut("greedy", 8, [](Engine &, Dspine2GroupGate &, Dspine2DraftBudget &, Dspine2GateSlot *, bool &g, uint32_t &, uint32_t &, uint32_t &) { g = !g; });
    run_mut("active", 8, [](Engine &, Dspine2GroupGate &, Dspine2DraftBudget &, Dspine2GateSlot *, bool &, uint32_t &, uint32_t &a, uint32_t &) { a ^= 1u; });
    run_mut("budget_room", 8, [](Engine &, Dspine2GroupGate &, Dspine2DraftBudget &b, Dspine2GateSlot *, bool &, uint32_t &, uint32_t &, uint32_t &) { b.global_room ^= 1u; });
    run_mut("budget_used", 8, [](Engine &, Dspine2GroupGate &, Dspine2DraftBudget &b, Dspine2GateSlot *, bool &, uint32_t &, uint32_t &, uint32_t &) { b.hybrid_used ^= 1u; });
    run_mut("budget_res", 8, [](Engine &, Dspine2GroupGate &, Dspine2DraftBudget &b, Dspine2GateSlot *, bool &, uint32_t &, uint32_t &, uint32_t &) { b.hybrid_reserved ^= 1u; });
    run_mut("budget_limits", 8, [](Engine &, Dspine2GroupGate &, Dspine2DraftBudget &b, Dspine2GateSlot *, bool &, uint32_t &, uint32_t &, uint32_t &) { b.has_slot_limits = !b.has_slot_limits; });
    run_mut("suffix_limit", 8, [](Engine &e, Dspine2GroupGate &, Dspine2DraftBudget &, Dspine2GateSlot *, bool &, uint32_t &, uint32_t &, uint32_t &) { e.suffix_limit ^= 1u; });
    run_mut("suffix_min", 8, [](Engine &e, Dspine2GroupGate &, Dspine2DraftBudget &, Dspine2GateSlot *, bool &, uint32_t &, uint32_t &, uint32_t &) { e.suffix_min ^= 1u; });
    run_mut("min_cum", 8, [](Engine &e, Dspine2GroupGate &, Dspine2DraftBudget &, Dspine2GateSlot *, bool &, uint32_t &, uint32_t &, uint32_t &) { e.dspine2_min_cum_prob = 0.31f; });
    run_mut("adaptive", 8, [](Engine &e, Dspine2GroupGate &, Dspine2DraftBudget &, Dspine2GateSlot *, bool &, uint32_t &, uint32_t &, uint32_t &) { e.adaptive = !e.adaptive; });
    run_mut("zero_copy", 8, [](Engine &e, Dspine2GroupGate &, Dspine2DraftBudget &, Dspine2GateSlot *, bool &, uint32_t &, uint32_t &, uint32_t &) { e.rdma_zero_copy = !e.rdma_zero_copy; });
    int pipe_sentinel = 0;
    run_mut("pipe", 8, [&](Engine &e, Dspine2GroupGate &, Dspine2DraftBudget &, Dspine2GateSlot *, bool &, uint32_t &, uint32_t &, uint32_t &) { e.pipe = &pipe_sentinel; });
    run_mut("tier1", 8, [](Engine &e, Dspine2GroupGate &, Dspine2DraftBudget &, Dspine2GateSlot *, bool &, uint32_t &, uint32_t &, uint32_t &) { e.tier1_fusions = !e.tier1_fusions; });
    run_mut("dspine2_k", 8, [](Engine &e, Dspine2GroupGate &, Dspine2DraftBudget &, Dspine2GateSlot *, bool &, uint32_t &, uint32_t &, uint32_t &) { e.dspine2_k ^= 1u; });
    run_mut("multi_k", 8, [](Engine &e, Dspine2GroupGate &, Dspine2DraftBudget &, Dspine2GateSlot *, bool &, uint32_t &, uint32_t &, uint32_t &) { e.spec_multi_k ^= 1u; });
    run_mut("max_active", 8, [](Engine &e, Dspine2GroupGate &, Dspine2DraftBudget &, Dspine2GateSlot *, bool &, uint32_t &, uint32_t &, uint32_t &) { e.spec_max_active ^= 1u; });
    run_mut("head0", 8, [](Engine &e, Dspine2GroupGate &, Dspine2DraftBudget &, Dspine2GateSlot *, bool &, uint32_t &, uint32_t &, uint32_t &) { e.w.head_rows = 70000u; });
    run_mut("head1", 8, [](Engine &e, Dspine2GroupGate &, Dspine2DraftBudget &, Dspine2GateSlot *, bool &, uint32_t &, uint32_t &, uint32_t &) { e.w.head_off = uint32_t(kVocab) + 1u; });
    run_mut("head2", 8, [](Engine &e, Dspine2GroupGate &, Dspine2DraftBudget &, Dspine2GateSlot *, bool &, uint32_t &, uint32_t &, uint32_t &) { e.w.head_off = uint32_t(kVocab) - 10u; e.w.head_rows = 20u; });
    run_mut("max_count", 8, [](Engine &, Dspine2GroupGate &, Dspine2DraftBudget &, Dspine2GateSlot *s, bool &, uint32_t &, uint32_t &, uint32_t &) { s[0].count = s[0].count == 8u ? 7u : s[0].count + 1u; });

    auto seq_mut = [&](const char *field, int lane, auto fn) {
        char nm[64];
        std::snprintf(nm, sizeof(nm), "%s@%d", field, lane);
        run_mut(nm, 8, [&, fn](Engine &, Dspine2GroupGate &, Dspine2DraftBudget &, Dspine2GateSlot *s,
                               bool &, uint32_t &, uint32_t &, uint32_t &) {
            fn(const_cast<SeqState &>(*s[lane].seq), s[lane]);
        });
    };
    seq_mut("seq_id", 0, [](SeqState &q, Dspine2GateSlot &) { q.seq_id ^= 1u; });
    seq_mut("slot", 0, [](SeqState &, Dspine2GateSlot &x) { x.slot ^= 1u; });
    seq_mut("count", 0, [](SeqState &, Dspine2GateSlot &x) { x.count = x.count == 8u ? 7u : x.count + 1u; });
    seq_mut("previous", 0, [](SeqState &, Dspine2GateSlot &x) { x.previous = !x.previous; });
    seq_mut("picks", 0, [](SeqState &, Dspine2GateSlot &x) { x.picks = !x.picks; });
    seq_mut("slot_max", 0, [](SeqState &, Dspine2GateSlot &x) { x.slot_max_drafts = 3u; });
    seq_mut("pos", 0, [](SeqState &, Dspine2GateSlot &x) { x.pos ^= 1u; });
    seq_mut("anchor", 0, [](SeqState &, Dspine2GateSlot &x) { x.anchor ^= 1u; });
    seq_mut("temperature", 0, [](SeqState &q, Dspine2GateSlot &) { q.sp.temperature = 0.5f; });
    seq_mut("top_p", 0, [](SeqState &q, Dspine2GateSlot &) { q.sp.top_p = 0.9f; });
    seq_mut("top_k", 0, [](SeqState &q, Dspine2GateSlot &) { q.sp.top_k ^= 1u; });
    seq_mut("seed", 0, [](SeqState &q, Dspine2GateSlot &) { q.sp.seed ^= 1ull; });
    seq_mut("max_tokens", 0, [](SeqState &q, Dspine2GateSlot &) { q.sp.max_tokens ^= 1u; });
    seq_mut("eos", 0, [](SeqState &q, Dspine2GateSlot &) { q.sp.eos_token_id ^= 1u; });
    seq_mut("sp_flags", 0, [](SeqState &q, Dspine2GateSlot &) { q.sp.flags ^= 1u; });
    seq_mut("pending", 0, [](SeqState &q, Dspine2GateSlot &) { q.pending_draft_count ^= 1u; });
    seq_mut("processed", 0, [](SeqState &q, Dspine2GateSlot &) { q.processed ^= 1u; });
    seq_mut("emitted", 0, [](SeqState &q, Dspine2GateSlot &) { q.emitted ^= 1u; });
    seq_mut("suffix_hit", 0, [](SeqState &q, Dspine2GateSlot &) { q.suffix_hit = !q.suffix_hit; });
    seq_mut("backed_off", 0, [](SeqState &q, Dspine2GateSlot &) { q.reject_streak = 3; });
    seq_mut("finished", 0, [](SeqState &q, Dspine2GateSlot &) { q.finished = !q.finished; });
    seq_mut("active", 0, [](SeqState &q, Dspine2GateSlot &) { q.active = !q.active; });
    seq_mut("dfly_valid", 0, [](SeqState &q, Dspine2GateSlot &) { q.dfly_prev_valid = !q.dfly_prev_valid; });
    seq_mut("dfly_pos", 0, [](SeqState &q, Dspine2GateSlot &) { q.dfly_prev_pos ^= 1u; });
    seq_mut("anchor", 6, [](SeqState &, Dspine2GateSlot &x) { x.anchor ^= 1u; });
    seq_mut("seed", 6, [](SeqState &q, Dspine2GateSlot &) { q.sp.seed ^= 1ull; });
    seq_mut("dfly_pos", 6, [](SeqState &q, Dspine2GateSlot &) { q.dfly_prev_pos ^= 1u; });

    /* 5. Exceptional/absent fields: overflow sets wide; exact fallback; fail closed. */
    auto wide_case = [&](uint32_t proc0, uint32_t proc1, uint32_t proc2, bool expect_ok) {
        g_wire.reset();
        std::array<Engine, 3> e{};
        std::array<Dspine2GroupGate, 3> g{};
        std::array<std::array<SeqState, 16>, 3> sx{};
        std::array<std::array<Dspine2GateSlot, 16>, 3> sl{};
        const uint32_t procs[3] = {proc0, proc1, proc2};
        for (int r = 0; r < 3; ++r) {
            e[r] = ce[0];
            e[r].cfg.rank = unsigned(r);
            for (uint32_t i = 0; i < 16; ++i) {
                sx[r][i] = seqs[i];
                sx[r][i].processed = procs[r] + i;
                e[r].slot_seq.push_back(&sx[r][i]);
                sl[r][i] = {&sx[r][i], base[i].count, base[i].anchor, i, procs[r] + i, true, true,
                            i};
            }
        }
        std::array<hm_engine_status_t, 3> st{};
        run3([&](int r) {
            st[r] = dspine2_group_admit(e[r], g[r], {sl[r].data(), 8u}, 64u, true, 6u, &budget,
                                        false, HM_ENGINE_OK);
        });
        if (expect_ok) {
            CHECK(st[0] == 0 && st[1] == 0 && st[2] == 0, "wide equal statuses %u/%u/%u",
                  unsigned(st[0]), unsigned(st[1]), unsigned(st[2]));
            CHECK(g[0].rounds == 2 && g_wire.rounds[0] == 2, "wide equal rounds %u/%zu",
                  g[0].rounds, g_wire.rounds[0]);
            CHECK(g_wire.bytes[0] == 876u + 1252u, "wide equal bytes %zu", g_wire.bytes[0]);
        } else {
            CHECK(st[0] == 9 && st[1] == 9 && st[2] == 9, "wide mismatch statuses %u/%u/%u",
                  unsigned(st[0]), unsigned(st[1]), unsigned(st[2]));
            CHECK(g_wire.rounds[0] == 2, "wide mismatch rounds %zu", g_wire.rounds[0]);
            CHECK(g[0].ordinal == 0, "wide mismatch ordinal");
        }
    };
    const uint32_t big = (1u << 21) + 5u;
    wide_case(big, big, big, true);
    wide_case(big, big, big + (1u << 21), false);
    /* One rank overflow only -> compact wide bit differs, reject in one round. */
    {
        g_wire.reset();
        std::array<Engine, 3> e{};
        std::array<Dspine2GroupGate, 3> g{};
        std::array<std::array<SeqState, 16>, 3> sx{};
        std::array<std::array<Dspine2GateSlot, 16>, 3> sl{};
        for (int r = 0; r < 3; ++r) {
            e[r] = ce[0];
            e[r].cfg.rank = unsigned(r);
            for (uint32_t i = 0; i < 16; ++i) {
                sx[r][i] = seqs[i];
                if (r == 2 && i == 0) sx[r][i].processed = big;
                e[r].slot_seq.push_back(&sx[r][i]);
                sl[r][i] = {&sx[r][i], base[i].count, base[i].anchor, i, base[i].pos, true, true,
                            i};
            }
        }
        std::array<hm_engine_status_t, 3> st{};
        run3([&](int r) {
            st[r] = dspine2_group_admit(e[r], g[r], {sl[r].data(), 8u}, 64u, true, 6u, &budget,
                                        false, HM_ENGINE_OK);
        });
        CHECK(st[0] == 9 && st[1] == 9 && st[2] == 9, "one-wide mismatch statuses");
        CHECK(g_wire.rounds[0] == 1 && g_wire.bytes[0] == 876, "one-wide mismatch rounds/bytes");
    }
    /* Null seq in group fails closed before lanes (one 876 B record). */
    {
        g_wire.reset();
        std::array<Dspine2GroupGate, 3> g{};
        Dspine2GateSlot bad[2] = {{&seqs[0], 1, 77, 0, 16, false, false, 0},
                                  {nullptr, 1, 78, 1, 17, false, false, 0}};
        std::array<hm_engine_status_t, 3> st{};
        run3([&](int r) {
            st[r] = dspine2_group_admit(ce[r], g[r], {bad, 2u}, 16u, true, 2u, nullptr, false,
                                        HM_ENGINE_OK);
        });
        CHECK(st[0] == 9 && st[1] == 9 && st[2] == 9, "null seq statuses");
        CHECK(g_wire.rounds[0] == 1 && g_wire.bytes[0] == 876, "null seq bytes/rounds");
    }
    /* Terminal/absent header fields: compact==ref semantics within compact range. */
    for (hm_engine_status_t stv : {HM_ENGINE_OK, HM_ENGINE_E_RDMA, HM_ENGINE_E_CAPACITY,
                                   HM_ENGINE_E_PROTOCOL, HM_ENGINE_E_NONFINITE}) {
        uint32_t ref[296], cmp[kDspine2GateWords];
        Dspine2GroupGate gg = gate;
        ref_encode(ref, ce[0], gg, 2u, stv, nullptr, 0, 0, false, 0, nullptr, false);
        dspine2_gate_compact(cmp, ce[0], gg, 2u, stv, nullptr, 0, 0, false, 0, nullptr, false);
        CHECK((cmp[1] & 1u) == 0u, "terminal status %u wide unexpected", unsigned(stv));
        GateBitReader br{cmp};
        CHECK(br.get(32) == uint32_t(stv), "terminal status");
        CHECK(br.get(1) == 0u, "terminal wide bit");
        CHECK(br.get(16) == gg.ordinal && br.get(64) == gg.step && br.get(1) == gg.phase &&
                  br.get(1) == 0u && br.get(8) == HM_RDMA_WORLD_SIZE && br.get(2) == 2u,
              "terminal header fields");
        {
            uint32_t left = kDspine2GateBits - br.bit;
            while (left) {
                const unsigned take = std::min(left, 32u);
                CHECK(br.get(take) == 0u, "terminal tail nonzero");
                left -= take;
            }
        }
        CHECK(ref[21] == 2u && cmp[kDspine2GateWords - 1] != UINT32_MAX, "terminal ref/cmp");
    }

    std::printf("d321 packing summary: checks=%d failures=%d compact_bytes=%zu wide_bytes=%zu "
                "ref_bytes=1184 compact_words=%u wide_words=%u\n",
                g_checks, g_fails, kDspine2GateBytes, kDspine2WideBytes, kDspine2GateWords,
                kDspine2WideWords);
    return g_fails ? 1 : 0;
}
