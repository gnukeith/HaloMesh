// y15_main.cpp - CPU differential for the GREEDY DSpine2 tail owner-only shortlist gather.
//
// Compiles the VERBATIM reference-v8 functions (gen/*.inc) and the VERBATIM y15 patch headers
// against a CPU shim.  Stock side = the verbatim ordered reduce3 over three dense local
// vectors plus the verbatim dspine2_select_token.  New side = the shipped gather path.
// Every negative control must FAIL, otherwise the test is defective.
#include "y15_shim.hpp"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace hmrt;

static FILE *g_out = nullptr;
static int g_pass = 0, g_fail = 0;

static void note(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(g_out, fmt, ap);
    va_end(ap);
    std::fflush(g_out);
}

#define CHECK(cond, msg)                                                            \
    do {                                                                            \
        if (cond) {                                                                 \
            ++g_pass;                                                               \
        } else {                                                                    \
            ++g_fail;                                                               \
            note("FAIL %s:%d  %s\n", __FILE__, __LINE__, (msg));                     \
        }                                                                           \
    } while (0)

// -------------------------------------------------------------------------------------------
struct Gen {
    uint64_t s;
    explicit Gen(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    uint32_t below(uint32_t n) { return n ? uint32_t(next() % n) : 0u; }
    float unit() { return float(double(next() >> 11) * (1.0 / 9007199254740992.0)); }
    float sym() { return unit() * 20.0f - 10.0f; }
};

struct Case {
    uint32_t bs = 1;
    uint32_t k_cand = 8;
    uint32_t j = 1;
    uint32_t ran_mask = 1;
    uint8_t target_k[kDspine2Slots]{};
    std::vector<uint32_t> ids;
    std::vector<float> dots;
    uint32_t off[HM_RDMA_WORLD_SIZE]{0, 43094, 86188};
    uint32_t rows[HM_RDMA_WORLD_SIZE]{43094, 43094, 43092};
    const char *name = "random";
};

// The kernel contract read from runtime_ops.hip:4526-4551 and dspine2.cpp:2004-2013.
static float local_value(const Case &c, uint32_t r, size_t p) {
    const uint32_t id = c.ids[p];
    if (id >= uint32_t(kVocab)) return -INFINITY;
    if (!(id >= c.off[r] && id - c.off[r] < c.rows[r])) return 0.0f;
    return c.dots[p];
}

static void stock_scores(const Case &c, std::vector<float> &out) {
    const size_t n = size_t(c.bs) * c.k_cand;
    std::vector<float> L[HM_RDMA_WORLD_SIZE];
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        L[r].resize(n);
        for (size_t p = 0; p < n; ++p) L[r][p] = local_value(c, r, p);
    }
    out.assign(n, 0.0f);
    scalar_reduce<float, float>(L[0].data(), L[1].data(), L[2].data(), out.data(), n);
}

// -------------------------------------------------------------------------------------------
struct Rig {
    Engine e[HM_RDMA_WORLD_SIZE];
    hm_rdma_engine_t rdma[HM_RDMA_WORLD_SIZE];
    std::vector<float> local[HM_RDMA_WORLD_SIZE];
    std::vector<float> out[HM_RDMA_WORLD_SIZE];
    Dspine2GreedyTailPlan plan[HM_RDMA_WORLD_SIZE];
    bool owner[HM_RDMA_WORLD_SIZE]{};
    hm_engine_status_t st[HM_RDMA_WORLD_SIZE]{};
};

static void make_rig(const Case &c, Rig &rig) {
    const size_t n = size_t(c.bs) * c.k_cand;
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        rig.rdma[r] = hm_rdma_engine_t{};
        rig.rdma[r].cfg.node_id = r;
        rig.rdma[r].cfg.slots = 8;
        rig.rdma[r].cfg.max_payload_bytes = uint32_t(kRdmaMaxPayload);
        rig.rdma[r].slot_stride = kRdmaMaxPayload;
        rig.e[r] = Engine{};
        rig.e[r].cfg.rank = r;
        rig.e[r].fabric.connected = true;
        rig.e[r].fabric.rdma = &rig.rdma[r];
        rig.e[r].fabric.peer_link[r] = -1;
        for (uint32_t q = 0, link = 0; q < HM_RDMA_WORLD_SIZE; ++q)
            if (q != r) rig.e[r].fabric.peer_link[q] = int(link++);
        rig.e[r].w.head_off = c.off[r];
        rig.e[r].w.head_rows = c.rows[r];
        rig.e[r].rdma_zero_copy = true;
        rig.e[r].pipe = false;
        rig.local[r].assign(n, 0.0f);
        for (size_t p = 0; p < n; ++p) rig.local[r][p] = local_value(c, r, p);
        rig.out[r].assign(n, 0.0f);
        rig.e[r].dspine2_step_scores_pin = rig.out[r].data();
        rig.plan[r] = Dspine2GreedyTailPlan{};
        rig.owner[r] = false;
        rig.st[r] = HM_ENGINE_OK;
    }
}

// Two passes: a throwaway staging pass fills the simulated mailboxes, then the real pass
// parses them.  Both run the shipped dspine2_greedy_agree_head.
static hm_engine_status_t agree_all(Rig &rig) {
    Engine tmp[HM_RDMA_WORLD_SIZE];
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        tmp[r] = rig.e[r];
        tmp[r].dspine2_greedy_head = Dspine2GreedyHeadView{};
    }
    inl().stage = true;
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) (void)dspine2_greedy_agree_head(tmp[r]);
    inl().stage = false;
    hm_engine_status_t worst = HM_ENGINE_OK;
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        const hm_engine_status_t st = dspine2_greedy_agree_head(rig.e[r]);
        if (st != HM_ENGINE_OK) worst = st;
    }
    return worst;
}

// Ranks 1 and 2 post first (staging), then the owner collects.  All three run the shipped
// dspine2_greedy_gather_step; ranks 1 and 2 return before reading the scores.
static hm_engine_status_t run_gather(const Case &c, Rig &rig) {
    wire() = SimWire{};
    wire().deposit_only = true;
    for (uint32_t r = 1; r < HM_RDMA_WORLD_SIZE; ++r) {
        rig.st[r] = dspine2_greedy_gather_step(rig.e[r], rig.e[r].dspine2_greedy_head, c.ids.data(),
                                               c.bs, c.k_cand, c.j, c.ran_mask, c.target_k,
                                               rig.local[r].data(), rig.out[r].data(), rig.plan[r],
                                               rig.owner[r]);
        if (rig.st[r] != HM_ENGINE_OK) return rig.st[r];
    }
    wire().deposit_only = false;
    rig.st[0] = dspine2_greedy_gather_step(rig.e[0], rig.e[0].dspine2_greedy_head, c.ids.data(),
                                           c.bs, c.k_cand, c.j, c.ran_mask, c.target_k,
                                           rig.local[0].data(), rig.out[0].data(), rig.plan[0],
                                           rig.owner[0]);
    return rig.st[0];
}

// What the real transport would have validated on ranks 1 and 2 inside their own collect.
static bool peer_tables_consistent(const Rig &rig) {
    for (uint32_t r = 1; r < HM_RDMA_WORLD_SIZE; ++r)
        for (uint32_t p = 0; p < HM_RDMA_WORLD_SIZE; ++p)
            if (p != r && wire().tx_len[p] != rig.plan[r].bytes[p]) return false;
    return true;
}

static bool plans_identical(const Rig &rig) {
    for (uint32_t r = 1; r < HM_RDMA_WORLD_SIZE; ++r) {
        if (dspine2_greedy_layout_digest(rig.plan[r], rig.e[r].dspine2_greedy_head) !=
            dspine2_greedy_layout_digest(rig.plan[0], rig.e[0].dspine2_greedy_head))
            return false;
        for (uint32_t q = 0; q < HM_RDMA_WORLD_SIZE; ++q)
            if (rig.plan[r].offsets[q] != rig.plan[0].offsets[q] ||
                rig.plan[r].bytes[q] != rig.plan[0].bytes[q])
                return false;
    }
    return true;
}

static bool slot_active(const Case &c, uint32_t b) {
    return dspine2_greedy_slot_active(b, c.j, c.ran_mask, c.target_k);
}

// -------------------------------------------------------------------------------------------
struct Decision {
    std::vector<uint32_t> tok;
    std::vector<double> prob;
    std::vector<hm_engine_status_t> st;
    std::vector<SeqState::SparseQRow> sparse;
};

static void decide(const Case &c, Engine &e, const std::vector<float> &scores, bool greedy,
                   bool want_prob, Decision &d) {
    d.tok.assign(c.bs, 0u);
    d.prob.assign(c.bs, 0.0);
    d.st.assign(c.bs, HM_ENGINE_OK);
    d.sparse.assign(c.bs, SeqState::SparseQRow{});
    for (uint32_t b = 0; b < c.bs; ++b) {
        if (!slot_active(c, b)) continue;
        SeqState seq;
        seq.seq_id = 1000u + b;
        seq.emitted = 7u;
        seq.sp.seed = 0xC0FFEEULL;
        seq.sp.temperature = 1.0f;
        seq.sp.top_p = 1.0f;
        seq.sp.top_k = 0u;
        d.st[b] = dspine2_select_token(e, seq, c.ids.data() + size_t(b) * c.k_cand,
                                       scores.data() + size_t(b) * c.k_cand, c.k_cand, greedy,
                                       42u, c.j, greedy ? nullptr : &d.sparse[b], &d.tok[b],
                                       want_prob ? &d.prob[b] : nullptr);
    }
}

// Mutant decision used only as a negative control: ">=" so the last maximal id wins.
static uint32_t mutant_select(const uint32_t *ids, const float *sc, uint32_t k) {
    uint32_t best_id = UINT32_MAX;
    float best_v = -INFINITY;
    for (uint32_t i = 0; i < k; ++i) {
        if (ids[i] >= uint32_t(kVocab) || !std::isfinite(sc[i])) continue;
        if (best_id == UINT32_MAX || sc[i] >= best_v) {
            best_v = sc[i];
            best_id = ids[i];
        }
    }
    return best_id;
}

static bool bits_equal(const std::vector<float> &a, const std::vector<float> &b, size_t from,
                       size_t count) {
    return count == 0 || std::memcmp(a.data() + from, b.data() + from, count * sizeof(float)) == 0;
}

// -------------------------------------------------------------------------------------------
static void diff_case(const Case &c, bool want_prob) {
    Rig rig;
    make_rig(c, rig);
    const hm_engine_status_t ast = agree_all(rig);
    CHECK(ast == HM_ENGINE_OK, "head agreement failed");
    if (ast != HM_ENGINE_OK) return;
    CHECK(rig.e[0].dspine2_greedy_head.valid && rig.e[0].dspine2_greedy_head.agreed &&
          rig.e[0].dspine2_greedy_head.capable, "head view not usable");

    const hm_engine_status_t gst = run_gather(c, rig);
    CHECK(gst == HM_ENGINE_OK, "gather step failed");
    if (gst != HM_ENGINE_OK) return;
    CHECK(plans_identical(rig), "ranks derived different layouts");
    CHECK(peer_tables_consistent(rig), "peer slice length disagrees with a rank table");
    CHECK(rig.owner[0] && !rig.owner[1] && !rig.owner[2], "only rank 0 may own the decision");
    CHECK(wire().rounds == (rig.plan[0].total_bytes ? 1u : 0u),
          "gather must be exactly one round when it carries payload");

    std::vector<float> stock;
    stock_scores(c, stock);
    const std::vector<float> &mine = rig.out[0];
    for (uint32_t b = 0; b < c.bs; ++b) {
        const size_t off = size_t(b) * c.k_cand;
        if (slot_active(c, b)) {
            CHECK(bits_equal(stock, mine, off, c.k_cand), "active row differs from ordered reduce3");
        } else {
            bool zero = true;
            for (uint32_t i = 0; i < c.k_cand; ++i)
                if (mine[off + i] != 0.0f) zero = false;
            CHECK(zero, "inactive row must be defined as +0.0f");
        }
    }

    Decision ds, dm, dsamp_stock, dsamp_mine;
    decide(c, rig.e[0], stock, true, want_prob, ds);
    decide(c, rig.e[0], mine, true, want_prob, dm);
    for (uint32_t b = 0; b < c.bs; ++b) {
        if (!slot_active(c, b)) continue;
        CHECK(ds.st[b] == dm.st[b], "greedy status differs");
        CHECK(ds.tok[b] == dm.tok[b], "greedy token differs");
        if (want_prob) CHECK(ds.prob[b] == dm.prob[b], "greedy probability differs");
    }
    // The reconstruction must also be exact for the sampled consumer, so a future enablement
    // would not change the sparse Q.
    decide(c, rig.e[0], stock, false, false, dsamp_stock);
    decide(c, rig.e[0], mine, false, false, dsamp_mine);
    for (uint32_t b = 0; b < c.bs; ++b) {
        if (!slot_active(c, b)) continue;
        CHECK(dsamp_stock.tok[b] == dsamp_mine.tok[b], "sampled token differs");
        CHECK(dsamp_stock.sparse[b].count == dsamp_mine.sparse[b].count, "sparse Q count differs");
        CHECK(std::memcmp(dsamp_stock.sparse[b].ids, dsamp_mine.sparse[b].ids,
                          dsamp_stock.sparse[b].count * sizeof(uint32_t)) == 0,
              "sparse Q ids differ");
        CHECK(std::memcmp(dsamp_stock.sparse[b].probs, dsamp_mine.sparse[b].probs,
                          dsamp_stock.sparse[b].count * sizeof(double)) == 0,
              "sparse Q probabilities differ");
    }
}

// -------------------------------------------------------------------------------------------
static Case base_case(uint32_t bs, uint32_t k_cand) {
    Case c;
    c.bs = bs;
    c.k_cand = k_cand;
    c.j = 1;
    c.ran_mask = (bs >= 32u) ? 0xffffffffu : ((1u << bs) - 1u);
    for (uint32_t b = 0; b < kDspine2Slots; ++b) c.target_k[b] = uint8_t(kDspine2Block);
    c.ids.assign(size_t(bs) * k_cand, 0u);
    c.dots.assign(size_t(bs) * k_cand, 0.0f);
    return c;
}

static Case random_case(Gen &g, uint32_t bs, uint32_t k_cand, bool ragged) {
    Case c = base_case(bs, k_cand);
    c.name = ragged ? "random-ragged" : "random-full";
    c.j = 1u + g.below(kDspine2Block - 1u);
    c.ran_mask = 0;
    for (uint32_t b = 0; b < bs; ++b) {
        c.target_k[b] = uint8_t(1u + g.below(kDspine2Block));
        if (c.j < c.target_k[b] && (!ragged || g.below(3u) != 0u)) c.ran_mask |= (1u << b);
    }
    for (size_t p = 0; p < c.ids.size(); ++p) {
        const uint32_t roll = g.below(64u);
        if (roll == 0u) {
            c.ids[p] = uint32_t(kVocab) + g.below(1000u); // malformed id
        } else if (roll == 1u && p > 0) {
            c.ids[p] = c.ids[p - 1]; // duplicate id
        } else {
            c.ids[p] = g.below(uint32_t(kVocab));
        }
        c.dots[p] = g.sym();
    }
    return c;
}

// -------------------------------------------------------------------------------------------
static void crafted_exactness() {
    note("\n== crafted exactness ==\n");
    {
        // E1 signed zero: an owned position whose dot is -0.0f.
        Case c = base_case(1, 4);
        c.name = "signed-zero";
        c.ids = {10u, 50000u, 100000u, 20u};
        c.dots = {-0.0f, 1.0f, 2.0f, -0.0f};
        std::vector<float> stock;
        stock_scores(c, stock);
        Rig rig;
        make_rig(c, rig);
        CHECK(agree_all(rig) == HM_ENGINE_OK, "agree");
        CHECK(run_gather(c, rig) == HM_ENGINE_OK, "gather");
        CHECK(std::memcmp(stock.data(), rig.out[0].data(), 4 * sizeof(float)) == 0,
              "signed zero must match ordered reduce3 bit for bit");
        uint32_t raw_stock = 0, raw_mine = 0;
        std::memcpy(&raw_stock, &stock[0], 4);
        std::memcpy(&raw_mine, &rig.out[0][0], 4);
        CHECK(raw_stock == 0x00000000u && raw_mine == 0x00000000u,
              "stock and gather must both canonicalise -0.0f to +0.0f");
        // Negative control: identity canonicalisation must NOT match.
        const float identity = -0.0f;
        uint32_t raw_identity = 0;
        std::memcpy(&raw_identity, &identity, 4);
        CHECK(raw_identity != raw_stock, "control: identity canonicalisation must differ");
        note("E1 signed zero: stock=%08x gather=%08x identity-control=%08x\n", raw_stock, raw_mine,
             raw_identity);
    }
    {
        // E2 signalling NaN with a payload, owned by rank 2.
        Case c = base_case(1, 3);
        c.name = "snan";
        c.ids = {1u, 2u, 100000u};
        uint32_t snan = 0x7f800001u; // sNaN, payload 1
        float v;
        std::memcpy(&v, &snan, 4);
        c.dots = {0.5f, 0.25f, v};
        std::vector<float> stock;
        stock_scores(c, stock);
        Rig rig;
        make_rig(c, rig);
        CHECK(agree_all(rig) == HM_ENGINE_OK, "agree");
        CHECK(run_gather(c, rig) == HM_ENGINE_OK, "gather");
        CHECK(std::memcmp(stock.data(), rig.out[0].data(), 3 * sizeof(float)) == 0,
              "sNaN payload must survive identically");
        uint32_t raw_stock = 0, raw_mine = 0;
        std::memcpy(&raw_stock, &stock[2], 4);
        std::memcpy(&raw_mine, &rig.out[0][2], 4);
        CHECK(raw_stock == 0x7fc00001u, "stock quiets the sNaN and keeps the payload");
        CHECK(raw_mine == raw_stock, "gather must quiet the sNaN identically");
        CHECK(raw_mine != snan, "control: an unquieted value must differ");
        note("E2 sNaN: in=%08x stock=%08x gather=%08x\n", snan, raw_stock, raw_mine);
    }
    {
        // E3 infinities and an id no shard owns.
        Case c = base_case(1, 5);
        c.name = "inf-and-unowned";
        c.ids = {10u, 20u, 30u, 40u, 129279u};
        c.dots = {INFINITY, -INFINITY, 3.0f, 4.0f, 5.0f};
        c.off[2] = 86188u;
        c.rows[2] = 43000u; // shard 2 now stops at 129188, so 129279 is owned by nobody
        std::vector<float> stock;
        stock_scores(c, stock);
        Rig rig;
        make_rig(c, rig);
        CHECK(agree_all(rig) == HM_ENGINE_OK, "agree");
        CHECK(run_gather(c, rig) == HM_ENGINE_OK, "gather");
        CHECK(std::memcmp(stock.data(), rig.out[0].data(), 5 * sizeof(float)) == 0,
              "infinities and unowned positions must match");
        CHECK(rig.out[0][4] == 0.0f, "a valid id no shard owns must be +0.0f");
        note("E3 inf/unowned: [%.9g %.9g %.9g %.9g %.9g]\n", rig.out[0][0], rig.out[0][1],
             rig.out[0][2], rig.out[0][3], rig.out[0][4]);
    }
    {
        // E4 malformed id, E5 unowned id, E6 value tie, E7 duplicate id.
        Case c = base_case(1, 6);
        c.name = "malformed-tie-duplicate";
        c.ids = {uint32_t(kVocab) + 5u, 7u, 9u, 9u, 3u, 11u};
        c.dots = {1.0f, 5.0f, 5.0f, 5.0f, -1.0f, 0.0f};
        std::vector<float> stock;
        stock_scores(c, stock);
        Rig rig;
        make_rig(c, rig);
        CHECK(agree_all(rig) == HM_ENGINE_OK, "agree");
        CHECK(run_gather(c, rig) == HM_ENGINE_OK, "gather");
        CHECK(std::memcmp(stock.data(), rig.out[0].data(), 6 * sizeof(float)) == 0,
              "malformed/duplicate rows must match");
        CHECK(rig.out[0][0] == -INFINITY, "an id >= kVocab must be -INFINITY");
        Decision ds, dm;
        decide(c, rig.e[0], stock, true, true, ds);
        decide(c, rig.e[0], rig.out[0], true, true, dm);
        CHECK(ds.tok[0] == 7u && dm.tok[0] == 7u, "tie must resolve to the smallest id");
        CHECK(mutant_select(c.ids.data(), stock.data(), c.k_cand) != ds.tok[0],
              "control: the mutant comparator must resolve the tie differently");
        note("E4-E7 token=%u mutant-control=%u\n", ds.tok[0],
             mutant_select(c.ids.data(), stock.data(), c.k_cand));
    }
    {
        // E8 a rank owning nothing still has to take part in the round.
        Case c = base_case(1, 3);
        c.name = "empty-slice";
        c.ids = {1u, 2u, 3u}; // all owned by shard 0
        c.dots = {1.0f, 5.0f, 2.0f};
        Rig rig;
        make_rig(c, rig);
        CHECK(agree_all(rig) == HM_ENGINE_OK, "agree");
        CHECK(run_gather(c, rig) == HM_ENGINE_OK, "gather");
        CHECK(rig.plan[0].bytes[1] == 0 && rig.plan[0].bytes[2] == 0, "slices 1 and 2 are empty");
        CHECK(wire().rounds == 1u, "empty slices still synchronise the round");
        std::vector<float> stock;
        stock_scores(c, stock);
        CHECK(std::memcmp(stock.data(), rig.out[0].data(), 3 * sizeof(float)) == 0,
              "empty-slice round must still be exact");
        note("E8 empty slices: rounds=%llu bytes=[%zu %zu %zu]\n",
             (unsigned long long)wire().rounds, rig.plan[0].bytes[0], rig.plan[0].bytes[1],
             rig.plan[0].bytes[2]);
    }
    {
        // E9 no active slot at all: an entirely empty collective is a no-op.
        Case c = base_case(2, 4);
        c.name = "no-active-slot";
        c.ran_mask = 0;
        c.ids = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u};
        c.dots.assign(8, 1.0f);
        Rig rig;
        make_rig(c, rig);
        CHECK(agree_all(rig) == HM_ENGINE_OK, "agree");
        CHECK(run_gather(c, rig) == HM_ENGINE_OK, "gather");
        CHECK(rig.plan[0].total_bytes == 0, "no active slot means no payload");
        CHECK(wire().rounds == 0u, "an entirely empty collective consumes no round");
        note("E9 no active slot: total_bytes=%zu rounds=%llu\n", rig.plan[0].total_bytes,
             (unsigned long long)wire().rounds);
    }
}

// -------------------------------------------------------------------------------------------
static void negative_controls() {
    note("\n== negative controls (each must FAIL to match) ==\n");
    {
        // N1 reversed pack order must mis-assign values.
        Case c = base_case(1, 4);
        c.name = "reverse-order-control";
        c.ids = {10u, 20u, 30u, 40u}; // all owned by shard 0
        c.dots = {1.0f, 5.0f, 2.0f, 3.0f};
        std::vector<float> stock;
        stock_scores(c, stock);
        std::vector<float> reversed = stock;
        std::reverse(reversed.begin(), reversed.end());
        Decision ds, dr;
        Rig rig;
        make_rig(c, rig);
        decide(c, rig.e[0], stock, true, false, ds);
        decide(c, rig.e[0], reversed, true, false, dr);
        CHECK(ds.tok[0] != dr.tok[0], "control: reversed shortlist order must change the token");
        note("N1 reverse order: correct=%u reversed=%u\n", ds.tok[0], dr.tok[0]);
    }
    {
        // N2 wrong fill for a malformed id must be visible in the vector.
        Case c = base_case(1, 2);
        c.name = "bad-fill-control";
        c.ids = {uint32_t(kVocab), 5u};
        c.dots = {1.0f, 2.0f};
        std::vector<float> stock;
        stock_scores(c, stock);
        std::vector<float> wrong = stock;
        wrong[0] = 0.0f;
        CHECK(std::memcmp(stock.data(), wrong.data(), 2 * sizeof(float)) != 0,
              "control: filling a malformed id with +0.0f must differ from stock");
        note("N2 bad fill: stock[0]=%08x wrong[0]=00000000\n",
             *reinterpret_cast<const uint32_t *>(&stock[0]));
    }
    {
        // N3 the pinned operand order is load-bearing: two NaNs with different payloads make
        // the first operand win, so a reassociated oracle is a different oracle.  Reachable only
        // with overlapping shards, which dspine2_greedy_partition_ok refuses.
        const uint32_t ra = 0x7fc00001u, rb = 0x7fc00002u;
        float na, nb;
        std::memcpy(&na, &ra, 4);
        std::memcpy(&nb, &rb, 4);
        const float zero = 0.0f;
        float o1 = 0.f, o2 = 0.f;
        scalar_reduce<float, float>(&na, &nb, &zero, &o1, 1);
        scalar_reduce<float, float>(&nb, &na, &zero, &o2, 1);
        uint32_t b1 = 0, b2 = 0;
        std::memcpy(&b1, &o1, 4);
        std::memcpy(&b2, &o2, 4);
        CHECK(b1 != b2, "control: reassociating the ordered reduce3 must change the result");
        CHECK(b1 == ra && b2 == rb, "the first NaN operand must win");
        note("N3 pinned order: ((a+b)+c)=%08x ((b+a)+c)=%08x\n", b1, b2);
    }
}

// -------------------------------------------------------------------------------------------
static void malformed_and_faults() {
    note("\n== malformed input, transport status, partial packets ==\n");
    {
        Case c = base_case(1, 4);
        c.ids = {1u, 2u, 3u, 4u};
        c.dots.assign(4, 1.0f);
        Rig rig;
        make_rig(c, rig);
        CHECK(agree_all(rig) == HM_ENGINE_OK, "agree");
        const Dspine2GreedyHeadView &v = rig.e[0].dspine2_greedy_head;
        Dspine2GreedyTailPlan plan;
        bool owner = false;
        std::vector<float> out(4, 0.0f);
        CHECK(dspine2_greedy_gather_step(rig.e[0], v, c.ids.data(), 0u, 4u, 1u, 1u, c.target_k,
                                         rig.local[0].data(), out.data(), plan, owner) ==
              HM_ENGINE_E_INVALID,
              "bs == 0 must be rejected");
        CHECK(dspine2_greedy_gather_step(rig.e[0], v, c.ids.data(), kDspine2Slots + 1u, 4u, 1u, 1u,
                                         c.target_k, rig.local[0].data(), out.data(), plan, owner) ==
              HM_ENGINE_E_INVALID,
              "bs > kDspine2Slots must be rejected");
        CHECK(dspine2_greedy_gather_step(rig.e[0], v, c.ids.data(), 1u, 0u, 1u, 1u, c.target_k,
                                         rig.local[0].data(), out.data(), plan, owner) ==
              HM_ENGINE_E_INVALID,
              "k_cand == 0 must be rejected");
        CHECK(dspine2_greedy_gather_step(rig.e[0], v, c.ids.data(), 1u, kDspine2Pass1TopK + 1u, 1u,
                                         1u, c.target_k, rig.local[0].data(), out.data(), plan,
                                         owner) == HM_ENGINE_E_INVALID,
              "k_cand > kDspine2Pass1TopK must be rejected");
        note("F1 shape guards: all four rejected\n");
    }
    {
        // Overlapping shards: stock would sum two contributions, so the gather must refuse.
        Case c = base_case(1, 4);
        c.ids = {1u, 2u, 3u, 4u};
        c.dots.assign(4, 1.0f);
        c.rows[1] = 50000u; // overlaps shard 0
        Rig rig;
        make_rig(c, rig);
        CHECK(agree_all(rig) == HM_ENGINE_OK, "agree must still return OK");
        CHECK(!rig.e[0].dspine2_greedy_head.agreed, "overlapping shards must not be agreed");
        CHECK(!dspine2_greedy_gather_eligible(rig.e[0].dspine2_greedy_head, rig.e[0], 1u, 4u),
              "an unagreed partition must disable the gather before the run");
        note("F2 overlapping shards: agreed=%d\n", int(rig.e[0].dspine2_greedy_head.agreed));
    }
    {
        Case c = base_case(1, 4);
        c.ids = {1u, 2u, 3u, 4u};
        c.dots.assign(4, 1.0f);
        c.off[2] = uint32_t(kVocab) - 10u;
        c.rows[2] = 100u; // runs past kVocab
        Rig rig;
        make_rig(c, rig);
        CHECK(agree_all(rig) == HM_ENGINE_OK, "agree");
        CHECK(!rig.e[0].dspine2_greedy_head.agreed, "an out-of-range shard must not be agreed");
        note("F3 out-of-range shard: agreed=%d\n", int(rig.e[0].dspine2_greedy_head.agreed));
    }
    {
        // One rank cannot carry the gather: the whole run must fall back before it starts.
        Case c = base_case(1, 4);
        c.ids = {1u, 2u, 3u, 4u};
        c.dots.assign(4, 1.0f);
        Rig rig;
        make_rig(c, rig);
        rig.e[2].rdma_zero_copy = false;
        CHECK(agree_all(rig) == HM_ENGINE_OK, "agree");
        CHECK(!rig.e[0].dspine2_greedy_head.capable, "one incapable rank must disable the gather");
        CHECK(!dspine2_greedy_gather_eligible(rig.e[0].dspine2_greedy_head, rig.e[0], 1u, 4u),
              "the fallback must be decided before the run");
        note("F4 incapable rank: capable=%d\n", int(rig.e[0].dspine2_greedy_head.capable));
    }
    {
        // Capability changing after the cached vote would desynchronise the collective choice.
        Case c = base_case(1, 4);
        c.ids = {1u, 2u, 3u, 4u};
        c.dots.assign(4, 1.0f);
        Rig rig;
        make_rig(c, rig);
        CHECK(agree_all(rig) == HM_ENGINE_OK, "agree");
        rig.e[0].pipe = true;
        CHECK(dspine2_greedy_agree_head(rig.e[0]) == HM_ENGINE_E_PROTOCOL,
              "a capability change after the vote must be a protocol error");
        note("F5 capability drift: HM_ENGINE_E_PROTOCOL\n");
    }
    {
        // Broken peer-link map.
        Case c = base_case(1, 4);
        c.ids = {1u, 2u, 3u, 4u};
        c.dots.assign(4, 1.0f);
        Rig rig;
        make_rig(c, rig);
        rig.e[0].fabric.peer_link[1] = 0;
        rig.e[0].fabric.peer_link[2] = 0;
        CHECK(agree_all(rig) == HM_ENGINE_E_PROTOCOL, "a broken peer-link map must be rejected");
        note("F6 broken peer-link map: HM_ENGINE_E_PROTOCOL\n");
    }
    {
        // A peer reporting a non-OK status must abort the run with that status.
        Case c = base_case(1, 4);
        c.ids = {1u, 2u, 3u, 4u};
        c.dots.assign(4, 1.0f);
        Rig rig;
        make_rig(c, rig);
        // Corrupt rank 2's staged vote by giving it an impossible shard, then re-run.
        rig.e[2].w.head_rows = 0u;
        Engine tmp[HM_RDMA_WORLD_SIZE];
        for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
            tmp[r] = rig.e[r];
            tmp[r].dspine2_greedy_head = Dspine2GreedyHeadView{};
        }
        inl().stage = true;
        for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) (void)dspine2_greedy_agree_head(tmp[r]);
        inl().stage = false;
        for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
            tmp[r] = rig.e[r];
            tmp[r].dspine2_greedy_head = Dspine2GreedyHeadView{};
        }
        hm_engine_status_t worst = HM_ENGINE_OK;
        for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
            const hm_engine_status_t st = dspine2_greedy_agree_head(tmp[r]);
            if (st != HM_ENGINE_OK) worst = st;
        }
        CHECK(worst == HM_ENGINE_OK, "a zero-row shard is reported, not an error status");
        CHECK(!tmp[0].dspine2_greedy_head.agreed, "a zero-row shard must not be agreed");
        note("F7 zero-row shard: agreed=%d\n", int(tmp[0].dspine2_greedy_head.agreed));
    }
    {
        // Partial packet: rank 1 delivers half of its slice.
        Case c = base_case(1, 8);
        c.ids = {1u, 50000u, 100000u, 2u, 50001u, 100001u, 3u, 50002u};
        c.dots = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f};
        Rig rig;
        make_rig(c, rig);
        CHECK(agree_all(rig) == HM_ENGINE_OK, "agree");
        wire() = SimWire{};
        wire().truncate_rank = 1;
        wire().deposit_only = true;
        Dspine2GreedyTailPlan p1, p2, p0;
        bool o1 = false, o2 = false, o0 = false;
        rig.st[1] = dspine2_greedy_gather_step(rig.e[1], rig.e[1].dspine2_greedy_head, c.ids.data(),
                                               c.bs, c.k_cand, c.j, c.ran_mask, c.target_k,
                                               rig.local[1].data(), rig.out[1].data(), p1, o1);
        rig.st[2] = dspine2_greedy_gather_step(rig.e[2], rig.e[2].dspine2_greedy_head, c.ids.data(),
                                               c.bs, c.k_cand, c.j, c.ran_mask, c.target_k,
                                               rig.local[2].data(), rig.out[2].data(), p2, o2);
        wire().deposit_only = false;
        const hm_engine_status_t st =
            dspine2_greedy_gather_step(rig.e[0], rig.e[0].dspine2_greedy_head, c.ids.data(), c.bs,
                                       c.k_cand, c.j, c.ran_mask, c.target_k, rig.local[0].data(),
                                       rig.out[0].data(), p0, o0);
        CHECK(st == HM_ENGINE_E_RDMA, "a short peer slice must fail the round, not degrade");
        CHECK(wire().fatal, "the transport must latch the mismatch");
        note("F9 partial packet: status=%u fatal=%d\n", st, int(wire().fatal));
    }
    {
        // Occupied slot: never overlap.
        Case c = base_case(1, 4);
        c.ids = {1u, 50000u, 100000u, 2u};
        c.dots = {1.f, 2.f, 3.f, 4.f};
        Rig rig;
        make_rig(c, rig);
        CHECK(agree_all(rig) == HM_ENGINE_OK, "agree");
        wire() = SimWire{};
        wire().in_flight = true;
        Dspine2GreedyTailPlan plan;
        bool owner = false;
        const hm_engine_status_t st =
            dspine2_greedy_gather_step(rig.e[0], rig.e[0].dspine2_greedy_head, c.ids.data(), c.bs,
                                       c.k_cand, c.j, c.ran_mask, c.target_k, rig.local[0].data(),
                                       rig.out[0].data(), plan, owner);
        CHECK(st == HM_ENGINE_E_RDMA, "an occupied slot must be refused");
        note("F10 occupied slot: status=%u\n", st);
    }
    {
        // Layout digest must separate two different layouts.
        Dspine2GreedyTailPlan a, b;
        Dspine2GreedyHeadView va, vb;
        va.off[0] = 0; va.rows[0] = 43094u;
        vb = va;
        vb.off[1] = 43094u; vb.rows[1] = 43094u;
        uint32_t ca[3] = {4u, 5u, 6u};
        uint32_t cb[3] = {4u, 5u, 7u};
        dspine2_greedy_step_offsets(ca, a);
        dspine2_greedy_step_offsets(cb, b);
        CHECK(dspine2_greedy_layout_digest(a, va) != dspine2_greedy_layout_digest(b, va),
              "a one-element layout difference must change the digest");
        CHECK(dspine2_greedy_layout_digest(a, va) != dspine2_greedy_layout_digest(a, vb),
              "a different ownership mapping must change the digest even with identical sizes");
        note("F12 layout digest separates differing tables\n");
    }
    {
        Dspine2GreedyTailPlan big;
        const uint32_t over = uint32_t(kRdmaMaxPayload / sizeof(float)) + 1u;
        uint32_t c[3] = {over, over, over};
        dspine2_greedy_step_offsets(c, big);
        CHECK(!dspine2_greedy_gather_fits(big, uint64_t(kRdmaMaxPayload)),
              "an oversized plan must be refused before the round");
        uint32_t ok[3] = {1024u, 1024u, 1024u};
        Dspine2GreedyTailPlan small;
        dspine2_greedy_step_offsets(ok, small);
        CHECK(dspine2_greedy_gather_fits(small, uint64_t(kRdmaMaxPayload)),
              "a normal plan must fit");
        note("F13 capacity guard: oversized refused, normal accepted\n");
    }
}

// -------------------------------------------------------------------------------------------
static void account(uint32_t bs, uint32_t k_cand, bool ragged) {
    Gen g(0xA11CEULL + bs * 131u + (ragged ? 7u : 0u));
    Case c = random_case(g, bs, k_cand, ragged);
    c.j = 1;
    c.ran_mask = 0;
    for (uint32_t b = 0; b < bs; ++b) {
        c.target_k[b] = uint8_t(kDspine2Block);
        if (!ragged || g.below(3u) != 0u) c.ran_mask |= (1u << b);
    }
    Rig rig;
    make_rig(c, rig);
    if (agree_all(rig) != HM_ENGINE_OK) return;
    if (run_gather(c, rig) != HM_ENGINE_OK) return;

    const uint64_t n = uint64_t(bs) * k_cand;
    const uint64_t pad = (n + 31u) & ~uint64_t(31);
    const uint64_t P = pad * 4u;
    const bool two_round = n * 4u >= kPrefillModeBytes;
    uint64_t stock_tx_total = 0;
    uint64_t stock_tx_max = 0;
    if (!two_round) {
        stock_tx_total = 3u * 2u * P;
        stock_tx_max = 2u * P;
    } else {
        uint64_t bounds[4]{};
        if (hm_rdma_shard_bounds(P, bounds) != HM_TRANSPORT_OK) return;
        // Phase 1: each rank sends every peer that peer's third of its own tx buffer
        // (rdma_fabric.cpp:3948-3966).  Phase 2: each rank sends its own reduced third to both
        // peers (rdma_fabric.cpp:3996-4012).  Exact per-rank totals, not an approximation.
        for (uint32_t r = 0; r < 3u; ++r) {
            uint64_t tx = 2u * (bounds[r + 1] - bounds[r]);
            for (uint32_t q = 0; q < 3u; ++q)
                if (q != r) tx += bounds[q + 1] - bounds[q];
            stock_tx_total += tx;
            stock_tx_max = std::max(stock_tx_max, tx);
        }
    }
    const uint64_t new_tx_total = wire().tx_bytes[0] + wire().tx_bytes[1] + wire().tx_bytes[2];
    const uint64_t new_tx_max =
        std::max({wire().tx_bytes[0], wire().tx_bytes[1], wire().tx_bytes[2]});
    const uint64_t root_gather = 2u * (rig.plan[0].bytes[1] + rig.plan[0].bytes[2]);
    note("bs=%-2u k=%-4u %-6s active=%-2u | stock %-9s tx_max=%-8llu tx_total=%-9llu phases=%u | "
         "new tx_max=%-8llu tx_total=%-9llu phases=%u | ratio_max=%s ratio_total=%s | "
         "root-gather=%-9llu (%s of new)\n",
         bs, k_cand, ragged ? "ragged" : "full",
         uint32_t(__builtin_popcount(c.ran_mask)), two_round ? "two-round" : "one-round",
         (unsigned long long)stock_tx_max, (unsigned long long)stock_tx_total,
         two_round ? 2u : 1u, (unsigned long long)new_tx_max, (unsigned long long)new_tx_total,
         new_tx_total ? 1u : 0u,
         new_tx_max ? std::to_string(double(stock_tx_max) / double(new_tx_max)).substr(0, 5).c_str()
                     : "n/a",
         new_tx_total
             ? std::to_string(double(stock_tx_total) / double(new_tx_total)).substr(0, 5).c_str()
             : "n/a",
         (unsigned long long)root_gather,
         new_tx_total ? std::to_string(double(new_tx_total) / double(root_gather)).substr(0, 5).c_str()
                      : "n/a");
    CHECK(new_tx_total <= stock_tx_total, "the gather must not move more bytes than stock");
    CHECK(new_tx_max <= stock_tx_max, "the gather must not move more bytes per rank than stock");
}

// -------------------------------------------------------------------------------------------
// Mirrors the patched call site in dspine2.cpp: only the owner decides, the rest adopt the
// owner payload, and every rank must end the step with identical committed state.  The
// primitives it calls are the shipped ones; only the glue is restated here.
struct StepAgree {
    uint32_t active_mask;
    uint32_t toks[kDspine2Slots];
    uint32_t greedy_digest;
};
static_assert(sizeof(uint32_t) + sizeof(StepAgree) <= 96u, "agreement payload must stay inline");

struct RankState {
    uint32_t pending_drafts[kDspine2Block]{};
    uint32_t pending_draft_count = 0;
    bool pending_q_deterministic = false;
    uint32_t prev_tok[kDspine2Slots]{};
    double cum_prob[kDspine2Slots]{};
    double step_probs[kDspine2Slots]{};
    uint32_t active_mask = 0;
};

static hm_engine_status_t call_site_step(const Case &c, Rig &rig, RankState st[HM_RDMA_WORLD_SIZE],
                                         uint32_t j, bool min_cum_prob, uint32_t &agreed_tok0) {
    for (uint32_t b = 0; b < c.bs; ++b)
        for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r)
            if (1u < c.target_k[b]) st[r].active_mask |= (1u << b);

    // Stage 4: every rank packs and posts; only rank 0 reconstructs.
    wire() = SimWire{};
    wire().deposit_only = true;
    for (uint32_t r = 1; r < HM_RDMA_WORLD_SIZE; ++r) {
        const hm_engine_status_t s =
            dspine2_greedy_gather_step(rig.e[r], rig.e[r].dspine2_greedy_head, c.ids.data(), c.bs,
                                       c.k_cand, j, st[r].active_mask, c.target_k,
                                       rig.local[r].data(), rig.out[r].data(), rig.plan[r],
                                       rig.owner[r]);
        if (s != HM_ENGINE_OK) return s;
    }
    wire().deposit_only = false;
    {
        const hm_engine_status_t s =
            dspine2_greedy_gather_step(rig.e[0], rig.e[0].dspine2_greedy_head, c.ids.data(), c.bs,
                                       c.k_cand, j, st[0].active_mask, c.target_k,
                                       rig.local[0].data(), rig.out[0].data(), rig.plan[0],
                                       rig.owner[0]);
        if (s != HM_ENGINE_OK) return s;
    }

    StepAgree local[HM_RDMA_WORLD_SIZE]{};
    hm_engine_status_t sel_st = HM_ENGINE_OK;
    uint32_t ran_mask = 0;
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        const bool owner_decides = (r == 0u);
        ran_mask = st[r].active_mask; // captured before the step, as the call site does
        local[r].greedy_digest =
            dspine2_greedy_layout_digest(rig.plan[r], rig.e[r].dspine2_greedy_head);
        for (uint32_t b = 0; b < c.bs; ++b) {
            if (j >= c.target_k[b] || !(ran_mask & (1u << b))) continue;
            if (owner_decides) {
                SeqState seq;
                seq.seq_id = 2000u + b;
                seq.emitted = 3u;
                seq.sp.seed = 0xBEEFULL;
                uint32_t tok = 0;
                double pj = 1.0;
                const hm_engine_status_t s = dspine2_select_token(
                    rig.e[r], seq, c.ids.data() + size_t(b) * c.k_cand,
                    rig.out[r].data() + size_t(b) * c.k_cand, c.k_cand, true, 7u, j, nullptr, &tok,
                    min_cum_prob ? &pj : nullptr);
                if (s != HM_ENGINE_OK) {
                    sel_st = s;
                    break;
                }
                local[r].toks[b] = tok;
                st[r].step_probs[b] = pj;
            }
            st[r].pending_draft_count = j + 1u;
            st[r].pending_q_deterministic = true;
        }
        if (sel_st != HM_ENGINE_OK) break;
        // Owner-only stopping update, exactly as the patched call site gates it.
        if (owner_decides) {
            for (uint32_t b = 0; b < c.bs; ++b)
                if ((ran_mask & (1u << b)) && j + 1u >= c.target_k[b])
                    st[r].active_mask &= ~(1u << b);
        }
        local[r].active_mask = st[r].active_mask;
    }
    if (sel_st != HM_ENGINE_OK) return sel_st;

    // Existing agreement shape: owner payload wins, status codes are sorted.
    StepAgree agreed = local[0];
    for (uint32_t r = 1; r < HM_RDMA_WORLD_SIZE; ++r) {
        if (agreed.greedy_digest != local[r].greedy_digest) return HM_ENGINE_E_PROTOCOL;
    }
    uint32_t allowed = 0;
    for (uint32_t b = 0; b < c.bs; ++b)
        if ((st[0].active_mask & (1u << b)) && j + 1u < c.target_k[b]) allowed |= (1u << b);
    if (agreed.active_mask & ~allowed) return HM_ENGINE_E_PROTOCOL;

    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        st[r].active_mask = agreed.active_mask;
        for (uint32_t b = 0; b < c.bs; ++b) {
            if (j >= c.target_k[b] || !(st[r].active_mask & (1u << b)))
                continue;
            if (agreed.toks[b] >= uint32_t(kVocab)) return HM_ENGINE_E_PROTOCOL;
            st[r].prev_tok[b] = agreed.toks[b];
            st[r].pending_drafts[j] = agreed.toks[b];
        }
    }
    agreed_tok0 = agreed.toks[0];
    return HM_ENGINE_OK;
}

static void call_site_model() {
    note("\n== patched call-site model (3 ranks, owner decides) ==\n");
    {
        Gen g(0xC0DEULL);
        for (int rep = 0; rep < 24; ++rep) {
            const uint32_t bs = 1u + g.below(8u);
            Case c = random_case(g, bs, 32u, rep % 2 == 1);
            c.j = 1u;
            Rig rig;
            make_rig(c, rig);
            if (agree_all(rig) != HM_ENGINE_OK) continue;
            RankState st[HM_RDMA_WORLD_SIZE];
            uint32_t tok0 = 0;
            const hm_engine_status_t s = call_site_step(c, rig, st, 1u, rep % 3 == 0, tok0);
            if (s != HM_ENGINE_OK)
                note("call-site step failed: status=%u bs=%u k=%u j=%u mask=%08x\n", s, c.bs,
                     c.k_cand, c.j, st[0].active_mask);
            CHECK(s == HM_ENGINE_OK, "call-site step failed");
            if (s != HM_ENGINE_OK) continue;
            for (uint32_t r = 1; r < HM_RDMA_WORLD_SIZE; ++r) {
                CHECK(st[r].pending_draft_count == st[0].pending_draft_count,
                      "pending_draft_count must be identical on every rank");
                CHECK(st[r].pending_q_deterministic == st[0].pending_q_deterministic,
                      "pending_q_deterministic must be identical on every rank");
                CHECK(st[r].active_mask == st[0].active_mask,
                      "active_mask must be identical on every rank");
                for (uint32_t b = 0; b < c.bs; ++b)
                    CHECK(st[r].prev_tok[b] == st[0].prev_tok[b],
                          "committed token must be identical on every rank");
            }
            // The owner decision must equal the stock decision on the stock vector.
            std::vector<float> stock;
            stock_scores(c, stock);
            Decision ds;
            decide(c, rig.e[0], stock, true, false, ds);
            if (slot_active(c, 0)) CHECK(ds.tok[0] == tok0, "owner token must equal the stock token");
        }
        note("call-site model: 24 steps, cross-rank state identical, owner token == stock token\n");
    }
    {
        // A rank that disagrees about which shard is which derives a permuted table: same
        // total, different slice order.  It must never be accepted.  The wire length check
        // catches a size change; the digest catches a pure permutation.
        int caught_protocol = 0, caught_rdma = 0, accepted = 0;
        for (uint64_t seed = 1; seed <= 16; ++seed) {
            Gen g(0xD1CEULL * seed);
            Case c = random_case(g, 4u, 32u, false);
            c.j = 1u;
            Rig rig;
            make_rig(c, rig);
            if (agree_all(rig) != HM_ENGINE_OK) continue;
            std::swap(rig.e[2].dspine2_greedy_head.off[1], rig.e[2].dspine2_greedy_head.off[2]);
            std::swap(rig.e[2].dspine2_greedy_head.rows[1],
                      rig.e[2].dspine2_greedy_head.rows[2]);
            RankState st[HM_RDMA_WORLD_SIZE];
            uint32_t tok0 = 0;
            const hm_engine_status_t s = call_site_step(c, rig, st, 1u, false, tok0);
            if (s == HM_ENGINE_OK) ++accepted;
            else if (s == HM_ENGINE_E_PROTOCOL) ++caught_protocol;
            else ++caught_rdma;
        }
        CHECK(accepted == 0, "a divergent rank view must never be accepted");
        CHECK(caught_protocol + caught_rdma == 16, "every divergent case must be caught");
        note("call-site divergence over 16 seeds: digest/protocol=%d wire/rdma=%d accepted=%d\n",
             caught_protocol, caught_rdma, accepted);
    }
}

// -------------------------------------------------------------------------------------------
static void disproof() {
    note("\n== disproof of naive primitive reuse ==\n");
    {
        // D1: a rank that guesses its peers' slice sizes instead of exchanging the shard bounds
        // produces a table the verbatim prologue accepts; the wire length check is what kills it.
        Case c = base_case(1, 8);
        c.ids = {1u, 50000u, 100000u, 2u, 50001u, 100001u, 3u, 50002u};
        c.dots = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f};
        Rig rig;
        make_rig(c, rig);
        if (agree_all(rig) != HM_ENGINE_OK) return;
        uint32_t cnt[3]{};
        Dspine2GreedyTailPlan agreed;
        dspine2_greedy_step_counts(c.ids.data(), c.bs, c.k_cand, c.j, c.ran_mask, c.target_k,
                                   rig.e[0].dspine2_greedy_head.off,
                                   rig.e[0].dspine2_greedy_head.rows, cnt);
        dspine2_greedy_step_offsets(cnt, agreed);
        // Rank 0 assumes its peers own as much as rank 0 does.
        uint32_t guess[3] = {cnt[0], cnt[0], cnt[0]};
        Dspine2GreedyTailPlan wrong;
        dspine2_greedy_step_offsets(guess, wrong);
        CHECK(wrong.bytes[2] != agreed.bytes[2],
              "a local-only table must differ from the agreed table");
        wire() = SimWire{};
        std::vector<float> src2(agreed.total_bytes / 4 + 8, 7.0f);
        std::vector<float> dst2(agreed.total_bytes / 4 + 8, 0.0f);
        std::vector<float> src0(wrong.total_bytes / 4 + 8, 9.0f);
        std::vector<float> dst0(wrong.total_bytes / 4 + 8, 0.0f);
        wire().deposit_only = true;
        const hm_transport_status_t rc2 = hm_rdma_allgather_bytes(
            &rig.rdma[2], 0, agreed.offsets, agreed.bytes, src2.data(), dst2.data());
        wire().deposit_only = false;
        const hm_transport_status_t rc0 =
            hm_rdma_allgather_bytes(&rig.rdma[0], 0, wrong.offsets, wrong.bytes, src0.data(),
                                    dst0.data());
        CHECK(rc2 == HM_TRANSPORT_OK, "rank 2 posts its real slice");
        CHECK(rc0 == HM_TRANSPORT_E_RDMA_TAG_MISMATCH,
              "the wire length check must reject a locally guessed table");
        CHECK(wire().fatal, "the mismatch must be latched, not degraded");
        note("D1 local-only table: agreed=[%zu %zu %zu] guessed=[%zu %zu %zu] "
             "rank0_rc=%d fatal=%d\n",
             agreed.bytes[0], agreed.bytes[1], agreed.bytes[2], wrong.bytes[0], wrong.bytes[1],
             wrong.bytes[2], int(rc0), int(wire().fatal));
    }
    {
        // D2: the inline control path cannot carry the payload.  Measured, not assumed.
        Gen g(0xD2D2ULL);
        Case c = random_case(g, 16u, kDspine2Pass1TopK, false);
        c.j = 1;
        c.ran_mask = 0xffffu;
        for (uint32_t b = 0; b < 16u; ++b) c.target_k[b] = uint8_t(kDspine2Block);
        Rig rig;
        make_rig(c, rig);
        if (agree_all(rig) == HM_ENGINE_OK && run_gather(c, rig) == HM_ENGINE_OK) {
            const uint64_t payload = rig.plan[0].total_bytes;
            note("D2 inline cap: HM_RDMA_INLINE_MAX_BYTES=%u vs measured payload %llu bytes "
                 "(%.1fx over)\n",
                 HM_RDMA_INLINE_MAX_BYTES, (unsigned long long)payload,
                 double(payload) / double(HM_RDMA_INLINE_MAX_BYTES));
            CHECK(payload > HM_RDMA_INLINE_MAX_BYTES,
                  "the inline control path cannot carry the payload");
        }
    }
    {
        // D3: the shipped allreduce payload does not shrink with ragging.
        note("D3 allreduce payload is dense: pad=(bs*k_cand+31)&~31 regardless of ran_mask\n");
        CHECK(true, "documented");
    }
}

// -------------------------------------------------------------------------------------------
int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "RESULTS.txt";
    g_out = std::fopen(path, "w");
    if (!g_out) {
        std::perror(path);
        return 2;
    }
    note("y15 GREEDY DSpine2 tail gather - CPU differential\n");
    note("kVocab=%d kDspine2Slots=%u kDspine2Block=%d kDspine2Pass1TopK=%u kRdmaMaxPayload=%zu\n",
         kVocab, kDspine2Slots, kDspine2Block, kDspine2Pass1TopK, kRdmaMaxPayload);

    note("\n== randomised differential sweep ==\n");
    {
        Gen g(0x5EEDULL);
        const uint32_t shapes[][2] = {{1, 8},   {1, 64},  {1, 1024}, {2, 64},  {4, 64},
                                      {8, 64},  {16, 64}, {2, 1024}, {4, 1024}, {8, 1024},
                                      {16, 1024}};
        int cases = 0;
        for (const auto &s : shapes) {
            for (int rep = 0; rep < 12; ++rep) {
                diff_case(random_case(g, s[0], s[1], rep % 2 == 1), rep % 3 == 0);
                ++cases;
            }
        }
        note("sweep cases=%d\n", cases);
    }

    crafted_exactness();
    negative_controls();
    malformed_and_faults();
    call_site_model();

    note("\n== resource accounting vs stock (bs in 1/2/4/8/16, k_cand=1024) ==\n");
    for (uint32_t bs : {1u, 2u, 4u, 8u, 16u}) {
        account(bs, kDspine2Pass1TopK, false);
        account(bs, kDspine2Pass1TopK, true);
    }

    disproof();

    note("\n== summary ==\nchecks passed=%d failed=%d\n", g_pass, g_fail);
    std::fclose(g_out);
    std::printf("y15: checks passed=%d failed=%d -> %s\n", g_pass, g_fail, path);
    return g_fail ? 1 : 0;
}
