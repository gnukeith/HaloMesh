// mc2 main: arm instantiation, 3-rank runner, scenario suite, CLI.
#include <map>
#include "harness_head.hpp"

#define PIN_BASE "/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c13/base/runtime/src/dist_index.hpp"
#define PIN_CAND "/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c13/candidate/runtime/src/dist_index.hpp"

#define ARM_NS arm_original
#define ARM_HEADER PIN_BASE
#define ARM_FN "arm_original.inc"
#define ARM_YOCO 0
#define ARM_SKIP 0
#include "arm_shim.inc"
#undef ARM_NS
#undef ARM_HEADER
#undef ARM_FN
#undef ARM_YOCO
#undef ARM_SKIP

#define ARM_NS arm_skips
#define ARM_HEADER PIN_CAND
#define ARM_FN "arm_skips.inc"
#define ARM_YOCO 1
#define ARM_SKIP 1
#include "arm_shim.inc"
#undef ARM_NS
#undef ARM_HEADER
#undef ARM_FN
#undef ARM_YOCO
#undef ARM_SKIP

#define ARM_NS arm_mapped
#define ARM_HEADER PIN_CAND
#define ARM_FN "arm_mapped.inc"
#define ARM_YOCO 1
#define ARM_SKIP 0
#include "arm_shim.inc"
#undef ARM_NS
#undef ARM_HEADER
#undef ARM_FN
#undef ARM_YOCO
#undef ARM_SKIP

#define ARM_NS arm_both
#define ARM_HEADER PIN_CAND
#define ARM_FN "arm_both.inc"
#define ARM_YOCO 1
#define ARM_SKIP 1
#include "arm_shim.inc"
#undef ARM_NS
#undef ARM_HEADER
#undef ARM_FN
#undef ARM_YOCO
#undef ARM_SKIP

#define PIN_FABRIC "/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c13/candidate/runtime/src/fabric_preflight.hpp"

// Base preflight: the real mode word, the real peer-comparison block and the
// real types that block needs, all extracted verbatim from the pinned base tree.
namespace base_pf {
#include "base_preflight_types.inc"
struct Engine {
    struct W { bool dfly = false, dspine2 = false; std::map<std::string, int> tensors; } w;
    bool engram_allgather_embed = false;
};
#include "base_preflight.inc"
// HARNESS stand-in for the inline exchange barrier: it delivers the two peer
// records held in g_wire and reports success, as a healthy fabric does.
static uint8_t g_wire[HM_RDMA_LINKS][HM_RDMA_INLINE_MAX_BYTES];
static size_t g_wire_len = 0;
static hm_engine_status_t exchange_inline(Engine &, hm_rdma_inline_exchange_t &ex, uint64_t) {
    if (g_wire_len == 0 || g_wire_len > HM_RDMA_INLINE_MAX_BYTES) return HM_ENGINE_E_RDMA;
    for (unsigned p = 0; p < HM_RDMA_LINKS; ++p) std::memcpy(ex.peer[p], g_wire[p], g_wire_len);
    return HM_ENGINE_OK;
}
static hm_engine_status_t preflight_handshake(Engine &e) {
    hm_engine_status_t st = HM_ENGINE_OK;
#include "base_preflight_block.inc"
    return st;
}
} // namespace base_pf

#include PIN_FABRIC
namespace fabric_preflight = hmrt::fabric_preflight;

using RunFn = hx::Outcome (*)(hx::Rank &, const hx::Scenario &);
static RunFn g_run[4] = {&arm_original::run_arm, &arm_skips::run_arm,
                         &arm_mapped::run_arm, &arm_both::run_arm};
static const char *g_arm[4] = {"original", "skips", "mapped", "both"};

// ---------------------------------------------------------------------------
static void build_rank(hx::Rank &rs, int rank, const hx::Scenario &sc, unsigned rows_alloc) {
    rs.rank = rank;
    rs.sc = &sc;
    rs.gather.assign(hx::kGatherBytesV, 0);
    rs.gather_shadow.assign(hx::kGatherBytesV, 0);
    rs.scratch.assign(hx::kHostScratchWordsV, 0x11111111u);
    rs.topk.assign(size_t(rows_alloc) * hx::kTopTokensV, hx::kTokStale);
    rs.cand.assign(size_t(sc.candidates ? rows_alloc : 1u) * hx::kTopBlocksV, hx::kStaleMarker);
    rs.abs_pos.resize(rows_alloc);
    for (unsigned i = 0; i < rows_alloc; ++i) rs.abs_pos[i] = sc.pos0 + i;
    rs.device_error = (sc.inject == hx::INJ_DEVICE_ERROR && rank == sc.inject_rank) ? 3u : 0u;
    rs.acct = hx::Account{};
    rs.queue.clear();
    rs.executed.clear();
    rs.owned_set = false;
    rs.expect_skip = false;
    rs.late_dead = false;
}

static void reset_for_pass(hx::Rank &rs, const hx::Scenario &sc) {
    rs.sc = &sc;
    std::fill(rs.topk.begin(), rs.topk.end(), hx::kTokStale);
    std::fill(rs.cand.begin(), rs.cand.end(), hx::kStaleMarker);
    std::fill(rs.scratch.begin(), rs.scratch.end(), 0x11111111u);
    rs.device_error = (sc.inject == hx::INJ_DEVICE_ERROR && rs.rank == sc.inject_rank) ? 3u : 0u;
    rs.acct = hx::Account{};
    rs.queue.clear();
    rs.executed.clear();
    rs.owned_set = false;
    rs.expect_skip = false;
    rs.late_dead = false;
}

static hx::Outcome run_arm_ranks(int arm, const hx::Scenario &sc, unsigned rows_alloc) {
    hx::Rank ranks[3];
    for (int r = 0; r < 3; ++r) build_rank(ranks[r], r, sc, rows_alloc);
    if (sc.poison == 1) {
        hx::Scenario pre = sc;
        pre.base = sc.base + 1;
        pre.poison = 0;
        pre.inject = hx::INJ_NONE;
        pre.rows_total = sc.rows_total + 1;
        hx::fabric().reset();
        std::thread t[3];
        for (int r = 0; r < 3; ++r)
            t[r] = std::thread([&, r] { g_run[arm](ranks[r], pre); hx::fabric_leave(r); });
        for (int r = 0; r < 3; ++r) t[r].join();
    }
    for (int r = 0; r < 3; ++r) reset_for_pass(ranks[r], sc);
    hx::fabric().reset();
    hx::Outcome outs[3];
    std::thread t[3];
    for (int r = 0; r < 3; ++r)
        t[r] = std::thread([&, r] { outs[r] = g_run[arm](ranks[r], sc); hx::fabric_leave(r); });
    for (int r = 0; r < 3; ++r) t[r].join();

    hx::Outcome agg;
    agg.taken = outs[0].taken || outs[1].taken || outs[2].taken;
    agg.fabric_fatal = outs[0].fabric_fatal || outs[1].fabric_fatal || outs[2].fabric_fatal;
    for (int r = 0; r < 3; ++r) {
        agg.status = std::max(agg.status, outs[r].status);
        agg.d2h += outs[r].d2h; agg.h2d += outs[r].h2d;
        agg.d2d_dev += outs[r].d2d_dev; agg.d2d_mapped += outs[r].d2d_mapped;
        agg.calls_d2h += outs[r].calls_d2h; agg.calls_h2d += outs[r].calls_h2d;
        agg.calls_d2d += outs[r].calls_d2d; agg.syncs += outs[r].syncs;
        agg.hazards += outs[r].hazards; agg.rbw += outs[r].rbw;
        agg.host_frame += outs[r].host_frame;
        agg.frame_shadow += outs[r].frame_shadow;
        agg.instrument_bad += outs[r].instrument_bad;
        agg.gather_dev += outs[r].gather_dev; agg.compute_ops += outs[r].compute_ops;
        agg.kind_mismatch += outs[r].kind_mismatch;
        agg.tok_bad += outs[r].tok_bad; agg.blk_bad += outs[r].blk_bad;
        agg.stale_ok += outs[r].stale_ok; agg.stale_bad += outs[r].stale_bad;
    }
    {
        hx::Fabric &f = hx::fabric();
        std::lock_guard<std::mutex> lk(f.mu);
        agg.rounds = f.rounds;
        for (int r = 0; r < 3; ++r) { agg.wire_posted += f.posted[r]; agg.wire_received += f.received[r]; }
    }
    return agg;
}

// Parity compares only what the fabric and the device content can observe. The
// copy accounting (d2h/h2d/d2d/host frame/syncs) is exactly what the arms are
// supposed to change, so it is reported but never required to match.
static std::string sig(const hx::Outcome &o) {
    char b[320];
    std::snprintf(b, sizeof b,
                  "taken=%d st=%d rounds=%llu posted=%llu recv=%llu tokbad=%llu blkbad=%llu "
                  "staleok=%llu stalebad=%llu haz=%llu rbw=%llu",
                  int(o.taken), o.status, (unsigned long long)o.rounds,
                  (unsigned long long)o.wire_posted, (unsigned long long)o.wire_received,
                  (unsigned long long)o.tok_bad, (unsigned long long)o.blk_bad,
                  (unsigned long long)o.stale_ok, (unsigned long long)o.stale_bad,
                  (unsigned long long)o.hazards, (unsigned long long)o.rbw);
    return b;
}

// ---------------------------------------------------------------------------
static hx::Scenario base_scenario(const char *name) {
    hx::Scenario s;
    s.name = name;
    s.layer = 20; s.base = 0; s.row = 0; s.count = 1024; s.n = 8192;
    s.candidates = true; s.is_prefill = true; s.use_batch = false; s.yoco_enabled = false;
    s.prompt_tokens = 8192; s.pos0 = 1000; s.n_groups = 400000;
    s.rows_total = s.base + s.row + s.count;
    return s;
}

static std::vector<hx::Scenario> build_suite() {
    std::vector<hx::Scenario> v;
    auto add = [&](hx::Scenario s) { s.rows_total = s.base + s.row + s.count; v.push_back(s); };

    {   // 1. default off: the gate refuses the distributed path
        hx::Scenario s = base_scenario("off-default");
        s.dist_index = false;
        for (int i = 0; i < 4; ++i) { s.exp_status[i] = 2; s.exp_oracle[i] = 0; }
        s.note = "dist_index=false: eligible() must refuse, zero bytes, zero calls";
        add(s);
    }
    {   // 2. half-rate layer, no candidates
        hx::Scenario s = base_scenario("half-rate-1024");
        s.layer = 2; s.candidates = false;
        s.parity = "0=1;0=2;0=3";
        s.note = "layer 2: all four arms must be byte and call identical";
        add(s);
    }
    {   // 3. candidates, yoco off
        hx::Scenario s = base_scenario("cand-yoco-off-1024");
        s.parity = "0=1;0=2;0=3";
        s.note = "yoco disabled: the skip must not engage, all arms identical";
        add(s);
    }
    {   // 4. candidates, dead rows
        hx::Scenario s = base_scenario("cand-dead-1024");
        s.yoco_enabled = true; s.prompt_tokens = 8192;
        s.parity = "0=2;1=3";
        s.note = "late_dead true: skips/both must publish the half stride";
        add(s);
    }
    {   // 5. candidates, live rows
        hx::Scenario s = base_scenario("cand-live-1024");
        s.yoco_enabled = true; s.prompt_tokens = 2048;
        s.parity = "0=1;0=2;0=3";
        s.note = "cone covers the range: no skip, all arms identical";
        add(s);
    }
    {   // 6-8. ragged chunk shapes
        hx::Scenario s = base_scenario("ragged-1025");
        s.count = 1025; s.parity = "0=1;0=2;0=3";
        s.note = "1025 rows: ragged final chunk with empty trailing slices";
        add(s);
        s = base_scenario("ragged-5");
        s.count = 5; s.parity = "0=1;0=2;0=3";
        s.note = "5 rows: 2/2/1 ownership";
        add(s);
        s = base_scenario("ragged-1027");
        s.count = 1027; s.parity = "0=1;0=2;0=3";
        s.note = "1027 rows: ragged across the cap boundary";
        add(s);
    }
    {   // 9. dead rows, multi round even in half stride
        hx::Scenario s = base_scenario("cand-dead-6000");
        s.count = 6000; s.yoco_enabled = true; s.prompt_tokens = 8192;
        s.parity = "0=2;1=3";
        s.note = "6000 dead rows: two half-stride rounds, staging slices, fence ordering";
        add(s);
    }
    {   // 10. batch path must never skip
        hx::Scenario s = base_scenario("batch-never-skips-1024");
        s.use_batch = true; s.yoco_enabled = true; s.prompt_tokens = 8192;
        s.parity = "0=1;0=2;0=3";
        s.note = "batch!=nullptr: wire_blocks must stay candidates even when late_dead";
        add(s);
    }
    {   // 11. non-zero base offset
        hx::Scenario s = base_scenario("base-offset-1024");
        s.base = 512; s.parity = "0=1;0=2;0=3";
        s.note = "base=512 exercises src_off and lengths[] indexing";
        add(s);
    }
    {   // 12-13. stale frame poison
        hx::Scenario s = base_scenario("poison-dead-1024");
        s.yoco_enabled = true; s.prompt_tokens = 8192; s.poison = 1;
        s.parity = "0=2;1=3";
        s.note = "gather preloaded with a valid frame of other rows: any unwritten read is silent";
        add(s);
        s = base_scenario("poison-live-1024");
        s.yoco_enabled = true; s.prompt_tokens = 2048; s.poison = 1;
        s.parity = "0=1;0=2;0=3";
        s.note = "same, live rows";
        add(s);
    }
    {   // 14-15. corrupt payloads
        hx::Scenario s = base_scenario("inj-bad-token");
        s.yoco_enabled = true; s.prompt_tokens = 8192;
        s.inject = hx::INJ_BAD_TOKEN; s.inject_rank = 1; s.inject_row = 400;
        for (int i = 0; i < 4; ++i) { s.exp_status[i] = 1; s.exp_oracle[i] = 0; }
        s.note = "one token id out of range on rank 1: every rank must fail";
        add(s);
        s = base_scenario("inj-bad-block");
        s.yoco_enabled = true; s.prompt_tokens = 8192;
        s.inject = hx::INJ_BAD_BLOCK; s.inject_rank = 1; s.inject_row = 400;
        for (int i = 0; i < 4; ++i) { s.exp_status[i] = 1; s.exp_oracle[i] = 0; }
        s.note = "one block id out of range: dead arms must still catch it via dead_status";
        add(s);
    }
    {   // 16. scatter miss: only the mapped arms can be affected
        hx::Scenario s = base_scenario("inj-scatter-miss");
        s.yoco_enabled = true; s.prompt_tokens = 8192;
        s.inject = hx::INJ_SCATTER_MISS; s.inject_rank = 1; s.inject_row = 400;
        s.exp_status[0] = 0; s.exp_status[1] = 0; s.exp_status[2] = 1; s.exp_status[3] = 1;
        s.exp_oracle[0] = 1; s.exp_oracle[1] = 1; s.exp_oracle[2] = 0; s.exp_oracle[3] = 0;
        s.note = "device scatter skips one row: only arms that write the frame from the device can fail";
        add(s);
    }
    {   // 17. staging miss: mapped-only arm has no staging to lose
        hx::Scenario s = base_scenario("inj-staging-miss");
        s.yoco_enabled = true; s.prompt_tokens = 8192;
        s.inject = hx::INJ_STAGING_MISS; s.inject_rank = 1;
        s.exp_status[0] = 1; s.exp_status[1] = 1; s.exp_status[2] = 0; s.exp_status[3] = 1;
        s.exp_oracle[0] = 0; s.exp_oracle[1] = 0; s.exp_oracle[2] = 1; s.exp_oracle[3] = 0;
        s.note = "host staging copy writes nothing: mapped-only has no staging and must still pass";
        add(s);
    }
    {   // 18. lost fence: the hazard detector must fire
        hx::Scenario s = base_scenario("inj-lost-fence");
        s.yoco_enabled = true; s.prompt_tokens = 8192;
        s.inject = hx::INJ_LOST_FENCE;
        for (int i = 0; i < 4; ++i) { s.exp_status[i] = 3; s.exp_oracle[i] = 0; s.exp_hazard[i] = 0; }
        s.exp_oracle[0] = 2; s.exp_oracle[2] = 2; s.exp_oracle[3] = 2;   // must be corrupted or fail
        s.exp_hazard[2] = 2; s.exp_hazard[3] = 2;                         // frame read before device write
        s.note = "two stream syncs dropped: device-written frames must be read before the write";
        add(s);
    }
    {   // 19. ranks disagree on the wire mode
        hx::Scenario s = base_scenario("inj-rank-disagree");
        s.yoco_enabled = true; s.prompt_tokens = 8192;
        s.inject = hx::INJ_RANK_DISAGREE; s.inject_rank = 1;
        s.exp_status[0] = 0; s.exp_status[1] = 1; s.exp_status[2] = 0; s.exp_status[3] = 1;
        for (int i = 0; i < 4; ++i) s.exp_oracle[i] = (i == 0 || i == 2) ? 1 : 0;
        s.note = "rank 1 does not skip: only the skip-capable arms can disagree, and they must refuse";
        add(s);
    }
    {   // 20-22. device error, bad page, unwritten own row
        hx::Scenario s = base_scenario("inj-device-error");
        s.yoco_enabled = true; s.prompt_tokens = 8192;
        s.inject = hx::INJ_DEVICE_ERROR; s.inject_rank = 2;
        for (int i = 0; i < 4; ++i) { s.exp_status[i] = 1; s.exp_oracle[i] = 0; }
        s.note = "sticky device error on rank 2";
        add(s);
        s = base_scenario("inj-bad-page");
        s.yoco_enabled = true; s.prompt_tokens = 8192;
        s.inject = hx::INJ_BAD_PAGE; s.inject_rank = 0;
        for (int i = 0; i < 4; ++i) { s.exp_status[i] = 1; s.exp_oracle[i] = 0; }
        s.note = "page table entry out of range on rank 0";
        add(s);
        s = base_scenario("inj-unwritten-row");
        s.yoco_enabled = true; s.prompt_tokens = 8192;
        s.inject = hx::INJ_UNWRITTEN_ROW; s.inject_rank = 1; s.inject_row = 400;
        for (int i = 0; i < 4; ++i) { s.exp_status[i] = 1; s.exp_oracle[i] = 0; }
        s.note = "rank 1 never computes one of its own rows";
        add(s);
    }
    return v;
}

// ---------------------------------------------------------------------------
// Can a base rank and a candidate rank start together? Both directions use the
// real code: the base's own peer-comparison block and the candidate's
// peers_match(). Passes only when every flag combination refuses the mixed
// cluster in both directions and each side still accepts its own record.
static int preflight_check() {
    constexpr size_t kRec = 2 * sizeof(uint32_t);
    int mismatches = 0, cand_takes_base = 0, base_takes_cand = 0, self_bad = 0;
    for (int m = 0; m < 16; ++m) {
        const bool dfly = m & 1, dsp = (m >> 1) & 1, vis = (m >> 2) & 1, eng = (m >> 3) & 1;
        base_pf::Engine e;
        e.w.dfly = dfly; e.w.dspine2 = dsp; e.engram_allgather_embed = eng;
        if (vis) e.w.tensors["vision.patch_embed.proj.weight"] = 1;
        const uint32_t base_mode = base_pf::fabric_preflight_mode(e);
        const uint32_t cand_mode = fabric_preflight::mode(dfly, dsp, vis, eng);
        const uint32_t x = base_mode ^ cand_mode;

        uint8_t base_rec[kRec], cand_rec[kRec];
        { const uint32_t w[2] = {base_pf::kCmdReady, base_mode}; std::memcpy(base_rec, w, kRec); }
        { const auto rec = fabric_preflight::make_record(cand_mode);
          std::memcpy(cand_rec, rec.words, kRec); }

        // a candidate rank receiving two base records
        const bool cand_ok = fabric_preflight::peers_match(base_rec, base_rec, kRec, cand_mode);
        // a base rank receiving two candidate records
        std::memcpy(base_pf::g_wire[0], cand_rec, kRec);
        std::memcpy(base_pf::g_wire[1], cand_rec, kRec);
        base_pf::g_wire_len = kRec;
        const int base_st = int(base_pf::preflight_handshake(e));
        // self-consistency: each side must accept its own kind
        const bool cand_self = fabric_preflight::peers_match(cand_rec, cand_rec, kRec, cand_mode);
        std::memcpy(base_pf::g_wire[0], base_rec, kRec);
        std::memcpy(base_pf::g_wire[1], base_rec, kRec);
        const int base_self = int(base_pf::preflight_handshake(e));

        if (x) ++mismatches;
        if (cand_ok) ++cand_takes_base;
        if (base_st == int(base_pf::HM_ENGINE_OK)) ++base_takes_cand;
        if (!cand_self || base_self != int(base_pf::HM_ENGINE_OK)) ++self_bad;
        std::printf("preflight flags=%2d base=0x%08x candidate=0x%08x xor=0x%08x "
                    "cand_accepts_base=%d base_st_on_candidate=%d base_self=%d cand_self=%d\n",
                    m, base_mode, cand_mode, x, int(cand_ok), base_st, base_self, int(cand_self));
    }
    // The assertion is refusal, not the mode difference itself: a future
    // candidate could gate the capability bit and still be safe. What must hold
    // is that no flag combination lets the two builds start together.
    std::printf("preflight: mode mismatches=%d/16 candidate-accepts-base=%d/16 "
                "base-accepts-candidate=%d/16 self-consistency violations=%d/16 "
                "(base refuses with status %d, capability bit 0x%x)\n",
                mismatches, cand_takes_base, base_takes_cand, self_bad,
                int(base_pf::HM_ENGINE_E_PROTOCOL), fabric_preflight::kCapabilityDeadBlockElision);
    return (cand_takes_base || base_takes_cand || self_bad) ? 1 : 0;
}

// Independent check of the premise behind the skip: no compact index source
// reads a row that late_dead() declares dead. Uses the real YocoPlan.
static int late_dead_property() {
    using namespace arm_skips;
    struct Cfg { unsigned rows, prompt, p0, prefix; unsigned emit; std::array<uint32_t, 7> cuts; };
    std::vector<Cfg> cfgs = {
        {4096, 4096, 0, 0, 0, {}},
        {4096, 8192, 0, 0, 0, {}},
        {8192, 8192, 100, 4096, 0, {2048, 1024, 0, 0, 0, 0, 0}},
        {4096, 4096, 0, 0, 2, {}},
        {2048, 2048, 1024, 1024, 1, {128, 256, 384, 512, 640, 768, 896}},
        {6000, 8192, 0, 0, 0, {}},
    };
    int bad = 0;
    unsigned checked = 0, dead_rows = 0, live_rows = 0, inactive = 0;
    for (const auto &c : cfgs) {
        hx::Scenario sc = base_scenario("prop");
        sc.rows_total = c.rows; sc.prompt_tokens = c.prompt; sc.p0 = c.p0; sc.prefix = c.prefix;
        sc.pos0 = c.p0;   // rows[].abs_pos must be p0 + row, as in a real prefill step
        sc.cuts = c.cuts;
        StepPlan plan = hx::make_plan<StepPlan, SlotMeta, RowPlan>(sc);
        for (unsigned e = 0; e < c.emit && e < c.rows; ++e) plan.rows[e].flags = 2u;
        YocoPlan y(plan, c.p0, c.prefix, true, c.cuts);
        if (!y.active()) { std::printf("prop: plan inactive rows=%u\n", c.rows); ++inactive; continue; }
        std::vector<unsigned char> live(c.rows, 0);
        for (int layer : kIndexSources) {
            if (layer <= kCandidateLayer) continue;
            for (auto span : y.spans(unsigned(layer), 0, c.rows))
                if (!span.kv_only)
                    for (unsigned r = span.first; r < span.first + span.count && r < c.rows; ++r)
                        live[r] = 1;
        }
        unsigned cfg_dead = 0;
        for (unsigned r = 0; r < c.rows; ++r) {
            ++checked;
            if (live[r]) ++live_rows; else { ++dead_rows; ++cfg_dead; }
            if (y.late_dead(r, 1) != (live[r] == 0)) {
                if (bad < 5) std::printf("prop MISMATCH rows=%u row=%u late_dead=%d live=%d\n",
                                         c.rows, r, int(y.late_dead(r, 1)), int(live[r]));
                ++bad;
            }
        }
        std::printf("prop rows=%u prompt=%u p0=%u prefix=%u emit=%u dead_rows=%u of %u\n",
                    c.rows, c.prompt, c.p0, c.prefix, c.emit, cfg_dead, c.rows);
        for (unsigned count : {2u, 127u, 128u, 129u, 1024u}) {
            if (count > c.rows) continue;
            for (unsigned r = 0; r + count <= c.rows; ++r) {
                bool any = false;
                for (unsigned k = r; k < r + count; ++k) any = any || live[k];
                ++checked;
                if (y.late_dead(r, count) != !any) {
                    if (bad < 5) std::printf("prop RANGE MISMATCH rows=%u row=%u count=%u\n",
                                             c.rows, r, count);
                    ++bad;
                }
            }
        }
    }
    // cone containment for endpoints far past the static_assert's 41*128 sweep
    for (unsigned end = 0; end <= 1048576u; end += 128u)
        for (int layer : kIndexSources)
            if (layer > kCompactIndexLayer &&
                YocoPlan::begin(unsigned(kCompactIndexLayer), end) > YocoPlan::begin(unsigned(layer), end)) {
                if (bad < 5) std::printf("prop CONE VIOLATION end=%u layer=%d\n", end, layer);
                ++bad;
            }
    std::printf("late_dead property: checked=%u violations=%d dead_rows=%u live_rows=%u "
                "inactive_configs=%d of %zu\n", checked, bad, dead_rows, live_rows, inactive, cfgs.size());
    return bad;
}

static bool selftest() {
    using namespace arm_both;
    bool ok = true;
    for (uint32_t len : {1u, 7u, 8u, 9u, 511u, 512u, 513u, 4000u, 7001u}) {
        std::vector<uint32_t> tok(hx::kTopTokensV), blk(hx::kTopBlocksV);
        for (uint32_t glo : {0u, 1u, 2u, 17u}) {
            hx::fill_row(tok.data(), blk.data(), len, glo);
            if (!dist_idx::validate_id_list(tok.data(), hx::kTopTokensV, len)) {
                std::printf("SELFTEST token list rejected len=%u glo=%u\n", len, glo); ok = false;
            }
            if (!dist_idx::validate_block_list(blk.data(), len)) {
                std::printf("SELFTEST block list rejected len=%u glo=%u\n", len, glo); ok = false;
            }
        }
    }
    // a corrupted list must be rejected
    {
        std::vector<uint32_t> tok(hx::kTopTokensV), blk(hx::kTopBlocksV);
        hx::fill_row(tok.data(), blk.data(), 4000u, 3u);
        tok[1] = tok[0];
        if (dist_idx::validate_id_list(tok.data(), hx::kTopTokensV, 4000u)) {
            std::printf("SELFTEST non-ascending tokens accepted\n"); ok = false;
        }
        hx::fill_row(tok.data(), blk.data(), 4000u, 3u);
        blk[0] = 0xFFFFFFFEu;
        if (dist_idx::validate_block_list(blk.data(), 4000u)) {
            std::printf("SELFTEST out-of-range block accepted\n"); ok = false;
        }
    }
    std::printf("selftest %s\n", ok ? "ok" : "FAILED");
    return ok;
}

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string only_scenario, only_arm;
    bool do_selftest = false, quiet = false, do_preflight = false, do_prop = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--selftest") do_selftest = true;
        else if (a == "--quiet") quiet = true;
        else if (a == "--preflight") do_preflight = true;
        else if (a == "--late-dead-property") do_prop = true;
        else if (a == "--scenario" && i + 1 < argc) only_scenario = argv[++i];
        else if (a == "--arm" && i + 1 < argc) only_arm = argv[++i];
        else if (a == "--help") {
            std::printf("usage: mc2 [--selftest] [--preflight] [--late-dead-property]\n"
                        "            [--scenario NAME] [--arm NAME] [--quiet]\n");
            return 0;
        }
    }
    if (do_selftest && !selftest()) return 2;
    if (do_preflight && preflight_check()) return 1;
    if (do_prop && late_dead_property()) return 1;
    if (do_preflight || do_prop) return 0;

    std::vector<hx::Scenario> suite = build_suite();
    int arm_lo = 0, arm_hi = 3;
    if (!only_arm.empty()) {
        arm_lo = arm_hi = -1;
        for (int i = 0; i < 4; ++i) if (only_arm == g_arm[i]) arm_lo = arm_hi = i;
        if (arm_lo < 0) { std::printf("unknown arm %s\n", only_arm.c_str()); return 2; }
    }

    std::printf("# scenario\tarm\ttaken\tstatus\trounds\twire_posted\twire_recv\td2h\th2d\td2d_dev\t"
                "d2d_mapped\thost_frame\tcalls_d2h\tcalls_h2d\tcalls_d2d\tsyncs\thazards\trbw\tkind_mismatch\t"
                "tok_bad\tblk_bad\tstale_ok\tstale_bad\tframe_shadow\tinstr\tverdict\n");
    int failures = 0, rows = 0;
    for (const auto &sc : suite) {
        if (!only_scenario.empty() && sc.name != only_scenario) continue;
        hx::Outcome agg[4];
        for (int a = arm_lo; a <= arm_hi; ++a) {
            agg[a] = run_arm_ranks(a, sc, sc.rows_total + (sc.poison ? 1u : 0u));
            rows++;
        }
        for (int a = arm_lo; a <= arm_hi; ++a) {
            const hx::Outcome &o = agg[a];
            bool pass = true;
            if (sc.exp_status[a] == 2) pass = pass && !o.taken;
            else if (sc.exp_status[a] == 0) pass = pass && o.taken && o.status == 0;
            else if (sc.exp_status[a] == 1) pass = pass && o.taken && o.status != 0;
            // 3 = do not care (used where the injected fault may or may not fire)
            if (sc.exp_oracle[a] == 1) pass = pass && (o.tok_bad == 0 && o.blk_bad == 0 && o.stale_bad == 0);
            if (sc.exp_oracle[a] == 2) pass = pass && (o.tok_bad || o.blk_bad || o.stale_bad);
            if (sc.exp_hazard[a] == 1) pass = pass && (o.hazards == 0 && o.rbw == 0);
            if (sc.exp_hazard[a] == 2) pass = pass && (o.hazards > 0 || o.rbw > 0);
            // self-check on the byte accounting: the shadow can never see more
            // host-written frame bytes than the wrapped writers counted
            if (o.instrument_bad) pass = false;
            if (!pass) failures++;
            if (!quiet || !pass)
                std::printf("%s\t%s\t%d\t%d\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%d\t%s\n",
                            sc.name.c_str(), g_arm[a], int(o.taken), o.status,
                            (unsigned long long)o.rounds, (unsigned long long)o.wire_posted,
                            (unsigned long long)o.wire_received, (unsigned long long)o.d2h,
                            (unsigned long long)o.h2d, (unsigned long long)o.d2d_dev,
                            (unsigned long long)o.d2d_mapped, (unsigned long long)o.host_frame,
                            (unsigned long long)o.calls_d2h, (unsigned long long)o.calls_h2d,
                            (unsigned long long)o.calls_d2d, (unsigned long long)o.syncs,
                            (unsigned long long)o.hazards, (unsigned long long)o.rbw,
                            (unsigned long long)o.kind_mismatch,
                            (unsigned long long)o.tok_bad, (unsigned long long)o.blk_bad,
                            (unsigned long long)o.stale_ok, (unsigned long long)o.stale_bad,
                            (unsigned long long)o.frame_shadow, o.instrument_bad,
                            pass ? "PASS" : "FAIL");
        }
        if (!sc.parity.empty() && arm_lo == 0 && arm_hi == 3) {
            size_t pos = 0;
            while (pos < sc.parity.size()) {
                size_t end = sc.parity.find(';', pos);
                std::string grp = sc.parity.substr(pos, end == std::string::npos ? end : end - pos);
                std::vector<int> idx;
                for (size_t k = 0; k < grp.size(); ++k)
                    if (grp[k] >= '0' && grp[k] <= '3') idx.push_back(grp[k] - '0');
                for (size_t k = 1; k < idx.size(); ++k) {
                    const std::string a = sig(agg[idx[0]]), b = sig(agg[idx[k]]);
                    if (a != b) {
                        failures++;
                        std::printf("%s\tPARITY\t%s vs %s\n  %s\n  %s\n", sc.name.c_str(),
                                    g_arm[idx[0]], g_arm[idx[k]], a.c_str(), b.c_str());
                    }
                }
                if (end == std::string::npos) break;
                pos = end + 1;
            }
        }
        if (!quiet && !sc.note.empty()) std::printf("#   %s: %s\n", sc.name.c_str(), sc.note.c_str());
    }
    std::printf("# rows=%d failures=%d\n", rows, failures);
    return failures ? 1 : 0;
}
