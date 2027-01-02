// D187 host tests: router parity/ties/NaN/pad, window S1/2/4/8 x topk,
// rank boundaries 171/171/170, whole-record mask union + C>1 shared runs,
// slot-order inverse vs reorder/rank/FMA mutants, 75/75/74 shard disproof,
// counters + 64-batch cost matrix for ME12/coordinator.
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "d187_router.hpp"
using namespace d187;

static long g_checks = 0, g_fails = 0;
static void ck(bool ok, const char* what) {
    ++g_checks;
    if (!ok) { ++g_fails; std::printf("FAIL %s\n", what); }
}
static void ckf(bool ok, const char* fmt, ...) {
    ++g_checks;
    if (ok) return;
    ++g_fails;
    char b[512]; va_list ap; va_start(ap, fmt);
    std::vsnprintf(b, sizeof b, fmt, ap); va_end(ap);
    std::printf("FAIL %s\n", b);
}
static u32 rng_state = 0x1234abcd;
static u32 xrnd() { rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5; return rng_state; }
static float urand(float lo, float hi) {
    return lo + (hi - lo) * float(xrnd() >> 8) * (1.0f / 16777216.0f);
}

// ---------------- reference routing (std::stable_sort, independent code) ---
static int64_t ref_ord(float x) {
    u32 b = fbits(x);
    if ((b & 0x7fffffffu) > 0x7f800000u) b = 0x7f800000u;
    int32_t s; std::memcpy(&s, &b, 4);
    int64_t o;
    if (s < 0) { int32_t t; u32 q = b ^ 0x7fffffffu; std::memcpy(&t, &q, 4); o = t; }
    else o = s;
    return o;
}
static void ref_route(const float* logits, const float* bias, u32 E, u32 K,
                      bool pad, float scale, TokenRoute& out) {
    out = TokenRoute{}; out.padding = pad;
    out.id.assign(K, -1); out.w.assign(K, 0.f);
    std::vector<u32> ord(E);
    for (u32 e = 0; e < E; ++e) ord[e] = e;
    std::vector<float> keyf(E);
    for (u32 e = 0; e < E; ++e) keyf[e] = logits[e] + bias[e];
    std::stable_sort(ord.begin(), ord.end(), [&](u32 a, u32 b) {
        int64_t ka = ref_ord(keyf[a]), kb = ref_ord(keyf[b]);
        if (ka != kb) return ka > kb;
        return a < b;
    });
    float sum = 0.f;
    for (u32 k = 0; k < K; ++k) {
        out.id[k] = i32(ord[k]);
        out.w[k] = sigmoid_decl(logits[ord[k]]);
        sum = fadd(sum, out.w[k]);
    }
    for (u32 k = 0; k < K; ++k) out.w[k] = fmul(fdiv(out.w[k], sum), scale);
    if (pad) for (u32 k = 0; k < K; ++k) { out.id[k] = -1; out.w[k] = 0.f; }
}

static void test_route_parity() {
    const u32 E = 512;
    std::vector<float> logits(4 * E), bias(E), logits2(2 * E);
    for (u32 e = 0; e < E; ++e) bias[e] = urand(-0.5f, 0.5f);
    // random + topk sweep
    for (u32 K : {1u, 2u, 4u, 8u, 10u}) {
        for (u32 m = 0; m < 4; ++m)
            for (u32 e = 0; e < E; ++e) logits[m * E + e] = urand(-3.f, 3.f);
        Counters c{};
        std::vector<TokenRoute> r(4);
        for (u32 m = 0; m < 4; ++m)
            route_token(logits.data() + m * E, bias.data(), E, K, m, m == 2, kRoutedScale, c, r[m]);
        for (u32 m = 0; m < 4; ++m) {
            TokenRoute ref;
            ref_route(logits.data() + m * E, bias.data(), E, K, m == 2, kRoutedScale, ref);
            ck(r[m].id == ref.id, "route ids parity");
            bool wb = true;
            for (u32 k = 0; k < K; ++k) wb = wb && (fbits(r[m].w[k]) == fbits(ref.w[k]));
            ck(wb, "route weights parity bits");
        }
        ck(c.tokens == 0, "route_token does not bump tokens");
        ck(c.padded_tokens == 1, "padded token counted");
        ck(c.route_key_ops == 4 * 2 * E, "key ops charged");
        ck(c.sigmoid_evals == 4 * K, "sigmoid ops charged");
        ck(c.route_sort_cmp > 0 && c.route_sort_moves > 0, "topk sort charged");
        ck(c.route_norm_ops == 4 * K * 3, "norm ops charged");
        for (u32 m : {0u, 1u, 3u}) {  // shared dense excluded: routed weights sum 3.16
            float wsum = 0.f;
            for (u32 k = 0; k < K; ++k) wsum = fadd(wsum, r[m].w[k]);
            ckf(std::fabs(wsum - kRoutedScale) < 1e-5f, "routed weight sum=3.16 topk=%u", K);
        }
    }
    // tie: all equal keys -> smaller expert id first
    for (u32 e = 0; e < E; ++e) { logits[e] = -10.f; bias[e] = 0.f; }
    logits[500] = 5.f; logits[3] = 5.f; logits[7] = 5.f; logits[0] = 5.f;  // all key 5
    Counters c{};
    TokenRoute r;
    route_token(logits.data(), bias.data(), E, 10, 0, false, kRoutedScale, c, r);
    ck(r.id[0] == 0 && r.id[1] == 3 && r.id[2] == 7 && r.id[3] == 500, "tie smaller id first");
    // signed zero: key=logit+bias keeps -0 only if both are -0 (IEEE -0+-0=-0);
    // packed int32 puts +0 above -0, unlike plain float == tie.
    for (u32 e = 0; e < E; ++e) { logits[0 * E + e] = -100.f; bias[e] = 0.f; }
    logits[10] = +0.0f; logits[2] = -0.0f; bias[2] = -0.0f;
    route_token(logits.data(), bias.data(), E, 2, 0, false, kRoutedScale, c, r);
    ck(r.id[0] == 10 && r.id[1] == 2, "signed zero ordered +0 above -0");
    // NaN key -> +inf, selected first; weight NaN propagates
    for (u32 e = 0; e < E; ++e) { logits[e] = -100.f; bias[e] = 0.f; }
    logits[77] = std::nanf("");
    route_token(logits.data(), bias.data(), E, 2, 0, false, kRoutedScale, c, r);
    ck(r.id[0] == 77, "NaN key maps +inf first");
    ck(std::isnan(r.w[0]) && std::isnan(r.w[1]), "NaN weight propagates");
    // padding via route_batch
    bool pad[2] = {false, true};
    for (u32 i = 0; i < 2 * E; ++i) logits2[i] = urand(-1.f, 1.f);
    std::vector<TokenRoute> rr; Counters cb{};
    route_batch(logits2.data(), bias.data(), 2, E, 5, pad, kRoutedScale, rr, cb);
    ck(cb.tokens == 2 && cb.padded_tokens == 1, "batch tokens/pad");
    bool pz = true;
    for (u32 k = 0; k < 5; ++k) pz = pz && rr[1].id[k] == -1 && rr[1].w[k] == 0.f;
    ck(pz, "padded route ids/weights");
}

// ---------------- plan invariants + independent counter audit --------------
static void audit_plan(const Plan& p, const PlanCfg& cfg, const char* tag) {
    ckf(p.routes.size() == cfg.S && p.windows.size() == (cfg.S + cfg.window_tokens - 1) / cfg.window_tokens,
        "%s window count", tag);
    u64 slots_tot = 0, runs_tot = 0, ent_tot = 0, dup_tot = 0;
    u64 gactm = 0, gactb = 0, gmetam = 0, gmetab = 0, grloc = 0, grrem = 0, grpkt = 0;
    u64 runsr[kMaxRanks] = {}, slotsr[kMaxRanks] = {};
    u64 maskread = 0, maskcopy = 0, maskor = 0, maskstore = 0, maskbytes = 0;
    u64 rec_reads = 0, recbytes = 0, sharedwin = 0, sharedrows = 0, sharedbytes = 0;
    std::vector<u8> gseen(cfg.num_experts, 0);
    for (u32 wi = 0; wi < p.windows.size(); ++wi) {
        const WindowPlan& w = p.windows[wi];
        ckf(w.index == wi && w.token0 == wi * cfg.window_tokens && w.M > 0 &&
                w.M <= cfg.window_tokens && w.slots == w.M * cfg.top_k,
            "%s window geom %u", tag, wi);
        const u32 U = w.U();
        ckf(w.slot_z.size() == w.slots && w.slot_rank.size() == w.slots && w.rec.size() == w.slots,
            "%s slot map sizes", tag);
        u64 wch[9] = {}, wsh = 0, wmax = 0;
        for (u32 z = 0; z < U; ++z) {
            const ExpertRun& r = w.experts[z];
            ckf(r.z == z && (z == 0 || w.experts[z - 1].expert < r.expert), "%s z sorted", tag);
            ckf(r.rank == expert_rank(r.expert, cfg.num_experts, cfg.ranks) &&
                    r.local_rec == local_rec_of(r.expert, cfg.num_experts, cfg.ranks),
                "%s owner %u", tag, r.expert);
            ckf(r.C == r.entries.size() && r.C >= 1 && r.C <= 8, "%s C", tag);
            u32 mask = 0; u32 prevg = 0;
            for (size_t ei = 0; ei < r.entries.size(); ++ei) {
                const Entry& e = r.entries[ei];
                const u32 m = e.token - w.token0;
                ckf(e.z == z && e.wslot == e.gslot - w.token0 * cfg.top_k &&
                        e.gslot == e.token * cfg.top_k + e.k && e.token < cfg.S && e.k < cfg.top_k,
                    "%s entry map", tag);
                ckf(ei == 0 || e.gslot > prevg, "%s entries gslot asc", tag);
                prevg = e.gslot;
                ckf(p.routes[e.token].id[e.k] == i32(r.expert), "%s entry route id", tag);
                ckf(fbits(p.routes[e.token].w[e.k]) == fbits(e.weight), "%s entry weight", tag);
                ckf(w.slot_z[e.wslot] == z && w.slot_rank[e.wslot] == r.rank &&
                        w.rec[e.wslot] == ((r.local_rec << 16) | z),
                    "%s slot_z/rank/rec", tag);
                mask |= 1u << m;
            }
            ckf(mask == r.token_mask, "%s token_mask", tag);
            wch[r.C < 8u ? r.C : 8u]++;
            if (r.C >= 2) ++wsh;
            if (r.C > wmax) wmax = r.C;
            if (!gseen[r.expert]) gseen[r.expert] = 1;
        }
        for (int i = 0; i < 9; ++i)
            ckf(w.ctr.c_hist[i] == wch[i], "%s window c_hist[%d]", tag, i);
        ckf(w.ctr.shared_runs == wsh && w.ctr.max_c == wmax, "%s window C max/shared", tag);
        for (u32 q = 0; q < w.slots; ++q) {
            const u32 m = q / cfg.top_k, k = q % cfg.top_k;
            const u32 m_abs = w.token0 + m;
            if (p.routes[m_abs].id[k] < 0) {
                ckf(w.slot_z[q] == 0xffffffffu && w.slot_rank[q] == 0xffffffffu && w.rec[q] == 0,
                    "%s pad slot", tag);
            } else {
                ckf(w.slot_z[q] < U && w.slot_rank[q] == expert_rank(u32(p.routes[m_abs].id[k]),
                        cfg.num_experts, cfg.ranks), "%s slot owner", tag);
            }
        }
        // ranks coverage + launch views
        u32 launch_cover = 0;
        u64 wmetam = 0, wmetab = 0;
        for (u32 r = 0; r < cfg.ranks; ++r) {
            const RankPlan& rp = w.ranks[r];
            u32 flat = 0;
            for (u32 ri : rp.run_ids) {
                const ExpertRun& er = w.experts[ri];
                ckf(er.rank == r && er.z == ri, "%s rank run id", tag);
                ++runsr[r];
                for (const Entry& e : er.entries) {
                    ckf(rp.launch_wslot[flat] == e.wslot && rp.launch_gslot[flat] == e.gslot &&
                            rp.launch_rec[flat] == ((er.local_rec << 16) | ri) &&
                            rp.launch_z[flat] == ri,
                        "%s launch flat", tag);
                    ++flat; ++slotsr[r]; ++launch_cover;
                }
            }
            ckf(flat == rp.launch_gslot.size() && flat == rp.launch_wslot.size() &&
                    flat == rp.launch_rec.size() && flat == rp.launch_z.size(), "%s launch sizes", tag);
            if (!rp.run_ids.empty()) { ++wmetam; wmetab += rp.run_ids.size() * kMetaRunHdr + flat * kMetaEntry; }
        }
        {
            u32 padn = 0; for (u32 q = 0; q < w.slots; ++q) padn += (w.slot_z[q] == 0xffffffffu);
            ckf(launch_cover == w.slots - padn, "%s launch cover count", tag);
        }
        // counter formula
        u64 ent = 0; for (const ExpertRun& r : w.experts) ent += r.C;
        ckf(w.ctr.route_entries == ent && w.ctr.unique_runs == U &&
                w.ctr.dup_routes == ent - U, "%s dup counters", tag);
        ckf(w.ctr.mask_slot_read_words == ent * p.G && w.ctr.mask_copy_words == u64(U) * p.G &&
                w.ctr.mask_dup_or_ops == (ent - U) * p.G &&
                w.ctr.mask_store_words == u64(U) * p.G &&
                w.ctr.mask_store_bytes == u64(U) * p.G * 4u, "%s mask cost", tag);
        ckf(w.ctr.record_reads == U && w.ctr.record_bytes == u64(U) * p.geom.rec,
            "%s record cost", tag);
        ckf(w.ctr.shared_windows == 1 && w.ctr.shared_rows == w.M &&
                w.ctr.shared_w2_bytes == cfg.shared_w2_bytes_per_window, "%s shared cost", tag);
        ckf(w.ctr.inv_map_writes == w.slots && w.ctr.inv_rank_writes == w.slots, "%s inv map cost", tag);
        ckf(w.ctr.entry_writes == ent && w.ctr.rec_writes == ent &&
                w.ctr.launch_slot_writes == ent, "%s write counters", tag);
        // independent messages
        u64 wactm = 0, wactb = 0, wrloc = 0, wrrem = 0, wrpkt = 0;
        for (u32 m = 0; m < w.M; ++m) {
            const TokenRoute& tr = p.routes[w.token0 + m];
            u32 rm = 0;
            for (u32 k = 0; k < cfg.top_k; ++k)
                if (tr.id[k] >= 0) rm |= 1u << expert_rank(u32(tr.id[k]), cfg.num_experts, cfg.ranks);
            if (!rm) continue;
            u32 home = home_rank_of(w.token0 + m, cfg);
            if (home < cfg.ranks) rm &= ~(1u << home);
            u32 n = 0; for (u32 r = 0; r < cfg.ranks; ++r) n += (rm >> r) & 1u;
            wactm += n; wactb += u64(n) * cfg.token_in_bytes;
        }
        u64 mat[kMaxRanks][kMaxRanks] = {};
        for (u32 m = 0; m < w.M; ++m) {
            const TokenRoute& tr = p.routes[w.token0 + m];
            u32 home = home_rank_of(w.token0 + m, cfg);
            for (u32 k = 0; k < cfg.top_k; ++k) {
                if (tr.id[k] < 0) continue;
                u32 owner = w.slot_rank[m * cfg.top_k + k];
                if (owner == home) ++wrloc; else { ++wrrem; ++mat[owner][home]; }
            }
        }
        for (u32 a = 0; a < cfg.ranks; ++a)
            for (u32 bb = 0; bb < cfg.ranks; ++bb) wrpkt += mat[a][bb] != 0;
        ckf(w.ctr.act_msgs == wactm && w.ctr.act_bytes == wactb &&
                w.ctr.meta_msgs == wmetam && w.ctr.meta_bytes == wmetab,
            "%s act/meta msgs", tag);
        ckf(w.ctr.result_local_rows == wrloc && w.ctr.result_remote_rows == wrrem &&
                w.ctr.result_packets == wrpkt &&
                w.ctr.result_payload_bytes == wrrem * u64(p.N) * 4u &&
                w.ctr.result_hdr_bytes == wrpkt * kResultHdr &&
                w.ctr.result_bytes == w.ctr.result_payload_bytes + w.ctr.result_hdr_bytes,
            "%s result msgs", tag);
        gactm += wactm; gactb += wactb; gmetam += wmetam; gmetab += wmetab;
        grloc += wrloc; grrem += wrrem; grpkt += wrpkt;
        slots_tot += w.slots; runs_tot += w.ctr.unique_runs; ent_tot += w.ctr.route_entries;
        dup_tot += w.ctr.dup_routes;
        maskread += w.ctr.mask_slot_read_words; maskcopy += w.ctr.mask_copy_words;
        maskor += w.ctr.mask_dup_or_ops; maskstore += w.ctr.mask_store_words;
        maskbytes += w.ctr.mask_store_bytes;
        rec_reads += w.ctr.record_reads; recbytes += w.ctr.record_bytes;
        sharedwin += w.ctr.shared_windows; sharedrows += w.ctr.shared_rows;
        sharedbytes += w.ctr.shared_w2_bytes;
    }
    ckf(p.ctr.windows == p.windows.size() && p.ctr.route_entries == ent_tot &&
            p.ctr.unique_runs == runs_tot && p.ctr.dup_routes == dup_tot,
        "%s plan totals", tag);
    ckf(p.ctr.act_msgs == gactm && p.ctr.act_bytes == gactb &&
            p.ctr.meta_msgs == gmetam && p.ctr.meta_bytes == gmetab,
        "%s act/meta msgs", tag);
    ckf(p.ctr.result_local_rows == grloc && p.ctr.result_remote_rows == grrem &&
            p.ctr.result_packets == grpkt &&
            p.ctr.result_payload_bytes == grrem * u64(p.N) * 4u &&
            p.ctr.result_hdr_bytes == grpkt * kResultHdr &&
            p.ctr.result_bytes == p.ctr.result_payload_bytes + p.ctr.result_hdr_bytes,
        "%s result msgs", tag);
    ckf(p.ctr.mask_slot_read_words == maskread && p.ctr.mask_copy_words == maskcopy &&
            p.ctr.mask_dup_or_ops == maskor && p.ctr.mask_store_words == maskstore &&
            p.ctr.mask_store_bytes == maskbytes,
        "%s mask totals", tag);
    ckf(p.ctr.record_reads == rec_reads && p.ctr.record_bytes == recbytes &&
            p.ctr.shared_windows == sharedwin && p.ctr.shared_rows == sharedrows &&
            p.ctr.shared_w2_bytes == sharedbytes, "%s record/shared totals", tag);
    ckf(p.ctr.inv_map_writes == slots_tot && p.ctr.inv_rank_writes == slots_tot,
        "%s inv map writes", tag);
    // global unique + cross-window rereads
    u64 gu = 0; for (u8 x : gseen) gu += x;
    ckf(p.ctr.cross_window_rereads == runs_tot - gu, "%s cross window rereads", tag);
    ckf(p.total_slots == cfg.S * cfg.top_k && p.inv_slot.size() == p.total_slots &&
            p.inv_rank.size() == p.total_slots && p.inv_weight.size() == p.total_slots,
        "%s inverse arrays", tag);
    for (u32 g = 0; g < p.total_slots; ++g) {
        u32 m = g / cfg.top_k, k = g % cfg.top_k;
        ckf(p.inv_slot[g] == g, "%s inv identity", tag);
        if (p.routes[m].id[k] < 0)
            ckf(p.inv_rank[g] == 0xffffffffu && p.inv_weight[g] == 0.f, "%s inv pad", tag);
        else
            ckf(p.inv_rank[g] == expert_rank(u32(p.routes[m].id[k]), cfg.num_experts, cfg.ranks) &&
                    fbits(p.inv_weight[g]) == fbits(p.routes[m].w[k]), "%s inv rank/w", tag);
    }
    // per-rank runs total
    for (u32 r = 0; r < cfg.ranks; ++r)
        ckf(p.ctr.runs_rank[r] == runsr[r] && p.ctr.slots_rank[r] == slotsr[r],
            "%s rank totals %s%u", tag, "", r);
    // c_hist/max_c sum across windows
    u64 total_ch[9] = {}; u64 tsh = 0; u64 tmax = 0;
    for (const WindowPlan& w : p.windows) {
        for (int i = 0; i < 9; ++i) total_ch[i] += w.ctr.c_hist[i];
        tsh += w.ctr.shared_runs; if (w.ctr.max_c > tmax) tmax = w.ctr.max_c;
    }
    for (int i = 0; i < 9; ++i)
        ckf(p.ctr.c_hist[i] == total_ch[i], "%s c_hist[%d]", tag, i);
    ckf(p.ctr.shared_runs == tsh && p.ctr.max_c == tmax, "%s shared_runs/max_c", tag);
    (void)maskstore; (void)maskbytes; (void)recbytes; (void)sharedbytes;
}

static void test_plan_sweep() {
    const u32 E = 512;
    std::vector<float> bias(E);
    for (u32 e = 0; e < E; ++e) bias[e] = urand(-0.3f, 0.3f);
    for (u32 S : {1u, 2u, 4u, 8u}) {
        for (u32 K : {1u, 2u, 4u, 8u, 10u}) {
            PlanCfg cfg{}; cfg.S = S; cfg.top_k = K; cfg.window_tokens = 4;
            cfg.N = 8; cfg.K = 64;
            std::vector<float> logits(size_t(S) * E);
            for (auto& v : logits) v = urand(-2.5f, 2.5f);
            Plan p; u32 err = plan_and_route(logits.data(), bias.data(), nullptr, cfg, p);
            ckf(err == kErrNone, "sweep plan err S%u K%u", S, K);
            if (err) continue;
            char tag[64]; std::snprintf(tag, sizeof tag, "S%uK%u", S, K);
            audit_plan(p, cfg, tag);
            ckf(p.windows.size() == (S + 3) / 4, "sweep window count");
            if (cfg.window_tokens == 4)
                ckf(p.windows[0].slots <= 40, "compact <=40 slots");
        }
    }
    // S=8 window=8 single-window compare
    {
        PlanCfg cfg{}; cfg.S = 8; cfg.top_k = 10; cfg.window_tokens = 8; cfg.N = 8; cfg.K = 64;
        std::vector<float> logits(8 * E);
        for (auto& v : logits) v = urand(-2.5f, 2.5f);
        Plan p; u32 err = plan_and_route(logits.data(), bias.data(), nullptr, cfg, p);
        ckf(err == kErrNone && p.windows.size() == 1 && p.windows[0].slots == 80, "S8 single window");
        audit_plan(p, cfg, "S8W8");
    }
    // home_mode=1 audit
    {
        PlanCfg cfg{}; cfg.S = 8; cfg.top_k = 10; cfg.window_tokens = 4; cfg.N = 8; cfg.K = 64;
        cfg.home_mode = 1;
        std::vector<float> logits(8 * E);
        for (auto& v : logits) v = urand(-2.5f, 2.5f);
        Plan p; plan_and_route(logits.data(), bias.data(), nullptr, cfg, p);
        audit_plan(p, cfg, "home0");
        ck(p.ctr.result_local_rows > 0 && p.ctr.result_remote_rows > 0, "home0 has local+remote");
    }
    // validation errors
    {
        PlanCfg cfg{}; cfg.S = 1; cfg.top_k = 2; cfg.window_tokens = 4; cfg.N = 8; cfg.K = 64;
        std::vector<TokenRoute> r(1);
        r[0] = explicit_route(0, {5, 5}, {0.5f, 0.5f});
        Plan p; Counters base{};
        ck(build_plan(r, cfg, p, &base) & kErrDuplicate, "dup route in token rejected");
        r[0] = explicit_route(0, {-1, 2}, {0.f, 0.5f});
        ck(build_plan(r, cfg, p, &base) & kErrRoute, "padding nonzero weight rejected");
    }
}

// ---------------- cancellation witnesses (reorder/rank/FMA) ----------------
static void test_cancellation() {
    const u32 E = 512;
    std::vector<float> logits(E, -1000.f), bias(E, 0.f);
    logits[170] = 24.f; logits[171] = 23.f; logits[342] = 22.f; logits[341] = 21.f;
    Counters rc{};
    TokenRoute tr;
    route_token(logits.data(), bias.data(), E, 4, 0, false, kRoutedScale, rc, tr);
    ck(tr.id[0] == 170 && tr.id[1] == 171 && tr.id[2] == 342 && tr.id[3] == 341,
       "boundary route k order");
    bool eqw = true;
    for (u32 k = 1; k < 4; ++k) eqw = eqw && fbits(tr.w[k]) == fbits(tr.w[0]);
    ck(eqw, "high-logit sigmoid all 1.0f -> equal weights");
    ck(expert_rank(170) == 0 && local_rec_of(170) == 170, "rank0 boundary 170");
    ck(expert_rank(171) == 1 && local_rec_of(171) == 0, "rank1 boundary 171");
    ck(expert_rank(341) == 1 && local_rec_of(341) == 170, "rank1 boundary 341");
    ck(expert_rank(342) == 2 && local_rec_of(342) == 0, "rank2 boundary 342");
    ck(expert_rank(511) == 2 && local_rec_of(511) == 169, "rank2 boundary 511");
    PlanCfg cfg{}; cfg.S = 1; cfg.top_k = 4; cfg.window_tokens = 4; cfg.N = 4; cfg.K = 64;
    std::vector<TokenRoute> routes{tr};
    Plan p; Counters base = rc;
    ck(build_plan(routes, cfg, p, &base) == kErrNone, "cancel plan");
    const float A = 134217728.f;  // 2^27
    std::vector<float> y(4 * cfg.N);
    for (u32 k = 0; k < 4; ++k) {
        float v = (k == 0) ? A : (k == 2) ? -A : 1.0f;
        for (u32 n = 0; n < cfg.N; ++n) y[k * cfg.N + n] = v * float(n + 1);
    }
    std::vector<float> o0(cfg.N), o1(cfg.N), o2(cfg.N);
    Counters c0{}, c1{}, c2{};
    scatter_inverse(p, y.data(), o0.data(), c0, kSlotOrder);
    scatter_inverse(p, y.data(), o1.data(), c1, kExpertOrder);
    scatter_inverse(p, y.data(), o2.data(), c2, kRankPartialOrder);
    // independent oracle slot order
    bool ok = true, d1 = false, d2 = false;
    for (u32 n = 0; n < cfg.N; ++n) {
        float acc = 0.f;
        for (u32 k = 0; k < 4; ++k)
            acc = fadd(acc, fmul(tr.w[k], y[k * cfg.N + n]));
        ok = ok && fbits(acc) == fbits(o0[n]);
        d1 = d1 || fbits(o0[n]) != fbits(o1[n]);
        d2 = d2 || fbits(o0[n]) != fbits(o2[n]);
    }
    ck(ok, "slot-order inverse == oracle bits");
    ck(d1 && d2, "expert-id and rank-partial mutants differ on cancellation");
    ck(c0.inv_muls == 4u * cfg.N && c0.inv_adds == 4u * cfg.N &&
           c0.inv_weight_reads == 4 && c0.inv_y_read_bytes == 4u * cfg.N * 4u &&
           c0.inv_out_write_bytes == cfg.N * 4u, "slot-order inverse counters");
    ck(c1.inv_sort_cmp > 0 && c1.inv_sort_moves > 0, "expert-order mutant charges sort");
    ck(c2.inv_rank_merge_adds == cfg.ranks * cfg.N, "rank mutant charges merge adds");
    std::printf("WITNESS reorder/rank col0: slot=%08x expert=%08x rank=%08x (A=%g eps*w=%g)\n",
                fbits(o0[0]), fbits(o1[0]), fbits(o2[0]), A, fmul(tr.w[0], 1.f));

    // FMA vs separate mul/add witness search (deterministic)
    std::vector<TokenRoute> r2(1);
    r2[0] = explicit_route(0, {0, 1}, {tr.w[0], tr.w[0]});
    PlanCfg cfg2 = cfg; cfg2.top_k = 2; cfg2.N = 1;
    Plan p2; Counters b2{};
    ck(build_plan(r2, cfg2, p2, &b2) == kErrNone, "fma plan");
    bool found = false;
    float fy0 = 0.f, fy1 = 0.f;
    for (u32 it = 0; it < 20000 && !found; ++it) {
        u32 ex0 = 0x3f000000u + (xrnd() % 0x10000000u);
        u32 ex1 = 0x3f000000u + (xrnd() % 0x10000000u);
        float y0 = bitsf(ex0 | ((xrnd() & 1u) << 31));
        float y1 = bitsf(ex1 | ((xrnd() & 1u) << 31));
        float acc = fmul(tr.w[0], y0);
        float a0 = fadd(acc, fmul(tr.w[0], y1));
        float a3 = std::fma(tr.w[0], y1, acc);
        if (fbits(a0) != fbits(a3)) { found = true; fy0 = y0; fy1 = y1; break; }
    }
    ck(found, "found FMA witness");
    if (found) {
        std::vector<float> y2{fy0, fy1};
        std::vector<float> z0(1), z3(1);
        Counters ca{}, cb{};
        scatter_inverse(p2, y2.data(), z0.data(), ca, kSlotOrder);
        scatter_inverse(p2, y2.data(), z3.data(), cb, kFmaSlotOrder);
        ck(fbits(z0[0]) != fbits(z3[0]), "FMA mutant differs");
        ck(cb.inv_fmas == 2 && cb.inv_muls == 0 && cb.inv_adds == 0, "fma counter");
        std::printf("WITNESS fma: y=[%g,%g] slot=%08x fma=%08x\n",
                    fy0, fy1, fbits(z0[0]), fbits(z3[0]));
    }
    // padding token inverse -> +0 bits
    std::vector<TokenRoute> rp(1);
    rp[0] = explicit_route(0, {-1, -1}, {0.f, 0.f}, true);
    Plan pp; Counters bp{};
    ck(build_plan(rp, cfg2, pp, &bp) == kErrNone, "pad plan");
    std::vector<float> ypad(2, 123.f), opad(1, 9.f);
    Counters cp{};
    scatter_inverse(pp, ypad.data(), opad.data(), cp);
    ck(fbits(opad[0]) == 0 && cp.inv_muls == 0 && cp.inv_adds == 0, "padding inverse +0 no ops");
}

// ---------------- boundary run/rank coverage + compat view -----------------
static void test_rank_boundaries() {
    PlanCfg cfg{}; cfg.S = 4; cfg.top_k = 4; cfg.window_tokens = 4; cfg.N = 8; cfg.K = 64;
    std::vector<TokenRoute> r(4);
    r[0] = explicit_route(0, {170, 171, 342, 511}, {0.9f, 0.8f, 0.7f, 0.6f});
    r[1] = explicit_route(1, {171, 170, 341, 342}, {0.5f, 0.4f, 0.3f, 0.2f});
    r[2] = explicit_route(2, {0, 341, 511, 170}, {0.11f, 0.12f, 0.13f, 0.14f});
    r[3] = explicit_route(3, {511, 342, 171, 0}, {0.21f, 0.22f, 0.23f, 0.24f});
    Plan p; Counters base{};
    ck(build_plan(r, cfg, p, &base) == kErrNone, "boundary plan");
    audit_plan(p, cfg, "boundary");
    const WindowPlan& w = p.windows[0];
    ck(w.U() == 6, "boundary U=6");
    // exact rank run membership
    for (u32 z = 0; z < w.U(); ++z) {
        const ExpertRun& e = w.experts[z];
        u32 rk = expert_rank(e.expert);
        bool in = false; for (u32 ri : w.ranks[rk].run_ids) in = in || ri == z;
        ck(in, "expert in owner rank run");
    }
    ck(w.ranks[0].run_ids.size() == 2 && w.ranks[1].run_ids.size() == 2 &&
           w.ranks[2].run_ids.size() == 2, "runs split 2/2/2 across ranks");
    std::vector<CompatEntry> ce;
    compat_entries(w, ce);
    ck(ce.size() == w.U(), "compat entry count");
    bool cm = true;
    for (u32 z = 0; z < ce.size(); ++z) {
        cm = cm && ce[z].expert_id == w.experts[z].expert &&
             ce[z].token_mask == w.experts[z].token_mask;
        for (const Entry& e : w.experts[z].entries)
            cm = cm && ce[z].slot_k[e.token] == e.k;
    }
    ck(cm, "compat token_mask/slot_k");
    // negative control: off-by-one owner threshold puts 171 on rank0 -> wrong local_rec/run
    ck(expert_rank(171) != 0 && local_rec_of(171) == 0, "rank boundary not offbyone");
    // K-shard 75/75/74 vs whole 224 witness
    std::vector<float> contrib(224, 0.f);
    contrib[0] = 16777216.f;                       // 2^24
    for (u32 g = 75; g < 150; ++g) contrib[g] = 0.5f;
    contrib[150] = -16777216.f;
    float whole = 0.f; for (float v : contrib) whole = fadd(whole, v);
    float p0 = 0.f, p1 = 0.f, p2 = 0.f;
    for (u32 g = 0; g < 75; ++g) p0 = fadd(p0, contrib[g]);
    for (u32 g = 75; g < 150; ++g) p1 = fadd(p1, contrib[g]);
    for (u32 g = 150; g < 224; ++g) p2 = fadd(p2, contrib[g]);
    float shard = fadd(fadd(p0, p1), p2);
    ck(fbits(whole) == 0u && fbits(shard) != 0u, "75/75/74 shard differs from whole 224");
    std::printf("WITNESS kshard: whole=%08x shard=%08x (p0=%g p1=%g p2=%g)\n",
                fbits(whole), fbits(shard), p0, p1, p2);
    // production geometry
    W2Geom g = whole_w2_geom();
    ck(g.N == 1536 && g.K == 7168 && g.G == 224 && g.ss == 1536 && g.cs == 768 &&
           g.stride == 26112 && g.rec == 5849216ull, "whole geometry 5849216");
    RankRecordMap m0 = rank_record_map(0, g), m1 = rank_record_map(1, g), m2 = rank_record_map(2, g);
    ck(m0.Rlay == 171 && m1.Rlay == 171 && m2.Rlay == 170 &&
           m0.lo == 0 && m1.lo == 171 && m2.lo == 342 &&
           m0.rank_bytes == 171ull * g.rec && m2.rank_bytes == 170ull * g.rec,
       "rank maps 171/171/170");
    ck(record_offset(171, g) == 0 && record_offset(342, g) == 0 &&
           record_offset(170, g) == 170ull * g.rec, "local record offsets");
}

// ---------------- tiny whole-record run union + shared C>1 + inverse ------
static void test_record_masks_shared() {
    const W2Geom gm = make_w2_geom(8, 64);  // G=2, ss=128, cs=128, stride=4224
    ck(gm.G == 2 && gm.ss == 128 && gm.cs == 128 && gm.stride == 4224 &&
           gm.rec == 128 + 2 * 4224, "tiny geom");
    const u32 exps[] = {0, 170, 171, 341, 342, 511};
    std::vector<std::vector<u8>> recs(512);
    for (u32 e : exps) {
        recs[e].assign(gm.rec, 0u);
        for (u32 i = 0; i < 128; ++i) recs[e][i] = u8(0x5a);
        u32 hs = 0x9e3779b9u * (e + 1u);
        for (u32 g = 0; g < gm.G; ++g) {
            u8* blk = recs[e].data() + 128 + size_t(g) * gm.stride;
            for (u32 n = 0; n < gm.N; ++n) blk[n] = 127u;  // E8M0 2^0
            u8* cols = blk + gm.ss;
            for (u32 j = 0; j < 32; ++j) {
                for (u32 n = 0; n < gm.N; ++n) {
                    hs ^= hs << 13; hs ^= hs >> 17; hs ^= hs << 5;
                    u8 code = u8(hs & 7u);  // 0..7 (no 255 scale; signed codes 0..7)
                    u8& byte = cols[size_t(j) * gm.cs + (n >> 1)];
                    if (n & 1u) byte = u8((byte & 0x0fu) | (code << 4));
                    else byte = u8((byte & 0xf0u) | code);
                }
            }
        }
    }
    PlanCfg cfg{}; cfg.S = 4; cfg.top_k = 4; cfg.window_tokens = 4;
    cfg.N = gm.N; cfg.K = gm.K;
    std::vector<TokenRoute> routes(4);
    routes[0] = explicit_route(0, {170, 171, 342, 511}, {0.9f, 0.8f, 0.7f, 0.6f});
    routes[1] = explicit_route(1, {170, 171, 342, 511}, {0.1f, 0.2f, 0.3f, 0.4f});
    routes[2] = explicit_route(2, {170, 0, 341, 511}, {0.55f, 0.45f, 0.35f, 0.25f});
    routes[3] = explicit_route(3, {171, 342, 170, 0}, {0.15f, 0.25f, 0.35f, 0.45f});
    Plan p; Counters base{};
    ck(build_plan(routes, cfg, p, &base) == kErrNone, "tiny record plan");
    audit_plan(p, cfg, "tinyrec");
    WindowPlan& w = p.windows[0];
    const u32 G = p.G, N = p.N, slots = w.slots;
    // per-slot activation/mask (window-local slot q = m*K+k)
    const float vals[5] = {0.f, 1.f, -1.f, 2.f, -2.f};
    std::vector<float> act(slots * G * 32, 0.f);
    std::vector<u32> smask(slots * G, 0u);
    for (u32 q = 0; q < slots; ++q) {
        for (u32 g = 0; g < G; ++g) {
            u32 msk = 0;
            for (u32 j = 0; j < 32; ++j) {
                u32 h = (q * 131u + g * 17u + j * 7u + 3u) * 2654435761u;
                float v = vals[(h >> 20) % 5u];
                if (v != 0.f) msk |= 1u << j;
                else if (((h >> 8) & 15u) == 0u) msk |= 1u << j;  // forced zero x bit
                act[(q * G + g) * 32 + j] = v;
            }
            smask[q * G + g] = msk;
        }
    }
    build_union_masks(w, smask.data(), G);
    // union == OR of entry masks
    bool uok = true;
    for (u32 z = 0; z < w.U(); ++z) {
        for (u32 g = 0; g < G; ++g) {
            u32 want = 0;
            for (const Entry& e : w.experts[z].entries) want |= smask[e.wslot * G + g];
            uok = uok && w.union_mask[z * G + g] == want;
        }
    }
    ck(uok, "union mask OR exact");
    // run union execution == independent per-slot execution; collect slot y
    std::vector<float> yslots(size_t(p.total_slots) * N, 0.f);
    bool run_eq = true, bads = false;
    for (u32 z = 0; z < w.U(); ++z) {
        const ExpertRun& er = w.experts[z];
        const std::vector<u8>& rec = recs[er.expert];
        for (const Entry& e : er.entries) {
            std::vector<float> yu(N), yi(N);
            u32 b0 = w2_record_slot(rec.data(), gm, G, act.data() + (e.wslot * G) * 32,
                                    w.union_mask.data() + z * G, yu.data());
            u32 b1 = w2_record_slot(rec.data(), gm, G, act.data() + (e.wslot * G) * 32,
                                    smask.data() + e.wslot * G, yi.data());
            if (b0 || b1) bads = true;
            for (u32 n = 0; n < N; ++n)
                run_eq = run_eq && fbits(yu[n]) == fbits(yi[n]);
            for (u32 n = 0; n < N; ++n) yslots[size_t(e.gslot) * N + n] = yi[n];
        }
    }
    ck(!bads && run_eq, "C>1 union run bits == per-slot independent");
    // duplicate expert exists and its two slots differ (mask/weight sharing disproof)
    bool dup_diff_y = false, dup_diff_w = false;
    for (const ExpertRun& er : w.experts) {
        if (er.C < 2) continue;
        const Entry& a = er.entries[0];
        for (size_t i = 1; i < er.entries.size(); ++i) {
            const Entry& b = er.entries[i];
            dup_diff_w = dup_diff_w || fbits(a.weight) != fbits(b.weight);
            for (u32 n = 0; n < N; ++n)
                dup_diff_y = dup_diff_y ||
                    fbits(yslots[size_t(a.gslot) * N + n]) != fbits(yslots[size_t(b.gslot) * N + n]);
        }
    }
    ck(dup_diff_y && dup_diff_w, "shared C>1 slots differ in y and weight");
    // dropped union bit mutant: pick live nonzero bit for a slot; clear from union
    bool dropped_bad = false;
    for (u32 z = 0; z < w.U() && !dropped_bad; ++z) {
        const ExpertRun& er = w.experts[z];
        for (const Entry& e : er.entries) {
            for (u32 g = 0; g < G && !dropped_bad; ++g) {
                u32 msk = smask[e.wslot * G + g];
                for (u32 j = 0; j < 32; ++j) {
                    float x = act[(e.wslot * G + g) * 32 + j];
                    if (((msk >> j) & 1u) && x != 0.f) {
                        std::vector<u32> mut = w.union_mask;
                        mut[z * G + g] &= ~(1u << j);
                        std::vector<float> ym(N), yi(N);
                        u32 bm = w2_record_slot(recs[er.expert].data(), gm, G,
                                                act.data() + (e.wslot * G) * 32,
                                                mut.data() + z * G, ym.data());
                        (void)w2_record_slot(recs[er.expert].data(), gm, G,
                                             act.data() + (e.wslot * G) * 32,
                                             smask.data() + e.wslot * G, yi.data());
                        bool diff = false;
                        for (u32 n = 0; n < N; ++n) diff = diff || fbits(ym[n]) != fbits(yi[n]);
                        ck((bm & kW2Activity) != 0 && diff, "dropped union bit caught");
                        dropped_bad = true;
                        break;
                    }
                }
            }
        }
    }
    ck(dropped_bad, "found live bit for drop mutant");
    // inverse exact vs independent oracle, shared weight mutant caught
    std::vector<float> out(size_t(cfg.S) * N), orac(size_t(cfg.S) * N);
    Counters cinv{};
    scatter_inverse(p, yslots.data(), out.data(), cinv, kSlotOrder);
    bool inv_ok = true, wmut_diff = false;
    for (u32 m = 0; m < cfg.S; ++m) {
        for (u32 n = 0; n < N; ++n) {
            float acc = 0.f;
            for (u32 k = 0; k < cfg.top_k; ++k)
                acc = fadd(acc, fmul(routes[m].w[k], yslots[(m * cfg.top_k + k) * N + n]));
            orac[m * N + n] = acc;
            inv_ok = inv_ok && fbits(acc) == fbits(out[m * N + n]);
            // mutant: reuse slot0 weight for all k
            float bad = 0.f;
            for (u32 k = 0; k < cfg.top_k; ++k)
                bad = fadd(bad, fmul(routes[m].w[0], yslots[(m * cfg.top_k + k) * N + n]));
            wmut_diff = wmut_diff || fbits(bad) != fbits(acc);
        }
    }
    ck(inv_ok, "tiny record inverse == oracle bits");
    ck(wmut_diff, "shared weight mutant differs");
    ck(cinv.inv_muls == u64(cfg.S) * cfg.top_k * N &&
           cinv.inv_adds == u64(cfg.S) * cfg.top_k * N &&
           cinv.inv_weight_reads == cfg.S * cfg.top_k &&
           cinv.inv_y_read_bytes == u64(cfg.S) * cfg.top_k * N * 4u &&
           cinv.inv_out_write_bytes == u64(cfg.S) * N * 4u, "inverse counters exact");
    // shared dense BF16 combine independent/order
    std::vector<u16> sh(4), rt(4); std::vector<float> cmb(4);
    for (u32 i = 0; i < 4; ++i) {
        sh[i] = bf16_rne(urand(-2.f, 2.f));
        rt[i] = bf16_rne(urand(-2.f, 2.f));
    }
    shared_add_routed_bf16(sh.data(), rt.data(), 4, cmb.data());
    bool sok = true;
    for (u32 i = 0; i < 4; ++i)
        sok = sok && fbits(cmb[i]) == fbits(fadd(bf16_f32(sh[i]), bf16_f32(rt[i])));
    ck(sok, "shared BF16 add exact");
    ck(p.ctr.shared_windows == 1 && p.ctr.shared_rows == 4 &&
           p.ctr.shared_w2_bytes == kSharedW2Bytes, "shared dense charged once/window");
    // shared vs independent C: same window, same slots, different U/dup/mask/reads
    {
        PlanCfg c2{}; c2.S = 2; c2.top_k = 2; c2.window_tokens = 4;
        c2.N = gm.N; c2.K = gm.K;
        std::vector<TokenRoute> ind(2), shr(2);
        ind[0] = explicit_route(0, {1, 2}, {0.6f, 0.4f});
        ind[1] = explicit_route(1, {3, 4}, {0.5f, 0.5f});
        shr[0] = explicit_route(0, {1, 2}, {0.6f, 0.4f});
        shr[1] = explicit_route(1, {1, 2}, {0.3f, 0.7f});
        Plan pi, ps; Counters b{};
        ck(build_plan(ind, c2, pi, &b) == kErrNone &&
               build_plan(shr, c2, ps, &b) == kErrNone, "ind/shared plans");
        const WindowPlan& wi = pi.windows[0]; const WindowPlan& ws = ps.windows[0];
        ck(wi.U() == 4 && wi.ctr.dup_routes == 0 && wi.ctr.shared_runs == 0 &&
               wi.ctr.max_c == 1 && wi.ctr.mask_dup_or_ops == 0 &&
               wi.ctr.record_reads == 4, "independent experts: no dup/mask OR");
        ck(ws.U() == 2 && ws.ctr.dup_routes == 2 && ws.ctr.shared_runs == 2 &&
               ws.ctr.max_c == 2 && ws.ctr.c_hist[2] == 2 &&
               ws.ctr.mask_dup_or_ops == 2 * G &&
               ws.ctr.record_reads == 2 && ws.ctr.record_bytes == 2 * gm.rec,
           "shared C=2 experts: dup/OR/one record read");
        ck(ws.ctr.record_reads < wi.ctr.record_reads &&
               ws.ctr.mask_dup_or_ops > wi.ctr.mask_dup_or_ops,
           "shared saves records but pays mask ORs");
    }
    // message negative-control deltas: packets-per-row vs coalesced differs
    ck(p.ctr.result_packets <= p.ctr.result_remote_rows &&
           p.ctr.result_hdr_bytes == p.ctr.result_packets * kResultHdr &&
           p.ctr.result_payload_bytes == p.ctr.result_remote_rows * N * 4u,
       "packet coalescing formula");
}

// ---------------- cost matrix ---------------------------------------------
static void print_matrix() {
    const u32 E = 512, BATCH = 64;
    std::printf("\n== D187 cost matrix (whole W2 N=1536 K=7168 G=224 rec=5849216 B; "
                "rank 171/171/170; avg %u synthetic batches; win=4) ==\n", BATCH);
    std::printf(" S tk win slots   U/w   runs(0/1/2)   dup  xwin  Cmax  rcmp   gsort  "
                "maskOps  invMA  invKB  actB/metaB/resKB  recMB\n");
    std::vector<float> bias(E);
    for (u32 e = 0; e < E; ++e) bias[e] = urand(-0.5f, 0.5f);
    auto run_cell = [&](u32 S, u32 K, u32 win, const char* tag) {
        PlanCfg cfg{}; cfg.S = S; cfg.top_k = K; cfg.window_tokens = win;
        double U = 0, r0 = 0, r1 = 0, r2 = 0, dup = 0, xwin = 0, cmax = 0, rcmp = 0;
        double gsort = 0, mask = 0, inv = 0, invKB = 0, actB = 0, metaB = 0, resKB = 0, recMB = 0;
        double sharedW = 0, resultRows = 0, packets = 0;
        for (u32 b = 0; b < BATCH; ++b) {
            std::vector<float> logits(size_t(S) * E);
            for (auto& v : logits) v = urand(-2.f, 2.f);
            Plan p;
            plan_and_route(logits.data(), bias.data(), nullptr, cfg, p);
            std::vector<float> ybuf(size_t(p.total_slots) * p.N, 0.f);
            std::vector<float> obuf(size_t(S) * p.N, 0.f);
            Counters ic{};
            scatter_inverse(p, ybuf.data(), obuf.data(), ic, kSlotOrder);
            for (const WindowPlan& w : p.windows) {
                U += w.U();
            }
            r0 += p.ctr.runs_rank[0]; r1 += p.ctr.runs_rank[1]; r2 += p.ctr.runs_rank[2];
            dup += p.ctr.dup_routes; xwin += p.ctr.cross_window_rereads;
            cmax += p.ctr.max_c;
            rcmp += p.ctr.route_sort_cmp;
            gsort += p.ctr.group_sort_cmp;
            mask += p.ctr.mask_slot_read_words + p.ctr.mask_copy_words + p.ctr.mask_dup_or_ops + p.ctr.mask_store_words;
            inv += ic.inv_muls + ic.inv_adds;
            invKB += (ic.inv_y_read_bytes + ic.inv_out_write_bytes) / 1024.0;
            actB += p.ctr.act_bytes; metaB += p.ctr.meta_bytes;
            resKB += p.ctr.result_bytes / 1024.0;
            recMB += p.ctr.record_bytes / 1048576.0;
            sharedW += p.ctr.shared_windows;
            resultRows += p.ctr.result_remote_rows;
            packets += p.ctr.result_packets;
        }
        const double d = double(BATCH);
        const u32 nw = (S + win - 1) / win;
        std::printf("%s %2u %2u %3u %5.1f %6.1f %4.1f/%4.1f/%4.1f %5.1f %4.1f %4.1f %6.0f %6.1f "
                    "%8.0f %7.0f %5.1f %5.0f/%5.0f/%5.0f %5.1f\n",
                    tag, S, K, win, double(S * K), U / d, r0 / d, r1 / d, r2 / d,
                    dup / d, xwin / d, cmax / d, rcmp / d, gsort / d, mask / d,
                    inv / d, invKB / d, actB / d, metaB / d, resKB / d, recMB / d);
        (void)nw; (void)sharedW; (void)resultRows; (void)packets;
    };
    for (u32 S : {1u, 2u, 4u, 8u})
        for (u32 K : {1u, 2u, 4u, 8u, 10u}) run_cell(S, K, 4, "");
    run_cell(8, 10, 8, "W8");
    // analytic d151 expected U/window & single-window U
    std::printf("d151 analytic U: S1 %.2f S2 %.2f S4 %.2f S8x2 %.2f S8single %.2f\n",
                512.0 * (1.0 - std::pow(511.0 / 512.0, 10)),
                512.0 * (1.0 - std::pow(511.0 / 512.0, 20)),
                512.0 * (1.0 - std::pow(511.0 / 512.0, 40)),
                2.0 * 512.0 * (1.0 - std::pow(511.0 / 512.0, 40)),
                512.0 * (1.0 - std::pow(511.0 / 512.0, 80)));
    // raw native sample counters (single batch, win4)
    rng_state = 0xC0FFEEu;
    std::printf("\n== raw sample counters, topology native topk=10 S=1/2/4/8 win4 (iid logits) ==\n");
    for (u32 S : {1u, 2u, 4u, 8u}) {
        std::vector<float> logits(size_t(S) * E);
        for (auto& v : logits) v = urand(-2.f, 2.f);
        PlanCfg cfg{}; cfg.S = S; cfg.top_k = 10; cfg.window_tokens = 4;
        Plan p; plan_and_route(logits.data(), bias.data(), nullptr, cfg, p);
        std::vector<float> ybuf(size_t(p.total_slots) * p.N, 0.f);
        std::vector<float> obuf(size_t(S) * p.N, 0.f);
        Counters ic{};
        scatter_inverse(p, ybuf.data(), obuf.data(), ic, kSlotOrder);
        const Counters& c = p.ctr;
        std::printf("S=%u win=%zu U/runs=%llu dup=%llu xwin=%llu cmax=%llu "
                    "route_cmp=%llu group_sort=%llu maskW=%llu invMA=%llu invWr=%llu invY=%llu B\n",
                    S, p.windows.size(), (unsigned long long)c.unique_runs,
                    (unsigned long long)c.dup_routes, (unsigned long long)c.cross_window_rereads,
                    (unsigned long long)c.max_c, (unsigned long long)c.route_sort_cmp,
                    (unsigned long long)c.group_sort_cmp,
                    (unsigned long long)(c.mask_slot_read_words + c.mask_copy_words +
                                         c.mask_dup_or_ops + c.mask_store_words),
                    (unsigned long long)(ic.inv_muls + ic.inv_adds),
                    (unsigned long long)ic.inv_weight_reads,
                    (unsigned long long)(ic.inv_y_read_bytes + ic.inv_out_write_bytes));
        std::printf("  runs r0/r1/r2=%llu/%llu/%llu slots r0/r1/r2=%llu/%llu/%llu "
                    "rec=%llu (%llu B) shared=%llu\n",
                    (unsigned long long)c.runs_rank[0], (unsigned long long)c.runs_rank[1],
                    (unsigned long long)c.runs_rank[2], (unsigned long long)c.slots_rank[0],
                    (unsigned long long)c.slots_rank[1], (unsigned long long)c.slots_rank[2],
                    (unsigned long long)c.record_reads, (unsigned long long)c.record_bytes,
                    (unsigned long long)c.shared_windows);
        std::printf("  act=%llu msgs/%llu B meta=%llu msgs/%llu B res local=%llu remote=%llu "
                    "pkt=%llu hdr=%llu B payload=%llu B total=%llu B sharedW2=%llu B\n",
                    (unsigned long long)c.act_msgs, (unsigned long long)c.act_bytes,
                    (unsigned long long)c.meta_msgs, (unsigned long long)c.meta_bytes,
                    (unsigned long long)c.result_local_rows, (unsigned long long)c.result_remote_rows,
                    (unsigned long long)c.result_packets, (unsigned long long)c.result_hdr_bytes,
                    (unsigned long long)c.result_payload_bytes, (unsigned long long)c.result_bytes,
                    (unsigned long long)c.shared_w2_bytes);
    }
}

int main(int argc, char** argv) {
    bool do_self = true, do_matrix = true;
    if (argc > 1) {
        std::string a = argv[1];
        if (a == "--matrix") { do_self = false; do_matrix = true; }
        else if (a == "--selftest") { do_self = true; do_matrix = false; }
        else if (a == "--all") { do_self = true; do_matrix = true; }
        else { std::printf("modes: --selftest --matrix --all\n"); return 2; }
    }
    if (do_self) {
        test_route_parity();
        test_plan_sweep();
        test_cancellation();
        test_rank_boundaries();
        test_record_masks_shared();
        std::printf("SELFTEST checks=%ld fails=%ld\n", g_checks, g_fails);
    }
    if (do_matrix) print_matrix();
    if (do_self) std::printf("RESULT fails=%ld\n", g_fails);
    return (do_self && g_fails) ? 1 : 0;
}
