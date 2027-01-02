// D187: stable rank-aware many-session router + inverse scatter over whole
// HMNL W2 records (e224 d168/d169 geometry), native M routing, d151 windows.
// Host-only C++20; strict fadd/fmul (compile -ffp-contract=off -fno-fast-math).
#ifndef D187_ROUTER_HPP
#define D187_ROUTER_HPP

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace d187 {

using u8 = uint8_t; using u16 = uint16_t; using u32 = uint32_t; using u64 = uint64_t;
using i32 = int32_t;

inline constexpr u32 kExperts = 512, kRanks = 3, kTopK = 10;
inline constexpr u32 kLatent = 1536, kInter = 7168, kGroups = 224;
inline constexpr u32 kHidden = 5632, kSharedInter = 7168;
inline constexpr float kRoutedScale = 3.16f;
inline constexpr u32 kWinTokens = 4;        // compact route M<=4, S<=40 @ topk10
inline constexpr u32 kMaxWinTokens = 8;
inline constexpr u32 kMaxRanks = 8;
inline constexpr u32 kMetaRunHdr = 12;      // expert u32, rec u16, z u16, C u16, pad u16
inline constexpr u32 kMetaEntry = 8;        // gslot u32, weight f32
inline constexpr u32 kResultHdr = 16;       // (win,src,dst,rows) packet header
inline constexpr u64 kSharedW2Bytes = u64(kHidden) * kSharedInter * 2u;

inline float fadd(float a, float b) { return a + b; }
inline float fmul(float a, float b) { return a * b; }
inline float fdiv(float a, float b) { return a / b; }
inline u32 fbits(float x) { u32 u; std::memcpy(&u, &x, 4); return u; }
inline float bitsf(u32 u) { float x; std::memcpy(&x, &u, 4); return x; }
inline u16 bf16_rne(float x) {
    u32 u = fbits(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;  // NaN canonical
    u += 0x7fffu + ((u >> 16) & 1u);
    return u16(u >> 16);
}
inline float bf16_f32(u16 b) { return bitsf(u32(b) << 16); }

// Native sigmoid convention (pinned me10/route_official): fp64 exp/div -> f32.
inline float sigmoid_decl(float x) {
    return float(1.0 / (1.0 + std::exp(-(double)x)));
}

// Official Triton packed-key ordering: keys=logit+bias (logit space, params),
// NaN->+inf, int32 bitcast ordered (bits<0 ? bits^0x7fffffff : bits), descending;
// equal ordered -> smaller expert id first. +0 orders above -0, matching packed
// int64 bitcast (NOT plain float == tie).
inline i32 ordered_key(float x) {
    u32 b = fbits(x);
    if ((b & 0x7fffffffu) > 0x7f800000u) b = 0x7f800000u;
    i32 s; std::memcpy(&s, &b, 4);
    u32 ob = (s < 0) ? (b ^ 0x7fffffffu) : b;
    i32 o; std::memcpy(&o, &ob, 4);
    return o;
}
inline bool key_better(i32 ka, i32 kb, u32 a, u32 b) {
    return (ka != kb) ? (ka > kb) : (a < b);
}

// ---- whole W2 record geometry (d168 mapper/HMNL v1) -----------------------
struct W2Geom {
    u32 N = 0, K = 0, G = 0, ss = 0, cs = 0, stride = 0;
    u64 body = 0, rec = 0;
};
inline W2Geom make_w2_geom(u32 N, u32 K) {
    W2Geom g{}; g.N = N; g.K = K; g.G = (K + 31u) / 32u;
    g.ss = ((N + 127u) / 128u) * 128u;
    const u32 col_bytes = (N + 1u) / 2u;
    g.cs = ((col_bytes + 127u) / 128u) * 128u;
    g.stride = g.ss + 32u * g.cs;
    g.body = u64(g.G) * g.stride;
    g.rec = 128u + g.body;
    return g;
}
inline W2Geom whole_w2_geom() { return make_w2_geom(kLatent, kInter); }

// ---- rank ownership: S=512 over R=3 -> 171/171/170 contiguous experts -----
struct RankSpan { u32 lo = 0, hi = 0; };
inline RankSpan rank_span(u32 r, u32 E = kExperts, u32 R = kRanks) {
    const u32 base = E / R, rem = E % R;
    const u32 lo = r * base + (r < rem ? r : rem);
    const u32 n = base + (r < rem ? 1u : 0u);
    return RankSpan{lo, lo + n};
}
inline u32 expert_rank(u32 e, u32 E = kExperts, u32 R = kRanks) {
    for (u32 r = 0; r < R; ++r) { RankSpan s = rank_span(r, E, R); if (e < s.hi) return r; }
    return R;
}
inline u32 local_rec_of(u32 e, u32 E = kExperts, u32 R = kRanks) {
    const u32 r = expert_rank(e, E, R);
    return e - rank_span(r, E, R).lo;
}
inline u64 record_offset(u32 expert, const W2Geom& g, u32 E = kExperts, u32 R = kRanks) {
    return u64(local_rec_of(expert, E, R)) * g.rec;
}
struct RankRecordMap {
    u32 rank = 0, lo = 0, hi = 0, Rlay = 0;
    u64 rec_bytes = 0, rank_bytes = 0;
};
inline RankRecordMap rank_record_map(u32 r, const W2Geom& g, u32 E = kExperts, u32 R = kRanks) {
    RankSpan s = rank_span(r, E, R);
    return RankRecordMap{r, s.lo, s.hi, s.hi - s.lo, g.rec, u64(s.hi - s.lo) * g.rec};
}

// ---- counters: every sort/inverse/duplicate/message explicitly charged ----
struct Counters {
    u64 tokens = 0, padded_tokens = 0, route_validate_ops = 0;
    u64 route_key_ops = 0, route_sort_cmp = 0, route_sort_moves = 0;
    u64 sigmoid_evals = 0, route_norm_ops = 0;
    u64 windows = 0;
    u64 group_map_init = 0, group_map_lookup = 0;
    u64 group_sort_cmp = 0, group_sort_moves = 0;
    u64 route_entries = 0, unique_runs = 0, dup_routes = 0;
    u64 cross_window_rereads = 0, shared_runs = 0, max_c = 0;
    u64 c_hist[9] = {};
    u64 mask_slot_read_words = 0, mask_copy_words = 0,
        mask_dup_or_ops = 0, mask_store_words = 0, mask_store_bytes = 0;
    u64 entry_writes = 0, rec_writes = 0, launch_slot_writes = 0;
    u64 inv_map_writes = 0, inv_rank_writes = 0;
    u64 record_reads = 0, record_bytes = 0;
    u64 runs_rank[kMaxRanks] = {}, slots_rank[kMaxRanks] = {};
    u64 act_msgs = 0, act_bytes = 0, meta_msgs = 0, meta_bytes = 0;
    u64 result_local_rows = 0, result_remote_rows = 0, result_packets = 0,
        result_hdr_bytes = 0, result_payload_bytes = 0, result_bytes = 0;
    u64 shared_windows = 0, shared_rows = 0, shared_w2_bytes = 0;
    u64 inv_weight_reads = 0, inv_y_read_bytes = 0, inv_out_write_bytes = 0;
    u64 inv_muls = 0, inv_adds = 0, inv_fmas = 0;
    u64 inv_sort_cmp = 0, inv_sort_moves = 0, inv_rank_merge_adds = 0;

    void add(const Counters& o) {
        auto a = [](u64& x, u64 y) { x += y; };
        a(tokens, o.tokens); a(padded_tokens, o.padded_tokens);
        a(route_validate_ops, o.route_validate_ops);
        a(route_key_ops, o.route_key_ops); a(route_sort_cmp, o.route_sort_cmp);
        a(route_sort_moves, o.route_sort_moves);
        a(sigmoid_evals, o.sigmoid_evals); a(route_norm_ops, o.route_norm_ops);
        a(windows, o.windows); a(group_map_init, o.group_map_init);
        a(group_map_lookup, o.group_map_lookup);
        a(group_sort_cmp, o.group_sort_cmp); a(group_sort_moves, o.group_sort_moves);
        a(route_entries, o.route_entries); a(unique_runs, o.unique_runs);
        a(dup_routes, o.dup_routes); a(cross_window_rereads, o.cross_window_rereads);
        a(shared_runs, o.shared_runs);
        if (o.max_c > max_c) max_c = o.max_c;
        for (int i = 0; i < 9; ++i) a(c_hist[i], o.c_hist[i]);
        a(mask_slot_read_words, o.mask_slot_read_words);
        a(mask_copy_words, o.mask_copy_words); a(mask_dup_or_ops, o.mask_dup_or_ops);
        a(mask_store_words, o.mask_store_words); a(mask_store_bytes, o.mask_store_bytes);
        a(entry_writes, o.entry_writes); a(rec_writes, o.rec_writes);
        a(launch_slot_writes, o.launch_slot_writes);
        a(inv_map_writes, o.inv_map_writes); a(inv_rank_writes, o.inv_rank_writes);
        a(record_reads, o.record_reads); a(record_bytes, o.record_bytes);
        for (u32 r = 0; r < kMaxRanks; ++r) {
            a(runs_rank[r], o.runs_rank[r]); a(slots_rank[r], o.slots_rank[r]);
        }
        a(act_msgs, o.act_msgs); a(act_bytes, o.act_bytes);
        a(meta_msgs, o.meta_msgs); a(meta_bytes, o.meta_bytes);
        a(result_local_rows, o.result_local_rows);
        a(result_remote_rows, o.result_remote_rows);
        a(result_packets, o.result_packets); a(result_hdr_bytes, o.result_hdr_bytes);
        a(result_payload_bytes, o.result_payload_bytes);
        a(result_bytes, o.result_bytes);
        a(shared_windows, o.shared_windows); a(shared_rows, o.shared_rows);
        a(shared_w2_bytes, o.shared_w2_bytes);
        a(inv_weight_reads, o.inv_weight_reads);
        a(inv_y_read_bytes, o.inv_y_read_bytes);
        a(inv_out_write_bytes, o.inv_out_write_bytes);
        a(inv_muls, o.inv_muls); a(inv_adds, o.inv_adds); a(inv_fmas, o.inv_fmas);
        a(inv_sort_cmp, o.inv_sort_cmp); a(inv_sort_moves, o.inv_sort_moves);
        a(inv_rank_merge_adds, o.inv_rank_merge_adds);
    }
};

struct TokenRoute {
    u32 token = 0;
    bool padding = false;
    std::vector<i32> id;   // native topk slot order k=0..top_k-1; -1 padding
    std::vector<float> w;  // w/sum*routed_scale; 0 padding
};

// Stable native route: E key builds + (E..E*k) sorted-insertion compares/moves;
// sigmoid K, sum k asc K adds, K div + K mul.
inline void route_token(const float* logits, const float* bias, u32 E, u32 top_k,
                        u32 token, bool padding, float scale, Counters& c,
                        TokenRoute& out) {
    out = TokenRoute{};
    out.token = token; out.padding = padding;
    out.id.assign(top_k, -1); out.w.assign(top_k, 0.f);
    std::vector<i32> keys(E);
    for (u32 e = 0; e < E; ++e) {
        float k = logits[e] + (bias ? bias[e] : 0.f);
        keys[e] = ordered_key(k);
        c.route_key_ops += 2;  // fadd + NaN/ordered map
    }
    std::vector<u32> best(top_k);
    u32 u = 0;
    for (u32 e = 0; e < E; ++e) {
        if (u < top_k) {
            u32 pos = u++;
            while (pos > 0) {
                ++c.route_sort_cmp;
                if (!key_better(keys[e], keys[best[pos - 1]], e, best[pos - 1])) break;
                best[pos] = best[pos - 1]; --pos; ++c.route_sort_moves;
            }
            best[pos] = e; ++c.route_sort_moves;
        } else {
            ++c.route_sort_cmp;
            if (!key_better(keys[e], keys[best[top_k - 1]], e, best[top_k - 1])) continue;
            u32 pos = top_k - 1;
            while (pos > 0) {
                ++c.route_sort_cmp;
                if (!key_better(keys[e], keys[best[pos - 1]], e, best[pos - 1])) break;
                best[pos] = best[pos - 1]; --pos; ++c.route_sort_moves;
            }
            best[pos] = e; ++c.route_sort_moves;
        }
    }
    float sum = 0.f;
    for (u32 k = 0; k < top_k; ++k) {
        out.id[k] = i32(best[k]);
        float s = sigmoid_decl(logits[best[k]]);
        out.w[k] = s;
        sum = fadd(sum, s);
        ++c.sigmoid_evals; ++c.route_norm_ops;
    }
    for (u32 k = 0; k < top_k; ++k) {
        out.w[k] = fmul(fdiv(out.w[k], sum), scale);
        c.route_norm_ops += 2;
    }
    if (padding) {
        for (u32 k = 0; k < top_k; ++k) { out.id[k] = -1; out.w[k] = 0.f; }
        ++c.padded_tokens;
    }
}

inline void route_batch(const float* logits, const float* bias, u32 S, u32 E,
                        u32 top_k, const bool* pad, float scale,
                        std::vector<TokenRoute>& routes, Counters& c) {
    routes.resize(S);
    for (u32 m = 0; m < S; ++m) {
        bool p = pad ? pad[m] : false;
        route_token(logits + size_t(m) * E, bias, E, top_k, m, p, scale, c, routes[m]);
        ++c.tokens;
    }
}
inline TokenRoute explicit_route(u32 token, const std::vector<i32>& ids,
                                 const std::vector<float>& w, bool padding = false) {
    TokenRoute r; r.token = token; r.padding = padding; r.id = ids; r.w = w;
    return r;
}

struct Entry {
    u32 gslot = 0, wslot = 0, token = 0, k = 0, z = 0;
    float weight = 0.f;
};
struct ExpertRun {
    u32 z = 0, expert = 0, rank = 0, local_rec = 0, C = 0, token_mask = 0;
    std::vector<Entry> entries;  // gslot asc == (token,k) asc
};
struct RankPlan {
    u32 rank = 0;
    std::vector<u32> run_ids;      // indices into WindowPlan::experts (z asc)
    std::vector<u32> launch_wslot; // window-local row m_local*topk+k
    std::vector<u32> launch_gslot; // global row m*topk+k
    std::vector<u32> launch_rec;   // (local_rec<<16)|z
    std::vector<u32> launch_z;
};
struct WindowPlan {
    u32 index = 0, token0 = 0, M = 0, top_k = 0, slots = 0;
    std::vector<ExpertRun> experts;  // z = expert asc
    RankPlan ranks[kMaxRanks];
    std::vector<u32> slot_z, slot_rank, rec;  // per wslot (0xffffffff pad)
    std::vector<u32> union_mask;              // U*G words (build_union_masks)
    Counters ctr;
    u32 U() const { return u32(experts.size()); }
};

struct PlanCfg {
    u32 S = 1, top_k = kTopK, num_experts = kExperts, ranks = kRanks;
    u32 window_tokens = kWinTokens;
    u32 N = kLatent, K = kInter;
    u32 token_in_bytes = kLatent * 2u;  // routed latent BF16 input per remote rank
    u32 home_mode = 0;                  // 0: token % ranks, 1: rank 0
    u64 shared_w2_bytes_per_window = kSharedW2Bytes;
};
inline u32 home_rank_of(u32 token, const PlanCfg& cfg) {
    if (cfg.home_mode == 1 || cfg.ranks == 0) return 0;
    return token % cfg.ranks;
}

struct Plan {
    u32 S = 0, top_k = 0, num_experts = 0, ranks = 0, window_tokens = 0;
    u32 N = 0, K = 0, G = 0, total_slots = 0;
    W2Geom geom{};
    std::vector<TokenRoute> routes;   // size S
    std::vector<WindowPlan> windows;
    std::vector<u32> inv_slot;        // gslot -> gslot (identity, explicit)
    std::vector<u32> inv_rank;        // gslot -> owner rank (0xffffffff pad)
    std::vector<float> inv_weight;    // gslot -> route weight
    Counters ctr;
};

enum ErrBits : u32 {
    kErrNone = 0, kErrShape = 1u << 0, kErrRoute = 1u << 1,
    kErrDuplicate = 1u << 2, kErrLimit = 1u << 3, kErrOverflow = 1u << 4,
};

inline u32 validate_routes(const std::vector<TokenRoute>& routes, const PlanCfg& cfg,
                           Counters& c) {
    u32 err = kErrNone;
    if (cfg.S == 0 || cfg.top_k == 0 || cfg.top_k > cfg.num_experts ||
        cfg.num_experts > 65535u || cfg.ranks == 0 || cfg.ranks > kMaxRanks ||
        cfg.window_tokens == 0 || cfg.window_tokens > kMaxWinTokens ||
        u64(cfg.window_tokens) * cfg.top_k > 65535u ||
        cfg.N == 0 || cfg.K == 0 || routes.size() != cfg.S)
        return (cfg.window_tokens * cfg.top_k > 65535u) ? kErrLimit : kErrShape;
    for (u32 m = 0; m < cfg.S; ++m) {
        const TokenRoute& r = routes[m];
        if (r.id.size() != cfg.top_k || r.w.size() != cfg.top_k) { err |= kErrShape; continue; }
        const bool expect_pad = r.padding;
        for (u32 k = 0; k < cfg.top_k; ++k) {
            ++c.route_validate_ops;
            const i32 id = r.id[k];
            if (expect_pad) {
                if (id != -1 || r.w[k] != 0.f) err |= kErrRoute;
            } else {
                if (id < 0 || u32(id) >= cfg.num_experts) { err |= kErrRoute; continue; }
                for (u32 j = 0; j < k; ++j)
                    if (r.id[j] == id) err |= kErrDuplicate;
            }
        }
    }
    return err;
}

// Build canonical windows/runs/rec/messages/cost. Returns ErrBits.
inline u32 build_plan(const std::vector<TokenRoute>& routes, const PlanCfg& cfg,
                      Plan& p, const Counters* base = nullptr) {
    p = Plan{};
    p.S = cfg.S; p.top_k = cfg.top_k; p.num_experts = cfg.num_experts;
    p.ranks = cfg.ranks; p.window_tokens = cfg.window_tokens;
    p.geom = make_w2_geom(cfg.N, cfg.K); p.N = p.geom.N; p.K = p.geom.K; p.G = p.geom.G;
    p.routes = routes;
    if (base) p.ctr = *base;
    const u32 verr = validate_routes(p.routes, cfg, p.ctr);
    if (verr) return verr;
    const u32 nw = (cfg.S + cfg.window_tokens - 1u) / cfg.window_tokens;
    std::vector<u8> seen_global(cfg.num_experts, 0);
    for (u32 wi = 0; wi < nw; ++wi) {
        WindowPlan w{};
        w.index = wi; w.token0 = wi * cfg.window_tokens;
        w.M = (cfg.S - w.token0 < cfg.window_tokens) ? (cfg.S - w.token0) : cfg.window_tokens;
        w.top_k = cfg.top_k; w.slots = w.M * cfg.top_k;
        Counters wc{};
        wc.windows = 1;
        wc.inv_map_writes = w.slots; wc.inv_rank_writes = w.slots;

        std::vector<i32> map(cfg.num_experts, -1);
        wc.group_map_init += cfg.num_experts;
        std::vector<u32> tmp;
        tmp.reserve(w.slots);
        for (u32 q = 0; q < w.slots; ++q) {
            const u32 m = q / cfg.top_k, k = q % cfg.top_k;
            const i32 id = p.routes[w.token0 + m].id[k];
            if (id < 0) continue;
            ++wc.group_map_lookup;
            if (map[u32(id)] < 0) { map[u32(id)] = i32(tmp.size()); tmp.push_back(u32(id)); }
        }
        // stable insertion sort unique experts ascending (canonical z order)
        for (u32 i = 1; i < tmp.size(); ++i) {
            u32 key = tmp[i], j = i;
            while (j > 0) {
                ++wc.group_sort_cmp;
                if (tmp[j - 1] <= key) break;
                tmp[j] = tmp[j - 1]; --j; ++wc.group_sort_moves;
            }
            tmp[j] = key; ++wc.group_sort_moves;
        }
        const u32 U = u32(tmp.size());
        w.experts.resize(U);
        for (u32 z = 0; z < U; ++z) {
            const u32 e = tmp[z];
            map[e] = i32(z);
            ExpertRun& r = w.experts[z];
            r.z = z; r.expert = e; r.rank = expert_rank(e, cfg.num_experts, cfg.ranks);
            r.local_rec = local_rec_of(e, cfg.num_experts, cfg.ranks);
            ++wc.unique_runs;
            if (!seen_global[e]) { seen_global[e] = 1; }
        }
        w.slot_z.assign(w.slots, 0xffffffffu);
        w.slot_rank.assign(w.slots, 0xffffffffu);
        w.rec.assign(w.slots, 0u);
        for (u32 q = 0; q < w.slots; ++q) {
            const u32 m = q / cfg.top_k, k = q % cfg.top_k;
            const TokenRoute& tr = p.routes[w.token0 + m];
            const i32 id = tr.id[k];
            if (id < 0) continue;
            ++wc.group_map_lookup;
            const u32 z = u32(map[u32(id)]);
            ExpertRun& r = w.experts[z];
            Entry e{};
            e.gslot = w.token0 * cfg.top_k + q; e.wslot = q;
            e.token = w.token0 + m; e.k = k; e.z = z; e.weight = tr.w[k];
            r.entries.push_back(e);
            r.C = u32(r.entries.size());
            r.token_mask |= (1u << m);
            ++wc.entry_writes; ++wc.route_entries;
            w.slot_z[q] = z; w.slot_rank[q] = r.rank;
            w.rec[q] = (r.local_rec << 16) | z;
            ++wc.rec_writes;
        }
        for (u32 z = 0; z < U; ++z) {
            ExpertRun& r = w.experts[z];
            r.C = u32(r.entries.size());
            wc.c_hist[r.C < 8u ? r.C : 8u]++;
            if (r.C >= 2u) ++wc.shared_runs;
            if (r.C > wc.max_c) wc.max_c = r.C;
        }
        wc.dup_routes += wc.route_entries >= wc.unique_runs
                             ? wc.route_entries - wc.unique_runs : 0;
        // per-rank local launch views (experts z asc -> rank contiguous)
        for (u32 r = 0; r < cfg.ranks; ++r) {
            RankPlan rp{}; rp.rank = r;
            for (u32 z = 0; z < U; ++z) {
                const ExpertRun& er = w.experts[z];
                if (er.rank != r) continue;
                rp.run_ids.push_back(z);
                ++wc.runs_rank[r];
                for (const Entry& e : er.entries) {
                    rp.launch_wslot.push_back(e.wslot);
                    rp.launch_gslot.push_back(e.gslot);
                    rp.launch_rec.push_back((er.local_rec << 16) | z);
                    rp.launch_z.push_back(z);
                    ++wc.launch_slot_writes; ++wc.slots_rank[r];
                }
            }
            w.ranks[r] = std::move(rp);
        }
        // mask-union precompute cost (actual formula in build_union_masks)
        const u64 np = wc.route_entries;
        wc.mask_slot_read_words += np * p.G;
        wc.mask_copy_words += u64(U) * p.G;
        wc.mask_dup_or_ops += (np - U) * p.G;
        wc.mask_store_words += u64(U) * p.G;
        wc.mask_store_bytes += u64(U) * p.G * 4u;
        // whole-record reads: one per run (union mask shares C entries)
        wc.record_reads += U;
        wc.record_bytes += u64(U) * p.geom.rec;
        // shared dense expert runs once per window, independent of routes
        wc.shared_windows += 1;
        wc.shared_rows += w.M;
        wc.shared_w2_bytes += cfg.shared_w2_bytes_per_window;
        // messages: token input to every remote rank holding one of its experts
        for (u32 m = 0; m < w.M; ++m) {
            const TokenRoute& tr = p.routes[w.token0 + m];
            u32 rankmask = 0;
            for (u32 k = 0; k < cfg.top_k; ++k) {
                if (tr.id[k] < 0) continue;
                rankmask |= 1u << expert_rank(u32(tr.id[k]), cfg.num_experts, cfg.ranks);
            }
            if (!rankmask) continue;
            const u32 home = home_rank_of(w.token0 + m, cfg);
            if (home < cfg.ranks) rankmask &= ~(1u << home);
            u32 n = 0; for (u32 rr = 0; rr < cfg.ranks; ++rr) n += (rankmask >> rr) & 1u;
            wc.act_msgs += n;
            wc.act_bytes += u64(n) * cfg.token_in_bytes;
        }
        // route metadata per rank (only ranks with local runs)
        for (u32 r = 0; r < cfg.ranks; ++r) {
            const RankPlan& rp = w.ranks[r];
            if (rp.run_ids.empty()) continue;
            ++wc.meta_msgs;
            wc.meta_bytes += u64(rp.run_ids.size()) * kMetaRunHdr
                           + u64(rp.launch_gslot.size()) * kMetaEntry;
        }
        // result gather packets per (src expert rank -> dst home rank)
        u64 mat[kMaxRanks][kMaxRanks] = {};
        for (u32 m = 0; m < w.M; ++m) {
            const TokenRoute& tr = p.routes[w.token0 + m];
            const u32 home = home_rank_of(w.token0 + m, cfg);
            for (u32 k = 0; k < cfg.top_k; ++k) {
                if (tr.id[k] < 0) continue;
                const u32 q = m * cfg.top_k + k;
                const u32 owner = w.slot_rank[q];
                if (owner == home) ++wc.result_local_rows;
                else { ++wc.result_remote_rows; if (owner < cfg.ranks && home < cfg.ranks)
                           ++mat[owner][home]; }
            }
        }
        for (u32 a = 0; a < cfg.ranks; ++a)
            for (u32 b = 0; b < cfg.ranks; ++b)
                if (mat[a][b]) ++wc.result_packets;
        wc.result_payload_bytes += wc.result_remote_rows * u64(p.N) * 4u;
        wc.result_hdr_bytes += wc.result_packets * kResultHdr;
        wc.result_bytes += wc.result_payload_bytes + wc.result_hdr_bytes;

        w.ctr = wc;
        p.ctr.add(wc);
        p.windows.push_back(std::move(w));
    }
    // global unique experts & cross-window re-reads
    u64 gu = 0;
    for (u8 s : seen_global) gu += s;
    p.ctr.cross_window_rereads = p.ctr.unique_runs >= gu ? p.ctr.unique_runs - gu : 0;
    // explicit inverse map (identity gslot + owner rank + weight), no sort
    p.total_slots = cfg.S * cfg.top_k;
    p.inv_slot.resize(p.total_slots);
    p.inv_rank.assign(p.total_slots, 0xffffffffu);
    p.inv_weight.assign(p.total_slots, 0.f);
    for (u32 g = 0; g < p.total_slots; ++g) {
        p.inv_slot[g] = g;
        const u32 m = g / cfg.top_k, k = g % cfg.top_k;
        const TokenRoute& tr = p.routes[m];
        if (tr.id[k] < 0) continue;
        p.inv_rank[g] = expert_rank(u32(tr.id[k]), cfg.num_experts, cfg.ranks);
        p.inv_weight[g] = tr.w[k];
    }
    return kErrNone;
}

inline u32 plan_and_route(const float* logits, const float* bias, const bool* pad,
                          const PlanCfg& cfg, Plan& p) {
    Counters rc{};
    std::vector<TokenRoute> routes;
    route_batch(logits, bias, cfg.S, cfg.num_experts, cfg.top_k, pad, kRoutedScale,
                routes, rc);
    return build_plan(routes, cfg, p, &rc);
}

// Sparse union mask: per expert z, OR of C slot masks in slot order. Reads
// every nonpad slot mask word once; copy U*G; (slots-U)*G ORs; store U*G words.
inline void build_union_masks(WindowPlan& w, const u32* slot_masks, u32 G) {
    const u32 U = w.U();
    w.union_mask.assign(size_t(U) * G, 0u);
    std::vector<u8> first(U, 0);
    for (u32 q = 0; q < w.slots; ++q) {
        const u32 z = w.slot_z[q];
        if (z == 0xffffffffu) continue;
        u32* dst = w.union_mask.data() + size_t(z) * G;
        const u32* src = slot_masks + size_t(q) * G;
        if (!first[z]) {
            for (u32 g = 0; g < G; ++g) dst[g] = src[g];
            first[z] = 1;
        } else {
            for (u32 g = 0; g < G; ++g) dst[g] |= src[g];
        }
    }
}

// ---- inverse route-gather scatter -----------------------------------------
// y_slots[gslot*N + n] = W2 output row for route slot gslot=m*topk+k.
// out[token*N + n] = (((0 + w0*y0) + w1*y1) + ... + w{K-1}*y{K-1}), strict
// separate fp32 mul/add. Modes 1/2/3 are charged mutants (expert-id asc,
// per-rank partial then rank asc, fma).
enum CombineMode : u32 {
    kSlotOrder = 0, kExpertOrder = 1, kRankPartialOrder = 2, kFmaSlotOrder = 3,
};
inline void scatter_inverse(const Plan& p, const float* y_slots, float* out,
                            Counters& c, CombineMode mode = kSlotOrder) {
    const u32 K = p.top_k, N = p.N, R = p.ranks;
    std::vector<float> acc(N);
    std::vector<std::vector<float>> part;
    if (mode == kRankPartialOrder) part.assign(R, std::vector<float>(N, 0.f));
    std::vector<u32> ord(K);
    for (u32 m = 0; m < p.S; ++m) {
        float* dst = out + size_t(m) * N;
        for (u32 n = 0; n < N; ++n) dst[n] = 0.f;
        const TokenRoute& tr = p.routes[m];
        if (tr.padding) continue;  // all weights 0, ids -1 -> exact +0 row
        for (u32 n = 0; n < N; ++n) acc[n] = 0.f;
        for (u32 k = 0; k < K; ++k) ord[k] = k;
        if (mode == kExpertOrder) {
            for (u32 i = 1; i < K; ++i) {
                u32 key = ord[i], j = i;
                while (j > 0) {
                    ++c.inv_sort_cmp;
                    const i32 ea = tr.id[ord[j - 1]], eb = tr.id[key];
                    if (ea < eb || (ea == eb && ord[j - 1] < key)) break;
                    ord[j] = ord[j - 1]; --j; ++c.inv_sort_moves;
                }
                ord[j] = key; ++c.inv_sort_moves;
            }
        }
        if (mode == kRankPartialOrder) {
            for (u32 r = 0; r < R; ++r)
                for (u32 n = 0; n < N; ++n) part[r][n] = 0.f;
            for (u32 kk = 0; kk < K; ++kk) {
                const u32 k = ord[kk];
                const i32 id = tr.id[k];
                if (id < 0) continue;
                const u32 g = m * K + k;
                const float w = p.inv_weight[g];
                ++c.inv_weight_reads;
                const float* y = y_slots + size_t(g) * N;
                const u32 r = p.inv_rank[g];
                if (r >= R) continue;
                for (u32 n = 0; n < N; ++n) {
                    float prod = fmul(w, y[n]);
                    part[r][n] = fadd(part[r][n], prod);
                    ++c.inv_muls; ++c.inv_adds;
                }
                c.inv_y_read_bytes += u64(N) * 4u;
            }
            for (u32 r = 0; r < R; ++r)
                for (u32 n = 0; n < N; ++n) {
                    acc[n] = fadd(acc[n], part[r][n]);
                    ++c.inv_rank_merge_adds;
                }
        } else {
            for (u32 kk = 0; kk < K; ++kk) {
                const u32 k = ord[kk];
                const i32 id = tr.id[k];
                if (id < 0) continue;
                const u32 g = m * K + k;
                const float w = p.inv_weight[g];
                ++c.inv_weight_reads;
                const float* y = y_slots + size_t(g) * N;
                for (u32 n = 0; n < N; ++n) {
                    if (mode == kFmaSlotOrder) {
                        acc[n] = std::fma(w, y[n], acc[n]);
                        ++c.inv_fmas;
                    } else {
                        float prod = fmul(w, y[n]);
                        acc[n] = fadd(acc[n], prod);
                        ++c.inv_muls; ++c.inv_adds;
                    }
                }
                c.inv_y_read_bytes += u64(N) * 4u;
            }
        }
        for (u32 n = 0; n < N; ++n) dst[n] = acc[n];
        c.inv_out_write_bytes += u64(N) * 4u;
    }
}

// Shared dense BF16 output combine is outside routed normalisation/sum
// (d175 wide_write_fused: upd = expand(shared) + expand(routed)).
inline void shared_add_routed_bf16(const u16* shared, const u16* routed, u32 n,
                                   float* out) {
    for (u32 i = 0; i < n; ++i)
        out[i] = fadd(bf16_f32(shared[i]), bf16_f32(routed[i]));
}

// ---- D169-compatible CompactRouteEntry view (M<=4) ------------------------
struct CompatEntry {
    u16 expert_id = 0xffffu;
    u16 token_mask = 0;
    u8 slot_k[4] = {0, 0, 0, 0};
};
inline void compat_entries(const WindowPlan& w, std::vector<CompatEntry>& out) {
    out.clear();
    if (w.M > 4) return;
    for (const ExpertRun& r : w.experts) {
        CompatEntry e{};
        e.expert_id = u16(r.expert);
        e.token_mask = u16(r.token_mask);
        for (const Entry& en : r.entries) e.slot_k[en.token - w.token0] = u8(en.k);
        out.push_back(e);
    }
}

// ---- one-slot HMNL W2 replay (e224 w2 fast8 arithmetic on CPU, tiny tests) --
enum W2Bad : u32 { kW2Shape = 1, kW2Activity = 2, kW2Scale = 4, kW2Result = 8 };
inline u32 w2_record_slot(const u8* rec, const W2Geom& gm, u32 G,
                          const float* act, const u32* mask, float* y) {
    if (gm.N == 0 || G == 0 || G > gm.G) return kW2Shape;
    const u32 N = gm.N, ss = gm.ss, cs = gm.cs, stride = gm.stride;
    const u8* body = rec + 128u;
    u32 bad = 0;
    std::vector<float> wave(size_t(8) * N, 0.f);
    for (u32 g = 0; g < G; ++g) {
        const u32 wv = g & 7u;
        const u32 used = (g == G - 1u && gm.K % 32u) ? (gm.K % 32u) : 32u;
        const u32 used_mask = used == 32u ? 0xffffffffu : ((1u << used) - 1u);
        if (mask[g] & ~used_mask) bad |= kW2Activity;
        const u8* blk = body + size_t(g) * stride;
        for (u32 n = 0; n < N; ++n) {
            const u32 sc = blk[n];
            if (sc == 255u) bad |= kW2Scale;
            const float ws = bitsf(sc ? (sc << 23) : 0x00400000u);
            float p[4] = {0.f, 0.f, 0.f, 0.f};
            const u8* colbase = blk + ss;
            bool preserve = false;
            for (u32 j = 0; j < 32; ++j) {
                const float x = act[32u * g + j];
                const u32 mag = fbits(x) & 0x7fffffffu;
                const bool live = (mask[g] >> j) & 1u;
                if (mag >= 0x7f800000u || (mag && (!live || j >= used))) bad |= kW2Activity;
                preserve = preserve || (mag != 0 && mag < (25u << 23));
                if (!live && !preserve) continue;
                const u8 byte = colbase[size_t(j) * cs + (n >> 1)];
                const u8 code = (n & 1u) ? u8(byte >> 4) : u8(byte & 15u);
                float cw;
                { u32 m = code & 7u; u32 mg = m < 2u ? m * 0x3f000000u : (252u + m) << 22u;
                  cw = bitsf(mg | ((u32(code) & 8u) << 28u)); }
                const u32 q = (j / 2u) % 4u;
                p[q] = std::fma(x, cw, p[q]);
            }
            const float v = fadd(fadd(p[0], p[1]), fadd(p[2], p[3]));
            const float term = fmul(fmul(v, 1.0f), ws);
            wave[size_t(wv) * N + n] = fadd(wave[size_t(wv) * N + n], term);
        }
    }
    for (u32 n = 0; n < N; ++n) {
        float v[4];
        for (u32 i = 0; i < 4; ++i)
            v[i] = fadd(wave[size_t(i) * N + n], wave[size_t(i + 4u) * N + n]);
        const float z = fadd(fadd(v[0], v[2]), fadd(v[1], v[3]));
        if ((fbits(z) & 0x7fffffffu) >= 0x7f800000u) bad |= kW2Result;
        y[n] = z;
    }
    return bad;
}

}  // namespace d187

#endif
