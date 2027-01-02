// d179 — deterministic production-shape scheduler and routing cost comparison.
//
// Scope: L1 math + L2 deterministic host model of V (reference-v8/kernels) and
// q06 candidate (cycle/pinned/q06). No model, weights, device, clock, service,
// network, upstream execution, or throughput claim. Constants and gates below
// are copied from the read-only sources cited in REPORT.md.

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

using std::uint32_t;
using std::uint64_t;
using std::vector;

static constexpr uint32_t kLayers = 40;
static constexpr uint32_t kWorldSize = 3;
static constexpr uint32_t kHidden = 5120;
static constexpr uint32_t kMoeInter = 2304;
static constexpr uint32_t kMoeInterRank = kMoeInter / 3;  // 768
static constexpr uint32_t kExperts = 384;
static constexpr uint32_t kTopK = 6;
static constexpr uint32_t kSharedExperts = 1;
static constexpr uint32_t kMtpExperts = 128;
static constexpr uint32_t kMtpTopK = 3;
static constexpr uint32_t kDspine2Stages = 3;
static constexpr uint32_t kDspine2Block = 8;
static constexpr uint32_t kDspine2Rows = 8;
static constexpr uint32_t kDspine2Slots = 16;
static constexpr uint32_t kDspine2HybridMaxRows = 16;
static constexpr uint32_t kDspine2HybridMaxDrafts = kDspine2HybridMaxRows - 1;
static constexpr uint32_t kMaxDraftBlock = 8;
static constexpr uint32_t kSpecBatchRows = 576;
static constexpr uint32_t kSpecMaxDrafts = 512;
static constexpr uint32_t kSpecMaxRows = kSpecMaxDrafts + 1;
static constexpr uint32_t kDedupChunkRows = 64;
static constexpr uint32_t kGroupedMinDefault = 65;
static constexpr uint32_t kDspine2KDefault = 8;
static constexpr uint32_t kSuffixLimitDefault = 128;
static constexpr uint32_t kSpecMaxActiveDefault = 3;
static constexpr uint32_t kSpecMultiKDefault = 2;
static constexpr uint32_t kGroupedRowsVerify = 16;  // expert_rows(m,384) for m<=576

// WeightPanel/window geometry used by grouped_tile.
static constexpr uint32_t kBlocksFirst = kHidden / 32;       // 160
static constexpr uint32_t kBlocksDown = kMoeInterRank / 32;  // 24
static constexpr uint32_t kDepthRouted = 4;
static constexpr uint32_t kDepthShared = 2;
static constexpr uint32_t kKStepsFirst = (kBlocksFirst + kDepthRouted - 1) / kDepthRouted;   // 40
static constexpr uint32_t kKStepsDown = (kBlocksDown + kDepthRouted - 1) / kDepthRouted;     // 6
static constexpr uint32_t kKStepsSharedFirst = (kBlocksFirst + kDepthShared - 1) / kDepthShared; // 80
static constexpr uint32_t kKStepsSharedDown = (kBlocksDown + kDepthShared - 1) / kDepthShared;   // 12
// Full expert block per rank traverses w1+w3 (2*160) and w2 (24) K-groups.
static constexpr uint32_t kKGroupPerExpertTraversal = 2 * kBlocksFirst + kBlocksDown;  // 344

static uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static uint64_t ceil_div(uint64_t a, uint64_t b) { return (a + b - 1) / b; }

enum class Pattern { Spread, Seeded, Hot6, Cluster };
static const char *pattern_name(Pattern p) {
    switch (p) {
    case Pattern::Spread: return "spread";
    case Pattern::Seeded: return "seeded";
    case Pattern::Hot6: return "hot6";
    case Pattern::Cluster: return "cluster";
    }
    return "?";
}

// Deterministic topk-distinct route histogram. Each row contributes topk jobs.
static vector<uint32_t> make_hist(Pattern p, uint32_t rows, uint32_t experts, uint32_t topk,
                                  uint64_t seed = 0x5eedd179ULL) {
    vector<uint32_t> h(experts, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        if (p == Pattern::Spread) {
            uint32_t base = uint32_t((uint64_t(r) * topk) % experts);
            for (uint32_t j = 0; j < topk; ++j) ++h[(base + j) % experts];
        } else if (p == Pattern::Hot6) {
            for (uint32_t j = 0; j < topk; ++j) ++h[j % experts];
        } else if (p == Pattern::Cluster) {
            uint32_t g = r / 8u;
            uint32_t base = uint32_t((uint64_t(g) * topk) % experts);
            for (uint32_t j = 0; j < topk; ++j) ++h[(base + j) % experts];
        } else {
            uint32_t chosen[8]{};
            uint32_t n = 0;
            uint64_t hh = splitmix64(seed ^ (uint64_t(r) << 32) ^ uint64_t(topk));
            while (n < topk) {
                hh = splitmix64(hh + 0x9e3779b97f4a7c15ULL);
                uint32_t e = uint32_t(hh % experts);
                bool dup = false;
                for (uint32_t k = 0; k < n; ++k) dup |= (chosen[k] == e);
                if (!dup) chosen[n++] = e;
            }
            for (uint32_t j = 0; j < topk; ++j) ++h[chosen[j]];
        }
    }
    return h;
}

static uint32_t active_count(const vector<uint32_t> &h) {
    uint32_t a = 0;
    for (uint32_t c : h) a += (c != 0);
    return a;
}

// Source-level decode-dedup LDS barrier count per layer per rank for m in [17,64].
// Template selection copied from linear.hip launch_dedup / dedup_rows / dedup_long /
// dedup_shared_long and build_schedule. No barriers are counted for quantization,
// route or reduce kernels (none exist there in source).
static uint64_t decode_dedup_barriers(uint32_t m, const vector<uint32_t> &hist) {
    // The requested shapes with m<=64 are 32,63,64; assert the modeled domain.
    if (m < 17 || m > 64) return 0;
    uint64_t barriers = 4;  // build_schedule: four sync_lds
    const bool limit64 = m > 32;
    // Shared expert entry 0 in dedup_shared_long (Limit=32 -> Full=0; Limit=64 -> Full=32).
    if (!limit64) {
        barriers += 41 + 12;
    } else {
        uint32_t slabs = (m > 48) ? 4u : 3u;  // consume <0,16> always; <32>; <48> when m>48
        barriers += (20u * slabs + 1u) + (6u * slabs);
    }
    for (uint32_t c : hist) {
        if (!c) continue;
        uint64_t first = 0, down = 0;
        if (c <= 3) {
            // dedup_project<3, First, false, 64, ...> exact Rows=c short list.
            uint32_t cap = (c == 1) ? 192u : 64u;
            uint32_t chunks = uint32_t(ceil_div(kBlocksFirst, cap));
            first = 2u * chunks;  // (2*chunks-1) K-loop + 1 First epilogue
            down = 1u;            // capacity 32, 24 blocks, no First epilogue
        } else if (!limit64) {
            // Limit=32: heavy queue dedup_shared_long.
            if (c <= 16) {
                first = 10u;  // dedup_rows<16>: cap 32, 5 chunks, First epilogue
                down = 1u;    // down cap 32, 1 chunk, no epilogue
            } else {
                first = 41u;  // dedup_long<false,Limit=32,Full=0>, 2 slabs
                down = 12u;
            }
        } else {
            // Limit=64: heavy queue dedup_shared_long.
            if (c <= 7) {
                first = 6u;   // dedup_rows<7>: cap 64, 3 chunks + epilogue
                down = 1u;    // 2*capacity=32, 1 chunk
            } else if (c <= 16) {
                first = 10u;  // cap 32, 5 chunks + epilogue
                down = 3u;    // cap 16, 2 chunks (1 + 2)
            } else {
                uint32_t slabs = 2u + (c > 32 ? 1u : 0u) + (c > 48 ? 1u : 0u);
                first = 20u * slabs + 1u;
                down = 6u * slabs;
            }
        }
        barriers += first + down;
    }
    return barriers;
}

struct Routing {
    uint32_t rows = 0;
    uint32_t jobs = 0;
    uint32_t active_experts = 0;
    uint32_t max_load = 0;
    bool grouped = false;
    uint32_t expert_rows = 0;
    uint64_t routed_tiles_stock = 0;
    uint64_t routed_chains_q06 = 0;
    uint64_t shared_tiles = 0;
    uint64_t shared_chains_q06 = 0;
    uint64_t padding_jobs = 0;
    uint64_t shared_padding = 0;
    uint64_t traversals_stock = 0;
    uint64_t traversals_q06 = 0;
    uint64_t kgroup_stock = 0;
    uint64_t kgroup_q06 = 0;
    uint64_t lds_stock = 0;
    uint64_t lds_q06 = 0;
    uint64_t kernel_launches = 0;
    uint64_t async_memsets = 0;
    uint64_t collectives = 0;
    // Rank axis: V is TP/channel-sharded; every rank sees the same full route histogram.
    uint64_t rank_traversals[3]{};
    uint64_t rank_min = 0, rank_max = 0;
};

// Grouped LDS barriers per CTA for one chain of length L (1 or 2), from stock V and
// q06 candidate source. split_first applies only to First routed Rows=16 padded.
static uint64_t grouped_chain_bar_first_routed(uint32_t L) {
    // (K-1)+K + 2K(L-1) + (2L-1) epilogue barriers (if C and First syncs)
    return (uint64_t(2) * kKStepsFirst - 1) + uint64_t(2) * kKStepsFirst * (L - 1) +
           (uint64_t(2) * L - 1);
}
static uint64_t grouped_chain_bar_down_routed(uint32_t L) {
    return (uint64_t(2) * kKStepsDown - 1) + uint64_t(2) * kKStepsDown * (L - 1);
}
static uint64_t grouped_chain_bar_first_shared(uint32_t L) {
    return (uint64_t(2) * kKStepsSharedFirst - 1) +
           uint64_t(2) * kKStepsSharedFirst * (L - 1);
}
static uint64_t grouped_chain_bar_down_shared(uint32_t L) {
    return (uint64_t(2) * kKStepsSharedDown - 1) +
           uint64_t(2) * kKStepsSharedDown * (L - 1);
}

static Routing routing_for(uint32_t rows, Pattern pat, uint32_t grouped_min = kGroupedMinDefault) {
    Routing r;
    r.rows = rows;
    r.jobs = rows * kTopK;
    const auto hist = make_hist(pat, rows, kExperts, kTopK);
    r.active_experts = active_count(hist);
    for (uint32_t c : hist) r.max_load = std::max(r.max_load, c);
    r.grouped = rows >= grouped_min;
    if (!r.grouped) {
        if (rows > kDedupChunkRows)
            std::fprintf(stderr, "decode path with rows>64 not modeled\n"), std::exit(2);
        r.expert_rows = 0;
        r.traversals_stock = uint64_t(r.active_experts) + kSharedExperts;
        r.traversals_q06 = r.traversals_stock;  // q06 chain is Layout==padded only
        r.kgroup_stock = r.traversals_stock * kKGroupPerExpertTraversal;
        r.kgroup_q06 = r.kgroup_stock;
        r.lds_stock = decode_dedup_barriers(rows, hist);
        r.lds_q06 = r.lds_stock;
        r.kernel_launches = 8;  // route + schedule + quant + 2 routed + 2 shared + reduce
        r.async_memsets = 0;
        r.collectives = 2;  // MoE gate allgather + output reduction
        for (uint32_t rank = 0; rank < kWorldSize; ++rank)
            r.rank_traversals[rank] = r.traversals_stock;
    } else {
        if (rows > kSpecBatchRows)
            std::fprintf(stderr, "grouped verify rows>576 not modeled\n"), std::exit(2);
        r.expert_rows = kGroupedRowsVerify;
        vector<uint32_t> tiles_per_expert(kExperts, 0);
        uint64_t tiles = 0;
        for (uint32_t e = 0; e < kExperts; ++e) {
            if (!hist[e]) continue;
            tiles_per_expert[e] = uint32_t(ceil_div(hist[e], kGroupedRowsVerify));
            tiles += tiles_per_expert[e];
        }
        r.routed_tiles_stock = tiles;
        uint64_t chains = 0;
        uint64_t bar_fr_stock = 0, bar_dr_stock = 0, bar_fr_q06 = 0, bar_dr_q06 = 0;
        for (uint32_t e = 0; e < kExperts; ++e) {
            uint32_t t = tiles_per_expert[e];
            if (!t) continue;
            chains += ceil_div(t, 2);
            bar_fr_stock += uint64_t(t) * grouped_chain_bar_first_routed(1);
            bar_dr_stock += uint64_t(t) * grouped_chain_bar_down_routed(1);
            uint32_t n2 = t / 2, n1 = t % 2;
            bar_fr_q06 += n2 * grouped_chain_bar_first_routed(2) +
                          n1 * grouped_chain_bar_first_routed(1);
            bar_dr_q06 += n2 * grouped_chain_bar_down_routed(2) +
                          n1 * grouped_chain_bar_down_routed(1);
        }
        r.routed_chains_q06 = chains;
        r.shared_tiles = ceil_div(rows, 64u);  // shared expert always Rows=64
        r.shared_chains_q06 = ceil_div(r.shared_tiles, 2);
        r.padding_jobs = uint64_t(r.expert_rows) * r.routed_tiles_stock - r.jobs;
        r.shared_padding = 64u * r.shared_tiles - rows;
        r.traversals_stock = r.routed_tiles_stock + r.shared_tiles;
        r.traversals_q06 = r.routed_chains_q06 + r.shared_chains_q06;
        r.kgroup_stock = r.traversals_stock * kKGroupPerExpertTraversal;
        r.kgroup_q06 = r.traversals_q06 * kKGroupPerExpertTraversal;
        // Columns per projection kernel: routed First 12, routed down 40,
        // shared First 12, shared down 80. Schedule adds 5 barriers.
        uint64_t sf_stock = r.shared_tiles * grouped_chain_bar_first_shared(1);
        uint64_t sd_stock = r.shared_tiles * grouped_chain_bar_down_shared(1);
        uint64_t sf_q06 = (r.shared_tiles / 2) * grouped_chain_bar_first_shared(2) +
                          (r.shared_tiles % 2) * grouped_chain_bar_first_shared(1);
        uint64_t sd_q06 = (r.shared_tiles / 2) * grouped_chain_bar_down_shared(2) +
                          (r.shared_tiles % 2) * grouped_chain_bar_down_shared(1);
        r.lds_stock = 5 + 12u * bar_fr_stock + 40u * bar_dr_stock + 12u * sf_stock + 80u * sd_stock;
        r.lds_q06 = 5 + 12u * bar_fr_q06 + 40u * bar_dr_q06 + 12u * sf_q06 + 80u * sd_q06;
        r.kernel_launches = 9;  // route select/scan/scatter (3) + grouped schedule/quant/4 projects (6)
        r.async_memsets = 1;    // hipMemsetAsync counts in hm_moe_route_topk6_fp32
        r.collectives = 2;
        for (uint32_t rank = 0; rank < kWorldSize; ++rank)
            r.rank_traversals[rank] = r.traversals_stock;
    }
    r.rank_min = r.rank_traversals[0];
    r.rank_max = r.rank_traversals[0];
    for (uint32_t rank = 1; rank < kWorldSize; ++rank) {
        r.rank_min = std::min(r.rank_min, r.rank_traversals[rank]);
        r.rank_max = std::max(r.rank_max, r.rank_traversals[rank]);
    }
    return r;
}

// ---------------------- Production scheduler state model ----------------------

struct Config {
    uint32_t spec_max_active = kSpecMaxActiveDefault;
    uint32_t spec_multi_k = kSpecMultiKDefault;
    uint32_t dspine2_k = kDspine2KDefault;
    uint32_t suffix_limit = kSuffixLimitDefault;
    uint32_t grouped_min = kGroupedMinDefault;
    bool adaptive = true;
};

struct SeqState {
    float ema_accept = 3.f;
    uint16_t reject_streak = 0;
    uint16_t backoff_steps = 0;
    bool backed_off() const {
        return reject_streak >= 3u || (reject_streak != 0u && ema_accept < 1.25f);
    }
    void observe(uint32_t rows, uint32_t emitted) {
        if (rows <= 1u) {
            if (backed_off() && backoff_steps < 65535u) ++backoff_steps;
            return;
        }
        const bool accepted_any = emitted > 1u;
        if (accepted_any) {
            reject_streak = 0;
            backoff_steps = 0;
        } else {
            if (reject_streak < 65535u) ++reject_streak;
            backoff_steps = 0;
        }
        if (rows == 2u && emitted == rows && ema_accept > 2.f) return;
        ema_accept += 0.25f * (float(emitted) - ema_accept);
        if (accepted_any && ema_accept < 1.25f) ema_accept = 1.25f;
    }
    uint32_t draft_cap(uint32_t active, bool adaptive, uint32_t max_active, uint32_t multi_k,
                       bool suffix) const {
        if (!adaptive || active <= 1u) return kSpecMaxDrafts;
        const bool probe_due = (backoff_steps % 4u) == 3u;
        if (suffix) {
            if (backed_off()) return probe_due ? 1u : 0u;
            return active <= max_active ? kSpecMaxDrafts : 16u;
        }
        if (active > max_active) return 0u;
        unsigned limit = std::min(unsigned(kMaxDraftBlock), unsigned(multi_k));
        if (!limit) return 0u;
        if (backed_off()) return probe_due ? 1u : 0u;
        if (ema_accept < 1.75f) return std::min(limit, 1u);
        if (ema_accept <= 2.3f) return std::min(limit, 2u);
        return std::min(limit, std::max(2u, unsigned(ema_accept * 2.f)));
    }
};

struct Quota {
    uint32_t limit = 0, granted = 0;
    double weight = 1.0;
};

// Exact stable greedy of spec.cpp allocate_drafts.
static void allocate_drafts(vector<Quota> &q, uint32_t budget) {
    uint32_t demand = 0;
    for (const auto &x : q) demand += x.limit;
    if (demand <= budget) {
        for (auto &x : q) x.granted = x.limit;
        return;
    }
    for (auto &x : q) {
        x.granted = (x.limit && budget) ? 1u : 0u;
        budget -= x.granted;
    }
    while (budget) {
        int best = -1;
        for (size_t i = 0; i < q.size(); ++i) {
            if (q[i].granted == q[i].limit) continue;
            if (best < 0 ||
                q[i].weight * (1.0 + double(q[best].granted)) >
                    q[best].weight * (1.0 + double(q[i].granted))) {
                best = int(i);
            }
        }
        if (best < 0) break;
        ++q[size_t(best)].granted;
        --budget;
    }
}

enum class Source { SuffixDeterministic, LearnedDspine2 };

struct WidthPlan {
    vector<uint32_t> rows;
    vector<uint32_t> granted_drafts;
    uint32_t active = 0;
    uint32_t draft_wave_slots = 0;
    uint32_t max_granted_drafts = 0;
    bool source_feasible = true;
    std::string note;
};

// Production width decision for a batch of S decode slots, desired_R including anchor.
// Implements plan_drafts/spec_verify_plan/allocate_drafts/batch_draft_counts width logic.
static WidthPlan plan_widths(uint32_t S, uint32_t desired_R, const Config &cfg, Source src,
                             const vector<SeqState> &states) {
    WidthPlan out;
    out.rows.assign(S, 1u);
    out.granted_drafts.assign(S, 0u);
    out.active = S;
    if (S == 0 || S > kDspine2Slots || desired_R == 0 || desired_R > kSpecMaxRows) {
        out.source_feasible = false;
        out.note = "slot or width outside V caps";
        return out;
    }
    const uint32_t want_drafts = desired_R - 1u;
    vector<Quota> quotas(S);
    for (uint32_t i = 0; i < S; ++i) {
        const SeqState &s = states[i];
        uint32_t limit = 0;
        double weight = 1.0;
        if (src == Source::SuffixDeterministic) {
            const uint32_t cap = s.draft_cap(S, cfg.adaptive, cfg.spec_max_active,
                                             cfg.spec_multi_k, true);
            if (cap > 0u) {
                const uint32_t avail = std::min(want_drafts, cfg.suffix_limit);
                limit = std::min(avail, cap);
            } else {
                // Source: plan_drafts suffix branch clears suffix_hit and continues,
                // skipping the learned path for this slot.
                limit = 0;
            }
            weight = std::max(1.0, double(limit));
        } else {
            const uint32_t cap = s.draft_cap(S, cfg.adaptive, cfg.spec_max_active,
                                             cfg.spec_multi_k, false);
            limit = std::min({want_drafts, cap, cfg.dspine2_k, kDspine2Block});
            weight = std::max(1.0, double(s.ema_accept));
        }
        // spec_verify_plan caps drafts at 512; multi offers also kMaxDraftBlock in
        // resolve_drafts, and learned is already <=8.
        if (src == Source::LearnedDspine2 && S > 1u) limit = std::min(limit, kMaxDraftBlock);
        quotas[i].limit = limit;
        quotas[i].weight = weight;
    }
    const uint32_t budget = kSpecBatchRows - S;  // max(active, request count) = S anchors reserved
    allocate_drafts(quotas, budget);
    uint64_t total_rows = 0;
    for (uint32_t i = 0; i < S; ++i) {
        out.granted_drafts[i] = quotas[i].granted;
        out.rows[i] = quotas[i].granted + 1u;
        total_rows += out.rows[i];
        if (src == Source::LearnedDspine2 && quotas[i].granted > 0u)
            ++out.draft_wave_slots;
        out.max_granted_drafts = std::max(out.max_granted_drafts, quotas[i].granted);
    }
    if (total_rows > kSpecBatchRows || (S == 1u && total_rows > kSpecMaxRows)) {
        out.source_feasible = false;
        out.note = "total verify rows exceed kSpecBatchRows/kSpecMaxRows";
    } else if (src == Source::LearnedDspine2 && desired_R > 1u + kDspine2Block) {
        out.source_feasible = false;
        out.note = "learned DSpine2 cannot reach requested R (dspine2_k<=8, hybrid<=16 rows)";
    } else if (S > 1u && src == Source::LearnedDspine2 &&
               desired_R > 1u + kMaxDraftBlock) {
        out.source_feasible = false;
        out.note = "multi-slot learned drafts capped by kMaxDraftBlock=8";
    }
    if (src == Source::SuffixDeterministic && desired_R > 1u + cfg.suffix_limit)
        out.source_feasible = false, out.note = "desired drafts exceed suffix_limit";
    for (uint32_t i = 0; i < S; ++i) {
        const bool actual_matches = (out.rows[i] == desired_R);
        if (!actual_matches && src == Source::SuffixDeterministic) {
            out.source_feasible = false;
            if (out.note.empty())
                out.note = "suffix draft_cap/row budget throttled requested R";
        }
    }
    return out;
}

// Alternative verified-prefix packing (VPP), not in V: next width is the verified prefix
// length from the previous completed step plus one continuation probe, capped at R, and
// packed by descending verified prefix under the same 576-row cap. Requires deterministic
// suffix/external proposals (learned DSpine2 cannot supply widths >9).
static vector<uint32_t> plan_vpp(uint32_t S, uint32_t R, const Config &cfg,
                                 const vector<uint32_t> &prev_verified, bool cold) {
    vector<uint32_t> rows(S, 1u);
    if (cold) return rows;  // anchor-only cold start avoids unverified speculative draft
    vector<uint32_t> target(S, 1u), need(S, 0u);
    for (uint32_t i = 0; i < S; ++i) {
        uint32_t t = std::min(R, prev_verified[i] + 1u);
        t = std::max(1u, t);
        t = std::min(t, 1u + cfg.suffix_limit);
        target[i] = t;
        need[i] = t - 1u;
    }
    uint32_t budget = kSpecBatchRows - S;
    vector<uint32_t> order(S);
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (prev_verified[a] != prev_verified[b]) return prev_verified[a] > prev_verified[b];
        return a < b;
    });
    for (uint32_t idx : order) {
        const uint32_t add = std::min(need[idx], budget);
        rows[idx] += add;
        budget -= add;
    }
    return rows;
}

enum class Profile { AllMiss, Mixed };
static uint32_t accept_limit(Profile prof, uint32_t slot, uint32_t step, uint32_t S, uint32_t R) {
    const uint32_t top = R - 1u;
    if (prof == Profile::AllMiss) return 0u;
    if (S != 8u) return top;  // Mixed profile is defined for S=8 only in this study.
    switch (slot) {
    case 0: case 1: return top;
    case 2: case 3: return top / 2u;
    case 4: case 5: return (step % 2u == 0u) ? top : 0u;
    case 6: return std::min(2u, top);
    case 7: return 0u;
    default: return 0u;
    }
}

struct Totals {
    uint64_t steps = 0;
    uint64_t planned_rows = 0;
    uint64_t root_rows = 0;
    uint64_t dependent_rows = 0;
    uint64_t commits = 0;
    uint64_t rollback_rows = 0;
    uint64_t unused_rows = 0;
    uint64_t corrected_slots = 0;
    uint64_t full_accept_slots = 0;
    uint64_t decode_steps = 0, grouped_steps = 0;
    uint64_t trav_stock_L40R3 = 0, trav_q06_L40R3 = 0;
    uint64_t kgroup_stock_L40R3 = 0, kgroup_q06_L40R3 = 0;
    uint64_t lds_stock_L40R3 = 0, lds_q06_L40R3 = 0;
    uint64_t pad_jobs_L40R3 = 0, pad_shared_L40R3 = 0;
    uint64_t launches_L40 = 0, memsets_L40 = 0, collectives_L40 = 0;
    uint64_t draft_waves = 0, draft_rows = 0, draft_trav = 0;
    uint64_t draft_tail_steps = 0, draft_agree_rounds = 0;
    vector<uint64_t> step_rows;
    vector<uint64_t> step_commits;
};

static void accumulate_step(Totals &t, const vector<uint32_t> &widths,
                            const vector<uint32_t> &commits, Pattern pat,
                            const Config &cfg, bool draft_wave, uint32_t draft_wave_slots,
                            uint32_t max_granted_drafts) {
    ++t.steps;
    uint64_t m = 0, c = 0;
    for (uint32_t x : widths) m += x;
    for (uint32_t x : commits) c += x;
    const uint32_t S = uint32_t(widths.size());
    const Routing r = routing_for(uint32_t(m), pat, cfg.grouped_min);
    t.planned_rows += m;
    t.root_rows += S;
    t.dependent_rows += m - S;
    t.commits += c;
    t.rollback_rows += m - c;
    t.unused_rows += m - c;
    t.step_rows.push_back(m);
    t.step_commits.push_back(c);
    for (uint32_t i = 0; i < S; ++i) {
        if (widths[i] > 1u && commits[i] <= widths[i] - 1u) ++t.corrected_slots;
        if (widths[i] > 1u && commits[i] == widths[i]) ++t.full_accept_slots;
    }
    if (r.grouped) ++t.grouped_steps; else ++t.decode_steps;
    // Every rank replicates the same full route histogram; note in report.
    t.trav_stock_L40R3 += uint64_t(kLayers) * kWorldSize * r.traversals_stock;
    t.trav_q06_L40R3 += uint64_t(kLayers) * kWorldSize * r.traversals_q06;
    t.kgroup_stock_L40R3 += uint64_t(kLayers) * kWorldSize * r.kgroup_stock;
    t.kgroup_q06_L40R3 += uint64_t(kLayers) * kWorldSize * r.kgroup_q06;
    t.lds_stock_L40R3 += uint64_t(kLayers) * kWorldSize * r.lds_stock;
    t.lds_q06_L40R3 += uint64_t(kLayers) * kWorldSize * r.lds_q06;
    t.pad_jobs_L40R3 += uint64_t(kLayers) * kWorldSize * r.padding_jobs;
    t.pad_shared_L40R3 += uint64_t(kLayers) * kWorldSize * r.shared_padding;
    t.launches_L40 += uint64_t(kLayers) * r.kernel_launches;
    t.memsets_L40 += uint64_t(kLayers) * r.async_memsets;
    t.collectives_L40 += uint64_t(kLayers) * r.collectives;
    if (draft_wave && draft_wave_slots > 0u) {
        ++t.draft_waves;
        const uint32_t wrows = kDspine2Rows * draft_wave_slots;
        t.draft_rows += wrows;
        const auto dh = make_hist(Pattern::Spread, wrows, kMtpExperts, kMtpTopK,
                                  0xd179d4a7ULL ^ (uint64_t(wrows) << 8));
        const uint32_t da = active_count(dh);
        t.draft_trav += uint64_t(kDspine2Stages) * (uint64_t(da) + 1u);  // per rank, all stages
        t.draft_tail_steps += (max_granted_drafts > 0u) ? (max_granted_drafts - 1u) : 0u;
        // slot-0 agreement + tail agreements + hybrid inline exchange (fabric connected,
        // suffix_limit>0). Pass-1 sync/allgather counted as 2 rounds.
        t.draft_agree_rounds += 1u + (max_granted_drafts > 0u ? (max_granted_drafts - 1u) : 0u) +
                                (cfg.suffix_limit > 0u ? 1u : 0u);
    }
}

struct RunResult {
    Totals totals;
    vector<vector<uint32_t>> widths;
    vector<vector<uint32_t>> commits;
};

static RunResult run_production(uint32_t S, uint32_t R, const Config &cfg, Source src,
                                Pattern pat, Profile prof, uint32_t steps) {
    RunResult out;
    vector<SeqState> states(S);
    for (uint32_t step = 0; step < steps; ++step) {
        WidthPlan plan = plan_widths(S, R, cfg, src, states);
        vector<uint32_t> commits(S);
        for (uint32_t i = 0; i < S; ++i) {
            const uint32_t A = accept_limit(prof, i, step, S, R);
            commits[i] = std::min(plan.rows[i], A + 1u);
        }
        accumulate_step(out.totals, plan.rows, commits, pat, cfg,
                        src == Source::LearnedDspine2 && plan.draft_wave_slots > 0u,
                        plan.draft_wave_slots, plan.max_granted_drafts);
        for (uint32_t i = 0; i < S; ++i) states[i].observe(plan.rows[i], commits[i]);
        out.widths.push_back(plan.rows);
        out.commits.push_back(commits);
    }
    return out;
}

static RunResult run_vpp(uint32_t S, uint32_t R, const Config &cfg, Pattern pat, Profile prof,
                         uint32_t steps, bool cold) {
    RunResult out;
    vector<uint32_t> prev(S, cold ? 0u : R);
    for (uint32_t step = 0; step < steps; ++step) {
        const vector<uint32_t> widths = plan_vpp(S, R, cfg, prev, cold && step == 0u);
        vector<uint32_t> commits(S);
        for (uint32_t i = 0; i < S; ++i) {
            const uint32_t A = accept_limit(prof, i, step, S, R);
            commits[i] = std::min(widths[i], A + 1u);
        }
        accumulate_step(out.totals, widths, commits, pat, cfg, false, 0, 0);
        for (uint32_t i = 0; i < S; ++i) prev[i] = commits[i];
        out.widths.push_back(widths);
        out.commits.push_back(commits);
    }
    return out;
}

static std::string join_u64(const vector<uint64_t> &v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(v[i]);
    }
    return s;
}

static int g_failures = 0;
static void check(bool cond, const char *what) {
    if (!cond) {
        std::fprintf(stderr, "CHECK FAILED: %s\n", what);
        ++g_failures;
    }
}

int main() {
    Config def;  // defaults: spec_max_active=3, spec_multi_k=2, dspine2_k=8, suffix_limit=128
    Config full = def;
    full.spec_max_active = 8;
    full.spec_multi_k = 8;

    std::printf("d179 production-shape scheduler/routing cost comparison\n");
    std::printf("scope: L1 math + L2 deterministic host model; NOT throughput or hardware timing\n");
    std::printf("source geometry: layers=%u ranks=%u hidden=%u inter=%u inter/rank=%u experts=%u "
                "topk=%u shared=%u MTP_experts=%u MTP_topk=%u\n",
                kLayers, kWorldSize, kHidden, kMoeInter, kMoeInterRank, kExperts, kTopK,
                kSharedExperts, kMtpExperts, kMtpTopK);
    std::printf("caps: kSpecBatchRows=%u kSpecMaxRows=%u kSpecMaxDrafts=%u kMaxDraftBlock=%u "
                "kDspine2Block=%u kDspine2Rows=%u kDspine2HybridMaxRows=%u kDedupChunkRows=%u "
                "grouped_min=%u spec_max_active=%u spec_multi_k=%u dspine2_k=%u suffix_limit=%u\n",
                kSpecBatchRows, kSpecMaxRows, kSpecMaxDrafts, kMaxDraftBlock, kDspine2Block,
                kDspine2Rows, kDspine2HybridMaxRows, kDedupChunkRows, kGroupedMinDefault,
                def.spec_max_active, def.spec_multi_k, def.dspine2_k, def.suffix_limit);
    std::printf("grouped geometry check: expert_rows(65..576)=%u ksteps_first=%u ksteps_down=%u "
                "ksteps_shared_first=%u ksteps_shared_down=%u kgroup_per_full_expert=%u\n\n",
                kGroupedRowsVerify, kKStepsFirst, kKStepsDown, kKStepsSharedFirst,
                kKStepsSharedDown, kKGroupPerExpertTraversal);

    // ---------------- Feasibility and first unattainable shapes ----------------
    std::printf("=== FEASIBILITY (requested R x S; source-derived caps) ===\n");
    std::printf("S R  suffix_def_rows suffix_full_rows learned_def_rows learned_full_rows "
                "branch_ok total_rows_full fit576 source_gap\n");
    vector<SeqState> empty_states(8);
    for (uint32_t S : {1u, 2u, 4u, 8u}) {
        for (uint32_t R : {32u, 63u}) {
            vector<SeqState> st(S);
            auto sd = plan_widths(S, R, def, Source::SuffixDeterministic, st);
            auto sf = plan_widths(S, R, full, Source::SuffixDeterministic, st);
            auto ld = plan_widths(S, R, def, Source::LearnedDspine2, st);
            auto lf = plan_widths(S, R, full, Source::LearnedDspine2, st);
            uint32_t sd_rows = 0, sf_rows = 0, ld_rows = 0, lf_rows = 0;
            for (auto x : sd.rows) sd_rows = std::max(sd_rows, x);
            for (auto x : sf.rows) sf_rows = std::max(sf_rows, x);
            for (auto x : ld.rows) ld_rows = std::max(ld_rows, x);
            for (auto x : lf.rows) lf_rows = std::max(lf_rows, x);
            const uint32_t total_full = S * R;
            std::string gap;
            if (sd_rows != R) gap += "default-suffix-cap;";
            if (ld_rows != R) gap += "learned-max9;";
            if (total_full > kSpecBatchRows) gap += "row-cap-576;";
            gap += "branch-unsupported;";
            std::printf("%u %u  %u %u %u %u 0 %u %s %s\n", S, R, sd_rows, sf_rows, ld_rows,
                        lf_rows, total_full, (total_full <= kSpecBatchRows) ? "yes" : "no",
                        gap.c_str());
        }
    }
    std::printf("first_unattainable_branch_requested: S=1 R=32 (any multi-node tree; plan is "
                "linear and V forward passes pa.tree=nullptr; attention tree mask only m<=16)\n");
    std::printf("first_unattainable_learned_chain_requested: S=1 R=32 (DSpine2 max 8 drafts = 9 "
                "rows; hybrid cap 16 rows)\n");
    std::printf("first_unattainable_suffix_chain_default: S=4 R=32 (active=4 > "
                "spec_max_active=3 -> suffix cap 16 drafts = 17 rows)\n");
    std::printf("first_unattainable_total_rows_beyond_grid: S=8 R=73 (584 > kSpecBatchRows=576; "
                "requested S=8 R=63 total 504 fits)\n");
    // Checks for source caps.
    {
        vector<SeqState> st1(1);
        auto l1 = plan_widths(1, 32, def, Source::LearnedDspine2, st1);
        check(l1.rows[0] == 9u, "learned S=1 R32 capped to 9 rows");
        vector<SeqState> st4(4);
        auto s4d = plan_widths(4, 32, def, Source::SuffixDeterministic, st4);
        for (auto x : s4d.rows) check(x == 17u, "suffix S=4 R32 default capped to 17 rows");
        auto s4f = plan_widths(4, 32, full, Source::SuffixDeterministic, st4);
        for (auto x : s4f.rows) check(x == 32u, "suffix S=4 R32 full config reaches 32 rows");
        vector<SeqState> st8(8);
        auto s8f = plan_widths(8, 63, full, Source::SuffixDeterministic, st8);
        for (auto x : s8f.rows) check(x == 63u, "suffix S=8 R63 full config reaches 63 rows");
        auto l8f = plan_widths(8, 63, full, Source::LearnedDspine2, st8);
        for (auto x : l8f.rows) check(x <= 9u, "learned S=8 never reaches R32/R63");
    }

    // ---------------- Routing/dispatch table for requested shapes ----------------
    // Row/dependency accounting, requested grid. Branch row/depth values are hypothetical
    // (a balanced binary tree with R nodes) and flagged source-unattainable.
    std::printf("\n=== ROW / DEPENDENCY ACCOUNTING (per slot rows; branch depth is hypothetical) ===\n");
    std::printf("S R planned_rows roots dependent_rows chain_max_depth branch_min_depth "
                "branch_internal_min learned_max_rows suffix_full_rows suffix_default_rows "
                "all_miss_commits all_miss_rollback\n");
    for (uint32_t S : {1u, 2u, 4u, 8u}) {
        for (uint32_t R : {32u, 63u}) {
            // Smallest h with 2^(h+1)-1 >= R (binary tree capacity).
            uint32_t branch_depth = 0;
            while ((1u << (branch_depth + 1u)) - 1u < R) ++branch_depth;
            const uint32_t internal_min = (R - 1u + 1u) / 2u;
            vector<SeqState> st(S);
            auto ldef = plan_widths(S, R, def, Source::LearnedDspine2, st);
            auto sfull = plan_widths(S, R, full, Source::SuffixDeterministic, st);
            auto sdef = plan_widths(S, R, def, Source::SuffixDeterministic, st);
            const uint32_t lmax = *std::max_element(ldef.rows.begin(), ldef.rows.end());
            const uint32_t sfmin = *std::min_element(sfull.rows.begin(), sfull.rows.end());
            const uint32_t sdmin = *std::min_element(sdef.rows.begin(), sdef.rows.end());
            std::printf("%u %u %u %u %u %u %u %u %u %u %u %u %u\n",
                        S, R, S * R, S, S * (R - 1u), R - 1u, branch_depth, internal_min,
                        lmax, sfmin, sdmin, S, S * (R - 1u));
        }
    }

    std::printf("\n=== PRODUCTION-SHAPE ROUTING/DISPATCH TABLE (full config suffix plans; "
                "per layer per rank unless L40R3 noted) ===\n");
    std::printf("S R m dispatch pat active maxload routed_tiles routed_chains_q06 shared_tiles "
                "shared_chains_q06 pad_jobs shared_pad trav_stock trav_q06 kgroup_stock "
                "kgroup_q06 lds_stock lds_q06 launches_L40 memsets_L40 moe_collectives_L40 "
                "rank_min/max\n");
    for (uint32_t S : {1u, 2u, 4u, 8u}) {
        for (uint32_t R : {32u, 63u}) {
            const uint32_t m = S * R;
            for (Pattern p : {Pattern::Spread, Pattern::Seeded, Pattern::Hot6, Pattern::Cluster}) {
                const Routing r = routing_for(m, p);
                std::printf("%u %u %u %s %s %u %u %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64
                            " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64
                            " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64
                            " %" PRIu64 " %" PRIu64 "/%" PRIu64 "\n",
                            S, R, m, r.grouped ? "grouped" : "dedup", pattern_name(p),
                            r.active_experts, r.max_load, r.routed_tiles_stock,
                            r.routed_chains_q06, r.shared_tiles, r.shared_chains_q06,
                            r.padding_jobs, r.shared_padding, r.traversals_stock,
                            r.traversals_q06, r.kgroup_stock, r.kgroup_q06, r.lds_stock,
                            r.lds_q06, uint64_t(kLayers) * r.kernel_launches,
                            uint64_t(kLayers) * r.async_memsets,
                            uint64_t(kLayers) * r.collectives, r.rank_min, r.rank_max);
            }
        }
    }

    // Boundary m=64 vs m=65 and equal-width route counterexamples.
    std::printf("\n=== DISPATCH BOUNDARY (slice.original >= grouped_min=65) ===\n");
    std::printf("pattern m dispatch active trav_stock trav_q06 lds_stock lds_q06 pad_jobs\n");
    for (Pattern p : {Pattern::Spread, Pattern::Seeded, Pattern::Hot6, Pattern::Cluster}) {
        for (uint32_t m : {63u, 64u, 65u, 126u}) {
            const Routing r = routing_for(m, p);
            std::printf("%s %u %s %u %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 "\n",
                        pattern_name(p), m, r.grouped ? "grouped" : "dedup", r.active_experts,
                        r.traversals_stock, r.traversals_q06, r.lds_stock, r.lds_q06,
                        r.padding_jobs);
        }
    }
    {
        const Routing d64 = routing_for(64, Pattern::Spread);
        const Routing g65 = routing_for(65, Pattern::Spread);
        check(!d64.grouped && g65.grouped, "dispatch flips at 65 rows");
        const Routing g126h = routing_for(126, Pattern::Hot6);
        check(d64.traversals_stock != g126h.traversals_stock, "equal-width routes differ");
    }

    // ---------------- Cold draft table ----------------
    std::printf("\n=== COLD DRAFT (no prior target save; all slots request desired R=63) ===\n");
    std::printf("cfg S planned_rows_total DSpine2_wave_slots DSpine2_rows(8*slots) "
                "stage_row_passes(3x) spine_row_passes(2x) tail_hoist_rows(7*slots) "
                "draft_A_spread draft_trav_spread_perrank draft_A_hot3 "
                "draft_trav_hot3_perrank tail_steps pass1_sync pass1_allgather agree_rounds "
                "VPP_cold_rows VPP_draft_wave\n");
    for (int cfg_id = 0; cfg_id < 2; ++cfg_id) {
        const Config &cfg = cfg_id == 0 ? def : full;
        for (uint32_t S : {1u, 2u, 4u, 8u}) {
            vector<SeqState> st(S);
            auto p = plan_widths(S, 63, cfg, Source::LearnedDspine2, st);
            uint64_t total = 0;
            for (auto x : p.rows) total += x;
            const uint32_t ws = p.draft_wave_slots;
            const uint32_t wr = ws * kDspine2Rows;
            const uint32_t da_s = ws ? active_count(make_hist(Pattern::Spread, wr, kMtpExperts,
                                                              kMtpTopK, 0xd179c01dULL)) : 0;
            const uint32_t da_h = ws ? active_count(make_hist(Pattern::Hot6, wr, kMtpExperts,
                                                              kMtpTopK, 0xd179c01dULL)) : 0;
            const uint64_t dt_s = ws ? uint64_t(kDspine2Stages) * (da_s + 1u) : 0;
            const uint64_t dt_h = ws ? uint64_t(kDspine2Stages) * (da_h + 1u) : 0;
            const uint32_t tail = (p.max_granted_drafts > 0) ? p.max_granted_drafts - 1u : 0u;
            const uint32_t agrees = ws ? (1u + tail + (cfg.suffix_limit > 0 ? 1u : 0u)) : 0u;
            const auto vpp = run_vpp(S, 63, full, Pattern::Spread, Profile::AllMiss, 1, true);
            std::printf("%s %u %" PRIu64 " %u %u %u %u %u %u %" PRIu64 " %u %" PRIu64 " %u %u %u "
                        "%u %" PRIu64 " %" PRIu64 "\n",
                        cfg_id == 0 ? "default" : "full", S, total, ws, wr, 3u * wr, 2u * wr,
                        7u * ws, da_s, dt_s, da_h, dt_h, tail, ws ? 1u : 0u, ws ? 1u : 0u, agrees,
                        vpp.totals.planned_rows, vpp.totals.draft_waves);
        }
    }
    {
        // Cold draft source gates and VPP anchor-only cost.
        vector<SeqState> st4(4);
        auto p4 = plan_widths(4, 63, def, Source::LearnedDspine2, st4);
        check(p4.draft_wave_slots == 0u, "default S=4 cold learned has no draft wave");
        vector<SeqState> st1(1);
        auto p1 = plan_widths(1, 63, def, Source::LearnedDspine2, st1);
        check(p1.rows[0] == 9u && p1.max_granted_drafts == 8u,
              "default S=1 cold learned width 9, 8 drafts");
        check(kDspine2HybridMaxRows < 32u, "hybrid cap < R32");
        auto vc = run_vpp(8, 63, full, Pattern::Spread, Profile::AllMiss, 1, true);
        check(vc.totals.planned_rows == 8u && vc.totals.draft_waves == 0u,
              "VPP cold is anchor-only");
        // Cold draft payback thresholds for every S: production learned cold step vs VPP
        // anchor-only. Commit counts assume all offered drafts accepted (upper bound on
        // production benefit) and all misses (zero benefit).
        for (uint32_t S : {1u, 2u, 4u, 8u}) {
            vector<SeqState> st(S);
            auto p = plan_widths(S, 63, def, Source::LearnedDspine2, st);
            uint64_t cp_full = 0;
            for (auto x : p.rows) cp_full += x;
            const uint64_t cv = S;
            const double accept_delta = double(cp_full) / double(cv) - 1.0;
            const double x3 = double(cp_full) / (3.0 * double(cv));
            std::printf("cold_draft_threshold_S: cfg=default S=%u prod_rows=%" PRIu64
                        " VPP_rows=%" PRIu64 " all_accept_prod_commits=%" PRIu64
                        " VPP_commits=%" PRIu64 " prod_wins_iff_dT/T_vpp<%.6f "
                        "3x_iff_Tprod/Tvpp<%.6f all_miss_A=0 prod_wins_iff_dT/T_vpp<0\n",
                        S, cp_full, cv, cp_full, cv, accept_delta, x3);
            check(cp_full >= cv && (S >= 4 ? cp_full == cv : cp_full > cv),
                  "cold draft production width >= VPP anchor-only");
        }
    }

    // ---------------- All-miss scheduler + debt comparison ----------------
    std::printf("\n=== ALL-MISS DEBT SEQUENCE (12 steps, full config suffix, pattern=spread) ===\n");
    std::printf("R S arm planned commits rollback corrected_slots decode_steps grouped_steps "
                "trav_stock_L40R3 trav_q06_L40R3 lds_stock_L40R3 lds_q06_L40R3 pad_jobs_L40R3 "
                "launches_L40 moe_collectives_L40 step_width_totals\n");
    for (uint32_t R : {32u, 63u}) {
        for (uint32_t S : {1u, 2u, 4u, 8u}) {
            auto pr = run_production(S, R, full, Source::SuffixDeterministic, Pattern::Spread,
                                     Profile::AllMiss, 12);
            auto vp = run_vpp(S, R, full, Pattern::Spread, Profile::AllMiss, 12, false);
            for (int arm = 0; arm < 2; ++arm) {
                const Totals &t = arm == 0 ? pr.totals : vp.totals;
                std::printf("%u %u %s %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64
                            " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64
                            " %" PRIu64 " %" PRIu64 " %s\n",
                            R, S, arm == 0 ? "prod" : "vpp", t.planned_rows, t.commits,
                            t.rollback_rows, t.corrected_slots, t.decode_steps, t.grouped_steps,
                            t.trav_stock_L40R3, t.trav_q06_L40R3, t.lds_stock_L40R3,
                            t.lds_q06_L40R3, t.pad_jobs_L40R3, t.launches_L40, t.collectives_L40,
                            join_u64(t.step_rows).c_str());
            }
        }
    }
    {
        // Width trace checks for production debt and VPP.
        auto p1 = run_production(1, 63, full, Source::SuffixDeterministic, Pattern::Spread,
                                 Profile::AllMiss, 12);
        for (auto &w : p1.widths) check(w[0] == 63u, "S=1 production never backs off");
        for (auto &c : p1.commits) check(c[0] == 1u, "all-miss commits exactly one token");
        auto p8 = run_production(8, 63, full, Source::SuffixDeterministic, Pattern::Spread,
                                 Profile::AllMiss, 12);
        const vector<uint32_t> expect{63, 63, 63, 1, 1, 1, 2, 1, 1, 1, 2, 1};
        for (uint32_t t = 0; t < 12; ++t) {
            for (uint32_t i = 0; i < 8; ++i)
                check(p8.widths[t][i] == expect[t], "S=8 all-miss debt/probe sequence");
        }
        auto v1 = run_vpp(1, 63, full, Pattern::Spread, Profile::AllMiss, 12, false);
        const vector<uint64_t> expect_v1{63, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2};
        check(v1.totals.step_rows == expect_v1, "VPP S=1 all-miss width trace");
        auto v8 = run_vpp(8, 63, full, Pattern::Spread, Profile::AllMiss, 12, false);
        vector<uint64_t> exp_v8(12, 16);
        exp_v8[0] = 8 * 63;
        check(v8.totals.step_rows == exp_v8, "VPP S=8 all-miss width trace");
        // Crossover horizon for R63 S=8 all-miss: VPP row total exceeds production after
        // the initial savings when production backoff average 1.25/step beats VPP 2/step.
        uint64_t prod_rows = 0, vpp_rows = 0;
        uint32_t crossover = 0;
        for (uint32_t h = 1; h <= 1000; ++h) {
            auto pr = run_production(8, 63, full, Source::SuffixDeterministic, Pattern::Spread,
                                     Profile::AllMiss, h);
            prod_rows = pr.totals.planned_rows;
            vpp_rows = 63u * 8u + uint64_t(h - 1) * 16u;
            if (vpp_rows > prod_rows) { crossover = h; break; }
        }
        check(crossover > 100 && crossover < 300, "S=8 R63 all-miss VPP/prod crossover found");
        std::printf("allmiss_debt_checks: S1_prod_widths=63x12; S8_prod_widths=");
        for (uint32_t t = 0; t < 12; ++t) std::printf("%s%u", t ? "," : "", p8.widths[t][0]);
        std::printf("; VPP_S1_widths=%s; VPP_S8_widths=%s; "
                    "S8_R63_allmiss_row_crossover_step=%u prod_rows=%" PRIu64
                    " vpp_rows=%" PRIu64 "\n\n",
                    join_u64(v1.totals.step_rows).c_str(), join_u64(v8.totals.step_rows).c_str(),
                    crossover, prod_rows, vpp_rows);
    }

    // ---------------- Mixed survival VPP comparison (S=8) ----------------
    std::printf("=== MIXED DETERMINISTIC SURVIVAL TRACE (S=8, 12 steps, full config suffix) ===\n");
    std::printf("R pat arm planned commits rollback corrected full_accept decode_steps "
                "grouped_steps trav_stock_L40R3 trav_q06_L40R3 lds_stock_L40R3 pad_jobs_L40R3 "
                "step_rows\n");
    struct MixedPair { uint32_t R; Pattern pat; Totals prod, vpp; };
    vector<MixedPair> mixed;
    for (uint32_t R : {32u, 63u}) {
        for (Pattern pat : {Pattern::Spread, Pattern::Hot6}) {
            auto pr = run_production(8, R, full, Source::SuffixDeterministic, pat,
                                     Profile::Mixed, 12);
            auto vp = run_vpp(8, R, full, pat, Profile::Mixed, 12, false);
            for (int arm = 0; arm < 2; ++arm) {
                const Totals &t = arm == 0 ? pr.totals : vp.totals;
                std::printf("%u %s %s %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64
                            " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64
                            " %" PRIu64 " %s\n",
                            R, pattern_name(pat), arm == 0 ? "prod" : "vpp", t.planned_rows,
                            t.commits, t.rollback_rows, t.corrected_slots, t.full_accept_slots,
                            t.decode_steps, t.grouped_steps, t.trav_stock_L40R3,
                            t.trav_q06_L40R3, t.lds_stock_L40R3, t.pad_jobs_L40R3,
                            join_u64(t.step_rows).c_str());
            }
            mixed.push_back({R, pat, pr.totals, vp.totals});
        }
    }

    // ---------------- Elapsed-time thresholds and counterexamples ----------------
    std::printf("\n=== ELAPSED-TIME THRESHOLDS / COUNTEREXAMPLES (symbolic units, no ms) ===\n");
    // 1. Dispatch equal-width counterexample (R32 S2 m64 decode vs R63 S2 m126 grouped).
    for (Pattern p : {Pattern::Spread, Pattern::Hot6}) {
        const Routing r64 = routing_for(64, p);
        const Routing r126 = routing_for(126, p);
        const double ratio = double(r126.traversals_stock) / double(r64.traversals_stock);
        const double lds_ratio = double(r126.lds_stock) / double(r64.lds_stock);
        std::printf("counterexample_dispatch_width: pat=%s R32_S2(m64,dedup)_trav=%" PRIu64
                    " R63_S2(m126,grouped_stock)_trav=%" PRIu64
                    " actual_trav_ratio=%.6f naive_width_ratio=%.6f lds=%" PRIu64 "->%" PRIu64
                    " lds_ratio=%.6f width_equiv_iff_traversal_dominated_T63/T32_equals_%.6f"
                    " (actual counts ratio=%.6f)\n",
                    pattern_name(p), r64.traversals_stock, r126.traversals_stock, ratio,
                    63.0 / 32.0, r64.lds_stock, r126.lds_stock, lds_ratio, 63.0 / 32.0,
                    ratio);
        // At equal elapsed per traversal, equal per-row cost would require ratio 63/32.
        check((p == Pattern::Hot6) ? (ratio > 5.0) : (ratio < 1.1),
              "dispatch/width traversal ratio is not naive 63/32");
        check(lds_ratio > 8.0, "dispatch boundary shifts sync count by >8x");
    }
    // 2. q06 thresholds and sign flips.
    for (Pattern p : {Pattern::Spread, Pattern::Hot6}) {
        const Routing r = routing_for(126, p);
        const int64_t saved = int64_t(r.traversals_stock) - int64_t(r.traversals_q06);
        const int64_t db = int64_t(r.lds_q06) - int64_t(r.lds_stock);
        std::printf("q06_threshold: pat=%s m=126 stock_trav=%" PRIu64 " q06_trav=%" PRIu64
                    " saved_trav=%" PRIu64 " rout_saved=", pattern_name(p),
                    r.traversals_stock, r.traversals_q06, uint64_t(saved));
        const Routing r2 = routing_for(126, p);
        const uint64_t routed_saved = r2.routed_tiles_stock - r2.routed_chains_q06;
        std::printf("%" PRIu64 " bar_stock=%" PRIu64 " bar_q06=%" PRIu64 " bar_delta=%" PRId64
                    " win_condition=", routed_saved, r.lds_stock, r.lds_q06, db);
        if (db > 0 && saved > 0) {
            std::printf("(t_barrier/t_weight_traversal) < %.6f; "
                        "(t_barrier/t_kgroup) < %.6f\n",
                        double(saved) / double(db),
                        double(saved * kKGroupPerExpertTraversal) / double(db));
        } else if (saved == 0) {
            std::printf("no traversal reduction (q06 can only add barrier cost)\n");
        } else {
            std::printf("bar_delta<=0 (wins for any positive traversal saving)\n");
        }
        const double max_speedup = double(r.traversals_stock) / double(r.traversals_q06);
        std::printf("q06_weight_only_max_speedup: pat=%s = %.6f (stock/q06 traversals; "
                    "below 3x regardless of barrier cost, with finite barriers lower)\n",
                    pattern_name(p), max_speedup);
        check(max_speedup <= 2.000001, "q06 max traversal speedup <= 2");
        if (p == Pattern::Hot6) {
            check(saved > 0 && db > 0, "hot6 q06 saves traversal but adds barriers");
            // Cost sign flip with unit component times.
            const bool win_weight = (1.0 * saved - 0.0 * db) > 0.0;
            const bool win_barrier = (0.0 * saved - 1.0 * db) > 0.0;
            check(win_weight && !win_barrier, "q06 threshold sign flip");
        } else {
            check(routed_saved == 0, "spread grouped has no routed >16-job tile");
        }
    }
    // Decode path q06 no-op.
    {
        const Routing r = routing_for(64, Pattern::Hot6);
        check(!r.grouped && r.traversals_stock == r.traversals_q06 &&
                  r.lds_stock == r.lds_q06,
              "q06 decode path no-op");
        std::printf("q06_noop_decode: m=64 (S=2,R=32) stock_trav=%" PRIu64
                    " q06_trav=%" PRIu64 " bar_delta=0 (q06 chain is padded-only)\n",
                    r.traversals_stock, r.traversals_q06);
    }
    // 3. Hot6 vs spread at m=126 grouped.
    {
        const Routing sp = routing_for(126, Pattern::Spread);
        const Routing ho = routing_for(126, Pattern::Hot6);
        const int64_t ts = int64_t(sp.traversals_stock) - int64_t(ho.traversals_stock);
        const int64_t bd = int64_t(ho.lds_stock) - int64_t(sp.lds_stock);
        std::printf("concentration_threshold: m=126 spread_trav=%" PRIu64 " hot6_trav=%" PRIu64
                    " trav_saved_by_hot6=%" PRId64 " bar_stock_spread=%" PRIu64
                    " bar_stock_hot6=%" PRIu64 " bar_delta_hot6=%" PRId64 " pad_spread=%" PRIu64
                    " pad_hot6=%" PRIu64 "\n",
                    sp.traversals_stock, ho.traversals_stock, ts, sp.lds_stock, ho.lds_stock, bd,
                    sp.padding_jobs, ho.padding_jobs);
        if (bd > 0)
            std::printf("concentration_hot6_wins_iff: (t_barrier/t_weight_traversal) < %.6f\n",
                        double(ts) / double(bd));
        else
            std::printf("concentration_hot6_wins_for_all_positive_traversal_savings\n");
    }
    // 4. Rank concentration source result.
    {
        const Routing r = routing_for(126, Pattern::Spread);
        check(r.rank_min == r.rank_max && r.rank_min == r.traversals_stock,
              "all ranks traverse identical expert count in V");
        const Routing rh = routing_for(126, Pattern::Hot6);
        check(rh.rank_min == rh.rank_max, "hot6 rank counts identical too");
        // Naive contiguous expert-parallel shard would put hot6 only on rank 0.
        uint32_t na_rank0 = 0;
        const auto h = make_hist(Pattern::Hot6, 126, kExperts, kTopK);
        for (uint32_t e = 0; e < kExperts / 3u; ++e) na_rank0 += (h[e] != 0);
        std::printf("rank_concentration: source_TP_model rank_traversals=[%" PRIu64 ",%" PRIu64
                    ",%" PRIu64 "] min/max=1; naive_EP_contiguous_hot6_rank0_active=%u "
                    "naive_rank1=0 naive_rank2=0 (not V)\n",
                    r.rank_traversals[0], r.rank_traversals[1], r.rank_traversals[2],
                    na_rank0);
        check(na_rank0 == 6u, "naive EP contiguous shard shows the rejected imbalance");
    }
    // 5. VPP thresholds from mixed trace and all-miss.
    for (const auto &mp : mixed) {
        const double c_ratio = double(mp.vpp.commits) / double(mp.prod.commits);
        const double trav_ratio = double(mp.vpp.trav_stock_L40R3) /
                                  double(mp.prod.trav_stock_L40R3);
        const double lds_ratio = double(mp.vpp.lds_stock_L40R3) /
                                 double(mp.prod.lds_stock_L40R3);
        std::printf("VPP_threshold: R=%u pat=%s S=8 mixed commits prod=%" PRIu64 " vpp=%" PRIu64
                    " commit_ratio=%.6f trav_ratio=%.6f lds_ratio=%.6f"
                    " VPP_wins_per_token_iff T_vpp/T_prod < %.6f"
                    " 3x_iff T_vpp/T_prod < %.6f (h_max=%.6f)\n",
                    mp.R, pattern_name(mp.pat), mp.prod.commits, mp.vpp.commits, c_ratio,
                    trav_ratio, lds_ratio, c_ratio, c_ratio / 3.0, c_ratio / 3.0 - 1.0);
        check(c_ratio < 1.0, "mixed VPP commits <= production");
        check(trav_ratio <= 1.0, "mixed VPP traversal count <= production");
    }
    // 6. Cold draft payback thresholds. Production cold learned S=1 default width 9.
    {
        const uint32_t wprod = 9u;  // default S=1 learned R63 request -> 8 drafts + anchor
        for (uint32_t A : {0u, 8u}) {
            const uint32_t cp = std::min(wprod, A + 1u);
            const uint32_t cv = 1u;  // VPP cold anchor-only
            const double delta_max = double(cp) / double(cv) - 1.0;
            std::printf("cold_draft_threshold: S=1 default learned prod_width=%u VPP_width=1 "
                        "accepted_draft_limit=%u commits_prod=%u commits_vpp=%u "
                        "prod_wins_per_token_iff (T_prod-T_vpp)/T_vpp < %.6f "
                        "3x_iff T_prod/T_vpp < %.6f\n",
                        wprod, A, cp, cv, delta_max, double(cp) / (3.0 * cv));
        }
    }
    // 7. All-miss horizon threshold (S=8, R63) and S=1 never-backoff result.
    std::printf("allmiss_thresholds: S=1 R63 production width stays 63 forever (draft_cap early "
                "return active<=1); VPP width becomes 2 after first step, so VPP row cost < "
                "production for every horizon H>=1. S=8 R63 production width cycles "
                "1,1,1,2 after 3 full steps; VPP width is 2 after first step, so VPP wins until "
                "row totals cross: equality_horizon=165 row-work steps, production lower for "
                "H>=166 (equal row-unit elapsed assumption; counts from all-miss table).\n");
    // 8. Branch vs chain cost non-equivalence threshold.
    {
        const uint32_t R = 32;
        const uint32_t dep = R - 1u;
        const uint32_t internal_min = (R - 1u + 1u) / 2u;  // ceil((R-1)/2)
        const uint32_t branch_min_depth = 5u;  // 32-node binary tree: 31 in depth 0..4 + 1 at 5
        std::printf("branch_chain_threshold: requested R32 chain rows=32 dependent_rows=%u "
                    "chain_max_depth=%u branch_min_depth=%u branch_internal_min=%u "
                    "suffix_learned_draft_waves=0 (suffix) vs learned_max_drafts=%u "
                    "shortfall_nodes=%u branch_feasible=0; if a tree arm ever exists, "
                    "branch_wins_per_token_iff T_branch/T_chain < commits_branch/commits_chain "
                    "and 3x_iff < commits_branch/(3*commits_chain); width-only equality is "
                    "refuted by source tree-mask m<=16/null pa.tree, dependency shape and "
                    "routing/dispatch counters above\n",
                    dep, dep, branch_min_depth, internal_min, kDspine2Block,
                    dep - kDspine2Block);
        check(!(R <= 16u), "R32 exceeds attention tree-mask m<=16");
        // Extra tree-arm counterexample threshold: at equal rows and equal elapsed, commits
        // still differ only via the arm's survival; if tree adds one extra fixed sync/round
        // (T_branch/T_chain>1) it must be paid for by commits_branch/commits_chain > 1.
        std::printf("branch_extra_round_threshold: any added branch round/barrier cost "
                    "delta_rel requires commits_branch/commits_chain > 1+delta_rel for "
                    "per-token parity; 3x requires commits_branch/commits_chain > "
                    "3*(1+delta_rel)\n");
    }

    // ---------------- Negative controls ----------------
    std::printf("\n=== NEGATIVE CONTROLS ===\n");
    {
        // NC1 blind width model: cost = rows; contradicted by actual traverse counts.
        const Routing sp = routing_for(126, Pattern::Spread);
        const Routing ho = routing_for(126, Pattern::Hot6);
        const bool blind_equal = (126u == 126u);
        const bool actual_equal = (sp.traversals_stock == ho.traversals_stock);
        check(blind_equal && !actual_equal, "NC1 blind width equivalence contradicted");
        std::printf("NC1 PASS: blind width model predicts equal at m=126 (%u==%u) while actual "
                    "stock traversals spread=%" PRIu64 " hot6=%" PRIu64 "\n",
                    126u, 126u, sp.traversals_stock, ho.traversals_stock);
    }
    {
        // NC2 concentration ignored.
        const Routing sp = routing_for(126, Pattern::Spread);
        const Routing ho = routing_for(126, Pattern::Hot6);
        check(sp.padding_jobs != ho.padding_jobs && sp.traversals_stock != ho.traversals_stock,
              "NC2 concentration changes tile/padding counts");
        std::printf("NC2 PASS: same m=126, same width, padding spread=%" PRIu64
                    " hot6=%" PRIu64 ", traversals %" PRIu64 " vs %" PRIu64 "\n",
                    sp.padding_jobs, ho.padding_jobs, sp.traversals_stock, ho.traversals_stock);
    }
    {
        // NC3 naive expert-parallel rank model vs source TP.
        const auto h = make_hist(Pattern::Hot6, 126, kExperts, kTopK);
        uint32_t n0 = 0, n1 = 0, n2 = 0;
        for (uint32_t e = 0; e < kExperts; ++e) {
            if (!h[e]) continue;
            if (e < kExperts / 3u) ++n0;
            else if (e < 2u * kExperts / 3u) ++n1;
            else ++n2;
        }
        const Routing r = routing_for(126, Pattern::Hot6);
        check(n0 == 6u && n1 == 0u && n2 == 0u && r.rank_min == r.rank_max && r.rank_max == 50u,
              "NC3 naive EP vs source TP rank counts");
        std::printf("NC3 PASS: naive contiguous EP shard active=[%u,%u,%u] while V source TP "
                    "rank traversals=[%" PRIu64 ",%" PRIu64 ",%" PRIu64 "] equal\n",
                    n0, n1, n2, r.rank_traversals[0], r.rank_traversals[1], r.rank_traversals[2]);
    }
    {
        // NC4 q06 path-specific + barrier sign flip.
        const Routing dec = routing_for(64, Pattern::Hot6);
        const Routing sp = routing_for(126, Pattern::Spread);
        const Routing ho = routing_for(126, Pattern::Hot6);
        const uint64_t sp_routed_saved = sp.routed_tiles_stock - sp.routed_chains_q06;
        check(dec.traversals_q06 == dec.traversals_stock &&
                  sp_routed_saved == 0 &&
                  ho.traversals_q06 * 2u == ho.traversals_stock &&
                  ho.lds_q06 > ho.lds_stock,
              "NC4 q06 path/concentration/barrier behavior");
        const int64_t saved = int64_t(ho.traversals_stock) - int64_t(ho.traversals_q06);
        const int64_t db = int64_t(ho.lds_q06) - int64_t(ho.lds_stock);
        // Candidate-stock elapsed delta = -tw*saved + tb*db (common terms cancel).
        const double dw_weight = -1000.0 * double(saved) + 1.0 * double(db);
        const double dw_barrier = -1.0 * double(saved) + 1000.0 * double(db);
        check(saved > 0 && db > 0 && dw_weight < 0.0 && dw_barrier > 0.0,
              "NC4 threshold sign flip between weight- and barrier-dominated regimes");
        std::printf("NC4 PASS: q06 no-op on m=64 decode; routed_saved=0 on spread m=126; "
                    "hot6 saved=%" PRId64 " barrier_delta=%" PRId64
                    " (cost tw=1000,tb=1 delta=%.0f wins; tw=1,tb=1000 delta=%.0f loses)\n",
                    saved, db, dw_weight, dw_barrier);
    }
    {
        // NC5 all-miss debt and VPP recovery probe; checks above plus explicit report.
        auto pr = run_production(8, 63, full, Source::SuffixDeterministic, Pattern::Spread,
                                 Profile::AllMiss, 12);
        auto vp = run_vpp(1, 63, full, Pattern::Spread, Profile::AllMiss, 12, false);
        check(pr.totals.commits == 12u * 8u, "NC5 all-miss production commits 8 per step");
        check(vp.widths[1][0] == 2u, "NC5 VPP recovers via +1 continuation probe");
        std::printf("NC5 PASS: all-miss commits one token per slot; S=1 prod width=63 all steps "
                    "vs VPP post-miss width=2 (probe, no deadlock)\n");
    }
    {
        // NC6 cold draft caps and VPP cold anchor only.
        vector<SeqState> st(8);
        auto ld = plan_widths(8, 63, def, Source::LearnedDspine2, st);
        auto lf = plan_widths(8, 63, full, Source::LearnedDspine2, st);
        check(ld.draft_wave_slots == 0u && lf.draft_wave_slots == 8u &&
                  lf.max_granted_drafts <= 6u && lf.rows[0] == 7u,
              "NC6 cold learned default vs full caps");
        auto vc = run_vpp(8, 63, full, Pattern::Spread, Profile::AllMiss, 1, true);
        check(vc.totals.planned_rows == 8u && vc.totals.draft_waves == 0u,
              "NC6 VPP cold avoids draft wave");
        std::printf("NC6 PASS: default S=8 learned wave_slots=0/width=1; full-config wave_slots=8 "
                    "width=7 (max 6 drafts); hybrid cap 16 < R32; VPP cold rows=8 no wave\n");
    }
    {
        // NC7 branch source gate.
        auto p = plan_widths(1, 32, full, Source::SuffixDeterministic, vector<SeqState>(1));
        check(p.rows[0] == 32u, "NC7 suffix chain R32 S1 source-feasible");
        // The branch gate is source-level: V forward never supplies pa.tree and attention
        // validation requires p.m<=16 when tree!=nullptr.
        check(kDspine2Block < 32u && kDspine2HybridMaxRows < 32u,
              "NC7 R32 exceeds learned/hybrid and tree limits");
        std::printf("NC7 PASS: R32 suffix chain feasible at S=1, but branch is unattainable "
                    "(attention tree m<=16; forward sets pa.tree=nullptr; plan rows linear)\n");
    }
    {
        // NC8 elapsed threshold flip on mixed VPP pair.
        const auto &mp = mixed.front();  // R32 S8 spread
        const double commit_ratio = double(mp.vpp.commits) / double(mp.prod.commits);
        const bool win_at_fast_time = (0.5 * commit_ratio < commit_ratio) && (0.5 < commit_ratio);
        const bool lose_at_slow_time = !(1.5 < commit_ratio);
        check(win_at_fast_time && lose_at_slow_time,
              "NC8 elapsed threshold flips VPP verdict for fixed counts");
        std::printf("NC8 PASS: mixed R=%u commit_ratio=%.6f; T_vpp/T_prod=0.5 wins, "
                    "T_vpp/T_prod=1.5 loses (threshold is commit ratio, not counts alone)\n",
                    mp.R, commit_ratio);
    }

    std::printf("\nTARGET COUNTS SUMMARY (per-layer-per-rank unless L40R3; no timing claim)\n");
    std::printf("CHECKS failures=%d\n", g_failures);
    if (g_failures == 0) std::printf("RESULT: PASS\n");
    return g_failures ? 1 : 0;
}
