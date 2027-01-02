// D208: deterministic shared-expert panel scheduler over D187 rank buckets +
// launch-list/staging/sector price. Header-only C++20, no HIP/device dependency.
#ifndef D208_SCHED_HPP
#define D208_SCHED_HPP

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <utility>
#include <vector>

#include "d187_router.hpp"

namespace d208 {

using namespace d187;

enum SchedMode : u32 { kWindowLocal = 0, kPlanMerged = 1, kForceRows = 2 };

enum SchedErrBits : u32 {
    kSchedNone = 0,
    kSchedShape = 1u << 0,
    kSchedMap = 1u << 1,
    kSchedCover = 1u << 2,
    kSchedOrder = 1u << 3,
    kSchedRec = 1u << 4,
    kSchedDet = 1u << 5,
};

inline constexpr u32 kJobHdrBytes = 24;  // rank, expert, local_rec, stage_off, window, S
inline constexpr u32 kJobEntryBytes = 8; // gslot u32 + rec u32
inline constexpr u32 kLaunchArgBytes = 64;

struct PanelJob {
    u32 window = 0xffffffffu, rank = 0, expert = 0, local_rec = 0, stage_off = 0;
    u8 S = 0;
    u8 pad_[3] = {0, 0, 0};
    u32 gslot[4] = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
    u32 rec[4] = {0, 0, 0, 0};
};

inline bool same_job(const PanelJob& a, const PanelJob& b) {
    return a.window == b.window && a.rank == b.rank && a.expert == b.expert &&
           a.local_rec == b.local_rec && a.stage_off == b.stage_off && a.S == b.S &&
           std::memcmp(a.gslot, b.gslot, sizeof a.gslot) == 0 &&
           std::memcmp(a.rec, b.rec, sizeof a.rec) == 0;
}

inline u32 job_desc_bytes(const PanelJob& j) {
    return kJobHdrBytes + kJobEntryBytes * u32(j.S);
}

struct SchedPlan {
    u32 mode = 0, window_tokens = 0, top_k = 0, total_slots = 0;
    u32 entries = 0, runs_fed = 0, stage_tokens = 0;
    u32 jobs_s[5] = {0, 0, 0, 0, 0};
    u64 sched_ops = 0;
    std::vector<PanelJob> jobs;
};

struct SchedSrc {
    u32 gslot = 0, rec = 0;
};
struct SchedRun {
    u32 expert = 0, rank = 0, local_rec = 0;
    std::vector<SchedSrc> entries;
};

// Deterministic split of one expert run: 4s first, then 2 if >=2 left, then
// one-row residue if odd.  C=3->2+1; 5->4+1; 6->4+2; 7->4+2+1; 8->4+4.
inline void build_schedule(const Plan& p, SchedMode mode, SchedPlan& out) {
    out = SchedPlan{};
    out.mode = u32(mode);
    out.window_tokens = p.window_tokens;
    out.top_k = p.top_k;
    out.total_slots = p.total_slots;
    u32 stage_tok = 0;
    auto emit = [&](const SchedRun& ra, size_t off, u32 s) {
        PanelJob j{};
        const u32 m0 = ra.entries[off].gslot / p.top_k;
        j.window = m0 / p.window_tokens;
        j.rank = ra.rank;
        j.expert = ra.expert;
        j.local_rec = ra.local_rec;
        j.stage_off = stage_tok;
        stage_tok += s;
        j.S = u8(s);
        for (u32 i = 0; i < 4; ++i) {
            if (i < s) {
                j.gslot[i] = ra.entries[off + i].gslot;
                j.rec[i] = ra.entries[off + i].rec;
            } else {
                j.gslot[i] = 0xffffffffu;
                j.rec[i] = 0;
            }
        }
        out.jobs.push_back(j);
        out.jobs_s[s]++;
        out.entries += s;
        out.sched_ops += 4u + 2u * s;  // descriptor fields + 2 words/entry written
    };
    auto split = [&](const SchedRun& ra) {
        size_t i = 0, c = ra.entries.size();
        while (i < c) {
            const size_t rem = c - i;
            const u32 s = rem >= 4 ? 4u : (rem >= 2 ? 2u : 1u);
            emit(ra, i, s);
            i += s;
        }
    };
    auto feed = [&](const std::vector<SchedSrc>& src, u32 rank, u32 expert,
                    u32 local_rec) {
        SchedRun ra{expert, rank, local_rec, {}};
        ra.entries.assign(src.begin(), src.end());
        out.runs_fed++;
        out.sched_ops += 2u + src.size();
        if (mode == kForceRows) {
            for (size_t i = 0; i < src.size(); ++i) emit(ra, i, 1);
        } else {
            split(ra);
        }
    };

    if (mode == kWindowLocal || mode == kForceRows) {
        for (const WindowPlan& w : p.windows) {
            for (u32 r = 0; r < p.ranks; ++r) {
                const RankPlan& rp = w.ranks[r];
                for (u32 z : rp.run_ids) {
                    const ExpertRun& er = w.experts[z];
                    std::vector<SchedSrc> src;
                    src.reserve(er.entries.size());
                    for (const Entry& en : er.entries)
                        src.push_back(SchedSrc{en.gslot, w.rec[en.wslot]});
                    feed(src, r, er.expert, er.local_rec);
                }
            }
        }
    } else {
        for (u32 r = 0; r < p.ranks; ++r) {
            std::vector<SchedRun> accs;
            std::vector<i32> map(p.num_experts, -1);
            out.sched_ops += p.num_experts;
            for (const WindowPlan& w : p.windows) {
                const RankPlan& rp = w.ranks[r];
                for (u32 z : rp.run_ids) {
                    const ExpertRun& er = w.experts[z];
                    i32& slot = map[er.expert];
                    if (slot < 0) {
                        slot = i32(accs.size());
                        SchedRun nr{er.expert, r, er.local_rec, {}};
                        accs.push_back(nr);
                    }
                    SchedRun& ra = accs[size_t(slot)];
                    for (const Entry& en : er.entries)
                        ra.entries.push_back(SchedSrc{en.gslot, w.rec[en.wslot]});
                }
            }
            std::sort(accs.begin(), accs.end(),
                      [](const SchedRun& a, const SchedRun& b) {
                          return a.expert < b.expert;
                      });
            for (const SchedRun& ra : accs) {
                out.runs_fed++;
                out.sched_ops += 2u + ra.entries.size();
                split(ra);
            }
        }
    }
    out.stage_tokens = stage_tok;
}

inline u32 verify_schedule(const Plan& p, const SchedPlan& sp, SchedMode mode,
                           bool check_rebuild = true) {
    u32 err = kSchedNone;
    if (sp.mode != u32(mode) || sp.window_tokens != p.window_tokens ||
        sp.top_k != p.top_k || sp.total_slots != p.total_slots ||
        sp.jobs.empty() != (p.ctr.route_entries == 0))
        err |= kSchedShape;
    std::vector<u32> seen(p.total_slots, 0);
    u32 expect_stage = 0;
    u64 entries = 0;
    u32 jc[5] = {0, 0, 0, 0, 0};
    // tuple key: wl/rows -> (window,rank,expert,gslot); merged -> (rank,expert,gslot)
    u32 prev_w = 0, prev_r = 0, prev_e = 0, prev_g = 0;
    bool first = true;
    for (const PanelJob& j : sp.jobs) {
        if (!(j.S == 1 || j.S == 2 || j.S == 4)) err |= kSchedShape;
        const u32 s = j.S;
        if (u32(s) > 4) continue;
        if (j.stage_off != expect_stage) err |= kSchedOrder;
        expect_stage += s;
        jc[s]++;
        entries += s;
        for (u32 i = s; i < 4; ++i)
            if (j.gslot[i] != 0xffffffffu || j.rec[i] != 0) err |= kSchedShape;
        if (j.rank >= p.ranks || j.expert >= p.num_experts) { err |= kSchedMap; continue; }
        if (j.rank != expert_rank(j.expert, p.num_experts, p.ranks) ||
            j.local_rec != local_rec_of(j.expert, p.num_experts, p.ranks))
            err |= kSchedMap;
        for (u32 i = 0; i < s; ++i) {
            if (i) {
                if (j.gslot[i] <= j.gslot[i - 1]) err |= kSchedOrder;
                if (j.gslot[i] == 0xffffffffu) err |= kSchedShape;
            } else if (j.gslot[0] == 0xffffffffu) {
                err |= kSchedShape;
                continue;
            }
            const u32 g = j.gslot[i];
            if (g >= p.total_slots) { err |= kSchedMap; continue; }
            seen[g]++;
            if (seen[g] > 1) err |= kSchedCover;
            const u32 m = g / p.top_k, k = g % p.top_k;
            const i32 id = p.routes[m].id[k];
            if (id < 0 || u32(id) != j.expert) err |= kSchedMap;
            const u32 wi = m / p.window_tokens;
            if (wi >= p.windows.size()) { err |= kSchedMap; continue; }
            const WindowPlan& w = p.windows[wi];
            const u32 lm = m - w.token0;
            if (lm >= w.M) { err |= kSchedMap; continue; }
            const u32 wslot = lm * p.top_k + k;
            if (i == 0 && j.window != wi) err |= kSchedRec;
            if (wslot >= w.slots) { err |= kSchedMap; continue; }
            const u32 z = w.slot_z[wslot];
            if (z >= w.U()) { err |= kSchedMap; continue; }
            const ExpertRun& er = w.experts[z];
            if (er.expert != j.expert || er.rank != j.rank ||
                er.local_rec != j.local_rec)
                err |= kSchedMap;
            if (w.rec[wslot] != j.rec[i]) err |= kSchedRec;
            if (w.slot_rank[wslot] != j.rank) err |= kSchedMap;
        }
        const u32 first_g = j.gslot[0];
        if (!first) {
            // explicit tuple monotonic check
            bool inc;
            if (mode == kPlanMerged)
                inc = j.rank > prev_r ||
                      (j.rank == prev_r && j.expert > prev_e) ||
                      (j.rank == prev_r && j.expert == prev_e && first_g > prev_g);
            else
                inc = j.window > prev_w ||
                      (j.window == prev_w && j.rank > prev_r) ||
                      (j.window == prev_w && j.rank == prev_r && j.expert > prev_e) ||
                      (j.window == prev_w && j.rank == prev_r && j.expert == prev_e &&
                       first_g > prev_g);
            if (!inc) err |= kSchedOrder;
        }
        first = false;
        prev_w = j.window; prev_r = j.rank; prev_e = j.expert; prev_g = first_g;
    }
    if (entries != sp.entries || entries != p.ctr.route_entries) err |= kSchedCover;
    if (expect_stage != sp.stage_tokens) err |= kSchedShape;
    for (u32 s : {1u, 2u, 4u})
        if (jc[s] != sp.jobs_s[s]) err |= kSchedShape;
    u32 covered = 0;
    for (u32 m = 0; m < p.S; ++m)
        for (u32 k = 0; k < p.top_k; ++k) {
            const u32 g = m * p.top_k + k;
            const bool pad = p.routes[m].id[k] < 0;
            if (pad) {
                if (seen[g] != 0) err |= kSchedCover;
            } else {
                if (seen[g] != 1) err |= kSchedCover;
                else ++covered;
            }
        }
    if (covered != p.ctr.route_entries) err |= kSchedCover;
    if (check_rebuild) {
        SchedPlan again;
        build_schedule(p, mode, again);
        if (again.jobs.size() != sp.jobs.size() || again.sched_ops != sp.sched_ops ||
            again.entries != sp.entries || again.runs_fed != sp.runs_fed) {
            err |= kSchedDet;
        } else {
            for (size_t i = 0; i < sp.jobs.size(); ++i)
                if (!same_job(sp.jobs[i], again.jobs[i])) { err |= kSchedDet; break; }
        }
    }
    return err;
}

// ---- price: per-launch lists, staging copies, LDS, sectors/lines ----------
struct Price {
    u64 jobs = 0, entries = 0, s1 = 0, s2 = 0, s4 = 0;
    u64 scale_expr = 0, nib_expr = 0, mask_expr = 0, asc_expr = 0, act_expr = 0;
    u64 lds_w_expr = 0, lds_r_expr = 0, y_expr = 0;
    u64 scale_sectors = 0, nib_sectors = 0, total_sectors = 0;
    u64 scale_bytes = 0, nib_bytes = 0, total_bytes = 0;
    u64 raw_line_bytes = 0, uniq_line_bytes = 0;
    u64 read_cols = 0;
    u64 seq_unique_sectors = 0, seq_unique_line_bytes = 0, seq_unique_experts = 0;
    u64 staging_in_bytes = 0, staging_y_bytes = 0, staging_copy_bytes = 0;
    u64 stage_peak_bytes = 0, lds_peak_bytes = 0;
    u64 lds_traffic_bytes = 0, union_or_ops = 0;
    u64 list_desc_bytes = 0, launch_arg_bytes = 0, list_total_bytes = 0;
    u64 sched_ops = 0, record_full_bytes = 0;
};

inline Price price_schedule(const Plan& p, const SchedPlan& sp, const u32* slot_masks) {
    Price q{};
    const u32 N = p.N, G = p.G, tiles = (N + 63u) / 64u;
    const u32 cb = (N + 1u) / 2u;
    const u32 scale_lines = (N + 127u) / 128u;
    const u32 nib_lines = (cb + 127u) / 128u;
    q.jobs = sp.jobs.size();
    q.entries = sp.entries;
    q.s1 = sp.jobs_s[1]; q.s2 = sp.jobs_s[2]; q.s4 = sp.jobs_s[4];
    q.sched_ops = sp.sched_ops;
    const u64 per_tok_in = u64(G) * (4u + 4u + 32u * 4u);  // mask+asc+act staged
    std::map<u64, std::vector<u32>> seq_or;
    std::vector<u32> u(G);
    for (const PanelJob& j : sp.jobs) {
        const u32 s = j.S;
        std::fill(u.begin(), u.end(), 0u);
        for (u32 i = 0; i < s; ++i) {
            const u32* m = slot_masks + size_t(j.gslot[i]) * G;
            for (u32 g = 0; g < G; ++g) u[g] |= m[g];
        }
        u64 rc = 0;
        for (u32 g = 0; g < G; ++g) rc += u64(__builtin_popcount(u[g]));
        q.read_cols += rc;
        q.scale_expr += u64(tiles) * G;
        q.nib_expr += u64(tiles) * rc;
        q.mask_expr += u64(tiles) * s * G;
        q.asc_expr += u64(tiles) * s * G;
        q.act_expr += u64(tiles) * s * G * 32u;
        q.lds_w_expr += u64(tiles) * 256u * 2u * s;
        q.lds_r_expr += u64(tiles) * 64u * 8u * s;
        q.y_expr += u64(tiles) * 64u * s;
        const u64 sc_sec = u64(tiles) * G * 2u;
        const u64 nb_sec = u64(tiles) * rc;
        q.scale_sectors += sc_sec;
        q.nib_sectors += nb_sec;
        q.total_sectors += sc_sec + nb_sec;
        q.scale_bytes += sc_sec * 32u;
        q.nib_bytes += nb_sec * 32u;
        q.raw_line_bytes += (u64(tiles) * G + u64(tiles) * rc) * 128u;
        q.uniq_line_bytes += (u64(scale_lines) * G + u64(nib_lines) * rc) * 128u;
        q.lds_traffic_bytes += u64(tiles) * s * (256u * 2u * 4u + 64u * 8u * 4u);
        if (u64(s) * 2048u > q.lds_peak_bytes) q.lds_peak_bytes = u64(s) * 2048u;
        if (s >= 2) {
            const u64 inb = u64(s) * per_tok_in;
            const u64 peak = inb + u64(s) * N * 4u;
            q.staging_in_bytes += inb;
            q.staging_y_bytes += u64(s) * N * 4u;
            q.staging_copy_bytes += 2u * inb;
            if (peak > q.stage_peak_bytes) q.stage_peak_bytes = peak;
            q.union_or_ops += u64(tiles) * 32u * G * 32u * (s - 1u);
        } else {
            if (q.stage_peak_bytes < per_tok_in + N * 4u)
                q.stage_peak_bytes = per_tok_in + N * 4u;
        }
        const u64 db = job_desc_bytes(j);
        q.list_desc_bytes += db;
        q.launch_arg_bytes += kLaunchArgBytes;
        q.record_full_bytes += p.geom.rec;
        const u64 key = (u64(j.rank) << 32) | j.expert;
        auto& acc = seq_or[key];
        if (acc.empty()) acc.assign(G, 0u);
        for (u32 g = 0; g < G; ++g) acc[g] |= u[g];
    }
    q.total_bytes = q.scale_bytes + q.nib_bytes;
    q.list_total_bytes = q.list_desc_bytes + q.launch_arg_bytes;
    for (const auto& kv : seq_or) {
        u64 rc = 0;
        for (u32 w : kv.second) rc += u64(__builtin_popcount(w));
        q.seq_unique_experts++;
        q.seq_unique_sectors += u64(tiles) * G * 2u + u64(tiles) * rc;
        q.seq_unique_line_bytes +=
            (u64(scale_lines) * G + u64(nib_lines) * rc) * 128u;
    }
    return q;
}

}  // namespace d208
#endif
