#pragma once
// D243: loader + activation integration bridge.
// - D204 Join (HMNL/D185/D182) -> masked/Dense readers
// - D207 single-copy D5 loader -> D204-style window stamps/pre/post checks
// - D186 typed E8M0 -> exact A139 float asc per launch row, D204 fill_batch
// - route-order assembly (gslot = token*topk + k), copy counters, native oracle
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "d204_join.hpp"
#include "d169_bridge.hpp"
#include "d207_d5_loader.hpp"

namespace d243 {

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

inline constexpr u32 kN = 1536u;
inline constexpr u32 kK = 7168u;
inline constexpr u32 kG = 224u;
inline constexpr u32 kRanks = d204::kRanks;
inline constexpr u32 kExperts = d204::kExperts;
inline constexpr u32 kD5Threshold = 33u;  // d211 default: matches masked popcount path
inline constexpr u64 kD5Rec = d207::kRecordBytes;  // 5,849,088
inline constexpr u64 kHmnlRec = d204::kRec;        // 5,849,216

// ---------------------------------------------------------------------------
// Copy accounting: per launch row, then per token (topk rows) reported.
// ---------------------------------------------------------------------------
struct CopyCat {
    u64 ops = 0;
    u64 bytes = 0;
    void add(u64 o, u64 b) { ops += o; bytes += b; }
};
struct CopyMeter {
    CopyCat producer_raw, producer_act, producer_scale, producer_masks;
    CopyCat scale_adapter;   // typed byte scale -> float asc per route row
    CopyCat row_mask;        // D204 fill_batch union mask copy per row
    CopyCat row_act;         // D204 fill_batch wslot act copy per row
    CopyCat row_asc_init;    // D204 fill_batch asc=1 write per row
    CopyCat row_asc_real;    // overwrite row asc from D186 typed scales
    CopyCat row_y_sentinel;  // y sentinel fill (masked/dense/d5), per row
    CopyCat gather[3];       // y row -> gslot output row per reader
    CopyCat publish[3];      // gslot staged -> published output per reader
    CopyCat d5_load;         // D207 loader traffic (includes tile scratch)
    CopyCat table_load;      // D185 build traffic for HMNL records

    u64 input_route_bytes() const {
        return scale_adapter.bytes + row_mask.bytes + row_act.bytes +
               row_asc_init.bytes + row_asc_real.bytes + row_y_sentinel.bytes / 3u;
    }
    u64 output_route_bytes() const {
        u64 b = 0;
        for (int i = 0; i < 3; ++i) b += gather[i].bytes + publish[i].bytes;
        return b;
    }
};

// ---------------------------------------------------------------------------
// Independent native-weight W2 reference (strict IEEE order, dense all-lane
// FMA; signed zeros/subnormals/denorm mode 3). Returns error bits 4|8.
// ---------------------------------------------------------------------------
struct NativeExpert {
    u32 id = 0;
    std::vector<u8> w;  // N*G*16 row-major nibble pairs
    std::vector<u8> s;  // N*G E8M0
};

inline float e2m1_code(u32 c) {
    const u32 m = c & 7u;
    const u32 mag = m < 2u ? m * 0x3f000000u : (252u + m) << 22u;
    return d169::bits_f32(mag | ((c & 8u) << 28u));
}
inline float e8m0_weight(u8 s) {
    return d169::bits_f32(s ? (u32(s) << 23u) : 0x00400000u);
}

inline u32 oracle_w2_row(const NativeExpert& ex, const float* act,
                         const float* asc, float* y_row,
                         u32 N = kN, u32 G = kG) {
    u32 err = 0u;
    for (u32 n = 0; n < N; ++n) {
        float partial[8]{};
        for (u32 w = 0; w < 8u; ++w) {
            float sum = 0.0f;
            for (u32 g = w; g < G; g += 8u) {
                const u8* blk_w = ex.w.data() +
                                  (std::size_t(n) * G + g) * 16u;
                const u8 sc = ex.s[std::size_t(n) * G + g];
                if (sc == 255u) err |= 4u;
                const float ws = e8m0_weight(sc);
                const float a = asc[g];
                const u32 ab = d169::f32_bits(a);
                if (ab == 0u || ab >= 0x7f800000u ||
                    ((ab & 0x7fffffu) && (ab & (ab - 1u))))
                    err |= 4u;
                float p[4]{};
                for (u32 j = 0; j < 32u; ++j) {
                    const u8 byte = blk_w[j >> 1u];
                    const u8 nib = (j & 1u) ? u8(byte >> 4u) : u8(byte & 0x0fu);
                    const float x = act[g * 32u + j];
                    if ((d169::f32_bits(x) & 0x7fffffffu) >= 0x7f800000u) err |= 2u;
                    p[(j >> 1u) & 3u] = std::fma(x, e2m1_code(nib), p[(j >> 1u) & 3u]);
                }
                const float v = (p[0] + p[1]) + (p[2] + p[3]);
                const float term = (v * a) * ws;
                sum += term;
            }
            partial[w] = sum;
        }
        float v[4];
        for (u32 i = 0; i < 4u; ++i) v[i] = partial[i] + partial[i + 4u];
        const float z = (v[0] + v[2]) + (v[1] + v[3]);
        if ((d169::f32_bits(z) & 0x7fffffffu) >= 0x7f800000u) {
            err |= 8u;
            y_row[n] = d169::bits_f32(0x7fc00001u);
        } else {
            y_row[n] = z;
        }
    }
    return err;
}

// ---------------------------------------------------------------------------
// D5 reader binding: D187 WindowPlan -> D207 slots, D204-style stamps/gate.
// ---------------------------------------------------------------------------
struct D5Stamp {
    u32 s = 0, z = 0, expert = 0, local_rec = 0, wslot = 0, gslot = 0;
    u64 gen = 0, digest = 0;
    const u8* ptr = nullptr;
};

struct D5Binding {
    u32 rank = 0, block_id = 0, block_ord = 0, window = 0;
    u32 rows = 0, unique_runs = 0;
    std::vector<D5Stamp> st;
};

struct D5CheckStats {
    u64 rows = 0;
    u64 meta_fields = 0;
    u64 meta_bytes = 0;
    u64 asc_words = 0;
    u64 asc_bytes = 0;
    u64 digest_rows = 0;
    u64 digest_bytes = 0;
    void clear() { *this = D5CheckStats{}; }
};

struct D5LoadStats {
    u64 loads = 0;
    u64 reuses = 0;
    u64 tile_bytes_read = 0;
    u64 record_bytes_written = 0;
    u64 inverse_read = 0;
    u64 scratch_scrub = 0;
    u64 bind_digest_bytes = 0;
};

class D5Join {
public:
    struct Cfg {
        const hml5::Loader* M = nullptr;
        d207::Loader* d5 = nullptr;
        u32 rank = 0;
        u32 block_id = 0;
    };

    d204::JStatus open(const Cfg& c) {
        if (!c.M || !c.d5 || !c.d5->bound() || c.rank >= kRanks ||
            c.d5->rank() != c.rank || c.d5->capacity() == 0u)
            return {d204::JErr::BadArg, 1u};
        if (c.M->census.ranks != kRanks || c.M->spec.n_experts != kExperts)
            return {d204::JErr::Partition, 2u};
        const d187::RankSpan sp = d187::rank_span(c.rank, kExperts, kRanks);
        if (c.d5->first_owned() != sp.lo ||
            c.d5->owned_count() != sp.hi - sp.lo ||
            c.d5->total_experts() != kExperts)
            return {d204::JErr::Partition, 3u};
        if (c.d5->record_bytes() != kD5Rec)
            return {d204::JErr::Shape, 4u};
        M_ = c.M;
        d5_ = c.d5;
        rank_ = c.rank;
        block_id_ = c.block_id;
        capacity_ = c.d5->capacity();
        return {};
    }

    u32 rank() const { return rank_; }
    u32 capacity() const { return capacity_; }
    d207::Loader& loader() { return *d5_; }
    const d207::Loader& loader() const { return *d5_; }
    u64 reloads() const { return reloads_; }

    d204::JStatus bind_window(const d187::WindowPlan& w, u32 block_id,
                              d207::Reader& rd, D5Binding& out,
                              D5LoadStats* ls = nullptr) {
        out = D5Binding{};
        if (!M_ || !d5_) return {d204::JErr::BadArg, 1u};
        if (block_id != block_id_) return {d204::JErr::BadArg, 2u};
        if (w.top_k == 0 || w.M == 0 || w.slots != w.M * w.top_k)
            return {d204::JErr::Shape, 5u};
        if (w.slot_z.size() != w.slots || w.slot_rank.size() != w.slots ||
            w.rec.size() != w.slots)
            return {d204::JErr::Shape, 6u};

        struct ExpRow { u32 z, expert, local_rec, wslot, gslot; };
        std::vector<ExpRow> exp;
        std::vector<u8> seen(w.slots, 0);
        for (u32 z = 0; z < w.U(); ++z) {
            const d187::ExpertRun& er = w.experts[z];
            if (er.z != z) return {d204::JErr::RouteRec, (z << 8) | 1u};
            if (er.expert >= kExperts) return {d204::JErr::RouteRec, (z << 8) | 2u};
            const u32 r_own = d187::expert_rank(er.expert, kExperts, kRanks);
            const u32 l_rec = d187::local_rec_of(er.expert, kExperts, kRanks);
            if (er.rank != r_own || er.local_rec != l_rec)
                return {d204::JErr::Rank, z};
            if (er.entries.empty() || er.C != er.entries.size())
                return {d204::JErr::RouteRec, (z << 8) | 3u};
            for (const d187::Entry& en : er.entries) {
                if (en.z != z || en.wslot >= w.slots || en.token < w.token0 ||
                    en.token >= w.token0 + w.M || en.k >= w.top_k)
                    return {d204::JErr::RouteRec, (z << 8) | 4u};
                const u32 mloc = en.token - w.token0;
                if (en.wslot != mloc * w.top_k + en.k ||
                    en.gslot != en.token * w.top_k + en.k)
                    return {d204::JErr::RouteRec, (z << 8) | 5u};
                if (!std::isfinite(en.weight))
                    return {d204::JErr::RouteRec, (z << 8) | 6u};
                if (seen[en.wslot]) return {d204::JErr::RouteRec, (z << 8) | 7u};
                seen[en.wslot] = 1;
                if (w.slot_z[en.wslot] != z || w.slot_rank[en.wslot] != r_own ||
                    w.rec[en.wslot] != ((l_rec << 16) | z))
                    return {d204::JErr::RouteRec, (z << 8) | 8u};
                if (r_own == rank_)
                    exp.push_back(ExpRow{z, er.expert, l_rec, en.wslot, en.gslot});
            }
        }
        for (u32 q = 0; q < w.slots; ++q)
            if ((w.slot_z[q] != 0xffffffffu) != (seen[q] != 0))
                return {d204::JErr::RouteRec, (1u << 28) | q};

        const d187::RankPlan& rp = w.ranks[rank_];
        if (rp.rank != rank_) return {d204::JErr::Rank, 10u};
        if (rp.launch_z.size() != exp.size() ||
            rp.launch_rec.size() != exp.size() ||
            rp.launch_wslot.size() != exp.size() ||
            rp.launch_gslot.size() != exp.size() ||
            rp.run_ids.size() > exp.size())
            return {d204::JErr::RowDrift, 11u};
        for (std::size_t s = 0; s < exp.size(); ++s) {
            const ExpRow& e = exp[s];
            if (rp.launch_z[s] != e.z ||
                rp.launch_rec[s] != ((e.local_rec << 16) | e.z) ||
                rp.launch_wslot[s] != e.wslot ||
                rp.launch_gslot[s] != e.gslot)
                return {d204::JErr::RowDrift, u32(s)};
        }
        const u32 rows = u32(exp.size());
        if (rows > capacity_) return {d204::JErr::Capacity, rows};

        out.rank = rank_;
        out.block_id = block_id;
        out.block_ord = 0;
        out.window = w.index;
        out.rows = rows;
        out.st.assign(rows, D5Stamp{});
        for (u32 s = 0; s < rows; ++s) {
            const ExpRow& e = exp[s];
            if (!d5_->owns(e.expert))
                return {d204::JErr::Ownership, (s << 16) | e.expert};
            const d207::Slot* sl = d5_->slot(s);
            if (!sl) return {d204::JErr::Shape, s};
            bool reuse = sl->state == d207::SlotState::Published &&
                         sl->expert == e.expert && sl->digest != 0u;
            if (reuse) {
                const u8* rec = d5_->record(s);
                if (!rec) return {d204::JErr::Shape, (s << 8) | 1u};
                const u64 h = d185::fnv64(rec, kD5Rec);
                if (ls) ls->bind_digest_bytes += kD5Rec;
                if (h != sl->digest) {
                    reuse = false;  // corrupted arena row: reload below
                } else {
                    if (ls) ++ls->reuses;
                }
            }
            if (!reuse) {
                if (sl->state != d207::SlotState::Empty) {
                    const d207::Err ze = d5_->zeroize(s);
                    if (ze != d207::Err::Ok)
                        return {d204::JErr::Planner, (u32(ze) << 16) | s};
                }
                d207::Stats st{};
                std::string err;
                const d207::Err le = d5_->load(*M_, s, e.expert, rd, &st, &err);
                if (le != d207::Err::Ok) {
                    if (le == d207::Err::Scale)
                        return {d204::JErr::Scale, u32(st.fail_detail)};
                    return {d204::JErr::Planner,
                            (u32(le) << 16) | u32(st.fail_detail & 0xffffu)};
                }
                const d207::Slot* ns = d5_->slot(s);
                const u8* rec = d5_->record(s);
                if (!ns || !rec || ns->state != d207::SlotState::Published ||
                    ns->expert != e.expert || ns->digest == 0u)
                    return {d204::JErr::DigestMismatch, s};
                if (d185::fnv64(rec, kD5Rec) != ns->digest)
                    return {d204::JErr::ArenaMismatch, s};
                if (ls) {
                    ++ls->loads;
                    ls->tile_bytes_read += st.span_bytes_read;
                    ls->record_bytes_written += st.record_bytes_written;
                    ls->inverse_read += st.inverse_record_read;
                    ls->scratch_scrub += st.scratch_scrub_bytes;
                    ls->bind_digest_bytes += kD5Rec;
                }
                ++reloads_;
            }
            const d207::Slot* sl2 = d5_->slot(s);
            if (!sl2 || sl2->state != d207::SlotState::Published ||
                sl2->expert != e.expert || sl2->gen == 0u || sl2->digest == 0u)
                return {d204::JErr::DigestMismatch, (s << 8) | 1u};
            D5Stamp& tp = out.st[s];
            tp.s = s; tp.z = e.z; tp.expert = e.expert;
            tp.local_rec = e.local_rec; tp.wslot = e.wslot; tp.gslot = e.gslot;
            tp.gen = sl2->gen; tp.digest = sl2->digest;
            tp.ptr = d5_->record(s);
        }
        u32 uniq = 0;
        for (u32 s = 0; s < rows; ++s)
            if (s == 0 || out.st[s].z != out.st[s - 1].z) ++uniq;
        out.unique_runs = uniq;
        return {};
    }

    d204::JStatus check(const D5Binding& b, const d187::WindowPlan& w,
                        u32 phase, const float* asc_rows, bool deep,
                        D5CheckStats* stats = nullptr) const {
        if (!M_ || !d5_ || b.rank != rank_) return {d204::JErr::BadArg, 1u};
        const d187::RankSpan sp = d187::rank_span(rank_, kExperts, kRanks);
        if (d5_->first_owned() != sp.lo ||
            d5_->owned_count() != sp.hi - sp.lo ||
            d5_->total_experts() != kExperts ||
            M_->census.ranks != kRanks || M_->spec.n_experts != kExperts)
            return {d204::JErr::Partition, 2u};
        if (b.block_id != block_id_) return {d204::JErr::BadArg, 3u};
        if (w.index != b.window && b.rows != 0)
            return {d204::JErr::RowDrift, 4u};
        const d187::RankPlan& rp = w.ranks[rank_];
        if (rp.rank != rank_ || rp.launch_z.size() != b.rows ||
            rp.launch_rec.size() != b.rows ||
            rp.launch_wslot.size() != b.rows ||
            rp.launch_gslot.size() != b.rows)
            return {d204::JErr::RowDrift, 5u};
        D5CheckStats local{};
        for (u32 s = 0; s < b.rows; ++s) {
            const D5Stamp& tp = b.st[s];
            if (tp.s != s) return {d204::JErr::RowDrift, s};
            local.meta_fields += 1;
            if (rp.launch_z[s] != tp.z ||
                rp.launch_rec[s] != ((tp.local_rec << 16) | tp.z) ||
                rp.launch_wslot[s] != tp.wslot ||
                rp.launch_gslot[s] != tp.gslot)
                return {d204::JErr::RowDrift, (1u << 24) | s};
            local.meta_fields += 4;
            if (tp.expert >= kExperts ||
                d187::expert_rank(tp.expert, kExperts, kRanks) != rank_ ||
                d187::local_rec_of(tp.expert, kExperts, kRanks) != tp.local_rec)
                return {d204::JErr::Rank, (1u << 24) | s};
            local.meta_fields += 3;
            const d207::Slot* sl = d5_->slot(s);
            if (!sl) return {d204::JErr::Shape, (1u << 24) | s};
            local.meta_fields += 1;
            if (sl->state != d207::SlotState::Published)
                return {d204::JErr::Unpublished, (1u << 24) | s};
            local.meta_fields += 1;
            if (sl->expert != tp.expert)
                return {d204::JErr::DigestMismatch, (1u << 24) | s};
            local.meta_fields += 1;
            if (sl->gen != tp.gen)
                return {d204::JErr::StalePublication, (1u << 24) | s};
            local.meta_fields += 1;
            if (sl->digest != tp.digest)
                return {d204::JErr::DigestMismatch, (1u << 24) | s};
            local.meta_fields += 1;
            const u8* rec = d5_->record(s);
            if (!rec) return {d204::JErr::Shape, (1u << 24) | 0x100u | s};
            local.meta_fields += 1;
            if (rec != tp.ptr)
                return {d204::JErr::PointerDrift, (1u << 24) | s};
            if (deep) {
                if (d185::fnv64(rec, kD5Rec) != tp.digest)
                    return {d204::JErr::ArenaMismatch, (1u << 24) | s};
                local.digest_rows += 1;
                local.digest_bytes += kD5Rec;
            }
            if (asc_rows && phase == 0u) {
                const float* ar = asc_rows + std::size_t(s) * kG;
                for (u32 g = 0; g < kG; ++g) {
                    u32 ab = 0;
                    std::memcpy(&ab, ar + g, 4u);
                    if (ab == 0u || ab >= 0x7f800000u ||
                        ((ab & 0x7fffffu) != 0u && (ab & (ab - 1u)) != 0u))
                        return {d204::JErr::Scale, (s << 8) | g};
                }
                local.asc_words += kG;
                local.asc_bytes += kG * 4u;
            }
            local.rows += 1;
            local.meta_bytes += 48u;
        }
        if (stats) {
            stats->rows += local.rows;
            stats->meta_fields += local.meta_fields;
            stats->meta_bytes += local.meta_bytes;
            stats->asc_words += local.asc_words;
            stats->asc_bytes += local.asc_bytes;
            stats->digest_rows += local.digest_rows;
            stats->digest_bytes += local.digest_bytes;
        }
        return {};
    }

    static void gather_rows(const D5Binding& b, const float* y_rows,
                            float* y_gslot) {
        for (u32 s = 0; s < b.rows; ++s) {
            const u32 g = b.st[s].gslot;
            std::memcpy(y_gslot + std::size_t(g) * kN,
                        y_rows + std::size_t(s) * kN, kN * 4u);
        }
    }

private:
    const hml5::Loader* M_ = nullptr;
    d207::Loader* d5_ = nullptr;
    u32 rank_ = 0, block_id_ = 0, capacity_ = 0;
    u64 reloads_ = 0;
};

}  // namespace d243
