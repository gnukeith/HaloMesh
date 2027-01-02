#pragma once
// D204: minimal join from D187 route rows (<- D185 published table) to a
// D182 Fast8 planner slot layout, with a pre/post publication gate.
// Uses the actual headers: d185_bridge.hpp, d187_router.hpp, w2_planner.hpp.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "d185_bridge.hpp"
#include "d187_router.hpp"
#include "w2_planner.hpp"

namespace d204 {

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

inline constexpr u32 kRec = hm_w2p::kHmnlRecBytes;       // 5,849,216
inline constexpr u32 kHdr = hm_w2p::kHmnlHeaderBytes;    // 128
inline constexpr u32 kN = hm_w2p::kN;                    // 1536
inline constexpr u32 kG = hm_w2p::kG;                    // 224
inline constexpr u32 kK = hm_w2p::kK;                    // 7168
inline constexpr u32 kRanks = d187::kRanks;              // 3
inline constexpr u32 kExperts = d187::kExperts;          // 512
inline constexpr u64 kHotTblHdrBytes = 128u;
inline constexpr u64 kHotArenaDigestBytes = 8u;
inline constexpr u64 kHotJoinPreBytes = kHotTblHdrBytes + kHotArenaDigestBytes;   // 136
inline constexpr u64 kHotJoinPostBytes = kHotTblHdrBytes + kHotArenaDigestBytes;  // 136
inline constexpr u64 kD182BeginBytes = kHdr + u64(kG) * 4u;                       // 1024
inline constexpr u64 kHotBytesPerRow = kHotJoinPreBytes + kHotJoinPostBytes +
                                       kD182BeginBytes;                           // 1296
inline constexpr u64 kFullScanBytes = u64(kRec);                                  // 5849216

enum class JErr : u32 {
    Ok = 0,
    BadArg,
    Partition,
    Shape,
    Rank,
    Ownership,
    Unpublished,
    StalePublication,
    PointerDrift,
    Header,
    DigestMismatch,
    ArenaMismatch,
    RowDrift,
    RouteRec,
    SealMismatch,
    Scale,
    Capacity,
    Planner,
};

inline const char* jerr_name(JErr e) {
    switch (e) {
        case JErr::Ok: return "ok";
        case JErr::BadArg: return "bad_arg";
        case JErr::Partition: return "partition";
        case JErr::Shape: return "shape";
        case JErr::Rank: return "rank";
        case JErr::Ownership: return "ownership";
        case JErr::Unpublished: return "unpublished";
        case JErr::StalePublication: return "stale_publication";
        case JErr::PointerDrift: return "pointer_drift";
        case JErr::Header: return "header";
        case JErr::DigestMismatch: return "digest_mismatch";
        case JErr::ArenaMismatch: return "arena_mismatch";
        case JErr::RowDrift: return "row_drift";
        case JErr::RouteRec: return "route_rec";
        case JErr::SealMismatch: return "seal_mismatch";
        case JErr::Scale: return "scale";
        case JErr::Capacity: return "capacity";
        case JErr::Planner: return "planner";
    }
    return "?";
}

struct JStatus {
    JErr e = JErr::Ok;
    u32 detail = 0;
    bool ok() const noexcept { return e == JErr::Ok; }
};

struct Hdr {
    u32 rank = 0, N = 0, G = 0, Klive = 0;
    u64 body = 0, ss = 0, cs = 0, stride = 0, digest = 0;
};

// 128B header parse only (never touches body); mirrors hm_w2p::hmnl_header_ok
// fields and returns the sealed body-FNV64/digest field.
inline bool parse_hdr128(const u8* rec, Hdr& h, u32* why = nullptr) noexcept {
    auto bad = [&](u32 d) noexcept { if (why) *why = d; return false; };
    if (!rec) return bad(1u);
    if (!(rec[0] == 'H' && rec[1] == 'M' && rec[2] == 'N' && rec[3] == 'L')) return bad(2u);
    if (d185::get16(rec, 4) != d185::kVersion || d185::get16(rec, 6) != d185::kHdrBytes ||
        d185::get16(rec, 8) != d185::kAlignBytes || d185::get16(rec, 10) != 0u)
        return bad(3u);
    h.rank = d185::get16(rec, 12);
    if (d185::get16(rec, 14) != 0u) return bad(4u);
    h.N = d185::get32(rec, 16); h.G = d185::get32(rec, 20); h.Klive = d185::get32(rec, 24);
    if (d185::get32(rec, 28) != 0u) return bad(5u);
    h.body = d185::get64(rec, 32); h.ss = d185::get64(rec, 40);
    h.cs = d185::get64(rec, 48); h.stride = d185::get64(rec, 56);
    h.digest = d185::get64(rec, 64);
    for (std::size_t i = 72; i < 120; ++i)
        if (rec[i] != 0) return bad(6u);
    if (d185::get32(rec, 124) != 0u) return bad(7u);
    if (d185::crc32_hdr(rec, 120) != d185::get32(rec, 120)) return bad(8u);
    if (h.N != kN || h.G != kG || h.Klive != kK ||
        h.body != hm_w2p::kBodyBytes || h.ss != hm_w2p::kScaleStride ||
        h.cs != hm_w2p::kColStride || h.stride != hm_w2p::kBlockStride)
        return bad(9u);
    return true;
}

inline bool full_scan(const u8* rec, Hdr* out_h = nullptr) noexcept {
    Hdr h{};
    if (!parse_hdr128(rec, h)) return false;
    if (out_h) *out_h = h;
    return d185::fnv64(rec + kHdr, hm_w2p::kBodyBytes) == h.digest;
}

inline bool table_partition_ok(const d185::Table& t) noexcept {
    if (t.ranks != kRanks || t.experts != kExperts) return false;
    for (u32 r = 0; r < kRanks; ++r) {
        const d187::RankSpan sp = d187::rank_span(r, kExperts, kRanks);
        if (t.start[r] != sp.lo || t.count[r] != sp.hi - sp.lo) return false;
    }
    return t.start[0] == 0 && t.count[0] == 171u && t.count[1] == 171u &&
           t.count[2] == 170u;
}

// Per-launch-row stamp (expected expert + publication identity).
struct RowStamp {
    u32 s = 0, z = 0, expert = 0, local_rec = 0, wslot = 0, gslot = 0;
    u64 gen = 0, digest = 0;
    const u8* table_ptr = nullptr;
};

struct WindowBinding {
    u32 rank = 0, block_id = 0, block_ord = 0, window = 0;
    u32 rows = 0, unique_runs = 0;
    std::vector<RowStamp> st;
};

struct CheckStats {
    u64 rows = 0;
    u64 tbl_hdr_bytes = 0, arena_digest_bytes = 0;
    u64 meta_bytes = 0;   // O(1) slot/meta/row-stamp field compares per row
    void clear() { *this = CheckStats{}; }
};

struct StepBufs {
    u32 rows = 0;
    std::vector<u32> masks;  // rows*G
    std::vector<float> act;  // rows*K
    std::vector<float> asc;  // rows*G
    std::vector<float> y;    // rows*N
    u32 err = 0;

    hm_w2p::Batch batch() {
        hm_w2p::Batch b{};
        b.slots = rows;
        b.masks = masks.data();
        b.act = act.data();
        b.asc = asc.data();
        b.y = y.data();
        b.err = &err;
        b.dense_threshold = 0;
        return b;
    }
};

struct DrainResult {
    hm_w2p::Outcome oc{};
    JStatus post{};
    bool gate = false;
};

class Join {
public:
    struct Cfg {
        const hml5::Loader* loader = nullptr;
        d185::Table* table = nullptr;
        hm_w2p::LayerKey key{};
        u32 rank = 0, capacity = 0;
        u8* arena = nullptr;
        u64 arena_bytes = 0;
        hm_w2p::Kernel kernel = hm_w2p::Kernel::Fast8;
    };

    Join() = default;
    Join(const Join&) = delete;
    Join& operator=(const Join&) = delete;

    JStatus open(const Cfg& c) {
        if (!c.loader || !c.table || c.rank >= kRanks || c.capacity == 0 ||
            !c.arena || !table_partition_ok(*c.table))
            return {JErr::Partition, 1u};
        if (c.kernel != hm_w2p::Kernel::Fast8 && c.kernel != hm_w2p::Kernel::Dense)
            return {JErr::BadArg, 2u};
        loader_ = c.loader; table_ = c.table; rank_ = c.rank; key_ = c.key;
        kernel_ = c.kernel;
        hm_w2p::Config pc{};
        pc.rank = c.rank; pc.capacity = c.capacity; pc.layout = hm_w2p::Layout::Hmnl;
        pc.arena = c.arena; pc.arena_bytes = c.arena_bytes;
        const hm_w2p::Status os = planner_.open(pc);
        if (!os.ok()) return {JErr::Planner, (u32(os.code) << 16) | os.detail};
        const hm_w2p::Status bs = planner_.bind(*c.loader, c.key);
        if (!bs.ok()) return {JErr::Planner, (u32(bs.code) << 16) | bs.detail};
        const d187::RankSpan sp = d187::rank_span(c.rank, kExperts, kRanks);
        if (planner_.first_owned() != sp.lo || planner_.owned_count() != sp.hi - sp.lo)
            return {JErr::Partition, 2u};
        capacity_ = c.capacity;
        return {};
    }

    hm_w2p::Planner& planner() noexcept { return planner_; }
    const hm_w2p::Planner& planner() const noexcept { return planner_; }
    u32 rank() const noexcept { return rank_; }
    u32 capacity() const noexcept { return capacity_; }
    u64 seals() const noexcept { return seals_; }
    void clear_seals() noexcept { seals_ = 0; }

    // Bind a window's rank plan: validate row map, resolve D185 slots, seal
    // missing/different planner slots via D182 load, verify byte-equality.
    JStatus bind_window(const d187::WindowPlan& w, u32 block_id,
                        WindowBinding& out) {
        out = WindowBinding{};
        if (!table_ || !loader_) return {JErr::BadArg, 1u};
        if (!table_partition_ok(*table_)) return {JErr::Partition, 3u};
        const int bio = table_->block_ord(block_id);
        if (bio < 0) return {JErr::BadArg, 4u};
        if (w.top_k == 0 || w.M == 0 || w.slots != w.M * w.top_k)
            return {JErr::Shape, 5u};
        if (w.slot_z.size() != w.slots || w.slot_rank.size() != w.slots ||
            w.rec.size() != w.slots)
            return {JErr::Shape, 6u};

        struct ExpRow { u32 z, expert, local_rec, wslot, gslot; };
        std::vector<ExpRow> exp;
        std::vector<u8> seen(w.slots, 0);
        for (u32 z = 0; z < w.U(); ++z) {
            const d187::ExpertRun& er = w.experts[z];
            if (er.z != z) return {JErr::RouteRec, (z << 8) | 1u};
            if (er.expert >= kExperts) return {JErr::RouteRec, (z << 8) | 2u};
            const u32 r_own = d187::expert_rank(er.expert, kExperts, kRanks);
            const u32 l_rec = d187::local_rec_of(er.expert, kExperts, kRanks);
            if (er.rank != r_own || er.local_rec != l_rec) return {JErr::Rank, z};
            if (er.entries.empty() || er.C != er.entries.size())
                return {JErr::RouteRec, (z << 8) | 3u};
            for (const d187::Entry& en : er.entries) {
                if (en.z != z || en.wslot >= w.slots || en.token < w.token0 ||
                    en.token >= w.token0 + w.M || en.k >= w.top_k)
                    return {JErr::RouteRec, (z << 8) | 4u};
                const u32 mloc = en.token - w.token0;
                if (en.wslot != mloc * w.top_k + en.k ||
                    en.gslot != en.token * w.top_k + en.k)
                    return {JErr::RouteRec, (z << 8) | 5u};
                if (!std::isfinite(en.weight)) return {JErr::RouteRec, (z << 8) | 6u};
                if (seen[en.wslot]) return {JErr::RouteRec, (z << 8) | 7u};
                seen[en.wslot] = 1;
                if (w.slot_z[en.wslot] != z || w.slot_rank[en.wslot] != r_own ||
                    w.rec[en.wslot] != ((l_rec << 16) | z))
                    return {JErr::RouteRec, (z << 8) | 8u};
                if (r_own == rank_)
                    exp.push_back(ExpRow{z, er.expert, l_rec, en.wslot, en.gslot});
            }
        }
        for (u32 q = 0; q < w.slots; ++q) {
            if ((w.slot_z[q] != 0xffffffffu) != (seen[q] != 0))
                return {JErr::RouteRec, (1u << 28) | q};
        }

        const d187::RankPlan& rp = w.ranks[rank_];
        if (rp.rank != rank_) return {JErr::Rank, 10u};
        if (rp.launch_z.size() != exp.size() ||
            rp.launch_rec.size() != exp.size() ||
            rp.launch_wslot.size() != exp.size() ||
            rp.launch_gslot.size() != exp.size() ||
            rp.run_ids.size() > exp.size())
            return {JErr::RowDrift, 11u};
        for (std::size_t s = 0; s < exp.size(); ++s) {
            const ExpRow& e = exp[s];
            if (rp.launch_z[s] != e.z ||
                rp.launch_rec[s] != ((e.local_rec << 16) | e.z) ||
                rp.launch_wslot[s] != e.wslot || rp.launch_gslot[s] != e.gslot)
                return {JErr::RowDrift, u32(s)};
        }
        const u32 rows = u32(exp.size());
        if (rows > capacity_) return {JErr::Capacity, rows};

        out.rank = rank_; out.block_id = block_id; out.block_ord = u32(bio);
        out.window = w.index; out.rows = rows;
        out.st.assign(rows, RowStamp{});
        if (rows == 0) return {};

        for (u32 s = 0; s < rows; ++s) {
            const ExpRow& e = exp[s];
            if (e.expert != table_->start[rank_] + e.local_rec)
                return {JErr::Ownership, (s << 16) | e.expert};
            const d185::Slot* sl = table_->slot(rank_, u32(bio), e.expert);
            if (!sl) return {JErr::Shape, s};
            if (!sl->published || sl->gen == 0) return {JErr::Unpublished, s};
            if (!sl->rec.p || sl->rec.n != kRec) return {JErr::Shape, s};
            Hdr th{};
            u32 why = 0;
            if (!parse_hdr128(sl->rec.p, th, &why)) return {JErr::Header, (s << 8) | why};
            if (th.rank != rank_) return {JErr::Rank, (s << 8) | th.rank};

            bool need_load = true;
            if (planner_.slot_state(s) == hm_w2p::SlotState::Ready &&
                planner_.slot_expert(s) == e.expert) {
                const u8* arec = planner_.record(s);
                Hdr ah{};
                if (arec && parse_hdr128(arec, ah) && ah.rank == rank_ &&
                    ah.digest == th.digest)
                    need_load = false;
            }
            if (need_load) {
                if (planner_.slot_state(s) != hm_w2p::SlotState::Empty) {
                    const hm_w2p::Status zs = planner_.zeroize(s);
                    if (!zs.ok()) return {JErr::Planner, (u32(zs.code) << 16) | zs.detail};
                }
                const hm_w2p::Status ls = planner_.load(s, e.expert, *loader_);
                if (!ls.ok()) {
                    if (ls.code == hm_w2p::Code::Scale)
                        return {JErr::Scale, ls.detail};
                    return {JErr::Planner, (u32(ls.code) << 16) | ls.detail};
                }
                ++seals_;
                const u8* arec = planner_.record(s);
                Hdr ah{};
                u32 awhy = 0;
                if (!arec || !parse_hdr128(arec, ah, &awhy) || ah.rank != rank_ ||
                    ah.digest != th.digest)
                    return {JErr::SealMismatch, (s << 8) | awhy};
                if (std::memcmp(arec, sl->rec.p, kRec) != 0)
                    return {JErr::SealMismatch, (s << 16) | 0x80u};
            }
            RowStamp& st = out.st[s];
            st.s = s; st.z = e.z; st.expert = e.expert; st.local_rec = e.local_rec;
            st.wslot = e.wslot; st.gslot = e.gslot;
            st.gen = sl->gen; st.digest = th.digest; st.table_ptr = sl->rec.p;
        }
        // distinct z count in this rank's rows
        u32 uniq = 0;
        for (u32 s = 0; s < rows; ++s)
            if (s == 0 || out.st[s].z != out.st[s - 1].z) ++uniq;
        out.unique_runs = uniq;
        return {};
    }

    // Hot pre/post check: O(rows), header+field only, no record body.
    JStatus check(const WindowBinding& b, const d187::WindowPlan& w,
                  u32 phase, CheckStats* stats = nullptr) const {
        if (!table_ || b.rank != rank_) return {JErr::BadArg, 1u};
        if (!table_partition_ok(*table_)) return {JErr::Partition, 2u};
        if (b.block_ord >= table_->block_ids.size() ||
            table_->block_ids[b.block_ord] != b.block_id)
            return {JErr::BadArg, 3u};
        if (w.index != b.window && b.rows != 0) return {JErr::RowDrift, 4u};
        const d187::RankPlan& rp = w.ranks[rank_];
        if (rp.rank != rank_ || rp.launch_z.size() != b.rows ||
            rp.launch_rec.size() != b.rows || rp.launch_wslot.size() != b.rows ||
            rp.launch_gslot.size() != b.rows)
            return {JErr::RowDrift, 5u};
        CheckStats local{};
        for (u32 s = 0; s < b.rows; ++s) {
            const RowStamp& st = b.st[s];
            if (st.s != s) return {JErr::RowDrift, s};
            if (rp.launch_z[s] != st.z ||
                rp.launch_rec[s] != ((st.local_rec << 16) | st.z) ||
                rp.launch_wslot[s] != st.wslot ||
                rp.launch_gslot[s] != st.gslot)
                return {JErr::RowDrift, (1u << 24) | s};
            if (st.expert >= kExperts ||
                d187::expert_rank(st.expert, kExperts, kRanks) != rank_ ||
                d187::local_rec_of(st.expert, kExperts, kRanks) != st.local_rec)
                return {JErr::Rank, (1u << 24) | s};
            const d185::Slot* sl = table_->slot(rank_, b.block_ord, st.expert);
            if (!sl) return {JErr::Shape, (1u << 24) | s};
            if (!sl->published) return {JErr::Unpublished, (1u << 24) | s};
            if (!sl->rec.p || sl->rec.n != kRec)
                return {JErr::Shape, (1u << 24) | s};
            if (sl->gen != st.gen) return {JErr::StalePublication, (1u << 24) | s};
            Hdr th{};
            u32 why = 0;
            if (!parse_hdr128(sl->rec.p, th, &why))
                return {JErr::Header, (1u << 24) | (s << 8) | why};
            if (th.rank != rank_) return {JErr::Rank, (1u << 16) | s};
            if (th.digest != st.digest) return {JErr::DigestMismatch, (1u << 24) | s};
            if (sl->rec.p != st.table_ptr) return {JErr::PointerDrift, (1u << 24) | s};

            if (planner_.slot_state(s) != hm_w2p::SlotState::Ready ||
                planner_.slot_expert(s) != st.expert)
                return {JErr::Planner, (1u << 24) | s};
            const u8* arec = planner_.record(s);
            if (!arec) return {JErr::Planner, (1u << 24) | 0x100u | s};
            if (d185::get64(arec, 64) != st.digest)
                return {JErr::ArenaMismatch, (1u << 24) | s};
            ++local.rows;
            local.tbl_hdr_bytes += kHotTblHdrBytes;
            local.arena_digest_bytes += kHotArenaDigestBytes;
            local.meta_bytes += 48u;
        }
        (void)phase;
        if (stats) {
            stats->rows += local.rows;
            stats->tbl_hdr_bytes += local.tbl_hdr_bytes;
            stats->arena_digest_bytes += local.arena_digest_bytes;
            stats->meta_bytes += local.meta_bytes;
        }
        return {};
    }

    // Build masks (run union mask per row; caller ran build_union_masks),
    // act (by wslot), asc=1, y sentinel.
    JStatus fill_batch(const WindowBinding& b, const d187::WindowPlan& w,
                       const float* act_by_wslot, StepBufs& bufs) const {
        if (b.rows == 0 || w.union_mask.size() != std::size_t(w.U()) * kG)
            return {JErr::Shape, 1u};
        if (b.rows > capacity_) return {JErr::Capacity, b.rows};
        bufs.rows = b.rows;
        bufs.masks.resize(std::size_t(b.rows) * kG);
        bufs.act.resize(std::size_t(b.rows) * kK);
        bufs.asc.resize(std::size_t(b.rows) * kG);
        bufs.y.resize(std::size_t(b.rows) * kN);
        bufs.err = 0;
        const u32 one = 0x3f800000u;
        for (u32 s = 0; s < b.rows; ++s) {
            const RowStamp& st = b.st[s];
            if (st.z >= w.U()) return {JErr::RouteRec, (1u << 24) | s};
            std::memcpy(bufs.masks.data() + std::size_t(s) * kG,
                        w.union_mask.data() + std::size_t(st.z) * kG,
                        std::size_t(kG) * 4u);
            if (act_by_wslot)
                std::memcpy(bufs.act.data() + std::size_t(s) * kK,
                            act_by_wslot + std::size_t(st.wslot) * kK,
                            std::size_t(kK) * 4u);
            else
                std::fill(bufs.act.begin() + std::ptrdiff_t(s) * kK,
                          bufs.act.begin() + std::ptrdiff_t(s + 1) * kK, 1.0f);
            for (u32 g = 0; g < kG; ++g)
                std::memcpy(bufs.asc.data() + std::size_t(s) * kG + g, &one, 4u);
            const u32 nan = 0x7fc00001u;
            for (u32 n = 0; n < kN; ++n)
                std::memcpy(bufs.y.data() + std::size_t(s) * kN + n, &nan, 4u);
        }
        return {};
    }

    // Hot precheck -> D182 begin. No launch if check/begin fails.
    JStatus begin_step(const WindowBinding& b, const d187::WindowPlan& w,
                       StepBufs& bufs, hm_w2p::Launch& L,
                       CheckStats* pre = nullptr) {
        const JStatus cs = check(b, w, 0u, pre);
        if (!cs.ok()) return cs;
        if (bufs.rows != b.rows) return {JErr::Shape, 2u};
        const hm_w2p::Status bs = planner_.begin(kernel_, bufs.batch(), L);
        if (!bs.ok()) {
            if (bs.code == hm_w2p::Code::Ownership) return {JErr::Ownership, bs.detail};
            if (bs.code == hm_w2p::Code::CorruptHeader) return {JErr::Header, bs.detail};
            if (bs.code == hm_w2p::Code::Scale) return {JErr::Scale, bs.detail};
            if (bs.code == hm_w2p::Code::Slot) return {JErr::Planner, 0x5100u | bs.detail};
            return {JErr::Planner, (u32(bs.code) << 16) | bs.detail};
        }
        return {};
    }

    // Exact d187/e224 CPU replay into L.y/L.err (all rows, Fast8 masks).
    u32 sim_rows(const hm_w2p::Launch& L, const d187::W2Geom& gm) const {
        u32 bad = 0;
        for (u32 s = 0; s < L.batch_slots; ++s) {
            const u8* rec = L.lay + std::size_t(s) * kRec;
            const u32* m = L.has_masks ? L.masks + std::size_t(s) * kG : nullptr;
            std::vector<u32> ones;
            if (!m) { ones.assign(kG, 0xffffffffu); m = ones.data(); }
            const u32 r = d187::w2_record_slot(
                rec, gm, kG, L.act + std::size_t(s) * kK, m,
                L.y + std::size_t(s) * kN);
            bad |= r;
        }
        if (L.err) *L.err = bad;
        return bad;
    }

    // Cheap kernel stand-in for timing: writes y rows (6 KB/row) from header.
    static u32 stub_rows(const hm_w2p::Launch& L, u32* err_out = nullptr) {
        for (u32 s = 0; s < L.batch_slots; ++s) {
            const u8* rec = L.lay + std::size_t(s) * kRec;
            const u64 dg = d185::get64(rec, 64);
            const float v = float((dg >> 40) & 0xffffu) * 1e-3f;
            float* y = L.y + std::size_t(s) * kN;
            for (u32 n = 0; n < kN; ++n) y[n] = v;
        }
        if (L.err) *L.err = 0;
        if (err_out) *err_out = 0;
        return 0;
    }

    DrainResult drain_step(u32 epoch, u32 stream_err, const WindowBinding& b,
                           const d187::WindowPlan& w, CheckStats* post = nullptr) {
        DrainResult d{};
        d.oc = planner_.complete(epoch, stream_err);
        if (d.oc.status.ok() && d.oc.y_ready)
            d.post = check(b, w, 1u, post);
        d.gate = d.oc.status.ok() && d.oc.y_ready && d.post.ok();
        return d;
    }

    hm_w2p::Status cancel(u32 epoch) { return planner_.cancel(epoch); }

    static void gather_rows(const WindowBinding& b, const float* y_rows,
                            float* y_global) {
        for (u32 s = 0; s < b.rows; ++s) {
            const RowStamp& st = b.st[s];
            std::memcpy(y_global + std::size_t(st.gslot) * kN,
                        y_rows + std::size_t(s) * kN, std::size_t(kN) * 4u);
        }
    }

private:
    const hml5::Loader* loader_ = nullptr;
    d185::Table* table_ = nullptr;
    hm_w2p::LayerKey key_{};
    u32 rank_ = 0, capacity_ = 0;
    hm_w2p::Kernel kernel_ = hm_w2p::Kernel::Fast8;
    hm_w2p::Planner planner_;
    u64 seals_ = 0;
};

}  // namespace d204
