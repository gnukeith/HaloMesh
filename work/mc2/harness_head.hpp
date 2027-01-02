// mc2 harness: four source-bound dist-index arms on an emulated 3-rank device.
// Native CPU only. Counts bytes, calls, syncs and ordering hazards; proves
// byte-exact final device content against an independent oracle. Elapsed time in
// this harness is NOT speed evidence: the "device" is memcpy on one core.
#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace hx {

constexpr uint32_t kPadV = UINT32_MAX;
constexpr uint32_t kStaleMarker = 0xA5A5A5A5u;
constexpr uint32_t kTokStale = 0xDEADBEEFu;
constexpr uint32_t kPoisonWord = 0xDEADBEEFu;
constexpr uint32_t kTopTokensV = 512u, kTopBlocksV = 2048u;
constexpr size_t kGatherBytesV = size_t(4096u) * 1280u * 2u;
constexpr size_t kPeerSlotWordsV = 872960u;                 // max(1703*512, 341*2560)
constexpr size_t kHostScratchWordsV = 2u * kPeerSlotWordsV; // dist_idx::kHostScratchWords
constexpr int kStatusProtocolV = 4;

enum { INJ_NONE = 0, INJ_BAD_TOKEN, INJ_BAD_BLOCK, INJ_SCATTER_MISS, INJ_STAGING_MISS,
       INJ_LOST_FENCE, INJ_RANK_DISAGREE, INJ_DEVICE_ERROR, INJ_BAD_PAGE, INJ_UNWRITTEN_ROW };

struct Scenario {
    std::string name;
    unsigned layer = 20, base = 0, row = 0, count = 1024, n = 8192, stride = 0, cap = 0, slot = 0;
    bool candidates = true, is_prefill = true, use_batch = false, yoco_enabled = false;
    bool dist_index = true;
    uint32_t pos0 = 1000;
    unsigned n_groups = 400000;
    unsigned prompt_tokens = 8192;
    unsigned p0 = 0, prefix = 0;
    uint32_t late_flags = 1;
    bool emit_last = false;
    unsigned page_count = 8192;
    unsigned rows_total = 0;
    int poison = 0;
    int inject = INJ_NONE;
    int inject_rank = 1, inject_row = 0;
    std::array<uint32_t, 7> cuts{};
    int exp_status[4] = {0, 0, 0, 0};   // 0 ok, 1 must fail, 2 not taken
    int exp_oracle[4] = {1, 1, 1, 1};   // 1 must be clean
    int exp_hazard[4] = {1, 1, 1, 1};   // 1 must be zero
    std::string parity;                 // "0=2;1=3" arm-index pairs that must match
    std::string note;
};

struct Account {
    uint64_t d2h_bytes = 0, h2d_bytes = 0, d2d_dev_bytes = 0, d2d_mapped_bytes = 0;
    uint64_t calls_d2h = 0, calls_h2d = 0, calls_d2d = 0;
    uint64_t syncs = 0, sync_noop = 0;
    uint64_t gather_dev_bytes = 0;
    uint64_t host_frame_bytes = 0;   // bytes the arm's own code wrote into the frame
    uint64_t hazards = 0;   // pending copy whose source a host write mutated
    uint64_t rbw = 0;       // host read of a region a pending op still has to write
    uint64_t compute_ops = 0;
    uint64_t kind_mismatch = 0;
    uint64_t wire_posted = 0, wire_received = 0;
};

enum Mem { MEM_HOST = 0, MEM_DEVICE = 1, MEM_MAPPED = 2 };
struct Range { uint8_t *lo, *hi; Mem kind; const char *name; };

struct Op {
    int kind = 0;                        // 0 copy1d, 1 copy2d, 2 compute
    uint8_t *src = nullptr, *dst = nullptr;
    size_t spitch = 0, dpitch = 0, width = 0, height = 1;
    int declared = 0;
    uint64_t src_hash = 0;
    bool skip_write = false;
    // compute
    unsigned base = 0, row_first = 0, count = 0;
    bool candidates = false;
    uint32_t glo_lo = 0, glo_hi = 0;
    std::array<std::pair<uint8_t *, uint8_t *>, 2> wr{};
    unsigned wr_n = 0;

    // Bounding boxes: exact for the 1D copies the arms use for staging and peer
    // uploads, and a safe over-approximation for the 2D scatter into the frame.
    uint8_t *read_lo() const { return src; }
    uint8_t *read_hi() const { return kind == 0 ? src + width : src + (height - 1) * spitch + width; }
    uint8_t *write_lo() const { return dst; }
    uint8_t *write_hi() const { return kind == 0 ? dst + width : dst + (height - 1) * dpitch + width; }
    bool wrote_into(const Op &reader) const {
        if (kind == 2) {
            for (unsigned i = 0; i < wr_n; ++i)
                if (wr[i].first < reader.read_hi() && reader.read_lo() < wr[i].second) return true;
            return false;
        }
        return write_lo() < reader.read_hi() && reader.read_lo() < write_hi();
    }
};

struct Rank {
    int rank = 0;
    std::vector<uint8_t> gather, gather_shadow;
    std::vector<uint32_t> scratch, topk, cand;
    std::vector<uint32_t> abs_pos;
    uint32_t device_error = 0;
    std::vector<Range> ranges;
    std::vector<Op> queue, executed;
    Account acct;
    const Scenario *sc = nullptr;
    unsigned cr = 1;
    bool late_dead = false, expect_skip = false;
    uint32_t owned_glo_lo = 0, owned_glo_hi = 0;
    bool owned_set = false;
};
// The rank whose frame the current thread is filling. The arm writes the frame
// from the host only through the two wrapped dist_idx functions, which have no
// engine handle, so they find the rank here.
inline thread_local Rank *tls_rank = nullptr;

struct Outcome {
    int status = 0;
    bool taken = false, fabric_fatal = false;
    uint64_t rounds = 0, wire_posted = 0, wire_received = 0;
    uint64_t d2h = 0, h2d = 0, d2d_dev = 0, d2d_mapped = 0;
    uint64_t calls_d2h = 0, calls_h2d = 0, calls_d2d = 0;
    uint64_t syncs = 0, hazards = 0, rbw = 0, host_frame = 0, gather_dev = 0;
    uint64_t frame_shadow = 0;
    int instrument_bad = 0;
    uint64_t compute_ops = 0, kind_mismatch = 0;
    uint64_t tok_bad = 0, blk_bad = 0, stale_ok = 0, stale_bad = 0;
};

struct Fabric {
    std::mutex mu;
    std::condition_variable cv;
    int posts[3]{0, 0, 0};
    bool exited[3]{false, false, false};
    size_t off[3][3]{}, len[3][3]{};
    uint8_t *buf[3]{};
    Rank *rank_ptr[3]{};
    int exchanged = -1;
    bool mismatch = false;
    uint64_t rounds = 0;
    uint64_t posted[3]{}, received[3]{};
    void reset() {
        std::lock_guard<std::mutex> lk(mu);
        for (int i = 0; i < 3; ++i) { posts[i] = 0; exited[i] = false; buf[i] = nullptr; rank_ptr[i] = nullptr; posted[i] = received[i] = 0; }
        exchanged = -1; mismatch = false; rounds = 0;
    }
};
inline Fabric &fabric() { static Fabric f; return f; }

inline uint64_t hash_region(const uint8_t *p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}
inline uint64_t hash_op_src(const Op &op) {
    if (op.kind == 0) return hash_region(op.src, op.width);
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < op.height; ++i) {
        uint64_t r = hash_region(op.src + i * op.spitch, op.width);
        h ^= r; h *= 1099511628211ull;
    }
    return h;
}

inline Mem classify(const Rank &rs, const void *p) {
    const auto *b = static_cast<const uint8_t *>(p);
    for (const auto &r : rs.ranges)
        if (b >= r.lo && b < r.hi) return r.kind;
    return MEM_HOST;
}

inline void register_ranges(Rank &rs, uint8_t *gather, uint32_t *scratch, size_t scratch_words,
                            uint32_t *topk, size_t topk_words, uint32_t *cand, size_t cand_words,
                            uint32_t *device_error) {
    rs.ranges.clear();
    rs.ranges.push_back({gather, gather + kGatherBytesV, MEM_MAPPED, "gather"});
    rs.ranges.push_back({reinterpret_cast<uint8_t *>(scratch),
                         reinterpret_cast<uint8_t *>(scratch + scratch_words), MEM_HOST, "scratch"});
    rs.ranges.push_back({reinterpret_cast<uint8_t *>(topk),
                         reinterpret_cast<uint8_t *>(topk + topk_words), MEM_DEVICE, "topk"});
    rs.ranges.push_back({reinterpret_cast<uint8_t *>(cand),
                         reinterpret_cast<uint8_t *>(cand + cand_words), MEM_DEVICE, "cand"});
    rs.ranges.push_back({reinterpret_cast<uint8_t *>(device_error),
                         reinterpret_cast<uint8_t *>(device_error) + 4, MEM_DEVICE, "device_error"});
}

// ---- payload oracle --------------------------------------------------------
inline uint32_t row_len(const Scenario &sc, const Rank &rs, uint32_t glo) {
    return (sc.pos0 + glo + 1u) / rs.cr;
}
inline void fill_row(uint32_t *tok, uint32_t *blk, uint32_t len, uint32_t glo) {
    for (uint32_t i = 0; i < kTopTokensV; ++i) tok[i] = kPadV;
    for (uint32_t i = 0; i < kTopBlocksV; ++i) blk[i] = kPadV;
    if (len <= kTopTokensV) {
        for (uint32_t i = 0; i < len; ++i) tok[i] = i;
    } else {
        const uint32_t m = len / kTopTokensV;
        for (uint32_t i = 0; i < kTopTokensV; ++i) tok[i] = i * m + (glo % m);
    }
    const uint32_t nb = (len + 7u) / 8u;
    if (len) {
        if (nb <= kTopBlocksV) {
            for (uint32_t i = 0; i < nb; ++i) blk[i] = i;
        } else {
            for (uint32_t i = 0; i + 1u < kTopBlocksV; ++i) blk[i] = i;
            blk[kTopBlocksV - 1u] = nb - 1u;
        }
    }
}

// ---- stream ---------------------------------------------------------------
inline int copy1d(Rank *rs, void *dst, const void *src, size_t n, int declared) {
    if (!rs || !dst || !src || !n) return 1;
    Op op;
    op.kind = 0; op.src = (uint8_t *)src; op.dst = (uint8_t *)dst;
    op.width = n; op.height = 1; op.spitch = n; op.dpitch = n; op.declared = declared;
    op.src_hash = hash_op_src(op);
    const Mem sm = classify(*rs, src), dm = classify(*rs, dst);
    if (sm == MEM_DEVICE && dm == MEM_HOST) { rs->acct.d2h_bytes += n; rs->acct.calls_d2h++; }
    else if (sm != MEM_DEVICE && dm == MEM_DEVICE) { rs->acct.h2d_bytes += n; rs->acct.calls_h2d++; }
    else if (sm == MEM_DEVICE && dm == MEM_DEVICE) { rs->acct.d2d_dev_bytes += n; rs->acct.calls_d2d++; }
    else if (sm == MEM_DEVICE && dm == MEM_MAPPED) { rs->acct.d2d_mapped_bytes += n; rs->acct.calls_d2d++;
                                                      rs->acct.gather_dev_bytes += n; }
    if (declared == 3 && dm != MEM_DEVICE) rs->acct.kind_mismatch++;
    if (rs->sc && rs->sc->inject == INJ_STAGING_MISS && sm == MEM_DEVICE && dm == MEM_HOST &&
        rs->rank == rs->sc->inject_rank) op.skip_write = true;
    rs->queue.push_back(op);
    return 0;
}

inline int copy2d(Rank *rs, void *dst, size_t dpitch, const void *src, size_t spitch,
                  size_t width, size_t height, int declared) {
    if (!rs || !dst || !src || !width || !height) return 1;
    Op op;
    op.kind = 1; op.src = (uint8_t *)src; op.dst = (uint8_t *)dst;
    op.width = width; op.height = height; op.spitch = spitch; op.dpitch = dpitch;
    op.declared = declared;
    op.src_hash = hash_op_src(op);
    const Mem sm = classify(*rs, src), dm = classify(*rs, dst);
    const uint64_t bytes = uint64_t(width) * height;
    if (sm == MEM_DEVICE && dm == MEM_MAPPED) { rs->acct.d2d_mapped_bytes += bytes;
        rs->acct.calls_d2d++; rs->acct.gather_dev_bytes += bytes; }
    else if (sm == MEM_DEVICE && dm == MEM_HOST) { rs->acct.d2h_bytes += bytes; rs->acct.calls_d2h++; }
    else if (sm != MEM_DEVICE && dm == MEM_DEVICE) { rs->acct.h2d_bytes += bytes; rs->acct.calls_h2d++; }
    else { rs->acct.d2d_dev_bytes += bytes; rs->acct.calls_d2d++; }
    if (declared == 3 && dm != MEM_DEVICE) rs->acct.kind_mismatch++;
    rs->queue.push_back(op);
    return 0;
}

inline void exec_compute(Rank &rs, const Op &op) {
    const Scenario &sc = *rs.sc;
    for (uint32_t i = 0; i < op.count; ++i) {
        const uint32_t glo = op.base + op.row_first + i;
        if (sc.inject == INJ_UNWRITTEN_ROW && rs.rank == sc.inject_rank &&
            glo == uint32_t(sc.base + sc.row + sc.inject_row)) continue;
        const uint32_t len = row_len(sc, rs, glo);
        uint32_t *tok = rs.topk.data() + size_t(glo) * kTopTokensV;
        uint32_t tokbuf[kTopTokensV], blkbuf[kTopBlocksV];
        fill_row(tokbuf, blkbuf, len, glo);
        std::memcpy(tok, tokbuf, sizeof(tokbuf));
        if (op.candidates) {
            uint32_t *blk = rs.cand.data() + size_t(glo) * kTopBlocksV;
            std::memcpy(blk, blkbuf, sizeof(blkbuf));
            if (sc.inject == INJ_BAD_BLOCK && rs.rank == sc.inject_rank &&
                glo == uint32_t(sc.base + sc.row + sc.inject_row)) blk[0] = 0xFFFFFFFEu;
        }
        if (sc.inject == INJ_BAD_TOKEN && rs.rank == sc.inject_rank &&
            glo == uint32_t(sc.base + sc.row + sc.inject_row)) tok[0] = len + 1u;
    }
}

inline void exec_op(Rank &rs, Op &op) {
    if (op.kind == 2) { exec_compute(rs, op); rs.executed.push_back(op); return; }
    const uint64_t now = hash_op_src(op);
    if (now != op.src_hash) {
        bool device_caused = false;
        for (const auto &d : rs.executed) if (d.wrote_into(op)) { device_caused = true; break; }
        if (!device_caused) rs.acct.hazards++;
    }
    // Every write this harness performs into the frame is mirrored into the
    // shadow, so a later gather/shadow difference is exactly the arm's own host
    // code and nothing else.
    const bool into_gather = classify(rs, op.dst) == MEM_MAPPED;
    const size_t shadow_off = into_gather
        ? size_t(op.dst - rs.gather.data()) : 0;
    if (!op.skip_write) {
        if (op.kind == 0) {
            std::memcpy(op.dst, op.src, op.width);
            if (into_gather) std::memcpy(rs.gather_shadow.data() + shadow_off, op.src, op.width);
        } else {
            const Scenario &sc = *rs.sc;
            for (size_t i = 0; i < op.height; ++i) {
                if (sc.inject == INJ_SCATTER_MISS && rs.rank == sc.inject_rank &&
                    i == size_t(sc.inject_row) % op.height) continue;
                std::memcpy(op.dst + i * op.dpitch, op.src + i * op.spitch, op.width);
                if (into_gather)
                    std::memcpy(rs.gather_shadow.data() + shadow_off + i * op.dpitch,
                                op.src + i * op.spitch, op.width);
            }
        }
    }
    rs.executed.push_back(op);
}

inline int sync(Rank *rs) {
    if (!rs) return 1;
    rs->acct.syncs++;
    if (rs->sc && rs->sc->inject == INJ_LOST_FENCE && rs->acct.sync_noop < 2) {
        rs->acct.sync_noop++;
        return 0;
    }
    for (auto &op : rs->queue) exec_op(*rs, op);
    rs->queue.clear();
    return 0;
}

inline int enqueue_compute(Rank *rs, unsigned layer, unsigned base, unsigned row_first,
                           unsigned count, bool candidates, const void *) {
    if (!rs || !count) return 0;
    Op op;
    op.kind = 2; op.base = base; op.row_first = row_first; op.count = count;
    op.candidates = candidates;
    op.glo_lo = base + row_first; op.glo_hi = op.glo_lo + count;
    op.wr[0] = {reinterpret_cast<uint8_t *>(rs->topk.data() + size_t(op.glo_lo) * kTopTokensV),
                reinterpret_cast<uint8_t *>(rs->topk.data() + size_t(op.glo_hi) * kTopTokensV)};
    op.wr_n = 1;
    if (candidates) {
        op.wr[1] = {reinterpret_cast<uint8_t *>(rs->cand.data() + size_t(op.glo_lo) * kTopBlocksV),
                    reinterpret_cast<uint8_t *>(rs->cand.data() + size_t(op.glo_hi) * kTopBlocksV)};
        op.wr_n = 2;
    }
    rs->owned_glo_lo = op.glo_lo; rs->owned_glo_hi = op.glo_hi; rs->owned_set = true;
    rs->acct.compute_ops++;
    rs->queue.push_back(op);
    (void)layer;
    return 0;
}

// ---- collective ------------------------------------------------------------
inline int fabric_post(Rank *rs, const size_t *offsets, const size_t *bytes, uint8_t *wire_buf,
                       std::atomic<bool> &fatal) {
    const int r = rs->rank;
    if (!wire_buf || r >= 3) return 4;
    size_t total = 0;
    for (unsigned k = 0; k < 3; ++k) {
        if (!bytes[k] || (offsets[k] % sizeof(uint32_t)) || (bytes[k] % sizeof(uint32_t)) ||
            offsets[k] > kGatherBytesV || bytes[k] > kGatherBytesV - offsets[k] ||
            bytes[k] > kGatherBytesV - total)
            return 2;
        total += bytes[k];
    }
    for (unsigned a = 0; a < 3; ++a)
        for (unsigned b = a + 1; b < 3; ++b)
            if (offsets[a] < offsets[b] + bytes[b] && offsets[b] < offsets[a] + bytes[a]) return 2;

    Fabric &f = fabric();
    std::unique_lock<std::mutex> lk(f.mu);
    for (unsigned k = 0; k < 3; ++k) { f.off[r][k] = offsets[k]; f.len[r][k] = bytes[k]; }
    f.buf[r] = wire_buf;
    f.rank_ptr[r] = rs;
    f.posts[r]++;
    f.posted[r] += bytes[r];
    const int round = f.posts[r] - 1;
    f.cv.notify_all();
    f.cv.wait(lk, [&] {
        if (f.posts[0] > round && f.posts[1] > round && f.posts[2] > round) return true;
        for (int k = 0; k < 3; ++k) if (f.exited[k] && f.posts[k] <= round) return true;
        return false;
    });
    const bool all = f.posts[0] > round && f.posts[1] > round && f.posts[2] > round;
    if (!all) { fatal.store(true, std::memory_order_release); return 4; }
    if (f.exchanged < round) {
        bool bad = false;
        for (int k = 0; k < 3; ++k)
            for (int j = 0; j < 3; ++j)
                if (f.off[k][j] != f.off[0][j] || f.len[k][j] != f.len[0][j]) bad = true;
        if (bad) f.mismatch = true;
        else {
            // The collective reads every rank's slice out of its buffer. A copy
            // still queued on that rank's stream has not run, so the host would
            // read bytes the device has not written yet.
            for (int k = 0; k < 3; ++k) {
                Rank *rk = f.rank_ptr[k];
                if (!rk) continue;
                for (const auto &op : rk->queue)
                    for (int j = 0; j < 3; ++j) {
                        const uint8_t *lo = f.buf[k] + f.off[k][j];
                        const uint8_t *hi = lo + f.len[k][j];
                        if (op.kind == 2) {
                            for (unsigned w = 0; w < op.wr_n; ++w)
                                if (op.wr[w].first < hi && lo < op.wr[w].second) { rk->acct.rbw++; break; }
                        } else if (op.write_lo() < hi && lo < op.write_hi()) rk->acct.rbw++;
                    }
            }
            for (int k = 0; k < 3; ++k)
                for (int j = 0; j < 3; ++j)
                    if (j != k && f.len[j][j]) {
                        std::memcpy(f.buf[k] + f.off[j][j], f.buf[j] + f.off[j][j], f.len[j][j]);
                        Rank *dst = f.rank_ptr[k];
                        if (dst && f.buf[k] == dst->gather.data())
                            std::memcpy(dst->gather_shadow.data() + f.off[j][j],
                                        f.buf[j] + f.off[j][j], f.len[j][j]);
                    }
            for (int k = 0; k < 3; ++k) {
                uint64_t got = 0;
                for (int j = 0; j < 3; ++j) if (j != k) got += f.len[j][j];
                f.received[k] += got;
            }
        }
        f.exchanged = round;
        f.rounds = uint64_t(round) + 1;
        f.cv.notify_all();
    }
    if (f.mismatch) { fatal.store(true, std::memory_order_release); return 4; }
    return 0;
}
inline void fabric_leave(int rank) {
    Fabric &f = fabric();
    std::lock_guard<std::mutex> lk(f.mu);
    f.exited[rank] = true;
    f.cv.notify_all();
}

// ---- plan + finish ---------------------------------------------------------
template <class StepPlanT, class SlotMetaT, class RowPlanT>
StepPlanT make_plan(const Scenario &sc) {
    StepPlanT p;
    p.slots.resize(1);
    p.slots[0].kind = 1;
    p.slots[0].total_prompt_tokens = sc.prompt_tokens;
    p.slots[0].late_flags = sc.late_flags;
    p.rows.resize(sc.rows_total);
    for (unsigned i = 0; i < sc.rows_total; ++i) {
        p.rows[i].abs_pos = sc.pos0 + i;
        p.rows[i].kind = 0;
        p.rows[i].flags = 0;
    }
    if (sc.emit_last && sc.rows_total) p.rows[sc.rows_total - 1].flags = 2u;
    return p;
}

inline void finish(Rank &rs, const Scenario &sc, Outcome &out) {
    out.d2h = rs.acct.d2h_bytes; out.h2d = rs.acct.h2d_bytes;
    out.d2d_dev = rs.acct.d2d_dev_bytes; out.d2d_mapped = rs.acct.d2d_mapped_bytes;
    out.calls_d2h = rs.acct.calls_d2h; out.calls_h2d = rs.acct.calls_h2d;
    out.calls_d2d = rs.acct.calls_d2d; out.syncs = rs.acct.syncs;
    out.hazards = rs.acct.hazards; out.rbw = rs.acct.rbw; out.compute_ops = rs.acct.compute_ops;
    out.kind_mismatch = rs.acct.kind_mismatch;
    out.gather_dev = rs.acct.gather_dev_bytes;
    // host_frame is exact: the wrapped pack_frame/stamp_frame_status count every
    // byte the arm's own code writes into the frame. The shadow is an
    // independent cross-check: it mirrors every device and fabric write, so a
    // frame/shadow difference must be a host write and can never exceed the
    // counted bytes.
    out.host_frame = rs.acct.host_frame_bytes;
    uint64_t shadow = 0;
    for (size_t i = 0; i < rs.gather.size(); ++i)
        if (rs.gather[i] != rs.gather_shadow[i]) ++shadow;
    out.frame_shadow = shadow;
    out.instrument_bad = shadow > out.host_frame ? 1 : 0;

    const uint32_t lo = sc.base + sc.row, hi = lo + sc.count;
    uint32_t tok[kTopTokensV], blk[kTopBlocksV];
    for (uint32_t glo = lo; glo < hi; ++glo) {
        const uint32_t len = row_len(sc, rs, glo);
        fill_row(tok, blk, len, glo);
        const uint32_t *dt = rs.topk.data() + size_t(glo) * kTopTokensV;
        if (std::memcmp(dt, tok, sizeof(tok)) != 0) out.tok_bad++;
        if (!sc.candidates) continue;
        const uint32_t *db = rs.cand.data() + size_t(glo) * kTopBlocksV;
        const bool owned = rs.owned_set && glo >= rs.owned_glo_lo && glo < rs.owned_glo_hi;
        if (rs.expect_skip && !owned) {
            bool marker = true;
            for (uint32_t i = 0; i < kTopBlocksV; ++i) if (db[i] != kStaleMarker) { marker = false; break; }
            if (marker) out.stale_ok++; else out.stale_bad++;
        } else if (std::memcmp(db, blk, sizeof(blk)) != 0) out.blk_bad++;
    }
}

} // namespace hx
