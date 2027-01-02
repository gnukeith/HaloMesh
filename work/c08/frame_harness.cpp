// C08 differential host harness for direct distributed index frame production.
//
// Compiles the REAL patched dist_index.hpp (v8patch/) and runs the v8 baseline
// frame path and the direct path side by side against one shared ID space,
// modelling the HIP stream as a deferred queue so that any missing fence or any
// host/device overlap is observable. No HIP, no device, no RDMA, no network.
#include "dist_index.hpp"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace d = hmrt::dist_idx;
using Words = std::vector<uint32_t>;

static unsigned g_fail = 0;
static void expect(bool ok, const std::string &what) {
    if (!ok) { std::printf("FAIL %s\n", what.c_str()); ++g_fail; }
}

// ---------------------------------------------------------------- device model
// Every device operation is queued and only lands at sync(), exactly like an
// un-synchronised HIP stream. A host access that overlaps a pending device
// access is recorded as a hazard.
struct Op {
    bool two_d = false;
    uint8_t *dst = nullptr;
    const uint8_t *src = nullptr;
    size_t dpitch = 0, spitch = 0, width = 0, height = 0;
    bool dst_host = false, src_host = false;
    const char *what = "";
};

static bool overlaps(const uint8_t *a, size_t an, const uint8_t *b, size_t bn) {
    return a < b + bn && b < a + an;
}

// Every buffer a device operation may touch, so an out-of-range copy is a
// reported hazard instead of a crash.
struct Arena { const uint8_t *base = nullptr; size_t bytes = 0; const char *name = ""; };

struct DevQueue {
    std::vector<Op> ops;
    std::vector<Arena> *arenas = nullptr;
    unsigned syncs = 0;
    mutable std::vector<std::string> hazards;

    bool bounds(const Op &o) const {
        const size_t dst_n = o.two_d ? o.dpitch * (o.height - 1) + o.width : o.width;
        const size_t src_n = o.two_d ? o.spitch * (o.height - 1) + o.width : o.width;
        bool dst_ok = false, src_ok = false;
        for (const Arena &a : *arenas) {
            dst_ok |= o.dst >= a.base && o.dst + dst_n <= a.base + a.bytes;
            src_ok |= o.src >= a.base && o.src + src_n <= a.base + a.bytes;
        }
        if (!dst_ok) hazards.push_back(std::string("out of bounds dst: ") + o.what);
        if (!src_ok) hazards.push_back(std::string("out of bounds src: ") + o.what);
        return dst_ok && src_ok;
    }

    bool empty() const { return ops.empty(); }
    void push(const Op &o) { ops.push_back(o); }

    bool pending_write(const uint8_t *p, size_t n) const {
        for (const Op &o : ops)
            if (o.dst_host && overlaps(o.dst, o.two_d ? o.dpitch * (o.height - 1) + o.width
                                                      : o.width, p, n)) return true;
        return false;
    }
    bool pending_read(const uint8_t *p, size_t n) const {
        for (const Op &o : ops)
            if (o.src_host && overlaps(o.src, o.two_d ? o.spitch * (o.height - 1) + o.width
                                                      : o.width, p, n)) return true;
        return false;
    }

    void host_read(const uint8_t *p, size_t n, const char *what) const {
        if (pending_write(p, n)) hazards.push_back(std::string("stale host read: ") + what);
    }
    void host_write(const uint8_t *p, size_t n, const char *what) const {
        if (pending_write(p, n)) hazards.push_back(std::string("host write vs pending device write: ") + what);
        if (pending_read(p, n)) hazards.push_back(std::string("host write vs pending device read: ") + what);
    }

    void drain() {
        for (const Op &o : ops) {
            if (arenas && !bounds(o)) continue; // reported, not executed
            if (!o.two_d) { std::memcpy(o.dst, o.src, o.width); continue; }
            for (size_t i = 0; i < o.height; ++i)
                std::memcpy(o.dst + i * o.dpitch, o.src + i * o.spitch, o.width);
        }
        ops.clear();
    }
    void sync() {
        ++syncs;
        drain();
    }
};

// ---------------------------------------------------------------- world model
struct Rank {
    unsigned id = 0;
    Words wire;             // e.g.gather_buf (mapped coherent, device writable)
    Words scratch;          // e.dist_idx_buf (host staging + two peer slots)
    DevQueue q;
    uint32_t status = 0;    // local_status
    uint32_t raw_err = 0;
    uint32_t dev_word = 0;  // the sticky device_error word
    bool fatal = false;
    size_t staging_peak = 0;
    size_t device_bytes = 0;
    std::vector<uint32_t> gstat;
};

struct World {
    uint32_t rows = 0;
    bool candidates = false;
    Words tokens, blocks;   // device ID space, one contiguous range per rank
    Words lengths;
    std::vector<Arena> arenas;
    Rank r[d::kWorldSize];
    uint32_t page_status[d::kWorldSize]{};
    bool dir = false;       // which path produced this world
};

static void fill_ids(World &w) {
    w.tokens.assign(size_t(w.rows) * d::kTopTokens, d::kPad);
    w.blocks.assign(w.candidates ? size_t(w.rows) * d::kTopBlocks : 0, d::kPad);
    w.lengths.assign(w.rows, 0);
    for (uint32_t i = 0; i < w.rows; ++i) {
        const uint32_t len = 409647u - w.rows + i + 1u;
        w.lengths[i] = len;
        const uint32_t keep_t = std::min(d::kTopTokens, len);
        for (uint32_t j = 0; j < keep_t; ++j)
            w.tokens[size_t(i) * d::kTopTokens + j] = j;
        if (!w.candidates) continue;
        const uint32_t n_blocks = (len + 7u) / 8u;
        const uint32_t keep = std::min(d::kTopBlocks, n_blocks);
        for (uint32_t j = 0; j < keep; ++j)
            w.blocks[size_t(i) * d::kTopBlocks + j] = n_blocks - keep + j;
    }
}

static void init_world(World &w, uint32_t rows, bool candidates, bool dir) {
    w.rows = rows;
    w.candidates = candidates;
    w.dir = dir;
    fill_ids(w);
    w.arenas.clear();
    w.arenas.push_back({reinterpret_cast<const uint8_t *>(w.tokens.data()),
                        w.tokens.size() * 4u, "topk_pos"});
    if (!w.blocks.empty())
        w.arenas.push_back({reinterpret_cast<const uint8_t *>(w.blocks.data()),
                            w.blocks.size() * 4u, "cand_ids"});
    std::vector<Arena> *arenas = &w.arenas;
    for (unsigned i = 0; i < d::kWorldSize; ++i) {
        w.r[i].id = i;
        w.r[i].wire.assign(d::kDefaultWireCapBytes / 4u, 0xDEADBEEFu);
        w.r[i].scratch.assign(d::kHostScratchWords, 0xFEEDFACEu);
        w.r[i].status = w.page_status[i];
        w.r[i].raw_err = 0;
        w.r[i].dev_word = 0;
        w.r[i].fatal = false;
        w.r[i].staging_peak = 0;
        w.r[i].device_bytes = 0;
        w.r[i].gstat.clear();
        w.r[i].q = DevQueue{};
        w.r[i].q.arenas = arenas;
        arenas->push_back({reinterpret_cast<const uint8_t *>(w.r[i].wire.data()),
                           d::kDefaultWireCapBytes, "gather_buf"});
        arenas->push_back({reinterpret_cast<const uint8_t *>(w.r[i].scratch.data()),
                           d::kHostScratchWords * 4u, "dist_idx_buf"});
        arenas->push_back({reinterpret_cast<const uint8_t *>(&w.r[i].raw_err), 4u, "raw_err"});
        arenas->push_back({reinterpret_cast<const uint8_t *>(&w.r[i].dev_word), 4u, "device_error"});
    }
}

// ---------------------------------------------------------------- mutations
struct Mut {
    bool no_fence = false;        // drop the per-round publication fence
    bool bad_pitch = false;       // dpitch = payload width instead of stride
    bool no_stamp = false;        // never write the per-row status word
    bool stamp_early = false;     // stamp before the fence (host/device overlap)
    bool width_words = false;     // width in words instead of bytes
    bool blocks_always = false;   // copy blocks even on a token-only frame
};
static Mut g_mut;

// ---------------------------------------------------------------- paths
// Both paths mirror runtime/src/forward.cpp:index_queries_dist line for line.
static void push_frame_copies(World &w, Rank &R, const d::ChunkPlan &cp) {
    const uint32_t rows = cp.row_count[R.id];
    if (R.status || !rows) return;
    const size_t src_off = size_t(cp.row_lo[R.id]);
    const size_t sb = g_mut.bad_pitch ? d::id_words(w.candidates) * 4u
                                      : d::stride_bytes(w.candidates);
    const size_t unit = g_mut.width_words ? 4u : 1u;
    auto *frame = reinterpret_cast<uint32_t *>(R.wire.data()) + cp.byte_offsets[R.id] / 4u;
    Op tok{};
    tok.two_d = true;
    tok.dst = reinterpret_cast<uint8_t *>(frame + 1);
    tok.dpitch = sb;
    tok.src = reinterpret_cast<const uint8_t *>(w.tokens.data() + src_off * d::kTopTokens);
    tok.spitch = d::kTopTokens * 4u;
    tok.width = d::kTopTokens * 4u * unit;
    tok.height = rows;
    tok.dst_host = true;
    tok.what = "token scatter";
    R.q.push(tok);
    R.device_bytes += size_t(rows) * d::kTopTokens * 4u;
    if (w.candidates || g_mut.blocks_always) {
        Op blk = tok;
        blk.dst = reinterpret_cast<uint8_t *>(frame + 1 + d::kTopTokens);
        blk.src = reinterpret_cast<const uint8_t *>(w.blocks.data() + src_off * d::kTopBlocks);
        blk.spitch = d::kTopBlocks * 4u;
        blk.width = d::kTopBlocks * 4u * unit;
        blk.what = "block scatter";
        R.q.push(blk);
        R.device_bytes += size_t(rows) * d::kTopBlocks * 4u;
    }
}

static void finalize_direct(World &w, Rank &R, const d::ChunkPlan &cp) {
    const uint32_t my_rows = cp.row_count[R.id];
    auto *frame = reinterpret_cast<uint32_t *>(R.wire.data()) + cp.byte_offsets[R.id] / 4u;
    const size_t words = cp.byte_lengths[R.id] / 4u;
    R.q.host_write(reinterpret_cast<const uint8_t *>(frame), cp.byte_lengths[R.id],
                   "status stamp into gather_buf");
    const bool framed = R.status
        ? d::pack_frame(w.candidates, R.status, my_rows, nullptr, nullptr, frame, words)
        : (g_mut.no_stamp ? true
                          : d::stamp_frame_status(w.candidates, my_rows, frame, words));
    expect(framed, "direct frame finalised");
}

static void sticky_read(Rank &R, bool do_sync) {
    if (R.dev_word) {
        Op o{};
        o.dst = reinterpret_cast<uint8_t *>(&R.raw_err);
        o.src = reinterpret_cast<const uint8_t *>(&R.dev_word);
        o.width = 4;
        o.dst_host = true;
        o.what = "sticky device_error read";
        R.q.push(o);
    }
    if (do_sync) R.q.sync();
    R.status |= d::map_device_error(R.raw_err, R.fatal);
}

static void pre(World &w) {
    for (unsigned i = 0; i < d::kWorldSize; ++i) {
        Rank &R = w.r[i];
        if (w.dir) {
            // Round 0's frame rides the sticky fence, so it is produced first.
            d::ChunkPlan cp{};
            if (d::chunk_count(w.rows, w.candidates, d::kDefaultWireCapBytes) &&
                d::build_chunk_plan(w.rows, w.candidates, 0, d::kDefaultWireCapBytes, cp)) {
                push_frame_copies(w, R, cp);
                if (g_mut.stamp_early) finalize_direct(w, R, cp);
            }
            sticky_read(R, !g_mut.no_fence);
        } else {
            sticky_read(R, true);
        }
    }
}

static void produce(World &w, uint32_t c) {
    for (unsigned i = 0; i < d::kWorldSize; ++i) {
        Rank &R = w.r[i];
        d::ChunkPlan cp{};
        expect(d::build_chunk_plan(w.rows, w.candidates, c, d::kDefaultWireCapBytes, cp),
               "chunk plan built");
        // Backpressure: the plan must stay inside the wire cap and the rank cap.
        expect(cp.total_bytes <= d::kDefaultWireCapBytes, "round fits the wire cap");
        for (unsigned k = 0; k < d::kWorldSize; ++k)
            expect(cp.row_count[k] <= d::per_rank_cap(w.candidates), "rank cap respected");
        if (!w.dir) {
            const uint32_t my_rows = cp.row_count[i];
            uint32_t *tok_src = nullptr, *blk_src = nullptr;
            if (!R.status && my_rows) {
                tok_src = R.scratch.data();
                const size_t src_off = size_t(cp.row_lo[i]);
                Op t{};
                t.dst = reinterpret_cast<uint8_t *>(tok_src);
                t.src = reinterpret_cast<const uint8_t *>(w.tokens.data() + src_off * d::kTopTokens);
                t.width = size_t(my_rows) * d::kTopTokens * 4u;
                t.dst_host = true;
                t.what = "baseline token readback";
                R.q.push(t);
                R.device_bytes += t.width;
                if (w.candidates) {
                    blk_src = tok_src + size_t(my_rows) * d::kTopTokens;
                    Op b = t;
                    b.dst = reinterpret_cast<uint8_t *>(blk_src);
                    b.src = reinterpret_cast<const uint8_t *>(w.blocks.data() + src_off * d::kTopBlocks);
                    b.width = size_t(my_rows) * d::kTopBlocks * 4u;
                    b.what = "baseline block readback";
                    R.q.push(b);
                    R.device_bytes += b.width;
                }
                R.staging_peak = std::max(R.staging_peak,
                                          size_t(my_rows) * d::id_words(w.candidates));
                R.q.sync();
            }
            auto *frame = reinterpret_cast<uint32_t *>(R.wire.data()) + cp.byte_offsets[i] / 4u;
            R.q.host_read(reinterpret_cast<const uint8_t *>(tok_src),
                          size_t(my_rows) * d::kTopTokens * 4u, "baseline pack reads staging");
            R.q.host_write(reinterpret_cast<const uint8_t *>(frame), cp.byte_lengths[i],
                           "baseline pack into gather_buf");
            expect(d::pack_frame(w.candidates, R.status, my_rows, tok_src, blk_src, frame,
                                 cp.byte_lengths[i] / 4u), "baseline frame packed");
        } else {
            if (c) {
                push_frame_copies(w, R, cp);
                if (g_mut.stamp_early) finalize_direct(w, R, cp);
                if (!g_mut.no_fence) R.q.sync();
                if (!g_mut.stamp_early) finalize_direct(w, R, cp);
            } else if (!g_mut.stamp_early) {
                finalize_direct(w, R, cp); // round 0 was fenced by the sticky sync
            }
        }
    }
}

// The allgather is a barrier: nothing may still be in flight on any stream.
static void exchange(World &w, uint32_t c) {
    for (unsigned i = 0; i < d::kWorldSize; ++i)
        expect(w.r[i].q.empty(), "allgather publishes only after every fence");
    d::ChunkPlan cp{};
    if (!d::build_chunk_plan(w.rows, w.candidates, c, d::kDefaultWireCapBytes, cp)) return;
    for (unsigned i = 0; i < d::kWorldSize; ++i)
        for (unsigned s = 0; s < d::kWorldSize; ++s) {
            if (s == i) continue;
            std::memcpy(reinterpret_cast<uint8_t *>(w.r[i].wire.data()) + cp.byte_offsets[s],
                        reinterpret_cast<const uint8_t *>(w.r[s].wire.data()) + cp.byte_offsets[s],
                        cp.byte_lengths[s]);
        }
}

// v8 returns HM_ENGINE_E_HIP on the first nonzero validator status, so the whole
// call stops. Every rank validates the same wire bytes and reaches the same verdict.
static bool consume(World &w, uint32_t c) {
    const uint32_t n_chunks = d::chunk_count(w.rows, w.candidates, d::kDefaultWireCapBytes);
    d::PeerOut peers[d::kWorldSize][2]{};
    bool abort = false;
    for (unsigned i = 0; i < d::kWorldSize; ++i) {
        Rank &R = w.r[i];
        d::ChunkPlan cp{};
        expect(d::build_chunk_plan(w.rows, w.candidates, c, d::kDefaultWireCapBytes, cp),
               "consume plan built");
        for (unsigned p = 0; p < 2u; ++p) {
            uint32_t *slot = R.scratch.data() + size_t(p) * d::kPeerSlotWords;
            peers[i][p].tokens = slot;
            peers[i][p].blocks = w.candidates ? slot + size_t(d::per_rank_cap(true)) * d::kTopTokens
                                              : nullptr;
            R.q.host_write(reinterpret_cast<const uint8_t *>(slot), d::kPeerSlotWords * 4u,
                           "validator writes peer slot");
        }
        R.q.host_read(reinterpret_cast<const uint8_t *>(R.wire.data()), cp.total_bytes,
                      "validator reads gather_buf");
        const uint32_t g = d::validate_chunk_frames(
            w.candidates, i, w.lengths.data(), cp,
            reinterpret_cast<const uint8_t *>(R.wire.data()), d::kDefaultWireCapBytes, peers[i]);
        R.gstat.push_back(g);
        abort = abort || g != 0;
    }
    if (abort) return true;
    for (unsigned i = 0; i < d::kWorldSize; ++i) {
        Rank &R = w.r[i];
        for (unsigned p = 0; p < 2u; ++p) {
            if (!peers[i][p].row_count) continue;
            const size_t dst_off = size_t(peers[i][p].row_lo);
            Op t{};
            t.dst = reinterpret_cast<uint8_t *>(w.tokens.data() + dst_off * d::kTopTokens);
            t.src = reinterpret_cast<const uint8_t *>(peers[i][p].tokens);
            t.width = size_t(peers[i][p].row_count) * d::kTopTokens * 4u;
            t.src_host = true;
            t.what = "peer token upload";
            R.q.push(t);
            if (w.candidates) {
                Op b = t;
                b.dst = reinterpret_cast<uint8_t *>(w.blocks.data() + dst_off * d::kTopBlocks);
                b.src = reinterpret_cast<const uint8_t *>(peers[i][p].blocks);
                b.width = size_t(peers[i][p].row_count) * d::kTopBlocks * 4u;
                b.what = "peer block upload";
                R.q.push(b);
            }
        }
        if (!w.dir && c + 1u < n_chunks) R.q.sync();
    }
    return false;
}

// Returns false when the validator stopped the call, as v8 does.
static bool run_call(World &w) {
    const uint32_t n_chunks = d::chunk_count(w.rows, w.candidates, d::kDefaultWireCapBytes);
    pre(w);
    for (uint32_t c = 0; c < n_chunks; ++c) {
        produce(w, c);
        exchange(w, c);
        if (consume(w, c)) return false;
    }
    return true;
}

static void finish(World &w) {
    for (unsigned i = 0; i < d::kWorldSize; ++i) w.r[i].q.drain();
}

// ---------------------------------------------------------------- comparison
struct Totals { unsigned syncs = 0; size_t staging = 0, device_bytes = 0; };

static Totals totals(const World &w) {
    Totals t;
    for (unsigned i = 0; i < d::kWorldSize; ++i) {
        t.syncs += w.r[i].q.syncs;
        t.staging = std::max(t.staging, w.r[i].staging_peak);
        t.device_bytes += w.r[i].device_bytes;
    }
    return t;
}

static void compare(const World &a, const World &b, const std::string &tag) {
    for (unsigned i = 0; i < d::kWorldSize; ++i) {
        // Whole buffer, so any stray byte anywhere is caught.
        expect(std::memcmp(a.r[i].wire.data(), b.r[i].wire.data(),
                           d::kDefaultWireCapBytes) == 0,
               tag + ": wire bytes identical on rank " + std::to_string(i));
        expect(a.r[i].gstat == b.r[i].gstat, tag + ": validator status identical on rank " +
                                                std::to_string(i));
        expect(a.r[i].status == b.r[i].status, tag + ": local status identical");
        expect(a.r[i].fatal == b.r[i].fatal, tag + ": fatal flag identical");
        expect(a.r[i].q.hazards.empty(), tag + ": no host/device hazard on rank " +
                                             std::to_string(i));
        for (const std::string &h : a.r[i].q.hazards) std::printf("  hazard: %s\n", h.c_str());
        for (const std::string &h : b.r[i].q.hazards) std::printf("  hazard: %s\n", h.c_str());
    }
    expect(a.tokens == b.tokens, tag + ": device token IDs identical after peer upload");
    expect(a.blocks == b.blocks, tag + ": device block IDs identical after peer upload");
}

int main(int argc, char **argv) {
    const bool mutate = argc > 1;
    if (mutate) {
        const std::string m = argv[1];
        g_mut.no_fence = m == "no_fence";
        g_mut.bad_pitch = m == "bad_pitch";
        g_mut.no_stamp = m == "no_stamp";
        g_mut.stamp_early = m == "stamp_early";
        g_mut.width_words = m == "width_words";
        g_mut.blocks_always = m == "blocks_always";
        std::printf("mutation %s\n", m.c_str());
    }

    const uint32_t shapes[] = {1, 2, 3, 4, 5, 7, 8, 47, 341, 342, 1023, 1024, 1365, 1366, 2048, 4096};
    struct StatusCase { const char *name; uint32_t page[3]; uint32_t dev[3]; };
    const StatusCase status_cases[] = {
        {"clean", {0, 0, 0}, {0, 0, 0}},
        {"rank0 bad page", {d::kStatusBadPage, 0, 0}, {0, 0, 0}},
        {"rank1 nonfinite", {0, 0, 0}, {0, d::kDeviceErrNonfinite, 0}},
        {"rank2 bad arg", {0, 0, 0}, {0, 0, d::kDeviceErrInvalidArg}},
        {"mixed page and device", {d::kStatusBadPage, 0, d::kStatusBadPage},
         {0, d::kDeviceErrNonfinite, 0}},
        {"fatal unknown code", {0, 0, 0}, {0, 0, 777}},
        {"all ranks failed", {d::kStatusBadPage, d::kStatusBadPage, d::kStatusBadPage},
         {d::kDeviceErrNonfinite, 0, 0}},
        {"every status bit", {d::kStatusMask, d::kStatusMask, d::kStatusMask}, {0, 0, 0}},
    };

    unsigned cases = 0, rounds = 0, extra_copy_cases = 0;
    Totals base_tot, dir_tot;
    for (uint32_t rows : shapes) {
        for (bool candidates : {false, true}) {
            for (const StatusCase &sc : status_cases) {
                World a, b;
                for (unsigned i = 0; i < d::kWorldSize; ++i) {
                    a.page_status[i] = b.page_status[i] = sc.page[i];
                }
                init_world(a, rows, candidates, false);
                init_world(b, rows, candidates, true);
                for (unsigned i = 0; i < d::kWorldSize; ++i) {
                    a.r[i].dev_word = b.r[i].dev_word = sc.dev[i];
                }
                run_call(a);
                run_call(b);
                finish(a);
                finish(b);
                const std::string tag = std::string(sc.name) + " rows=" + std::to_string(rows) +
                                        (candidates ? " blocks" : " tokens");
                compare(a, b, tag);
                const Totals ta = totals(a), tb = totals(b);
                bool any_device_error = false;
                for (unsigned i = 0; i < d::kWorldSize; ++i) any_device_error |= sc.dev[i] != 0;
                // Round 0 is produced before the sticky word is known, so a device
                // error discovered at the fence costs one round of extra device copy.
                if (!any_device_error)
                    expect(ta.device_bytes == tb.device_bytes,
                           tag + ": device copy volume unchanged when no device error");
                expect(tb.device_bytes >= ta.device_bytes,
                       tag + ": direct path never copies less than the baseline");
                if (tb.device_bytes > ta.device_bytes) ++extra_copy_cases;
                expect(tb.staging == 0, tag + ": direct path stages nothing on the host");
                if (tb.syncs > ta.syncs)
                    std::printf("  sync regression %s base=%u dir=%u nchunks=%u\n", tag.c_str(),
                                ta.syncs, tb.syncs,
                                d::chunk_count(rows, candidates, d::kDefaultWireCapBytes));
                expect(tb.syncs <= ta.syncs, tag + ": direct path never adds a synchronisation");
                base_tot.syncs += ta.syncs; dir_tot.syncs += tb.syncs;
                base_tot.staging = std::max(base_tot.staging, ta.staging);
                base_tot.device_bytes += ta.device_bytes;
                dir_tot.device_bytes += tb.device_bytes;
                ++cases;
                rounds += d::chunk_count(rows, candidates, d::kDefaultWireCapBytes);
            }
        }
    }

    // Malformed-ID controls: corrupt one rank's IDs and require identical verdicts.
    unsigned malformed = 0;
    for (uint32_t rows : {4u, 47u, 341u, 1024u, 4096u}) {
        for (int kind = 0; kind < 5; ++kind) {
            World a, b;
            init_world(a, rows, true, false);
            init_world(b, rows, true, true);
            for (World *w : {&a, &b}) {
                uint32_t *t = w->tokens.data() + size_t(d::boundary(rows, 1)) * d::kTopTokens;
                uint32_t *bl = w->blocks.data() + size_t(d::boundary(rows, 1)) * d::kTopBlocks;
                switch (kind) {
                case 0: t[3] = t[2]; break;                              // duplicate token
                case 1: t[0] = w->lengths[d::boundary(rows, 1)]; break;  // out of range
                case 2: std::swap(bl[1], bl[2]); break;                  // unordered block
                case 3: bl[d::kTopBlocks - 1] = d::kPad; break;           // padding hole
                default: --bl[d::kTopBlocks - 1]; break;                 // lost newest-block pin
                }
            }
            run_call(a);
            run_call(b);
            finish(a);
            finish(b);
            compare(a, b, "malformed kind " + std::to_string(kind) + " rows=" + std::to_string(rows));
            expect(a.r[0].gstat[0] != 0, "malformed IDs rejected by the validator");
            ++malformed;
        }
    }

    // Pending buffer lifetime across two consecutive index calls (two layers). The
    // first call leaves its peer uploads in flight; the second must fence them before
    // its own validator rewrites the peer slots.
    unsigned back_to_back = 0;
    for (uint32_t rows : {1024u, 4096u}) {
        for (bool candidates : {false, true}) {
            World a, b;
            init_world(a, rows, candidates, false);
            init_world(b, rows, candidates, true);
            const bool ok_a = run_call(a);
            const bool ok_b = run_call(b);
            expect(ok_a == ok_b, "back-to-back: both calls complete");
            if (ok_a && ok_b) { run_call(a); run_call(b); }
            finish(a);
            finish(b);
            compare(a, b, "back-to-back rows=" + std::to_string(rows));
            ++back_to_back;
        }
    }

    // Empty-owner and tail controls, counted over exactly the shapes that ran above.
    unsigned empties = 0, tails = 0;
    for (uint32_t rows : shapes)
        for (bool candidates : {false, true}) {
            const uint32_t n_chunks = d::chunk_count(rows, candidates, d::kDefaultWireCapBytes);
            for (uint32_t c = 0; c < n_chunks; ++c) {
                d::ChunkPlan cp{};
                d::build_chunk_plan(rows, candidates, c, d::kDefaultWireCapBytes, cp);
                for (unsigned i = 0; i < d::kWorldSize; ++i) {
                    if (!cp.row_count[i]) ++empties;
                    else if (cp.row_count[i] < d::per_rank_cap(candidates)) ++tails;
                }
            }
        }

    // Aligned 4096-row lane, clean status: the shape the 409,600-token run uses.
    for (bool candidates : {false, true}) {
        World a, b;
        init_world(a, 4096, candidates, false);
        init_world(b, 4096, candidates, true);
        run_call(a);
        run_call(b);
        finish(a);
        finish(b);
        const Totals ta = totals(a), tb = totals(b);
        std::printf("aligned 4096-row lane %s: rounds %u, syncs %u -> %u, "
                    "host staging %zu -> %zu words, device bytes %zu -> %zu\n",
                    candidates ? "layer 20 (blocks)" : "layers 2/8/14 (tokens)",
                    d::chunk_count(4096, candidates, d::kDefaultWireCapBytes), ta.syncs, tb.syncs,
                    ta.staging, tb.staging, ta.device_bytes, tb.device_bytes);
        compare(a, b, "aligned lane");
    }

    std::printf("shapes x status cases: %u calls, %u rounds, %u malformed controls\n",
                cases, rounds, malformed);
    std::printf("device-error cases where round 0 was produced before the fence: %u\n",
                extra_copy_cases);
    std::printf("empty-owner slices exercised: %u, short tail slices: %u\n", empties, tails);
    std::printf("back-to-back two-call lifetime checks: %u\n", back_to_back);
    std::printf("stream syncs   baseline %u -> direct %u (%.1f%% removed)\n", base_tot.syncs,
                dir_tot.syncs, 100.0 * (base_tot.syncs - dir_tot.syncs) / base_tot.syncs);
    std::printf("host staging   baseline peak %zu words -> direct %zu words\n",
                base_tot.staging, size_t(0));
    std::printf("device bytes   baseline %zu -> direct %zu (delta %+lld, device-error "
                "rounds only)\n", base_tot.device_bytes, dir_tot.device_bytes,
                (long long)dir_tot.device_bytes - (long long)base_tot.device_bytes);
    std::printf(g_fail ? "FAILURES %u\n" : "ALL PASS\n", g_fail);
    return g_fail ? 1 : 0;
}