// C09 blind review: source-bound differential + liveness + mutation harness.
// Binds pinned schedule.cpp YocoPlan and dist_index.hpp; models copy rounds 1:1.
#include "runtime_internal.hpp"
#include "dist_index.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace hmrt;
static constexpr uint32_t W = dist_idx::kWorldSize;
using TokRow = std::array<uint32_t, dist_idx::kTopTokens>;
using BlkRow = std::array<uint32_t, dist_idx::kTopBlocks>;

static uint32_t rs = 0x9e3779b9u;
static uint32_t xr() { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static uint32_t rnd(uint32_t n) { return n ? xr() % n : 0; }

static TokRow mk_tokens(uint32_t len) {
    TokRow r{}; r.fill(dist_idx::kPad);
    const uint32_t n = std::min<uint32_t>(len, dist_idx::kTopTokens);
    for (uint32_t i = 0; i < n; ++i)
        r[i] = len <= dist_idx::kTopTokens ? i : uint32_t((uint64_t(i) * len) / dist_idx::kTopTokens);
    return r;
}
static BlkRow mk_blocks(uint32_t len) {
    BlkRow b{}; b.fill(dist_idx::kPad);
    const uint32_t nb = (len + 7u) / 8u, newest = len ? (len - 1u) / 8u : 0u;
    const uint32_t k = std::min(dist_idx::kTopBlocks, nb);
    if (k) {
        const uint32_t start = newest - (k - 1u);
        for (uint32_t i = 0; i < k; ++i) b[i] = start + i;
    }
    return b;
}

struct Fault {
    int page_bad_rank = -1;
    uint32_t raw_err[W] = {};
    int blk_rank = -1, blk_row = -1, blk_kind = 0; // kind 1 order,2 pad,3 pin,4 range
    int tok_rank = -1, tok_row = -1;
};
struct Call {
    unsigned idx_base = 0, count = 8, cr = 1;
    bool candidates = true;
    unsigned n = 0;
    Fault f;
};
struct Out {
    uint32_t ret = 0, gstat = 0;
    bool fatal = false, wire = true;
    uint32_t chunks = 0, syncs = 0, dead_slices = 0;
    uint64_t wire_bytes = 0;
    uint32_t local[W] = {};
    bool gstat_rank_agree = true;
    std::array<std::vector<uint64_t>, W> tok_h, blk_h;
    bool wire_parity_ok = true; // cmp direct wire vs pack in live mode
};

static uint32_t boundary(uint32_t rows, uint32_t r) { return dist_idx::boundary(rows, r); }

static bool row_live_compact(const YocoPlan *y, unsigned step_row) {
    if (!y) return true;
    for (int L : {24, 28, 32, 36}) {
        auto sp = y->spans(unsigned(L), step_row, 1);
        for (auto s : sp) if (!s.kv_only && s.count) return true;
    }
    return false;
}

static bool ref_dead(const YocoPlan *y, unsigned row, unsigned count) {
    if (!y || !y->active() || !count) return false;
    for (unsigned r = row; r < row + count; ++r)
        if (row_live_compact(y, r)) return false;
    return true;
}

// candidate model: mut=0 exact; 1..8 mutations
static Out simulate(const StepPlan &plan, const YocoPlan *yoco, const Call &c,
                    bool candidate, int mut = 0) {
    Out o{};
    const unsigned cbase = c.idx_base, cnt = c.count;
    assert(cbase + cnt <= plan.rows.size());
    std::vector<uint32_t> lengths(cnt);
    for (unsigned i = 0; i < cnt; ++i)
        lengths[i] = (plan.rows[cbase + i].abs_pos + 1u) / c.cr;

    // wire decision: base always full candidates; candidate uses dead liveness
    bool wref = c.candidates;
    if (candidate && c.candidates) {
        bool dead = ref_dead(yoco, cbase, cnt);
        wref = !dead;
        if (candidate && mut == 2) { // off-by-one: call ending exactly at begin24(E) wrongly live
            if (yoco && yoco->active() && dead) {
                const unsigned hi_abs = plan.rows[cbase + cnt - 1].abs_pos + 1u;
                auto ep_hits = [&](unsigned E) {
                    return E && hi_abs == yoco->begin(24, E);
                };
                bool hit = ep_hits(plan.slots[0].total_prompt_tokens) || ep_hits(plan.slots[0].prefix.target);
                for (auto cut : plan.slots[0].prefix.cuts) hit |= ep_hits(cut);
                for (unsigned r = 0; r < plan.rows.size(); ++r)
                    if (plan.rows[r].flags & 2u) hit |= ep_hits(plan.rows[r].abs_pos + 1u);
                if (hit) wref = true;
            }
        }
    }
    // mut1: check layer28 instead of24
    if (candidate && mut == 1 && c.candidates && yoco && yoco->active()) {
        bool dead28 = true;
        for (unsigned r = cbase; r < cbase + cnt; ++r) {
            bool live = false;
            auto sp = yoco->spans(28, r, 1);
            for (auto s : sp) if (!s.kv_only && s.count) live = true;
            if (live) dead28 = false;
        }
        wref = !dead28;
    }
    if (mut == 8 && c.candidates && !wref) {
        // stamp with true stride: model just posted by validator failure
    }
    const bool wire = wref;
    o.wire = wire;

    // fresh per rank (owned rows) + stale device
    std::array<std::vector<TokRow>, W> dev_tok;
    std::array<std::vector<BlkRow>, W> dev_blk;
    std::vector<TokRow> fresh_tok(cnt);
    std::vector<BlkRow> fresh_blk(cnt);
    for (uint32_t r = 0; r < W; ++r) {
        dev_tok[r].resize(cnt); dev_blk[r].resize(cnt);
        for (unsigned i = 0; i < cnt; ++i) {
            dev_tok[r][i].fill(0xDEAD0000u + r * 0x1000u + i);
            dev_blk[r][i].fill(0xBEEF0000u + r * 0x1000u + i);
        }
        for (uint32_t i = boundary(cnt, r); i < boundary(cnt, r + 1u); ++i) {
            TokRow t = mk_tokens(lengths[i]);
            BlkRow b = mk_blocks(lengths[i]);
            if (c.f.tok_rank == int(r) && c.f.tok_row == int(i)) {
                if (lengths[i] >= 2) std::swap(t[0], t[1]); else t[0] = 7;
            }
            if (c.f.blk_rank == int(r) && c.f.blk_row == int(i)) {
                const uint32_t len = lengths[i];
                const uint32_t nb = (len + 7u) / 8u, k = std::min<uint32_t>(dist_idx::kTopBlocks, nb);
                if (c.f.blk_kind == 1 && k >= 2) std::swap(b[0], b[1]);
                else if (c.f.blk_kind == 2) b[dist_idx::kTopBlocks - 1] = 3;
                else if (c.f.blk_kind == 3 && k) b[k - 1] ^= 1u;
                else if (c.f.blk_kind == 4 && k) b[0] = 0xFFFFFFu;
                else b[0] = (b[0] == 0 ? 1 : b[0] - 1);
                if (c.f.blk_kind == 3 && k && len <= 8) b[k - 1] = 1;
            }
            fresh_tok[i] = t; fresh_blk[i] = b;
            dev_tok[r][i] = t; dev_blk[r][i] = b;
        }
    }
    uint32_t local[W]{}; bool fatal_gpu = false;
    for (uint32_t r = 0; r < W; ++r) {
        if (c.f.page_bad_rank == int(r)) {
            std::array<uint32_t, 1> dummy{0}; std::vector<uint32_t> empty;
            assert(!dist_idx::pages_valid_for_row(dummy.data(), 0, 8, lengths[cnt - 1], c.cr));
            local[r] |= dist_idx::kStatusBadPage;
        }
        bool f = false;
        local[r] |= dist_idx::map_device_error(c.f.raw_err[r], f);
        o.local[r] = local[r];
        if (r == 0) fatal_gpu = f;
    }

    const size_t kGather = dist_idx::kDefaultWireCapBytes;
    const uint32_t nchunks = dist_idx::chunk_count(cnt, wire, kGather);
    o.chunks = nchunks;
    uint32_t rank_dead_slices[W]{};
    for (uint32_t cidx = 0; cidx < nchunks; ++cidx) {
        dist_idx::ChunkPlan cp{};
        if (!dist_idx::build_chunk_plan(cnt, wire, cidx, kGather, cp)) { assert(false); }
        o.wire_bytes += cp.total_bytes;
        size_t extra = (candidate && mut == 7 && !wire)
            ? size_t(cnt) * dist_idx::stride_bytes(true) : 0;
        std::vector<uint8_t> wirebuf(cp.total_bytes + extra + 64, 0xA5u); // stale poison
        // produce all ranks
            for (uint32_t r = 0; r < W; ++r) {
            const uint32_t my = cp.row_count[r];
            uint8_t *fb = wirebuf.data() + cp.byte_offsets[r];
            uint32_t *fw = reinterpret_cast<uint32_t *>(fb);
            const size_t words = cp.byte_lengths[r] / 4u;
            
            if (!candidate) {
                std::vector<uint32_t> scratch;
                const uint32_t *ts = nullptr, *bs = nullptr;
                if (!local[r] && my) {
                    scratch.resize(size_t(my) * dist_idx::id_words(c.candidates));
                    ts = scratch.data();
                    bs = c.candidates ? ts + size_t(my) * dist_idx::kTopTokens : nullptr;
                    for (uint32_t i = 0; i < my; ++i) {
                        unsigned rr = cp.row_lo[r] + i;
                        std::memcpy(scratch.data() + size_t(i) * dist_idx::kTopTokens,
                                    dev_tok[r][rr].data(), dist_idx::kTopTokens * 4);
                        if (c.candidates)
                            std::memcpy(scratch.data() + size_t(my) * dist_idx::kTopTokens +
                                        size_t(i) * dist_idx::kTopBlocks,
                                        dev_blk[r][rr].data(), dist_idx::kTopBlocks * 4);
                    }
                }
                if (!dist_idx::pack_frame(c.candidates, local[r], my, ts, bs, fw, words)) {
                    o.ret = 4; return o;
                }
            } else {
                uint32_t dead_status = 0;
                const bool dead_mode = c.candidates && !wire;
                if (dead_mode && !local[r] && my) {
                    if (mut == 4) {
                        const uint32_t mrows = std::min<uint32_t>(dist_idx::kBlockStageRows, my);
                        rank_dead_slices[r]++;
                        for (uint32_t i = 0; i < mrows && !dead_status; ++i)
                            if (!dist_idx::validate_block_list(dev_blk[r][cp.row_lo[r] + i].data(),
                                                              lengths[cp.row_lo[r] + i]))
                                dead_status |= dist_idx::kStatusProtocol;
                    } else {
                        for (uint32_t done = 0; done < my && !dead_status;) {
                            const uint32_t mr = std::min<uint32_t>(dist_idx::kBlockStageRows, my - done);
                            rank_dead_slices[r]++;
                            // model stage copy D2H of mr rows
                            std::vector<std::array<uint32_t, dist_idx::kTopBlocks>> stage(mr);
                            for (uint32_t i = 0; i < mr; ++i)
                                stage[i] = dev_blk[r][cp.row_lo[r] + done + i];
                            for (uint32_t i = 0; i < mr && !dead_status; ++i) {
                                uint32_t len = mut == 3 ? lengths[cp.row_lo[r] + i]
                                                        : lengths[cp.row_lo[r] + done + i];
                                if (!dist_idx::validate_block_list(stage[i].data(), len))
                                    dead_status |= dist_idx::kStatusProtocol;
                            }
                            done += mr;
                        }
                    }
                }
                uint32_t fstatus = local[r] | (mut == 5 ? 0u : dead_status);
                bool framed = true;
                if (fstatus) {
                    framed = dist_idx::pack_frame(wire, fstatus, my, nullptr, nullptr, fw, words);
                } else {
                    const size_t pitch_mul = dist_idx::stride_words(wire);
                    const size_t pitch = (mut == 7 ? dist_idx::stride_bytes(c.candidates)
                                                   : pitch_mul * 4u);
                    if (my) { // D2D 2D payload scatter
                        for (uint32_t i = 0; i < my; ++i) {
                            unsigned rr = cp.row_lo[r] + i;
                            uint8_t *dst = fb + size_t(i) * pitch;
                            std::memcpy(dst + 4, dev_tok[r][rr].data(), dist_idx::kTopTokens * 4);
                            if (wire) std::memcpy(dst + 4 + dist_idx::kTopTokens * 4,
                                                  dev_blk[r][rr].data(), dist_idx::kTopBlocks * 4);
                        }
                    }
                    if (mut == 6) { // stamp only first row
                        framed = my <= 1 ? dist_idx::stamp_frame_status(wire, my, fw, words) : true;
                        if (my > 1) {
                            if (!fw) framed = false; else fw[0] = 0;
                        }
                    } else if (mut == 8 && !wire) { // wrong stride stamp
                        framed = dist_idx::stamp_frame_status(true, my, fw, words);
                    } else {
                        framed = dist_idx::stamp_frame_status(wire, my, fw, words);
                    }
                }
                if (!framed) { o.ret = 4; return o; }
            }
        }
        // validate each rank, H2D on success
        uint32_t g0 = 0;
        for (uint32_t me = 0; me < W; ++me) {
            std::array<std::vector<uint32_t>, 2> slots;
            dist_idx::PeerOut peers[2]{};
            for (unsigned p = 0; p < 2; ++p) {
                slots[p].assign(dist_idx::kPeerSlotWords, 0);
                peers[p].tokens = slots[p].data();
                peers[p].blocks = wire ? slots[p].data() +
                    size_t(dist_idx::per_rank_cap(true)) * dist_idx::kTopTokens : nullptr;
            }
            uint32_t gs = dist_idx::validate_chunk_frames(
                wire, me, lengths.data(), cp, wirebuf.data(), kGather, peers);
            if (me == 0) g0 = gs;
            else if (gs != g0) o.gstat_rank_agree = false;
            if (gs) continue;
            // cmp frame parity with old pack for status0 live/dead expected layout
            if (candidate) {
                const bool cw = wire;
                for (uint32_t r = 0; r < W; ++r) {
                    const uint32_t my = cp.row_count[r];
                    if (local[r]) continue;
                    std::vector<uint32_t> sc(size_t(my) * (cw ? dist_idx::kLayer20IdWords : dist_idx::kHalfIdWords));
                    std::vector<uint32_t> pk(cp.byte_lengths[r] / 4u, 0);
                    if (my) {
                        for (uint32_t i = 0; i < my; ++i) {
                            std::memcpy(sc.data() + size_t(i) * dist_idx::kTopTokens,
                                        dev_tok[r][cp.row_lo[r] + i].data(), 2048);
                            if (cw) std::memcpy(sc.data() + size_t(my) * dist_idx::kTopTokens +
                                        size_t(i) * dist_idx::kTopBlocks,
                                        dev_blk[r][cp.row_lo[r] + i].data(), 8192);
                        }
                    }
                    if (!dist_idx::pack_frame(cw, 0, my, my ? sc.data() : nullptr,
                                              cw && my ? sc.data() + size_t(my) * dist_idx::kTopTokens : nullptr,
                                              pk.data(), pk.size())) o.wire_parity_ok = false;
                    if (std::memcmp(pk.data(), wirebuf.data() + cp.byte_offsets[r],
                                    cp.byte_lengths[r]) != 0) o.wire_parity_ok = false;
                }
            }
            for (unsigned p = 0; p < 2; ++p) {
                if (!peers[p].row_count) continue;
                uint32_t pr = peers[p].rank, lo = cp.row_lo[pr];
                for (uint32_t i = 0; i < peers[p].row_count; ++i) {
                    dev_tok[me][lo + i] = fresh_tok[lo + i];
                    if (!candidate || wire) dev_blk[me][lo + i] = fresh_blk[lo + i];
                }
            }
        }
        if (g0) {
            o.gstat = g0; o.ret = 7; // HM_ENGINE_E_HIP
            o.fatal = (mut == 9) ? false : (fatal_gpu || (g0 & dist_idx::kStatusProtocol));
            return o;
        }
    }
    o.dead_slices = std::max({rank_dead_slices[0], rank_dead_slices[1], rank_dead_slices[2]});
    if (candidate) o.syncs = nchunks + o.dead_slices;
    else o.syncs = 1u + nchunks + (nchunks > 1 ? nchunks - 1u : 0u);
    o.ret = 0; o.fatal = fatal_gpu;
    auto hfn = [](const uint32_t *p, size_t n) {
        uint64_t h = 1469598103934665603ull;
        for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
        return h;
    };
    for (uint32_t r = 0; r < W; ++r) {
        o.tok_h[r].resize(cnt); o.blk_h[r].resize(cnt);
        for (unsigned i = 0; i < cnt; ++i) {
            o.tok_h[r][i] = hfn(dev_tok[r][i].data(), dev_tok[r][i].size());
            o.blk_h[r][i] = hfn(dev_blk[r][i].data(), dev_blk[r][i].size());
        }
    }
    return o;
}

static StepPlan make_plan(uint32_t E, uint32_t p0, uint32_t rows,
                          std::array<uint32_t, kPrefixTargets - 1> cuts = {},
                          uint32_t prefix = 0, int emit_row = -1, bool spec = false,
                          uint32_t image_rows = 0, uint32_t slot_kind = 1,
                          uint32_t late = 1, size_t nslots = 1) {
    StepPlan p;
    p.slots.resize(nslots);
    p.slots[0].kind = slot_kind;
    p.slots[0].total_prompt_tokens = E;
    p.slots[0].late_flags = late;
    p.slots[0].prefix.target = prefix;
    p.slots[0].prefix.cuts = cuts;
    p.spec_verify = spec ? 1u : 0u;
    p.n_image_rows = image_rows;
    for (uint32_t i = 0; i < rows; ++i) {
        RowPlan rp{};
        rp.seq_id = 5; rp.abs_pos = p0 + i; rp.token_id = 23; rp.kind = 0;
        rp.slot_index = 0; rp.image_embed_row = UINT32_MAX;
        rp.flags = 1u | ((int(i) == emit_row) ? 2u : 0u);
        p.rows.push_back(rp);
    }
    return p;
}

static int failures = 0;
static void req(bool ok, const char *what) {
    if (!ok) { ++failures; if (failures < 25) std::printf("FAIL %s\n", what); }
}

static void test_stamp_parity() {
    std::mt19937 rng(7);
    for (bool cand : {false, true}) {
        for (uint32_t rows : {0u, 1u, 2u, 341u, 426u, 1703u}) {
            const size_t words = rows ? size_t(rows) * dist_idx::stride_words(cand) : 1u;
            std::vector<uint32_t> a(words, 0xA5A5A5A5u), b(words, 0xA5A5A5A5u);
            std::vector<uint32_t> ids(size_t(rows) * dist_idx::id_words(cand));
            for (auto &v : ids) v = rng();
            uint32_t *tok = rows ? ids.data() : nullptr;
            uint32_t *blk = cand && rows ? ids.data() + size_t(rows) * dist_idx::kTopTokens : nullptr;
            if (rows) { // simulate device scatter payload, leaving status words stale
                for (uint32_t i = 0; i < rows; ++i) {
                    std::memcpy(a.data() + size_t(i) * dist_idx::stride_words(cand) + 1,
                                tok + size_t(i) * 512, 512 * 4);
                    if (cand) std::memcpy(a.data() + size_t(i) * dist_idx::stride_words(cand) + 513,
                                          blk + size_t(i) * 2048, 2048 * 4);
                }
            }
            req(dist_idx::pack_frame(cand, 0, rows, tok, blk, b.data(), b.size()), "pack");
            req(dist_idx::stamp_frame_status(cand, rows, a.data(), a.size()), "stamp");
            req(a == b, "stamp == pack status0 incl stale status words");
        }
    }
}

static void test_late_dead_random() {
    for (int it = 0; it < 180; ++it) {
        try {
        uint32_t E = (it % 5 == 0) ? 65536u : (257u + rnd(70000u));
        uint32_t p0 = rnd(E + 1u);
        if (it % 3 == 0) p0 = (p0 / 128u) * 128u;
        uint32_t maxrows = std::min<uint32_t>(8192u, E - p0);
        if (!maxrows) continue;
        uint32_t rows = (it % 7 == 0) ? maxrows : 1u + rnd(maxrows);
        std::array<uint32_t, kPrefixTargets - 1> cuts{};
        uint32_t prev = 0;
        for (auto &cut : cuts) {
            if (rnd(2)) {
                uint32_t v = prev + 128u * (1u + rnd(std::max(1u, (E / 128u) / 8u + 1u)));
                v = (v / 128u) * 128u;
                if (v > prev && v < E) { cut = v; prev = v; }
            }
        }
        uint32_t prefix = rnd(3) ? 0u : (E / 128u) * 128u * rnd(2);
        if (prefix > E) prefix = (E / 128u) * 128u;
        int emit = rnd(5) == 0 ? int(rnd(rows)) : -1;
        bool spec = rnd(11) == 0;
        uint32_t imgs = rnd(13) == 0 ? 1u : 0u;
        uint32_t kind = rnd(17) == 0 ? 0u : 1u;
        uint32_t late = rnd(19) == 0 ? 0u : 1u;
        size_t nslots = rnd(23) == 0 ? 2 : 1;
        auto p = make_plan(E, p0, rows, cuts, prefix, emit, spec, imgs, kind, late, nslots);
        YocoPlan y(p, p0, prefix, true, cuts);
        // sample calls (whole + tiles + deck edges)
        struct Win { unsigned b, n; };
        std::vector<Win> wins = {{0, rows}};
        if (rows > 1) {
            wins.push_back({0, std::max(1u, rows / 2)});
            wins.push_back({std::min(rows - 1, rows / 2), rows - std::min(rows - 1, rows / 2)});
            wins.push_back({0, std::min(rows, 511u)});
            wins.push_back({0, std::min(rows, 512u)});
        }
        for (int w = 0; w < 3; ++w) {
            unsigned b = rnd(rows), n = 1u + rnd(rows - b);
            wins.push_back({b, n});
        }
        for (auto [b, n] : wins) {
            if (!n) continue;
            req(y.late_dead(b, n) == ref_dead(&y, b, n), "late_dead == !live compact spans");
            // also layer24 union must equal union 24/28/32/36
            Call c{}; c.idx_base = b; c.count = n; c.candidates = true; c.cr = 1;
            for (unsigned i = 0; i < n; ++i) c.n = std::max(c.n, p.rows[b+i].abs_pos + 1u);
            auto base = simulate(p, &y, c, false);
            auto cand = simulate(p, &y, c, true);
            req(base.ret == cand.ret && base.fatal == cand.fatal && base.gstat == cand.gstat,
                "valid call status parity");
            req(base.wire == true, "base wire full");
            req(cand.wire == !y.late_dead(b, n), "cand wire decision");
            req(cand.wire_parity_ok, "live direct frame byte parity");
            // compare final state, allow stale only on (dead && me!=owner)
            for (uint32_t me = 0; me < W; ++me) {
                for (unsigned i = 0; i < n; ++i) {
                    if (cand.tok_h[me][i] != base.tok_h[me][i]) req(false, "tok parity");
                    const bool live = row_live_compact(&y, b + i);
                    const uint32_t owner = (i < boundary(n,1)) ? 0u : (i < boundary(n,2) ? 1u : 2u);
                    if (live || me == owner) {
                        if (cand.blk_h[me][i] != base.blk_h[me][i]) req(false, "live/owner block parity");
                    }
                }
            }
        }
        } catch (const std::bad_alloc &e) {
            std::printf("bad_alloc it=%d failures=%d\n", it, failures);
            std::fflush(stdout);
            throw;
        }
    }
}

static void check_fault(const StepPlan &p, const YocoPlan *y, Call c, const char *tag, bool cand_should_ok = false) {
    auto b = simulate(p, y, c, false);
    auto q = simulate(p, y, c, true);
    if (cand_should_ok) {
        req(b.ret == 7 && q.ret == 0, tag);
        return;
    }
    req(b.ret == 7 && q.ret == 7, tag);
    req(b.gstat == q.gstat, tag);
    req(b.fatal == q.fatal, tag);
    req(b.gstat_rank_agree && q.gstat_rank_agree, tag);
    for (uint32_t r = 0; r < W; ++r) req(b.local[r] == q.local[r], tag);
}

static void test_faults_and_edges() {
    // Long cold prompt E=65536, dead range p0=32768 len4096 (all < begin24=63488).
    std::array<uint32_t, kPrefixTargets - 1> nocuts{};
    auto pd = make_plan(65536, 32768, 4096);
    YocoPlan yd(pd, 32768, 0, true, nocuts);
    req(yd.active() && yd.late_dead(0, 4096), "target dead plan");
    // valid dead; multi-slice val rank0 owns 1366 => 4 slices
    {
        Call c{}; c.idx_base = 0; c.count = 4096; c.candidates = true;
        auto q = simulate(pd, &yd, c, true);
        auto b = simulate(pd, &yd, c, false);
        req(q.ret == 0 && b.ret == 0, "dead valid");
        req(q.dead_slices == 4 && b.chunks == 5 && q.chunks == 1, "dead chunk/slice counts");
        // wire byte saving 5 full chunks vs 1 half chunk: count exact
        req(b.wire_bytes == 4096ull * 10244ull && q.wire_bytes == 4096ull * 2052ull,
            "dead wire bytes 52.4? vs 8.4MB");
    }
    // faults on owner rank rows across slices
    for (int kind : {1, 2, 3, 4}) {
        Call c{}; c.idx_base = 0; c.count = 4096; c.f.blk_rank = 0; c.f.blk_row = 500; c.f.blk_kind = kind;
        check_fault(pd, &yd, c, "dead bad block slice2");
    }
    { Call c{}; c.idx_base=0;c.count=4096;c.f.blk_rank=2;c.f.blk_row=4095;c.f.blk_kind=3; check_fault(pd,&yd,c,"dead bad pin last row"); }
    { Call c{}; c.idx_base=0;c.count=4096;c.f.tok_rank=1;c.f.tok_row=1500; check_fault(pd,&yd,c,"dead bad token"); }
    { Call c{}; c.idx_base=0;c.count=4096;c.f.page_bad_rank=2; check_fault(pd,&yd,c,"dead bad page rank2"); }
    { Call c{}; c.idx_base=0;c.count=4096;c.f.raw_err[0]=3; check_fault(pd,&yd,c,"dead nonfinite"); }
    { Call c{}; c.idx_base=0;c.count=4096;c.f.raw_err[1]=1; check_fault(pd,&yd,c,"dead invalid arg"); }
    { Call c{}; c.idx_base=0;c.count=4096;c.f.raw_err[2]=99; check_fault(pd,&yd,c,"dead unknown raw err"); }
    // mixed live/dead call straddling layer24 cone: E65536 begin24=63488, call 62000..66000-ish but <=E
    {
        // rows 62000..65536 (3536), last 2048 live -> whole call full wire
        auto pm = make_plan(65536, 62000, 3536);
        YocoPlan ym(pm, 62000, 0, true, nocuts);
        Call c{}; c.idx_base=0;c.count=3536;c.candidates=true;
        auto b = simulate(pm,&ym,c,false), q=simulate(pm,&ym,c,true);
        req(q.wire && q.wire_parity_ok && q.ret==0 && b.chunks==q.chunks, "straddle live feeds all blocks");
        // live chunks cap 341: owned 1179 -> 4 chunks
        req(b.chunks==4 && q.chunks==4, "straddle chunks");
    }
    // empty trailing slice: E=65536 p0=28000 count=5110 all dead (end33110)
    {
        auto pe = make_plan(65536, 28000, 5110);
        YocoPlan ye(pe, 28000, 0, true, nocuts);
        req(ye.late_dead(0,5110), "empty trailing dead plan");
        Call c{}; c.idx_base=0;c.count=5110;c.candidates=true;
        auto b=simulate(pe,&ye,c,false), q=simulate(pe,&ye,c,true);
        req(b.ret==0 && q.ret==0 && q.chunks==2 && b.chunks==5, "5110 chunk counts");
        // chunk1 rank0 1 row; rank1/rank2 empty. Fault rank1 empty slice local status page.
        Call f=c; f.f.page_bad_rank=1; check_fault(pe,&ye,f,"5110 empty slice page fault");
        // valid bad block owner rank0 row 5109 (chunk1)
        Call g=c; g.f.blk_rank=2; g.f.blk_row=5109; g.f.blk_kind=3; check_fault(pe,&ye,g,"5110 last row bad pin");
        // valid bad block rank1 row 1703 (chunk1 empty for other, but rank1 owns 1703 in chunk0) slice
        Call h=c; h.f.blk_rank=0; h.f.blk_row=1703; h.f.blk_kind=1; check_fault(pe,&ye,h,"5110 block order");
    }
    // live catch rate: wrong length on valid rows after slice1 catches mut3
    // non-candidate half stride direct parity
    {
        auto p2 = make_plan(65536, 32768, 4096);
        YocoPlan y2(p2, 32768, 0, true, nocuts);
        Call c{}; c.idx_base=0;c.count=4096;c.candidates=false;c.cr=2;c.n=40000;
        auto b=simulate(p2,&y2,c,false), q=simulate(p2,&y2,c,true);
        req(b.ret==0&&q.ret==0&&q.wire_parity_ok&&q.chunks==1,"half stride direct live");
        Call f=c; f.f.tok_rank=2; f.f.tok_row=2731; check_fault(p2,&y2,f,"half bad tok");
    }
    // cuts/prefix/emit liveness: endpoints keep windows live; calls dead between
    {
        std::array<uint32_t, kPrefixTargets - 1> cuts{};
        cuts[0] = 16384; cuts[1] = 32768; cuts[2] = 49152;
        uint32_t E=65536, p0=0, rows=65536;
        auto pc = make_plan(E,p0,rows,cuts,65536,65535);
        YocoPlan yc(pc,p0,65536,true,cuts);
        req(yc.active(), "cuts plan active");
        // rows around each cut-2048..cut live; gap dead
        for (uint32_t cut : {16384u,32768u,49152u,65536u}) {
            Call c; c.idx_base=cut-2048; c.count=512; c.candidates=true;
            auto b=simulate(pc,&yc,c,false), q=simulate(pc,&yc,c,true);
            bool expect_live = !yc.late_dead(cut-2048,512);
            // first 512 of cone is actually live at layer24 (kv_only window is before full; full=cut-2048)
            req(expect_live, "cut cone call live");
            req(q.wire && q.wire_parity_ok && q.ret==0 && b.ret==0, "cut cone parity");
        }
        // explicit gap [8192,8704) dead? cut16384 begin24=14336, cut32768 begin=30720,
        // cut49152 begin=47104, total65536 begin63488; 8192 is outside all.
        Call gap; gap.idx_base=8192; gap.count=512; gap.candidates=true;
        req(yc.late_dead(8192,512), "gap dead");
        auto gb=simulate(pc,&yc,gap,false), gq=simulate(pc,&yc,gap,true);
        req(gq.ret==0&&gb.ret==0&&!gq.wire&&gq.wire_bytes==512ull*2052ull,"gap dead wire");
        // call ending exactly at begin24(16384)=14336: positions [13824,14336) should be dead
        Call edge; edge.idx_base=14336-512; edge.count=512; edge.candidates=true;
        req(yc.late_dead(14336-512,512), "edge before cone dead");
        // fault at slice boundary row 426 owner rank2? rank2 owns 341 rows only in 512; use 4096
    }
    // defaults/reachability gate: Yoco inactive for decode/multi-run/spec/image/late0/noint
    {
        auto pc = make_plan(65536,32768,4096);
        YocoPlan y0(pc,32768,0,false,nocuts);
        req(!y0.active() && !y0.late_dead(0,4096), "yoco disabled -> no dead");
        Call c; c.idx_base=0;c.count=4096;
        auto q=simulate(pc,&y0,c,true);
        req(q.wire && q.chunks==5,"disabled keeps full"); // since ref_dead returns false? wait ref_dead returns false when !active => wire=true, chunks5
        for (int m=0;m<5;++m) {
            auto p = pc;
            if (m==0) p.slots[0].kind=0;
            if (m==1) p.slots[0].late_flags=0;
            if (m==2) { p.slots.emplace_back(); }
            if (m==3) p.spec_verify=1;
            if (m==4) p.n_image_rows=1;
            YocoPlan y(p,32768,0,true,nocuts);
            req(!y.active(), "gate disables yoco mode");
        }
    }
    // mutation discrimination: each mutant must differ on at least one scenario
    auto run_mut = [&](int mut) {
        int diffs = 0;
        // dead multi-slice fault + valid (catches 3,4,5,6,7,8)
        {
            Call c{}; c.idx_base=0;c.count=4096;c.candidates=true;
            auto b=simulate(pd,&yd,c,false), q=simulate(pd,&yd,c,true,mut);
            if (b.ret!=q.ret || !q.wire_parity_ok) ++diffs;
            Call f=c; f.f.blk_rank=0; f.f.blk_row=500; f.f.blk_kind=3;
            auto bf=simulate(pd,&yd,f,false), qf=simulate(pd,&yd,f,true,mut);
            if (bf.ret!=qf.ret || bf.gstat!=qf.gstat || bf.fatal!=qf.fatal) ++diffs;
        }
        // dead valid (catches 3 wrong lengths; mut3 likely rejects valid)
        {
            Call c{}; c.idx_base=0;c.count=4096;c.candidates=true;
            auto b=simulate(pd,&yd,c,false), q=simulate(pd,&yd,c,true,mut);
            if (b.ret!=q.ret) ++diffs; // mut3 returns fail
        }
        // layer24 vs28 (catches 1)
        {
            Call c{}; c.idx_base=0;c.count=512;c.candidates=true;
            Call ccx{}; ccx.idx_base=0; ccx.count=512; ccx.candidates=true;
            auto base=simulate(pd,&yd,ccx,false);
            auto refq=simulate(pd,&yd,ccx,true);
            auto mq=simulate(pd,&yd,ccx,true,mut);
            if (mq.wire != refq.wire || mq.ret != refq.ret) ++diffs;
            // targeted E65536 call [63488,64000) is live at 24 but dead at 28
            auto pq=make_plan(65536,63488,512); YocoPlan yq(pq,63488,0,true,nocuts);
            Call cc; cc.idx_base=0;cc.count=512;cc.candidates=true;
            auto rb=simulate(pq,&yq,cc,false), rq=simulate(pq,&yq,cc,true), rm=simulate(pq,&yq,cc,true,mut);
            if (rm.wire != rq.wire || (rq.ret==0 && rm.ret!=0)) ++diffs;
        }
        // boundary (catches 2): call ending at begin24
        {
            auto pb=make_plan(65536,61440,2048); YocoPlan yb(pb,61440,0,true,nocuts); // end 63488=begin24
            Call cc; cc.idx_base=0;cc.count=2048;cc.candidates=true;
            auto rq=simulate(pb,&yb,cc,true), rm=simulate(pb,&yb,cc,true,mut);
            if (rm.wire != rq.wire) ++diffs;
        }
        // multi rank page/nonfinite (catches 5 on status, 0 on local)
        {
            Call f{}; f.idx_base=0;f.count=4096;f.f.page_bad_rank=1;
            auto b=simulate(pd,&yd,f,false), q=simulate(pd,&yd,f,true,mut);
            if (q.gstat!=b.gstat) ++diffs;
        }
        return diffs;
    };
    // baseline exact also internal check
    req(run_mut(0) == 0, "baseline mut0 zero diffs");
    for (int mut = 1; mut <= 8; ++mut) {
        int d = run_mut(mut);
        std::printf("mutant %d diffs=%d\n", mut, d);
        req(d > 0, "mutant caught");
    }
}

static void report_scenarios() {
    // Concrete exposure: E=409647 prompt, 4096-row steps, layer24 cone 2048 per endpoint.
    // total endpoint = 409647 (aligned page 409600-2048=407552); all steps <=407552 dead.
    auto p = make_plan(409647, 0, 4096);
    YocoPlan y(p, 0, 0, true, {});
    uint64_t full=0, half=0; unsigned dsteps=0, lsteps=0;
    uint64_t dbytes=0, lbytes=0;
    for (uint32_t s = 0; s < 409647; s += 4096) {
        uint32_t n = std::min<uint32_t>(4096, 409647 - s);
        auto pp = make_plan(409647, s, n); YocoPlan yy(pp, s, 0, true, {});
        bool dead = yy.late_dead(0, n);
        Call c; c.idx_base=0;c.count=n;c.candidates=true;
        auto b=simulate(pp,&yy,c,false), q=simulate(pp,&yy,c,true);
        if (dead) { ++dsteps; dbytes += b.wire_bytes - q.wire_bytes; }
        else { ++lsteps; lbytes += b.wire_bytes; }
        full += b.wire_bytes; half += q.wire_bytes;
    }
    std::printf("scenario E=409647 step4096: dead_steps=%u live_steps=%u wire_base=%llu wire_cand=%llu saved=%llu (%.1f%%)\n",
        dsteps, lsteps, (unsigned long long)full, (unsigned long long)half,
        (unsigned long long)(full-half), 100.0 * double(full-half)/double(full));
    // exact 4096 dead row call metrics
    auto pd = make_plan(65536,32768,4096); YocoPlan yd(pd,32768,0,true,{});
    Call c; c.idx_base=0;c.count=4096;c.candidates=true;
    auto b=simulate(pd,&yd,c,false), q=simulate(pd,&yd,c,true);
    std::printf("call4096 dead: base chunks=%u syncs=%u wire=%llu | cand chunks=%u dead_slices=%u syncs=%u wire=%llu\n",
        b.chunks,b.syncs,(unsigned long long)b.wire_bytes,q.chunks,q.dead_slices,q.syncs,(unsigned long long)q.wire_bytes);
    // live 4096 call: base vs cand
    auto pl = make_plan(65536,63488,2048); YocoPlan yl(pl,63488,0,true,{});
    Call cl; cl.idx_base=0;cl.count=2048;cl.candidates=true;
    auto lb=simulate(pl,&yl,cl,false), lq=simulate(pl,&yl,cl,true);
    std::printf("call2048 live: base chunks=%u syncs=%u wire=%llu | cand chunks=%u syncs=%u wire=%llu parity=%d\n",
        lb.chunks,lb.syncs,(unsigned long long)lb.wire_bytes,lq.chunks,lq.syncs,(unsigned long long)lq.wire_bytes,int(lq.wire_parity_ok));
}

int main() {
    test_stamp_parity();
    std::printf("stamp parity done failures=%d\n", failures);
    test_late_dead_random();
    std::printf("late_dead/differential random done failures=%d\n", failures);
    test_faults_and_edges();
    std::printf("faults/edges/mutants done failures=%d\n", failures);
    report_scenarios();
    std::printf("TOTAL_FAILURES=%d\n", failures);
    return failures ? 1 : 0;
}
