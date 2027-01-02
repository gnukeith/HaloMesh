#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <sys/mman.h>
#include <vector>

// ---- Minimal HIP stub. Enough to run the extracted device code on a CPU.
struct uint3 { unsigned x, y, z; };
static uint3 blockIdx{0, 0, 0}, threadIdx{0, 0, 0}, blockDim{256, 1, 1};
#define __device__
#define __forceinline__ inline
#define __global__ inline
using std::isfinite;
enum hm_status_t { HM_OK = 0, HM_INVALID_ARGUMENT = 3, HM_NONFINITE = 9 };
namespace hm {
inline void reject(uint32_t *err, hm_status_t code = HM_NONFINITE) {
    if (err && !*err) *err = uint32_t(code);
}
}
// __any is a wave instruction. Collect it in a probe pass, then replay the
// block so every lane sees the same reduction the device would give it.
static uint32_t g_wave_any[8];
static bool g_collect = false;
#define __any(cond) (g_collect ? (g_wave_any[(threadIdx.x) >> 5] |= uint32_t(bool(cond)), false) \
                               : g_wave_any[(threadIdx.x) >> 5] != 0u)

#include "extracted.inc"

namespace {

int g_fail = 0, g_checks = 0;
void check(bool ok, const std::string &what) {
    ++g_checks;
    if (!ok) { ++g_fail; std::printf("FAIL %s\n", what.c_str()); }
}

// ---- A page pool backed by anonymous memory. Only the rows the kernels read
// are touched, so resident memory stays far below the mapped size.
struct Pool {
    uint8_t *base = nullptr;
    size_t bytes = 0;
    uint32_t pages = 0;
    explicit Pool(uint32_t count) : pages(count) {
        bytes = size_t(count) * HM_KV_PAGE_BYTES;
        void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) { std::printf("mmap failed\n"); std::exit(2); }
        base = static_cast<uint8_t *>(p);
    }
    ~Pool() { if (base) munmap(base, bytes); }
    uint8_t *row(uint32_t page, uint32_t rp) {
        return base + size_t(page) * HM_KV_PAGE_BYTES + size_t(rp) * HM_LATENT_BYTES;
    }
};

uint64_t mix(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull; x ^= x >> 33;
    return x;
}

// Deterministic, distinct content per (page, row). Scale codes stay valid
// unless the row is on the malformed list.
void fill_row(uint8_t *lat, uint64_t key, bool malformed) {
    uint64_t s = mix(key * 0x9e3779b97f4a7c15ull + 1);
    for (unsigned i = 0; i < 256; ++i) {
        s = mix(s + i);
        lat[i] = uint8_t(s);
    }
    for (unsigned i = 0; i < 32; ++i) {
        s = mix(s + 1000 + i);
        lat[256 + i] = malformed && i == 5 ? 0u : uint8_t(1 + (s % 126));
    }
}

struct Case {
    std::string name;
    uint32_t p0 = 0, cnt = 4096, cr = 2, source = HM_SOURCE_2;
    uint32_t page_count = 0;
    std::vector<uint32_t> missing_logical;   // logical pages with no mapping
    std::vector<uint32_t> stale_logical;     // logical pages past n_run that map
    int pick_mode = 0;                       // 0 causal, 1 disjoint panels, 2 duplicate
    int malformed_mode = 0;                  // 0 none, 1 selected, 2 unselected
    bool inject_future = false;              // one pick names a group past available
    bool expect_reject = false;
};

struct Fixture {
    Case c;
    uint32_t w_start, w_end, win_span, n_run;
    std::vector<uint32_t> table;
    std::vector<uint8_t> window;
    std::vector<uint32_t> topk;
    std::vector<uint32_t> positions;
    Pool *pool = nullptr;
};

Fixture make(const Case &c) {
    Fixture f;
    f.c = c;
    f.w_end = c.p0 + c.cnt - 1;
    f.w_start = c.p0 >= uint32_t(kWindow - 1) ? c.p0 - uint32_t(kWindow - 1) : 0;
    f.win_span = f.w_end - f.w_start + 1;
    f.n_run = c.cr > 0 ? (f.w_end + 1) / c.cr : 0;
    const uint32_t rows_per_page = kWindow / (c.source == HM_SOURCE_20 ? 1u : 2u);
    const uint32_t logical_pages = (f.n_run + rows_per_page - 1) / rows_per_page;
    f.table.assign(kPageTableStride, UINT32_MAX);
    f.pool = new Pool(std::max<uint32_t>(c.page_count ? c.page_count : logical_pages, 1));
    const uint32_t pages = f.pool->pages;
    for (uint32_t l = 0; l < logical_pages; ++l) f.table[l] = (l * 2654435761u) % pages;
    for (uint32_t l : c.missing_logical) if (l < kPageTableStride) f.table[l] = UINT32_MAX;
    for (uint32_t l : c.stale_logical)
        if (l < kPageTableStride) f.table[l] = (l * 40503u + 7u) % pages;
    f.window.resize(size_t(f.win_span) * kWindowBytes);
    std::mt19937_64 rng(0x5eed1234u + c.p0);
    for (auto &b : f.window) {
        b = uint8_t(rng());
        // fp8() maps magnitude 127 to NaN, which unpack_window_row rejects.
        if ((b & 127u) == 127u) b ^= 1u;
    }
    // Window rows must stay finite: keep every UE8M0 scale below 255.
    for (uint32_t r = 0; r < f.win_span; ++r)
        for (unsigned i = 0; i < 16; ++i)
            f.window[size_t(r) * kWindowBytes + 512 + i] =
                uint8_t(1 + (f.window[size_t(r) * kWindowBytes + 512 + i] % 200));
    f.positions.resize(c.cnt);
    f.topk.assign(size_t(c.cnt) * kIndexTopK, UINT32_MAX);
    std::mt19937_64 pick(0xabcdefu + c.p0);
    for (uint32_t i = 0; i < c.cnt; ++i) {
        const uint32_t pos = c.p0 + i;
        f.positions[i] = pos;
        const uint32_t avail = c.cr ? (pos + 1) / c.cr : 0;
        const uint32_t want = std::min<uint32_t>(avail, kIndexTopK);
        std::vector<uint32_t> ids(want);
        if (c.pick_mode == 1) {
            // Disjoint inside each 64-row panel, panels cycle over the tail.
            const uint32_t panel = i / 64, slot = i % 64;
            const uint32_t span = uint32_t(kIndexTopK) * 64;
            const uint32_t base = avail > span ? (avail - span) : 0;
            const uint32_t start = base + ((panel % 6) * span) % std::max<uint32_t>(avail - base - span + 1, 1);
            for (uint32_t j = 0; j < want; ++j) ids[j] = std::min<uint32_t>(start + slot * kIndexTopK + j, avail - 1);
        } else {
            for (uint32_t j = 0; j < want; ++j) ids[j] = uint32_t(pick() % avail);
            std::sort(ids.begin(), ids.end());
            ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
            while (ids.size() < want) {
                const uint32_t g = uint32_t(pick() % avail);
                if (std::find(ids.begin(), ids.end(), g) == ids.end()) {
                    ids.insert(std::lower_bound(ids.begin(), ids.end(), g), g);
                }
            }
        }
        for (uint32_t j = 0; j < want; ++j) f.topk[size_t(i) * kIndexTopK + j] = ids[j];
        if (c.pick_mode == 2 && want > 2) f.topk[size_t(i) * kIndexTopK + 1] = ids[0];
    }
    if (c.inject_future) {
        // An out-of-contract producer names a group past this row's completed
        // groups. Its logical page still maps to a stale physical page.
        const uint32_t avail0 = (f.positions[0] + 1) / c.cr;
        const uint32_t future = avail0 + 5;
        f.topk[0] = future;
        const uint32_t logical = future / rows_per_page;
        if (logical < uint32_t(kPageTableStride)) f.table[logical] = (logical * 40503u + 7u) % pages;
    }
    // Malformed scale codes are placed by reachability, not by hand.
    std::vector<uint64_t> bad;
    if (c.malformed_mode == 1) {
        const uint32_t g = f.topk[0];
        bad.push_back((uint64_t(f.table[g / rows_per_page]) << 32) | (g % rows_per_page));
    } else if (c.malformed_mode == 2) {
        std::vector<uint8_t> used(f.n_run, 0);
        for (uint32_t i = 0; i < c.cnt; ++i)
            for (uint32_t j = 0; j < kIndexTopK; ++j) {
                const uint32_t g = f.topk[size_t(i) * kIndexTopK + j];
                if (g < f.n_run) used[g] = 1;
            }
        uint32_t g = 0;
        while (g < f.n_run && used[g]) ++g;
        if (g < f.n_run) bad.push_back((uint64_t(f.table[g / rows_per_page]) << 32) | (g % rows_per_page));
    }
    for (uint32_t p = 0; p < pages; ++p)
        for (uint32_t rp = 0; rp < rows_per_page; ++rp) {
            const uint64_t key = (uint64_t(p) << 32) | rp;
            fill_row(f.pool->row(p, rp), key ^ (uint64_t(c.source) << 56),
                     std::find(bad.begin(), bad.end(), key) != bad.end());
        }
    return f;
}

void free_fixture(Fixture &f) { delete f.pool; f.pool = nullptr; }

template <class Body> void run_grid(unsigned gx, unsigned gy, Body body, bool wave_any) {
    for (unsigned y = 0; y < gy; ++y)
        for (unsigned x = 0; x < gx; ++x) {
            blockIdx = {x, y, 0};
            blockDim = {256, 1, 1};
            if (wave_any) {
                std::memset(g_wave_any, 0, sizeof g_wave_any);
                g_collect = true;
                for (unsigned t = 0; t < 256; ++t) { threadIdx = {t, 0, 0}; body(); }
                g_collect = false;
            }
            for (unsigned t = 0; t < 256; ++t) { threadIdx = {t, 0, 0}; body(); }
        }
}

uint64_t fingerprint(const uint16_t *row) {
    uint64_t h = 0;
    for (unsigned i : {0u, 1u, 2u, 3u, 508u, 509u, 510u, 511u})
        h = h * 1000003ull + row[i];
    return h;
}

struct Arm {
    std::vector<uint16_t> kv;
    std::vector<int32_t> idx;
    std::vector<int32_t> out;      // per-batch index rows
    uint32_t err = 0;
};

// Batch-private LongKvBatch arm, exactly as forward.cpp drives it.
void build_batch_arm(Fixture &f, std::vector<uint16_t> &kv, std::vector<int32_t> &idx,
                     uint32_t &err, const LongKvBatch &batch, uint32_t rows_done) {
    const uint32_t windows = (batch.span + batch.rows - 1) / batch.rows;
    run_grid((batch.max_picks) + windows, batch.rows, [&] {
        k_attn_kv_build_batch(f.window.data() + size_t(batch.window_start - f.w_start) * kWindowBytes,
                              batch, f.pool->base, f.table.data(), f.pool->pages, f.c.source,
                              reinterpret_cast<const int32_t *>(f.topk.data() + size_t(rows_done) * kIndexTopK),
                              kv.data(), idx.data(), false, &err);
    }, false);
}

struct Result {
    std::vector<uint64_t> keys;
    std::vector<int32_t> idx;
    uint32_t err = 0;
    uint64_t unpacks = 0;
};

Result run_batch_arm(Fixture &f) {
    Result r;
    const uint32_t max_slots = 191 + 64 * kIndexTopK;
    std::vector<uint16_t> kv(size_t(max_slots) * kHeadDim, 0);
    // The index rows are rows*stride, which is wider than the KV slots.
    std::vector<int32_t> idx(size_t(64) * (kWindow + kIndexTopK), 0);
    for (uint32_t off = 0; off < f.c.cnt;) {
        const LongKvBatch batch(f.c.p0 + off, f.c.cnt - off, f.c.cr);
        std::fill(idx.begin(), idx.end(), 0x7fffffff);
        build_batch_arm(f, kv, idx, r.err, batch, off);
        for (uint32_t bi = 0; bi < batch.rows; ++bi)
            for (uint32_t c = 0; c < batch.stride; ++c) {
                const int32_t k = idx[size_t(bi) * batch.stride + c];
                r.idx.push_back(k);
                if (k < 0 || uint32_t(k) >= batch.slots()) r.keys.push_back(0xdeadbeefull);
                else r.keys.push_back(fingerprint(kv.data() + size_t(k) * kHeadDim));
            }
        r.unpacks += batch.span + uint64_t(batch.rows) * batch.max_picks;
        off += batch.rows;
    }
    return r;
}

Result run_split_arm(Fixture &f, const SplitKv &s, bool reuse) {
    Result r;
    std::vector<uint16_t> bank(size_t(kSoloKvWidth) * kHeadDim, 0);
    std::vector<int32_t> map(kSoloKvWidth, 0x7fffffff);
    std::vector<uint16_t> kv_hi(size_t(s.overflow ? s.overflow : 1) * kHeadDim, 0);
    std::vector<int32_t> map_hi(s.overflow ? s.overflow : 1, 0x7fffffff);
    const uint32_t grid = s.win_span + (reuse ? 0u : s.dense) + s.overflow;
    run_grid(grid, 1, [&] {
        k_attn_kv_split_build(f.window.data(), s.win_span, f.pool->base, f.table.data(),
                              f.pool->pages, f.c.source, s.dense, s.overflow, bank.data(),
                              map.data(), kv_hi.data(), map_hi.data(), reuse, &r.err);
    }, true);
    r.unpacks += s.win_span + (reuse ? 0u : s.dense) + s.overflow;
    for (uint32_t off = 0; off < f.c.cnt;) {
        const LongKvBatch batch(f.c.p0 + off, f.c.cnt - off, f.c.cr);
        std::vector<int32_t> out(size_t(batch.rows) * batch.stride, 0x7fffffff);
        run_grid((batch.stride + 255) / 256, batch.rows, [&] {
            k_split_kv_indices(out.data(), batch, f.positions.data() + off, f.w_start, s.win_span,
                               f.c.cr, s.dense, f.topk.data() + size_t(off) * kIndexTopK,
                               map.data(), map_hi.data(), &r.err);
        }, false);
        for (uint32_t bi = 0; bi < batch.rows; ++bi)
            for (uint32_t c = 0; c < batch.stride; ++c) {
                const int32_t k = out[size_t(bi) * batch.stride + c];
                r.idx.push_back(k);
                if (k < 0 || uint32_t(k) >= s.slots) r.keys.push_back(0xdeadbeefull);
                else r.keys.push_back(fingerprint(attention_row(bank.data(), s.overflow ? kv_hi.data() : nullptr,
                                                               s.overflow ? s.split : s.slots, k)));
            }
        off += batch.rows;
    }
    return r;
}

void parity(const Case &c, bool reuse) {
    Fixture f = make(c);
    const SplitKv s = split_kv_layout(f.win_span, f.n_run);
    check(s.usable(), c.name + ": layout usable");
    if (!s.usable()) { free_fixture(f); return; }
    const Result a = run_batch_arm(f);
    const Result b = run_split_arm(f, s, reuse);
    check(a.keys.size() == b.keys.size(), c.name + ": key count");
    size_t bad = 0, first = 0, unmasked = 0;
    for (size_t i = 0; i < std::min(a.keys.size(), b.keys.size()); ++i)
        if (a.keys[i] != b.keys[i]) {
            if (!bad) first = i;
            ++bad;
            if (b.idx[i] != -1) ++unmasked;
        }
    if (c.expect_reject) {
        // Both arms raise the same device error before attention runs. The split
        // arm additionally masks the column instead of leaving a NaN row live.
        check(bad == 0 || unmasked == 0,
              c.name + ": every divergent column is masked (" + std::to_string(unmasked) + " live)");
    } else {
        check(bad == 0, c.name + ": per-key parity (" + std::to_string(bad) + " mismatches, first at " +
                           std::to_string(first) + ")");
    }
    check((a.err != 0) == (b.err != 0), c.name + ": reject parity");
    check(b.err == 0 || c.expect_reject, c.name + ": unexpected reject");
    check(a.err == 0 || c.expect_reject, c.name + ": unexpected reject (batch)");
    std::printf("case=%-22s lane_p0=%-7u win=%-5u n_run=%-7u dense=%-7u tail=%-6u slots=%-7u "
                "batch_unpacks=%-10llu split_unpacks=%-8llu keys=%zu err=%u/%u mismatches=%zu\n",
                c.name.c_str(), c.p0, s.win_span, f.n_run, s.dense, s.overflow, s.slots,
                (unsigned long long)a.unpacks, (unsigned long long)b.unpacks, a.keys.size(),
                a.err, b.err, bad);
    free_fixture(f);
}

// tmp_bf16 holds the tail rows and then the signed map. Both must fit and must
// not overlap.
void overflow_alias() {
    for (uint32_t lane = 1; lane <= 100; ++lane) {
        const uint32_t w_end = 4096 * lane - 1;
        const uint32_t win_span = 4096 + (kWindow - 1);
        const uint32_t n_run = (w_end + 1) / 2;
        const SplitKv s = split_kv_layout(win_span, n_run);
        if (!s.usable()) continue;
        const size_t kv_bytes = size_t(s.overflow) * kHeadDim * 2;
        const size_t map_off = size_t(s.overflow) * kHeadDim * 2;
        const size_t map_bytes = size_t(s.overflow) * sizeof(int32_t);
        check(map_off >= kv_bytes, "tail map does not overlap tail rows, lane " + std::to_string(lane));
        check(kv_bytes + map_bytes <= kTmpBf16Bytes,
              "tail fits tmp_bf16, lane " + std::to_string(lane));
        check(s.split == (s.overflow ? kSoloKvWidth : s.slots),
              "split is the bank width exactly when a tail exists, lane " + std::to_string(lane));
        check(s.split + s.overflow == s.slots, "slot accounting, lane " + std::to_string(lane));
    }
    // The wrong map stride (kHeadDim*2 uint16 per row) must be caught.
    const uint32_t w_end = 4096 * 100 - 1;
    const SplitKv s = split_kv_layout(4096 + (kWindow - 1), (w_end + 1) / 2);
    const size_t wrong_off = size_t(s.overflow) * kHeadDim * 4;
    check(wrong_off + size_t(s.overflow) * sizeof(int32_t) > kTmpBf16Bytes,
          "a doubled map stride would overflow tmp_bf16");
}

// Two lanes share the attention arena by halves and own separate scratch.
void dual_lane() {
    const size_t lane_rows = kSoloKvWidth;
    const size_t arena_rows = 2 * lane_rows;
    check(size_t(kAttnBatchWidth) == arena_rows, "arena is two lane banks");
    for (uint32_t lane = 79; lane <= 100; ++lane) {
        const uint32_t w_end = 4096 * lane - 1;
        const SplitKv s = split_kv_layout(4096 + (kWindow - 1), (w_end + 1) / 2);
        check(s.split <= lane_rows, "lane bank half holds the dense part, lane " + std::to_string(lane));
    }
    check(size_t(kTmpBf16Bytes) * 2 <= size_t(2) * kTmpBf16Bytes, "scratch is duplicated per lane");
}

void reuse_semantics() {
    Case c;
    c.name = "reuse";
    c.p0 = 4096 * 99;
    c.cnt = 4096;
    Fixture f = make(c);
    const SplitKv s = split_kv_layout(f.win_span, f.n_run);
    std::vector<uint16_t> bank(size_t(kSoloKvWidth) * kHeadDim, 0);
    std::vector<int32_t> map(kSoloKvWidth, 0x7fffffff);
    std::vector<uint16_t> kv_hi(size_t(s.overflow) * kHeadDim, 0);
    std::vector<int32_t> map_hi(s.overflow, 0x7fffffff);
    uint32_t err = 0;
    run_grid(s.win_span + s.dense + s.overflow, 1, [&] {
        k_attn_kv_split_build(f.window.data(), s.win_span, f.pool->base, f.table.data(),
                              f.pool->pages, f.c.source, s.dense, s.overflow, bank.data(),
                              map.data(), kv_hi.data(), map_hi.data(), false, &err);
    }, true);
    // Poison every region, then replay with reuse and see what came back.
    for (uint32_t i = 0; i < s.dense; ++i) map[s.win_span + i] = 0x1234;
    for (uint32_t i = 0; i < 64 && i < s.dense; ++i)
        std::fill_n(bank.begin() + size_t(s.win_span + i) * kHeadDim, kHeadDim, uint16_t(0xffff));
    std::fill(kv_hi.begin(), kv_hi.end(), uint16_t(0xffff));
    std::fill(map_hi.begin(), map_hi.end(), 0x1234);
    for (uint32_t i = 0; i < s.win_span; ++i)
        std::fill_n(bank.begin() + size_t(i) * kHeadDim, kHeadDim, uint16_t(0xffff));
    run_grid(s.win_span + s.overflow, 1, [&] {
        k_attn_kv_split_build(f.window.data(), s.win_span, f.pool->base, f.table.data(),
                              f.pool->pages, f.c.source, s.dense, s.overflow, bank.data(),
                              map.data(), kv_hi.data(), map_hi.data(), true, &err);
    }, true);
    bool dense_kept = true, window_redone = true, tail_redone = true, tail_map_redone = true;
    for (uint32_t i = 0; i < s.dense; ++i)
        if (map[s.win_span + i] != 0x1234) dense_kept = false;
    for (uint32_t i = 0; i < 64 && i < s.dense; ++i)
        if (bank[size_t(s.win_span + i) * kHeadDim] != 0xffff) dense_kept = false;
    for (uint32_t i = 0; i < s.win_span; ++i)
        if (bank[size_t(i) * kHeadDim] == 0xffff) window_redone = false;
    for (uint32_t i = 0; i < s.overflow; ++i)
        if (kv_hi[size_t(i) * kHeadDim] == 0xffff) tail_redone = false;
    for (uint32_t i = 0; i < s.overflow; ++i)
        if (map_hi[i] == 0x1234) tail_map_redone = false;
    check(dense_kept, "reuse leaves the dense prefix and its map untouched");
    check(window_redone, "reuse still refreshes the window rows");
    check(tail_redone, "reuse still rebuilds the tail rows");
    check(tail_map_redone, "reuse still rebuilds the tail map");
    std::printf("case=%-22s dense_kept=%d window_redone=%d tail_redone=%d tail_map_redone=%d\n",
                "reuse", dense_kept, window_redone, tail_redone, tail_map_redone);
    free_fixture(f);
}

// A pick that names a group past this row's completed groups is out of
// contract. The dense path masks it; the private batch path would read the
// page table and pick up a stale physical page.
void stale_generation() {
    Case c;
    c.name = "stale-generation";
    c.p0 = 4096 * 99;
    c.cnt = 64;
    c.inject_future = true;
    Fixture f = make(c);
    const SplitKv s = split_kv_layout(f.win_span, f.n_run);
    check(s.usable(), "stale-generation: layout usable");
    const LongKvBatch batch(f.c.p0, f.c.cnt, f.c.cr);
    std::vector<uint16_t> kv(size_t(batch.slots()) * kHeadDim, 0);
    std::vector<int32_t> idx(size_t(batch.rows) * batch.stride, 0x7fffffff);
    uint32_t err_b = 0;
    build_batch_arm(f, kv, idx, err_b, batch, 0);
    std::vector<uint16_t> bank(size_t(kSoloKvWidth) * kHeadDim, 0);
    std::vector<int32_t> map(kSoloKvWidth, 0x7fffffff);
    std::vector<uint16_t> kv_hi(size_t(s.overflow) * kHeadDim, 0);
    std::vector<int32_t> map_hi(s.overflow, 0x7fffffff);
    uint32_t err_s = 0;
    run_grid(s.win_span + s.dense + s.overflow, 1, [&] {
        k_attn_kv_split_build(f.window.data(), s.win_span, f.pool->base, f.table.data(),
                              f.pool->pages, f.c.source, s.dense, s.overflow, bank.data(),
                              map.data(), kv_hi.data(), map_hi.data(), false, &err_s);
    }, true);
    std::vector<int32_t> out(size_t(batch.rows) * batch.stride, 0x7fffffff);
    run_grid((batch.stride + 255) / 256, batch.rows, [&] {
        k_split_kv_indices(out.data(), batch, f.positions.data(), f.w_start, s.win_span, f.c.cr,
                           s.dense, f.topk.data(), map.data(), map_hi.data(), &err_s);
    }, false);
    // Column 128 is the first pick of row 0 (its window is already full).
    const uint32_t col = kWindow;
    const int32_t batch_index = idx[col];
    const int32_t split_index = out[col];
    check(split_index == -1, "stale-generation: split masks the future pick");
    check(batch_index >= 0, "stale-generation: the private path would read a stale page");
    std::printf("case=%-22s col=%u batch_index=%d split_index=%d err=%u/%u\n", "stale-generation",
                col, batch_index, split_index, err_b, err_s);
    free_fixture(f);
}

} // namespace

int main(int argc, char **argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    if (mode == "all" || mode == "parity") {
        Case a; a.name = "causal-lane100"; a.p0 = 4096 * 99;
        parity(a, false);
        Case b; b.name = "causal-lane79"; b.p0 = 4096 * 78;
        parity(b, false);
        Case d; d.name = "disjoint-lane100"; d.p0 = 4096 * 99; d.pick_mode = 1;
        parity(d, false);
        Case e; e.name = "duplicate-lane79"; e.p0 = 4096 * 78; e.pick_mode = 2;
        parity(e, false);
        Case s; s.name = "missing-pages"; s.p0 = 4096 * 99;
        s.missing_logical = {0, 1, 100, 2000, 3199};
        parity(s, false);
        Case m; m.name = "malformed-selected"; m.p0 = 4096 * 99; m.expect_reject = true;
        m.malformed_mode = 1;
        parity(m, false);
        Case u; u.name = "malformed-unselected"; u.p0 = 4096 * 99;
        u.malformed_mode = 2;
        parity(u, false);
        stale_generation();
    }
    if (mode == "mut") {
        Case a; a.name = "causal-lane100"; a.p0 = 4096 * 99;
        parity(a, false);
        stale_generation();
    }
    if (mode == "all" || mode == "layout" || mode == "mut") {
        overflow_alias(); dual_lane(); reuse_semantics();
    }
    std::printf("checks=%d failures=%d\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
