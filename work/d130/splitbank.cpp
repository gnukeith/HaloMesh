// D130 split-bank challenger: native CPU/L2 semantic and byte model.
// Constants and ordering are traced from the read-only reference-v8 kernels;
// no upstream code is compiled or executed. All fixtures are deterministic.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <sys/resource.h>
#include <vector>

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using i32 = int32_t;
using u64 = uint64_t;
using i64 = int64_t;

// ---- V geometry (runtime_internal.hpp:40-60,190-263,327-350) ----
constexpr u32 kHidden = 5120, kLayers = 40, kHeadDim = 512, kWindow = 128;
constexpr u32 kIndexTopK = 512, kAttnBatchRows = 4096, kSpecSlots = 256;
constexpr u32 kSpecBatchRows = 576, kSpecMaxRows = 513, kSpecMaxDrafts = 512;
constexpr u32 kWindowBytes = 528, kRowBytes = 1024;
constexpr u32 kAttnBatchWidth =
    kSpecSlots * (kWindow - 1) + kSpecBatchRows * (1 + kIndexTopK);
constexpr u32 kSoloKvWidth = kAttnBatchWidth / 2;
constexpr u32 kAttnIdxBatchBytes = kAttnBatchRows * (kWindow + kIndexTopK) * 4;
constexpr u64 kTmpF32Bytes = 32ull << 20;
constexpr u64 kTmpBf16Bytes = 64ull << 20;
constexpr u64 kIndexScratchBytes = 36ull << 20;
constexpr u32 kWinUnion = 4096 + 127;          // 4223, full late lane window union
constexpr u32 kDensePrefix = kSoloKvWidth - kWinUnion; // 159777
constexpr u32 kOverflowStride = kRowBytes + 4; // BF16 row + signed map word

constexpr u32 kAttnIdxBankBytes = kSoloKvWidth * 4;
constexpr u64 kWindowTmpBytes = u64(kAttnBatchRows + kWindow) * kWindowBytes;
constexpr u64 kSpecSnapWinBytes = u64(kLayers) * kWindow * kWindowBytes;
constexpr u64 kCompPerSourceBytes = u64(4) * kHeadDim * sizeof(float); // kv/gate x 2 slots
constexpr u64 kCompBytes = 3 * kCompPerSourceBytes;
constexpr u64 kPrefixCompBytes = 3 * 4 * kHeadDim * sizeof(float); // 3 comps x (kv+gate pair)
constexpr u64 kPrefixBytes = kSpecSnapWinBytes + kPrefixCompBytes;
// Source refresh layers 2/8/14 and successors are encoded inline below.

static int g_checks = 0, g_fail = 0;
static void ok(bool cond, const std::string &what) {
    ++g_checks;
    if (!cond) {
        ++g_fail;
        std::printf("FAIL %s\n", what.c_str());
    }
}
static void note(const std::string &s) { std::printf("%s\n", s.c_str()); }

static u64 mix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static u16 bf_finite(u64 seed, u32 i) {
    u64 x = mix64(seed ^ (u64(i) * 0x9e3779b97f4a7c15ULL));
    // Exponent [0x3c00,0x43ff]: finite, normal, varied sign/mantissa.
    u16 b = 0x3c00u + u16(x & 0x07ffu);
    if ((x >> 20) & 1u) b |= 0x8000u;
    return b;
}
static void put_le16(u8 *p, u16 v) { p[0] = u8(v); p[1] = u8(v >> 8); }
static void fill_bf16_row(u64 seed, u8 *out) {
    for (u32 i = 0; i < 512; ++i) put_le16(out + 2 * i, bf_finite(seed, i));
}
static void fill_zero_row(u8 *out) { std::memset(out, 0, kRowBytes); }
static void fill_nan_row(u8 *out) {
    for (u32 i = 0; i < 512; ++i) put_le16(out + 2 * i, 0x7fc0u);
}

// Fixture-packed window row (528 B) and byte-exact fixture expansion.
// This is a deterministic format fixture, not a numeric FP8/WMMA model.
static void make_packed_window(u32 layer, u32 pos, u8 *out528) {
    u64 s = mix64((u64(layer) << 32) ^ u64(pos) ^ 0x51a7d130ULL);
    for (u32 i = 0; i < kWindowBytes; ++i) {
        s = mix64(s + i);
        out528[i] = u8(s);
    }
    for (u32 i = 0; i < 16; ++i) out528[512 + i] = u8(1 + (out528[512 + i] % 126));
}
static void expand_window_row(const u8 *p528, u8 *out1024) {
    for (u32 t = 0; t < 256; ++t) {
        u8 a = p528[2 * t], b = p528[2 * t + 1], sc = p528[512 + t / 16];
        u16 va = u16(0x3c00u + ((u32(a) * 257u + u32(sc) * 17u) & 0x07ffu));
        u16 vb = u16(0x3c00u + ((u32(b) * 263u + u32(sc) * 29u) & 0x07ffu));
        put_le16(out1024 + 4 * t, va);
        put_le16(out1024 + 4 * t + 2, vb);
    }
}

enum GStatus { GS_VALID = 0, GS_MISSING = 1, GS_MALFORMED = 2 };
struct Faults {
    std::vector<u32> missing, malformed;
    GStatus status(u32 g) const {
        auto has = [&](const std::vector<u32> &v) {
            return std::binary_search(v.begin(), v.end(), g);
        };
        if (has(malformed)) return GS_MALFORMED;
        if (has(missing)) return GS_MISSING;
        return GS_VALID;
    }
    void normalize() {
        std::sort(missing.begin(), missing.end());
        std::sort(malformed.begin(), malformed.end());
    }
};
static void make_group_row(u32 source, u32 g, GStatus st, u8 *out) {
    if (st == GS_MISSING) return fill_zero_row(out);
    if (st == GS_MALFORMED) return fill_nan_row(out);
    fill_bf16_row(mix64((u64(source) << 40) ^ (u64(g) << 8) ^ 0xd1301234ULL), out);
}

// ---- Default LongKvBatch geometry (runtime_internal.hpp:204-234) ----
static u32 long_attention_rows(u32 pos, u32 remaining, u32 cr) {
    u32 rows = std::min<u32>(remaining, 64);
    if (rows > 32 && (rows <= 48 || pos + 32 < std::max<u32>(kWindow, cr * kIndexTopK)))
        return 32;
    return rows;
}
struct Batch {
    u32 first, pos, rows, cr, window_start, span, max_picks, stride;
    u32 slots() const { return span + rows * max_picks; }
};
struct RowInfo {
    u32 window, windows, selected, picks;
};
static Batch make_batch(u32 first, u32 pos, u32 remaining, u32 cr) {
    Batch b{};
    b.first = first;
    b.pos = pos;
    b.cr = cr;
    b.rows = long_attention_rows(pos, remaining, cr);
    b.window_start = pos + 1 - std::min<u32>(pos + 1, kWindow);
    b.span = pos + b.rows - b.window_start;
    b.max_picks = cr ? std::min<u32>((pos + b.rows) / cr, kIndexTopK) : 0;
    b.stride = std::min<u32>(pos + b.rows, kWindow) + b.max_picks;
    return b;
}
static std::vector<Batch> make_batches(u32 p0, u32 rows, u32 cr) {
    std::vector<Batch> out;
    for (u32 off = 0; off < rows;) {
        Batch b = make_batch(p0 + off, p0 + off, rows - off, cr);
        b.first = off;
        out.push_back(b);
        off += b.rows;
    }
    return out;
}
static RowInfo batch_row(const Batch &b, u32 i) {
    u32 end = b.pos + i + 1;
    u32 groups = b.cr == 2 ? end / 2 : (b.cr ? end : 0);
    u32 windows = std::min<u32>(end, kWindow);
    u32 picks = std::min<u32>(groups, kIndexTopK);
    return {end - windows - b.window_start, windows, b.span + i * b.max_picks, picks};
}

// ---- Split-bank lane layout ----
struct Lane {
    u32 p0, rows, source_idx, layer;
    u32 w_start, w_end, span, n, ov;
};
static Lane make_lane(u32 p0, u32 rows, u32 source_idx, u32 layer) {
    Lane l{};
    l.p0 = p0;
    l.rows = rows;
    l.source_idx = source_idx;
    l.layer = layer;
    l.w_start = p0 >= kWindow - 1 ? p0 - (kWindow - 1) : 0;
    l.w_end = p0 + rows - 1;
    l.span = l.w_end - l.w_start + 1;
    l.n = (p0 + rows) / 2;
    l.ov = (l.n + kWinUnion > kSoloKvWidth) ? (l.n + kWinUnion - kSoloKvWidth) : 0;
    return l;
}
static i32 map_value(u32 slot, GStatus st) {
    if (st == GS_MISSING) return -1;
    if (st == GS_MALFORMED) return -2; // relative_internal.hpp:2298 kInvalidScale
    return i32(slot);
}
static void make_split_maps(const Lane &l, const Faults &f,
                            std::vector<i32> &prefix, std::vector<i32> &overflow) {
    prefix.assign(kSoloKvWidth, -1);
    for (u32 s = 0; s < l.span; ++s) prefix[s] = i32(s);
    for (u32 g = 0; g < std::min<u32>(l.n, kDensePrefix); ++g) {
        u32 slot = kWinUnion + g;
        prefix[slot] = map_value(slot, f.status(g));
    }
    overflow.assign(l.ov, -1);
    for (u32 o = 0; o < l.ov; ++o) {
        u32 g = kDensePrefix + o;
        u32 slot = kWinUnion + g;
        overflow[o] = map_value(slot, f.status(g));
    }
}

// ---- Deterministic query families ----
enum Family { FAM_SCATTER, FAM_REPEATED, FAM_BOUNDARY, FAM_DUPLICATE };
static const char *fam_name(Family f) {
    switch (f) {
    case FAM_SCATTER: return "scatter";
    case FAM_REPEATED: return "repeated";
    case FAM_BOUNDARY: return "boundary";
    case FAM_DUPLICATE: return "duplicate";
    }
    return "?";
}
static u32 perm18(u32 x, u64 seed) {
    constexpr u32 mask = 511;
    u32 l = (x >> 9) & mask, r = x & mask;
    for (int round = 0; round < 4; ++round) {
        u32 f = u32(mix64(seed + u64(round) * 0x9e3779b97f4a7c15ULL + r) & mask);
        u32 nl = r, nr = l ^ f;
        l = nl;
        r = nr;
    }
    return ((l << 9) | r) & 0x3ffffu;
}
static void fill_picks(Family fam, u32 row, u32 pos, u32 lane_n, std::array<i32, kIndexTopK> &p) {
    p.fill(-1);
    u32 avail = (pos + 1) / 2;
    u32 count = std::min<u32>(avail, kIndexTopK);
    if (!count) return;
    if (fam == FAM_REPEATED) {
        for (u32 t = 0; t < count; ++t) p[t] = i32(t);
        return;
    }
    if (fam == FAM_DUPLICATE) {
        u32 g = avail > 17 + (row % 7) ? 17 + (row % 7) : 0;
        for (u32 t = 0; t < count; ++t) p[t] = i32(g);
        return;
    }
    if (fam == FAM_BOUNDARY) {
        std::array<u32, 16> cand{};
        u32 nc = 0;
        auto add = [&](u64 v) {
            if (v >= avail || v >= lane_n) return;
            for (u32 i = 0; i < nc; ++i) if (cand[i] == v) return;
            if (nc < cand.size()) cand[nc++] = u32(v);
        };
        add(0); add(63); add(64); add(127); add(128); add(511); add(512);
        add(kDensePrefix - 1); add(kDensePrefix); // 159776 last bank / 159777 first overflow
        add(kWinUnion + kDensePrefix - 1);        // 163999
        add(kWinUnion + kDensePrefix);            // 164000 (group slot boundary)
        add(avail - 1); add(lane_n ? lane_n - 1 : 0);
        add(2047); add(2048); add(8191); add(8192);
        u32 used = 0;
        for (u32 i = 0; i < nc && used < count; ++i) p[used++] = i32(cand[i]);
        u64 seed = mix64((u64(row) << 32) ^ 0xb0a0d130ULL);
    const u32 boundary_count = used;
    for (u32 ctr = 0; used < count && ctr < 262144; ++ctr) {
        u32 g = perm18(u32(ctr), seed);
        if (g >= avail) continue;
        bool dup = false;
        for (u32 i = 0; i < boundary_count; ++i)
            if (p[i] == i32(g)) { dup = true; break; }
        if (!dup) p[used++] = i32(g);
    }
        return;
    }
    // Scatter: unique across the causal prefix. Small early lanes use a
    // direct cyclic fill; full late lanes use a 4-round Feistel permutation.
    if (avail < 4096) {
        for (u32 t = 0; t < count; ++t) p[t] = i32((t + row) % avail);
        return;
    }
    u64 seed = mix64((u64(row) << 32) ^ (u64(avail) << 1) ^ 0x5ca77e40ULL);
    u32 used = 0;
    for (u32 ctr = 0; used < count && ctr < 262144; ++ctr) {
        u32 g = perm18(ctr, seed);
        if (g < avail) p[used++] = i32(g);
    }
}

enum SplitMode { SPLIT_FIXED_640, SPLIT_ROW_LAYOUT };
struct RowCmp {
    bool keys_equal = true;
    bool tiles_equal = true;
    bool error_shape_equal = true;
    int default_err = 0; // 1 = private immediate reject (HM_NONFINITE)
    int split_err = 0;   // 2 = deferred shared sentinel -> HM_INVALID_ARGUMENT
    bool future_masked = false;
    u32 default_len = 0, split_len = 0;
    u64 bank_keys = 0, ov_keys = 0, window_keys = 0;
    bool saw_bank_last = false, saw_ov_first = false;
    u32 first_default_pick = 0, first_split_pick = 0;
};

static RowCmp compare_row_core(const Lane &l, const Batch &b, u32 local_i,
                               u32 layer, const std::array<i32, kIndexTopK> &picks,
                               const Faults &faults, const std::vector<i32> &prefix_map,
                               const std::vector<i32> &overflow_map, SplitMode mode) {
    (void)layer;
    RowCmp out{};
    u32 row_abs = b.pos + local_i;
    u32 avail = (row_abs + 1) / 2;
    RowInfo r = batch_row(b, local_i);
    std::array<i32, 640> def_keys{};
    std::array<i32, 640> spl_keys{};
    def_keys.fill(-9999);
    spl_keys.fill(-9999);
    u32 dn = 0, sn = 0;
    // Default private path: window slots then row-private pick slots; missing
    // pages become idx -1; malformed selected rows reject immediately.
    for (u32 c = 0; c < r.windows; ++c) def_keys[dn++] = i32(row_abs + 1 - r.windows + c);
    for (u32 t = 0; t < r.picks; ++t) {
        i32 g = picks[t];
        if (g < 0) continue;
        GStatus st = faults.status(u32(g));
        if (st == GS_MISSING) continue;
        if (st == GS_MALFORMED) { out.default_err = 1; break; }
        def_keys[dn++] = i32(g);
    }
    // Split path: visible window entries are the same absolute positions.
    for (u32 c = 0; c < r.windows; ++c) spl_keys[sn++] = i32(row_abs + 1 - r.windows + c);
    for (u32 t = 0; t < r.picks; ++t) {
        i32 g = picks[t];
        if (g < 0) continue;
        if (u32(g) >= avail || u32(g) >= l.n) { out.future_masked = true; continue; }
        u32 slot = kWinUnion + u32(g);
        i32 mapv;
        if (slot < kSoloKvWidth) mapv = prefix_map[slot];
        else {
            u32 o = slot - kSoloKvWidth;
            mapv = o < overflow_map.size() ? overflow_map[o] : -1;
        }
        if (mapv == -2) { out.split_err = 2; break; }
        if (mapv < 0) continue;
        if (u32(mapv) != slot) { out.keys_equal = false; break; }
        spl_keys[sn++] = g;
        if (slot < kSoloKvWidth) {
            ++out.bank_keys;
            if (slot == kSoloKvWidth - 1) out.saw_bank_last = true;
        } else {
            ++out.ov_keys;
            if (slot == kSoloKvWidth) out.saw_ov_first = true;
        }
    }
    out.default_len = dn;
    out.split_len = sn;
    if (dn != sn) out.keys_equal = false;
    else for (u32 i = 0; i < dn; ++i) if (def_keys[i] != spl_keys[i]) { out.keys_equal = false; break; }
    out.error_shape_equal = (out.default_err == out.split_err);
    // 64-key tile layout check. If a row has a partial causal window and the
    // split path pads to 128 window slots before picks, valid picks move from
    // tile (windows/64) to tile (128/64), changing online-softmax grouping.
    out.first_default_pick = r.windows;
    out.first_split_pick = (mode == SPLIT_FIXED_640) ? 128u : r.windows;
    if (mode == SPLIT_FIXED_640 && r.windows < 128 && r.picks > 0)
        out.tiles_equal = false;
    // For fixed 640 on full-window rows, default batch stride=128+max_picks;
    // extra tail indices in split are all -1 and only add all-invalid tiles.
    return out;
}

struct FullCmpStats {
    u64 rows = 0, key_mismatch = 0, tile_mismatch = 0, error_mismatch = 0;
    u64 future_masked = 0, bank_keys = 0, ov_keys = 0;
    bool saw_bank_last = false, saw_ov_first = false;
};

static FullCmpStats run_family_lane(const Lane &l, u32 layer, Family fam,
                                    const Faults &faults, SplitMode mode,
                                    u32 row_first = 0, u32 row_count = 0,
                                    u32 override_row = UINT32_MAX,
                                    const std::array<i32, kIndexTopK> *override_picks = nullptr) {
    std::vector<i32> prefix, overflow;
    make_split_maps(l, faults, prefix, overflow);
    auto batches = make_batches(l.p0, l.rows, 2);
    std::vector<u32> row_batch(l.rows, 0);
    for (u32 bi = 0; bi < batches.size(); ++bi)
        for (u32 i = 0; i < batches[bi].rows; ++i) row_batch[batches[bi].first + i] = bi;
    FullCmpStats st{};
    if (!row_count) row_count = l.rows - row_first;
    for (u32 rr = 0; rr < row_count; ++rr) {
        u32 row = row_first + rr;
        if (row >= l.rows) break;
        const Batch &b = batches[row_batch[row]];
        u32 li = row - b.first;
        u32 pos = b.pos + li;
        std::array<i32, kIndexTopK> picks{};
        if (row == override_row && override_picks) picks = *override_picks;
        else fill_picks(fam, row, pos, l.n, picks);
        RowCmp c = compare_row_core(l, b, li, layer, picks, faults, prefix, overflow, mode);
        ++st.rows;
        if (!c.keys_equal) ++st.key_mismatch;
        if (!c.tiles_equal) ++st.tile_mismatch;
        if (!c.error_shape_equal) ++st.error_mismatch;
        if (c.future_masked) ++st.future_masked;
        st.bank_keys += c.bank_keys;
        st.ov_keys += c.ov_keys;
        st.saw_bank_last |= c.saw_bank_last;
        st.saw_ov_first |= c.saw_ov_first;
    }
    return st;
}

// ---- Aligned host buffer for byte-level banks (models global arena) ----
struct AlignedBuf {
    u8 *p = nullptr;
    size_t n = 0;
    explicit AlignedBuf(size_t bytes, size_t align = 64) : n(bytes) {
        if (bytes) {
            void *q = nullptr;
            if (posix_memalign(&q, align, bytes) != 0) {
                std::perror("posix_memalign");
                std::exit(2);
            }
            std::memset(q, 0, bytes);
            p = static_cast<u8 *>(q);
        }
    }
    ~AlignedBuf() { std::free(p); }
    AlignedBuf(const AlignedBuf &) = delete;
    AlignedBuf &operator=(const AlignedBuf &) = delete;
};

// Materialize the actual 46,283,644-byte overflow + map and the full
// 167,936,000-byte bank for the last lane; compare representative default
// private tiles byte-for-byte against split fetch addresses.
static void byte_parity_phase() {
    note("== byte-level layout phase: lane p0=405504 rows=4096 end=409600 layer=3 ==");
    const u32 p0 = 405504, rows = 4096, layer = 3, source = 0;
    Lane lane = make_lane(p0, rows, source, layer);
    std::vector<i32> prefix_map, overflow_map;
    Faults nofaults{};
    make_split_maps(lane, nofaults, prefix_map, overflow_map);
    ok(lane.n == 204800 && lane.ov == 45023, "last lane n=204800 ov=45023");
    ok(prefix_map.size() == kSoloKvWidth, "prefix map = 164000 entries");
    ok(overflow_map.size() == 45023, "overflow map = 45023 entries");

    // Full bank (window union + dense prefix), modeled at the actual 64B aligned
    // address; slice 0..4222 is window, 4223..163999 is dense prefix.
    AlignedBuf bank{size_t(kSoloKvWidth) * kRowBytes};
    for (u32 s = 0; s < lane.span; ++s) {
        u8 p528[kWindowBytes];
        make_packed_window(layer, lane.w_start + s, p528);
        expand_window_row(p528, bank.p + size_t(s) * kRowBytes);
    }
    for (u32 g = 0; g < kDensePrefix; ++g) {
        u32 slot = kWinUnion + g;
        make_group_row(source, g, GS_VALID, bank.p + size_t(slot) * kRowBytes);
    }
    // Verify every actual window row in the bank.
    u32 win_bad = 0;
    for (u32 s = 0; s < lane.span; ++s) {
        u8 p528[kWindowBytes], exp[kRowBytes];
        make_packed_window(layer, lane.w_start + s, p528);
        expand_window_row(p528, exp);
        if (std::memcmp(exp, bank.p + size_t(s) * kRowBytes, kRowBytes) != 0) ++win_bad;
    }
    ok(win_bad == 0, "all 4223 actual window bank rows match fixture expansion");

    // Overflow: BF16 vectors followed by signed int32 map at ov*1024.
    const u64 ov_bf16 = u64(lane.ov) * kRowBytes;
    const u64 ov_total = ov_bf16 + u64(lane.ov) * 4;
    ok(ov_total == 46283644ull, "overflow bytes 45023*1028 = 46283644");
    ok(ov_total <= kTmpBf16Bytes, "overflow fits 64 MiB tmp_bf16");
    ok(ov_total > kIndexScratchBytes,
       "overflow 46,283,644 B > 36 MiB index_scratch; must launch after index users");
    ok((ov_bf16 % 4) == 0, "overflow map starts 4B aligned");
    AlignedBuf overflow{size_t(ov_total)};
    for (u32 o = 0; o < lane.ov; ++o) {
        u32 g = kDensePrefix + o;
        u32 slot = kWinUnion + g;
        u8 row[kRowBytes];
        make_group_row(source, g, GS_VALID, row);
        std::memcpy(overflow.p + size_t(o) * kRowBytes, row, kRowBytes);
        i32 v = i32(slot);
        std::memcpy(overflow.p + ov_bf16 + size_t(o) * 4, &v, 4);
    }
    // Verify all 45023 overflow rows and map words byte-for-byte.
    u64 ov_bad = 0, map_bad = 0;
    for (u32 o = 0; o < lane.ov; ++o) {
        u32 g = kDensePrefix + o;
        u32 slot = kWinUnion + g;
        u8 exp[kRowBytes];
        make_group_row(source, g, GS_VALID, exp);
        if (std::memcmp(exp, overflow.p + size_t(o) * kRowBytes, kRowBytes) != 0) ++ov_bad;
        i32 mv = 0;
        std::memcpy(&mv, overflow.p + ov_bf16 + size_t(o) * 4, 4);
        if (mv != i32(slot)) ++map_bad;
    }
    ok(ov_bad == 0, "all 45023 actual overflow rows byte-equal canonical group rows");
    ok(map_bad == 0, "all 45023 actual overflow map words point to global slot");

    auto batches = make_batches(p0, rows, 2);
    // Choose a late 64-row batch (rows 64..127).
    const Batch &b = batches[1];
    ok(b.first == 64 && b.rows == 64 && b.span == 191 && b.max_picks == 512 &&
           b.stride == 640 && b.slots() == 32959,
       "default late LongKvBatch geometry: span191 max512 stride640 slots32959");

    for (Family fam : {FAM_SCATTER, FAM_REPEATED, FAM_BOUNDARY, FAM_DUPLICATE}) {
        const size_t def_bytes = size_t(b.slots()) * kRowBytes;
        AlignedBuf def_kv{def_bytes};
        std::vector<i32> def_idx(size_t(b.rows) * b.stride, -1);
        // Default private kernel: window slots first, then row-private picks.
        for (u32 s = 0; s < b.span; ++s) {
            u8 p528[kWindowBytes];
            make_packed_window(layer, b.window_start + s, p528);
            expand_window_row(p528, def_kv.p + size_t(s) * kRowBytes);
        }
        for (u32 i = 0; i < b.rows; ++i) {
            RowInfo r = batch_row(b, i);
            u32 row_abs = b.pos + i;
            std::array<i32, kIndexTopK> picks{};
            fill_picks(fam, row_abs, row_abs, lane.n, picks);
            for (u32 c = 0; c < r.windows; ++c)
                def_idx[size_t(i) * b.stride + c] = i32(r.window + c);
            for (u32 t = 0; t < b.max_picks; ++t) {
                u32 slot = r.selected + t;
                if (t < r.picks && picks[t] >= 0) {
                    u32 g = u32(picks[t]);
                    make_group_row(source, g, GS_VALID, def_kv.p + size_t(slot) * kRowBytes);
                    def_idx[size_t(i) * b.stride + r.windows + t] = i32(slot);
                } else {
                    fill_zero_row(def_kv.p + size_t(slot) * kRowBytes);
                    def_idx[size_t(i) * b.stride + r.windows + t] = -1;
                }
            }
        }
        // Split query indices at fixed late width 640.
        std::vector<i32> split_idx(size_t(b.rows) * 640, -1);
        for (u32 i = 0; i < b.rows; ++i) {
            u32 row_abs = b.pos + i;
            RowInfo r = batch_row(b, i);
            std::array<i32, kIndexTopK> picks{};
            fill_picks(fam, row_abs, row_abs, lane.n, picks);
            u32 lo = row_abs + 1 - r.windows;
            for (u32 c = 0; c < r.windows; ++c)
                split_idx[size_t(i) * 640 + c] = i32(lo - lane.w_start + c);
            for (u32 t = 0; t < 512; ++t) {
                if (t >= r.picks || picks[t] < 0) continue;
                u32 g = u32(picks[t]);
                u32 slot = kWinUnion + g;
                i32 mv;
                if (slot < kSoloKvWidth) mv = prefix_map[slot];
                else {
                    std::memcpy(&mv, overflow.p + ov_bf16 + size_t(slot - kSoloKvWidth) * 4, 4);
                }
                split_idx[size_t(i) * 640 + 128 + t] = mv;
            }
        }
        u64 compared = 0, bad = 0, win_cmp = 0, bank_cmp = 0, ov_cmp = 0;
        for (u32 i = 0; i < b.rows; ++i) {
            for (u32 c = 0; c < 640; ++c) {
                i32 di = def_idx[size_t(i) * b.stride + c];
                i32 si = split_idx[size_t(i) * 640 + c];
                if (di == -1 && si == -1) continue;
                if (di < 0 || si < 0) { ++bad; continue; }
                const u8 *dp = def_kv.p + size_t(di) * kRowBytes;
                const u8 *sp;
                if (u32(si) < kSoloKvWidth) sp = bank.p + size_t(si) * kRowBytes;
                else sp = overflow.p + size_t(si - kSoloKvWidth) * kRowBytes;
                ++compared;
                if (c < 128) ++win_cmp;
                else if (u32(si) < kSoloKvWidth) ++bank_cmp;
                else ++ov_cmp;
                if (std::memcmp(dp, sp, kRowBytes) != 0) ++bad;
            }
        }
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "family %-9s actual byte compare: compared=%llu window=%llu bank=%llu "
                      "overflow=%llu bad=%llu",
                      fam_name(fam), (unsigned long long)compared,
                      (unsigned long long)win_cmp, (unsigned long long)bank_cmp,
                      (unsigned long long)ov_cmp, (unsigned long long)bad);
        note(buf);
        ok(bad == 0 && compared == size_t(b.rows) * 640, "actual default-vs-split byte parity " + std::string(fam_name(fam)));
        ok(win_cmp > 0 && bank_cmp > 0, "family covers window+bank " + std::string(fam_name(fam)));
        if (fam == FAM_SCATTER || fam == FAM_BOUNDARY)
            ok(ov_cmp > 0, "scattered/boundary family covers overflow " + std::string(fam_name(fam)));
        else
            ok(ov_cmp == 0, "repeated/duplicate family stays bank prefix " + std::string(fam_name(fam)));
    }
}

// ---- Capacity / scratch arithmetic ----
struct CapInfo {
    u32 end, p0, rows, n, span, ov;
    u64 bytes, default_tile_bytes;
};
static CapInfo cap_info(u32 end, u32 rows) {
    CapInfo c{};
    c.end = end;
    c.rows = rows;
    c.p0 = end - rows;
    Lane l = make_lane(c.p0, rows, 0, 3);
    c.n = l.n;
    c.span = l.span;
    c.ov = l.ov;
    c.bytes = u64(l.ov) * kOverflowStride;
    Batch b = make_batch(c.p0, c.p0, rows, 2);
    c.default_tile_bytes = u64(b.slots()) * kRowBytes;
    return c;
}
static void arithmetic_phase() {
    note("== constants / capacity / scratch ==");
    ok(kAttnBatchWidth == 328000 && kSoloKvWidth == 164000, "kAttnBatchWidth/2=164000");
    ok(kTmpF32Bytes == 33554432ull && kIndexScratchBytes == 37748736ull &&
           kSpecMaxRows == 513 && kSpecMaxDrafts == 512,
       "tmp_f32/index_scratch/spec constants match V");
    ok(kWinUnion == 4223 && kDensePrefix == 159777, "window 4223 + dense prefix 159777 = 164000");
    ok(kAttnIdxBatchBytes == 10485760, "attn_idx_batch=4096*640*4=10,485,760");
    ok(kWindowTmpBytes == 4224ull * 528ull, "window_tmp=4224*528");
    ok(kAttnIdxBankBytes == 656000, "per-lane attn_idx map=164000*4");
    ok(kTmpBf16Bytes == 67108864, "tmp_bf16=64 MiB");

    u64 dense = 0, tail = 0;
    for (u32 i = 79; i <= 100; ++i) {
        dense += 3ull * i * 2048ull;
        tail += 15ull * (u64(i) * 2048ull + kWinUnion - kSoloKvWidth);
    }
    ok(dense == 12097536ull && tail == 7761270ull && dense + tail == 19858806ull,
       "a108 initial/tail/sum counts 12097536/7761270/19858806");
    u64 base = 22ull * 18ull * 4096ull * 512ull;
    ok(base == 830472192ull, "22 lanes * 18 layers * 4096 * 512 private builds");
    char buf[512];
    std::snprintf(buf, sizeof(buf), "a108 build ratio %.6f (22 lanes, 18 ratio-two layers)",
                  double(base) / double(dense + tail));
    note(buf);

    CapInfo last = cap_info(409600, 4096);
    ok(last.n == 204800 && last.ov == 45023 && last.bytes == 46283644ull,
       "N=409600 last lane: n204800 ov45023 bytes46283644");
    ok(last.bytes <= kTmpBf16Bytes, "N=409600 overflow fits 64 MiB");
    ok(last.default_tile_bytes == 33750016ull,
       "default 64-row tile BF16 tmp_bf16=33,750,016");
    std::snprintf(buf, sizeof(buf),
                  "N=409600: overflow=%llu B, headroom=%llu B, default_tile=%llu B, delta=+%lld B",
                  (unsigned long long)last.bytes,
                  (unsigned long long)(kTmpBf16Bytes - last.bytes),
                  (unsigned long long)last.default_tile_bytes,
                  (long long)last.bytes - (long long)last.default_tile_bytes);
    note(buf);
    u64 split_active_chunked = last.bytes + kWindowTmpBytes + 64ull * 640 * 4 + kAttnIdxBankBytes;
    u64 default_active = last.default_tile_bytes + kWindowTmpBytes + 64ull * 640 * 4;
    std::snprintf(buf, sizeof(buf),
                  "active scratch (chunked attention, excluding bank): default=%llu split=%llu "
                  "delta=%lld",
                  (unsigned long long)default_active, (unsigned long long)split_active_chunked,
                  (long long)split_active_chunked - (long long)default_active);
    note(buf);

    CapInfo edge_ok = cap_info(450114, 4096);
    ok(edge_ok.n == 225057 && edge_ok.ov == 65280 && edge_ok.bytes == 67107840ull &&
           edge_ok.bytes <= kTmpBf16Bytes,
       "edge end=450114 fits: ov65280 bytes67107840");
    CapInfo edge_bad = cap_info(450116, 4096);
    ok(edge_bad.n == 225058 && edge_bad.ov == 65281 && edge_bad.bytes == 67108868ull &&
           edge_bad.bytes > kTmpBf16Bytes,
       "minimal exhaustion end=450116: ov65281 bytes67108868 = 64MiB+4B");
    std::snprintf(buf, sizeof(buf),
                  "edge: end=450114 fits (%llu B), end=450116 fails by %llu B",
                  (unsigned long long)edge_ok.bytes,
                  (unsigned long long)(edge_bad.bytes - kTmpBf16Bytes));
    note(buf);
    CapInfo maxctx = cap_info(1048576, 4096);
    ok(maxctx.n == 524288 && maxctx.ov == 364511 && maxctx.bytes == 374717308ull &&
           maxctx.bytes > kTmpBf16Bytes,
       "HM_CONTEXT_MAX end=1048576 needs 374,717,308 B");

    // Recurrence build counts for the last lane.
    u64 last_source = 3ull * last.n;
    u64 last_succ = 15ull * last.ov;
    ok(last_source + last_succ == 1289745ull, "last-lane split dense builds 1,289,745");
    ok(18ull * 4096ull * 512ull == 37748736ull, "last-lane default dense builds 37,748,736");
    u64 last_win_default = 18ull * 64ull * 191ull;
    u64 last_win_split = 18ull * 4223ull;
    std::snprintf(buf, sizeof(buf),
                  "last lane: dense split=%llu default=%llu (%.2fx), window split=%llu default=%llu (%.2fx)",
                  (unsigned long long)(last_source + last_succ),
                  (unsigned long long)(18ull * 4096ull * 512ull),
                  double(18ull * 4096ull * 512ull) / double(last_source + last_succ),
                  (unsigned long long)last_win_split,
                  (unsigned long long)last_win_default,
                  double(last_win_default) / double(last_win_split));
    note(buf);
}

// ---- Full-geometry logical families + layout counterexample + faults ----
static void semantics_phase() {
    note("== full-geometry logical parity (4096-row late lane) ==");
    const u32 p0 = 405504, rows = 4096;
    Lane lane = make_lane(p0, rows, 0, 3);
    Faults none{};
    auto batches = make_batches(p0, rows, 2);
    (void)batches;
    for (Family fam : {FAM_SCATTER, FAM_REPEATED, FAM_BOUNDARY, FAM_DUPLICATE}) {
        FullCmpStats st = run_family_lane(lane, 3, fam, none, SPLIT_FIXED_640);
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "family %-9s rows=%llu key_mismatch=%llu tile_mismatch=%llu "
                      "future_masked=%llu bank_keys=%llu ov_keys=%llu boundary=%d/%d",
                      fam_name(fam), (unsigned long long)st.rows,
                      (unsigned long long)st.key_mismatch,
                      (unsigned long long)st.tile_mismatch,
                      (unsigned long long)st.future_masked,
                      (unsigned long long)st.bank_keys,
                      (unsigned long long)st.ov_keys,
                      int(st.saw_bank_last), int(st.saw_ov_first));
        note(buf);
        ok(st.rows == rows && st.key_mismatch == 0 && st.tile_mismatch == 0 &&
               st.error_mismatch == 0 && st.future_masked == 0,
           "full late lane exact logical parity " + std::string(fam_name(fam)));
        if (fam == FAM_BOUNDARY)
            ok(st.saw_bank_last && st.saw_ov_first, "boundary family crosses bank/overflow cap");
    }
    // Unaligned/partial late lanes: p0 odd and a 1000-row final lane use the
    // same fixed window union offset and bank/overflow mapping.
    Lane odd = make_lane(405505, 4096, 0, 3);
    FullCmpStats so = run_family_lane(odd, 3, FAM_BOUNDARY, none, SPLIT_FIXED_640);
    Lane partial = make_lane(408600, 1000, 0, 3);
    FullCmpStats sp = run_family_lane(partial, 3, FAM_BOUNDARY, none, SPLIT_FIXED_640);
    std::printf("unaligned lane p0=405505 rows=4096: mismatch=%llu; "
                "partial lane p0=408600 rows=1000 span=%u ov=%u: mismatch=%llu\n",
                (unsigned long long)(so.key_mismatch + so.tile_mismatch),
                partial.span, partial.ov,
                (unsigned long long)(sp.key_mismatch + sp.tile_mismatch));
    ok(so.rows == 4096 && so.key_mismatch == 0 && so.tile_mismatch == 0,
       "odd-p0 late lane logical parity");
    ok(sp.rows == 1000 && sp.key_mismatch == 0 && sp.tile_mismatch == 0,
       "partial 1000-row late lane logical parity");
    std::printf("repeated family selected union=512; per-lane dense build work is "
                "3*204800 source +15*45023 overflow=1289745 even though ov_keys=0\n");

    // Same family across all ratio-two source/refresh layers.
    u64 layer_rows = 0, layer_bad = 0;
    for (u32 layer : {2u, 8u, 14u, 19u}) {
        u32 src = layer < 8 ? 0 : layer < 14 ? 1 : 2;
        Lane ll = make_lane(p0, rows, src, layer);
        FullCmpStats st = run_family_lane(ll, layer, FAM_BOUNDARY, none, SPLIT_FIXED_640,
                                          0, rows);
        layer_rows += st.rows;
        layer_bad += st.key_mismatch + st.tile_mismatch;
    }
    ok(layer_rows == 4ull * rows && layer_bad == 0,
       "boundary family exact over layers 2/8/14/19 sources");

    note("== early-lane fixed-width tile counterexample (pos 100, windows=101) ==");
    Lane early = make_lane(0, 4096, 0, 3);
    Faults early_f{};
    std::vector<i32> eprefix, eoverflow;
    make_split_maps(early, early_f, eprefix, eoverflow);
    auto eb = make_batches(0, 4096, 2);
    u32 erow = 100;
    Batch ebt{};
    u32 eli = 0;
    for (const auto &b : eb)
        if (erow >= b.first && erow < b.first + b.rows) { ebt = b; eli = erow - b.first; }
    std::array<i32, kIndexTopK> epicks{};
    fill_picks(FAM_SCATTER, erow, erow, early.n, epicks);
    RowCmp fixed_c = compare_row_core(early, ebt, eli, 3, epicks, early_f, eprefix, eoverflow,
                                      SPLIT_FIXED_640);
    RowCmp row_c = compare_row_core(early, ebt, eli, 3, epicks, early_f, eprefix, eoverflow,
                                    SPLIT_ROW_LAYOUT);
    std::printf("early row100: default windows=%u picks=%u first_pick=%u(tile%u) "
                "fixed first_pick=%u(tile%u) fixed_tiles_equal=%d row_layout_tiles_equal=%d\n",
                batch_row(ebt, eli).windows, batch_row(ebt, eli).picks,
                fixed_c.first_default_pick, fixed_c.first_default_pick / 64,
                fixed_c.first_split_pick, fixed_c.first_split_pick / 64,
                int(fixed_c.tiles_equal), int(row_c.tiles_equal));
    ok(fixed_c.keys_equal && !fixed_c.tiles_equal,
       "fixed 128-window layout shifts picks to a different 64-key tile");
    ok(row_c.keys_equal && row_c.tiles_equal,
       "row.layout-preserving split matches default tile boundaries at pos100");

    note("== faults / signed map / error parity ==");
    Faults f{};
    f.missing = {17, 159777};
    f.malformed = {12345, 200000}; // 12345 selected below, 200000 unselected
    f.normalize();
    Lane fl = make_lane(p0, rows, 0, 3);
    // Row0 selects boundary values including missing 17 159777 and malformed 12345.
    std::array<i32, kIndexTopK> fp{};
    fill_picks(FAM_BOUNDARY, 0, p0, fl.n, fp);
    // Force exact fault picks into row0.
    fp[0] = 17; fp[1] = 159777; fp[2] = 12345; fp[3] = 159776;
    std::vector<i32> fprefix, foverflow;
    make_split_maps(fl, f, fprefix, foverflow);
    auto fb = make_batches(p0, rows, 2);
    RowCmp fc = compare_row_core(fl, fb[0], 0, 3, fp, f, fprefix, foverflow, SPLIT_FIXED_640);
    std::printf("faults: default_err=%d split_err=%d keys_equal=%d error_shape_equal=%d\n",
                fc.default_err, fc.split_err, int(fc.keys_equal), int(fc.error_shape_equal));
    ok(fc.default_err == 1 && fc.split_err == 2 && !fc.error_shape_equal,
       "malformed selected scale: private HM_NONFINITE vs dense HM_INVALID_ARGUMENT mismatch");
    // Missing page alone: skip both paths without error.
    std::array<i32, kIndexTopK> mp{};
    fill_picks(FAM_REPEATED, 0, p0, fl.n, mp);
    mp[0] = 17; mp[1] = 159776; mp[2] = 159777; mp[3] = 0;
    Faults only_missing{};
    only_missing.missing = {17, 159777};
    only_missing.normalize();
    make_split_maps(fl, only_missing, fprefix, foverflow);
    RowCmp mc = compare_row_core(fl, fb[0], 0, 3, mp, only_missing, fprefix, foverflow,
                                 SPLIT_FIXED_640);
    ok(mc.keys_equal && mc.error_shape_equal && mc.default_err == 0,
       "missing selected page maps to -1 and skips identically");
    // Malformed unselected group 200000 must not reject the dense all-groups build.
    Faults only_unselected_bad{};
    only_unselected_bad.malformed = {200000};
    only_unselected_bad.normalize();
    make_split_maps(fl, only_unselected_bad, fprefix, foverflow);
    RowCmp uc = compare_row_core(fl, fb[0], 0, 3, mp, only_unselected_bad, fprefix, foverflow,
                                 SPLIT_FIXED_640);
    ok(uc.keys_equal && uc.error_shape_equal && uc.default_err == 0,
       "unselected malformed group deferred, no rejection");
    // Future positive ID: default private reads it (no availability check),
    // shared dense map masks group >= available.
    std::array<i32, kIndexTopK> fut{};
    fill_picks(FAM_REPEATED, 0, p0, fl.n, fut);
    u32 avail0 = (p0 + 1) / 2;
    fut[0] = i32(avail0); // group 202752, within lane n=204800 and its page exists
    Faults nf{};
    make_split_maps(fl, nf, fprefix, foverflow);
    RowCmp xc = compare_row_core(fl, fb[0], 0, 3, fut, nf, fprefix, foverflow, SPLIT_FIXED_640);
    ok(!xc.keys_equal && xc.future_masked,
       "future positive ID is masked by shared map vs private no availability check");
    std::printf("future positive ID: split masked=%d keys_equal=%d (precondition: causal producer)\n",
                int(xc.future_masked), int(xc.keys_equal));
}

// ---- Negative controls: deliberate stale reuse / alias / map faults ----
static bool bytes_differ(const u8 *a, const u8 *b, size_t n) {
    return std::memcmp(a, b, n) != 0;
}
static void stale_controls() {
    note("== deliberate stale/reuse/alias negative controls ==");
    u8 a[kRowBytes], b[kRowBytes];
    // 1. Dense prefix reused across source refresh (2 -> 8): source fixture differs.
    make_group_row(0, 123, GS_VALID, a);
    make_group_row(1, 123, GS_VALID, b);
    ok(bytes_differ(a, b, kRowBytes), "stale prefix at layer 8 changes fetched bytes");
    // 2. Window reused across successor layers.
    u8 p0w[kWindowBytes], p1w[kWindowBytes], e0[kRowBytes], e1[kRowBytes];
    make_packed_window(2, 405600, p0w);
    make_packed_window(3, 405600, p1w);
    expand_window_row(p0w, e0);
    expand_window_row(p1w, e1);
    ok(bytes_differ(e0, e1, kRowBytes), "stale window across layer 2->3 changes fetched bytes");
    // 3. Overflow reused after tmp_bf16 is overwritten by apply_wo_a/FFN.
    u8 ovrow[kRowBytes], poison[kRowBytes];
    make_group_row(0, 159800, GS_VALID, ovrow);
    std::memset(poison, 0x5a, sizeof(poison));
    ok(bytes_differ(ovrow, poison, kRowBytes), "stale overflow after poison changes fetched bytes");
    // 4. Shape/start tag omitted: same rows count, shifted p0 changes window slots/bytes.
    Lane l1 = make_lane(405504, 4096, 0, 3);
    Lane l2 = make_lane(405512, 4096, 0, 3);
    u8 w1[kRowBytes], w2[kRowBytes];
    u8 pk1[kWindowBytes], pk2[kWindowBytes];
    make_packed_window(3, l1.w_start + 0, pk1);
    make_packed_window(3, l2.w_start + 0, pk2);
    expand_window_row(pk1, w1);
    expand_window_row(pk2, w2);
    ok(l1.w_start != l2.w_start && bytes_differ(w1, w2, kRowBytes),
       "omitted start/shape tag makes stale window mapping differ");
    // 5. Missing page must remain -1, not a valid zero-row index.
    Faults miss{};
    miss.missing = {17};
    miss.normalize();
    Lane fl = make_lane(405504, 4096, 0, 3);
    std::vector<i32> pm, om;
    make_split_maps(fl, miss, pm, om);
    ok(pm[kWinUnion + 17] == -1, "missing page map stays -1 (not zero-row slot)");
    // 6. Malformed unselected group must not reject dense build.
    Faults bad{};
    bad.malformed = {200000};
    bad.normalize();
    make_split_maps(fl, bad, pm, om);
    ok(om[200000 - kDensePrefix] == -2,
       "unselected malformed group stored sentinel -2, build not rejected");
    // 7. Index scratch aliases tmp_bf16; overflow before index consume corrupts picks.
    std::array<u8, 64> scratch{};
    u32 before = 0, after = 0;
    for (u32 i = 0; i < 16; ++i) scratch[4 * i] = u8(0x40 + i);
    std::memcpy(&before, scratch.data(), 4);
    // A BF16 row write at tmp_bf16 base overwrites the first bytes.
    make_group_row(0, 0, GS_VALID, a);
    std::memcpy(scratch.data(), a, scratch.size());
    std::memcpy(&after, scratch.data(), 4);
    ok(before != after, "overflow overwrite before index consume changes selector input");
    // 8. Cross-step reuse without tag reset after shape/position change.
    u8 bank_stale[kRowBytes], bank_fresh[kRowBytes];
    make_group_row(0, 777, GS_VALID, bank_stale);
    make_group_row(2, 777, GS_VALID, bank_fresh);
    ok(bytes_differ(bank_stale, bank_fresh, kRowBytes),
       "cross-layer/step stale bank fetch differs on changed source");
}

// ---- Persistent state, captures, speculative rollback, continuation ----
struct PersistentState {
    std::vector<u8> ring;        // [40][128][528]
    std::vector<u8> comp;        // 3 sources x 4*512 floats
    std::vector<i32> page_table; // 8192
    std::vector<u8> page_written; // 3 x 204900 bool
    std::vector<u32> page_ver;    // 3 x 204900 generation
    std::vector<u8> prefix;       // 2 capture ids x kPrefixBytes
    i64 eng_hist[3]{};
    u32 processed = 0;
    u32 next_page = 0;
    std::vector<i32> free_pages;
    u32 gen = 1;
};
constexpr u32 kMaxGroups = 204900;
constexpr u32 kPageTableStride = 8192;
static inline size_t ring_off(u32 layer, u32 slot) {
    return (size_t(layer) * kWindow + slot) * kWindowBytes;
}
static inline size_t pw_idx(u32 source, u32 g) { return size_t(source) * kMaxGroups + g; }
static inline u8 *comp_src(PersistentState &s, u32 src) {
    return s.comp.data() + size_t(src) * kCompPerSourceBytes;
}
static inline const u8 *comp_src(const PersistentState &s, u32 src) {
    return s.comp.data() + size_t(src) * kCompPerSourceBytes;
}
static inline u32 *comp_kv_word(u8 *cs, u32 slot, u32 d) {
    return reinterpret_cast<u32 *>(cs + size_t(slot) * kHeadDim * 4) + d;
}
static inline u32 *comp_gate_word(u8 *cs, u32 slot, u32 d) {
    return reinterpret_cast<u32 *>(cs + size_t(2 + slot) * kHeadDim * 4) + d;
}
static u32 comp_word(u32 comp_idx, u32 pos, u32 d, bool gate) {
    u64 seed = (u64(gate ? 0x9a7eULL : 0x6b0eULL) << 48) ^ (u64(comp_idx) << 40) ^
               (u64(pos) << 10) ^ d;
    return u32(mix64(seed));
}
static void comp_commit(PersistentState &s, u32 comp_idx, u32 start, u32 rows) {
    if (!rows) return;
    u8 *cs = comp_src(s, comp_idx);
    u32 first = rows > 1 ? rows - 2 : 0;
    for (u32 r = first; r < rows; ++r) {
        u32 pos = start + r;
        u32 slot = (pos & 1u);
        for (u32 d = 0; d < kHeadDim; ++d) {
            *comp_kv_word(cs, slot, d) = comp_word(comp_idx, pos, d, false);
            *comp_gate_word(cs, slot, d) = comp_word(comp_idx, pos, d, true);
        }
    }
}
static void ensure_pages(PersistentState &s, u32 end_tokens) {
    u32 pages = (end_tokens + kWindow - 1) / kWindow;
    for (u32 p = 0; p < pages; ++p) {
        if (s.page_table[p] != -1) continue;
        i32 id;
        if (!s.free_pages.empty()) {
            id = s.free_pages.back();
            s.free_pages.pop_back();
        } else {
            id = i32(s.next_page++);
        }
        s.page_table[p] = id;
    }
}
static void initialize_state(PersistentState &s, u32 processed) {
    s.ring.assign(size_t(kLayers) * kWindow * kWindowBytes, 0);
    s.comp.assign(kCompBytes, 0);
    s.page_table.assign(kPageTableStride, -1);
    s.page_written.assign(size_t(3) * kMaxGroups, 0);
    s.page_ver.assign(size_t(3) * kMaxGroups, 0);
    s.prefix.assign(2 * kPrefixBytes, 0);
    s.processed = processed;
    s.next_page = 0;
    s.free_pages.clear();
    s.gen = 1;
    s.eng_hist[0] = 0x1122334455667788LL;
    s.eng_hist[1] = 0x2233445566778899LL;
    s.eng_hist[2] = 0x33445566778899aaLL;
    // Ring prehistory: last 128 processed positions per layer, packed.
    for (u32 layer = 0; layer < kLayers; ++layer) {
        for (u32 j = 0; j < kWindow; ++j) {
            u32 pos = processed - kWindow + j;
            u8 p528[kWindowBytes];
            make_packed_window(layer, pos, p528);
            std::memcpy(s.ring.data() + ring_off(layer, pos % kWindow), p528, kWindowBytes);
        }
    }
    // Deterministic non-zero comp initial state.
    for (size_t i = 0; i < s.comp.size(); i += 4) {
        u32 w = u32(mix64(0xc0de0000ULL + i));
        std::memcpy(s.comp.data() + i, &w, 4);
    }
    // Page table up to processed, all ratio-two groups already written.
    ensure_pages(s, processed);
    for (u32 src = 0; src < 3; ++src) {
        for (u32 g = 0; g < processed / 2; ++g) {
            s.page_written[pw_idx(src, g)] = 1;
            s.page_ver[pw_idx(src, g)] = 7;
        }
    }
}
struct WindowTmp {
    u32 w_start = 0, w_end = 0, span = 0;
    std::vector<u8> packed; // span * 528
};
static WindowTmp build_window_tmp(const PersistentState &s, u32 layer, u32 p0, u32 cnt) {
    WindowTmp w{};
    w.w_start = p0 >= kWindow - 1 ? p0 - (kWindow - 1) : 0;
    w.w_end = p0 + cnt - 1;
    w.span = w.w_end - w.w_start + 1;
    w.packed.assign(size_t(w.span) * kWindowBytes, 0);
    for (u32 pos = w.w_start; pos <= w.w_end; ++pos) {
        u8 *dst = w.packed.data() + size_t(pos - w.w_start) * kWindowBytes;
        if (pos < p0) {
            std::memcpy(dst, s.ring.data() + ring_off(layer, pos % kWindow), kWindowBytes);
        } else {
            make_packed_window(layer, pos, dst);
        }
    }
    return w;
}
static bool window_tmp_canonical(const WindowTmp &w, u32 layer) {
    u8 exp[kWindowBytes];
    for (u32 pos = w.w_start; pos <= w.w_end; ++pos) {
        make_packed_window(layer, pos, exp);
        if (std::memcmp(exp, w.packed.data() + size_t(pos - w.w_start) * kWindowBytes,
                        kWindowBytes) != 0)
            return false;
    }
    return true;
}
static void ring_update(PersistentState &s, u32 layer, u32 p0, u32 cnt) {
    if (!cnt) return;
    u32 tail = std::min<u32>(cnt, kWindow);
    u32 first = p0 + cnt - tail;
    for (u32 pos = first; pos < p0 + cnt; ++pos) {
        u8 p528[kWindowBytes];
        make_packed_window(layer, pos, p528);
        std::memcpy(s.ring.data() + ring_off(layer, pos % kWindow), p528, kWindowBytes);
    }
}
struct Capture {
    u32 end;
    u32 id;
};
static void capture_window(PersistentState &s, const WindowTmp &w, u32 layer,
                           const Capture &c) {
    u32 idx = c.end - kWindow - w.w_start;
    if (idx + kWindow > w.span) return;
    std::memcpy(s.prefix.data() + size_t(c.id) * kPrefixBytes +
                    size_t(layer) * kWindow * kWindowBytes,
                w.packed.data() + size_t(idx) * kWindowBytes,
                size_t(kWindow) * kWindowBytes);
}
static void make_pair_bytes(u32 source, u32 group, bool gate, u8 *out4096) {
    for (u32 i = 0; i < 4096; i += 4) {
        u32 w = u32(mix64((u64(gate ? 0x9911ULL : 0x7711ULL) << 48) ^
                          (u64(source) << 40) ^ (u64(group) << 8) ^ i));
        std::memcpy(out4096 + i, &w, 4);
    }
}
static void capture_comp(PersistentState &s, u32 source, u32 comp_idx, u32 lane_p0,
                         const Capture &c) {
    // do_attention_layer: pair = end/2 - p0/2 - 1, copy kv pair then gate pair.
    if (c.end & 1u) return;
    i64 idx = i64(c.end / 2) - i64(lane_p0 / 2) - 1;
    if (idx < 0) return;
    u32 group = c.end / 2 - 1;
    size_t off = kSpecSnapWinBytes + size_t(comp_idx) * 4 * kHeadDim * sizeof(float);
    u8 kv[4096], gate[4096];
    make_pair_bytes(source, group, false, kv);
    make_pair_bytes(source, group, true, gate);
    std::memcpy(s.prefix.data() + size_t(c.id) * kPrefixBytes + off, kv, 4096);
    std::memcpy(s.prefix.data() + size_t(c.id) * kPrefixBytes + off + 4096, gate, 4096);
}
static void hist_step(i64 hist[3], u32 pos) {
    i64 v = i64(mix64(u64(pos) ^ 0xe0e0d130ULL));
    hist[0] = hist[1];
    hist[1] = hist[2];
    hist[2] = v;
}
static void update_hist_range(PersistentState &s, u32 p0, u32 rows) {
    for (u32 r = 0; r < rows; ++r) hist_step(s.eng_hist, p0 + r);
}

struct SplitTag {
    bool valid = false;
    u32 layer = 0, slot = 0, start = 0, count = 0, source = 0;
};
struct SplitRunStats {
    u64 dense_source_builds = 0, dense_overflow_rebuilds = 0, window_builds = 0;
    u64 stale_reuse_errors = 0, bank_prefix_reuses = 0;
    SplitTag tag[2];
};
struct LanePart {
    u32 start, count;
    u32 half; // 0/1 bank half
    bool prefill_kind; // slot.kind==1
};
struct SpecJournal {
    u32 rows = 0;
    std::vector<u8> b; // 40 * rows * 528
};
struct SpecSnapshot {
    std::vector<u8> comp;
    i64 hist[3]{};
    u32 start_page = 0, last_page = 0;
    std::vector<i32> original_pages;
};
static void save_spec_snapshot(PersistentState &s, u32 p0, u32 rows, SpecSnapshot &snap) {
    snap.comp = s.comp;
    std::copy_n(s.eng_hist, 3, snap.hist);
    snap.start_page = p0 / kWindow;
    snap.last_page = (p0 + rows - 1) / kWindow;
    snap.original_pages.clear();
    for (u32 p = snap.start_page; p <= snap.last_page; ++p)
        snap.original_pages.push_back(s.page_table[p]);
}
static void journal_save_layer(SpecJournal &j, const PersistentState &s, u32 layer,
                               u32 p0, u32 cnt) {
    if (!j.rows || j.rows != cnt) return;
    for (u32 r = 0; r < cnt; ++r) {
        u32 pos = p0 + r;
        const u8 *old = s.ring.data() + ring_off(layer, pos % kWindow);
        std::memcpy(j.b.data() + (size_t(layer) * j.rows + r) * kWindowBytes, old,
                    kWindowBytes);
    }
}
static void ring_restore_span(PersistentState &s, const SpecJournal &j, u32 p0,
                              u32 valid_rows, u32 rows) {
    if (!j.rows || j.rows != rows) return;
    for (u32 layer = 0; layer < kLayers; ++layer) {
        for (u32 r = valid_rows; r < rows; ++r) {
            u32 pos = p0 + r;
            const u8 *src = j.b.data() + (size_t(layer) * j.rows + r) * kWindowBytes;
            std::memcpy(s.ring.data() + ring_off(layer, pos % kWindow), src, kWindowBytes);
        }
    }
}
static void rollback_spec(PersistentState &s, const SpecJournal &j,
                          const SpecSnapshot &snap, u32 p0, u32 rows, u32 valid_rows,
                          bool recompute_comp, bool restore_pages) {
    ring_restore_span(s, j, p0, valid_rows, rows);
    if (recompute_comp) {
        s.comp = snap.comp;
        for (u32 c = 0; c < 3; ++c) comp_commit(s, c, p0, valid_rows);
    }
    if (restore_pages) {
        for (u32 p = (p0 + valid_rows - 1) / kWindow + 1; p <= snap.last_page; ++p) {
            u32 idx = p - snap.start_page;
            if (snap.original_pages[idx] == -1 && s.page_table[p] != -1) {
                s.free_pages.push_back(s.page_table[p]);
                s.page_table[p] = -1;
            }
        }
    }
    std::copy_n(snap.hist, 3, s.eng_hist);
    for (u32 r = 0; r < valid_rows; ++r) hist_step(s.eng_hist, p0 + r);
}
static void run_layers(PersistentState &s, const std::vector<LanePart> &lanes,
                       bool split_mode, bool spec_verify, const std::vector<Capture> &captures,
                       SpecJournal *journal, SplitRunStats *stats, u64 &window_bad,
                       u32 step_gen) {
    for (u32 layer = 0; layer < kLayers; ++layer) {
        u32 cr = (layer < 2 || layer >= kLayers) ? 0 : (layer < 20 ? 2 : 1);
        bool kv_src = (layer == 2 || layer == 8 || layer == 14 || layer == 20);
        bool idx_src = (layer == 2 || layer == 8 || layer == 14 || layer == 20 ||
                        layer == 24 || layer == 28 || layer == 32 || layer == 36);
        (void)idx_src;
        for (const LanePart &lp : lanes) {
            u32 start = lp.start, cnt = lp.count;
            WindowTmp wt = build_window_tmp(s, layer, start, cnt);
            if (!window_tmp_canonical(wt, layer)) ++window_bad;
            for (const Capture &c : captures)
                if (c.end > start && c.end <= start + cnt) capture_window(s, wt, layer, c);
            if (journal && spec_verify && !lp.prefill_kind && cnt > 1)
                journal_save_layer(*journal, s, layer, start, cnt);
            ring_update(s, layer, start, cnt);
            if (cr > 0 && kv_src) {
                if (cr == 2) {
                    u32 comp_idx = layer == 2 ? 0 : layer == 8 ? 1 : 2;
                    u32 source = layer < 8 ? 0 : layer < 14 ? 1 : 2;
                    comp_commit(s, comp_idx, start, cnt);
                    for (const Capture &c : captures)
                        if (c.end > start && c.end <= start + cnt)
                            capture_comp(s, source, comp_idx, start, c);
                    u32 gcount = (start + cnt) / 2 - start / 2;
                    if (gcount) {
                        ensure_pages(s, start + cnt);
                        u32 g0 = start / 2;
                        for (u32 gg = 0; gg < gcount; ++gg) {
                            u32 g = g0 + gg;
                            if (g < kMaxGroups) {
                                s.page_written[pw_idx(source, g)] = 1;
                                s.page_ver[pw_idx(source, g)] = step_gen;
                            }
                        }
                    }
                } else {
                    u32 gcount = cnt; // ratio one
                    if (gcount) ensure_pages(s, start + cnt);
                }
            }
            if (split_mode && !spec_verify && cnt > 256 && layer >= 2 && layer <= 19) {
                u32 source = layer < 8 ? 0 : layer < 14 ? 1 : 2;
                Lane ll = make_lane(start, cnt, source, layer);
                SplitTag &tag = stats->tag[lp.half & 1u];
                bool is_source = (layer == 2 || layer == 8 || layer == 14);
                bool contiguous = tag.valid && tag.layer + 1 == layer;
                bool same_shape = contiguous && tag.slot == 0 && tag.start == start &&
                                  tag.count == cnt && tag.source == source;
                bool reuse_ok = same_shape && !is_source;
                if (reuse_ok) {
                    stats->dense_overflow_rebuilds += ll.ov;
                    stats->bank_prefix_reuses += 1;
                    tag.layer = layer; // UnpackedRows::update advances the tag on every call
                } else {
                    if (contiguous && !is_source && !same_shape)
                        ++stats->stale_reuse_errors;
                    stats->dense_source_builds += ll.n;
                    tag = {true, layer, 0, start, cnt, source};
                }
                stats->window_builds += ll.span;
            }
        }
    }
}
struct StateDiff {
    bool equal = true;
    std::string first;
};
static StateDiff compare_states(const PersistentState &a, const PersistentState &b) {
    StateDiff d{};
    auto chk = [&](bool same, const char *name) {
        if (!same && d.equal) { d.equal = false; d.first = name; }
    };
    chk(a.ring == b.ring, "window_ring");
    chk(a.comp == b.comp, "comp_state");
    chk(a.page_table == b.page_table, "page_table");
    chk(a.page_written == b.page_written, "page_written");
    chk(a.page_ver == b.page_ver, "page_ver");
    chk(a.prefix == b.prefix, "prefix_data");
    chk(std::memcmp(a.eng_hist, b.eng_hist, sizeof(a.eng_hist)) == 0, "eng_hist");
    chk(a.processed == b.processed, "processed");
    chk(a.next_page == b.next_page && a.free_pages == b.free_pages, "page_alloc");
    return d;
}

static void state_spec_phase() {
    note("== persistent state / two-lane boundary / captures / speculative rejection ==");
    const u32 p0_init = 401408; // 98 * 4096, even, 3136 pages
    PersistentState base;
    initialize_state(base, p0_init);
    std::vector<Capture> captures = {{405632, 0}, {406528, 1}};
    std::vector<LanePart> prefill_lanes = {{401408, 4096, 0, true}, {405504, 4096, 1, true}};
    auto run_prefill = [&](bool split, SplitRunStats *st) {
        PersistentState s = base;
        update_hist_range(s, 401408, 8192);
        u64 wb = 0;
        run_layers(s, prefill_lanes, split, false, captures, nullptr, st, wb, 10);
        s.processed += 8192;
        ok(wb == 0, std::string("prefill lane window_tmp canonical") + (split ? " split" : " default"));
        return s;
    };
    SplitRunStats split_stats{};
    PersistentState sd = run_prefill(false, nullptr);
    PersistentState ss = run_prefill(true, &split_stats);
    StateDiff d = compare_states(sd, ss);
    ok(d.equal, "after 8192 two-lane prefill default==split state " + d.first);
    ok(sd.processed == 409600, "prefill processed=409600");
    ok(sd.page_table[3167] != -1 && sd.page_table[3168] != -1 && sd.page_table[3199] != -1,
       "two-lane page allocation reaches page 3199");
    std::printf("split recurrence stats: source_builds=%llu overflow_rebuilds=%llu "
                "prefix_reuses=%llu window_builds=%llu stale_errors=%llu\n",
                (unsigned long long)split_stats.dense_source_builds,
                (unsigned long long)split_stats.dense_overflow_rebuilds,
                (unsigned long long)split_stats.bank_prefix_reuses,
                (unsigned long long)split_stats.window_builds,
                (unsigned long long)split_stats.stale_reuse_errors);
    ok(split_stats.dense_source_builds == 3ull * (202752ull + 204800ull),
       "split source dense builds = 3*(202752+204800) over layers 2/8/14 and two lanes");
    ok(split_stats.dense_overflow_rebuilds == 15ull * (42975ull + 45023ull),
       "split overflow rebuilds = 15*(42975+45023) over five-successor blocks");
    ok(split_stats.bank_prefix_reuses == 30ull, "split prefix reused on 15 successors x 2 lanes");
    ok(split_stats.window_builds == 18ull * 4223ull * 2ull,
       "split window builds = 18*4223*2 lanes");
    ok(split_stats.stale_reuse_errors == 0, "no stale tag reuse in positive split recurrence");
    // Prefix captures byte parity (window and comp-pair regions are non-zero).
    u64 cap_nonzero = 0;
    for (u8 v : sd.prefix) if (v) ++cap_nonzero;
    ok(cap_nonzero > 100000, "prefix captures wrote window/comp bytes");
    ok(sd.prefix == ss.prefix, "prefix capture bytes default==split");

    // Decode step at p0=409600, cnt=1 (ratio-two gcount=0; ratio-one layer20 allocates page 3200).
    auto run_step = [&](PersistentState s, u32 start, u32 cnt, bool prefill_kind,
                        bool spec_verify, SpecJournal *journal, u64 *wb, u32 gen,
                        bool split_path = false, SplitRunStats *st = nullptr) {
        std::vector<LanePart> lanes = {{start, cnt, (start == p0_init ? 0u : 1u), prefill_kind}};
        update_hist_range(s, start, cnt);
        u32 before_written = 0;
        (void)before_written;
        run_layers(s, lanes, split_path, spec_verify, {}, journal, st, *wb, gen);
        return s;
    };
    u64 wb = 0;
    PersistentState sd_dec = run_step(sd, 409600, 1, false, false, nullptr, &wb, 11);
    PersistentState ss_dec = run_step(ss, 409600, 1, false, false, nullptr, &wb, 11);
    ok(wb == 0, "decode step window_tmp canonical");
    ok(compare_states(sd_dec, ss_dec).equal, "decode after prefill default==split");
    sd_dec.processed += 1;
    ss_dec.processed += 1;
    ok(sd_dec.processed == 409601 && sd_dec.page_table[3200] != -1,
       "decode layer20 ensure_pages allocates page3200");

    // Speculative verification at odd p0=409601, rows=8, valid_rows=4.
    const u32 sp0 = 409601, srows = 8, valid_rows = 4;
    ok(srows <= kSpecMaxRows - 1 && srows <= kSpecBatchRows, "spec test rows fit spec snapshot capacity");
    SpecJournal jd{}, js{};
    jd.rows = js.rows = srows;
    jd.b.assign(size_t(kLayers) * srows * kWindowBytes, 0);
    js.b.assign(size_t(kLayers) * srows * kWindowBytes, 0);
    SpecSnapshot snapd{}, snaps{};
    save_spec_snapshot(sd_dec, sp0, srows, snapd);
    save_spec_snapshot(ss_dec, sp0, srows, snaps);
    wb = 0;
    PersistentState sd_spec = run_step(sd_dec, sp0, srows, false, true, &jd, &wb, 12);
    PersistentState ss_spec = run_step(ss_dec, sp0, srows, false, true, &js, &wb, 12);
    ok(wb == 0, "spec-step window_tmp canonical");
    ok(jd.b == js.b, "spec journal bytes default==split");
    // Check stale draft rows past valid_rows exist in page_ver before rollback.
    ok(sd_spec.page_ver[pw_idx(0, 204802)] == 12 && sd_spec.page_ver[pw_idx(0, 204803)] == 12,
       "spec step packs draft groups 204802/204803 into page 3200");
    rollback_spec(sd_spec, jd, snapd, sp0, srows, valid_rows, true, true);
    rollback_spec(ss_spec, js, snaps, sp0, srows, valid_rows, true, true);
    sd_spec.processed += valid_rows;
    ss_spec.processed += valid_rows;
    ok(sd_spec.processed == 409605, "post-rejection processed=409605");
    ok(compare_states(sd_spec, ss_spec).equal, "post-rejection state default==split");
    // Stale page rows for uncommitted groups remain (shared page not released).
    ok(sd_spec.page_table[3200] != -1 && sd_spec.page_ver[pw_idx(0, 204802)] == 12,
       "shared page3200 retained; draft rows 204802 stale until overwrite");
    // Exact journal restoration: rejected rows 4..7 equal saved pre-step bytes;
    // committed rows 0..3 retain the current packed fixture.
    {
        bool restored_ok = true, kept_ok = true;
        for (u32 layer = 0; layer < kLayers; ++layer) {
            for (u32 r = valid_rows; r < srows; ++r) {
                const u8 *now = sd_spec.ring.data() + ring_off(layer, (sp0 + r) % kWindow);
                const u8 *saved = jd.b.data() + (size_t(layer) * srows + r) * kWindowBytes;
                if (std::memcmp(now, saved, kWindowBytes) != 0) restored_ok = false;
            }
            for (u32 r = 0; r < valid_rows; ++r) {
                u8 p528[kWindowBytes];
                make_packed_window(layer, sp0 + r, p528);
                const u8 *now = sd_spec.ring.data() + ring_off(layer, (sp0 + r) % kWindow);
                if (std::memcmp(now, p528, kWindowBytes) != 0) kept_ok = false;
            }
        }
        ok(restored_ok, "ring restore writes exact journal bytes for rejected rows 4..7");
        ok(kept_ok, "committed spec rows 0..3 keep current packed window bytes");
    }
    // Continuation step p0=409605, cnt=1: overwrites stale group 204802; checks window prehistory.
    wb = 0;
    PersistentState sd_cont = run_step(sd_spec, 409605, 1, false, false, nullptr, &wb, 13);
    PersistentState ss_cont = run_step(ss_spec, 409605, 1, false, false, nullptr, &wb, 13);
    ok(wb == 0, "post-rejection continuation window_tmp canonical (ring restored)");
    sd_cont.processed += 1;
    ss_cont.processed += 1;
    ok(compare_states(sd_cont, ss_cont).equal, "post-rejection continuation default==split");
    ok(sd_cont.page_ver[pw_idx(0, 204802)] == 13,
       "continuation overwrites stale draft group 204802 with new generation");
    // Negative controls for rollback components.
    {
        PersistentState bad = ss_spec;
        bad.comp = snaps.comp; // restored snapshot but no valid-row recompute
        ok(bad.comp != ss_spec.comp, "omitting comp recompute changes comp_state bytes");
    }
    {
        // Skip page overwrite in continuation: old draft gen 12 remains vs required 13.
        ok(sd_spec.page_ver[pw_idx(0, 204802)] == 12 &&
               sd_cont.page_ver[pw_idx(0, 204802)] == 13,
           "skipping continuation page overwrite leaves stale draft gen 12");
    }
    {
        // Ring order negative control: build lane window_tmp after ring_update.
        PersistentState b = base;
        u32 layer = 3, start = 405504, cnt = 4096;
        ring_update(b, layer, start, cnt);
        WindowTmp bad = build_window_tmp(b, layer, start, cnt);
        ok(!window_tmp_canonical(bad, layer),
           "ring_update before window_build_temp corrupts lane prehistory");
    }
    {
        // Missing journal restore: continue from unrolled-back ring slots 4..7.
        PersistentState bad = sd_spec;
        // Put draft row bytes back at slots for rows 4..7 to simulate skipped restore.
        for (u32 layer = 0; layer < kLayers; ++layer)
            for (u32 r = valid_rows; r < srows; ++r) {
                u8 p528[kWindowBytes];
                make_packed_window(layer, sp0 + r, p528);
                std::memcpy(bad.ring.data() + ring_off(layer, (sp0 + r) % kWindow), p528,
                            kWindowBytes);
            }
        u64 badwb = 0;
        PersistentState bad2 = run_step(bad, 409605, 1, false, false, nullptr, &badwb, 13);
        ok(badwb > 0, "skipping ring restore corrupts next-step window prehistory");
        (void)bad2;
    }
    // A second rejection crosses a newly allocated page: p0=409599 (page 3199
    // existing), rows 8 allocate page 3200, valid_rows=1 must release page 3200.
    {
        PersistentState sp = sd;
        sp.processed = 409599;
        sp.page_table[3200] = -1;
        SpecJournal jp{};
        jp.rows = srows;
        jp.b.assign(size_t(kLayers) * srows * kWindowBytes, 0);
        SpecSnapshot snap{};
        save_spec_snapshot(sp, 409599, srows, snap);
        u64 wbp = 0;
        PersistentState spr = run_step(sp, 409599, srows, false, true, &jp, &wbp, 14);
        ok(wbp == 0 && spr.page_table[3200] != -1,
           "p0=409599 spec step newly allocates page 3200");
        PersistentState before_rb = spr;
        rollback_spec(spr, jp, snap, 409599, srows, 1, true, true);
        ok(spr.page_table[3200] == -1, "valid_rows=1 releases newly allocated page 3200");
        bool released_id = false;
        for (i32 id : spr.free_pages) if (id == 3200) released_id = true;
        ok(released_id, "page 3200 returned to free list on rollback");
        PersistentState skip = before_rb;
        rollback_spec(skip, jp, snap, 409599, srows, 1, true, false);
        ok(skip.page_table[3200] != -1,
           "skipping page rollback leaves page 3200 allocated (negative control)");
    }
}

int main() {
    note("D130 split-bank challenger (native CPU L2 model; no upstream execution)");
    arithmetic_phase();
    semantics_phase();
    stale_controls();
    byte_parity_phase();
    state_spec_phase();
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    char buf[256];
    std::snprintf(buf, sizeof(buf), "checks=%d failures=%d maxrss_kib=%ld", g_checks, g_fail,
                  ru.ru_maxrss);
    note(buf);
    return g_fail ? 1 : 0;
}
