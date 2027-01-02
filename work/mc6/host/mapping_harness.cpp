// MC6 host mapping control.
//
// Compiles the production build and index kernels from
// tree/runtime/src/runtime_ops.hip verbatim (host/extract.py) and runs them
// on the host with the payload decode replaced by tag writers, so a wrong
// region, slot, offset, page or column order is visible as a wrong tag.
// The split route's row address is resolved with the real
// hm::attention_row<true> from hip/pages.hpp.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <sys/mman.h>
#include <vector>

struct HmDim3 {
    uint32_t x, y, z;
};
static thread_local HmDim3 g_blockIdx{0, 0, 0}, g_blockDim{256, 1, 1}, g_threadIdx{0, 0, 0};
#define blockIdx g_blockIdx
#define blockDim g_blockDim
#define threadIdx g_threadIdx
#define __device__
#define __global__
#define __forceinline__ inline

static inline bool hm_any(const std::function<bool()> &f) {
    uint32_t save = g_threadIdx.x, base = save & ~31u;
    bool any = false;
    for (uint32_t lane = base; lane < base + 32u; ++lane) {
        g_threadIdx.x = lane;
        any = any || f();
    }
    g_threadIdx.x = save;
    return any;
}
#define __any(x) hm_any([&]() -> bool { return (x); })

#include "runtime_internal.hpp"
#include "pages.hpp"

namespace hm {
inline void reject(uint32_t *err, hm_status_t code = HM_NONFINITE) {
    if (!err) return;
    uint32_t expected = 0;
    __atomic_compare_exchange_n(err, &expected, uint32_t(code), false, __ATOMIC_RELAXED,
                                __ATOMIC_RELAXED);
}
} // namespace hm

namespace hmrt {
namespace ops {
namespace {
static const uint8_t *g_pages_base = nullptr;
static const uint8_t *g_win_base = nullptr;

// Tag writers. A tag names the exact source record, so any later address,
// slot or order mistake shows up as a different tag. Tag 0 means absent.
__device__ __forceinline__ void unpack_window_row(const uint8_t *s, uint16_t *d, uint32_t t,
                                                  unsigned *err) {
    (void)err;
    if (t == 0) {
        uint32_t tag = uint32_t((size_t(s) - size_t(g_win_base)) / kWindowBytes) + 1u;
        d[0] = uint16_t(tag);
        d[1] = uint16_t(tag >> 16);
    } else {
        d[2u * t] = 0;
        d[2u * t + 1u] = 0;
    }
}
// Same control flow as the device helper: an invalid E4M3 scale rejects the
// caller's sentinel and leaves the row unusable.
__device__ __forceinline__ void unpack_latent_row(const uint8_t *lat, uint16_t *d, uint32_t t,
                                                  unsigned *err) {
    unsigned code = lat[256u + t / 8u];
    if (!valid_latent_scale(code)) {
        if (err && !(t % 8)) hm::reject(err);
        d[2u * t] = 0;
        d[2u * t + 1u] = 0;
        return;
    }
    if (t == 0) {
        uint32_t tag = uint32_t((size_t(lat) - size_t(g_pages_base)) >> 8) + 1u;
        d[0] = uint16_t(tag);
        d[1] = uint16_t(tag >> 16);
    } else {
        d[2u * t] = 0;
        d[2u * t + 1u] = 0;
    }
}

#include "gen_kernels.inc"

} // namespace
} // namespace ops

using namespace hmrt;

static inline uint32_t row_tag(const uint16_t *row) { return uint32_t(row[0]) | (uint32_t(row[1]) << 16); }

template <class F> static void run_block(F &&body, uint32_t bx, uint32_t by, uint32_t threads) {
    g_blockIdx = {bx, by, 0};
    g_blockDim = {threads, 1, 1};
    for (uint32_t t = 0; t < threads; ++t) {
        g_threadIdx = {t, 0, 0};
        body();
    }
}

struct Shape {
    const char *name;
    uint32_t p0, count;
    bool adversarial;
};

struct Result {
    uint64_t columns = 0, mismatches = 0, masked_only = 0;
    uint32_t first_row = 0, first_col = 0;
    uint32_t first_base = 0, first_split = 0, first_want = 0;
};

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static inline uint32_t next_random() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return uint32_t(g_rng >> 16);
}

int main(int argc, char **argv) {
    const bool shift_control = argc > 1 && !std::strcmp(argv[1], "--shift-split");
    const uint32_t source = HM_SOURCE_2;
    const uint32_t rows_per_page = uint32_t(kWindow) / 2u;

    // ---- synthetic page store ------------------------------------------
    const uint32_t page_count = 3300;
    const size_t page_bytes = size_t(page_count) * HM_KV_PAGE_BYTES;
    auto *pages = static_cast<uint8_t *>(mmap(nullptr, page_bytes, PROT_READ | PROT_WRITE,
                                              MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    if (pages == MAP_FAILED) return 2;
    for (uint32_t p = 0; p < page_count; ++p)
        for (uint32_t rp = 0; rp < 64u; ++rp) {
            uint8_t *lat = pages + size_t(p) * HM_KV_PAGE_BYTES + size_t(rp) * HM_LATENT_BYTES;
            std::memset(lat + 256, 64, 32); // one valid E4M3 scale code per eight values
        }
    ops::g_pages_base = pages;

    std::vector<uint32_t> table(kPageTableStride, 0);
    for (uint32_t i = 0; i < kPageTableStride; ++i) table[i] = (i * 7u + 3u) % page_count;
    // One logical page deliberately absent and one latent row deliberately malformed.
    table[5] = page_count;
    {
        uint8_t *lat = pages + size_t(table[9]) * HM_KV_PAGE_BYTES + size_t(17u) * HM_LATENT_BYTES;
        std::memset(lat + 256, 0, 32); // scale code 0 is invalid
    }

    const Shape shapes[] = {
        {"405504/4096 target prefill", 405504, 4096, false},
        {"409600/1024 long prefill", 409600, 1024, false},
        {"409600/64 short prefill", 409600, 64, false},
        {"409600/2 two-row continuation", 409600, 2, false},
        {"405504/4096 adversarial picks", 405504, 4096, true},
    };

    int failures = 0;
    for (const Shape &shape : shapes) {
        const uint32_t p0 = shape.p0, count = shape.count, cr = 2;
        const uint32_t w_end = p0 + count - 1;
        const uint32_t w_start = p0 >= uint32_t(kWindow - 1) ? p0 - uint32_t(kWindow - 1) : 0;
        const uint32_t win_span = w_end - w_start + 1;
        const uint32_t n_run = (w_end + 1) / 2;
        ops::SplitKvRequest request{};
        request.p0 = p0;
        request.count = count;
        request.cr = cr;
        request.prefill = true;
        request.selected = false;
        request.scratch_aligned = true;
        const ops::SplitKvPlan plan = ops::split_kv_plan(request);
        const ops::SplitKv &layout = plan.layout;
        if (layout.win_span != win_span || layout.slots != win_span + n_run) {
            std::printf("    FAIL: layout does not match the run geometry\n");
            ++failures;
        }
        const uint32_t dense = shift_control ? layout.dense + 1u : layout.dense;

        // ---- run window and picks ---------------------------------------
        std::vector<uint8_t> win(size_t(kAttnBatchRows + kWindow) * kWindowBytes, 0);
        ops::g_win_base = win.data();
        std::vector<uint32_t> picks(size_t(count) * kIndexTopK, 0);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t pos = p0 + i;
            const uint32_t available = (pos + 1) / cr;
            for (uint32_t t = 0; t < uint32_t(kIndexTopK); ++t) {
                uint32_t g = available ? next_random() % available : 0;
                if (shape.adversarial && t == 3) g = available + 5; // out-of-range pick
                picks[size_t(i) * kIndexTopK + t] = g;
            }
        }

        // ---- split build -------------------------------------------------
        std::vector<uint16_t> low(size_t(layout.win_span + layout.dense) * kHeadDim, 0);
        std::vector<int32_t> low_map(layout.win_span + layout.dense, 0);
        std::vector<uint16_t> hi(size_t(layout.overflow) * kHeadDim, 0);
        std::vector<int32_t> hi_map(layout.overflow, 0);
        uint32_t err_base = 0, err_split = 0;
        for (uint32_t row = 0; row < layout.win_span + dense + layout.overflow; ++row)
            run_block([&] {
                ops::k_attn_kv_split_build(win.data(), layout.win_span, pages, table.data(),
                                           page_count, source, dense, layout.overflow, low.data(),
                                           low_map.data(), hi.data(), hi_map.data(), &err_split);
            }, row, 0, 256);

        // ---- per batch comparison ---------------------------------------
        Result result{};
        std::vector<uint16_t> batch_bank;
        std::vector<int32_t> batch_idx, split_idx;
        for (uint32_t off = 0; off < count;) {
            const LongKvBatch batch(p0 + off, count - off, cr);
            batch_bank.assign(size_t(batch.slots()) * kHeadDim, 0);
            batch_idx.assign(size_t(batch.rows) * batch.stride, 0);
            split_idx.assign(size_t(batch.rows) * batch.stride, 0);
            const uint32_t windows = (batch.span + batch.rows - 1) / batch.rows;
            const uint8_t *batch_win = win.data() + size_t(batch.window_start - w_start) * kWindowBytes;
            for (uint32_t by = 0; by < batch.rows; ++by)
                for (uint32_t bx = 0; bx < batch.max_picks + windows; ++bx)
                    run_block([&] {
                        ops::k_attn_kv_build_batch(batch_win, batch, pages, table.data(), page_count,
                                                   source,
                                                   reinterpret_cast<const int32_t *>(
                                                       picks.data() + size_t(off) * kIndexTopK),
                                                   batch_bank.data(), batch_idx.data(), false,
                                                   &err_base);
                    }, bx, by, 256);
            std::vector<uint32_t> positions(batch.rows);
            for (uint32_t bi = 0; bi < batch.rows; ++bi) positions[bi] = p0 + off + bi;
            for (uint32_t by = 0; by < batch.rows; ++by)
                for (uint32_t bx = 0; bx < (batch.stride + 255) / 256; ++bx)
                    run_block([&] {
                        ops::k_split_kv_indices(split_idx.data(), batch, positions.data(), w_start,
                                                layout.win_span, cr, dense,
                                                picks.data() + size_t(off) * kIndexTopK,
                                                low_map.data(), hi_map.data(), &err_split);
                    }, bx, by, 256);
            for (uint32_t bi = 0; bi < batch.rows; ++bi) {
                const uint32_t pos = p0 + off + bi;
                const uint32_t lo = pos >= uint32_t(kWindow - 1) ? pos - uint32_t(kWindow - 1) : 0;
                const uint32_t window = pos + 1 - lo;
                const uint32_t available = (pos + 1) / cr;
                for (uint32_t c = 0; c < batch.stride; ++c) {
                    const int32_t b = batch_idx[size_t(bi) * batch.stride + c];
                    const int32_t s = split_idx[size_t(bi) * batch.stride + c];
                    const uint32_t base_tag = b < 0 ? 0 : row_tag(batch_bank.data() + size_t(b) * kHeadDim);
                    const uint32_t split_tag =
                        s < 0 ? 0
                              : row_tag(hm::attention_row<true>(low.data(), hi.data(), layout.split, s));
                    uint32_t want;
                    bool masked = false;
                    if (c < window) {
                        want = (lo + c - w_start) + 1u;
                    } else {
                        const uint32_t t = c - window;
                        if (t >= uint32_t(kIndexTopK) || t >= available) {
                            want = 0;
                        } else {
                            const uint32_t g = picks[size_t(off + bi) * kIndexTopK + t];
                            if (g >= available) {
                                want = 0;
                                masked = true;
                            } else {
                                const uint32_t page = table[g / rows_per_page];
                                const uint32_t rp = 64u * source + g % rows_per_page;
                                const size_t offset =
                                    size_t(page) * HM_KV_PAGE_BYTES + size_t(rp) * HM_LATENT_BYTES;
                                const bool malformed = page == table[9] && rp == 17u;
                                want = (page >= page_count || malformed) ? 0
                                                                          : uint32_t(offset >> 8) + 1u;
                            }
                        }
                    }
                    ++result.columns;
                    if (split_tag != want) {
                        if (!result.mismatches) {
                            result.first_row = off + bi;
                            result.first_col = c;
                            result.first_base = base_tag;
                            result.first_split = split_tag;
                            result.first_want = want;
                        }
                        ++result.mismatches;
                    }
                    if (masked && base_tag != split_tag) ++result.masked_only;
                }
            }
            off += batch.rows;
        }
        const bool ok = result.mismatches == 0 && err_base == err_split;
        std::printf("%-34s use=%d overflow=%u dense=%u split=%u slots=%u batch_rows=%llu "
                    "split_rows=%llu columns=%llu mismatches=%llu masked_only=%llu err=%u/%u %s\n",
                    shape.name, int(plan.use), layout.overflow, dense, layout.split, layout.slots,
                    (unsigned long long)plan.batch_rows, (unsigned long long)plan.split_rows,
                    (unsigned long long)result.columns, (unsigned long long)result.mismatches,
                    (unsigned long long)result.masked_only, err_base, err_split,
                    ok ? "OK" : "FAIL");
        if (!ok) {
            std::printf("    first divergence row %u col %u base %u split %u want %u\n",
                        result.first_row, result.first_col, result.first_base, result.first_split,
                        result.first_want);
            ++failures;
        }
        if (shape.adversarial && !shift_control && result.masked_only == 0) {
            std::printf("    FAIL: adversarial picks produced no masked divergence\n");
            ++failures;
        }
    }
    munmap(pages, page_bytes);
    std::printf("%s\n", failures ? "MAPPING CONTROL FAILED" : "MAPPING CONTROL PASSED");
    return failures ? 1 : 0;
}
} // namespace hmrt

int main(int argc, char **argv) { return hmrt::main(argc, argv); }
