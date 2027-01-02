// CPU model of the four kernel entry points that tests/test_index_shared.cpp
// calls. Never shipped.
//
// Host-side validation is copied from hip/index.hip (launch_index,
// select_scores) and hip/common.hpp (aligned, overlaps, valid). The device side
// models the reachability, rejection and emitted-peak rules of
// index_tile16_v2 and the selector, so the differential row policy is what the
// test actually measures. Scores come from the host oracle ref::index, which
// is the same oracle the test compares against; see REPORT.md for what that
// makes tautological and what stays discriminating.
#include "double_api.h"

#include "halomesh_kernels.h"
#include "hip/pages.hpp"
#include "hip/selection.hpp"
#include "tests/oracle.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>
#include <vector>

namespace {

// hip/common.hpp:26-38
bool aligned(const void *p, unsigned n = 16) {
    return p && (reinterpret_cast<uintptr_t>(p) & (n - 1)) == 0;
}
bool overlaps(const void *a, size_t an, const void *b, size_t bn) {
    if (!a || !b || !an || !bn) return false;
    uintptr_t x = uintptr_t(a), y = uintptr_t(b);
    return x < y ? y - x < an : x - y < bn;
}
bool valid(hm_context c) { return aligned(c.device_error, 4); }

// hip/index.hip:717-722
unsigned tile_count(unsigned width) { return (width + hm::tile - 1) / hm::tile; }
unsigned row_words(unsigned n, bool compact) {
    unsigned width = hm::score_width(n, compact), blocks = (n + 7) / 8;
    unsigned bins = tile_count(width) * 256;
    return 2 + (compact ? bins : std::max(bins, blocks + tile_count(blocks) * 256));
}

// atomicCAS(err, 0, code): the first rejection of a batch wins.
void reject(hm_context c, hm_status_t code) {
    uint8_t *e = hm_double::launch_write(c.device_error, sizeof(uint32_t), "device_error");
    uint32_t current;
    std::memcpy(&current, e, sizeof(current));
    if (current) return;
    const uint32_t value = uint32_t(code);
    std::memcpy(e, &value, sizeof(value));
}

// The block peak without the newest-block pin, for the nopins control.
unsigned raw_peak(const float *row, unsigned i, unsigned len) {
    unsigned high = 0;
    for (unsigned j = 8 * i; j < 8 * i + 8 && j < len; ++j) high = std::max(high, hm::score_key(row[j]));
    return high;
}

template <bool Shared>
hm_status_t launch_index(hm_context c, hm_index p, unsigned *maxima) {
    // hip/index.hip:757-776
    if (!valid(c) || !aligned(p.q, 2) || !aligned(p.weights, 4) || !aligned(p.lengths, 4) ||
        !aligned(p.logits, 4) || !p.m || p.m > 65535 || !p.n || p.n > HM_CONTEXT_MAX ||
        (p.keys ? (!aligned(p.keys, 2) || p.pages.data)
                : (!hm::valid_pages(p.pages) || p.n > HM_CONTEXT_MAX / hm::ratio(p.pages))) ||
        (p.candidate_ids && (p.candidates || !aligned(p.candidate_ids, 4))))
        return HM_INVALID_ARGUMENT;
    const unsigned width = hm::score_width(p.n, p.candidate_ids != nullptr);
    const size_t peak_bytes = size_t(p.m) * ((p.n + 7) / 8) * sizeof(unsigned);
    if (maxima) {
        const size_t rows = hm_double::mutate("alias") ? p.m : (Shared ? 1u : p.m);
        if (p.candidates || p.candidate_ids ||
            overlaps(maxima, peak_bytes, p.logits, size_t(p.m) * p.n * sizeof(float)) ||
            overlaps(maxima, peak_bytes, p.lengths, p.m * sizeof(unsigned)) ||
            overlaps(maxima, peak_bytes, p.q, size_t(p.m) * 32 * HM_KEY_BYTES) ||
            overlaps(maxima, peak_bytes, p.weights, size_t(p.m) * 32 * sizeof(float)) ||
            overlaps(maxima, peak_bytes, p.keys, size_t(p.n) * HM_KEY_BYTES) ||
            overlaps(maxima, peak_bytes, p.pages.data,
                     size_t(p.pages.page_count) * HM_KV_PAGE_BYTES) ||
            overlaps(maxima, peak_bytes, p.pages.table, size_t(p.pages.table_stride) * rows * 4))
            return HM_INVALID_ARGUMENT;
    }

    hm_double::note_error_pointer(c.device_error);
    hm_double::note_launch();

    const unsigned over = hm_double::mutate("overrun") ? 1u : 0u;
    const auto *q = reinterpret_cast<const uint8_t *>(
        hm_double::launch_read(p.q, size_t(p.m) * 32 * HM_KEY_BYTES, "index q"));
    const auto *weights = reinterpret_cast<const float *>(
        hm_double::launch_read(p.weights, size_t(p.m) * 32 * sizeof(float), "index weights"));
    const auto *lengths = reinterpret_cast<const uint32_t *>(
        hm_double::launch_read(p.lengths, size_t(p.m) * sizeof(uint32_t), "index lengths"));
    const auto *keys = p.keys ? reinterpret_cast<const uint8_t *>(
                                    hm_double::launch_read(p.keys, size_t(p.n) * HM_KEY_BYTES,
                                                           "index keys"))
                              : nullptr;
    const auto *pool = p.pages.data
                           ? reinterpret_cast<const uint8_t *>(
                                 hm_double::launch_read(p.pages.data,
                                                        size_t(p.pages.page_count) * HM_KV_PAGE_BYTES,
                                                        "page pool"))
                           : nullptr;
    // hm::locate dereferences the table and the pool, so the model runs it on
    // the host shadows. The shared entry still reads row 0 only.
    const auto *table = p.pages.table
                            ? reinterpret_cast<const uint32_t *>(
                                  hm_double::launch_read(p.pages.table,
                                                         size_t(p.pages.table_stride) * p.m * 4,
                                                         "page table"))
                            : nullptr;
    hm_kv_pages host_pages{};
    if (pool && table)
        host_pages = hm_kv_pages{const_cast<uint8_t *>(pool), table, p.pages.table_stride,
                                 p.pages.page_count, p.pages.source};
    auto *logits = reinterpret_cast<float *>(hm_double::launch_write(
        p.logits, size_t(p.m + over) * p.n * sizeof(float), "index logits"));
    auto *peaks = maxima ? reinterpret_cast<unsigned *>(
                               hm_double::launch_write(maxima, peak_bytes + over * sizeof(unsigned),
                                                       "index maxima"))
                         : nullptr;

    for (unsigned r = 0; r < p.m + over; ++r) {
        const unsigned row = std::min(r, p.m - 1);
        uint32_t len = lengths[row];
        if (len > p.n) reject(c, HM_INVALID_ARGUMENT);
        len = std::min(len, p.n);
        float *out = logits + size_t(r) * width;
        // A 64-key slice never crosses a page, so the device locates the first
        // key of the slice and treats a failure as unreachable for the slice.
        for (unsigned start = 0; start < p.n; start += 64) {
            const unsigned count = start < len ? std::min(64u, len - start) : 0;
            bool reachable = count != 0;
            if (reachable && !keys) {
                hm::PageRow page;
                if (hm::locate(host_pages, hm_double::mutate("rowpolicy") ? row : (Shared ? 0u : row),
                               start, page))
                    reachable = true;
                else {
                    reject(c, HM_INVALID_ARGUMENT);
                    reachable = false;
                }
            }
            for (unsigned i = 0; i < 64 && start + i < p.n; ++i) {
                const unsigned pos = start + i;
                float total = -INFINITY;
                if (reachable && i < count) {
                    const uint8_t *key = nullptr;
                    if (keys) key = keys + size_t(pos) * HM_KEY_BYTES;
                    else {
                        hm::PageRow at;
                        if (hm::locate(host_pages,
                                       hm_double::mutate("rowpolicy") ? row : (Shared ? 0u : row),
                                       pos, at))
                            key = pool + at.key;
                        else
                            reject(c, HM_INVALID_ARGUMENT);
                    }
                    if (key) {
                        total = ref::index(q + size_t(row) * 32 * HM_KEY_BYTES, key,
                                           weights + row * 32);
                        if (!std::isfinite(total)) reject(c, HM_NONFINITE);
                    }
                }
                out[pos] = total;
            }
        }
        if (!peaks) continue;
        unsigned *peak = peaks + size_t(r) * ((p.n + 7) / 8);
        for (unsigned i = 0; i < (p.n + 7) / 8; ++i)
            peak[i] = hm_double::mutate("nopins") ? raw_peak(out, i, len)
                                                  : hm::block_key(out, i, len);
    }
    return HM_OK;
}

// hip/index.hip:1049-1098
hm_status_t select_scores(hm_context c, hm_selection p, const unsigned *maxima) {
    const size_t bytes = size_t(p.m) * row_words(p.n, p.candidate_ids != nullptr) * sizeof(unsigned);
    if (!bytes || !valid(c) || !aligned(p.logits, 4) || !aligned(p.lengths, 4) ||
        !aligned(p.positions, 4) || !aligned(p.scratch, 4) || p.scratch_bytes < bytes ||
        (p.block_ids && !aligned(p.block_ids, 4)) ||
        (p.candidate_ids && (!aligned(p.candidate_ids, 4) || p.blocks || p.block_ids)))
        return HM_INVALID_ARGUMENT;
    const size_t blocks = size_t(p.m) * ((p.n + 7) / 8);
    if (maxima) {
        if (p.candidate_ids || (!p.blocks && !p.block_ids) ||
            overlaps(maxima, blocks * sizeof(unsigned), p.scratch, p.scratch_bytes) ||
            overlaps(maxima, blocks * sizeof(unsigned), p.logits, size_t(p.m) * p.n * sizeof(float)) ||
            overlaps(maxima, blocks * sizeof(unsigned), p.lengths, p.m * sizeof(unsigned)) ||
            overlaps(maxima, blocks * sizeof(unsigned), p.positions,
                     size_t(p.m) * HM_TOP_TOKENS * sizeof(int)) ||
            overlaps(maxima, blocks * sizeof(unsigned), p.blocks, blocks) ||
            overlaps(maxima, blocks * sizeof(unsigned), p.block_ids,
                     size_t(p.m) * HM_TOP_BLOCKS * sizeof(unsigned)))
            return HM_INVALID_ARGUMENT;
    }

    hm_double::note_error_pointer(c.device_error);
    hm_double::note_launch();

    const auto *logits = reinterpret_cast<const float *>(
        hm_double::launch_read(p.logits, size_t(p.m) * p.n * sizeof(float), "selection logits"));
    const auto *lengths = reinterpret_cast<const uint32_t *>(
        hm_double::launch_read(p.lengths, size_t(p.m) * sizeof(uint32_t), "selection lengths"));
    const auto *peaks = maxima ? reinterpret_cast<const unsigned *>(
                                     hm_double::launch_read(maxima, blocks * sizeof(unsigned),
                                                            "selection maxima"))
                               : nullptr;
    hm_double::launch_read(p.scratch, p.scratch_bytes, "selection scratch");
    auto *positions = reinterpret_cast<int32_t *>(
        hm_double::launch_write(p.positions, size_t(p.m) * HM_TOP_TOKENS * sizeof(int32_t),
                                "selection positions"));
    auto *mask = p.blocks
                     ? reinterpret_cast<uint8_t *>(
                           hm_double::launch_write(p.blocks, blocks, "selection block mask"))
                     : nullptr;
    auto *block_ids = p.block_ids ? reinterpret_cast<uint32_t *>(
                                        hm_double::launch_write(
                                            p.block_ids, size_t(p.m) * HM_TOP_BLOCKS * sizeof(uint32_t),
                                            "selection block IDs"))
                                  : nullptr;

    for (unsigned r = 0; r < p.m; ++r) {
        const uint32_t len = std::min(lengths[r], p.n);
        const float *row = logits + size_t(r) * p.n;
        std::vector<std::pair<unsigned, unsigned>> keys;
        for (unsigned i = 0; i < len; ++i) {
            const unsigned key = hm::score_key(row[i]);
            if (key == UINT32_MAX) reject(c, HM_NONFINITE);
            if (key) keys.emplace_back(key, i);
        }
        std::stable_sort(keys.begin(), keys.end(),
                         [](const auto &a, const auto &b) { return a.first > b.first; });
        if (keys.size() > HM_TOP_TOKENS) keys.resize(HM_TOP_TOKENS);
        std::vector<int> ids;
        ids.reserve(keys.size());
        for (const auto &entry : keys) ids.push_back(int(entry.second));
        std::sort(ids.begin(), ids.end());
        for (unsigned i = 0; i < HM_TOP_TOKENS; ++i)
            positions[size_t(r) * HM_TOP_TOKENS + i] = i < ids.size() ? ids[i] : -1;

        if (!mask && !block_ids) continue;
        const unsigned width = (p.n + 7) / 8;
        std::vector<std::pair<unsigned, unsigned>> peaks_ranked;
        for (unsigned i = 0; i < width; ++i) {
            const unsigned key = peaks ? peaks[size_t(r) * width + i] : hm::block_key(row, i, len);
            if (key) peaks_ranked.emplace_back(key, i);
        }
        std::stable_sort(peaks_ranked.begin(), peaks_ranked.end(),
                         [](const auto &a, const auto &b) { return a.first > b.first; });
        if (peaks_ranked.size() > HM_TOP_BLOCKS) peaks_ranked.resize(HM_TOP_BLOCKS);
        std::vector<char> keep(width, 0);
        for (const auto &entry : peaks_ranked) keep[entry.second] = 1;
        if (mask)
            for (unsigned i = 0; i < width; ++i) mask[size_t(r) * width + i] = uint8_t(keep[i]);
        if (block_ids) {
            unsigned cursor = 0;
            for (unsigned i = 0; i < width; ++i)
                if (keep[i]) block_ids[size_t(r) * HM_TOP_BLOCKS + cursor++] = i;
            for (unsigned i = cursor; i < HM_TOP_BLOCKS; ++i)
                block_ids[size_t(r) * HM_TOP_BLOCKS + i] = UINT32_MAX;
        }
    }
    return HM_OK;
}

} // namespace

extern "C" {

size_t hm_select_scratch_bytes(uint32_t m, uint32_t n, int compact) {
    // hip/index.hip:824-827
    if (!m || m > 65535 || !n || n > HM_CONTEXT_MAX) return 0;
    return size_t(m) * row_words(n, compact != 0) * sizeof(unsigned);
}

hm_status_t hm_index_iu8_with_maxima(hm_context c, hm_index p, uint32_t *maxima) {
    if (!aligned(maxima, 4)) return HM_INVALID_ARGUMENT;
    return launch_index<false>(c, p, maxima);
}

hm_status_t hm_index_iu8_shared_with_maxima(hm_context c, hm_index p, uint32_t *maxima) {
    if (p.keys || p.candidates || p.candidate_ids || !aligned(maxima, 4)) return HM_INVALID_ARGUMENT;
    return launch_index<true>(c, p, maxima);
}

hm_status_t hm_select_tiled_with_maxima(hm_context c, hm_selection p, const uint32_t *maxima) {
    if (!aligned(maxima, 4)) return HM_INVALID_ARGUMENT;
    return select_scores(c, p, maxima);
}

} // extern "C"
