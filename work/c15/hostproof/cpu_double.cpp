// CPU double of the two index entries and the tiled selector that
// tests/test_index_shared.cpp drives, plus the fake HIP runtime it links.
//
// Host-side validation mirrors launch_index() and select_scores() in
// hip/index.hip, including the Shared row-0 table extent. The "device" math
// uses the same host reference helpers the test's own oracle uses, so an
// unmutated double is a correct device by construction and any failure is a
// checker or harness failure rather than a numerical artefact. The selector
// ranks the *emitted* peaks when the caller supplies them, which is what makes
// a maxima fault propagate into the mask, the block IDs and the token IDs.
//
// HM_FAKE_DEVICES=0 removes the device, which is how the fail-closed property
// of require_device() is demonstrated. HM_MUTATION selects a fault injection.
// Every fault except "tail" is gated on the alias geometry: the maxima buffer
// starting exactly one table row in, which is the case under test.
#include "halomesh_kernels.h"
#include "pages.hpp"
#include "selection.hpp"
#include "oracle.hpp"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

// ---------------------------------------------------------------- fake HIP

const char *hipGetErrorString(hipError_t status) {
    switch (status) {
    case hipSuccess: return "hipSuccess";
    case hipErrorInvalidValue: return "invalid argument";
    default: return "no device";
    }
}
hipError_t hipMalloc(void **p, size_t bytes) {
    *p = std::malloc(bytes ? bytes : 1);
    return *p ? hipSuccess : hipErrorInvalidValue;
}
hipError_t hipFree(void *p) {
    std::free(p);
    return hipSuccess;
}
hipError_t hipMemcpy(void *dst, const void *src, size_t bytes, hipMemcpyKind) {
    std::memcpy(dst, src, bytes);
    return hipSuccess;
}
hipError_t hipDeviceSynchronize() { return hipSuccess; }
hipError_t hipGetLastError() { return hipSuccess; }
hipError_t hipGetDeviceCount(int *count) {
    const char *e = std::getenv("HM_FAKE_DEVICES");
    *count = e ? std::atoi(e) : 1;
    return *count > 0 ? hipSuccess : hipErrorNoDevice;
}

namespace {

// ------------------------------------------------------------ fault injection

enum class Mutation {
    none,
    alias_peaks_row,    // block maxima read table row 1 instead of row 0
    alias_select_first, // the selector drops the first block of the ranking
    alias_select_short, // the selector drops the last block of the ranking
    alias_select_ids,   // the selector skips the block-ID padding
    alias_clobber_row0, // row 0's peaks also land one table row low
    alias_guard,        // one word written into the maxima guard row
    tail,               // one word written past the maxima guard row
    reject_writes       // the host reject path writes before returning
};

Mutation mutation() {
    const char *e = std::getenv("HM_MUTATION");
    const std::string s = e ? e : "";
    if (s == "alias_peaks_row") return Mutation::alias_peaks_row;
    if (s == "alias_select_first") return Mutation::alias_select_first;
    if (s == "alias_select_short") return Mutation::alias_select_short;
    if (s == "alias_select_ids") return Mutation::alias_select_ids;
    if (s == "alias_clobber_row0") return Mutation::alias_clobber_row0;
    if (s == "alias_guard") return Mutation::alias_guard;
    if (s == "tail") return Mutation::tail;
    if (s == "reject_writes") return Mutation::reject_writes;
    return Mutation::none;
}

// Set by the index entry so the selector fault can be gated on the same
// geometry. It is cleared on every index call, so it never leaks between runs.
bool g_alias_geometry = false;

// ------------------------------------------------------------- device double

// Mirrors hip/common.hpp.
bool aligned(const void *p, unsigned n = 16) {
    return p && (reinterpret_cast<uintptr_t>(p) & (n - 1)) == 0;
}
bool overlaps(const void *a, size_t an, const void *b, size_t bn) {
    if (!a || !b || !an || !bn) return false;
    uintptr_t x = uintptr_t(a), y = uintptr_t(b);
    return x < y ? y - x < an : x - y < bn;
}
bool valid(hm_context c) { return aligned(c.device_error, 4); }
// atomicCAS(err, 0, code): the first error wins.
void reject(uint32_t *err, hm_status_t code) {
    if (err && !*err) *err = uint32_t(code);
}

unsigned tile_count(unsigned width) { return (width + hm::tile - 1) / hm::tile; }
unsigned row_words(unsigned n, bool compact) {
    unsigned width = hm::score_width(n, compact), blocks = (n + 7) / 8;
    unsigned bins = tile_count(width) * 256;
    return 2 + (compact ? bins : std::max(bins, blocks + tile_count(blocks) * 256));
}

// A host rejection never reaches the device. The reject_writes fault breaks
// exactly that by touching one word of the caller's maxima buffer first.
hm_status_t host_reject(uint32_t *maxima) {
    if (mutation() == Mutation::reject_writes && maxima) maxima[0] = 0;
    return HM_INVALID_ARGUMENT;
}

// The 64-key slice reachability rule the device and the CPU oracle share.
void score_row(hm_index p, unsigned r, unsigned table_row, unsigned eff, std::vector<float> &row,
               uint32_t *err) {
    for (unsigned start = 0; start < eff; start += 64) {
        hm::PageRow slice;
        if (!hm::locate(p.pages, table_row, start, slice)) {
            reject(err, HM_INVALID_ARGUMENT);
            continue;
        }
        for (unsigned i = start; i < std::min(eff, start + 64); ++i) {
            hm::PageRow at;
            if (!hm::locate(p.pages, table_row, i, at)) continue;
            row[i] = ref::index(p.q + size_t(r) * 32 * HM_KEY_BYTES, p.pages.data + at.key,
                                p.weights + size_t(r) * 32);
        }
    }
}

template <bool Shared>
hm_status_t launch_index(hm_context c, hm_index p, uint32_t *maxima) {
    g_alias_geometry = false;
    if (!valid(c) || !aligned(p.q, 2) || !aligned(p.weights, 4) || !aligned(p.lengths, 4) ||
        !aligned(p.logits, 4) || !p.m || p.m > 65535 || !p.n || p.n > HM_CONTEXT_MAX ||
        (p.keys ? (!aligned(p.keys, 2) || p.pages.data)
                : (!hm::valid_pages(p.pages) || p.n > HM_CONTEXT_MAX / hm::ratio(p.pages))) ||
        (p.candidate_ids && (p.candidates || !aligned(p.candidate_ids, 4))))
        return host_reject(maxima);
    const unsigned width = hm::score_width(p.n, p.candidate_ids != nullptr);
    const unsigned peaks = (p.n + 7) / 8;
    if (maxima) {
        size_t bytes = size_t(p.m) * peaks * sizeof(unsigned);
        if (p.candidates || p.candidate_ids ||
            overlaps(maxima, bytes, p.logits, size_t(p.m) * p.n * sizeof(float)) ||
            overlaps(maxima, bytes, p.lengths, p.m * sizeof(unsigned)) ||
            overlaps(maxima, bytes, p.q, size_t(p.m) * 32 * HM_KEY_BYTES) ||
            overlaps(maxima, bytes, p.weights, size_t(p.m) * 32 * sizeof(float)) ||
            overlaps(maxima, bytes, p.keys, size_t(p.n) * HM_KEY_BYTES) ||
            overlaps(maxima, bytes, p.pages.data, size_t(p.pages.page_count) * HM_KV_PAGE_BYTES) ||
            overlaps(maxima, bytes, p.pages.table,
                     size_t(p.pages.table_stride) * (Shared ? 1u : p.m) * 4))
            return host_reject(maxima);
    }

    // The alias geometry the alias case exists to cover: the maxima buffer
    // starts exactly one table row in.
    const bool aliased_row1 =
        Shared && maxima && p.pages.table && maxima == p.pages.table + p.pages.table_stride;
    g_alias_geometry = aliased_row1;
    const Mutation m = mutation();

    for (unsigned r = 0; r < p.m; ++r) {
        const unsigned len = p.lengths[r], eff = len < p.n ? len : p.n;
        if (len > p.n) reject(c.device_error, HM_INVALID_ARGUMENT);
        const unsigned score_row_index = Shared ? 0u : r;
        std::vector<float> row(width, -INFINITY);
        score_row(p, r, score_row_index, eff, row, c.device_error);
        for (unsigned i = 0; i < eff; ++i)
            if (!std::isfinite(row[i])) reject(c.device_error, HM_NONFINITE);
        std::copy(row.begin(), row.end(), p.logits + size_t(r) * width);

        if (!maxima) continue;
        std::vector<float> peak_src = row;
        if (aliased_row1 && m == Mutation::alias_peaks_row) {
            peak_src.assign(width, -INFINITY);
            score_row(p, r, 1, eff, peak_src, nullptr);
        }
        for (unsigned i = 0; i < peaks; ++i)
            maxima[size_t(r) * peaks + i] = hm::block_key(peak_src.data(), i, eff);
    }

    if (maxima && m == Mutation::alias_clobber_row0 && aliased_row1)
        std::memcpy(const_cast<uint32_t *>(p.pages.table), maxima,
                    size_t(p.pages.table_stride) * sizeof(unsigned));
    if (maxima && m == Mutation::alias_guard && aliased_row1)
        maxima[size_t(p.m) * peaks] = 0;
    // The two tail words only exist in the dedicated maxima allocation.
    if (maxima && m == Mutation::tail && !aliased_row1)
        maxima[size_t(p.m + 1) * peaks] = 0;
    return HM_OK;
}

hm_status_t select_scores(hm_context c, hm_selection p, const uint32_t *maxima) {
    const size_t bytes = hm_select_scratch_bytes(p.m, p.n, p.candidate_ids != nullptr);
    if (!bytes || !valid(c) || !aligned(p.logits, 4) || !aligned(p.lengths, 4) ||
        !aligned(p.positions, 4) || !aligned(p.scratch, 4) || p.scratch_bytes < bytes ||
        (p.block_ids && !aligned(p.block_ids, 4)) ||
        (p.candidate_ids && (!aligned(p.candidate_ids, 4) || p.blocks || p.block_ids)))
        return HM_INVALID_ARGUMENT;
    const unsigned width = (p.n + 7) / 8;
    if (maxima) {
        const size_t blocks = size_t(p.m) * width, size = blocks * sizeof(unsigned);
        if (p.candidate_ids || (!p.blocks && !p.block_ids) ||
            overlaps(maxima, size, p.scratch, p.scratch_bytes) ||
            overlaps(maxima, size, p.logits, size_t(p.m) * p.n * sizeof(float)) ||
            overlaps(maxima, size, p.lengths, p.m * sizeof(unsigned)) ||
            overlaps(maxima, size, p.positions, size_t(p.m) * HM_TOP_TOKENS * sizeof(int)) ||
            overlaps(maxima, size, p.blocks, blocks) ||
            overlaps(maxima, size, p.block_ids, size_t(p.m) * HM_TOP_BLOCKS * sizeof(unsigned)))
            return HM_INVALID_ARGUMENT;
    }

    for (unsigned r = 0; r < p.m; ++r) {
        const unsigned len = p.lengths[r], eff = len < p.n ? len : p.n;
        if (len > p.n) reject(c.device_error, HM_INVALID_ARGUMENT);
        std::vector<float> row(p.n);
        std::copy_n(p.logits + size_t(r) * p.n, p.n, row.begin());

        // A nonfinite reachable score is rejected and excluded from the
        // ranking, which is what the device's dense fallback does.
        std::vector<float> ranked = row;
        for (unsigned i = 0; i < eff; ++i)
            if (!std::isfinite(ranked[i])) {
                ranked[i] = -INFINITY;
                reject(c.device_error, HM_NONFINITE);
            }

        // Block selection ranks the emitted peaks when the caller supplies
        // them; a zero key is padding and is never selected.
        std::vector<uint8_t> mask(width, 0);
        if (maxima) {
            const uint32_t *row_peaks = maxima + size_t(r) * width;
            std::vector<unsigned> order(width);
            std::iota(order.begin(), order.end(), 0u);
            std::stable_sort(order.begin(), order.end(),
                             [&](unsigned a, unsigned b) { return row_peaks[a] > row_peaks[b]; });
            unsigned kept = 0;
            for (unsigned i = 0; i < width && kept < HM_TOP_BLOCKS; ++i)
                if (row_peaks[order[i]]) {
                    mask[order[i]] = 1;
                    ++kept;
                }
        } else {
            mask = ref::blocks(row, eff);
        }
        if (g_alias_geometry && width) {
            const Mutation sm = mutation();
            if (sm == Mutation::alias_select_first) mask[0] = 0;
            if (sm == Mutation::alias_select_short) mask[width - 1] = 0;
        }

        if (p.blocks) std::copy_n(mask.begin(), width, p.blocks + size_t(r) * width);
        if (p.block_ids) {
            uint32_t *out = p.block_ids + size_t(r) * HM_TOP_BLOCKS;
            unsigned cursor = 0;
            for (unsigned i = 0; i < width; ++i)
                if (mask[i]) out[cursor++] = i;
            if (!(g_alias_geometry && mutation() == Mutation::alias_select_ids))
                for (unsigned i = cursor; i < HM_TOP_BLOCKS; ++i) out[i] = UINT32_MAX;
        }

        // Token candidates are the positions inside the selected blocks.
        for (unsigned i = 0; i < p.n; ++i)
            if (!mask[i / 8]) ranked[i] = -INFINITY;
        const std::vector<int> ids = ref::best(ranked, HM_TOP_TOKENS);
        int32_t *pos = p.positions + size_t(r) * HM_TOP_TOKENS;
        for (unsigned i = 0; i < HM_TOP_TOKENS; ++i) pos[i] = i < ids.size() ? ids[i] : -1;

        // Emitted peaks must pin exactly the newest reachable block.
        if (maxima) {
            const unsigned pin = eff ? (eff - 1) / 8 : UINT32_MAX;
            bool bad = false;
            for (unsigned i = 0; i < width; ++i)
                if (maxima[size_t(r) * width + i] == UINT32_MAX && i != pin) bad = true;
            if (eff && maxima[size_t(r) * width + pin] != UINT32_MAX) bad = true;
            if (bad) reject(c.device_error, HM_NONFINITE);
        }
    }
    return HM_OK;
}

} // namespace

size_t hm_select_scratch_bytes(unsigned m, unsigned n, int compact) {
    if (!m || m > 65535 || !n || n > HM_CONTEXT_MAX) return 0;
    return size_t(m) * row_words(n, compact != 0) * sizeof(unsigned);
}

hm_status_t hm_index_iu8_with_maxima(hm_context c, hm_index p, uint32_t *maxima) {
    if (!aligned(maxima, 4)) return host_reject(maxima);
    return launch_index<false>(c, p, maxima);
}

hm_status_t hm_index_iu8_shared_with_maxima(hm_context c, hm_index p, uint32_t *maxima) {
    if (p.keys || p.candidates || p.candidate_ids || !aligned(maxima, 4))
        return host_reject(maxima);
    return launch_index<true>(c, p, maxima);
}

hm_status_t hm_select_tiled_with_maxima(hm_context c, hm_selection p, const uint32_t *maxima) {
    if (!aligned(maxima, 4)) return HM_INVALID_ARGUMENT;
    return select_scores(c, p, maxima);
}
