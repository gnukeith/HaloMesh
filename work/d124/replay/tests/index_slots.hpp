#pragma once
#include "oracle.hpp"
#include "../hip/pages.hpp"
#include "../hip/selection.hpp"

// Reusing prefixes of this fixture exercises every batch size without
// changing the input of any earlier slot. No two maps are the same.
struct IndexSlots {
    static constexpr unsigned n = 641, stride = 12, pages = 17, width = (n + 7) / 8;
    std::vector<uint8_t> pool, q, mask;
    std::vector<unsigned> table, lengths, peaks, blocks;
    std::vector<float> weights, scores;
    std::vector<int> tokens;

    explicit IndexSlots(unsigned m, unsigned source)
        : pool(pages * HM_KV_PAGE_BYTES, 255), q(m * 32 * HM_KEY_BYTES), mask(m * width),
          table(m * stride, UINT32_MAX), lengths(m), peaks(m * width),
          blocks(m * HM_TOP_BLOCKS, UINT32_MAX), weights(m * 32), scores(m * n, -INFINITY),
          tokens(m * HM_TOP_TOKENS, -1) {
        unsigned rows = source == HM_SOURCE_20 ? 128 : 64;
        auto key = [&](unsigned page, unsigned pos) {
            return pool.data() + page * HM_KV_PAGE_BYTES + HM_PAGE_KEY_OFFSET +
                   (64 * source + pos % rows) * HM_KEY_BYTES;
        };
        for (unsigned page = 0; page < pages; ++page)
            for (unsigned i = 0; i < rows; ++i) {
                auto *v = key(page, i);
                for (unsigned j = 0; j < 64; ++j) v[j] = 5 * page + 7 * i + 11 * j;
                std::fill_n(v + 64, 4, 127);
            }
        constexpr unsigned edge[]{n, 0, 1, 7, 8, 9, 127, 128, 129, 511, 512, 513, n - 1};
        for (unsigned r = 0; r < m; ++r) {
            unsigned len = lengths[r] = r < std::size(edge) ? edge[r] : n - r;
            for (unsigned page = 0; page < stride - 1; ++page)
                table[r * stride + page] = (r + page * (1 + r / pages)) % pages;
            // One positive unit coordinate in a different head and
            // channel per row makes every expected score exact in FP32.
            unsigned head = r % 32, channel = (7 * r) % 64;
            for (unsigned h = 0; h < 32; ++h)
                std::fill_n(q.data() + (r * 32 + h) * HM_KEY_BYTES + 64, 4, 127);
            q[(r * 32 + head) * HM_KEY_BYTES + channel] = 2;
            weights[r * 32 + head] = 0x1p-5f;
            std::vector<float> row(n, -INFINITY);
            for (unsigned i = 0; i < len; ++i) {
                auto *v = key(table[r * stride + i / rows], i);
                row[i] = std::max(0.f, ref::e2(v[channel])) * 0x1p-5f;
            }
            std::copy(row.begin(), row.end(), scores.begin() + r * n);
            auto best = ref::best(row, HM_TOP_TOKENS);
            std::copy(best.begin(), best.end(), tokens.begin() + r * HM_TOP_TOKENS);
            auto selected = ref::blocks(row, len);
            unsigned cursor = r * HM_TOP_BLOCKS;
            for (unsigned i = 0; i < width; ++i) {
                mask[r * width + i] = selected[i];
                if (selected[i]) blocks[cursor++] = i;
                auto first = row.begin() + i * 8;
                float high = *std::max_element(first, first + std::min(8u, n - i * 8));
                peaks[r * width + i] = len && i == (len - 1) / 8 ? UINT32_MAX : hm::score_key(high);
            }
        }
    }
};
