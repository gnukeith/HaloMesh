#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <functional>
#include <queue>
#include <span>
#include <stdexcept>
#include <vector>
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define HM_CODEC_INLINE __host__ __device__ __forceinline__
#else
#define HM_CODEC_INLINE inline
#endif

namespace hm::probe {
static_assert(std::endian::native == std::endian::little);
constexpr unsigned width = 12, entries = 1u << width;
constexpr unsigned lanes = 32, rows = 1024, tile = lanes * rows;

struct Code {
    uint32_t bits, length;
};
using Codes = std::array<Code, 256>;
using Histogram = std::array<uint32_t, 256>;

// Raise the minimum leaf weight only if a rare symbol needs more than
// one lookup. At equal weights even a full alphabet needs just eight bits.
inline Codes huffman(const Histogram &hist) {
    using Node = std::pair<uint64_t, unsigned>;
    for (uint64_t floor = 1;; floor *= 2) {
        std::priority_queue<Node, std::vector<Node>, std::greater<>> heap;
        for (unsigned i = 0; i < 256; ++i)
            if (hist[i]) heap.emplace(std::max<uint64_t>(hist[i], floor), i);
        if (heap.empty()) throw std::invalid_argument("empty histogram");
        unsigned children[511][2];
        unsigned next = 256;
        while (heap.size() > 1) {
            auto a = heap.top();
            heap.pop();
            auto b = heap.top();
            heap.pop();
            children[next][0] = a.second;
            children[next][1] = b.second;
            heap.emplace(a.first + b.first, next++);
        }
        Code tree[511]{};
        if (next == 256) tree[heap.top().second].length = 1;
        bool fits = true;
        for (unsigned i = next; i-- > 256;) {
            auto [bits, length] = tree[i];
            if (length == width) {
                fits = false;
                break;
            }
            tree[children[i][0]] = {bits, length + 1};
            tree[children[i][1]] = {bits | (1u << length), length + 1};
        }
        if (fits) {
            Codes codes;
            std::copy_n(tree, codes.size(), codes.begin());
            return codes;
        }
    }
}

struct Field {
    std::array<uint32_t, entries> lut{};
    std::vector<uint32_t> offsets, stream;

    size_t bytes() const { return sizeof(lut) + 4 * (offsets.size() + stream.size()); }
};

inline Field encode(std::span<const uint16_t> raw, bool exponent) {
    if (raw.empty() || raw.size() > UINT32_MAX / width)
        throw std::invalid_argument("invalid BF16 tensor length");
    auto symbol = [=](uint16_t x) {
        return exponent ? (x >> 7) & 255 : ((x >> 8) & 128) | (x & 127);
    };
    Histogram hist{};
    for (auto x : raw) ++hist[symbol(x)];
    auto codes = huffman(hist);
    Field field;
    for (unsigned i = 0; i < 256; ++i) {
        auto [bits, length] = codes[i];
        if (!length) continue;
        unsigned value = exponent ? i << 7 : ((i & 128) << 8) | (i & 127);
        for (unsigned j = bits; j < entries; j += 1u << length)
            field.lut[j] = (length << 24) | value;
    }

    // Lanes read independent bitstreams and write consecutive output words.
    // No lane padding. The last unaligned read needs one guard word.
    uint32_t pos = 0;
    uint64_t pending = 0;
    for (size_t base = 0; base < raw.size(); base += tile) {
        size_t end = std::min(base + tile, raw.size());
        for (unsigned lane = 0; lane < lanes && base + lane < end; ++lane) {
            field.offsets.push_back(pos);
            for (size_t i = base + lane; i < end; i += lanes) {
                auto [bits, length] = codes[symbol(raw[i])];
                unsigned shift = pos % 32;
                pending |= uint64_t(bits) << shift;
                pos += length;
                if (shift + length >= 32) {
                    field.stream.push_back(uint32_t(pending));
                    pending >>= 32;
                }
            }
        }
    }
    if (pos % 32) field.stream.push_back(uint32_t(pending));
    field.stream.push_back(0);
    return field;
}

// Views refer to encoder-owned buffers on the host or their device copies.
struct View {
    const uint32_t *lut, *offsets, *stream;

    HM_CODEC_INLINE uint32_t read(uint32_t &pos) const {
        uint32_t window;
        __builtin_memcpy(&window, reinterpret_cast<const uint8_t *>(stream) + pos / 8,
                         sizeof(window));
        unsigned entry = lut[(window >> (pos % 8)) & (entries - 1)];
        pos += entry >> 24;
        return entry;
    }
};

HM_CODEC_INLINE void decode_lane(View exp, View sm, uint16_t *out, unsigned n, unsigned id) {
    unsigned base = (id / lanes) * tile;
    unsigned i = base + id % lanes;
    if (i >= n) return;
    unsigned e = exp.offsets[id], m = sm.offsets[id];
#ifdef __HIPCC__
#pragma unroll 4
#endif
    for (; i < base + tile && i < n; i += lanes)
        out[i] = uint16_t(exp.read(e) | sm.read(m));
}

#ifdef __HIPCC__
// Launch ceil(n / tile) blocks of exactly one wave each.
extern "C" __global__ void decode_bf16(View exp, View sm, uint16_t *out, unsigned n) {
    decode_lane(exp, sm, out, n, blockIdx.x * lanes + threadIdx.x);
}
#endif
} // namespace hm::probe
#undef HM_CODEC_INLINE
