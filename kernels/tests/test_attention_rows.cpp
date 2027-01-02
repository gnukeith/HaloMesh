// Standalone HIP differential. Link against the same kernel library as the runtime.
#include "reference.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>

namespace {
using std::vector;

void check(hipError_t rc) {
    if (rc != hipSuccess) {
        std::fprintf(stderr, "HIP error %s\n", hipGetErrorString(rc));
        std::exit(2);
    }
}

template <class T> struct Buffer {
    T *p;
    explicit Buffer(size_t count) { check(hipMalloc(&p, count * sizeof(T))); }
    explicit Buffer(const vector<T> &v) : Buffer(v.size()) {
        check(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() { check(hipFree(p)); }
};

struct Case {
    unsigned m, end, layer, heads; // end is the exclusive sequence position
    unsigned ratio() const { return layer < 20 ? 2 : 1; }
    unsigned width(unsigned end_pos) const {
        return std::min(end_pos, 128u) + std::min(end_pos / ratio(), 512u);
    }
};

// A shared bank holds the union of sliding windows, then compressed history.
// Beyond 512 groups use a deterministic, ordered subset of the visible groups.
vector<int32_t> indices(Case c, unsigned stride) {
    vector<int32_t> ids(c.m * stride, -1);
    const unsigned span = std::min(c.end, c.m + 127), base = c.end - span;
    for (unsigned r = 0; r < c.m; ++r) {
        const unsigned end = c.end - c.m + r + 1, win = std::min(128u, end);
        auto *row = ids.data() + r * stride;
        std::iota(row, row + win, int32_t(end - win - base));
        const unsigned groups = end / c.ratio(), count = std::min(groups, 512u);
        for (unsigned j = 0; j < count; ++j) row[win + j] = span + j * groups / count;
    }
    return ids;
}

bool compare(Case c, unsigned first, unsigned m, unsigned width, const uint8_t *reference,
             const uint8_t *batch) {
    for (unsigned i = 0; i < m * c.heads * HM_WINDOW_BYTES; ++i) {
        if (reference[i] == batch[i]) continue;
        unsigned h = i / HM_WINDOW_BYTES;
        std::fprintf(stderr,
                     "layer=%u H=%u M=%u end=%u pos=%u row=%u narrow=%u widths=%u/%u "
                     "head=%u byte=%u reference=%02x batch=%02x\n",
                     c.layer, c.heads, c.m, c.end, c.end - c.m + first + h / c.heads,
                     first + h / c.heads, m, width, c.width(c.end), h % c.heads,
                     i % HM_WINDOW_BYTES, reference[i], batch[i]);
        return false;
    }
    return true;
}

bool run(Case c) {
    const unsigned width = c.width(c.end), stride = c.heads * HM_WINDOW_BYTES;
    const unsigned span = std::min(c.end, c.m + 127), n = span + c.end / c.ratio();
    vector<uint32_t> positions(c.m);
    std::iota(positions.begin(), positions.end(), c.end - c.m);
    vector<hm_bf16> q(c.m * c.heads * 512), kv(n * 512);
    vector<float> sink(c.heads);
    std::mt19937 rng(0x5a17u + c.end);
    auto sample = [&] { return ref::bf((int(rng() % 513) - 256) / 128.f); };
    std::generate(q.begin(), q.end(), sample);
    // Use the same representable values as the two cache formats.
    for (unsigned i = 0; i < n; ++i) {
        hm_bf16 x[512];
        uint8_t packed[HM_WINDOW_BYTES];
        std::generate_n(x, 512, sample);
        auto *dst = kv.data() + i * 512;
        if (i < span) {
            ref::window(x, packed, dst);
        } else {
            for (unsigned j = 0; j < 32; ++j)
                ref::group(x + 16 * j, 16, false, true, packed + 8 * j, packed[256 + j],
                           dst + 16 * j);
        }
    }
    for (unsigned h = 0; h < c.heads; ++h) sink[h] = h ? ref::expand(sample()) : 96.f;

    Buffer<hm_bf16> query(q), cache(kv);
    Buffer<float> sinks(sink);
    Buffer<uint32_t> pos(positions), error(1);
    Buffer<int32_t> ids(indices(c, width));
    Buffer<uint8_t> out(c.m * stride);
    check(hipMemset(error.p, 0, sizeof(uint32_t)));
    auto launch = [&](unsigned first, unsigned m, unsigned w, const int32_t *keys, unsigned dest) {
        hm_attention p{query.p + first * c.heads * 512,
                       cache.p,
                       keys,
                       pos.p + first,
                       sinks.p,
                       nullptr,
                       out.p + dest * stride,
                       m,
                       c.heads,
                       n,
                       w,
                       c.layer,
                       0,
                       {},
                       nullptr,
                       0};
        auto rc = hm_sparse_mla({nullptr, error.p}, p);
        if (rc != HM_OK) {
            std::fprintf(stderr, "hm_sparse_mla M=%u width=%u status=%d\n", m, w, int(rc));
            std::exit(2);
        }
    };
    auto read = [&](unsigned rows) {
        vector<uint8_t> packed(rows * stride);
        check(hipMemcpy(packed.data(), out.p, packed.size(), hipMemcpyDeviceToHost));
        uint32_t status;
        check(hipMemcpy(&status, error.p, sizeof(status), hipMemcpyDeviceToHost));
        if (status) {
            std::fprintf(stderr, "attention device_error=%u\n", status);
            std::exit(2);
        }
        if (std::find(packed.begin(), packed.end(), 0xff) != packed.end()) {
            std::fprintf(stderr, "unwritten or invalid packed attention byte\n");
            std::exit(2);
        }
        return packed;
    };

    check(hipMemset(out.p, 0xff, c.m * stride));
    launch(0, c.m, width, ids.p, 0);
    const auto batch = read(c.m);
    check(hipMemset(out.p, 0xff, c.m * stride));
    for (unsigned r = 0; r < c.m; ++r)
        launch(r, 1, c.width(positions[r] + 1), ids.p + r * width, r);
    const auto decode = read(c.m);
    bool ok = true;
    for (unsigned r = 0; r < c.m; ++r)
        if (!compare(c, r, 1, c.width(positions[r] + 1), decode.data() + r * stride,
                     batch.data() + r * stride)) {
            ok = false;
            break;
        }

    // Match the final rows at every narrow launch size. Short decode graphs
    // pad to a fixed width even when several trailing tiles are fully masked.
    auto suffix = [&](unsigned w, const int32_t *mask) {
        for (unsigned m = 1; m <= 16; ++m) {
            unsigned first = c.m - m;
            check(hipMemset(out.p, 0xff, m * stride));
            launch(first, m, w, mask + first * w, 0);
            if (!compare(c, first, m, w, read(m).data(), batch.data() + first * stride)) {
                ok = false;
                break;
            }
        }
    };
    suffix(width, ids.p);
    const unsigned graph = 128 + 512 / c.ratio();
    if (c.end <= 512 && width != graph) {
        Buffer<int32_t> padded(indices(c, graph));
        suffix(graph, padded.p);
    }
    return ok;
}

constexpr Case cases[] = {
    {17, 254, 2, 24},    {17, 256, 2, 24},  {18, 258, 8, 24},   {17, 127, 20, 24},
    {17, 128, 20, 24},   {17, 129, 20, 24}, {31, 257, 14, 24},  {32, 513, 20, 24},
    {33, 512, 24, 24},   {63, 1025, 8, 24}, {64, 4097, 28, 24}, {65, 4097, 32, 16},
    {127, 256, 20, 24},  {128, 512, 2, 24}, {129, 513, 36, 24}, {512, 1024, 14, 24},
    {513, 1025, 20, 24},
};
} // namespace

int main() {
    unsigned failed = 0;
    for (auto c : cases) failed += !run(c);
    std::printf("attention byte parity: %u of %zu cases failed\n", failed, std::size(cases));
    return failed != 0;
}
