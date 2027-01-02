#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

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
#define __any(cond) (bool(cond))

#include "extracted.inc"

namespace {

struct Span { unsigned first, count; bool kv_only; };

// YocoPlan::begin is extracted verbatim into extracted.inc as begin().
// Transcription of YocoPlan::spans (schedule.cpp:67-84) for one endpoint.
std::vector<Span> yoco_spans(unsigned layer, unsigned p0, unsigned base, unsigned count,
                             unsigned endpoint) {
    std::vector<Span> out;
    auto add = [&](unsigned first, unsigned stop, bool kv_only) {
        if (stop <= first) return;
        out.push_back({first, stop - first, kv_only});
    };
    if (layer <= kCandidateLayer) { add(base, base + count, false); return out; }
    const unsigned cursor = p0 + base, last = cursor + count;
    const unsigned end = std::min(last, endpoint);
    if (end <= cursor) return out;
    const unsigned full = begin(layer, endpoint);
    const unsigned window = full ? full - (kWindow - 1) : 0;
    if (cursor < full) add(std::max(cursor, window) - p0, std::min(full, end) - p0, true);
    add(std::max(cursor, full) - p0, end - p0, false);
    return out;
}

struct Tally {
    uint64_t lanes = 0, shared = 0, batch = 0, split = 0, single = 0;
    uint64_t latent_batch = 0, latent_split = 0, latent_shared = 0;
    uint64_t window_batch = 0, window_split = 0, window_shared = 0;
    uint64_t index_entries = 0;
    uint64_t page_read_batch = 0, page_read_split = 0, union_groups = 0;
    uint64_t launches_batch = 0, launches_split = 0;
    // What the private path would have cost on the spans the split bank takes.
    uint64_t displaced_batch = 0, displaced_window = 0, displaced_launches = 0;
    uint64_t map_entries_split = 0;
};

void tally_span(Tally &t, unsigned layer, unsigned p0s, unsigned cnt) {
    const unsigned cr = compress_ratio(layer);
    const unsigned w_end = p0s + cnt - 1;
    const unsigned w_start = p0s >= unsigned(kWindow - 1) ? p0s - unsigned(kWindow - 1) : 0;
    const unsigned win_span = w_end - w_start + 1;
    const unsigned n_run = cr ? (w_end + 1) / cr : 0;
    const unsigned total = win_span + n_run;
    const bool stable = true;   // kv_unpack_reuse=1, !graph, one run
    const bool shared = cnt > 1 && cnt <= kAttnBatchRows && total <= kSoloKvWidth &&
                        (total <= 2 * kAttnBatchRows || (stable && n_run <= cnt * kIndexTopK));
    if (shared) {
        const bool reuse = !is_index_source(layer) && layer > 2;
        ++t.shared;
        t.window_shared += win_span;
        t.latent_shared += reuse ? 0 : n_run;
        t.index_entries += uint64_t(cnt) * (std::min<uint32_t>(w_end + 1, kWindow) +
                                            std::min<uint32_t>(n_run, kIndexTopK));
        t.union_groups += n_run;
        return;
    }
    if (cnt <= 1) { ++t.single; t.window_shared += win_span; t.latent_shared += n_run; return; }
    const SplitKv s = cr == 2 ? split_kv_layout(win_span, n_run) : SplitKv{};
    uint64_t bl = 0, bw = 0, idx = 0, launches = 0;
    for (uint32_t off = 0; off < cnt;) {
        const LongKvBatch batch(p0s + off, cnt - off, cr);
        for (uint32_t i = 0; i < batch.rows; ++i) bl += batch.row(i).picks;
        bw += batch.span;
        idx += uint64_t(batch.rows) * batch.stride;
        launches += 2;
        off += batch.rows;
    }
    t.index_entries += idx;
    if (s.usable()) {
        ++t.split;
        const bool reuse = !is_index_source(layer) && layer > 2;
        t.window_split += s.win_span;
        t.latent_split += (reuse ? 0 : s.dense) + s.overflow;
        t.page_read_split += (reuse ? 0 : s.dense) + s.overflow;
        t.map_entries_split += s.win_span + (reuse ? 0 : s.dense) + s.overflow;
        t.launches_split += 1 + launches;
        t.displaced_batch += bl;
        t.displaced_window += bw;
        t.displaced_launches += launches;
        t.union_groups += n_run;
    } else {
        ++t.batch;
        t.latent_batch += bl;
        t.window_batch += bw;
        t.page_read_batch += bl;
        t.launches_batch += launches;
        t.union_groups += n_run;
    }
}

} // namespace

int main(int argc, char **argv) {
    const uint32_t total_tokens = argc > 1 ? uint32_t(std::atoi(argv[1])) : 409600;
    const uint32_t step = 8192;
    Tally t;
    uint32_t split_lane_lo = 0, split_lane_hi = 0;
    for (uint32_t first = 0; first < total_tokens; first += step) {
        for (uint32_t lane = 0; lane < 2; ++lane) {
            const uint32_t p0 = first + lane * 4096, cnt = 4096;
            if (p0 + cnt > total_tokens) continue;
            const uint32_t lane_no = (p0 + cnt) / 4096;
            for (int layer = 0; layer < kLayers; ++layer)
                for (const Span &sp : yoco_spans(layer, p0, 0, cnt, total_tokens)) {
                    if (sp.kv_only) continue;
                    const uint32_t before = uint32_t(t.split);
                    tally_span(t, layer, p0 + sp.first, sp.count);
                    if (t.split != before) {
                        if (!split_lane_lo) split_lane_lo = lane_no;
                        split_lane_hi = lane_no;
                    }
                }
        }
    }
    std::printf("tokens=%u lanes=%u layers=%d\n", total_tokens, total_tokens / 4096, kLayers);
    std::printf("ratio_two_split_lanes=%u..%u\n", split_lane_lo, split_lane_hi);
    std::printf("spans shared=%llu batch=%llu split=%llu single=%llu\n",
                (unsigned long long)t.shared, (unsigned long long)t.batch,
                (unsigned long long)t.split, (unsigned long long)t.single);
    std::printf("latent_unpacks shared=%llu batch=%llu split=%llu\n",
                (unsigned long long)t.latent_shared, (unsigned long long)t.latent_batch,
                (unsigned long long)t.latent_split);
    std::printf("window_unpacks shared=%llu batch=%llu split=%llu\n",
                (unsigned long long)t.window_shared, (unsigned long long)t.window_batch,
                (unsigned long long)t.window_split);
    std::printf("index_entries=%llu\n", (unsigned long long)t.index_entries);
    std::printf("latent_page_read_bytes batch=%llu split=%llu\n",
                (unsigned long long)(t.page_read_batch * HM_LATENT_BYTES),
                (unsigned long long)(t.page_read_split * HM_LATENT_BYTES));
    std::printf("latent_write_bytes batch=%llu split=%llu\n",
                (unsigned long long)(t.latent_batch * 1024),
                (unsigned long long)(t.latent_split * 1024));
    std::printf("union_groups=%llu union_page_bytes=%llu\n",
                (unsigned long long)t.union_groups,
                (unsigned long long)(t.union_groups * HM_LATENT_BYTES));
    std::printf("launches batch=%llu split=%llu\n", (unsigned long long)t.launches_batch,
                (unsigned long long)t.launches_split);
    std::printf("displaced_by_split latent=%llu window=%llu launches=%llu map_entries=%llu\n",
                (unsigned long long)t.displaced_batch, (unsigned long long)t.displaced_window,
                (unsigned long long)t.displaced_launches, (unsigned long long)t.map_entries_split);
    std::printf("displaced_page_read_bytes=%llu displaced_write_bytes=%llu\n",
                (unsigned long long)(t.displaced_batch * HM_LATENT_BYTES),
                (unsigned long long)(t.displaced_batch * 1024));
    std::printf("split_page_read_bytes=%llu split_write_bytes=%llu split_map_bytes=%llu\n",
                (unsigned long long)(t.page_read_split * HM_LATENT_BYTES),
                (unsigned long long)(t.latent_split * 1024),
                (unsigned long long)(t.map_entries_split * 4));
    if (t.latent_split)
        std::printf("displaced_latent_ratio=%.3f\n",
                    double(t.displaced_batch) / double(t.latent_split));
    if (t.displaced_batch)
        std::printf("displaced_share_of_all_latent=%.6f\n",
                    double(t.displaced_batch) /
                        double(t.displaced_batch + t.latent_shared + t.latent_batch));
    return 0;
}
