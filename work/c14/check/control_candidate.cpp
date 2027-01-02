#include "bench_check.hpp"
#include "oracle.hpp"
#include "../hip/pages.hpp"
#include "../hip/selection.hpp"
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif
#include <hip/hip_runtime_api.h>
#include <cstring>

// >>> shared index coverage (work/c11/check extracts this block verbatim)
namespace shared_index {

// One descriptor and every observable of the entries that consume it. The
// device build runs the real kernels; the check build runs a CPU model whose
// row policy and host-side validation are taken from the pinned kernel source.
struct Inputs {
    unsigned m = 0, n = 0, source = HM_SOURCE_2, stride = 0, page_count = 0;
    std::vector<uint8_t> q, pool, keys, candidates;
    std::vector<float> weights;
    std::vector<unsigned> lengths, table, candidate_ids;
    enum class Alias { none, logits, lengths, q, weights, pool, table_row0, table_row1 };
    Alias alias = Alias::none;
    bool misaligned = false;
};

struct Outputs {
    hm_status_t status = HM_OK, select_status = HM_OK;
    unsigned error = 0;
    bool launched = false;
    std::vector<float> scores;    // (m + 1) * n, one poisoned guard row past the batch
    std::vector<unsigned> peaks;  // (m + 1) * width
    std::vector<int> tokens;      // m * HM_TOP_TOKENS
    std::vector<uint8_t> mask;    // m * width
    std::vector<unsigned> blocks; // m * HM_TOP_BLOCKS
};

constexpr float kPoisonScore = -1234.5f;
constexpr unsigned kPoisonWord = 0x5a5a5a5au;
constexpr int kPoisonToken = -2;
constexpr uint8_t kPoisonMask = 0x5a;

// The backend reports a missing device instead of quietly skipping coverage.
void require_device();
Outputs run(const Inputs &in, bool shared);

constexpr unsigned kN = 641, kStride = 12, kPages = 17, kDefect = 2;

enum class Row0 { clean, absent, out_of_range };
enum class Rest { pages, absent };
enum class Keys { spread, tied };

struct Fixture {
    Inputs in;
    unsigned width = 0;
    std::vector<float> scores;    // m * n
    std::vector<unsigned> peaks;  // m * width
    std::vector<int> tokens;      // m * HM_TOP_TOKENS
    std::vector<uint8_t> mask;    // m * width
    std::vector<unsigned> blocks; // m * HM_TOP_BLOCKS
};

// Independent keys are filled from (page, slot, channel); the tied variant
// repeats one byte so every reachable score of every row is identical and the
// selector has to break ties by position and pad the rest.
Fixture make(unsigned m, unsigned source, Row0 row0, Rest rest, Keys keys = Keys::spread) {
    Fixture f;
    Inputs &in = f.in;
    const unsigned rows = source == HM_SOURCE_20 ? 128 : 64;
    in.m = m;
    in.n = kN;
    in.source = source;
    in.stride = kStride;
    in.page_count = kPages;
    in.pool.assign(size_t(kPages) * HM_KV_PAGE_BYTES, 255);
    in.q.assign(size_t(m) * 32 * HM_KEY_BYTES, 0);
    in.weights.assign(size_t(m) * 32, 0.f);
    in.lengths.assign(m, 0);
    in.table.assign(size_t(m) * kStride, UINT32_MAX);
    for (unsigned page = 0; page < kPages; ++page)
        for (unsigned i = 0; i < rows; ++i) {
            auto *v = in.pool.data() + size_t(page) * HM_KV_PAGE_BYTES + HM_PAGE_KEY_OFFSET +
                      (64 * source + i) * HM_KEY_BYTES;
            for (unsigned j = 0; j < 64; ++j)
                v[j] = keys == Keys::tied ? 3 : uint8_t(5 * page + 7 * i + 11 * j);
            std::fill_n(v + 64, 4, 127);
        }
    std::vector<unsigned> map(kStride, UINT32_MAX);
    for (unsigned logical = 0; logical + 1 < kStride; ++logical)
        map[logical] = (logical * 7 + 3) % kPages;
    if (row0 == Row0::absent) map[kDefect] = UINT32_MAX;
    if (row0 == Row0::out_of_range) map[kDefect] = kPages + 5;
    // Row 0 is the only row the shared entry may read. Every later row is
    // poisoned so a per-row read cannot reproduce the row 0 answer.
    for (unsigned r = 0; r < m; ++r)
        for (unsigned logical = 0; logical < kStride; ++logical) {
            unsigned page = map[logical] < kPages ? map[logical] : 0;
            in.table[size_t(r) * kStride + logical] =
                !r ? map[logical] : rest == Rest::absent ? UINT32_MAX : (page + r) % kPages;
        }
    const unsigned edge[] = {kN, 0, 1, 7, 8, 9, 127, 128, 129, 511, 512, 513, kN - 1};
    for (unsigned r = 0; r < m; ++r) {
        in.lengths[r] = r < std::size(edge) ? edge[r] : kN - r;
        unsigned head = r % 32, channel = (7 * r) % 64;
        for (unsigned h = 0; h < 32; ++h)
            std::fill_n(in.q.data() + (size_t(r) * 32 + h) * HM_KEY_BYTES + 64, 4, 127);
        in.q[(size_t(r) * 32 + head) * HM_KEY_BYTES + channel] = 2;
        in.weights[r * 32 + head] = 0x1p-5f;
    }
    f.width = (kN + 7) / 8;
    hm_kv_pages pages{in.pool.data(), in.table.data(), kStride, kPages, source};
    f.scores.assign(size_t(m) * kN, -INFINITY);
    f.peaks.assign(size_t(m) * f.width, 0);
    f.tokens.assign(size_t(m) * HM_TOP_TOKENS, -1);
    f.mask.assign(size_t(m) * f.width, 0);
    f.blocks.assign(size_t(m) * HM_TOP_BLOCKS, UINT32_MAX);
    for (unsigned r = 0; r < m; ++r) {
        unsigned len = std::min(in.lengths[r], kN);
        std::vector<float> row(kN, -INFINITY);
        // A 64-key slice never crosses a page, so one locate per slice is the
        // device's reachability rule for the whole slice.
        for (unsigned start = 0; start < len; start += 64) {
            hm::PageRow slice;
            if (!hm::locate(pages, 0, start, slice)) continue;
            for (unsigned i = start; i < std::min(len, start + 64); ++i) {
                hm::PageRow at;
                if (!hm::locate(pages, 0, i, at)) continue;
                row[i] = ref::index(in.q.data() + size_t(r) * 32 * HM_KEY_BYTES,
                                    in.pool.data() + at.key, in.weights.data() + r * 32);
            }
        }
        std::copy(row.begin(), row.end(), f.scores.begin() + size_t(r) * kN);
        for (unsigned i = 0; i < f.width; ++i)
            f.peaks[size_t(r) * f.width + i] = hm::block_key(row.data(), i, len);
        auto best = ref::best(row, HM_TOP_TOKENS);
        std::copy(best.begin(), best.end(), f.tokens.begin() + size_t(r) * HM_TOP_TOKENS);
        auto selected = ref::blocks(row, len);
        std::copy(selected.begin(), selected.end(), f.mask.begin() + size_t(r) * f.width);
        unsigned cursor = r * HM_TOP_BLOCKS;
        for (unsigned i = 0; i < f.width; ++i)
            if (selected[i]) f.blocks[cursor++] = i;
    }
    return f;
}

// The comparator: row 0 replicated into every row, scored by the real
// per-row entry. Same keys, same queries, same lengths, same dispatch.
Inputs replicated(Inputs in) {
    for (unsigned r = 1; r < in.m; ++r)
        std::copy_n(in.table.begin(), in.stride, in.table.begin() + size_t(r) * in.stride);
    return in;
}

template <class T>
void same(const std::vector<T> &got, const std::vector<T> &want, const char *what) {
    if (got.size() != want.size() ||
        std::memcmp(got.data(), want.data(), got.size() * sizeof(T)))
        fail(what);
}

void equivalence(unsigned m, unsigned source, Rest rest, Keys keys) {
    Fixture f = make(m, source, Row0::clean, rest, keys);
    Outputs got = run(f.in, true), want = run(replicated(f.in), false);
    if (got.status != HM_OK || got.select_status != HM_OK || got.error || !got.launched)
        fail("shared entry rejected a valid row0-only batch");
    if (want.status != HM_OK || want.select_status != HM_OK || want.error || !want.launched)
        fail("baseline entry rejected the replicated comparator");
    same(got.scores, want.scores, "shared scores differ from the replicated baseline");
    same(got.peaks, want.peaks, "shared maxima differ from the replicated baseline");
    same(got.tokens, want.tokens, "shared token IDs differ from the replicated baseline");
    same(got.mask, want.mask, "shared block mask differs from the replicated baseline");
    same(got.blocks, want.blocks, "shared block IDs differ from the replicated baseline");
    if (got.scores.size() != f.scores.size() + kN || got.peaks.size() != f.peaks.size() + f.width)
        fail("coverage buffers lost their guard row");
    same(std::vector<float>(got.scores.begin(), got.scores.end() - kN), f.scores,
         "shared scores disagree with the CPU oracle");
    same(std::vector<unsigned>(got.peaks.begin(), got.peaks.end() - f.width), f.peaks,
         "shared maxima disagree with the CPU oracle");
    same(got.tokens, f.tokens, "shared token IDs disagree with the CPU oracle");
    same(got.mask, f.mask, "shared block mask disagrees with the CPU oracle");
    same(got.blocks, f.blocks, "shared block IDs disagree with the CPU oracle");
    for (unsigned i = 0; i < kN; ++i)
        if (got.scores[size_t(m) * kN + i] != kPoisonScore)
            fail("a score row past the batch was written");
    for (unsigned i = 0; i < f.width; ++i)
        if (got.peaks[size_t(m) * f.width + i] != kPoisonWord)
            fail("a maxima row past the batch was written");
}

void rejected(unsigned m, unsigned source, Row0 defect) {
    Fixture f = make(m, source, defect, Rest::pages);
    Outputs got = run(f.in, true), want = run(replicated(f.in), false);
    if (got.status != HM_OK || want.status != HM_OK)
        fail("an invalid page entry changed the launch status");
    if (got.error != HM_INVALID_ARGUMENT || want.error != HM_INVALID_ARGUMENT)
        fail("an invalid page entry did not set HM_INVALID_ARGUMENT");
    same(got.scores, want.scores, "invalid page scores differ from the replicated baseline");
}

void long_row() {
    Fixture f = make(5, HM_SOURCE_2, Row0::clean, Rest::pages);
    f.in.lengths[2] = kN + 1;
    Outputs got = run(f.in, true), want = run(replicated(f.in), false);
    if (got.status != HM_OK || want.status != HM_OK)
        fail("a length past the context changed the launch status");
    if (got.error != HM_INVALID_ARGUMENT || want.error != HM_INVALID_ARGUMENT)
        fail("a length past the context was not rejected");
    same(got.scores, want.scores, "long row scores differ from the replicated baseline");
}

void wrapper() {
    Fixture f = make(5, HM_SOURCE_2, Row0::clean, Rest::pages);
    {
        Inputs in = f.in;
        in.keys.assign(size_t(kN) * HM_KEY_BYTES, 0);
        Outputs got = run(in, true);
        if (got.status != HM_INVALID_ARGUMENT || got.launched || got.error)
            fail("shared entry accepted flat keys");
        if (run(in, false).status != HM_OK) fail("baseline entry refused flat keys");
    }
    for (int mode = 0; mode < 2; ++mode) {
        Inputs in = f.in;
        if (mode)
            in.candidates.assign(size_t(in.m) * f.width, 1);
        else
            in.candidate_ids.assign(size_t(in.m) * HM_TOP_BLOCKS, UINT32_MAX);
        Outputs got = run(in, true);
        if (got.status != HM_INVALID_ARGUMENT || got.launched || got.error)
            fail("shared entry accepted a candidate filter");
        if (run(in, false).status != HM_INVALID_ARGUMENT)
            fail("baseline entry accepted a candidate filter next to maxima");
    }
}

void aliases() {
    Fixture f = make(5, HM_SOURCE_2, Row0::clean, Rest::pages);
    for (auto alias : {Inputs::Alias::logits, Inputs::Alias::lengths, Inputs::Alias::q,
                       Inputs::Alias::weights, Inputs::Alias::pool, Inputs::Alias::table_row0}) {
        Inputs in = f.in;
        in.alias = alias;
        if (run(in, true).status != HM_INVALID_ARGUMENT)
            fail("shared entry accepted a maxima buffer inside an input");
        if (run(replicated(in), false).status != HM_INVALID_ARGUMENT)
            fail("baseline entry accepted a maxima buffer inside an input");
    }
    {
        Inputs in = f.in;
        in.misaligned = true;
        if (run(in, true).status != HM_INVALID_ARGUMENT ||
            run(replicated(in), false).status != HM_INVALID_ARGUMENT)
            fail("an unaligned maxima buffer was accepted");
    }
    {
        // Only row 0 is read, so a maxima buffer inside row >= 1 is safe for
        // the shared entry and unsafe for the per-row entry.
        Inputs in = f.in;
        in.alias = Inputs::Alias::table_row1;
        Outputs got = run(in, true);
        if (got.status != HM_OK || got.select_status != HM_OK || got.error || !got.launched)
            fail("shared entry refused a maxima buffer outside table row 0");
        same(std::vector<float>(got.scores.begin(), got.scores.end() - kN), f.scores,
             "row0-only scores changed with a row >= 1 maxima alias");
        if (run(replicated(in), false).status != HM_INVALID_ARGUMENT)
            fail("per-row entry accepted a maxima buffer inside table row 1");
    }
}

void coverage() {
    require_device();
    // Tile heights 4, 8 and 16 with a single row, partial tiles, full tiles,
    // a zero-length row and a guard row past the batch.
    for (unsigned source : {HM_SOURCE_2, HM_SOURCE_20})
        for (unsigned m : {1u, 2u, 3u, 4u, 5u, 8u, 9u, 15u, 16u, 17u, 33u})
            for (Rest rest : {Rest::pages, Rest::absent})
                equivalence(m, source, rest, Keys::spread);
    // Every reachable score equal: tie IDs and both paddings.
    for (unsigned source : {HM_SOURCE_2, HM_SOURCE_20})
        for (unsigned m : {2u, 5u, 17u}) equivalence(m, source, Rest::pages, Keys::tied);
    // Invalid entries in the one row the shared entry may read.
    for (Row0 defect : {Row0::absent, Row0::out_of_range})
        for (unsigned source : {HM_SOURCE_2, HM_SOURCE_20})
            for (unsigned m : {1u, 5u, 17u}) rejected(m, source, defect);
    long_row();
    wrapper();
    aliases();
}

} // namespace shared_index
// <<< shared index coverage

namespace shared_index {
namespace {

void hip_check(hipError_t status, const char *what) {
    if (status == hipSuccess) return;
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(status));
    fail("shared index coverage could not run on this device");
}

struct Buffer {
    void *p = nullptr;
    explicit Buffer(size_t bytes) {
        hip_check(hipMalloc(&p, bytes ? bytes : 1), "hipMalloc");
    }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() { static_cast<void>(hipFree(p)); }

    template <class T> void put(const std::vector<T> &v) {
        if (v.empty()) return;
        hip_check(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice),
                  "hipMemcpy to device");
    }
    template <class T> void fill(T value, size_t count) { put(std::vector<T>(count, value)); }
    template <class T> std::vector<T> get(size_t count) const {
        std::vector<T> v(count);
        if (count)
            hip_check(hipMemcpy(v.data(), p, count * sizeof(T), hipMemcpyDeviceToHost),
                      "hipMemcpy to host");
        return v;
    }
};

} // namespace

void require_device() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count < 1)
        fail("shared index coverage needs a HIP device built for TARGET_GPU_ARCH");
}

Outputs run(const Inputs &in, bool shared) {
    Outputs out;
    const unsigned width = (in.n + 7) / 8;
    const size_t score_count = size_t(in.m + 1) * in.n, peak_count = size_t(in.m + 1) * width;
    const size_t table_words = size_t(in.m) * in.stride + peak_count;
    const size_t scratch_bytes = hm_select_scratch_bytes(in.m, in.n, 0);
    Buffer q(in.q.size()), pool(in.pool.size()), keys(in.keys.size()),
        candidates(in.candidates.size()), ids(in.candidate_ids.size()),
        weights(in.weights.size() * sizeof(float)),
        lengths(in.lengths.size() * sizeof(unsigned)),
        table(table_words * sizeof(unsigned)), logits(score_count * sizeof(float)),
        maxima(peak_count * sizeof(unsigned) + 2 * sizeof(unsigned)), error(sizeof(unsigned)),
        scratch(scratch_bytes), positions(size_t(in.m) * HM_TOP_TOKENS * sizeof(int)),
        mask(size_t(in.m) * width), blocks(size_t(in.m) * HM_TOP_BLOCKS * sizeof(unsigned));

    std::vector<unsigned> host_table(table_words, 0);
    std::copy(in.table.begin(), in.table.end(), host_table.begin());
    q.put(in.q);
    pool.put(in.pool);
    keys.put(in.keys);
    candidates.put(in.candidates);
    ids.put(in.candidate_ids);
    weights.put(in.weights);
    lengths.put(in.lengths);
    table.put(host_table);
    logits.fill(kPoisonScore, score_count);
    maxima.fill(kPoisonWord, peak_count + 2);
    positions.fill(kPoisonToken, size_t(in.m) * HM_TOP_TOKENS);
    mask.fill(kPoisonMask, size_t(in.m) * width);
    blocks.fill(kPoisonWord, size_t(in.m) * HM_TOP_BLOCKS);
    scratch.fill(0u, scratch_bytes / sizeof(unsigned));
    error.fill(0u, 1);

    // The alias cases place the maxima buffer inside another caller buffer so
    // the host-side overlap rules decide the outcome before anything launches.
    unsigned *maxima_p = static_cast<unsigned *>(maxima.p);
    switch (in.alias) {
    case Inputs::Alias::none: break;
    case Inputs::Alias::logits: maxima_p = static_cast<unsigned *>(logits.p) + 1; break;
    case Inputs::Alias::lengths: maxima_p = static_cast<unsigned *>(lengths.p); break;
    case Inputs::Alias::q:
        maxima_p = reinterpret_cast<unsigned *>(static_cast<uint8_t *>(q.p) + 4);
        break;
    case Inputs::Alias::weights: maxima_p = reinterpret_cast<unsigned *>(weights.p); break;
    case Inputs::Alias::pool: maxima_p = reinterpret_cast<unsigned *>(pool.p); break;
    case Inputs::Alias::table_row0: maxima_p = static_cast<unsigned *>(table.p); break;
    case Inputs::Alias::table_row1: maxima_p = static_cast<unsigned *>(table.p) + in.stride; break;
    }
    if (in.misaligned)
        maxima_p = reinterpret_cast<unsigned *>(static_cast<uint8_t *>(maxima.p) + 1);

    hm_kv_pages pages =
        in.keys.empty() ? hm_kv_pages{static_cast<uint8_t *>(pool.p),
                                      static_cast<const unsigned *>(table.p), in.stride,
                                      in.page_count, in.source}
                        : hm_kv_pages{};
    hm_index index{static_cast<const uint8_t *>(q.p),
                   in.keys.empty() ? nullptr : static_cast<const uint8_t *>(keys.p),
                   static_cast<const float *>(weights.p),
                   static_cast<const unsigned *>(lengths.p),
                   in.candidates.empty() ? nullptr : static_cast<const uint8_t *>(candidates.p),
                   static_cast<float *>(logits.p), in.m, in.n, pages,
                   in.candidate_ids.empty() ? nullptr : static_cast<const unsigned *>(ids.p)};
    hm_context ctx{nullptr, static_cast<unsigned *>(error.p)};

    out.status = shared ? hm_index_iu8_shared_with_maxima(ctx, index, maxima_p)
                        : hm_index_iu8_with_maxima(ctx, index, maxima_p);
    if (out.status != HM_OK && out.status != HM_INVALID_ARGUMENT) {
        std::fprintf(stderr, "index launch: %s\n", hipGetErrorString(hipGetLastError()));
        fail("shared index coverage could not launch on this device");
    }
    out.launched = out.status == HM_OK;
    if (out.launched) {
        hm_selection selection{static_cast<const float *>(logits.p),
                               static_cast<const unsigned *>(lengths.p), nullptr,
                               static_cast<int *>(positions.p), static_cast<uint8_t *>(mask.p),
                               static_cast<unsigned *>(blocks.p), in.m, in.n,
                               static_cast<unsigned *>(scratch.p), scratch_bytes};
        out.select_status = hm_select_tiled_with_maxima(ctx, selection, maxima_p);
        if (out.select_status != HM_OK && out.select_status != HM_INVALID_ARGUMENT) {
            std::fprintf(stderr, "select launch: %s\n", hipGetErrorString(hipGetLastError()));
            fail("shared index coverage could not launch the selector on this device");
        }
    }
    hip_check(hipDeviceSynchronize(), "hipDeviceSynchronize");
    out.error = error.get<unsigned>(1)[0];
    out.scores = logits.get<float>(score_count);
    out.tokens = positions.get<int>(size_t(in.m) * HM_TOP_TOKENS);
    out.mask = mask.get<uint8_t>(size_t(in.m) * width);
    out.blocks = blocks.get<unsigned>(size_t(in.m) * HM_TOP_BLOCKS);
    if (in.alias == Inputs::Alias::none && !in.misaligned)
        out.peaks = std::vector<unsigned>(maxima_p, maxima_p + peak_count);
    else
        out.peaks.assign(peak_count, kPoisonWord);
    return out;
}

} // namespace shared_index

int main() { shared_index::coverage(); }
