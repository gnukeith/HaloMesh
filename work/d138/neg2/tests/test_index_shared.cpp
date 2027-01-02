// Differential coverage for the shared page-descriptor index entry.
//
// hm_index_iu8_shared_with_maxima reads table[0 * table_stride + logical] and
// no other row, so one immutable table row serves every query. Its results
// must equal the per-row entry run on a table whose rows are all copies of
// row 0, while rows past the first are poisoned so a per-row read cannot
// reproduce the row 0 answer. This target needs a device: it fails, never
// skips, without one.
#include "bench_check.hpp"
#include "oracle.hpp"
#include "../hip/pages.hpp"
#include "../hip/selection.hpp"
// The kernels test target uses the host compiler, so select the HIP platform
// before the host API header is read.
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif
#include <hip/hip_runtime_api.h>
#include <cstring>

namespace shared_index {

// One descriptor and every observable of the entries that consume it.
struct Inputs {
    unsigned m = 0, n = 0, source = HM_SOURCE_2, stride = 0, page_count = 0;
    std::vector<uint8_t> q, pool, keys, candidates;
    std::vector<float> weights;
    std::vector<unsigned> lengths, table, candidate_ids;
    enum class Alias { none, logits, lengths, q, weights, pool, table_row0, table_row1 };
    enum class Scale { clean, key, query };
    Alias alias = Alias::none;
    Scale scale = Scale::clean;
    bool blocks_only = false;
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
    // Whole allocations, so the guard rows and the tails past every contracted
    // extent stay observable.
    std::vector<unsigned> maxima_raw;                // (m + 1) * width + 2
    std::vector<unsigned> table_before, table_after; // m * stride + (m + 1) * width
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

// A UE8M0 scale of 255 is NaN. The key reached through logical 2 and the first
// query head of row 0 both poison every partial sum they contribute to.
void poison_scale(Inputs &in, Inputs::Scale scale) {
    if (scale == Inputs::Scale::key)
        in.pool[HM_PAGE_KEY_OFFSET + (64 * in.source + 3) * HM_KEY_BYTES + 64] = 255;
    if (scale == Inputs::Scale::query) in.q[64] = 255;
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
        (got.size() && std::memcmp(got.data(), want.data(), got.size() * sizeof(T))))
        fail(what);
}

template <class T>
bool all_equal(const std::vector<T> &v, T value) {
    return std::all_of(v.begin(), v.end(), [&](T x) { return x == value; });
}

// NaN payloads are not part of the contract; the error flag is.
void same_nan(const std::vector<float> &got, const std::vector<float> &want, const char *what) {
    if (got.size() != want.size()) fail(what);
    for (size_t i = 0; i < got.size(); ++i)
        if (std::isnan(got[i]) != std::isnan(want[i]) ||
            (!std::isnan(got[i]) && std::memcmp(&got[i], &want[i], sizeof(float))))
            fail(what);
}

// A host-rejected request must never reach the device, and must leave every
// caller buffer exactly as it was uploaded.
void rejected_by_host(const Outputs &o, const char *what) {
    if (o.status != HM_INVALID_ARGUMENT || o.launched || o.error) fail(what);
    if (o.table_after != o.table_before || !all_equal(o.maxima_raw, kPoisonWord) ||
        !all_equal(o.scores, kPoisonScore) || !all_equal(o.peaks, kPoisonWord) ||
        !all_equal(o.tokens, kPoisonToken) || !all_equal(o.mask, kPoisonMask) ||
        !all_equal(o.blocks, kPoisonWord))
        fail("a host-rejected request wrote to a caller buffer");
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
    for (size_t i = got.peaks.size(); i < got.maxima_raw.size(); ++i)
        if (got.maxima_raw[i] != kPoisonWord)
            fail("a maxima word past the guard row was written");
    if (got.table_after != got.table_before) fail("an unaliased run wrote into the page table");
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
        rejected_by_host(run(in, true), "shared entry accepted flat keys");
        if (run(in, false).status != HM_OK) fail("baseline entry refused flat keys");
    }
    for (int mode = 0; mode < 2; ++mode) {
        Inputs in = f.in;
        if (mode)
            in.candidates.assign(size_t(in.m) * f.width, 1);
        else
            in.candidate_ids.assign(size_t(in.m) * HM_TOP_BLOCKS, UINT32_MAX);
        rejected_by_host(run(in, true), "shared entry accepted a candidate filter");
        rejected_by_host(run(in, false),
                         "baseline entry accepted a candidate filter next to maxima");
    }
}

void aliases() {
    Fixture f = make(5, HM_SOURCE_2, Row0::clean, Rest::pages);
    for (auto alias : {Inputs::Alias::logits, Inputs::Alias::lengths, Inputs::Alias::q,
                       Inputs::Alias::weights, Inputs::Alias::pool, Inputs::Alias::table_row0}) {
        Inputs in = f.in;
        in.alias = alias;
        rejected_by_host(run(in, true), "shared entry accepted a maxima buffer inside an input");
        rejected_by_host(run(replicated(in), false),
                         "baseline entry accepted a maxima buffer inside an input");
    }
    {
        Inputs in = f.in;
        in.misaligned = true;
        rejected_by_host(run(in, true), "shared entry accepted an unaligned maxima buffer");
        rejected_by_host(run(replicated(in), false),
                         "baseline entry accepted an unaligned maxima buffer");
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
        // The maxima output lands inside the table here, so every other output
        // has to be rechecked on its own instead of inferred from the scores.
        same(got.tokens, f.tokens, "row0-only token IDs changed with a row >= 1 maxima alias");
        same(got.mask, f.mask, "row0-only block mask changed with a row >= 1 maxima alias");
        same(got.blocks, f.blocks, "row0-only block IDs changed with a row >= 1 maxima alias");
        const size_t peaks_at = in.stride, peaks_end = in.stride + f.peaks.size();
        same(std::vector<unsigned>(got.table_after.begin() + peaks_at,
                                   got.table_after.begin() + peaks_end),
             f.peaks, "the block maxima written into table row 1 are wrong");
        // Row 0 is the only row the shared entry may read and must stay
        // immutable. Everything past the maxima extent keeps the canary the
        // harness uploaded, which is what makes the tail check meaningful.
        if (!std::equal(got.table_after.begin(), got.table_after.begin() + peaks_at,
                        got.table_before.begin()))
            fail("the shared entry wrote into the immutable table row 0");
        if (!std::equal(got.table_after.begin() + peaks_end, got.table_after.end(),
                        got.table_before.begin() + peaks_end) ||
            !all_equal(std::vector<unsigned>(got.table_before.begin() + peaks_end,
                                             got.table_before.end()),
                       kPoisonWord))
            fail("a maxima row past the batch was written into the table");
        if (!all_equal(got.maxima_raw, kPoisonWord))
            fail("the unused maxima allocation was written");
        for (unsigned i = 0; i < kN; ++i)
            if (got.scores[size_t(in.m) * kN + i] != kPoisonScore)
                fail("a score row past the batch was written");
        rejected_by_host(run(replicated(in), false),
                         "per-row entry accepted a maxima buffer inside table row 1");
    }
}

// An invalid scale must be reported, not ranked.
void scales() {
    for (unsigned source : {HM_SOURCE_2, HM_SOURCE_20})
        for (auto scale : {Inputs::Scale::key, Inputs::Scale::query})
            for (unsigned m : {1u, 5u}) {
                Fixture f = make(m, source, Row0::clean, Rest::pages);
                Inputs in = f.in;
                poison_scale(in, scale);
                Outputs got = run(in, true), want = run(replicated(in), false);
                if (got.status != HM_OK || got.select_status != HM_OK || !got.launched ||
                    want.status != HM_OK || want.select_status != HM_OK || !want.launched)
                    fail("an invalid scale changed the launch status");
                if (got.error != HM_NONFINITE || want.error != HM_NONFINITE)
                    fail("an invalid scale was not rejected");
                same_nan(got.scores, want.scores,
                         "invalid scale scores differ from the replicated baseline");
            }
}

// The newest reachable block is the only emitted peak encoded as UINT32_MAX,
// and it is always selected, even when every other block ties.
void pin() {
    for (unsigned source : {HM_SOURCE_2, HM_SOURCE_20})
        for (unsigned m : {1u, 5u, 17u}) {
            Fixture f = make(m, source, Row0::clean, Rest::pages, Keys::tied);
            Outputs got = run(f.in, true);
            if (got.status != HM_OK || got.select_status != HM_OK || got.error || !got.launched)
                fail("pinned block coverage did not launch");
            for (unsigned r = 0; r < m; ++r) {
                unsigned len = std::min(f.in.lengths[r], kN);
                unsigned newest = len ? (len - 1) / 8 : f.width;
                for (unsigned i = 0; i < f.width; ++i) {
                    size_t at = size_t(r) * f.width + i;
                    if ((got.peaks[at] == UINT32_MAX) != (i == newest))
                        fail("exactly the newest reachable block must be pinned");
                    if (!len && (got.peaks[at] || got.mask[at]))
                        fail("an empty row emitted or selected a block");
                    if (i == newest && !got.mask[at])
                        fail("the newest reachable block was not selected");
                }
            }
        }
}

// L20 candidate selection asks for sorted block IDs and no mask, exactly as
// the runtime does when it feeds the next layer's compact pass. An unrequested
// output must stay untouched.
void blocks_only() {
    for (unsigned m : {1u, 5u, 17u}) {
        Fixture f = make(m, HM_SOURCE_20, Row0::clean, Rest::pages);
        Inputs in = f.in;
        in.blocks_only = true;
        Outputs got = run(in, true), want = run(replicated(in), false);
        if (got.status != HM_OK || got.select_status != HM_OK || got.error || !got.launched ||
            want.status != HM_OK || want.select_status != HM_OK || want.error || !want.launched)
            fail("block-ID-only selection did not launch");
        same(got.blocks, want.blocks, "block IDs differ from the replicated baseline");
        same(got.blocks, f.blocks, "block IDs disagree with the CPU oracle");
        same(got.tokens, f.tokens, "block-ID-only token IDs disagree with the CPU oracle");
        if (got.mask != std::vector<uint8_t>(got.mask.size(), kPoisonMask))
            fail("an unrequested block mask was written");
    }
}

void coverage() {
    require_device();
    // Tile heights 4, 8 and 16 with a single row, partial tiles, full tiles,
    // a zero-length row and a guard row past the batch.
    for (unsigned source : {HM_SOURCE_2, HM_SOURCE_8, HM_SOURCE_14, HM_SOURCE_20})
        for (unsigned m : {1u, 2u, 3u, 4u, 5u, 8u, 9u, 15u, 16u, 17u, 33u})
            for (Rest rest : {Rest::pages, Rest::absent})
                equivalence(m, source, rest, Keys::spread);
    // Every reachable score equal: tie IDs and both paddings.
    for (unsigned source : {HM_SOURCE_2, HM_SOURCE_8, HM_SOURCE_14, HM_SOURCE_20})
        for (unsigned m : {2u, 5u, 17u}) equivalence(m, source, Rest::pages, Keys::tied);
    // Invalid entries in the one row the shared entry may read.
    for (Row0 defect : {Row0::absent, Row0::out_of_range})
        for (unsigned source : {HM_SOURCE_2, HM_SOURCE_8, HM_SOURCE_14, HM_SOURCE_20})
            for (unsigned m : {1u, 5u, 17u}) rejected(m, source, defect);
    long_row();
    wrapper();
    aliases();
    scales();
    pin();
    blocks_only();
}

namespace {

void hip_check(hipError_t status, const char *what) {
    if (status == hipSuccess) return;
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(status));
    fail("shared index coverage could not run on this device");
}

// Typed, status-checked device buffer. Sizes are element counts, so a
// byte/element mix-up cannot be written, and read() is the only way out of
// device memory, so a host read of a device pointer cannot be written either.
template <class T> struct Buffer {
    T *p = nullptr;
    size_t size;
    explicit Buffer(size_t n) : size(n) {
        hip_check(hipMalloc(reinterpret_cast<void **>(&p), (n ? n : 1) * sizeof(T)), "hipMalloc");
    }
    explicit Buffer(const std::vector<T> &v) : Buffer(v.size()) { put(v); }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() { hip_check(hipFree(p), "hipFree"); }

    void put(const std::vector<T> &v) {
        if (v.empty()) return;
        hip_check(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice),
                  "hipMemcpy to device");
    }
    void fill(T value) { put(std::vector<T>(size, value)); }
    std::vector<T> read() const {
        std::vector<T> v(size);
        if (size)
            hip_check(hipMemcpy(v.data(), p, size * sizeof(T), hipMemcpyDeviceToHost),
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
    const size_t scratch_words = hm_select_scratch_bytes(in.m, in.n, 0) / sizeof(unsigned);
    // The table allocation carries the maxima alias extent of row >= 1. Fill
    // the extension with the poison word so every tail canary is a defined
    // value instead of an arbitrary zero.
    std::vector<unsigned> rows = in.table;
    rows.resize(size_t(in.m) * in.stride + peak_count, kPoisonWord);
    out.table_before = rows;
    Buffer<uint8_t> q(in.q), pool(in.pool), keys(in.keys), candidates(in.candidates),
        mask(size_t(in.m) * width);
    Buffer<float> weights(in.weights), logits(score_count);
    Buffer<unsigned> lengths(in.lengths), ids(in.candidate_ids), table(rows),
        maxima(peak_count + 2), error(1), scratch(scratch_words),
        blocks(size_t(in.m) * HM_TOP_BLOCKS);
    Buffer<int> positions(size_t(in.m) * HM_TOP_TOKENS);

    logits.fill(kPoisonScore);
    maxima.fill(kPoisonWord);
    positions.fill(kPoisonToken);
    mask.fill(kPoisonMask);
    blocks.fill(kPoisonWord);
    scratch.fill(0u);
    error.fill(0u);

    // The alias cases place the maxima buffer inside another caller buffer so
    // the host-side overlap rules decide the outcome before anything launches.
    unsigned *maxima_p = maxima.p;
    switch (in.alias) {
    case Inputs::Alias::none: break;
    case Inputs::Alias::logits: maxima_p = reinterpret_cast<unsigned *>(logits.p) + 1; break;
    case Inputs::Alias::lengths: maxima_p = lengths.p; break;
    case Inputs::Alias::q: maxima_p = reinterpret_cast<unsigned *>(q.p + 4); break;
    case Inputs::Alias::weights: maxima_p = reinterpret_cast<unsigned *>(weights.p); break;
    case Inputs::Alias::pool: maxima_p = reinterpret_cast<unsigned *>(pool.p); break;
    case Inputs::Alias::table_row0: maxima_p = table.p; break;
    case Inputs::Alias::table_row1: maxima_p = table.p + in.stride; break;
    }
    if (in.misaligned)
        maxima_p = reinterpret_cast<unsigned *>(reinterpret_cast<uint8_t *>(maxima.p) + 1);

    hm_kv_pages pages = in.keys.empty()
                            ? hm_kv_pages{pool.p, table.p, in.stride, in.page_count, in.source}
                            : hm_kv_pages{};
    hm_index index{q.p,
                   in.keys.empty() ? nullptr : keys.p,
                   weights.p,
                   lengths.p,
                   in.candidates.empty() ? nullptr : candidates.p,
                   logits.p,
                   in.m,
                   in.n,
                   pages,
                   in.candidate_ids.empty() ? nullptr : ids.p};
    hm_context ctx{nullptr, error.p};

    out.status = shared ? hm_index_iu8_shared_with_maxima(ctx, index, maxima_p)
                        : hm_index_iu8_with_maxima(ctx, index, maxima_p);
    if (out.status != HM_OK && out.status != HM_INVALID_ARGUMENT) {
        hip_check(hipGetLastError(), "index launch");
        fail("shared index coverage could not launch on this device");
    }
    out.launched = out.status == HM_OK;
    if (out.launched) {
        hm_selection selection{logits.p,
                               lengths.p,
                               nullptr,
                               positions.p,
                               in.blocks_only ? nullptr : mask.p,
                               blocks.p,
                               in.m,
                               in.n,
                               scratch.p,
                               scratch_words * sizeof(unsigned)};
        out.select_status = hm_select_tiled_with_maxima(ctx, selection, maxima_p);
        if (out.select_status != HM_OK && out.select_status != HM_INVALID_ARGUMENT) {
            hip_check(hipGetLastError(), "select launch");
            fail("shared index coverage could not launch the selector on this device");
        }
    }
    hip_check(hipDeviceSynchronize(), "hipDeviceSynchronize");
    out.error = error.read()[0];
    out.scores = logits.read();
    out.tokens = positions.read();
    out.mask = mask.read();
    out.blocks = blocks.read();
    // An aliased maxima pointer is not a maxima buffer, so keep the poison.
    out.maxima_raw = maxima.read();
    if (in.alias == Inputs::Alias::none && !in.misaligned)
        out.peaks.assign(out.maxima_raw.begin(), out.maxima_raw.begin() + peak_count);
    else
        out.peaks.assign(peak_count, kPoisonWord);
    out.table_after = table.read();
    return out;
}

} // namespace shared_index

int main() { shared_index::coverage(); }
