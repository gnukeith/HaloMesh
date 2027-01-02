#include "runtime_internal.hpp"
#include "probe_state.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

// Minimal host-side stand-ins for the two HIP symbols touched by the pasted
// HeadProjection::prepare and the driver checks. No device code is compiled.
using hipStream_t = void *;
enum hipError_t_stub { hipSuccess = 0 };
enum hipMemcpyKind_stub { hipMemcpyHostToDevice = 1, hipMemcpyDeviceToHost = 2 };
static inline int hipMemcpyAsync(void *dst, const void *src, size_t bytes,
                                 hipMemcpyKind_stub, hipStream_t) {
    if (dst && src && bytes) std::memcpy(dst, src, bytes);
    return hipSuccess;
}

namespace hmrt {
#include "head_projection.inc"
} // namespace hmrt

using namespace hmrt;

#ifndef HAS_INIT
#define HAS_INIT 1
#endif

namespace {

Engine *g_engine = nullptr;
float *g_logits = nullptr;
std::vector<uint16_t> g_xnorm;
std::vector<uint32_t> g_arg_host;
std::vector<uint32_t> g_tmp_u32;
std::vector<uint32_t> g_group;
std::vector<uint16_t> g_tmp_bf16;
SeqState *g_seq = nullptr;
uint64_t g_failures = 0;

void fail(const char *file, int line, const char *msg) {
    ++g_failures;
    std::fprintf(stderr, "FAIL %s:%d %s\n", file, line, msg);
}

#define CHECK(cond, msg) do { if (!(cond)) fail(__FILE__, __LINE__, msg); } while (0)

uint32_t expected_tag(uint32_t seed, uint64_t call, uint32_t r) {
    return (seed << 20) | (uint32_t(call & 0xfffu) << 8) | r;
}

uint32_t load_tag(const float *p) {
    uint32_t bits = 0;
    std::memcpy(&bits, p, sizeof(bits));
    return bits;
}

void reset_env(uint32_t width) {
    probe::reset();
    g_engine->index_logits = g_logits;
    g_engine->x_norm = g_xnorm.data();
    g_engine->tmp_bf16 = g_tmp_bf16.data();
    g_engine->tmp_u32 = g_tmp_u32.data();
    g_engine->arg_host_buf = g_arg_host.data();
    g_engine->group_start_dev = g_group.data();
    g_engine->stream = reinterpret_cast<void *>(uintptr_t(0x1000));
    g_engine->owner = nullptr;
    g_engine->prof.reset();
    g_engine->tier1_fusions = false;
    g_engine->plan.step_id = 1;
    g_engine->w.head = TensorRef{};
    g_engine->w.head.rows = width;
    g_engine->w.head.cols = kHidden;
    g_engine->w.head.dtype = DType::BF16;
    g_engine->w.head_rows = width;
    g_engine->w.head_off = 0;
    probe::index_base = reinterpret_cast<uintptr_t>(g_logits);
    probe::group_base = reinterpret_cast<uintptr_t>(g_group.data());
    probe::index_words = size_t(kIndexLogitsBytes) / sizeof(float);
}

void build_head(HeadRows &head, unsigned total, bool noncontig) {
    head = HeadRows{};
    head.size = total;
    head.greedy = true;
    head.all_greedy = true;
    for (unsigned i = 0; i < total; ++i) head.source[i] = noncontig ? 2u * i : i;
    std::fill_n(head.offset, HM_STEP_MAX_SLOTS, UINT32_MAX);
}

void test_partition() {
    const uint32_t widths[] = {0u, 1u, 2u, 3u, 15u, 16u, 17u, 128u, 255u, 256u, 257u,
                               512u, 1024u, 43072u, 43104u, 129280u,
                               uint32_t(kIndexLogitsBytes / 4),
                               uint32_t(kIndexLogitsBytes / 4) + 1u, UINT32_MAX};
    for (unsigned total = 1; total <= 8192; ++total) {
        for (uint32_t width : widths) {
            const HeadChunk first = head_chunk(0, total, width);
            if (!width || size_t(width) > kIndexLogitsBytes / sizeof(float)) {
                CHECK(first.count == 0, "invalid width must yield empty chunk");
                continue;
            }
            CHECK(first.count > 0 && first.first == 0, "first chunk must start at 0");
            unsigned covered = 0;
            unsigned chunks = 0;
            while (covered < total) {
                const HeadChunk c = head_chunk(covered, total, width);
                CHECK(c.count > 0, "partition chunk empty");
                CHECK(c.first == covered, "partition gap/overlap");
                CHECK(c.count <= kHeadChunkRows, "chunk exceeds kHeadChunkRows");
                CHECK(size_t(c.count) * width * sizeof(float) <= kIndexLogitsBytes,
                      "chunk exceeds index logits bytes");
                CHECK(size_t(c.first) + c.count <= total, "chunk past end");
                const unsigned probes[3] = {c.first, c.first + c.count / 2,
                                            c.first + c.count - 1};
                for (unsigned row : probes) {
                    const HeadChunk again = head_chunk(row, total, width);
                    CHECK(again.first == c.first && again.count == c.count,
                          "row does not map to its partition chunk");
                }
                covered += c.count;
                if (++chunks > total) {
                    fail(__FILE__, __LINE__, "partition did not terminate");
                    break;
                }
            }
            CHECK(covered == total, "partition missing rows");
            CHECK(head_chunk(0, 0, width).count == 0, "total 0 must yield empty");
            CHECK(head_chunk(total, total, width).count == 0, "row==total must fail");
            if (total <= kMaxRows) {
                CHECK(head_chunk(kMaxRows, total, width).count == 0, "row out of range");
            }
        }
    }
    CHECK(head_chunk(0, kMaxRows + 1, 1).count == 0, "total > kMaxRows must fail");
}

template <class Projection>
void check_row_load(Projection &p, Engine &e, const HeadRows &head, unsigned row,
                    uint32_t width, bool check_mem, std::array<uint64_t, 4096> &ver) {
    const uint64_t before = probe::linear_calls;
    const float *logits = nullptr;
    const auto st = p.load(row, logits);
    if (st != HM_ENGINE_OK) {
        fail(__FILE__, __LINE__, "load failed on valid row");
        return;
    }
    CHECK(logits != nullptr, "successful load returned null");
    CHECK(p.current.first <= row && row - p.current.first < p.current.count,
          "current chunk does not contain row");
    const HeadChunk expect = head_chunk(row, head.size, e.w.head_rows);
    CHECK(p.current.first == expect.first && p.current.count == expect.count,
          "current chunk differs from head_chunk");
    CHECK(p.current.first + p.current.count <= head.size, "chunk past head end");
    CHECK(size_t(p.current.count) * width * sizeof(float) <= kIndexLogitsBytes,
          "chunk exceeds buffer");
    if (probe::linear_calls != before) {
        CHECK(probe::linear_calls == before + 1, "more than one projection per load");
        ver[p.current.first] = probe::linear_calls;
    }
    CHECK(ver[p.current.first] != 0, "successful load without a projection");
    const size_t off_rows = row - p.current.first;
    const uintptr_t base = reinterpret_cast<uintptr_t>(e.index_logits);
    const uintptr_t lp = reinterpret_cast<uintptr_t>(logits);
    CHECK(lp >= base, "logits pointer before buffer");
    const size_t off_words = (lp - base) / sizeof(float);
    CHECK((lp - base) % sizeof(float) == 0, "misaligned logits pointer");
    CHECK(off_words == off_rows * size_t(width), "logits pointer offset mismatch");
    CHECK(off_words + width <= probe::index_words, "logits row past buffer end");
    if (check_mem) {
        CHECK(load_tag(logits) ==
                  expected_tag(probe::tag_seed, ver[p.current.first], uint32_t(off_rows)),
              "logits memory does not belong to this row/chunk");
    }
}

template <class Projection>
void test_load_invariants() {
    const unsigned totals[] = {1, 2, 15, 16, 17, 18, 127, 128, 129, 255, 256,
                               257, 258, 511, 512, 513, 576, 1024};
    const uint32_t widths[] = {1, 2, 7, 128, 256, 257, 1024, 43072, 43104, 129280};
    uint32_t seed = 1;
    for (bool noncontig : {false, true}) {
        for (unsigned total : totals) {
            for (uint32_t width : widths) {
                HeadRows head;
                build_head(head, total, noncontig);
                reset_env(width);
                probe::tag_seed = seed++ & 0xfffu;
                Projection p{*g_engine, head};
                std::array<uint64_t, 4096> ver{};
                const bool check_mem = width <= 1024;
                for (unsigned row = 0; row < total; ++row)
                    check_row_load(p, *g_engine, head, row, width, check_mem, ver);
                for (unsigned i = 0; i < total; ++i) {
                    const unsigned row = total - 1 - i;
                    check_row_load(p, *g_engine, head, row, width, check_mem, ver);
                }
                for (unsigned i = 0; i < total; ++i) {
                    const unsigned row = (i & 1u) ? (total - 1 - i / 2) : (i / 2);
                    check_row_load(p, *g_engine, head, row, width, check_mem, ver);
                }
                for (unsigned i = 0; i < std::min<unsigned>(total, 64); ++i) {
                    const unsigned row = (i * 37u + 11u) % total;
                    check_row_load(p, *g_engine, head, row, width, check_mem, ver);
                }
                for (unsigned row : {total - 1u, 0u, total / 2u, total - 1u}) {
                    CHECK(row < total, "test row setup error");
                    check_row_load(p, *g_engine, head, row, width, check_mem, ver);
                }
                CHECK(probe::gather_bad == 0, "gather pointer/row metadata invalid");
                CHECK(probe::argmax_null == 0 && probe::argmax_oob == 0,
                      "unexpected argmax state in load test");
            }
        }
    }
}

template <class Projection>
void test_rows_out_of_range() {
    HeadRows head;
    build_head(head, 33, false);
    reset_env(4);
    Projection p{*g_engine, head};
    const float *logits = reinterpret_cast<const float *>(uintptr_t(0x1234));
    const auto bad_hi = p.load(33, logits);
    CHECK(bad_hi == HM_ENGINE_E_CAPACITY, "row==size must return capacity error");
    CHECK(probe::linear_calls == 0, "out-of-range row must not project");
    const auto bad_after = p.load(32, logits);
    CHECK(bad_after == HM_ENGINE_OK, "valid row after failed out-of-range load");
    const float *logits2 = reinterpret_cast<const float *>(uintptr_t(0x1234));
    const auto bad_hi2 = p.load(100, logits2);
    CHECK(bad_hi2 == HM_ENGINE_E_CAPACITY, "past-end row must return capacity error");
    CHECK(probe::argmax_null == 0 && probe::argmax_oob == 0, "bad pointer recorded");
    // Zero width / zero rows must fail before pointer assignment.
    reset_env(0);
    HeadRows head0;
    build_head(head0, 5, false);
    Projection p0{*g_engine, head0};
    const float *lp0 = nullptr;
    CHECK(p0.load(0, lp0) == HM_ENGINE_E_CAPACITY, "width 0 must fail");
    CHECK(probe::linear_calls == 0, "width 0 must not project");
}

template <class Projection>
void test_prepare_and_sample() {
    const unsigned totals[] = {1, 2, 16, 17, 256, 257, 513, 576};
    const uint32_t widths[] = {1, 4, 256, 257, 43104};
    for (bool noncontig : {false, true}) {
        for (unsigned total : totals) {
            for (uint32_t width : widths) {
                HeadRows head;
                build_head(head, total, noncontig);
                reset_env(width);
                probe::tag_seed = 77;
                Projection p{*g_engine, head};
                std::vector<uint32_t> picks(total, UINT32_MAX);
                const auto st = p.prepare(picks.data(), true);
                CHECK(st == HM_ENGINE_OK, "prepare failed");
                // Count chunks and expected gathers.
                unsigned chunks = 0, gathers = 0, covered = 0;
                while (covered < total) {
                    const HeadChunk c = head_chunk(covered, total, width);
                    const auto *src = head.source + c.first;
                    if (src[c.count - 1] - src[0] + 1 != c.count) ++gathers;
                    covered += c.count;
                    ++chunks;
                }
                CHECK(probe::argmax_calls == chunks, "prepare argmax chunk count");
                CHECK(probe::argmax_rows_sum == total, "prepare argmax row count");
                CHECK(probe::argmax_null == 0 && probe::argmax_oob == 0,
                      "prepare passed null/oob logits");
                CHECK(probe::gather_calls == gathers, "prepare gather chunk count");
                CHECK(probe::gather_bad == 0, "prepare gather bad pointer");
                if (gathers) {
                    const HeadChunk last = head_chunk(total - 1, total, width);
                    CHECK(probe::gather_last_offset == last.first, "last gather offset");
                }
                for (uint32_t v : picks) CHECK(v == 0, "pick not written");
                if (noncontig) {
                    for (unsigned i = 0; i < total; ++i)
                        CHECK(g_group[i] == head.source[i], "group_start_dev copy");
                }
            }
        }
    }
    // prepare error propagation: fail second chunk projection.
    {
        HeadRows head;
        build_head(head, 600, false);
        reset_env(7);
        Projection p{*g_engine, head};
        std::vector<uint32_t> picks(600, 0);
        probe::fail_attempt = 1;
        const auto st = p.prepare(picks.data(), true);
        CHECK(st == HM_ENGINE_E_HIP, "prepare must propagate projection error");
        CHECK(probe::argmax_calls == 1, "prepare must stop before using failed logits");
        CHECK(probe::argmax_null == 0 && probe::argmax_oob == 0, "prepare used bad logits");
    }
    // sample error propagation and success.
    {
        HeadRows head;
        build_head(head, 32, false);
        reset_env(8);
        Projection p{*g_engine, head};
        uint32_t tok = 0xffffffffu;
        probe::linear_mode = 1;
        CHECK(p.sample(0, *g_seq, 0, &tok) == HM_ENGINE_E_HIP, "sample error propagation");
        CHECK(probe::sample_calls == 0, "sample_row called after load failure");
        probe::linear_mode = 0;
        reset_env(8);
        HeadProjection p2{*g_engine, head};
        tok = 0xffffffffu;
        CHECK(p2.sample(5, *g_seq, 0, &tok) == HM_ENGINE_OK, "sample success");
        CHECK(probe::sample_calls == 1 && probe::sample_null == 0 &&
                  probe::sample_oob == 0,
              "sample pointer validation");
        CHECK(tok == 0, "sample token not written");
    }
}

template <class Projection>
hm_engine_status_t run_site3(Projection &projection, Engine &e, unsigned first, unsigned want,
                             uint64_t &loaded_rows, bool &zero_g, uint64_t &rounds) {
    uint32_t r0 = 0;
    bool stop = false;
    while (r0 < want && !stop) {
#if HAS_INIT
        const float *logits = nullptr;
#else
        const float *logits;
#endif
        auto st = projection.load(first + r0, logits);
        if (st != HM_ENGINE_OK) return st;
        const uint32_t avail = projection.current.count -
            ((first + r0) - projection.current.first);
        const uint32_t g = std::min<uint32_t>({want - r0, avail, kMaxBatchLogitsRows});
        if (g == 0) zero_g = true;
        if (logits) {
            const uintptr_t base = reinterpret_cast<uintptr_t>(e.index_logits);
            const uintptr_t lp = reinterpret_cast<uintptr_t>(logits);
            const size_t off_rows = (unsigned(first + r0) - projection.current.first);
            CHECK(lp >= base, "site3 logits before base");
            CHECK((lp - base) % sizeof(float) == 0, "site3 misaligned logits");
            CHECK((lp - base) / sizeof(float) == off_rows * size_t(e.w.head_rows),
                  "site3 logits offset mismatch");
        }
        st = gather_full_logits_batch(e, logits, g, e.w.head_rows, e.w.head_off, nullptr);
        if (st != HM_ENGINE_OK) return st;
        loaded_rows += g;
        ++rounds;
        r0 += g;
    }
    return HM_ENGINE_OK;
}

template <class Projection>
void test_site3() {
    const unsigned totals[] = {1, 20, 21, 60, 255, 256, 257, 300, 513, 576};
    const uint32_t widths[] = {1, 4, 7, 256, 43104};
    for (unsigned total : totals) {
        for (uint32_t width : widths) {
            HeadRows head;
            build_head(head, total, false);
            reset_env(width);
            probe::tag_seed = 9;
            Projection p{*g_engine, head};
            uint64_t loaded = 0, rounds = 0;
            bool zero_g = false;
            const auto st = run_site3(p, *g_engine, 0, total, loaded, zero_g, rounds);
            CHECK(st == HM_ENGINE_OK, "site3 loop failed");
            CHECK(!zero_g, "site3 g became zero");
            CHECK(loaded == total, "site3 did not cover all rows");
            CHECK(probe::batch_calls == rounds, "site3 gather call count");
            CHECK(probe::batch_rows_sum == total, "site3 gather rows sum");
            CHECK(probe::batch_null == 0 && probe::batch_oob == 0,
                  "site3 gather received null/oob logits");
            CHECK(probe::batch_last_rows > 0 &&
                      probe::batch_last_rows <= kMaxBatchLogitsRows,
                  "site3 batch row cap");
        }
    }
    // Site-3 error injection: second chunk projection failure must abort
    // before gather is touched for that chunk.
    {
        HeadRows head;
        build_head(head, 300, false);
        reset_env(7);
        HeadProjection p{*g_engine, head};
        probe::fail_attempt = 1;
        uint64_t loaded = 0, rounds = 0;
        bool zero_g = false;
        const auto st = run_site3(p, *g_engine, 0, 300, loaded, zero_g, rounds);
        CHECK(st == HM_ENGINE_E_HIP, "site3 must propagate projection failure");
        CHECK(probe::batch_null == 0 && probe::batch_oob == 0,
              "site3 used failed logits");
        CHECK(probe::batch_rows_sum == loaded, "site3 partial row accounting");
        CHECK(loaded < 300, "site3 failure did not stop early");
    }
}

template <class Projection>
void test_error_atomicity() {
    HeadRows head;
    build_head(head, 300, false);
    reset_env(4);
    probe::tag_seed = 33;
    Projection p{*g_engine, head};
    const float *lp = nullptr;
    // First chunk projects OK.
    CHECK(p.load(0, lp) == HM_ENGINE_OK, "atomicity chunk0");
    const uint64_t chunk0_call = probe::linear_calls;
    const uint32_t chunk0_tag = load_tag(g_logits);
    // Second chunk projection fails after current metadata was updated.
    probe::fail_attempt = int64_t(chunk0_call);
    const float *lp_b = nullptr;
    const auto st = p.load(150, lp_b);
    CHECK(st == HM_ENGINE_E_HIP, "injected projection failure");
    CHECK(p.current.first == 150, "current observed malformed after failure");
    // Retry same row with projection healthy: load must not succeed on the
    // stale chunk0 payload. Current code returns OK without projecting.
    const uint64_t calls_before_retry = probe::linear_calls;
    const auto retry_st = p.load(150, lp_b);
    const uint64_t calls_after_retry = probe::linear_calls;
    const bool stale_ok = (retry_st == HM_ENGINE_OK &&
                           calls_after_retry == calls_before_retry &&
                           lp_b != nullptr && load_tag(lp_b) == chunk0_tag);
    if (stale_ok) {
        std::printf("STALE_AFTER_FAILURE: row=150 chunk_first=%u count=%u "
                    "retry_status=OK linear_calls=%llu tag=0x%08x chunk0_tag=0x%08x\n",
                    p.current.first, p.current.count,
                    static_cast<unsigned long long>(calls_after_retry),
                    load_tag(lp_b), chunk0_tag);
        // Preserve as a negative finding, not a harness failure.
    } else {
        fail(__FILE__, __LINE__, "expected stale-success counterexample not reproduced");
    }
    // Poisoned-buffer variant: first ever load fails, second load succeeds
    // without projecting and exposes the poisoned memory.
    HeadRows head2;
    build_head(head2, 32, false);
    reset_env(8);
    probe::tag_seed = 34;
    Projection p2{*g_engine, head2};
    const uint32_t poison = 0xDEADBEEFu;
    std::memcpy(g_logits, &poison, sizeof(poison));
    probe::linear_mode = 1;
    const float *lp_p = nullptr;
    CHECK(p2.load(0, lp_p) == HM_ENGINE_E_HIP, "poison first load failure");
    probe::linear_mode = 0;
    const float *lp_p2 = nullptr;
    const auto retry_p = p2.load(0, lp_p2);
    const bool poison_ok = (retry_p == HM_ENGINE_OK && lp_p2 == g_logits &&
                            probe::linear_calls == 0 && load_tag(lp_p2) == poison);
    if (poison_ok) {
        std::printf("STALE_POISON_AFTER_FAILURE: row=0 status=OK linear_calls=0 "
                    "tag=0x%08x\n", load_tag(lp_p2));
    } else {
        fail(__FILE__, __LINE__, "expected poisoned stale-success counterexample");
    }
}

template <class Projection>
void test_mutant_prepare() {
    HeadRows head;
    build_head(head, 4, false);
    reset_env(4);
    probe::tag_seed = 41;
    Projection p{*g_engine, head};
    probe::inject_early_ok = true;
    std::vector<uint32_t> picks(4, UINT32_MAX);
    const auto pst = p.prepare(picks.data(), true);
    std::printf("MUTANT prepare status=%d argmax_null=%llu argmax_calls=%llu\n", int(pst),
                static_cast<unsigned long long>(probe::argmax_null),
                static_cast<unsigned long long>(probe::argmax_calls));
}

template <class Projection>
void test_mutant_early_ok() {
    HeadRows head;
    build_head(head, 4, false);
    reset_env(4);
    HeadProjection ps{*g_engine, head};
    probe::inject_early_ok = true;
    uint32_t tok = 0;
    const auto sst = ps.sample(0, *g_seq, 0, &tok);
    std::printf("MUTANT sample status=%d sample_null=%llu\n", int(sst),
                static_cast<unsigned long long>(probe::sample_null));
    reset_env(4);
    HeadProjection p3{*g_engine, head};
    probe::inject_early_ok = true;
    uint64_t loaded = 0, rounds = 0;
    bool zero_g = false;
    const auto bst = run_site3(p3, *g_engine, 0, 4, loaded, zero_g, rounds);
    std::printf("MUTANT site3 status=%d batch_null=%llu batch_calls=%llu\n", int(bst),
                static_cast<unsigned long long>(probe::batch_null),
                static_cast<unsigned long long>(probe::batch_calls));
}

} // namespace

int main(int argc, char **argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    g_logits = static_cast<float *>(std::malloc(kIndexLogitsBytes));
    if (!g_logits) {
        std::fprintf(stderr, "malloc logits failed\n");
        return 2;
    }
    g_xnorm.assign(size_t(2050) * kHidden, 0);
    g_arg_host.assign(size_t(kMaxRows) * 2u, 0);
    g_tmp_u32.assign(65536u, 0);
    g_group.assign(kMaxRows, 0);
    g_tmp_bf16.assign(size_t(256) * kHidden, 0);
    g_engine = new Engine();
    g_seq = new SeqState();
    g_seq->seq_id = 7;
    g_seq->sp.temperature = 0.0f;

    if (mode == "partition") test_partition();
    else if (mode == "load") test_load_invariants<HeadProjection>();
    else if (mode == "range") test_rows_out_of_range<HeadProjection>();
    else if (mode == "prepare") test_prepare_and_sample<HeadProjection>();
    else if (mode == "site3") test_site3<HeadProjection>();
    else if (mode == "atomicity") test_error_atomicity<HeadProjection>();
    else if (mode == "mutant") test_mutant_early_ok<HeadProjection>();
    else if (mode == "mutant_prepare") test_mutant_prepare<HeadProjection>();
    else {
        test_partition();
        test_load_invariants<HeadProjection>();
        test_rows_out_of_range<HeadProjection>();
        test_prepare_and_sample<HeadProjection>();
        test_site3<HeadProjection>();
        test_error_atomicity<HeadProjection>();
        test_mutant_early_ok<HeadProjection>();
    }
    std::printf("RESULT mode=%s failures=%llu\n", mode.c_str(),
                static_cast<unsigned long long>(g_failures));
    return g_failures ? 1 : 0;
}
