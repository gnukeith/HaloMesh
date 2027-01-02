// Host unit tests for w13_bm64_v2_host.hpp: MemPlan pre-check, scoped
// MemTracker/DevBuf leak teardown, strict CLI parser, sticky-error retention,
// chronological AB/BA timing loop and raw-sample preservation.
#include "w13_bm64_v2_host.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;
size_t g_alloc_calls = 0;
size_t g_free_calls = 0;

#define CHECK(cond)                                                                        \
    do {                                                                                   \
        ++g_checks;                                                                        \
        if (!(cond)) {                                                                     \
            ++g_failures;                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
        }                                                                                  \
    } while (0)

#define CHECK_MSG(cond, msg)                                                               \
    do {                                                                                   \
        ++g_checks;                                                                        \
        if (!(cond)) {                                                                     \
            ++g_failures;                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__, #cond, msg); \
        }                                                                                  \
    } while (0)

using namespace w13host;

void test_mem_plan() {
    const MemPlan def = compute_mem_plan(20, 64);
    CHECK(def.persistent == 147037192u); // arena+table+flush+sink+d_err+count
    CHECK(def.max_shape == 87499872u);   // M=4096 upper bound, not the sum
    CHECK(def.total == 234537064u);      // 223.672 MiB
    CHECK(def.total < kMemLimitBytes);   // < 251,658,240 B
    CHECK(mem_plan_fits(def));
    CHECK(kMemLimitBytes == 251658240u);

    // The old sum-over-shapes plan must be rejected at defaults.
    const size_t old_persistent = size_t(20) * kExpertStride + (size_t(64) << 20) + 4096;
    size_t naive = old_persistent;
    for (unsigned m : kShapeList) {
        size_t shape = size_t(m) * kK * 2 + size_t(2) * m * kBlocks * 4;
        shape += size_t(6) * m * kH * 2;
        shape += size_t(6) * m * (kH / 32) * 4;
        shape += size_t(2) * 6 * m * 4;
        shape += size_t(kE + (6 * m + 63) / 64 + 8) * kExpertTileBytes;
        naive += shape;
    }
    CHECK(naive == 300115616u);
    CHECK(naive >= kMemLimitBytes);
    CHECK(def.total == def.persistent + def.max_shape);

    // Strict cap: plan >= 240 MiB rejected, plan == limit rejected.
    CHECK(!mem_plan_fits(MemPlan{0, 0, kMemLimitBytes}));
    CHECK(!mem_plan_fits(MemPlan{0, 0, kMemLimitBytes + 1}));
    CHECK(mem_plan_fits(MemPlan{0, 0, kMemLimitBytes - 1}));

    // 128 MiB flush at defaults blows the cap; 24 experts at 64 MiB flush fits
    // while 25 does not.
    CHECK(compute_mem_plan(20, 128).total == 301645928u);
    CHECK(!mem_plan_fits(compute_mem_plan(20, 128)));
    CHECK(compute_mem_plan(24, 64).total == 250511464u);
    CHECK(mem_plan_fits(compute_mem_plan(24, 64)));
    CHECK(compute_mem_plan(25, 64).total == 254505064u);
    CHECK(!mem_plan_fits(compute_mem_plan(25, 64)));
}

void test_scoped_leak_check() {
    const size_t arena_bytes = size_t(20) * kExpertStride;
    const size_t table_bytes = size_t(kE) * kExpertRecordBytes;
    const size_t flush_bytes = size_t(64) << 20;
    const size_t persistent_live =
        arena_bytes + table_bytes + flush_bytes + kFlushSinkBytes + sizeof(u32);
    CHECK(persistent_live == 147037188u);

    g_alloc_calls = g_free_calls = 0;
    MemTracker tr;
    {
        DevBuf<u8> arena(tr, arena_bytes, "arena");
        DevBuf<u8> table(tr, table_bytes, "table");
        DevBuf<u8> flush(tr, flush_bytes, "flush");
        DevBuf<u8> sink(tr, kFlushSinkBytes, "sink");
        DevBuf<u32> d_err(tr, 1, "d_err");
        CHECK(tr.current == persistent_live);
        CHECK(!tr.clean());
        {
            // Worst-case single shape (M=4096, 776-tile bound) + count word.
            DevBuf<u8> out(tr, size_t(4096) * kK * 2 + size_t(2) * 4096 * kBlocks * 4, "out");
            DevBuf<u8> mid(tr, size_t(6) * 4096 * kH * 2, "mid");
            DevBuf<u8> msc(tr, size_t(6) * 4096 * (kH / 32) * 4, "mid_scale");
            DevBuf<u8> jobs(tr, size_t(2) * 6 * 4096 * 4, "jobs_routes");
            DevBuf<u8> tiles(tr, size_t(kE + (6 * 4096 + 63) / 64 + 8) * kExpertTileBytes,
                             "tiles");
            DevBuf<u32> count(tr, 1, "count");
            CHECK(tr.current == 234537064u); // matches plan.total
            CHECK(tr.peak == 234537064u);
            CHECK(tr.current < kMemLimitBytes);
        }
        CHECK(tr.current == persistent_live); // shape scope released
        CHECK(tr.clean() == false);
    }
    CHECK(tr.clean()); // all 5 persistent owners released -> leak check passes
    CHECK(tr.current == 0);
    CHECK(tr.peak == 234537064u);
    CHECK(g_alloc_calls == 11); // 5 persistent owners + 6 shape buffers
    CHECK(g_free_calls == 11);

    // A genuinely unfreed allocation must make the leak check fail.
    MemTracker leak;
    void *raw = nullptr;
    {
        DevBuf<u8> arena(leak, arena_bytes, "arena");
        raw = leak.alloc(64, "unfreed");
    }
    CHECK(!leak.clean());
    CHECK(leak.current == 64);
    leak.release(raw, 64);
    CHECK(leak.clean());

    // Per-allocation cap boundary: current + need >= limit is rejected.
    MemTracker cap;
    cap.current = kMemLimitBytes - 10;
    CHECK(cap.would_exceed(10));
    CHECK(cap.would_exceed(11));
    CHECK(!cap.would_exceed(9));
}

void test_cli_parser() {
    CHECK(std::strstr(bench_usage(), "--arena-experts") != nullptr);
    CHECK(std::strstr(bench_usage(), "--reps") != nullptr);
    CHECK(std::strstr(bench_usage(), "--warmup") != nullptr);
    CHECK(std::strstr(bench_usage(), "--flush-mb") != nullptr);

    u32 v = 123;
    CHECK(parse_u32_strict("0", v) && v == 0);
    CHECK(parse_u32_strict("10", v) && v == 10);
    CHECK(parse_u32_strict("4294967295", v) && v == 4294967295u);
    CHECK(!parse_u32_strict("4294967296", v));
    CHECK(!parse_u32_strict("18446744073709551615", v));
    CHECK(!parse_u32_strict("99999999999999999999", v));
    CHECK(!parse_u32_strict("10x", v));
    CHECK(!parse_u32_strict("junk", v));
    CHECK(!parse_u32_strict("-1", v));
    CHECK(!parse_u32_strict("+1", v));
    CHECK(!parse_u32_strict(" 10", v));
    CHECK(!parse_u32_strict("10 ", v));
    CHECK(!parse_u32_strict("", v));
    CHECK(!parse_u32_strict(nullptr, v));

    auto parse = [](std::vector<const char *> args, BenchOptions &opt, std::string &err) {
        std::vector<char *> argv;
        argv.reserve(args.size());
        for (const char *a : args) argv.push_back(const_cast<char *>(a));
        return parse_bench_options(int(argv.size()), argv.data(), opt, err);
    };
    BenchOptions opt;
    std::string err;
    CHECK(parse({"prog"}, opt, err));
    CHECK(opt.reps == 10 && opt.warmup == 2 && opt.flush_mb == 64 && opt.arena_experts == 20);

    CHECK(parse({"prog", "--reps", "5", "--warmup", "0", "--flush-mb", "128",
                 "--arena-experts", "64"},
                opt, err));
    CHECK(opt.reps == 5 && opt.warmup == 0 && opt.flush_mb == 128 && opt.arena_experts == 64);

    CHECK(parse({"prog", "--reps", "1000", "--warmup", "100", "--flush-mb", "1",
                 "--arena-experts", "1"},
                opt, err));
    CHECK(opt.reps == 1000 && opt.warmup == 100 && opt.flush_mb == 1 && opt.arena_experts == 1);

    const std::vector<std::vector<const char *>> bad = {
        {"prog", "--reps", "10x"},
        {"prog", "--reps", "junk"},
        {"prog", "--warmup", "junk"},
        {"prog", "--reps", "-1"},
        {"prog", "--reps", "+1"},
        {"prog", "--reps", "0"},
        {"prog", "--reps", "1001"},
        {"prog", "--reps", "4294967296"},
        {"prog", "--reps", "99999999999999999999"},
        {"prog", "--reps", " 10"},
        {"prog", "--reps", "10 "},
        {"prog", "--reps", ""},
        {"prog", "--reps"},
        {"prog", "--bogus", "1"},
        {"prog", "--warmup", "-1"},
        {"prog", "--warmup", "101"},
        {"prog", "--flush-mb", "0"},
        {"prog", "--flush-mb", "129"},
        {"prog", "--arena-experts", "0"},
        {"prog", "--arena-experts", "65"},
        {"prog", "--arena-experts", "10x"},
    };
    for (const auto &args : bad) {
        BenchOptions bad_opt;
        std::string bad_err;
        CHECK_MSG(!parse(args, bad_opt, bad_err), args.back());
        CHECK(!bad_err.empty());
    }
}

void test_sticky_error_and_timing() {
    StickyError latch;
    CHECK(!latch.failed());
    latch.reject(3);
    CHECK(latch.failed() && latch.code() == 3);
    latch.reject(7); // atomicCAS(err, 0, code): first error wins
    CHECK(latch.code() == 3);
    latch.clear();
    CHECK(!latch.failed() && latch.code() == 0);

    // Hoisted clear: an error in warmup survives every later clean rep.
    StickyError shape_err;
    shape_err.clear();
    unsigned call = 0;
    std::vector<float> sa, sb;
    run_timing_loop(1, 2,
                    [&](bool phased) {
                        const unsigned idx = call++;
                        if (idx == 0) shape_err.reject(3); // warmup Arm A
                        return float(idx) + (phased ? 100.f : 0.f);
                    },
                    sa, sb);
    CHECK(call == 2 * (1 + 2));
    CHECK(shape_err.failed() && shape_err.code() == 3);
    // Warmup A,B then r0 A,B then r1 B,A.
    CHECK(sa.size() == 2 && sb.size() == 2);
    CHECK(sa[0] == 2.f && sa[1] == 5.f);
    CHECK(sb[0] == 103.f && sb[1] == 104.f);

    // Error in rep 0 Arm B also survives rep 0 Arm A and rep 1 B/A.
    StickyError mid_err;
    mid_err.clear();
    call = 0;
    run_timing_loop(0, 3,
                    [&](bool phased) {
                        const unsigned idx = call++;
                        if (idx == 1 && phased) mid_err.reject(3);
                        return float(idx);
                    },
                    sa, sb);
    CHECK(mid_err.code() == 3);
    CHECK(call == 6);

    // Regression model of the old bug: clearing per launch erases the error.
    StickyError buggy;
    buggy.clear();
    for (int launch = 0; launch < 4; ++launch) {
        buggy.clear();
        if (launch == 0) buggy.reject(3);
    }
    CHECK(!buggy.failed());
    CHECK(buggy.code() == 0);

    // summarize() keeps chronological raw samples for pairing while sorting
    // only a copy for median/min/max.
    const std::vector<float> raw = {3.f, 1.f, 2.f};
    const TimingStats odd = summarize(raw);
    CHECK(odd.samples == raw);
    CHECK(odd.median_ms == 2.f && odd.min_ms == 1.f && odd.max_ms == 3.f);
    const std::vector<float> raw_even = {4.f, 1.f, 3.f, 2.f};
    const TimingStats even = summarize(raw_even);
    CHECK(even.samples == raw_even);
    CHECK(even.median_ms == 2.5f && even.min_ms == 1.f && even.max_ms == 4.f);
    CHECK(raw == std::vector<float>({3.f, 1.f, 2.f})); // input untouched
}

} // namespace

namespace w13host {
void *host_dev_alloc(size_t bytes) {
    ++g_alloc_calls;
    return std::malloc(bytes);
}
int host_dev_free(void *p) {
    ++g_free_calls;
    std::free(p);
    return 0;
}
[[noreturn]] void host_fail(const char *msg) {
    std::fprintf(stderr, "host_fail: %s\n", msg);
    std::abort();
}
} // namespace w13host

int main() {
    struct Test {
        const char *name;
        void (*fn)();
    };
    const Test tests[] = {
        {"mem_plan", test_mem_plan},
        {"scoped_leak_check", test_scoped_leak_check},
        {"cli_parser", test_cli_parser},
        {"sticky_error_and_timing", test_sticky_error_and_timing},
    };
    for (const auto &t : tests) {
        int before = g_failures;
        t.fn();
        std::printf("%-28s %s (%d checks so far)\n", t.name,
                    g_failures == before ? "PASS" : "FAIL", g_checks);
    }
    std::printf("TOTAL: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
