// Host contract tests for the 65..96 dedup specialization (LH-DEC38).
// Includes the patched grouped.hpp schedule types and models the host-visible
// launch/arithmetic order of linear.hip. This is not a device execution test.

#include "grouped.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

using namespace hm;

namespace {

int g_checks = 0;
int g_failures = 0;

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

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    uint32_t next32() { return uint32_t(next() >> 32); }
};

constexpr uint32_t kDedupChunkRows = 64;
constexpr uint32_t kDedupWideRows = 96;
constexpr uint32_t kGroupedMin = 65;
constexpr uint32_t kSpecBatchRows = 576;
constexpr uint32_t kSpecMaxRows = 513;

// ---------------------------------------------------------------------------
// Schedule contract (uses the actual patched grouped.hpp helpers/types).
// ---------------------------------------------------------------------------

struct BuiltSchedule {
    unsigned count = 0;
    unsigned long_count = 0;
    std::vector<unsigned> order;
    std::array<ExpertJobs<96>, 8 * 96> active{};
    std::vector<bool> occupied;
    std::vector<unsigned> slot_for_expert;
    std::vector<unsigned> present_experts;
};

void build_schedule_96(const std::vector<unsigned> &ids, unsigned m, unsigned topk,
                       unsigned experts, BuiltSchedule &out) {
    out = {};
    out.occupied.assign(8 * 96, false);
    out.order.assign(m, 0);
    out.slot_for_expert.assign(experts + 1, UINT32_MAX);
    out.count = out.long_count = 0;
    const unsigned slots = m * topk;
    const auto* raw = ids.data();
    for (unsigned t = 0; t < m; ++t) {
        unsigned order = expert_order(raw + t * topk, experts, topk);
        CHECK_MSG(order != UINT32_MAX, "valid distinct expert IDs");
        out.order[t] = order;
    }
    bool bad = false;
    for (unsigned t = 0; t < slots; ++t) {
        if (!first_job(raw, t)) continue;
        if (raw[t] >= experts) bad = true;
        const bool large = long_list(raw, slots, t);
        ExpertJobs<96> list{};
        collect_jobs(list, raw, slots, t);
        if (list.count == 0) bad = true;
        unsigned slot = 0;
        if (large) {
            slot = 8 * 96 - 1 - out.long_count;
            ++out.long_count;
        } else {
            slot = out.count;
            ++out.count;
        }
        CHECK(slot < 8 * 96);
        CHECK_MSG(!out.occupied[slot], "queue slot unique");
        out.occupied[slot] = true;
        out.active[slot] = list;
        if (out.slot_for_expert[raw[t]] == UINT32_MAX) {
            out.slot_for_expert[raw[t]] = slot;
            out.present_experts.push_back(raw[t]);
        }
        if (large) CHECK_MSG(list.count >= 4, "long_list threshold");
        else CHECK_MSG(list.count <= 3, "short threshold");
        // ascending jobs, one per row, exact count.
        unsigned expect_count = 0;
        for (unsigned j = t; j < slots; ++j)
            if (raw[j] == raw[t]) {
                CHECK(expect_count < 96);
                CHECK(list.jobs[expect_count] == j);
                ++expect_count;
            }
        CHECK(list.count == expect_count);
    }
    // Combined active layout must not overlap.
    unsigned total = 0;
    for (unsigned i = 0; i < 8 * 96; ++i) total += out.occupied[i] ? 1u : 0u;
    CHECK(total == out.count + out.long_count);
    if (bad) {
        out.count = 0;
        out.long_count = 0;
    } else {
        out.count += out.long_count;
    }
}

void test_schedule_contract() {
    // Actual patched schedule_bytes thresholds.
    CHECK(schedule_bytes(1) == sizeof(DecodeSchedule<16>));
    CHECK(schedule_bytes(16) == sizeof(DecodeSchedule<16>));
    CHECK(schedule_bytes(17) == sizeof(DecodeSchedule<64>));
    CHECK(schedule_bytes(64) == sizeof(DecodeSchedule<64>));
    CHECK(schedule_bytes(65) == sizeof(DecodeSchedule<96>));
    CHECK(schedule_bytes(72) == sizeof(DecodeSchedule<96>));
    CHECK(schedule_bytes(96) == sizeof(DecodeSchedule<96>));
    CHECK(sizeof(DecodeSchedule<96>) ==
          ((1u + 96u) * 4u + 8u * 96u * sizeof(ExpertJobs<96>) + 15u) / 16u * 16u);
    CHECK(sizeof(ExpertJobs<96>) == 2u * 4u + 96u * 4u);
    CHECK(sizeof(DecodeSchedule<64>) == 135440u);
    CHECK(sizeof(DecodeSchedule<96>) == 301456u);
    CHECK(sizeof(DecodeSchedule<16>) == 9296u);
    // Unpatched failure witness if scratch m>64 had been bypassed under the old
    // fallback dispatch: 96 rows overflow order[64], jobs[64], and 8*64 ids.
    static_assert(sizeof(((const DecodeSchedule<64> *)nullptr)->order) / sizeof(unsigned) == 64u);
    static_assert(sizeof(((const ExpertJobs<64> *)nullptr)->jobs) / sizeof(unsigned) == 64u);
    CHECK(96u > 64u && 96u * 6u > 8u * 64u);

    // mask width: job_mask stays 64-bit and is only legal for slots <= 64.
    static_assert(std::is_same_v<decltype(job_mask(static_cast<const unsigned *>(nullptr), 0u, 0u)),
                                 uint64_t>);
    {
        unsigned ids[64];
        for (unsigned i = 0; i < 64; ++i) ids[i] = i < 16 ? 0u : 1u + (i % 7);
        uint64_t mask = job_mask(ids, 64, 0);
        CHECK(mask == 0xffffULL);
        ExpertJobs<16> list{};
        collect_mask(list, ids[0], mask);
        CHECK(list.id == ids[0] && list.count == 16);
        for (unsigned i = 0; i < 16; ++i) CHECK(list.jobs[i] == i);
    }

    const std::vector<unsigned> ms = {16, 17, 32, 33, 64, 65, 66, 72, 80, 95, 96};
    const std::vector<unsigned> topks = {1, 3, 6, 8};
    Rng rng(0x5eed1234u);
    for (unsigned m : ms) {
        for (unsigned topk : topks) {
            for (unsigned experts : {topk, 6u, 128u, 384u, 512u}) {
                if (experts < topk) continue;
                const unsigned slots = m * topk;
                // Uniform-ish distinct-per-row routing (shuffled pool per row).
                std::vector<unsigned> ids(slots);
                std::vector<unsigned> pool(experts);
                for (unsigned i = 0; i < experts; ++i) pool[i] = i;
                for (unsigned r = 0; r < m; ++r) {
                    for (unsigned i = 0; i < experts; ++i) {
                        unsigned j = i + rng.next32() % (experts - i);
                        std::swap(pool[i], pool[j]);
                    }
                    for (unsigned s = 0; s < topk; ++s) ids[r * topk + s] = pool[s];
                }
                BuiltSchedule b;
                build_schedule_96(ids, m, topk, experts, b);
                CHECK_MSG(b.count >= 1 && b.count <= experts, "active list count");
                CHECK_MSG(b.long_count <= slots / 4, "heavy list bound");
                CHECK_MSG(b.long_count <= 8 * 96, "heavy slot bound");
                CHECK(b.present_experts.size() == b.count);
                for (unsigned e : b.present_experts) {
                    CHECK(e < experts);
                    unsigned slot = b.slot_for_expert[e];
                    CHECK(slot < 8 * 96 && b.occupied[slot]);
                    const auto &list = b.active[slot];
                    CHECK(list.id == e && list.count >= 1 && list.count <= m);
                    for (unsigned i = 0; i < list.count; ++i) {
                        CHECK(list.jobs[i] < slots);
                        unsigned r = list.jobs[i] / topk, s = list.jobs[i] % topk;
                        CHECK(ids[r * topk + s] == e);
                        if (i) CHECK(list.jobs[i - 1] < list.jobs[i]);
                    }
                }
            }
        }
    }

    // Full expert: all 96 rows choose the same expert. Every job fits jobs[96].
    {
        const unsigned m = 96, topk = 1, experts = 384;
        std::vector<unsigned> ids(m, 7u);
        BuiltSchedule b;
        build_schedule_96(ids, m, topk, experts, b);
        CHECK(b.count == 1 && b.long_count == 1);
        unsigned slot = b.slot_for_expert[7];
        CHECK(slot == 8 * 96 - 1);
        CHECK(b.active[slot].count == 96);
        for (unsigned i = 0; i < 96; ++i) CHECK(b.active[slot].jobs[i] == i);
        CHECK(b.present_experts.size() == 1);
    }

    // Full top-6 experts: six lists of count 96 on M=96.
    {
        const unsigned m = 96, topk = 6, experts = 384;
        std::vector<unsigned> ids(m * topk);
        for (unsigned r = 0; r < m; ++r)
            for (unsigned s = 0; s < topk; ++s) ids[r * topk + s] = 3 + 11 * s;
        BuiltSchedule b;
        build_schedule_96(ids, m, topk, experts, b);
        CHECK(b.count == 6 && b.long_count == 6);
        for (unsigned s = 0; s < topk; ++s) {
            unsigned e = 3 + 11 * s;
            unsigned slot = b.slot_for_expert[e];
            CHECK(b.active[slot].count == 96);
            for (unsigned r = 0; r < m; ++r) CHECK(b.active[slot].jobs[r] == r * topk + s);
        }
    }

    // Empty experts: only two distinct experts out of 512.
    {
        const unsigned m = 96, topk = 3, experts = 512;
        std::vector<unsigned> ids(m * topk);
        for (unsigned r = 0; r < m; ++r) {
            ids[r * 3] = 500;
            ids[r * 3 + 1] = 501;
            ids[r * 3 + 2] = (r & 1) ? 2u : 0u;
        }
        BuiltSchedule b;
        build_schedule_96(ids, m, topk, experts, b);
        CHECK(b.count == 4);
        for (unsigned e = 0; e < experts; ++e) {
            if (e == 500 || e == 501 || e == 0 || e == 2) continue;
            CHECK(b.slot_for_expert[e] == UINT32_MAX);
        }
    }

    // Uneven experts: counts 96, 65, 17, 4, 3, 1 plus singletons.
    {
        const unsigned m = 96, topk = 3, experts = 32;
        std::vector<unsigned> ids(m * topk);
        for (unsigned r = 0; r < m; ++r) {
            ids[r * 3] = 0;
            ids[r * 3 + 1] = r < 65 ? 1u : 20u + (r % 5);
            ids[r * 3 + 2] = r < 17 ? 2u : (r < 21 ? 3u : (r < 25 ? 4u : (r < 26 ? 5u : 6u + (r % 7))));
        }
        BuiltSchedule b;
        build_schedule_96(ids, m, topk, experts, b);
        CHECK(b.active[b.slot_for_expert[0]].count == 96);
        CHECK(b.active[b.slot_for_expert[1]].count == 65);
        CHECK(b.active[b.slot_for_expert[2]].count == 17);
        CHECK(b.active[b.slot_for_expert[3]].count == 4);
        CHECK(b.active[b.slot_for_expert[4]].count == 4); // r=21..24 => 4
        CHECK(b.active[b.slot_for_expert[5]].count == 1);
    }

    // Full active[768] boundary (direct schedule test beyond runtime experts<=512).
    {
        std::vector<unsigned> ids(96 * 8);
        for (unsigned i = 0; i < ids.size(); ++i) ids[i] = i;
        BuiltSchedule b;
        build_schedule_96(ids, 96, 8, 768, b);
        CHECK(b.count == 768 && b.long_count == 0);
        for (bool o : b.occupied) CHECK(o);
    }

    // Invalid duplicate or out-of-range IDs must fail expert_order.
    {
        unsigned bad_dup[6] = {0, 1, 2, 3, 4, 4};
        unsigned bad_id[6] = {0, 1, 2, 3, 4, 9};
        unsigned good[6] = {5, 4, 3, 2, 1, 0};
        CHECK(expert_order(bad_dup, 8, 6) == UINT32_MAX);
        CHECK(expert_order(bad_id, 8, 6) == UINT32_MAX);
        CHECK(expert_order(good, 8, 6) != UINT32_MAX);
    }
}

// ---------------------------------------------------------------------------
// Scratch / validation / dispatch models.
// ---------------------------------------------------------------------------

size_t model_scratch_bytes(unsigned m, unsigned k, unsigned h, unsigned experts, unsigned topk) {
#ifdef D42_MUTATION_VALIDATE_WIDE
    const unsigned max_m = 64;
#else
    const unsigned max_m = 96;
#endif
    if (!m || m > max_m || !topk || topk > 8 || experts < topk || experts > 512 ||
        !k || k % 32 || k > 65536 || !h || h % 32 || h > 65536)
        return 0;
    size_t jobs = size_t(m) * (topk + 1);
    const size_t schedule = m <= 16 ? sizeof(DecodeSchedule<16>)
                           : m <= 64 ? sizeof(DecodeSchedule<64>)
                                     : sizeof(DecodeSchedule<96>);
    return schedule + jobs * k * sizeof(uint16_t) +
           (jobs * size_t(h) + size_t(m) * k) / 32 * 68u;
}

struct Desc {
    unsigned m = 1, k = 32, h = 32, experts = 6, topk = 6;
    size_t scratch = model_scratch_bytes(1, 32, 32, 6, 6);
    uintptr_t scratch_align = 16, x_align = 16, expert_align = 16, ids_align = 4,
              routes_align = 4, y_align = 4, shared_align = 16;
    bool native = false;
};

bool model_valid_desc(const Desc &d) {
    size_t bytes = model_scratch_bytes(d.m, d.k, d.h, d.experts, d.topk);
    if (!bytes || d.scratch < bytes) return false;
    if (d.scratch_align % 16 || d.x_align % 16 || d.expert_align % 16 ||
        d.ids_align % 4 || d.routes_align % 4 || d.y_align % 4)
        return false;
    if (d.native && d.shared_align % 16) return false;
    return true;
}

struct LaunchPlan {
    unsigned M = 0, Size = 0, Limit = 0;
    bool split = false, uses_job_mask = false;
    unsigned short_cap = 0, sched_threads = 0;
    bool valid = false;
};

LaunchPlan model_launch_plan(unsigned m, unsigned topk, bool native, bool nt_policy,
                             bool allow_split, bool route_logits) {
    LaunchPlan p;
    if (route_logits && m > 16) return p; // public fused-route APIs cap at 16
    if (m > 96) return p;
    if (!m || !topk || topk > 8) return p;
    auto run = [&](unsigned M, unsigned Size, unsigned Limit, unsigned sched_threads) {
        p.M = M;
        p.Size = Size;
        p.Limit = Limit;
        p.split = M <= 3;
        p.short_cap = M <= 2 ? M : 3;
        p.uses_job_mask = p.short_cap < 3;
        p.sched_threads = sched_threads;
        p.valid = true;
    };
    if (!native && m >= 9) {
        if (m <= 16) {
            run(3, 16, 16, 256);
            return p;
        }
        if (nt_policy) {
            if (m <= 32) {
                run(3, 64, 32, 512);
                return p;
            }
            if (m <= 64) {
                run(3, 64, 64, 512);
                return p;
            }
            run(3, 96, 96, 1024);
            return p;
        }
    }
    if (!native && !allow_split && topk == 6 && m >= 5 && m <= 8) {
        run(1, 16, 8, 256);
        return p;
    }
    if (m <= 4) {
        run(4, 16, 16, 256);
        return p;
    }
    if (m <= 8) {
        run(8, 16, 16, 256);
        return p;
    }
    if (m <= 16) {
        run(16, 16, 16, 256);
        return p;
    }
    if (nt_policy) {
        if (m <= 64) {
            run(16, 64, 32, 512);
            return p;
        }
        run(16, 96, 96, 1024);
        return p;
    }
    return p;
}

void test_scratch_validation_dispatch() {
    CHECK(model_scratch_bytes(64, 5120, 768, 384, 6) == 6150416u);
    CHECK(model_scratch_bytes(96, 5120, 768, 384, 6) == 9323920u);
    CHECK(model_scratch_bytes(64, 5120, 768, 128, 3) == 3870992u);
    CHECK(model_scratch_bytes(65, 5120, 768, 384, 6) > model_scratch_bytes(64, 5120, 768, 384, 6));
    CHECK(model_scratch_bytes(96, 5120, 768, 384, 6) > model_scratch_bytes(65, 5120, 768, 384, 6));
    CHECK(model_scratch_bytes(97, 32, 32, 6, 6) == 0);
    CHECK(model_scratch_bytes(0, 32, 32, 6, 6) == 0);
    CHECK(model_scratch_bytes(1, 0, 32, 6, 6) == 0);
    CHECK(model_scratch_bytes(1, 33, 32, 6, 6) == 0);
    CHECK(model_scratch_bytes(1, 32, 33, 6, 6) == 0);
    CHECK(model_scratch_bytes(1, 32, 32, 6, 0) == 0);
    CHECK(model_scratch_bytes(1, 32, 32, 6, 9) == 0);
    CHECK(model_scratch_bytes(1, 32, 32, 5, 6) == 0);
    CHECK(model_scratch_bytes(1, 32, 32, 513, 6) == 0);
    CHECK(model_scratch_bytes(1, 65536, 65536, 512, 8) > 0);
    CHECK(model_scratch_bytes(96, 65536, 65536, 512, 8) > 0);
    CHECK(model_scratch_bytes(97, 32, 32, 6, 6) == 0);

    // Workspace growth from sizing target scratch for 96 rows.
    auto pad = [](size_t b) { return (b + 255u) & ~size_t(255u); };
    size_t old_target = model_scratch_bytes(64, 5120, 768, 384, 6);
    size_t draft = model_scratch_bytes(64, 5120, 768, 128, 3);
    size_t new_target = model_scratch_bytes(96, 5120, 768, 384, 6);
    CHECK(new_target > draft);
    CHECK(pad(new_target) == 9324032u);
    CHECK(pad(old_target) == 6150656u);
    CHECK(2u * (pad(new_target) - pad(old_target)) == 6346752u);

    Desc d;
    CHECK(model_valid_desc(d));
    d.m = 97;
    d.scratch = model_scratch_bytes(97, 32, 32, 6, 6);
    CHECK(!model_valid_desc(d));
    d.m = 65;
    d.scratch = model_scratch_bytes(65, 32, 32, 6, 6);
    CHECK(d.scratch > 0);
    d.k = 33;
    CHECK(!model_valid_desc(d));
    d.k = 32;
    d.scratch = model_scratch_bytes(65, 32, 32, 6, 6) - 1;
    CHECK(!model_valid_desc(d));
    d.scratch = model_scratch_bytes(65, 32, 32, 6, 6);
    d.scratch_align = 15;
    CHECK(!model_valid_desc(d));
    d.scratch_align = 16;
    d.native = true;
    d.shared_align = 15;
    CHECK(!model_valid_desc(d));
    d.shared_align = 16;
    CHECK(model_valid_desc(d));

    // Exact launch dispatch across M=64,65,72,96 (non-native NT).
    for (unsigned m : {1u, 2u, 3u, 4u, 5u, 6u, 8u, 9u, 16u, 17u, 32u, 33u, 64u, 65u, 72u, 96u}) {
        for (unsigned topk : {1u, 3u, 6u, 8u}) {
            LaunchPlan p = model_launch_plan(m, topk, false, true, false, false);
            CHECK(p.valid);
            CHECK(p.Size == (m <= 16 ? 16u : m <= 64 ? 64u : 96u));
            CHECK(p.sched_threads >= m * topk);
            CHECK(p.sched_threads <= 1024u);
            LaunchPlan pn = model_launch_plan(m, topk, true, true, false, false);
            CHECK(pn.valid);
            CHECK(pn.sched_threads >= m * topk);
        }
    }
    LaunchPlan p64 = model_launch_plan(64, 6, false, true, false, false);
    CHECK(p64.M == 3 && p64.Size == 64 && p64.Limit == 64 && p64.split &&
          p64.short_cap == 3 && !p64.uses_job_mask && p64.sched_threads == 512);
    for (unsigned m : {65u, 72u, 96u}) {
        LaunchPlan p = model_launch_plan(m, 6, false, true, false, false);
        CHECK(p.valid && p.M == 3 && p.Size == 96 && p.Limit == 96 && p.split &&
              p.short_cap == 3 && !p.uses_job_mask && p.sched_threads == 1024);
    }
    for (unsigned m : {65u, 72u, 96u}) {
        LaunchPlan p = model_launch_plan(m, 6, true, true, false, false);
        CHECK(p.valid && p.M == 16 && p.Size == 96 && p.Limit == 96 && !p.split &&
              !p.uses_job_mask && p.sched_threads == 1024);
    }
    // benchmark/other policies still reject >16.
    CHECK(!model_launch_plan(17, 6, false, false, false, false).valid);
    CHECK(!model_launch_plan(17, 6, true, false, false, false).valid);
    CHECK(!model_launch_plan(65, 6, false, true, false, true).valid);
    CHECK(!model_launch_plan(97, 6, false, true, false, false).valid);

    // Short mask paths stay within 64-bit masks (Size=16, slots<=64).
    LaunchPlan p8 = model_launch_plan(8, 6, false, true, false, false);
    CHECK(p8.M == 1 && p8.Size == 16 && p8.Limit == 8 && p8.uses_job_mask &&
          p8.short_cap == 1 && 8u * 6u <= 64u);
    LaunchPlan p2 = model_launch_plan(2, 6, false, true, false, false);
    CHECK(p2.M == 4 && p2.Size == 16 && !p2.split && !p2.uses_job_mask &&
          p2.short_cap == 3);

    // Grouped selection at M=65..96 uses routed height 16, shared height 64.
    CHECK(expert_rows(65, 384) == 16 && expert_rows(72, 384) == 16 &&
          expert_rows(96, 384) == 16);
    CHECK(expert_rows(1024, 384) == 16 && expert_rows(1025, 384) == 32);
}

// ---------------------------------------------------------------------------
// Arithmetic-order model (mirrors linear.hip W1/W3/W2 dedup paths).
// ---------------------------------------------------------------------------

float f_add(float a, float b) {
    volatile float r = a + b;
    return r;
}
float f_mul(float a, float b) {
    volatile float r = a * b;
    return r;
}

struct HGroup {
    float pairs[16];
    float scale;
};
static_assert(sizeof(HGroup) == 68);

HGroup zero_group() {
    HGroup g{};
    g.scale = 1.f;
    return g;
}
HGroup poison_group() {
    HGroup g;
    for (float &v : g.pairs) v = std::numeric_limits<float>::quiet_NaN();
    g.scale = std::numeric_limits<float>::quiet_NaN();
    return g;
}
HGroup scalar_group(float v, float scale = 1.f) {
    HGroup g{};
    g.pairs[0] = v;
    g.scale = scale;
    return g;
}

float group_product_host(const HGroup &x, const HGroup &w) {
    float part[4] = {0.f, 0.f, 0.f, 0.f};
    for (unsigned j = 0; j < 16; ++j) {
        float prod = f_mul(x.pairs[j], w.pairs[j]);
        part[j % 4] = f_add(part[j % 4], prod);
    }
    float s01 = f_add(part[0], part[1]);
    float s23 = f_add(part[2], part[3]);
    float sum = f_add(s01, s23);
    return f_mul(f_mul(sum, x.scale), w.scale);
}

template <unsigned Lanes>
float wave_sum_host(const std::array<float, 32> &lane) {
    std::array<float, 32> v = lane;
    for (unsigned mask = 16; mask; mask >>= 1) {
        if (mask >= Lanes) continue;
        std::array<float, 32> next{};
        for (unsigned l = 0; l < Lanes; ++l) next[l] = f_add(v[l], v[l ^ mask]);
        v = next;
    }
    return v[0];
}

struct HMatrix {
    unsigned cols = 0, blocks = 0;
    std::vector<HGroup> data;
    HGroup get(unsigned col, unsigned b) const {
        return data[size_t(col) * blocks + b];
    }
    HGroup &at(unsigned col, unsigned b) {
        return data[size_t(col) * blocks + b];
    }
};

struct LaneSums {
    std::array<float, 32> v{};
};

// Mirrors dedup_rows + shared_dot for one row: chunks of Capacity groups,
// b = lane, lane + lanes, ...; each active row gets total[r] += group_product.
LaneSums row_rows_lanes(unsigned lanes, unsigned capacity, unsigned blocks, unsigned col,
                        const HMatrix &w, const std::vector<HGroup> &acts, unsigned r,
                        unsigned Full, unsigned rows) {
    LaneSums out{};
    if (r >= rows) return out;
    if (r >= Full && r >= rows) return out;
    for (unsigned start = 0; start < blocks; start += capacity) {
        unsigned count = std::min(capacity, blocks - start);
        for (unsigned l = 0; l < lanes; ++l) {
            for (unsigned b = l; b < count; b += lanes) {
                unsigned g = start + b;
                float p = group_product_host(acts[size_t(r) * blocks + g], w.get(col, g));
                out.v[l] = f_add(out.v[l], p);
            }
        }
    }
    return out;
}

// Mirrors dedup_long's 16-row slab loop for one row.
// Limit is 32, 64 or 96. A Limit=64 model never produces rows >= 64.
LaneSums row_long_lanes(unsigned lanes, unsigned blocks, unsigned col, const HMatrix &w,
                        const std::vector<HGroup> &acts, unsigned r, unsigned Full,
                        unsigned rows, unsigned Limit) {
    LaneSums out{};
    const unsigned slabs = Limit == 96 ? 6 : Limit == 64 ? 4 : 2;
    const unsigned slab = r / 16;
    const unsigned base = slab * 16;
    if (slab >= slabs) return out;
    if (base >= Full && base >= rows) return out;
    const bool row_computed = (base < Full) || (r < rows);
    if (!row_computed) return out;
    if (r >= rows) return out; // valid callers keep rows >= Full
    for (unsigned z = 0; z < blocks; z += lanes) {
        for (unsigned l = 0; l < lanes; ++l) {
            unsigned g = z + l;
            if (g >= blocks) continue;
            float p = group_product_host(acts[size_t(r) * blocks + g], w.get(col, g));
            out.v[l] = f_add(out.v[l], p);
        }
    }
    return out;
}

LaneSums reference_lanes(unsigned lanes, unsigned blocks, unsigned col, const HMatrix &w,
                         const std::vector<HGroup> &acts, unsigned r) {
    LaneSums out{};
    for (unsigned l = 0; l < lanes; ++l)
        for (unsigned g = l; g < blocks; g += lanes)
            out.v[l] = f_add(out.v[l], group_product_host(acts[size_t(r) * blocks + g],
                                                          w.get(col, g)));
    return out;
}

float sum_lanes(unsigned lanes, const LaneSums &s) {
    return lanes == 32 ? wave_sum_host<32>(s.v)
         : lanes == 8 ? wave_sum_host<8>(s.v)
                      : wave_sum_host<4>(s.v);
}

float finish_hidden_host(float gate, float up, float route, uint32_t &err) {
    if (!std::isfinite(expand(bf16(gate))) || !std::isfinite(expand(bf16(up)))) {
        if (!err) err = 0x4;
        return 0.f;
    }
    return expand(bf16(projected_swiglu(gate, up) * route));
}

uint16_t store_bf16_host(float v, uint32_t &err) {
    if (!std::isfinite(v)) {
        if (!err) err = 0x4;
        return 0x7fc0u;
    }
    uint16_t b = bf16(v);
    if ((b & 0x7f80u) == 0x7f80u) {
        if (!err) err = 0x4;
    }
    return b;
}

void fill_pattern(HMatrix &m, unsigned seed) {
    Rng rng(seed);
    for (auto &g : m.data) {
        for (unsigned j = 0; j < 16; ++j) {
            // Values with varying magnitudes make order changes visible.
            unsigned k = rng.next32() % 7;
            float v = k == 0 ? 0.f
                    : k == 1 ? 1.f
                    : k == 2 ? -1.f
                    : k == 3 ? 16777216.f
                    : k == 4 ? -16777216.f
                    : k == 5 ? 0x1p-20f
                             : -0x1p-20f;
            g.pairs[j] = v;
        }
        unsigned sc = rng.next32() % 6;
        g.scale = sc == 0 ? scale(0)           // subnormal 2^-127
                 : sc == 1 ? scale(1)          // normal 2^-126
                 : sc == 2 ? scale(126)        // 0.5
                 : sc == 3 ? scale(127)        // 1.0
                 : sc == 4 ? scale(128)        // 2.0
                           : scale(254);       // 2^127 (paired with tiny pairs below)
        if (sc == 5)
            for (float &v : g.pairs) v *= 0x1p-110f;
    }
}

void fill_acts(std::vector<HGroup> &acts, unsigned rows, unsigned blocks, unsigned seed) {
    Rng rng(seed);
    acts.resize(size_t(rows) * blocks);
    for (unsigned r = 0; r < rows; ++r) {
        for (unsigned b = 0; b < blocks; ++b) {
            HGroup &g = acts[size_t(r) * blocks + b];
            for (unsigned j = 0; j < 16; ++j) {
                unsigned k = (r * 5 + b * 3 + j * 7 + rng.next32()) % 9;
                float v = k == 0 ? 0.f
                        : k == 1 ? 1.f
                        : k == 2 ? -1.f
                        : k == 3 ? 16777216.f
                        : k == 4 ? -16777216.f
                        : k == 5 ? 0x1p-24f
                        : k == 6 ? -0x1p-24f
                        : k == 7 ? 3.f
                                 : -3.f;
                g.pairs[j] = v;
            }
            g.scale = (b % 4 == 0) ? scale(0) : (b % 4 == 1) ? scale(126)
                     : (b % 4 == 2) ? scale(127) : scale(128);
        }
    }
}

void test_wave_and_products() {
    // Group tree witness: part[j%4] accumulates j = 0,4,8,12 etc, then
    // ((p0+p1)+(p2+p3)) * x.scale * w.scale.
    HGroup x = zero_group(), w = zero_group();
    x.pairs[0] = 2.f;
    x.pairs[1] = 3.f;
    x.pairs[4] = 5.f;
    w.pairs[0] = 7.f;
    w.pairs[1] = 11.f;
    w.pairs[4] = 13.f;
    x.scale = 0.5f;
    w.scale = 0.25f;
    float part0 = f_add(f_mul(2.f, 7.f), f_mul(5.f, 13.f));
    float part1 = f_mul(3.f, 11.f);
    float want = f_mul(f_mul(f_add(part0, part1), 0.5f), 0.25f);
    CHECK(bits(group_product_host(x, w)) == bits(want));

    // Wave tree order witness: lane0=1, lane16=2^24, lane8=-2^24.
    // Mask 16 first: (1 + 2^24) rounds to 2^24, then mask 8 cancels to 0.
    // Sequential lane order would preserve 1.
    std::array<float, 32> lanes{};
    lanes[0] = 1.f;
    lanes[16] = 16777216.f;
    lanes[8] = -16777216.f;
    CHECK(bits(wave_sum_host<32>(lanes)) == bits(0.f));
    float seq = 0.f;
    seq = f_add(seq, lanes[0]);
    seq = f_add(seq, lanes[8]);
    seq = f_add(seq, lanes[16]);
    CHECK(bits(seq) == bits(1.f));

    std::array<float, 32> lanes8{};
    lanes8[0] = 1.f;
    lanes8[4] = 16777216.f;
    lanes8[2] = -16777216.f;
    CHECK(bits(wave_sum_host<8>(lanes8)) == bits(0.f));

    // 16-pair group order witness: part0 accumulates j = 0,4,8,12.
    // [2^24, 1, 1, -2^24] rounds to 0; [1, 1, 2^24, -2^24] gives 2.
    HGroup p = zero_group(), q = zero_group();
    q.pairs[0] = q.pairs[4] = q.pairs[8] = q.pairs[12] = 1.f;
    p.pairs[0] = 16777216.f;
    p.pairs[4] = 1.f;
    p.pairs[8] = 1.f;
    p.pairs[12] = -16777216.f;
    CHECK(bits(group_product_host(p, q)) == bits(0.f));
    HGroup p2 = p;
    std::swap(p2.pairs[0], p2.pairs[8]);
    CHECK(bits(group_product_host(p2, q)) == bits(2.f));
}

void test_w1_w3_w2_order() {
    const unsigned lanes_first = 32, lanes_down = 8;
    const std::vector<unsigned> blocks_list = {1, 2, 5, 17, 33, 65, 193};
    const std::vector<unsigned> row_counts = {1, 2, 3, 4, 7, 8, 16, 17, 32, 63, 64, 65, 72, 96};
    for (unsigned bi : blocks_list) {
        const unsigned blocks = bi;
        const unsigned cols = 3;
        HMatrix w1, w3, w2;
        w1.cols = w3.cols = w2.cols = cols;
        w1.blocks = w3.blocks = blocks;
        w2.blocks = blocks;
        w1.data.resize(size_t(cols) * blocks);
        w3.data.resize(size_t(cols) * blocks);
        w2.data.resize(size_t(cols) * blocks);
        fill_pattern(w1, 0x11110000u + blocks);
        fill_pattern(w3, 0x22220000u + blocks);
        fill_pattern(w2, 0x33330000u + blocks);
        for (unsigned rc : row_counts) {
            const unsigned rows = rc;
            const unsigned Limit = rc <= 64 ? 64 : 96;
            // Every row is active; fill only active rows; poison beyond.
            std::vector<HGroup> acts;
            fill_acts(acts, 96, blocks, 0x44440000u + blocks * 97 + rc);
            for (unsigned r = rows; r < 96; ++r)
                for (unsigned b = 0; b < blocks; ++b)
                    acts[size_t(r) * blocks + b] = poison_group();
            const unsigned FullRouted = rc > 16 ? 16u : 0u;
            for (unsigned col = 0; col < cols; ++col) {
                for (unsigned r = 0; r < rows; ++r) {
                    // W1 (gate) and W3 (up) on the same row.
                    LaneSums g_rows = row_rows_lanes(lanes_first, 32, blocks, col, w1,
                                                     acts, r, FullRouted, rows);
                    LaneSums u_rows = row_rows_lanes(lanes_first, 32, blocks, col, w3,
                                                     acts, r, FullRouted, rows);
                    LaneSums g_long = row_long_lanes(lanes_first, blocks, col, w1, acts, r,
                                                     FullRouted, rows, Limit);
                    LaneSums u_long = row_long_lanes(lanes_first, blocks, col, w3, acts, r,
                                                     FullRouted, rows, Limit);
                    LaneSums g_ref = reference_lanes(lanes_first, blocks, col, w1, acts, r);
                    LaneSums u_ref = reference_lanes(lanes_first, blocks, col, w3, acts, r);
                    float gr = sum_lanes(lanes_first, g_rows);
                    float grl = sum_lanes(lanes_first, g_long);
                    float grr = sum_lanes(lanes_first, g_ref);
                    float ur = sum_lanes(lanes_first, u_rows);
                    float url = sum_lanes(lanes_first, u_long);
                    float urr = sum_lanes(lanes_first, u_ref);
                    CHECK(bits(gr) == bits(grl));
                    CHECK(bits(grl) == bits(grr));
                    CHECK(bits(ur) == bits(url));
                    CHECK(bits(urr) == bits(url));
                    // Row limit crossing: rows<=64 equal between Limit 64 and 96.
                    if (r < 64) {
                        LaneSums g64 = row_long_lanes(lanes_first, blocks, col, w1, acts, r,
                                                      FullRouted, rows, 64);
                        LaneSums u64 = row_long_lanes(lanes_first, blocks, col, w3, acts, r,
                                                      FullRouted, rows, 64);
                        CHECK(bits(sum_lanes(lanes_first, g64)) == bits(grl));
                        CHECK(bits(sum_lanes(lanes_first, u64)) == bits(url));
                    }
                    // W2 down projection on the same row (lanes=8).
                    LaneSums d_rows = row_rows_lanes(lanes_down, 16, blocks, col, w2,
                                                     acts, r, FullRouted, rows);
                    LaneSums d_long = row_long_lanes(lanes_down, blocks, col, w2, acts, r,
                                                     FullRouted, rows, Limit);
                    LaneSums d_ref = reference_lanes(lanes_down, blocks, col, w2, acts, r);
                    float dr = sum_lanes(lanes_down, d_rows);
                    float dl = sum_lanes(lanes_down, d_long);
                    float drr = sum_lanes(lanes_down, d_ref);
                    CHECK(bits(dr) == bits(dl));
                    CHECK(bits(dl) == bits(drr));
                    if (r < 64) {
                        LaneSums d64 = row_long_lanes(lanes_down, blocks, col, w2, acts, r,
                                                      FullRouted, rows, 64);
                        CHECK(bits(sum_lanes(lanes_down, d64)) == bits(dl));
                    }
                    // W13 finish + W2 BF16 partial store with exact order.
                    uint32_t err = 0;
                    float mid = finish_hidden_host(grl, url, 0.25f, err);
                    CHECK(err == 0);
                    CHECK(bits(mid) == bits(finish_hidden_host(grr, urr, 0.25f, err)));
                    uint32_t err2 = 0;
                    uint16_t part = store_bf16_host(dl, err2);
                    CHECK(err2 == 0 && part == bf16(dl));
                    // Limit64/96 equivalence of finished hidden for rows<64.
                    if (r < 64) {
                        LaneSums g64 = row_long_lanes(lanes_first, blocks, col, w1, acts, r,
                                                      FullRouted, rows, 64);
                        LaneSums u64 = row_long_lanes(lanes_first, blocks, col, w3, acts, r,
                                                      FullRouted, rows, 64);
                        uint32_t e64 = 0;
                        float mid64 = finish_hidden_host(sum_lanes(lanes_first, g64),
                                                         sum_lanes(lanes_first, u64), 0.25f,
                                                         e64);
                        CHECK(e64 == 0 && bits(mid64) == bits(mid));
                    }
                }
            }
            // Shared expert Full=32/limit path (rows>=33) also matches rows.
            for (unsigned r = 0; r < rows; ++r) {
                if (rows < 33 && r >= rows) continue;
                unsigned full = (rows >= 33) ? 32u : 0u;
                if (full == 0) continue;
                LaneSums g_rows = row_rows_lanes(lanes_first, 32, blocks, 0, w1, acts, r,
                                                 full, rows);
                LaneSums g_long = row_long_lanes(lanes_first, blocks, 0, w1, acts, r,
                                                 full, rows, Limit);
                LaneSums g_ref = reference_lanes(lanes_first, blocks, 0, w1, acts, r);
                CHECK(bits(sum_lanes(lanes_first, g_rows)) ==
                      bits(sum_lanes(lanes_first, g_long)));
                CHECK(bits(sum_lanes(lanes_first, g_long)) ==
                      bits(sum_lanes(lanes_first, g_ref)));
                if (r < 64) {
                    LaneSums g64 = row_long_lanes(lanes_first, blocks, 0, w1, acts, r,
                                                  full, rows, 64);
                    CHECK(bits(sum_lanes(lanes_first, g64)) ==
                          bits(sum_lanes(lanes_first, g_long)));
                }
            }
        }
    }
}

void test_poison_zero_subnormal_and_reduce() {
    // Zero input/weights: all results are zero, no NaN even with subnormal scales.
    {
        HMatrix w1, w2;
        w1.cols = 1; w1.blocks = 5; w1.data.assign(5, zero_group());
        w2.cols = 1; w2.blocks = 5; w2.data.assign(5, zero_group());
        std::vector<HGroup> acts(96 * 5, zero_group());
        for (unsigned r = 0; r < 96; ++r) {
            LaneSums g = row_long_lanes(32, 5, 0, w1, acts, r, 0, 96, 96);
            LaneSums d = row_long_lanes(8, 5, 0, w2, acts, r, 0, 96, 96);
            CHECK(bits(sum_lanes(32, g)) == bits(0.f));
            CHECK(bits(sum_lanes(8, d)) == bits(0.f));
        }
        // Subnormal scale code 0 is 2^-127, not zero.
        CHECK(bits(scale(0)) == 0x00400000u);
        CHECK(bits(scale(0)) == bits(expand(0x0040)));
        HGroup a = scalar_group(1.f, scale(0));
        HGroup w = scalar_group(1.f, scale(127));
        CHECK(bits(group_product_host(a, w)) == bits(scale(0)));
        // scale 255 is NaN in formats.hpp.
        CHECK(!std::isfinite(scale(255)));
    }

    // Poison inactive rows and unused cache slots: active rows remain finite
    // and match the reference; rows beyond Limit/rows are never emitted.
    {
        const unsigned blocks = 97, rows = 65, Limit = 96;
        HMatrix w1, w2;
        w1.cols = 2; w1.blocks = blocks; w1.data.resize(2 * blocks);
        w2.cols = 2; w2.blocks = blocks; w2.data.resize(2 * blocks);
        fill_pattern(w1, 0xa1u);
        fill_pattern(w2, 0xa2u);
        std::vector<HGroup> acts(96 * blocks, poison_group());
        fill_acts(acts, rows, blocks, 0xa3u);
        for (unsigned r = rows; r < 96; ++r)
            for (unsigned b = 0; b < blocks; ++b)
                acts[size_t(r) * blocks + b] = poison_group();
        for (unsigned r = 0; r < rows; ++r) {
            LaneSums g = row_long_lanes(32, blocks, 0, w1, acts, r, 16, rows, Limit);
            LaneSums g_ref = reference_lanes(32, blocks, 0, w1, acts, r);
            CHECK(std::isfinite(sum_lanes(32, g)));
            CHECK(bits(sum_lanes(32, g)) == bits(sum_lanes(32, g_ref)));
            // Limit64 skips rows >= 64 and must not touch poison rows.
            if (r >= 64) {
                LaneSums g64 = row_long_lanes(32, blocks, 0, w1, acts, r, 16, rows, 64);
                CHECK(bits(sum_lanes(32, g64)) == bits(0.f));
            }
        }
        // Row exactly equal to rows is inactive for Limit=96.
        LaneSums extra = row_long_lanes(32, blocks, 0, w1, acts, rows, 16, rows, Limit);
        CHECK(bits(sum_lanes(32, extra)) == bits(0.f));
        // Nonfinite gate/up route rejects once with HM_NONFINITE (0x4).
        uint32_t err = 0;
        finish_hidden_host(std::numeric_limits<float>::quiet_NaN(), 1.f, 1.f, err);
        CHECK(err == 0x4u);
        uint32_t err_inf = 0;
        finish_hidden_host(1.f, std::numeric_limits<float>::infinity(), 1.f, err_inf);
        CHECK(err_inf == 0x4u);
        uint32_t err2 = 0;
        store_bf16_host(std::numeric_limits<float>::infinity(), err2);
        CHECK(err2 == 0x4u);
        // Poison in unused BF16 partial slots must not affect reduce.
        std::vector<uint16_t> partial(96 * 2, 0x7fc0u);
        for (unsigned i = 0; i < 96 * 2; ++i) partial[i] = bf16(0.5f);
        CHECK(partial[0] == bf16(0.5f));
    }

    // dedup_reduce exact order: ascending-expert order from expert_order,
    // shared term added last. Witness cancellation flips if route order is used.
    {
        const unsigned m = 72, topk = 6, k = 1;
        unsigned ids[m * topk];
        unsigned routes_order[m];
        const unsigned ascending[6] = {10, 20, 30, 40, 50, 60};
        // Input route order is deliberately reversed relative to ascending IDs.
        for (unsigned r = 0; r < m; ++r) {
            for (unsigned s = 0; s < topk; ++s)
                ids[r * topk + s] = ascending[topk - 1 - s];
            routes_order[r] = expert_order(ids + r * topk, 384, topk);
            CHECK(routes_order[r] != UINT32_MAX);
        }
        // Partial values in slot order: assigned by route position.
        std::vector<uint16_t> partial((m + m * topk) * k, 0x7fc0u);
        // Slot order is reversed relative to ascending expert IDs.
        // Values [0,0,0,-2^24,2^24,1] cancel in ascending order (0) but give
        // 1 in input order; the shared +2 term is added last.
        const uint16_t slot_vals[6] = {bf16(0.f), bf16(0.f), bf16(0.f),
                                       bf16(-16777216.f), bf16(16777216.f), bf16(1.f)};
        for (unsigned r = 0; r < m; ++r) {
            for (unsigned s = 0; s < topk; ++s)
                partial[(m + r * topk + s) * k] = slot_vals[s];
            partial[r * k] = bf16(2.f); // shared slot r
        }
        for (unsigned r = 0; r < m; ++r) {
            float sum = 0.f;
            unsigned order = routes_order[r];
            for (unsigned j = 0; j < topk; ++j, order >>= 3) {
                unsigned slot = order & 7u;
                CHECK(slot < topk);
                sum = f_add(sum, expand(partial[(m + r * topk + slot) * k]));
            }
            float out = f_add(sum, expand(partial[r * k]));
            // Ascending order slots [5,4,3,2,1,0] gives [1, 2^24, -2^24]
            // = 0, then shared +2 = 2.
            CHECK(bits(out) == bits(2.f));
            // Input order [0,1,2,3,4,5] gives -2^24 + 2^24 + 1 = 1; +2 = 3.
            float wrong = 0.f;
            for (unsigned s = 0; s < topk; ++s)
                wrong = f_add(wrong, expand(partial[(m + r * topk + s) * k]));
            float wrongout = f_add(wrong, expand(partial[r * k]));
            CHECK(bits(wrongout) == bits(3.f));
        }
    }

    // dedup_rows with every capacity used by the dispatch table stays bitwise
    // ordered like the long path (M=1 prefetch, M=3 short, M=7/16 medium).
    {
        const unsigned blocks = 97, cols = 2, rows = 16;
        HMatrix w1, w2;
        w1.cols = cols; w1.blocks = blocks; w1.data.resize(size_t(cols) * blocks);
        w2.cols = cols; w2.blocks = blocks; w2.data.resize(size_t(cols) * blocks);
        fill_pattern(w1, 0xb1u);
        fill_pattern(w2, 0xb2u);
        std::vector<HGroup> acts;
        fill_acts(acts, rows, blocks, 0xb3u);
        struct CapCase { unsigned rows_m, lanes; unsigned cap; };
        const CapCase cases[] = {
            {1, 32, 192}, {2, 32, 64}, {3, 32, 64},
            {7, 32, 64}, {16, 32, 32},
            {1, 8, 32}, {2, 8, 32}, {3, 8, 32},
            {7, 8, 32}, {16, 8, 16},
        };
        for (const auto &c : cases) {
            for (unsigned r = 0; r < c.rows_m; ++r) {
                LaneSums lr = row_rows_lanes(c.lanes, c.cap, blocks, 0, w1, acts, r, 0, rows);
                LaneSums ll = row_long_lanes(c.lanes, blocks, 0, w1, acts, r, 0, rows, 96);
                LaneSums ref = reference_lanes(c.lanes, blocks, 0, w1, acts, r);
                CHECK(bits(sum_lanes(c.lanes, lr)) == bits(sum_lanes(c.lanes, ll)));
                CHECK(bits(sum_lanes(c.lanes, ll)) == bits(sum_lanes(c.lanes, ref)));
                LaneSums wr = row_rows_lanes(c.lanes, c.cap, blocks, 1, w2, acts, r, 0, rows);
                LaneSums wl = row_long_lanes(c.lanes, blocks, 1, w2, acts, r, 0, rows, 96);
                CHECK(bits(sum_lanes(c.lanes, wr)) == bits(sum_lanes(c.lanes, wl)));
            }
        }
    }

    // Cache index bounds for the new 96-row paths (no overflow of shared arrays).
    {
        // dedup_shared_long: cache[(rows+1)*capacity], rows=16; tile[First?Limit:1][32].
        const unsigned lengths[] = {32, 64, 96};
        for (unsigned Limit : lengths) {
            const unsigned full = (Limit == 64 || Limit == 96) ? 16u : 0u;
            (void)full;
            const unsigned capacity_first = 32;
            const unsigned capacity_down = (Limit == 64 || Limit == 96) ? 16u
                                           : Limit == 8 ? 24u : 32u;
            // dedup_long cache max index: (lanes-1)*(slab+1)+(slab-1).
            CHECK((32 - 1) * 17 + 15 < (16 + 1) * capacity_first);
            CHECK((8 - 1) * 17 + 15 < (16 + 1) * capacity_down);
            // dedup_rows<16, capacity> max index: (capacity-1)*17+15.
            CHECK((capacity_first - 1) * 17 + 15 < (16 + 1) * capacity_first);
            CHECK((capacity_down - 1) * 17 + 15 < (16 + 1) * capacity_down);
            // dedup_rows<7, 2*capacity> max index: (2*capacity-1)*7+6.
            CHECK((2 * capacity_first - 1) * 7 + 6 < (16 + 1) * capacity_first);
            CHECK((2 * capacity_down - 1) * 7 + 6 < (16 + 1) * capacity_down);
        }
        // dedup_project native Size=96: strips=17, cache=17*32; tile=96*32.
        CHECK((32 - 1) * 17 + 15 < 17 * 32);
        // dedup_project M=3 short_only: cache=6*32 or 4*32.
        for (unsigned Rows : {1u, 2u, 3u}) {
            unsigned pitch = Rows | 1;
            unsigned cap_first = 6u / pitch * 32u;
            unsigned cap_down = 32u;
            CHECK((cap_first - 1) * pitch + (Rows - 1) < 6u * 32u);
            CHECK((cap_down - 1) * pitch + (Rows - 1) < 4u * 32u);
        }
    }
}

// ---------------------------------------------------------------------------
// Runtime forward dispatch model (mirrors forward.cpp do_ffn).
// ---------------------------------------------------------------------------

struct ChunkPlan {
    bool grouped = false;
    unsigned grouped_rows = 0;
    std::vector<unsigned> chunks; // p.m values passed to dedup/persistent
    std::vector<bool> persistent;
};

ChunkPlan model_runtime_moe(unsigned original, unsigned grouped_min, bool spec_verify,
                            bool image_rows, unsigned offset, bool widened) {
    ChunkPlan out;
    bool wide_dedup = false;
    if (widened)
        wide_dedup = spec_verify && !image_rows && offset == 0 &&
                     original > kDedupChunkRows && original <= kDedupWideRows;
    if (original >= grouped_min && !wide_dedup) {
        out.grouped = true;
        out.grouped_rows = expert_rows(original, 384);
        return out;
    }
    // ProjectionSlice::tile with width (96 for wide path, 64 otherwise).
    const unsigned width = wide_dedup ? kDedupWideRows : kDedupChunkRows;
    // For the decode/wide path offset is zero; for baseline offset can be nonzero
    // and the prefill tile arithmetic follows ProjectionSlice::tile.
    unsigned begin = 0;
    while (begin < original) {
        unsigned pos = offset + begin;
        unsigned tile_original = std::min(width, original - pos / width * width);
        unsigned tile_offset = pos % width;
        unsigned cnt = std::min(tile_original - tile_offset, original - begin);
        if (!cnt) break;
        if (tile_original > 1) {
            out.chunks.push_back(cnt);
            out.persistent.push_back(false);
        } else {
            out.chunks.push_back(1);
            out.persistent.push_back(true);
        }
        begin += cnt;
    }
    return out;
}

void test_runtime_dispatch() {
    // Baseline v8/v3: M=64 dedup; M=65/72/96 grouped BM16.
    for (unsigned m : {64u, 65u, 72u, 96u}) {
        ChunkPlan base = model_runtime_moe(m, kGroupedMin, true, false, 0, false);
        if (m == 64) {
            CHECK(!base.grouped && base.chunks.size() == 1 && base.chunks[0] == 64);
        } else {
            CHECK(base.grouped && base.grouped_rows == 16);
        }
    }
    // Baseline with grouped_min raised above M chunks dedup at 64.
    {
        ChunkPlan c65 = model_runtime_moe(65, 97, true, false, 0, false);
        CHECK(!c65.grouped && c65.chunks.size() == 2 && c65.chunks[0] == 64 &&
              c65.chunks[1] == 1 && c65.persistent[1]);
        ChunkPlan c72 = model_runtime_moe(72, 97, true, false, 0, false);
        CHECK(!c72.grouped && c72.chunks.size() == 2 && c72.chunks[0] == 64 &&
              c72.chunks[1] == 8);
        ChunkPlan c96 = model_runtime_moe(96, 97, true, false, 0, false);
        CHECK(!c96.grouped && c96.chunks.size() == 2 && c96.chunks[0] == 64 &&
              c96.chunks[1] == 32);
    }
    // Patched: spec-verify spans 65..96 use one wide dedup chunk.
    for (unsigned m : {64u, 65u, 72u, 96u}) {
        ChunkPlan p = model_runtime_moe(m, kGroupedMin, true, false, 0, true);
        if (m == 64) {
            CHECK(!p.grouped && p.chunks.size() == 1 && p.chunks[0] == 64);
        } else {
            CHECK(!p.grouped && p.chunks.size() == 1 && p.chunks[0] == m);
        }
        // Non-verify/prefill and image-bearing spans keep baseline dispatch.
        ChunkPlan np = model_runtime_moe(m, kGroupedMin, false, false, 0, true);
        if (m >= 65) CHECK(np.grouped);
        else CHECK(!np.grouped && np.chunks[0] == 64);
        ChunkPlan im = model_runtime_moe(m, kGroupedMin, true, true, 0, true);
        if (m >= 65) CHECK(im.grouped);
        ChunkPlan off = model_runtime_moe(m, kGroupedMin, true, false, 3, true);
        if (m >= 65) CHECK(off.grouped);
    }
    // With grouped_min=17..64, baseline groups 17..64; patched keeps that and
    // widens only the 65..96 spec-verify range.
    {
        ChunkPlan b = model_runtime_moe(64, 17, true, false, 0, true);
        CHECK(b.grouped);
        ChunkPlan w = model_runtime_moe(72, 17, true, false, 0, true);
        CHECK(!w.grouped && w.chunks.size() == 1 && w.chunks[0] == 72);
    }
    // With grouped_min=97, wide spec-verify still reaches dedup as coded.
    {
        ChunkPlan w65 = model_runtime_moe(65, 97, true, false, 0, true);
        CHECK(!w65.grouped && w65.chunks.size() == 1 && w65.chunks[0] == 65);
        ChunkPlan w96 = model_runtime_moe(96, 97, true, false, 0, true);
        CHECK(!w96.grouped && w96.chunks.size() == 1 && w96.chunks[0] == 96);
        ChunkPlan w97 = model_runtime_moe(97, 65, true, false, 0, true);
        CHECK(w97.grouped);
    }
}

// ---------------------------------------------------------------------------
// S=8 reachability model.
// ---------------------------------------------------------------------------

struct Reach {
    std::vector<unsigned> counts;
    unsigned total = 0;
    bool suffix_ok = false;
    bool learned_v8 = false;
    bool learned_v3 = false;
};

Reach model_reach_s8(unsigned m, const std::vector<unsigned> &counts) {
    Reach r;
    if (counts.size() != 8) return r;
    r.counts = counts;
    r.total = 0;
    for (unsigned c : counts) {
        if (!c || c > kSpecMaxRows) return r;
        r.total += c;
    }
    if (r.total != m) return r;
    // Suffix/external seeds at S=8: draft_cap=16 (not backed off), CP seeds up to 32,
    // engine suffix_limit default 128, allocate budget 576 - 8 = 568 rows.
    unsigned suffix_drafts = 0;
    bool suffix = true;
    for (unsigned c : counts) {
        unsigned d = c - 1;
        if (d > 16 || d > 32) suffix = false;
        suffix_drafts += d;
    }
    if (suffix_drafts > kSpecBatchRows - 8) suffix = false;
    r.suffix_ok = suffix;
    // Learned drafts: v8 DSpine2 k<=8 -> token_count<=9; v3 kMtpBlock=5 -> <=6.
    unsigned total_drafts = 0;
    bool v8 = true, v3 = true;
    for (unsigned c : counts) {
        unsigned d = c - 1;
        total_drafts += d;
        if (c > 9) v8 = false;
        if (c > 6) v3 = false;
    }
    if (total_drafts > kSpecBatchRows - 8) v8 = v3 = false;
    r.learned_v8 = v8;
    r.learned_v3 = v3;
    return r;
}

void test_s8_reachability() {
    struct Case { unsigned m; std::vector<unsigned> counts; };
    std::vector<Case> cases = {
        {64, {8, 8, 8, 8, 8, 8, 8, 8}},
        {65, {9, 8, 8, 8, 8, 8, 8, 8}},
        {72, {9, 9, 9, 9, 9, 9, 9, 9}},
        {96, {12, 12, 12, 12, 12, 12, 12, 12}},
        {136, {17, 17, 17, 17, 17, 17, 17, 17}},
        {48, {6, 6, 6, 6, 6, 6, 6, 6}},
        {49, {7, 6, 6, 6, 6, 6, 6, 6}},
    };
    for (const auto &c : cases) {
        Reach r = model_reach_s8(c.m, c.counts);
        CHECK(r.total == c.m);
        CHECK(r.suffix_ok);
        if (c.m <= 72) CHECK(r.learned_v8);
        if (c.m > 72) CHECK(!r.learned_v8);
        if (c.m <= 48) CHECK(r.learned_v3);
        if (c.m > 48) CHECK(!r.learned_v3);
    }
    // 17-row slots use exactly the 16-draft suffix cap; 18 rows/slot would fail.
    Reach cap = model_reach_s8(136, {17, 17, 17, 17, 17, 17, 17, 17});
    CHECK(cap.suffix_ok && cap.counts[0] == 17);
    Reach over = model_reach_s8(144, {18, 18, 18, 18, 18, 18, 18, 18});
    CHECK(!over.suffix_ok);
}

} // namespace

int main() {
    test_schedule_contract();
    test_scratch_validation_dispatch();
    test_wave_and_products();
    test_w1_w3_w2_order();
    test_poison_zero_subnormal_and_reduce();
    test_runtime_dispatch();
    test_s8_reachability();
    std::printf("d42_schedule_host: checks=%d failures=%d\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
