// Independently runs base (V), y16 candidate, d166 patched, and mutants on CPU.
#include "common.hpp"
#include "funcs.inc"

using MergeFn = void (*)(const uint32_t *, const float *, uint32_t, uint32_t, uint32_t,
                         uint32_t *, float *, bool);

static U mx_status() {
    U u = 0;
#if defined(__x86_64__) || defined(__i386__)
    asm volatile("stmxcsr %0" : "=m"(u));
#else
    u = U(0);
#endif
    return u & 63u;
}
static void clear_mx_status() {
#if defined(__x86_64__) || defined(__i386__)
    U u = 0;
    asm volatile("stmxcsr %0" : "=m"(u));
    u &= ~63u;
    asm volatile("ldmxcsr %0" : : "m"(u));
#endif
}

struct Case {
    U rows, k, w, mode;
    bool ordered;
    std::vector<U> id;
    std::vector<float> v;
    Case(U r, U width, U keep, U pattern, bool sorted = false)
        : rows(r), k(width), w(keep), mode(pattern), ordered(sorted), id(3 * r * k + 1),
          v(id.size()) {
        CHECK(r <= 128 && width <= 4096 && w <= 4096);
        // Deterministic xorshift generator, no shared state between cases.
        U state = 79831u + r + width * 93u + pattern * 709u;
        auto next = [&]() {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            return state;
        };
        for (U j = 0; j < r; ++j) {
            for (U t = 0; t < 3 * k; ++t) {
                const U rk = t / k;
                const U i = t % k;
                const U a = (rk * r + j) * k + i;
                U x = next(), u = next();
                id[a] = rk * 43104u + (x % 43008u);
                switch (mode) {
                case 0:
                    u = raw(float(int(i % 257) - 128) * 0.125f);
                    id[a] = rk * 43104u + ((i * 37u + j) % 43103u);
                    break;
                case 1:
                    u = (x & 1u) << 31;
                    id[a] = 13;
                    break;
                case 2:
                    u = 0x3f800000u + (x % 2048u);
                    break;
                case 3:
                    u = 0xbf800000u + (x % 0x1fffffu);
                    break;
                case 4:
                    u = (x % 2u) ? 1u : 0x80000001u;
                    break;
                case 5:
                    u = raw(float(int(x % 13u) - 6));
                    if (j % 2u) {
                        if (t == 3 * k - 1u) {
                            id[a] = UINT32_MAX;
                            u = 0x7f800001u;
                        }
                        if (t == 0 && j % 4u == 3u) u = 0x7f800011u;
                        if (t == k && j % 6u == 5u) id[a] = 0x80000000u;
                    }
                    break;
                case 6:
                    u = raw(float(i % 7u));
                    if (t == k) u = 0x7f800001u;
                    break;
                case 7:
                    u = raw(float(i % 7u));
                    if (t == k) {
                        u = 0x7f800001u;
                        id[a] = UINT32_MAX;
                    }
                    break;
                case 8:
                    u = (t % 2u) ? 0x7fc00017u : 0xff800000u;
                    break;
                case 9:
                    u = raw(float((t * 33u) % 31u));
                    id[a] = UINT32_MAX - 1u - t;
                    break;
                case 10: {
                    constexpr U scores[] = {0x7f7fffff, 0xff7fffff, 0, 0x80000000, 0x7fffff,
                                            0x807fffff, 0x800000, 0x80800000, 1, 0x80000001};
                    u = scores[t % 10u];
                    id[a] = 0x7fffffffu - t;
                    break;
                }
                case 11:
                    u = t < w ? 0x3f800000u : 0xc0000000u;
                    id[a] = t;
                    break;
                case 12:
                    u = t + 1u < w ? 0x3f800000u : 0xc0000000u;
                    id[a] = t;
                    break;
                case 13:
                    u = 0x3f800000u;
                    id[a] = t;
                    if (t < 100u) u += 1024u;
                    else if (t < 200u) u += 1u;
                    else if (t < 300u) id[a] |= 1u << 19;
                    else if (t < 400u) id[a] |= 1u << 10;
                    else id[a] = t % 255u;
                    break;
                case 14:
                    u = 0x3f800000u;
                    id[a] = t % 100u;
                    break;
                case 15:
                    u = 0x3f800000u;
                    id[a] = t;
                    if (t == k) u = 0xff800001u;
                    break;
                case 16:
                    u = 0x3f800000u;
                    id[a] = t;
                    if (t == k) u = 0xffc00001u;
                    break;
                case 17:
                    u = 0x3f800000u;
                    id[a] = t;
                    if (t == k) u = 0x7f800000u;
                    break;
                case 18:
                    u = 0x3f800000u;
                    id[a] = t;
                    if (t == k) id[a] = UINT32_MAX;
                    break;
                case 20:
                    u = 0x3f800000u + (t < 500u ? 1024u : 0u);
                    id[a] = 3 * k - t;
                    break;
                case 21:
                    u = raw(float(int(x % 257u) - 128) * 0.125f);
                    id[a] = rk * 43104u + ((i * 37u + j) % 43103u);
                    if (j == 3 && rk == 1 && i == k / 2u) u = 0x00000001u;
                    if (j == 5 && rk == 2 && i == k / 3u) u = 0x80000001u;
                    break;
                case 22:
                    u = raw(float(int(x % 257u) - 128) * 0.125f);
                    id[a] = rk * 43104u + ((i * 37u + j) % 43103u);
                    if (j == 1 && rk == 0 && i == 5u) {
                        id[a] = UINT32_MAX;
                        u = 0x80000001u;
                    }
                    if (j == 2 && rk == 1 && i == 7u) u = 0x00000001u;
                    break;
                case 23:
                    if (t < 900u) {
                        id[a] = t + 1u;
                        u = 0x3f800000u;
                    } else {
                        id[a] = 777u;
                        u = ((t - 900u) & 1u) ? 0x80000000u : 0u;
                    }
                    break;
                case 24:
                    u = raw(float(int(x % 257u) - 128) * 0.125f);
                    id[a] = rk * 43104u + ((i * 37u + j) % 43103u);
                    if (j % 2u == 1u) {
                        switch ((j / 2u + rk + i) % 4u) {
                        case 0:
                            if (i == 3u) u = 0x7fc00017u;
                            break;
                        case 1:
                            if (i == 4u) id[a] = 0x80000000u + i;
                            break;
                        case 2:
                            if (i == 5u) id[a] = UINT32_MAX;
                            break;
                        case 3:
                            if (i == 6u) u = 0x00000001u;
                            break;
                        }
                    }
                    break;
                case 25:
                    u = (x % 2u) ? 1u : 0x80000001u;
                    if (t == 0) u = 0u;
                    if (t == 1) u = 0x80000000u;
                    break;
                case 26:
                    // All in the +/-0 top-11 bucket; rank 1023 key is -0 id=5000,
                    // with +0 id=5000 and 1022 smaller-id strictly-better keys.
                    if (t == 0) {
                        id[a] = 5000u;
                        u = 0x80000000u;
                    } else if (t <= 1022u) {
                        id[a] = t;
                        u = 0u;
                    } else if (t == 1023u) {
                        id[a] = 5000u;
                        u = 0u;
                    } else {
                        id[a] = 6000u + (t % 1000u);
                        u = 0u;
                    }
                    break;
                case 27:
                    // Dense finite normal floats sharing exponent=1 so the top-11
                    // boundary bucket is wide enough to exercise multi-level narrowing.
                    u = 0x00800000u | (u & 0x807fffffu);
                    id[a] = rk * 43104u + (x % 43008u);
                    break;
                case 28:
                    u = 0x00800000u | (u & 0x807fffffu);
                    id[a] = rk * 43104u + (x % 43008u);
                    if (j % 3u == 1u && t == k + 7u) u = 0x00000001u;
                    if (j % 3u == 2u && t == 2u * k + 3u) id[a] = 0x80000000u + (t & 7u);
                    break;
                default:
                    if ((u & 0x7f800000u) == 0x7f800000u) u ^= 0x00800000u;
                    id[a] = x & 0x7fffffffu;
                    break;
                }
                v[a] = val(u);
            }
        }
    }
};

struct Result {
    std::vector<U> ids;
    std::vector<float> scores;
    int flags;
    U status;
    Result(const Case &a, MergeFn fn)
        : ids(size_t(a.rows) * a.w + 2, 0x12345678u), scores(ids.size(), -77.25f) {
        CHECK(!std::feclearexcept(FE_ALL_EXCEPT));
        clear_mx_status();
        CHECK(!std::feraiseexcept(FE_DIVBYZERO));
        fn(a.id.data(), a.v.data(), a.rows, a.k, a.w, ids.data() + 1, scores.data() + 1,
           a.ordered);
        flags = std::fetestexcept(FE_ALL_EXCEPT);
        status = mx_status();
        CHECK(ids.front() == 0x12345678u && ids.back() == 0x12345678u);
        CHECK(raw(scores.front()) == raw(-77.25f) && raw(scores.back()) == raw(-77.25f));
    }
    int fields_diff(const Result &b) const {
        if (flags != b.flags) return 1;
        if (ids != b.ids) return 2;
        if (std::memcmp(scores.data(), b.scores.data(), ids.size() * sizeof(float))) return 3;
        return 0;
    }
};

struct Item {
    U id;
    float score;
};
static bool better(Item x, Item y) {
    return x.score == y.score ? x.id < y.id : x.score > y.score;
}
static U bin(float score) {
    if (score == 0) return 1023u;
    U hi = raw(score) >> 21;
    return score < 0 ? hi : 1023u - hi;
}

static U exact_rows, set_rows, calls, rows;
static void oracle(const Case &c, const Result &b) {
    for (U j = 0; j < c.rows; ++j) {
        std::vector<Item> items;
        bool high = false;
        for (U q = 0; q < 3; ++q) {
            for (U i = 0; i < c.k; ++i) {
                const U a = (q * c.rows + j) * c.k + i;
                if (c.id[a] != UINT32_MAX && std::isfinite(c.v[a])) {
                    items.push_back({c.id[a], c.v[a]});
                    high |= c.id[a] >= 0x80000000u;
                }
            }
        }
        auto sorted = items;
        std::stable_sort(sorted.begin(), sorted.end(), better);
        const size_t n = std::min<size_t>(c.w, sorted.size());
        std::vector<Item> expected, got;
        for (U i = 0; i < c.w; ++i) {
            const U a = 1u + j * c.w + i;
            if (i < n)
                got.push_back({b.ids[a], b.scores[a]});
            else
                CHECK(b.ids[a] == UINT32_MAX && raw(b.scores[a]) == 0xff800000u);
        }
        if (!high && !c.ordered && n > 0 && n < items.size() && items.size() > 64 &&
            c.w > 64u) {
            const Item boundary = sorted[n - 1];
            const U cut = bin(boundary.score);
            for (auto x : items)
                if (bin(x.score) < cut) expected.push_back(x);
            size_t lo = expected.size(), m = 0;
            for (auto x : items) m += bin(x.score) == cut;
            if (lo + m == n) {
                for (auto x : items)
                    if (bin(x.score) == cut) expected.push_back(x);
            } else {
                for (auto x : items)
                    if (bin(x.score) == cut && better(x, boundary)) expected.push_back(x);
                for (auto x : items)
                    if (expected.size() < n && x.score == boundary.score &&
                        x.id == boundary.id)
                        expected.push_back(x);
            }
            CHECK(expected.size() == got.size());
            for (size_t i = 0; i < n; ++i)
                CHECK(got[i].id == expected[i].id &&
                      raw(got[i].score) == raw(expected[i].score));
            ++exact_rows;
        }
        if (!c.ordered) std::sort(got.begin(), got.end(), better);
        for (size_t i = 0; i < n; ++i)
            CHECK(got[i].id == sorted[i].id && got[i].score == sorted[i].score);
        ++set_rows;
    }
}

static unsigned long long y16_status_deltas, d166_status_deltas, y16_flag_deltas,
    d166_flag_deltas;

static void run(const Case &c) {
    Result a(c, base_ref::dspine2_merge_topk);
    Result b(c, y16::dspine2_merge_topk);
    Result d(c, d166::dspine2_merge_topk);
    CHECK(a.fields_diff(d) == 0);
    CHECK(a.flags == d.flags);
    if (a.status != d.status) {
        std::printf("d166 status mismatch mode=%u rows=%u k=%u w=%u ordered=%u %u/%u\n",
                    c.mode, c.rows, c.k, c.w, c.ordered, a.status, d.status);
        ++d166_status_deltas;
    }
    if (a.flags != d.flags) ++d166_flag_deltas;
    if (b.fields_diff(a) != 0) {
        std::printf("y16 fields mismatch mode=%u rows=%u k=%u w=%u ordered=%u kind=%d\n",
                    c.mode, c.rows, c.k, c.w, c.ordered, b.fields_diff(a));
        CHECK(false);
    }
    if (a.flags != b.flags) ++y16_flag_deltas;
    if (a.status != b.status) {
        CHECK(((a.status ^ b.status) & ~2u) == 0);
        ++y16_status_deltas;
    }
    oracle(c, d);
    ++calls;
    rows += c.rows;
}

#ifdef MUTATE
static bool control_catches(MergeFn fn, const Case &c) {
    Result a(c, base_ref::dspine2_merge_topk);
    Result x(c, fn);
    if (a.fields_diff(x)) return true;
    if (a.flags != x.flags) return true;
    if (a.status != x.status) return true;
    return false;
}
#endif

int main() {
    for (U mode = 0; mode < 29; ++mode) run(Case(8, 1024, 1024, mode));
    for (U mode : {0u, 4u, 6u, 7u, 8u, 10u, 20u, 21u, 22u, 23u, 24u, 25u, 26u}) {
        run(Case(8, 1024, 1024, mode, true));
        run(Case(1, 1024, 1024, mode, false));
        run(Case(128, 1024, 1024, mode, false));
    }
    for (U size : {0u, 1u, 2u, 3u, 8u, 16u, 64u, 128u}) run(Case(size, 1024, 1024, 0));
    for (U size : {1u, 8u, 16u, 112u}) run(Case(size, 16, 16, 0, true));
    for (U k : {0u, 1u, 16u, 64u, 65u, 256u, 512u, 1024u, 1025u, 2048u}) {
        for (U w : {0u, 1u, 16u, 64u, 65u, 256u, 512u, 1024u, 1025u,
                    k ? std::min(4096u, 3u * k - 1u) : 0u, std::min(4096u, 3u * k)}) {
            for (bool ordered : {false, true}) run(Case(3, k, w, (k + w) % 29, ordered));
        }
    }
    U gstate = 34567u;
    auto gnext = [&]() {
        gstate ^= gstate << 13;
        gstate ^= gstate >> 17;
        gstate ^= gstate << 5;
        return gstate;
    };
    for (U i = 0; i < 320; ++i) {
        U n = 1u + gnext() % 6u, k = gnext() % 1151u, w = gnext() % 1210u,
          mode = gnext() % 29u;
        run(Case(n, k, w, mode, i % 7u == 5u));
    }
    run(Case(0, 1024, 1024, 3));
#ifdef MUTATE
    struct Control {
        const char *name;
        MergeFn fn;
    };
    const Control controls[] = {
        {"no_subnormal", mut_no_subnormal::dspine2_merge_topk},
        {"order", mut_order::dspine2_merge_topk},
        {"sign", mut_sign::dspine2_merge_topk},
        {"tie", mut_tie::dspine2_merge_topk},
        {"rank", mut_rank::dspine2_merge_topk},
        {"highid", mut_highid::dspine2_merge_topk},
        {"thresh_nomask", mut_thresh_nomask::dspine2_merge_topk},
        {"narrow_shift", mut_narrow_shift::dspine2_merge_topk},
    };
    for (const auto &ctl : controls) {
        bool killed = false;
        for (U pattern : {0u, 1u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 13u, 14u, 15u, 16u, 17u,
                          18u, 20u, 21u, 22u, 23u, 24u, 25u, 26u, 27u, 28u}) {
            Case c(8, 1024, 1024, pattern);
            if (control_catches(ctl.fn, c)) {
                killed = true;
                break;
            }
        }
        std::printf("control %s %s\n", ctl.name, killed ? "caught" : "SURVIVED");
#if defined(__clang__)
        if (std::strcmp(ctl.name, "no_subnormal") == 0)
            std::printf("note: no_subnormal is compiler-status-only; result depends on base isfinite\n");
        else
#endif
            CHECK(killed);
    }
#endif
    std::printf("calls=%u rows=%u sorted_oracle=%u exact_order_oracle=%u "
                "d166_fields_delta=0 d166_flags_delta=%llu d166_status_delta=%llu "
                "y16_flags_delta=%llu y16_status_delta=%llu\n",
                calls, rows, set_rows, exact_rows, d166_flag_deltas, d166_status_deltas,
                y16_flag_deltas, y16_status_deltas);
    CHECK(d166_flag_deltas == 0);
    CHECK(d166_status_deltas == 0);
    return 0;
}
