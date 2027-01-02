#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <strings.h>
#include <utility>
#include <vector>

constexpr int kDspine2Block = 8;
constexpr uint32_t kDspine2Pass1TopK = 1024;

static void check(bool ok, const char *what) {
    if (!ok) {
        std::fprintf(stderr, "CHECK failed: %s\n", what);
        std::exit(1);
    }
}
#define CHECK(x) check((x), #x)

namespace v8 {
#include "v8.inc"
}
namespace y22 {
#include "y22.inc"
}
namespace cand {
#include "cand.inc"
}

static float fp(uint32_t u) {
    float v = 0.f;
    std::memcpy(&v, &u, 4);
    return v;
}
static uint32_t bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}

struct Input {
    uint32_t rows, k;
    std::vector<uint32_t> ids;
    std::vector<float> vals;
    Input(uint32_t r, uint32_t kk) : rows(r), k(kk), ids(size_t(3) * r * kk),
                                     vals(size_t(3) * r * kk) {}
    uint32_t &id(unsigned rk, uint32_t r, uint32_t i) {
        return ids[size_t(rk) * rows * k + size_t(r) * k + i];
    }
    uint32_t id(unsigned rk, uint32_t r, uint32_t i) const {
        return ids[size_t(rk) * rows * k + size_t(r) * k + i];
    }
    float &val(unsigned rk, uint32_t r, uint32_t i) {
        return vals[size_t(rk) * rows * k + size_t(r) * k + i];
    }
    float val(unsigned rk, uint32_t r, uint32_t i) const {
        return vals[size_t(rk) * rows * k + size_t(r) * k + i];
    }
};

struct Output {
    uint32_t rows, k;
    std::vector<uint32_t> ids;
    std::vector<float> vals;
    Output(uint32_t r, uint32_t kk, uint32_t poison = 0xDEADBEEFu)
        : rows(r), k(kk), ids(size_t(r) * kk, poison), vals(size_t(r) * kk, fp(poison)) {}
};

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1) {}
    uint64_t next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545F4914F6CDD1DULL;
    }
};

static void fill(Input &in, unsigned pat, uint64_t seed, uint32_t forced_row = UINT32_MAX) {
    Rng rng(seed ^ (uint64_t(pat) << 32) ^ (uint64_t(in.rows) << 8) ^ in.k);
    for (uint32_t r = 0; r < in.rows; ++r) {
        for (unsigned rk = 0; rk < 3u; ++rk) {
            for (uint32_t i = 0; i < in.k; ++i) {
                uint64_t u = rng.next();
                uint32_t id = uint32_t(u % 120000u);
                float v = float(int((u >> 20) % 2001u) - 1000) * 0.01f;
                const uint32_t mix = (r * 131u + i * 17u + rk * 7u) % 29u;
                switch (pat) {
                case 0: // finite normal low IDs, fast path
                    break;
                case 1: // ties, duplicates, signed zeros
                    id = uint32_t(u % 23u);
                    switch (mix % 6u) {
                    case 0: v = 1.0f; break;
                    case 1: v = 0.0f; break;
                    case 2: v = -0.0f; break;
                    case 3: v = -2.5f; break;
                    case 4: v = 0.125f; break;
                    default: v = 1.0f; break;
                    }
                    break;
                case 2: // sentinel/invalid/high/out-of-range IDs
                    if (mix == 0 || mix == 3 || mix == 11) {
                        id = UINT32_MAX;
                        v = (mix == 3) ? -INFINITY : (mix == 11 ? 3.0f : NAN);
                    } else if (mix == 1 || mix == 7) {
                        id = 0x80000000u + uint32_t(u % 0x7fffffffu);
                        if (id == UINT32_MAX) id = UINT32_MAX - 1u;
                    } else if (mix == 13) {
                        id = UINT32_MAX - 1u;
                        v = NAN;
                    } else if (mix == 17) {
                        id = uint32_t(u % 5u); // duplicate
                    }
                    break;
                case 3: // NaN/Inf/subnormal
                    if (mix == 2 || mix == 5) {
                        const uint32_t non[] = {0x7f800000u, 0xff800000u, 0x7fc00001u,
                                                0x7f800001u, 0x7f7fffffu, 0xff7fffffu};
                        v = fp(non[mix % 6u]);
                    } else if (mix == 4 || mix == 9 || mix == 15) {
                        const uint32_t sub[] = {1u, 2u, 0x007fffffu, 0x80000001u,
                                                0x807fffffu};
                        v = fp(sub[mix % 5u]);
                    } else if (mix == 6) {
                        id = UINT32_MAX;
                        v = -INFINITY;
                    }
                    break;
                case 4: // mostly fast rows; fallback on row == forced_row
                    if (r == forced_row) {
                        if (i == 3 && rk == 1) {
                            id = 0x80000001u;
                        } else if (i == 8 && rk == 2) {
                            v = fp(1u);
                        } else if (i == 1 && rk == 0) {
                            v = NAN;
                        } else {
                            v = float(int((u >> 12) % 401u) - 200) * 0.125f;
                        }
                    } else {
                        v = float(int((u >> 12) % 401u) - 200) * 0.125f;
                    }
                    break;
                case 5: // near-2^31 but legal low IDs and big or_id branch
                    id = (mix % 3u == 0) ? (0x7ffffff0u + uint32_t(u % 4u))
                                         : (0x00100000u + uint32_t(u % 0x7ff00000u));
                    break;
                case 6: // all-equal tie block with duplicates and +/-0
                    id = uint32_t((i + rk) % 9u);
                    v = (i & 1u) ? 0.5f : -0.0f;
                    if ((i + rk) % 7u == 0u) v = 0.0f;
                    break;
                default: // first row fallback, rest fast
                    if (r == 0 && i == 0 && rk == 2) {
                        id = 0xfffffffeu;
                    } else {
                        v = float(int((u >> 12) % 401u) - 200) * 0.125f;
                    }
                    break;
                }
                in.id(rk, r, i) = id;
                in.val(rk, r, i) = v;
            }
        }
    }
}


static void run_v8(const Input &in, uint32_t k_out, bool ordered, Output &out, unsigned &flags) {
    unsigned initial = _mm_getcsr();
    _mm_setcsr(initial & ~63u);
    v8::dspine2_merge_topk(in.ids.data(), in.vals.data(), in.rows, in.k, k_out, out.ids.data(),
                           out.vals.data(), ordered);
    flags = _mm_getcsr();
    _mm_setcsr(initial);
}
static void run_y22(const Input &in, uint32_t k_out, bool ordered, uint32_t depth, Output &out,
                    unsigned &flags) {
    unsigned initial = _mm_getcsr();
    _mm_setcsr(initial & ~63u);
    y22::dspine2_merge_topk(in.ids.data(), in.vals.data(), in.rows, in.k, k_out, out.ids.data(),
                            out.vals.data(), ordered, depth);
    flags = _mm_getcsr();
    _mm_setcsr(initial);
}
static void run_cand(const Input &in, uint32_t k_out, bool ordered, uint32_t depth, Output &out,
                     unsigned &flags) {
    unsigned initial = _mm_getcsr();
    _mm_setcsr(initial & ~63u);
    cand::dspine2_merge_topk(in.ids.data(), in.vals.data(), in.rows, in.k, k_out, out.ids.data(),
                             out.vals.data(), ordered, depth);
    flags = _mm_getcsr();
    _mm_setcsr(initial);
}

static bool same_words(const Output &a, const Output &b, uint32_t r) {
    const size_t off = size_t(r) * a.k;
    return std::memcmp(a.ids.data() + off, b.ids.data() + off, a.k * 4) == 0 &&
           std::memcmp(a.vals.data() + off, b.vals.data() + off, a.k * 4) == 0;
}
static bool untouched(const Output &o, uint32_t r, uint32_t poison) {
    const size_t off = size_t(r) * o.k;
    for (uint32_t i = 0; i < o.k; ++i) {
        uint32_t vb = bits(o.vals[off + i]);
        if (o.ids[off + i] != poison || vb != poison) return false;
    }
    return true;
}
static bool same_multiset_row(const Output &a, const Output &b, uint32_t r) {
    std::vector<std::pair<uint32_t, uint32_t>> x, y;
    const size_t off = size_t(r) * a.k;
    for (uint32_t i = 0; i < a.k; ++i) {
        x.push_back({a.ids[off + i], bits(a.vals[off + i])});
        y.push_back({b.ids[off + i], bits(b.vals[off + i])});
    }
    std::sort(x.begin(), x.end());
    std::sort(y.begin(), y.end());
    return x == y;
}
static bool row_is_sorted(const Output &o, uint32_t r) {
    const size_t off = size_t(r) * o.k;
    bool sentinels = false;
    for (uint32_t i = 0; i < o.k; ++i) {
        const uint32_t id = o.ids[off + i];
        const uint32_t raw = bits(o.vals[off + i]);
        if (id == UINT32_MAX) {
            if (raw != 0xff800000u) return false;
            sentinels = true;
            continue;
        }
        if (sentinels) return false;
        if (i) {
            const uint32_t pid = o.ids[off + i - 1];
            const uint32_t praw = bits(o.vals[off + i - 1]);
            if (pid == UINT32_MAX) return false;
            // key order: higher finite value first (score desc), then lower id, +0 before -0.
            auto key_of = [](uint32_t raw, uint32_t id) {
                uint32_t nz = (raw == 0x80000000u) ? 1u : 0u;
                uint32_t desc =
                    (raw ^ (0x7fffffffu & (0u - ((raw >> 31) ^ 1u)))) ^ (0u - nz);
                return (uint64_t(desc) << 32) | (uint64_t(id) << 1) | nz;
            };
            if (!(key_of(praw, pid) <= key_of(raw, id))) return false;
        }
    }
    return true;
}

static bool row_is_fast_eligible(const Input &in, uint32_t r) {
    for (unsigned rk = 0; rk < 3u; ++rk) {
        for (uint32_t i = 0; i < in.k; ++i) {
            const uint32_t id = in.id(rk, r, i);
            const uint32_t raw = bits(in.val(rk, r, i));
            const uint32_t exp = raw & 0x7f800000u;
            const uint32_t mant = raw & 0x007fffffu;
            if ((id >> 31) || exp == 0x7f800000u || (exp == 0u && mant != 0u)) return false;
        }
    }
    return true;
}

static uint64_t cases = 0, live_rows = 0, dead_rows = 0;
static void compare_case(const Input &in, uint32_t k_out, bool ordered, uint32_t depth) {
    const uint32_t eff_depth = std::min<uint32_t>(depth, kDspine2Block);
    Output y22out(in.rows, k_out), candout(in.rows, k_out);
    unsigned y22flags = 0, candflags = 0;
    run_y22(in, k_out, ordered, depth, y22out, y22flags);
    run_cand(in, k_out, ordered, depth, candout, candflags);

    // Candidate must match Y22 exactly on live words and MXCSR for both selectors.
    CHECK(std::memcmp(y22out.ids.data(), candout.ids.data(), y22out.ids.size() * 4) == 0);
    CHECK(std::memcmp(y22out.vals.data(), candout.vals.data(), y22out.vals.size() * 4) == 0);
    CHECK(y22flags == candflags);

    if (eff_depth == 0) {
        for (uint32_t r = 0; r < in.rows; ++r) {
            const size_t off = size_t(r) * k_out;
            bool y21dead = true, canddead = true;
            for (uint32_t i = 0; i < k_out; ++i) {
                uint32_t yv = bits(y22out.vals[off + i]);
                uint32_t cv = bits(candout.vals[off + i]);
                if (y22out.ids[off + i] != 0xDEADBEEFu || yv != 0xDEADBEEFu) y21dead = false;
                if (candout.ids[off + i] != 0xDEADBEEFu || cv != 0xDEADBEEFu) canddead = false;
            }
            CHECK(y21dead && canddead);
            ++dead_rows;
        }
        ++cases;
        return;
    }

    // Full expected output for live rows comes from v8 on live-only input.
    Input live = in;
    Output base(in.rows, k_out);
    for (uint32_t r = 0; r < in.rows; ++r) {
        if (r % kDspine2Block >= eff_depth) {
            for (unsigned rk = 0; rk < 3u; ++rk)
                for (uint32_t i = 0; i < in.k; ++i) {
                    live.id(rk, r, i) = 1u;
                    live.val(rk, r, i) = 1.0f;
                }
        }
    }
    unsigned baseflags = 0;
    run_v8(live, k_out, ordered, base, baseflags);

    CHECK(candout.ids.size() == y22out.ids.size());
    for (uint32_t r = 0; r < in.rows; ++r) {
        const bool is_live = (r % kDspine2Block) < eff_depth;
        if (!is_live) {
            CHECK(untouched(y22out, r, 0xDEADBEEFu));
            CHECK(untouched(candout, r, 0xDEADBEEFu));
            ++dead_rows;
            continue;
        }
        ++live_rows;
        if (ordered) {
            CHECK(same_words(candout, y22out, r));
            CHECK(same_words(candout, base, r));
            CHECK(candflags == baseflags);
            if (in.k == 16u && k_out == 16u && row_is_fast_eligible(in, r))
                CHECK(row_is_sorted(candout, r));
        } else {
            CHECK(same_words(candout, y22out, r));
            CHECK(same_multiset_row(candout, base, r));
            CHECK(candflags == baseflags);
        }
    }
    ++cases;
}

int main() {
    // Fixed-width spine shapes: slots 1..8 -> rows bs*7; explicit 1,7,8, padding 15.
    for (uint32_t bs = 1; bs <= 8; ++bs) {
        const uint32_t rows = bs * 7u;
        for (unsigned pat = 0; pat < 8; ++pat) {
            Input in(rows, 16u);
            uint32_t forced = rows > 2 ? 2u : 0u;
            fill(in, pat, 0xD2850000ULL + bs * 17u + pat, forced);
            for (bool ordered : {true, false}) {
                for (uint32_t d : {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 1000u})
                    compare_case(in, 16u, ordered, d);
            }
        }
    }
    for (uint32_t rows : {1u, 7u, 8u, 15u}) {
        for (unsigned pat = 0; pat < 8; ++pat) {
            Input in(rows, 16u);
            fill(in, pat, 0x5160ULL + rows * 23u + pat, rows > 1 ? rows - 1u : 0u);
            for (bool ordered : {true, false}) {
                for (uint32_t d : {0u, 1u, 3u, 7u, 8u, 9u, UINT32_MAX})
                    compare_case(in, 16u, ordered, d);
            }
        }
    }
    // Non-specialized shapes stay exact on both flags.
    struct Shape { uint32_t rows, k, out; };
    for (Shape s : {Shape{1, 21, 40}, Shape{2, 22, 64}, Shape{2, 22, 65}, Shape{2, 22, 66},
                    Shape{1, 65, 65}, Shape{1, 1024, 1024}, Shape{1, 1024, 1025},
                    Shape{3, 1024, 1024}, Shape{0, 16, 16}}) {
        for (unsigned pat = 0; pat < 6; ++pat) {
            Input in(s.rows, s.k);
            fill(in, pat, 0xABCD0000ULL + s.k * 13u + s.out + pat,
                 s.rows > 1 ? 1u : 0u);
            for (bool ordered : {true, false}) {
                for (uint32_t d : {0u, 1u, 3u, 8u, 9u, 1000u})
                    compare_case(in, s.out, ordered, d);
            }
        }
    }
    std::printf("PASS differential cases=%llu live_rows=%llu dead_rows=%llu\n",
                (unsigned long long)cases, (unsigned long long)live_rows,
                (unsigned long long)dead_rows);
    return 0;
}
