#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <strings.h>
#include <utility>
#include <vector>

constexpr int kDspine2Block = 8;
constexpr uint32_t kDspine2Pass1TopK = 1024;

static unsigned wipe_calls;
static unsigned long wipe_bytes;
static unsigned wipe_384;
static unsigned long wipe_nonzero;
static bool fail_new;
static unsigned long fail_size;
static unsigned long fail_seen;

extern "C" void __real_explicit_bzero(void *p, size_t n);
extern "C" void __wrap_explicit_bzero(void *p, size_t n) {
    __real_explicit_bzero(p, n);
    ++wipe_calls;
    wipe_bytes += n;
    if (n == 384) ++wipe_384;
    const volatile unsigned char *q = static_cast<const volatile unsigned char *>(p);
    for (size_t i = 0; i < n; ++i)
        if (q[i]) ++wipe_nonzero;
}
extern "C" void *__real__Znwm(size_t n);
extern "C" void *__wrap__Znwm(size_t n) {
    if (fail_new && n == fail_size) {
        fail_new = false;
        ++fail_seen;
        throw std::bad_alloc();
    }
    return __real__Znwm(n);
}

namespace cand {
#include "cand.inc"
}
namespace v8 {
#include "v8.inc"
}

static void check(bool ok, const char *what) {
    if (!ok) {
        std::fprintf(stderr,
                     "CHECK failed: %s (calls=%u bytes=%lu w384=%u nonzero=%lu failseen=%lu)\n",
                     what, wipe_calls, wipe_bytes, wipe_384, wipe_nonzero, fail_seen);
        std::exit(1);
    }
}
#define CHECK(x) check((x), #x)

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
static void reset_wipes() {
    wipe_calls = 0;
    wipe_bytes = 0;
    wipe_384 = 0;
    wipe_nonzero = 0;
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
    float &val(unsigned rk, uint32_t r, uint32_t i) {
        return vals[size_t(rk) * rows * k + size_t(r) * k + i];
    }
    uint32_t id(unsigned rk, uint32_t r, uint32_t i) const {
        return ids[size_t(rk) * rows * k + size_t(r) * k + i];
    }
    float val(unsigned rk, uint32_t r, uint32_t i) const {
        return vals[size_t(rk) * rows * k + size_t(r) * k + i];
    }
};

static void fill_valid(Input &in, uint64_t seed) {
    for (size_t q = 0; q < in.ids.size(); ++q) {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        uint64_t u = seed * 0x2545F4914F6CDD1DULL;
        in.ids[q] = uint32_t(u % 120000u);
        in.vals[q] = float(int((u >> 17) % 2001u) - 1000) * 0.01f;
    }
}

static void call_cand(const Input &in, uint32_t k_out, bool ordered, uint32_t depth,
                      std::vector<uint32_t> &oids, std::vector<float> &ovals) {
    cand::dspine2_merge_topk(in.ids.data(), in.vals.data(), in.rows, in.k, k_out, oids.data(),
                             ovals.data(), ordered, depth);
}

static void expect_ordered_live(const Input &in, uint32_t k_out, uint32_t depth,
                                const std::vector<uint32_t> &oid,
                                const std::vector<float> &oval, uint32_t written_rows) {
    const uint32_t eff = std::min<uint32_t>(depth, kDspine2Block);
    Input live = in;
    for (uint32_t r = 0; r < in.rows; ++r) {
        if (depth != 0 && r % kDspine2Block >= eff)
            for (unsigned rk = 0; rk < 3u; ++rk)
                for (uint32_t i = 0; i < in.k; ++i) {
                    live.id(rk, r, i) = 1u;
                    live.val(rk, r, i) = 1.0f;
                }
    }
    std::vector<uint32_t> rid(size_t(in.rows) * k_out);
    std::vector<float> rval(size_t(in.rows) * k_out);
    v8::dspine2_merge_topk(live.ids.data(), live.vals.data(), in.rows, in.k, k_out, rid.data(),
                           rval.data(), true);
    for (uint32_t r = 0; r < in.rows; ++r) {
        const size_t off = size_t(r) * k_out;
        const bool live_row = depth != 0 && r % kDspine2Block < eff;
        if (!live_row) {
            for (uint32_t i = 0; i < k_out; ++i) {
                CHECK(oid[off + i] == 0xDEADBEEFu);
                CHECK(bits(oval[off + i]) == 0xDEADBEEFu);
            }
        } else if (r < written_rows) {
            for (uint32_t i = 0; i < k_out; ++i) {
                CHECK(oid[off + i] == rid[off + i]);
                CHECK(bits(oval[off + i]) == bits(rval[off + i]));
            }
        }
    }
}

int main() {
    // 1. Ordered width16 fast path: one 384 B stack wipe, zero-filled, exact output.
    {
        Input in(7, 16);
        fill_valid(in, 0x123456789ULL);
        std::vector<uint32_t> oid(7 * 16, 0xDEADBEEFu);
        std::vector<float> oval(7 * 16, fp(0xDEADBEEFu));
        reset_wipes();
        call_cand(in, 16, true, 8, oid, oval);
        CHECK(wipe_calls == 1 && wipe_bytes == 384 && wipe_384 == 1 && wipe_nonzero == 0);
        expect_ordered_live(in, 16, 8, oid, oval, in.rows);
        std::puts("PASS fast normal: 1 wipe x 384 B, all zero, exact output");
    }
    // 2. Depth 0 returns before guard/scratch: untouched output, no wipe.
    {
        Input in(7, 16);
        fill_valid(in, 0x2222ULL);
        std::vector<uint32_t> oid(7 * 16, 0xDEADBEEFu);
        std::vector<float> oval(7 * 16, fp(0xDEADBEEFu));
        reset_wipes();
        call_cand(in, 16, true, 0, oid, oval);
        CHECK(wipe_calls == 0 && wipe_nonzero == 0);
        for (uint32_t x : oid) CHECK(x == 0xDEADBEEFu);
        for (float v : oval) CHECK(bits(v) == 0xDEADBEEFu);
        std::puts("PASS depth 0: untouched, no guard/scratch/wipe");
    }
    // 3. Systematic sentinel fallback: guard skips fast helper, generic exact, no fast wipe.
    {
        Input in(8, 16);
        fill_valid(in, 0x3333ULL);
        for (uint32_t r = 0; r < in.rows; ++r)
            for (unsigned rk = 0; rk < 3u; ++rk)
                for (uint32_t i = 0; i < 16; ++i) {
                    in.id(rk, r, i) = UINT32_MAX;
                    in.val(rk, r, i) = -INFINITY;
                }
        std::vector<uint32_t> oid(8 * 16, 0xDEADBEEFu);
        std::vector<float> oval(8 * 16, fp(0xDEADBEEFu));
        reset_wipes();
        call_cand(in, 16, true, 8, oid, oval);
        CHECK(wipe_384 == 0 && wipe_nonzero == 0);
        for (uint32_t r = 0; r < 8; ++r)
            for (uint32_t i = 0; i < 16; ++i) {
                CHECK(oid[r * 16 + i] == UINT32_MAX);
                CHECK(bits(oval[r * 16 + i]) == 0xff800000u);
            }
        std::puts("PASS systematic sentinel: guard rejects, generic exact, no fast wipe");
    }
    // 4. Row0 exception bad_alloc in fb.reserve: helper skipped, TLS live words zero, retry exact.
    {
        Input in(8, 16);
        fill_valid(in, 0x4444ULL);
        in.id(2, 0, 4) = 0x80000001u; // row0 interior high-id triggers guard reject
        std::vector<uint32_t> oid(8 * 16, 0xDEADBEEFu);
        std::vector<float> oval(8 * 16, fp(0xDEADBEEFu));
        reset_wipes();
        fail_new = true;
        fail_size = 384; // fb.reserve(48 Entry) after TLS keys populated with 36 entries
        fail_seen = 0;
        bool thrown = false;
        try {
            call_cand(in, 16, true, 8, oid, oval);
        } catch (const std::bad_alloc &) {
            thrown = true;
        }
        fail_new = false;
        CHECK(thrown && fail_seen == 1);
        CHECK(wipe_384 == 0 && wipe_nonzero == 0);
        for (uint32_t x : oid) CHECK(x == 0xDEADBEEFu);
        for (float v : oval) CHECK(bits(v) == 0xDEADBEEFu);
        reset_wipes();
        call_cand(in, 16, true, 8, oid, oval);
        CHECK(wipe_calls >= 1 && wipe_nonzero == 0);
        expect_ordered_live(in, 16, 8, oid, oval, in.rows);
        std::puts("PASS row0 fallback bad_alloc: no fast scratch, TLS live words zero, retry exact");
    }
    // 5. Later-row exception: helper writes/wipes 384 B, then generic bad_alloc unwinds clean.
    {
        Input in(8, 16);
        fill_valid(in, 0x5555ULL);
        in.id(2, 2, 15) = 0x80000001u; // row2 last-scanned high-id after helper rows 0..1
        std::vector<uint32_t> oid(8 * 16, 0xDEADBEEFu);
        std::vector<float> oval(8 * 16, fp(0xDEADBEEFu));
        reset_wipes();
        fail_new = true;
        fail_size = 384; // fb.reserve(48 Entry) after TLS keys filled with 47 entries
        fail_seen = 0;
        bool thrown = false;
        try {
            call_cand(in, 16, true, 8, oid, oval);
        } catch (const std::bad_alloc &) {
            thrown = true;
        }
        fail_new = false;
        CHECK(thrown && fail_seen == 1);
        CHECK(wipe_384 == 1 && wipe_nonzero == 0);
        CHECK(wipe_calls >= 2 && wipe_bytes >= 384 + 47 * 8);
        expect_ordered_live(in, 16, 8, oid, oval, 2);
        for (uint32_t r = 2; r < 8; ++r)
            for (uint32_t i = 0; i < 16; ++i) {
                CHECK(oid[r * 16 + i] == 0xDEADBEEFu);
                CHECK(bits(oval[r * 16 + i]) == 0xDEADBEEFu);
            }
        reset_wipes();
        call_cand(in, 16, true, 8, oid, oval);
        CHECK(wipe_384 >= 1 && wipe_nonzero == 0);
        expect_ordered_live(in, 16, 8, oid, oval, in.rows);
        std::puts("PASS later-row fallback bad_alloc: stack+TLS live words zeroed, retry exact");
    }
    // 6. Partial fast rows + later fallback with depth skipping/padding, exact and clean.
    {
        Input in(22, 16);
        fill_valid(in, 0x6666ULL);
        in.id(1, 9, 7) = 0xfffffffeu;
        in.val(2, 5, 3) = fp(1u);
        in.id(0, 11, 0) = UINT32_MAX;
        in.val(0, 11, 0) = -INFINITY;
        std::vector<uint32_t> oid(22 * 16, 0xDEADBEEFu);
        std::vector<float> oval(22 * 16, fp(0xDEADBEEFu));
        for (uint32_t depth : {1u, 3u, 8u, 9u}) {
            std::fill(oid.begin(), oid.end(), 0xDEADBEEFu);
            std::fill(oval.begin(), oval.end(), fp(0xDEADBEEFu));
            reset_wipes();
            call_cand(in, 16, true, depth, oid, oval);
            CHECK(wipe_nonzero == 0);
            expect_ordered_live(in, 16, depth, oid, oval, in.rows);
        }
        std::puts("PASS partial fast + fallback + depth padding: all wipe bytes zero, exact");
    }
    // 7. Width 1024 ordered/unordered generic and Y22 unordered fast path clean and exact.
    {
        const uint32_t k = 1024, rows = 3;
        Input in(rows, k);
        for (size_t q = 0; q < in.ids.size(); ++q) {
            in.ids[q] = uint32_t(q % 120000u);
            in.vals[q] = 1.0f;
        }
        std::vector<uint32_t> oid(size_t(rows) * k, 0xDEADBEEFu);
        std::vector<float> oval(size_t(rows) * k, fp(0xDEADBEEFu));
        for (bool ordered : {false, true}) {
            reset_wipes();
            call_cand(in, k, ordered, 8, oid, oval);
            CHECK(wipe_calls >= 1 && wipe_nonzero == 0);
            std::vector<uint32_t> rid(size_t(rows) * k);
            std::vector<float> rval(size_t(rows) * k);
            v8::dspine2_merge_topk(in.ids.data(), in.vals.data(), rows, k, k, rid.data(),
                                   rval.data(), ordered);
            for (uint32_t r = 0; r < rows; ++r) {
                std::vector<std::pair<uint32_t, uint32_t>> got, want;
                for (uint32_t i = 0; i < k; ++i) {
                    got.push_back({oid[r * k + i], bits(oval[r * k + i])});
                    want.push_back({rid[r * k + i], bits(rval[r * k + i])});
                }
                if (!ordered) {
                    std::sort(got.begin(), got.end());
                    std::sort(want.begin(), want.end());
                }
                CHECK(got == want);
            }
        }
        std::puts("PASS width1024 ordered/unordered generic/selectors: zero wipe bytes, exact");
    }
    return 0;
}
