#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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
        std::fprintf(stderr, "CHECK failed: %s (calls=%u bytes=%lu w384=%u nonzero=%lu failseen=%lu)\n",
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
static void call_v8(const Input &in, uint32_t k_out, bool ordered,
                    std::vector<uint32_t> &oids, std::vector<float> &ovals) {
    v8::dspine2_merge_topk(in.ids.data(), in.vals.data(), in.rows, in.k, k_out, oids.data(),
                           ovals.data(), ordered);
}

static void check_output(const Input &in, uint32_t k_out, bool ordered, uint32_t depth,
                         const std::vector<uint32_t> &oid, const std::vector<float> &oval) {
    Input live = in;
    const uint32_t eff = std::min<uint32_t>(depth, kDspine2Block);
    if (depth == 0) {
        for (uint32_t r = 0; r < in.rows; ++r)
            for (uint32_t i = 0; i < k_out; ++i) {
                CHECK(oid[size_t(r) * k_out + i] == 0xDEADBEEFu);
                CHECK(bits(oval[size_t(r) * k_out + i]) == 0xDEADBEEFu);
            }
        return;
    }
    for (uint32_t r = 0; r < in.rows; ++r) {
        if (r % kDspine2Block >= eff)
            for (unsigned rk = 0; rk < 3u; ++rk)
                for (uint32_t i = 0; i < in.k; ++i) {
                    live.id(rk, r, i) = 1u;
                    live.val(rk, r, i) = 1.0f;
                }
    }
    std::vector<uint32_t> ref_ids(size_t(in.rows) * k_out, 0xDEADBEEFu);
    std::vector<float> ref_vals(size_t(in.rows) * k_out, fp(0xDEADBEEFu));
    call_v8(live, k_out, ordered, ref_ids, ref_vals);
    for (uint32_t r = 0; r < in.rows; ++r) {
        const bool live_row = r % kDspine2Block < eff;
        for (uint32_t i = 0; i < k_out; ++i) {
            const size_t pos = size_t(r) * k_out + i;
            if (!live_row) {
                CHECK(oid[pos] == 0xDEADBEEFu && bits(oval[pos]) == 0xDEADBEEFu);
            } else if (ordered) {
                CHECK(oid[pos] == ref_ids[pos] && bits(oval[pos]) == bits(ref_vals[pos]));
            } else {
                // Unordered is not compared here beyond exact self-consistency.
            }
        }
    }
}

int main() {
    // 1. Fast path: one stack wipe of exactly 384 B, all zero after wipe, exact output.
    {
        Input in(7, 16);
        fill_valid(in, 0x123456789ULL);
        std::vector<uint32_t> oid(7 * 16, 0xDEADBEEFu);
        std::vector<float> oval(7 * 16, fp(0xDEADBEEFu));
        reset_wipes();
        call_cand(in, 16, true, 8, oid, oval);
        CHECK(wipe_calls == 1 && wipe_bytes == 384 && wipe_384 == 1 && wipe_nonzero == 0);
        check_output(in, 16, true, 8, oid, oval);
        std::puts("PASS fast normal: 1 wipe x 384 B, all zero, exact output");
    }
    // 2. Depth 0 returns before any scratch is used: untouched output, no wipe.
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
        std::puts("PASS depth 0: untouched, no scratch wipe");
    }
    // 3. Fresh-thread fallback allocation failure: stack wiped before unwind, no leak.
    {
        Input in(8, 16);
        fill_valid(in, 0x3333ULL);
        in.id(2, 0, 4) = 0x80000001u; // force generic high-id fallback before any row output
        std::vector<uint32_t> oid(8 * 16, 0xDEADBEEFu);
        std::vector<float> oval(8 * 16, fp(0xDEADBEEFu));
        reset_wipes();
        fail_new = true;
        fail_size = 24576; // first TLS reserve (3072 uint64 keys)
        fail_seen = 0;
        bool thrown = false;
        try {
            call_cand(in, 16, true, 8, oid, oval);
        } catch (const std::bad_alloc &) {
            thrown = true;
        }
        fail_new = false;
        CHECK(thrown && fail_seen == 1);
        CHECK(wipe_calls == 1 && wipe_bytes == 384 && wipe_384 == 1 && wipe_nonzero == 0);
        // Output was not written before allocation happened.
        for (uint32_t r = 0; r < 8; ++r)
            for (uint32_t i = 0; i < 16; ++i) {
                CHECK(oid[r * 16 + i] == 0xDEADBEEFu);
                CHECK(bits(oval[r * 16 + i]) == 0xDEADBEEFu);
            }
        // Same input succeeds after the failed allocation.
        reset_wipes();
        call_cand(in, 16, true, 8, oid, oval);
        CHECK(wipe_384 >= 1 && wipe_nonzero == 0);
        check_output(in, 16, true, 8, oid, oval);
        std::puts("PASS fresh fallback bad_alloc unwind: stack wiped, all zero, retry exact");
    }
    // 4. High-id fallback bad_alloc after TLS keys have been populated.
    {
        Input in(8, 16);
        fill_valid(in, 0x4444ULL);
        in.id(2, 0, 15) = 0x80000001u; // last scanned entry triggers high-id after 47 keys
        std::vector<uint32_t> oid(8 * 16, 0xDEADBEEFu);
        std::vector<float> oval(8 * 16, fp(0xDEADBEEFu));
        reset_wipes();
        fail_new = true;
        fail_size = 384; // fb.reserve(48) Entry[48] = 384 B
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
        reset_wipes();
        call_cand(in, 16, true, 8, oid, oval);
        CHECK(wipe_384 >= 1 && wipe_nonzero == 0);
        check_output(in, 16, true, 8, oid, oval);
        std::puts("PASS high-id fallback bad_alloc: stack+TLS live words zeroed, retry exact");
    }
    // 5. Partial fast rows then fallback, with depth skipping and padding rows.
    {
        Input in(22, 16);
        fill_valid(in, 0x5555ULL);
        in.id(1, 9, 7) = 0xfffffffeu; // row 9 forces fallback after rows 0..8 handled fast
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
            CHECK(wipe_384 >= 1 && wipe_nonzero == 0);
            check_output(in, 16, true, depth, oid, oval);
        }
        std::puts("PASS partial fast + fallback + depth padding: stack+TLS words zeroed, exact");
    }
    // 6. Ordered generic path (k=1024) and unordered fast path stay clean and exact.
    {
        const uint32_t k = 1024, rows = 3;
        Input in(rows, k);
        for (size_t q = 0; q < in.ids.size(); ++q) {
            in.ids[q] = uint32_t(q % 120000u);
            in.vals[q] = 1.0f;
        }
        std::vector<uint32_t> oid(size_t(rows) * k, 0xDEADBEEFu);
        std::vector<float> oval(size_t(rows) * k, fp(0xDEADBEEFu));
        reset_wipes();
        call_cand(in, k, false, 8, oid, oval);
        CHECK(wipe_nonzero == 0 && wipe_calls >= 1);
        std::vector<uint32_t> ref_ids(size_t(rows) * k);
        std::vector<float> ref_vals(size_t(rows) * k);
        call_v8(in, k, false, ref_ids, ref_vals);
        for (uint32_t r = 0; r < rows; ++r) {
            std::vector<std::pair<uint32_t, uint32_t>> got, want;
            for (uint32_t i = 0; i < k; ++i) {
                got.push_back({oid[r * k + i], bits(oval[r * k + i])});
                want.push_back({ref_ids[r * k + i], bits(ref_vals[r * k + i])});
            }
            std::sort(got.begin(), got.end());
            std::sort(want.begin(), want.end());
            CHECK(got == want);
        }
        // Make row 1 all sentinels -> unordered fast stops at row 1; generic handles it.
        for (unsigned rk = 0; rk < 3u; ++rk)
            for (uint32_t j = 0; j < k; ++j) {
                in.id(rk, 1, j) = UINT32_MAX;
                in.val(rk, 1, j) = -INFINITY;
            }
        reset_wipes();
        call_cand(in, k, false, 8, oid, oval);
        CHECK(wipe_nonzero == 0);
        // Ordered k=1024 uses generic TLS path; inject bad_alloc in high-id fallback and
        // ensure the unwind still wipes live words.
        Input big(rows, k);
        for (size_t q = 0; q < big.ids.size(); ++q) {
            big.ids[q] = uint32_t(q % 120000u);
            big.vals[q] = 1.0f;
        }
        big.id(2, 0, 1023) = 0x80000001u;
        reset_wipes();
        fail_new = true;
        fail_size = 24576; // fb.reserve(3072) Entry[3072] = 24576 B
        fail_seen = 0;
        bool thrown = false;
        try {
            call_cand(big, k, true, 8, oid, oval);
        } catch (const std::bad_alloc &) {
            thrown = true;
        }
        fail_new = false;
        CHECK(thrown && fail_seen == 1 && wipe_nonzero == 0);
        reset_wipes();
        call_cand(big, k, true, 8, oid, oval);
        CHECK(wipe_nonzero == 0);
        check_output(big, k, true, 8, oid, oval);
        std::puts("PASS generic ordered/unordered cleanup, bad_alloc unwind, and exact retry");
    }
    return 0;
}
