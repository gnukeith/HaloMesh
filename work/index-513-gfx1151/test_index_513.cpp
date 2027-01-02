#include "index_513_spec.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace idx513;

int g_cases = 0;
int g_diffs = 0;
size_t g_max_valid_reads = 0;
size_t g_last_reads = 0;
int g_error_cases = 0;

void fail(const std::string &label, const std::string &why) {
    ++g_diffs;
    std::printf("DIFF %s: %s\n", label.c_str(), why.c_str());
}

// Host emulation of the kernel's 256-thread / 8-wave radix cutoff and scatter
// with wave32 ballot masks. It validates the CTA layout independently of radix_select_ids.
std::vector<uint32_t> wave_select_ids(const std::vector<uint32_t> &keys, unsigned limit) {
    constexpr unsigned threads = 256, waves = 8;
    const unsigned width = static_cast<unsigned>(keys.size());
    uint32_t prefix = 0, rank = width > limit ? limit : 0;
    const unsigned items = (width + threads - 1) / threads;
    for (int sh = 24; sh >= 0 && rank; sh -= 8) {
        const uint32_t shift = static_cast<uint32_t>(sh);
        uint32_t bins[waves][256] = {};
        for (unsigned w = 0; w < waves; ++w) {
            for (unsigned j = 0; j < items; ++j) {
                for (unsigned lane = 0; lane < 32; ++lane) {
                    const unsigned i = w * items * 32 + (j << 5) + lane;
                    if (i >= width) continue;
                    const uint32_t k = keys[i];
                    if (matches(k, prefix, shift)) ++bins[w][(k >> shift) & 255u];
                }
            }
        }
        uint32_t own[256] = {};
        for (unsigned b = 0; b < 256; ++b)
            for (unsigned w = 0; w < waves; ++w) own[b] += bins[w][b];
        uint32_t acc = 0;
        bool found = false;
        for (int b = 255; b >= 0; --b) {
            const uint32_t c = own[b];
            if (acc + c >= rank) {
                Cutoff next = select_bin(prefix | (uint32_t(b) << shift), rank - acc, c);
                prefix = next.key;
                rank = next.rank;
                found = true;
                break;
            }
            acc += c;
        }
        if (!found) {
            prefix = 0;
            rank = 0;
        }
    }
    uint32_t totals[waves] = {};
    for (unsigned w = 0; w < waves; ++w) {
        uint32_t above = 0, ties = 0;
        for (unsigned j = 0; j < items; ++j) {
            for (unsigned lane = 0; lane < 32; ++lane) {
                const unsigned i = w * items * 32 + (j << 5) + lane;
                const uint32_t k = i < width ? keys[i] : 0u;
                if (k > prefix) ++above;
                if (k && k == prefix) ++ties;
            }
        }
        totals[w] = wave_winners(above, ties, rank);
    }
    uint32_t packed = 0;
    for (unsigned w = 0; w < waves; ++w) packed += totals[w];
    const uint32_t total = kept_before(packed, rank);
    std::vector<uint32_t> out(total, 0);
    for (unsigned w = 0; w < waves; ++w) {
        uint32_t prior = 0;
        for (unsigned p = 0; p < w; ++p) prior += totals[p];
        uint32_t dst = kept_before(prior, rank), seen = prior >> 16;
        for (unsigned j = 0; j < items; ++j) {
            uint32_t k[32] = {};
            bool tied[32] = {};
            uint32_t ties_mask = 0, picks = 0;
            for (unsigned lane = 0; lane < 32; ++lane) {
                const unsigned i = w * items * 32 + (j << 5) + lane;
                k[lane] = i < width ? keys[i] : 0u;
                tied[lane] = k[lane] && k[lane] == prefix;
                if (tied[lane]) ties_mask |= 1u << lane;
            }
            for (unsigned lane = 0; lane < 32; ++lane) {
                const uint32_t lower = (1u << lane) - 1u;
                const bool keep =
                    k[lane] > prefix ||
                    (tied[lane] && seen + __builtin_popcount(ties_mask & lower) < rank);
                if (keep) picks |= 1u << lane;
            }
            for (unsigned lane = 0; lane < 32; ++lane) {
                const bool keep = (picks >> lane) & 1u;
                if (keep) {
                    const uint32_t lower = (1u << lane) - 1u;
                    const uint32_t slot = dst + __builtin_popcount(picks & lower);
                    out[slot] = w * items * 32 + (j << 5) + lane;
                }
            }
            seen += __builtin_popcount(ties_mask);
            dst += __builtin_popcount(picks);
        }
    }
    return out;
}

void test_wave_layout() {
    const uint64_t seed = 0x5eedull;
    for (unsigned width : {0u, 1u, 31u, 32u, 33u, 255u, 257u, 1024u, 2048u, 2049u, 4096u,
                           4104u, 16385u, 32768u}) {
        std::vector<uint32_t> keys(width);
        for (unsigned mode = 0; mode < 4; ++mode) {
            for (unsigned i = 0; i < width; ++i) {
                uint64_t h = splitmix64(seed ^ (uint64_t(width) << 20) ^ (mode << 8) ^ i);
                if (mode == 0) keys[i] = 0;
                else if (mode == 1) keys[i] = 0x80000000u;
                else if (mode == 2) keys[i] = (i % 7 == 0) ? 0u : 0x90000000u + (i % 5);
                else keys[i] = (h & 3) ? static_cast<uint32_t>(h) : ((h & 4) ? 0u : 0xffffffffu);
            }
            for (unsigned limit : {512u, 513u, 2048u}) {
                const auto want_ids = radix_select_ids(keys, limit);
                std::vector<uint32_t> want;
                for (uint32_t id : want_ids)
                    if (id != kPad) want.push_back(id);
                const auto got = wave_select_ids(keys, limit);
                ++g_cases;
                if (got != want)
                    fail("wave_layout_w" + std::to_string(width) + "_mode" +
                             std::to_string(mode) + "_l" + std::to_string(limit),
                         "wave scatter differs from production radix");
            }
        }
    }
}

struct CaseStats {
    size_t reads = 0;
    uint32_t error = 0;
    bool full_scan = false;
};

CaseStats run_case(const std::string &label, const std::vector<float> &scores, unsigned n,
                   unsigned len, bool expect_sorted = true) {
    ++g_cases;
    std::string why;
    const Result prod = production_reference_dense(scores.data(), n, len);
    if (!verify_format(prod, n, &why)) fail(label, "production format: " + why);

    const ModelResult model = shortlist_model_dense(scores.data(), n, len);
    if (!exact_equal(prod, model.result, &why))
        fail(label, "model vs production: " + why + " (" + describe_result(prod) + " vs " +
                        describe_result(model.result) + ")");
    if (!verify_format(model.result, n, &why)) fail(label, "model format: " + why);
    if (!model.used_full_scan && model.score_reads > kShortlistKeys)
        fail(label, "model reads exceeded 4104: " + std::to_string(model.score_reads));
    if (model.used_full_scan && model.result.error == kOk)
        fail(label, "full scan without an error");
    if (!model.used_full_scan && model.score_reads > g_max_valid_reads)
        g_max_valid_reads = model.score_reads;

    if (expect_sorted && len <= n) {
        const SortedResult sorted = a09_sorted_reference_dense(scores.data(), n, len);
        if (!exact_equal(prod, sorted, &why))
            fail(label, "A09 sorted vs production: " + why);
    }
    if (prod.error != kOk) ++g_error_cases;
    g_last_reads = model.score_reads;
    return {model.score_reads, prod.error, model.used_full_scan};
}

void expect_true(bool ok, const std::string &label, const std::string &why) {
    if (!ok) fail(label, why);
}

void make_mixed(std::vector<float> &x, uint64_t seed) { fill_mixed_finite(x, seed); }

void test_parity_checker_self_check() {
    std::vector<float> x(1000);
    fill_ties(x, 7);
    const Result base = production_reference_dense(x.data(), unsigned(x.size()), unsigned(x.size()));
    const ModelResult model = shortlist_model_dense(x.data(), unsigned(x.size()), unsigned(x.size()));
    std::string why;
    expect_true(exact_equal(base, model.result, &why), "self_check", "equal results rejected");
    Result flipped = model.result;
    flipped.positions[10] = flipped.positions[10] == 999 ? 998 : 999;
    expect_true(!exact_equal(base, flipped, &why), "self_check", "token mismatch not caught");
    flipped = model.result;
    flipped.block_ids[3] = flipped.block_ids[3] == 124 ? 123 : 124;
    expect_true(!exact_equal(base, flipped, &why), "self_check", "block mismatch not caught");
    flipped = model.result;
    flipped.error = kNonfinite;
    expect_true(!exact_equal(base, flipped, &why), "self_check", "error mismatch not caught");
    Result unsorted = base;
    std::swap(unsorted.positions[0], unsorted.positions[1]);
    expect_true(!verify_format(unsorted, unsigned(x.size()), &why), "self_check",
                "unsorted tokens not caught");
}

void test_small_boundaries() {
    for (unsigned n : {1u, 2u, 7u, 8u, 9u, 63u, 64u, 511u, 512u, 513u, 1023u, 1024u, 1025u,
                       4095u, 4096u, 4097u, 16383u, 16384u, 16385u}) {
        std::vector<float> x(n);
        fill_zero_signs(x);
        run_case("small_zero_n" + std::to_string(n), x, n, n);
        fill_ties(x, 0x51u + n);
        run_case("small_tie_n" + std::to_string(n), x, n, n);
        make_mixed(x, 0x77u + n);
        for (unsigned len : {0u, 1u, n / 2, n}) {
            if (len > n) continue;
            run_case("small_mixed_n" + std::to_string(n) + "_l" + std::to_string(len), x, n, len);
        }
        fill_neg_inf(x);
        run_case("small_neginf_n" + std::to_string(n), x, n, n);
    }
}

void test_large_shapes() {
    for (unsigned n : {409600u, 524288u}) {
        std::vector<float> x(n);
        const std::string tag = "N" + std::to_string(n);

        fill_zero_signs(x);
        auto z = run_case(tag + "_zero_signs", x, n, n);
        Result rz = production_reference_dense(x.data(), n, n);
        expect_true(z.error == kOk, tag + "_zero_signs", "unexpected error");
        bool tokens_ok = true;
        for (unsigned i = 0; i < kTopTokens; ++i)
            tokens_ok &= rz.positions[i] == static_cast<int32_t>(i);
        const unsigned blocks = (n + 7) / 8;
        bool blocks_ok = rz.block_ids[0] == 0 && rz.block_ids[kTopBlocks - 1] == blocks - 1;
        for (unsigned i = 1; i < kTopBlocks - 1; ++i)
            blocks_ok &= rz.block_ids[i] == i;
        expect_true(tokens_ok && blocks_ok, tag + "_zero_signs", "tie ordering mismatch");

        fill_neg_inf(x);
        auto ni = run_case(tag + "_neg_inf", x, n, n);
        Result rn = production_reference_dense(x.data(), n, n);
        bool neginf_ok = ni.error == kOk && rn.block_ids[0] == blocks - 1;
        for (unsigned i = 0; i < kTopTokens; ++i) neginf_ok &= rn.positions[i] == -1;
        for (unsigned i = 1; i < kTopBlocks; ++i) neginf_ok &= rn.block_ids[i] == kPad;
        expect_true(neginf_ok, tag + "_neg_inf", "pin or padding mismatch");

        fill_ties(x, 0x1234u + n);
        run_case(tag + "_ties", x, n, n);

        make_mixed(x, 0xabcdu + n);
        auto mx = run_case(tag + "_mixed", x, n, n);
        if (mx.error == kOk) {
            expect_true(!mx.full_scan && mx.reads <= kShortlistKeys, tag + "_mixed",
                        "valid row read bound");
            if (n % 8 == 0)
                expect_true(mx.reads == kShortlistKeys, tag + "_mixed",
                            "expected 4104 candidate reads");
        }

        fill_high_distinct_blocks(x);
        auto hi = run_case(tag + "_high_distinct_blocks", x, n, n);
        Result rh = production_reference_dense(x.data(), n, n);
        bool high_ok = hi.error == kOk;
        for (unsigned i = 0; i < kTopTokens; ++i)
            high_ok &= rh.positions[i] == static_cast<int32_t>(i * 8);
        expect_true(high_ok, tag + "_high_distinct_blocks", "adversarial witnesses lost");

        fill_block_ties(x);
        run_case(tag + "_block_ties", x, n, n);

        make_mixed(x, 0x5555u + n);
        set_special(x, n / 3, kPosInf);
        auto inf = run_case(tag + "_pos_inf", x, n, n);
        expect_true(inf.error == kNonfinite, tag + "_pos_inf", "expected HM_NONFINITE");

        make_mixed(x, 0x5556u + n);
        set_special(x, n / 5, kQuietNaN);
        auto qn = run_case(tag + "_quiet_nan", x, n, n);
        expect_true(qn.error == kNonfinite, tag + "_quiet_nan", "expected HM_NONFINITE");

        make_mixed(x, 0x5557u + n);
        set_special(x, (n - 1) / 8 * 8 + 3, kSignalingNaN);
        auto sn = run_case(tag + "_pin_signaling_nan", x, n, n);
        expect_true(sn.error == kNonfinite, tag + "_pin_signaling_nan", "expected HM_NONFINITE");
    }
}

void test_409603_edges() {
    const unsigned n = 409603u; // B=51201, pin=51200, trailing block has 3 tokens
    const unsigned blocks = (n + 7) / 8;
    std::vector<float> x(n);

    fill_neg_inf(x);
    x[n - 3] = 5.0f;
    x[n - 2] = 6.0f;
    x[n - 1] = 7.0f;
    auto tail = run_case("N409603_tail_high", x, n, n);
    Result rt = production_reference_dense(x.data(), n, n);
    bool tail_ok = tail.error == kOk && rt.block_ids[0] == blocks - 1;
    expect_true(tail_ok, "N409603_tail_high", "pin block missing");
    for (unsigned i = 0; i < 3; ++i)
        expect_true(rt.positions[i] == static_cast<int32_t>(n - 3 + i), "N409603_tail_high",
                    "tail token missing");
    for (unsigned i = 3; i < kTopTokens; ++i)
        expect_true(rt.positions[i] == -1, "N409603_tail_high", "padding mismatch");
    expect_true(tail.reads == 3, "N409603_tail_high",
                "expected pin-only 3 candidate reads, got " + std::to_string(tail.reads));

    make_mixed(x, 0x409603ull);
    for (unsigned len : {0u, 1u, 7u, 8u, 9u, 511u, 512u, 513u, 1023u, 1024u, 1025u, 16385u,
                         n - 8, n - 5, n}) {
        auto st = run_case("N409603_mixed_len" + std::to_string(len), x, n, len);
        if (len == n) expect_true(st.reads == 4099, "N409603_mixed_len_n",
                                 "expected 4099 reads, got " + std::to_string(st.reads));
    }

    // Reachable NaN beyond len must not reject; reachable NaN must reject.
    make_mixed(x, 0x409604ull);
    const unsigned short_len = 409303u; // 409303 % 8 = 7
    set_special(x, short_len + 11, kQuietNaN);
    set_special(x, n - 1, kPosInf);
    auto beyond = run_case("N409603_nan_beyond_len", x, n, short_len);
    expect_true(beyond.error == kOk, "N409603_nan_beyond_len", "unreachable NaN rejected");
    expect_true(beyond.reads <= kShortlistKeys, "N409603_nan_beyond_len", "read bound");

    make_mixed(x, 0x409605ull);
    set_special(x, short_len - 1, kNegSignalingNaN);
    auto inside = run_case("N409603_neg_snan_inside", x, n, short_len);
    expect_true(inside.error == kNonfinite, "N409603_neg_snan_inside",
                "expected HM_NONFINITE");

    // len > n: production rejects HM_INVALID_ARGUMENT, output behaves as len=n.
    make_mixed(x, 0x409606ull);
    auto over = run_case("N409603_len_gt_n", x, n, n + 5, false);
    expect_true(over.error == kInvalidArgument, "N409603_len_gt_n",
                "expected HM_INVALID_ARGUMENT");

    // Every special nonfinite pattern at token 0 and in the pin block.
    for (uint32_t pat : {kPosInf, kQuietNaN, kSignalingNaN, kNegQuietNaN, kNegSignalingNaN,
                         kAllOnesNaN}) {
        make_mixed(x, 0x409700ull + pat);
        set_special(x, 0, pat);
        auto a = run_case("N409603_special_first_" + std::to_string(pat), x, n, n);
        expect_true(a.error == kNonfinite, "special_first",
                    "expected HM_NONFINITE for pattern " + std::to_string(pat));

        make_mixed(x, 0x409800ull + pat);
        set_special(x, n - 2, pat);
        auto b = run_case("N409603_special_pin_" + std::to_string(pat), x, n, n);
        expect_true(b.error == kNonfinite, "special_pin",
                    "expected HM_NONFINITE for pattern " + std::to_string(pat));
    }
}

void test_random_small() {
    for (unsigned t = 0; t < 128; ++t) {
        uint64_t h = splitmix64(0x9000ull + t);
        const unsigned n = 1 + static_cast<unsigned>(h % 2500);
        const unsigned len = static_cast<unsigned>((h >> 32) % (n + 1));
        std::vector<float> x(n);
        const unsigned mode = static_cast<unsigned>((h >> 48) % 5);
        if (mode == 0) fill_zero_signs(x);
        else if (mode == 1) fill_neg_inf(x);
        else if (mode == 2) fill_ties(x, h);
        else make_mixed(x, h);
        if (mode == 3 && len > 1 && (h & 1)) set_special(x, len / 2, kQuietNaN);
        if (mode == 4 && len > 0 && ((h >> 8) & 3) == 0) set_special(x, len - 1, kSignalingNaN);
        auto st = run_case("random_" + std::to_string(t), x, n, len);
        if (st.error == kOk && !st.full_scan)
            expect_true(st.reads <= kShortlistKeys, "random", "read bound");
    }
}

} // namespace

int main() {
    test_parity_checker_self_check();
    test_wave_layout();
    test_small_boundaries();
    test_large_shapes();
    test_409603_edges();
    test_random_small();
    std::printf("SUMMARY cases=%d diffs=%d error_cases=%d max_valid_reads=%zu last_reads=%zu\n",
                g_cases, g_diffs, g_error_cases, g_max_valid_reads, g_last_reads);
    return g_diffs == 0 ? 0 : 1;
}
