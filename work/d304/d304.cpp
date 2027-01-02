// D304: connect the proven [T][5632] BF16 wide-read output to the first GDP
// projection for head0 x (704 rows: q 128 + k 3x128 + v 3x64) and conv channel 0.
// Conditional host proxy only; native/fused paths are refused (exit 2).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace d304 {

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using f32 = float;

constexpr unsigned D = 5632u;
constexpr unsigned NQK_HEADS = 40u, QK_HEAD_DIM = 128u;
constexpr unsigned NV_HEADS = 40u, V_HEAD_DIM = 64u;
constexpr unsigned HOUSEHOLDER = 3u, CONV_K = 4u;
constexpr unsigned Q_ROWS = QK_HEAD_DIM;                 // 128
constexpr unsigned K_ROWS = HOUSEHOLDER * QK_HEAD_DIM;   // 384
constexpr unsigned V_ROWS = HOUSEHOLDER * V_HEAD_DIM;    // 192
constexpr unsigned HEAD_ROWS = Q_ROWS + K_ROWS + V_ROWS; // 704
static_assert(D == 5632u && HEAD_ROWS == 704u && CONV_K == 4u, "declared shapes");

u64 checks = 0, fails = 0;
void ck(bool ok, const char *why) {
    ++checks;
    if (!ok) { ++fails; std::printf("FAIL %s\n", why); }
}

inline u32 fbits(f32 x) { u32 u; std::memcpy(&u, &x, 4); return u; }
inline f32 frombits(u32 u) { f32 x; std::memcpy(&x, &u, 4); return x; }
inline f32 expand(u16 b) { return frombits((u32)b << 16); }

u16 bf16_rne(f32 x) {
    u32 u = fbits(x);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u)
        return (u16)((u >> 16) | 0x0040u);
    const u32 lsb = (u >> 16) & 1u;
    return (u16)((u + 0x7fffu + lsb) >> 16);
}
u16 bf16_trunc(f32 x) { return (u16)(fbits(x) >> 16); }

u64 fnv_bytes(const void *p, size_t n) {
    const u8 *q = static_cast<const u8 *>(p);
    u64 h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= q[i]; h *= 1099511628211ull; }
    return h;
}
u64 fnv_u16(const std::vector<u16> &v) { return fnv_bytes(v.data(), v.size() * 2u); }

u64 splitmix64(u64 x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
u64 h4(u64 a, u64 b, u64 c, u64 d) {
    u64 h = 0x9e3779b97f4a7c15ull;
    h = splitmix64(h ^ a); h = splitmix64(h ^ b);
    h = splitmix64(h ^ c); h = splitmix64(h ^ d);
    return h;
}
// Deterministic finite BF16 values in ~[2^-9, 2^2) with both signs.
u16 gen_bf16(u64 a, u64 b, u64 c, u64 d) {
    const u64 h = h4(a, b, c, d);
    const u32 sign = (u32)((h >> 63) & 1u);
    const u32 exp = 121u + (u32)((h >> 4) % 6u);
    const u32 mant = (u32)((h >> 16) & 0x7fu);
    return (u16)((sign << 15) | (exp << 7) | mant);
}

struct Fixture {
    std::vector<u16> W; // packed head0 rows 0..703 + 2 guard rows + 16 guard words
    std::vector<u16> X; // T=2 tokens at stride D + guard words
    std::array<u16, CONV_K> taps{};
};

Fixture make_fixture() {
    Fixture f;
    f.W.assign(size_t(HEAD_ROWS + 2u) * D + 16u, 0x3f00u);
    for (unsigned r = 0; r < HEAD_ROWS; ++r)
        for (unsigned j = 0; j < D; ++j)
            f.W[size_t(r) * D + j] = gen_bf16(0x5731ull, r, j, 0u);
    for (unsigned r = HEAD_ROWS; r < HEAD_ROWS + 2u; ++r)
        for (unsigned j = 0; j < D; ++j)
            f.W[size_t(r) * D + j] = (j & 1u) ? 0x4000u : 0x3f80u;
    f.X.assign(size_t(2u) * D + 64u, 0x3f00u);
    for (unsigned t = 0; t < 2u; ++t)
        for (unsigned j = 0; j < D; ++j)
            f.X[size_t(t) * D + j] = gen_bf16(0x58a7ull, t, j, 0u);
    for (size_t k = size_t(2u) * D; k < f.X.size(); ++k)
        f.X[k] = (k & 1u) ? 0x4000u : 0x3f80u;
    for (unsigned i = 0; i < CONV_K; ++i) f.taps[i] = gen_bf16(0x7a95ull, i, 0u, 0u);
    return f;
}

struct ProjOut {
    std::vector<f32> fp;
    std::vector<u16> bf;
};

// tile == 0: serial ascending j. tile > 0: per-tile FP32 partials, summed in
// tile order (optional BF16 cast of each tile partial). Strict FP flags keep
// every add/mul separate (no FMA, no reassociation).
ProjOut project_rows(const u16 *w, unsigned rows, size_t w_row_stride,
                     const u16 *x, unsigned tile, bool tile_cast, bool trunc_cast) {
    ProjOut o;
    o.fp.resize(rows);
    o.bf.resize(rows);
    for (unsigned i = 0; i < rows; ++i) {
        const u16 *wr = w + size_t(i) * w_row_stride;
        f32 acc = 0.f;
        if (tile == 0u) {
            for (unsigned j = 0; j < D; ++j)
                acc = acc + expand(wr[j]) * expand(x[j]);
        } else {
            for (unsigned j0 = 0; j0 < D; j0 += tile) {
                const unsigned j1 = std::min(D, j0 + tile);
                f32 part = 0.f;
                for (unsigned j = j0; j < j1; ++j)
                    part = part + expand(wr[j]) * expand(x[j]);
                if (tile_cast) part = expand(bf16_rne(part));
                acc = acc + part;
            }
        }
        o.fp[i] = acc;
        o.bf[i] = trunc_cast ? bf16_trunc(acc) : bf16_rne(acc);
    }
    return o;
}

ProjOut project_head0(const u16 *w, size_t w_row_stride, const u16 *x,
                      unsigned tile, bool tile_cast = false, bool trunc_cast = false) {
    return project_rows(w, HEAD_ROWS, w_row_stride, x, tile, tile_cast, trunc_cast);
}

struct Conv0 { f32 u, silu; u16 narrow; };
Conv0 conv0(const std::array<f32, HOUSEHOLDER> &past, f32 cur,
            const std::array<u16, CONV_K> &taps) {
    f32 u = 0.f;
    for (unsigned t = 0; t < HOUSEHOLDER; ++t) u = u + past[t] * expand(taps[t]);
    u = u + cur * expand(taps[3]);
    const f32 sig = (f32)(1.0 / (1.0 + std::exp(-(double)u)));
    const f32 silu = u * sig;
    return Conv0{u, silu, bf16_rne(silu)};
}

struct UDiff { size_t count = 0, first = 0; u16 a = 0, b = 0; };
UDiff diff_u16(const std::vector<u16> &x, const std::vector<u16> &y) {
    UDiff d;
    const size_t n = std::min(x.size(), y.size());
    for (size_t i = 0; i < n; ++i)
        if (x[i] != y[i]) { if (!d.count) { d.first = i; d.a = x[i]; d.b = y[i]; } ++d.count; }
    d.count += x.size() > y.size() ? x.size() - y.size() : y.size() - x.size();
    return d;
}
struct FDiff { size_t count = 0, first = 0; u32 a = 0, b = 0; };
FDiff diff_f32(const std::vector<f32> &x, const std::vector<f32> &y) {
    FDiff d;
    const size_t n = std::min(x.size(), y.size());
    for (size_t i = 0; i < n; ++i)
        if (fbits(x[i]) != fbits(y[i])) {
            if (!d.count) { d.first = i; d.a = fbits(x[i]); d.b = fbits(y[i]); }
            ++d.count;
        }
    d.count += x.size() > y.size() ? x.size() - y.size() : y.size() - x.size();
    return d;
}

u16 other_bf16(u16 old) { return old == 0x3f80u ? 0x3f00u : 0x3f80u; }

// Raw loader: exact [T][5632] BF16 little-endian words, finite, optional FNV.
int run_raw(const char *path, unsigned T, bool have_expect, u64 expect_fnv) {
    if (T != 1u && T != 2u) {
        std::printf("REFUSED raw_T_unsupported T=%u allowed=1,2\n", T);
        return 2;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) { std::printf("REFUSED raw_open_failed path=%s\n", path); return 2; }
    std::vector<u8> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const size_t want = size_t(T) * D * 2u;
    if (bytes.size() != want) {
        std::printf("REFUSED layout_size_mismatch T=%u expected_bytes=%zu got_bytes=%zu\n",
                    T, want, bytes.size());
        return 2;
    }
    const u64 got_fnv = fnv_bytes(bytes.data(), bytes.size());
    if (have_expect && got_fnv != expect_fnv) {
        std::printf("REFUSED fnv_mismatch expected=%016llx got=%016llx\n",
                    (unsigned long long)expect_fnv, (unsigned long long)got_fnv);
        return 2;
    }
    std::vector<u16> X(size_t(T) * D);
    std::memcpy(X.data(), bytes.data(), bytes.size());
    for (u16 b : X) {
        const f32 v = expand(b);
        if (!std::isfinite(v)) {
            std::printf("REFUSED nonfinite_normed_word bits=%04x\n", b);
            return 2;
        }
    }
    Fixture f = make_fixture();
    std::printf("RAW_LOADED path=%s T=%u bytes=%zu fnv=%016llx layout=[T][%u]bf16 token_major=1\n",
                path, T, bytes.size(), (unsigned long long)got_fnv, D);
    std::printf("CONDITIONAL_PROXY eager_linear_input_equals_normed=1 weight_pack=declared_head0_rows "
                "projection=d245_ordered_fp32_dot_single_bf16_cast\n");
    for (unsigned t = 0; t < T; ++t) {
        const ProjOut p = project_head0(f.W.data(), D, X.data() + size_t(t) * D, 0u);
        std::array<f32, HOUSEHOLDER> past{};
        if (t == 1u) {
            const ProjOut p0 = project_head0(f.W.data(), D, X.data(), 0u);
            past = {0.f, 0.f, expand(p0.bf[0])};
        }
        const Conv0 c = conv0(past, expand(p.bf[0]), f.taps);
        std::printf("RAW_PROXY T=%u token=%u head0_x_fnv=%016llx row0_bf=%04x conv0_u=%08x "
                    "conv0_silu=%08x conv0_narrow=%04x\n",
                    T, t, (unsigned long long)fnv_u16(p.bf), p.bf[0], fbits(c.u),
                    fbits(c.silu), c.narrow);
    }
    std::printf("RESULT: PASS checks=1 failures=0 (raw layout/FNV accepted; conditional proxy only)\n");
    return 0;
}

} // namespace d304

using namespace d304;

int main(int argc, char **argv) {
    std::string mode = "proxy";
    const char *raw_path = nullptr;
    unsigned raw_T = 0u;
    bool have_expect = false;
    u64 expect_fnv = 0;
    const char *write_raw = nullptr;
    unsigned write_T = 1u;
    std::string oracle_dir = ".";

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char *what) -> const char * {
            if (i + 1 >= argc) {
                std::printf("REFUSED missing_argument %s\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--mode") mode = need("--mode");
        else if (a == "--normed-raw") raw_path = need("--normed-raw");
        else if (a == "--T") raw_T = (unsigned)std::strtoul(need("--T"), nullptr, 10);
        else if (a == "--expect-fnv") { expect_fnv = std::strtoull(need("--expect-fnv"), nullptr, 16); have_expect = true; }
        else if (a == "--write-raw") write_raw = need("--write-raw");
        else if (a == "--write-T") write_T = (unsigned)std::strtoul(need("--write-T"), nullptr, 10);
        else if (a == "--oracle-dir") oracle_dir = need("--oracle-dir");
        else { std::printf("REFUSED unknown_argument %s\n", a.c_str()); return 2; }
    }

    if (mode == "fused") {
        std::printf("UNSUPPORTED earliest=gdp_fused_mxfp8_linear_input_consumer_absent "
                    "source=official-model.txt:80,524-528;official-wide_residual.txt:84-112,529-576\n");
        std::printf("UNSUPPORTED detail=fused_wqkv_gate_packing_and_quantized_activation_cast_unpinned; "
                    "separate_wq_wk_wv_rows_declared_by_M_and_headers\n");
        return 2;
    }
    if (mode == "native") {
        std::printf("UNSUPPORTED earliest=gdp_projection_body_absent "
                    "source=official-model.txt:80,524-528\n");
        std::printf("UNSUPPORTED detail=accumulation_order_tile_fma_and_cast_placement_unpinned; "
                    "d245_ordered_fp32_dot_single_bf16_cast_is_host_proxy_only\n");
        std::printf("UNSUPPORTED next=conv_4tap_orientation_and_silu_narrow_unpinned; "
                    "native_checkpoint_not_supplied_and_not_loaded\n");
        return 2;
    }
    if (mode != "proxy") {
        std::printf("REFUSED mode_unknown mode=%s\n", mode.c_str());
        return 2;
    }
    if (raw_path) return run_raw(raw_path, raw_T, have_expect, expect_fnv);

    if (write_raw) {
        if (write_T != 1u && write_T != 2u) {
            std::printf("REFUSED write_T_unsupported T=%u\n", write_T);
            return 2;
        }
        Fixture f = make_fixture();
        const size_t n = size_t(write_T) * D * 2u;
        std::ofstream out(write_raw, std::ios::binary);
        if (!out) { std::printf("REFUSED raw_write_open_failed path=%s\n", write_raw); return 2; }
        out.write(reinterpret_cast<const char *>(f.X.data()), (std::streamsize)n);
        out.close();
        if (!out) { std::printf("REFUSED raw_write_failed path=%s\n", write_raw); return 2; }
        std::printf("RAW_WRITE path=%s T=%u bytes=%zu fnv=%016llx\n",
                    write_raw, write_T, n,
                    (unsigned long long)fnv_bytes(f.X.data(), n));
        return 0;
    }

    std::printf("ENV lane=work/d304 lock=7 core=7 strict_fp dev_cpu_only no_device_claim\n");
    std::printf("DECLARED_SHAPES D=%u wq=[5120,%u] wk=[15360,%u] wv=[7680,%u] q_conv1d=[5120,4] "
                "head0_rows=%u q=%u k=%u v=%u\n", D, D, D, D, HEAD_ROWS, Q_ROWS, K_ROWS, V_ROWS);
    std::printf("LAYOUT_PROVEN normed=[T][%u]bf16 token_major=1 source=ME17/results.txt:LAYOUT;"
                "D281/results.txt:INPUT_CONTRACT\n", D);
    std::printf("LINEAR_INPUT eager_equals_normed=1 source=official-wide_residual.txt:514-528; "
                "fused_quantized_refused=1\n");
    std::printf("ANCHOR_CLAIM d281_t1_read_fnv=5c1aecfa0cb8dd7f d281_t8_read_fnv=23f1055ebf2f95b2 "
                "(external claims; raw ME17/D281 bytes not present in named inputs, not fabricated)\n");
    std::printf("PROXY projection=d245_ordered_fp32_dot_single_bf16_cast source=d245/layer.cpp:87-96; "
                "weight_pack=host_pack_of_declared_head0_wq_wk_wv_rows NOT_native_wqkv_gate\n");
    std::printf("PROXY conv=oldest_to_current taps[0..2]=past[0..2],taps[3]=current; "
                "silu=f32(u)*f32(1/(1+exp(-double(u)))); narrow=BF16_RNE\n");

    Fixture f = make_fixture();
    const u16 *x0 = f.X.data();
    const u16 *x1 = f.X.data() + D;
    const ProjOut s0 = project_head0(f.W.data(), D, x0, 0u);
    const ProjOut s1 = project_head0(f.W.data(), D, x1, 0u);
    const Conv0 c0 = conv0({0.f, 0.f, 0.f}, expand(s0.bf[0]), f.taps);
    const Conv0 c1 = conv0({0.f, 0.f, expand(s0.bf[0])}, expand(s1.bf[0]), f.taps);

    std::printf("FIXTURE generated_seed=0x5731/0x58a7/0x7a95 T=2 D=%u head0_rows=%u "
                "x0_fnv=%016llx x1_fnv=%016llx taps=%04x,%04x,%04x,%04x\n",
                D, HEAD_ROWS, (unsigned long long)fnv_u16(std::vector<u16>(x0, x0 + D)),
                (unsigned long long)fnv_u16(std::vector<u16>(x1, x1 + D)),
                f.taps[0], f.taps[1], f.taps[2], f.taps[3]);
    std::printf("BASE_SERIAL T=1 head0_x_fnv=%016llx row0_fp=%08x row0_bf=%04x "
                "conv0_u=%08x conv0_silu=%08x conv0_narrow=%04x\n",
                (unsigned long long)fnv_u16(s0.bf), fbits(s0.fp[0]), s0.bf[0],
                fbits(c0.u), fbits(c0.silu), c0.narrow);
    std::printf("BASE_SERIAL T=2 token1 head0_x_fnv=%016llx row0_fp=%08x row0_bf=%04x "
                "conv0_u=%08x conv0_silu=%08x conv0_narrow=%04x\n",
                (unsigned long long)fnv_u16(s1.bf), fbits(s1.fp[0]), s1.bf[0],
                fbits(c1.u), fbits(c1.silu), c1.narrow);

    // Determinism / layout: T=1 token0 equals T=2 token0.
    {
        const ProjOut t1 = project_head0(f.W.data(), D, f.X.data(), 0u);
        const UDiff d = diff_u16(t1.bf, s0.bf);
        ck(d.count == 0u, "T=1 token0 == T=2 token0");
        std::printf("LAYOUT_CHECK T1_vs_T2_token0 diff=%zu\n", d.count);
    }

    // Serial vs tiled reduction orders (tiles divide D=5632 exactly).
    size_t nonzero_fp_tiles = 0;
    const unsigned tiles[] = {16u, 32u, 64u, 128u, 256u, 512u};
    for (unsigned tile : tiles) {
        bool any_fp = false;
        for (unsigned T = 1u; T <= 2u; ++T) {
            size_t fp_count = 0, bf_count = 0, first_idx = 0;
            u32 first_fa = 0, first_fb = 0;
            u16 first_ba = 0, first_bb = 0;
            bool have_first = false;
            ProjOut pt[2];
            const ProjOut *base[2] = {&s0, &s1};
            for (unsigned t = 0; t < T; ++t) {
                pt[t] = project_head0(f.W.data(), D, f.X.data() + size_t(t) * D, tile);
                const FDiff df = diff_f32(base[t]->fp, pt[t].fp);
                const UDiff du = diff_u16(base[t]->bf, pt[t].bf);
                fp_count += df.count;
                bf_count += du.count;
                if (!have_first && df.count) {
                    have_first = true;
                    first_idx = size_t(t) * HEAD_ROWS + df.first;
                    first_fa = df.a; first_fb = df.b;
                    first_ba = base[t]->bf[df.first]; first_bb = pt[t].bf[df.first];
                }
            }
            if (fp_count) any_fp = true;
            std::printf("TILED T=%u tile=%u fp32_diff=%zu/%zu bf16_diff=%zu/%zu "
                        "first=t%zu/r%zu fp=%08x/%08x bf=%04x/%04x row0_fp=%08x/%08x row0_bf=%04x/%04x\n",
                        T, tile, fp_count, size_t(T) * HEAD_ROWS, bf_count, size_t(T) * HEAD_ROWS,
                        have_first ? first_idx / HEAD_ROWS : 0u, have_first ? first_idx % HEAD_ROWS : 0u,
                        have_first ? first_fa : 0u, have_first ? first_fb : 0u,
                        have_first ? first_ba : 0u, have_first ? first_bb : 0u,
                        fbits(s0.fp[0]), fbits(pt[0].fp[0]), s0.bf[0], pt[0].bf[0]);
            if (T == 2u) {
                const Conv0 ct0 = conv0({0.f, 0.f, 0.f}, expand(pt[0].bf[0]), f.taps);
                const Conv0 ct1 = conv0({0.f, 0.f, expand(pt[0].bf[0])}, expand(pt[1].bf[0]), f.taps);
                std::printf("TILED_CONV tile=%u T=2 conv0_t0_narrow=%04x conv0_t1_narrow=%04x "
                            "conv0_t0_u=%08x conv0_t1_u=%08x\n",
                            tile, ct0.narrow, ct1.narrow, fbits(ct0.u), fbits(ct1.u));
            }
        }
        if (any_fp) ++nonzero_fp_tiles;
    }
    ck(nonzero_fp_tiles > 0u, "at least one tiled order differs from serial in FP32");
    std::printf("TILED_SUMMARY nonzero_fp32_tiles=%zu/%zu\n", nonzero_fp_tiles,
                sizeof(tiles) / sizeof(tiles[0]));

    // Tiled 512 vs serial: explicit first-channel rounding witness.
    {
        const ProjOut p0 = project_head0(f.W.data(), D, x0, 512u);
        const Conv0 ct0 = conv0({0.f, 0.f, 0.f}, expand(p0.bf[0]), f.taps);
        std::printf("ROUND_FIRST_CHANNEL T=1 serial_row0_fp=%08x tiled512_row0_fp=%08x "
                    "serial_row0_bf=%04x tiled512_row0_bf=%04x serial_conv0_narrow=%04x "
                    "tiled512_conv0_narrow=%04x serial_conv0_u=%08x tiled512_conv0_u=%08x\n",
                    fbits(s0.fp[0]), fbits(p0.fp[0]), s0.bf[0], p0.bf[0], c0.narrow, ct0.narrow,
                    fbits(c0.u), fbits(ct0.u));
    }

    // Projection cast RNE vs trunc, and conv narrow vs no-narrow / tap reversal.
    {
        const ProjOut tr0 = project_head0(f.W.data(), D, x0, 0u, false, true);
        const UDiff dtr_bf = diff_u16(s0.bf, tr0.bf);
        std::printf("CAST_PROJ_ROW0 T=1 rne=%04x trunc=%04x total_bf16_diff=%zu/%zu\n",
                    s0.bf[0], tr0.bf[0], dtr_bf.count, size_t(HEAD_ROWS));
        ck(dtr_bf.count > 0u, "projection cast RNE vs trunc is non-vacuous");

        std::array<u16, CONV_K> rev{};
        for (unsigned k = 0; k < CONV_K; ++k) rev[k] = f.taps[CONV_K - 1u - k];
        const Conv0 c0rev = conv0({0.f, 0.f, 0.f}, expand(s0.bf[0]), rev);
        const Conv0 c1rev = conv0({0.f, 0.f, expand(s0.bf[0])}, expand(s1.bf[0]), rev);
        std::printf("CONV0_ROUND T=1 u=%08x silu=%08x narrow_rne=%04x narrow_trunc=%04x "
                    "narrow_as_f32=%08x no_narrow_vs_narrow_bits=%d rev_taps_u=%08x rev_taps_narrow=%04x\n",
                    fbits(c0.u), fbits(c0.silu), c0.narrow, bf16_trunc(c0.silu), fbits(expand(c0.narrow)),
                    fbits(expand(c0.narrow)) != fbits(c0.silu), fbits(c0rev.u), c0rev.narrow);
        std::printf("CONV0_ROUND T=2 token1 u=%08x silu=%08x narrow_rne=%04x narrow_trunc=%04x "
                    "narrow_as_f32=%08x no_narrow_vs_narrow_bits=%d rev_taps_u=%08x rev_taps_narrow=%04x\n",
                    fbits(c1.u), fbits(c1.silu), c1.narrow, bf16_trunc(c1.silu), fbits(expand(c1.narrow)),
                    fbits(expand(c1.narrow)) != fbits(c1.silu), fbits(c1rev.u), c1rev.narrow);
        ck(fbits(expand(c0.narrow)) != fbits(c0.silu), "conv0 BF16 narrow vs no-narrow differs");
        ck(c0.narrow != bf16_trunc(c0.silu), "conv0 channel0 RNE vs trunc differs");
        ck(fbits(c0rev.u) != fbits(c0.u) || c0rev.narrow != c0.narrow,
           "conv0 reversed taps differ (orientation unpinned)");
    }

    // Wrong stride controls.
    {
        for (size_t bad : {size_t(D) - 1u, size_t(D) + 1u}) {
            const ProjOut p = project_head0(f.W.data(), bad, x0, 0u);
            const FDiff df = diff_f32(s0.fp, p.fp);
            const UDiff du = diff_u16(s0.bf, p.bf);
            std::printf("WRONG_STRIDE_W stride=%zu T=1 fp32_diff=%zu/%zu bf16_diff=%zu/%zu "
                        "first=r%zu row0_bf=%04x/%04x\n",
                        bad, df.count, size_t(HEAD_ROWS), du.count, size_t(HEAD_ROWS),
                        du.count ? du.first : 0u, s0.bf[0], p.bf[0]);
            ck(du.count > 0u, "wrong weight row stride changes head0 x");
        }
        const ProjOut p1bad = project_head0(f.W.data(), D, f.X.data() + D + 1u, 0u);
        const UDiff d1 = diff_u16(s1.bf, p1bad.bf);
        const ProjOut p0same = project_head0(f.W.data(), D, x0, 0u);
        const UDiff d0 = diff_u16(s0.bf, p0same.bf);
        std::printf("WRONG_STRIDE_X stride=%zu T=1_token0_diff=%zu T=2_token1_diff=%zu first_t1=r%zu "
                    "row0_bf=%04x/%04x\n", size_t(D) + 1u, d0.count, d1.count,
                    d1.count ? d1.first : 0u, s1.bf[0], p1bad.bf[0]);
        ck(d0.count == 0u, "wrong token stride leaves token0 unchanged");
        ck(d1.count > 0u, "wrong token stride changes token1");
    }

    // Mutation controls: used words vs unused/guard/future words.
    {
        // Last used x word of token0 (index D-1) must be used.
        const u16 old = f.X[D - 1u];
        f.X[D - 1u] = other_bf16(old);
        const ProjOut m = project_head0(f.W.data(), D, x0, 0u);
        const UDiff d = diff_u16(s0.bf, m.bf);
        f.X[D - 1u] = old;
        std::printf("MUT_LAST_X T=1 index=%u old=%04x new=%04x bf16_diff=%zu/%zu first=r%zu\n",
                    D - 1u, old, other_bf16(old), d.count, size_t(HEAD_ROWS), d.count ? d.first : 0u);
        ck(d.count > 0u, "mutation of last used x word changes head0 x");

        // Last used x word of token1.
        const u16 old1 = f.X[2u * D - 1u];
        f.X[2u * D - 1u] = other_bf16(old1);
        const ProjOut m1 = project_head0(f.W.data(), D, x1, 0u);
        const UDiff d1 = diff_u16(s1.bf, m1.bf);
        f.X[2u * D - 1u] = old1;
        std::printf("MUT_LAST_X T=2 index=%u old=%04x new=%04x bf16_diff=%zu/%zu first=r%zu\n",
                    2u * D - 1u, old1, other_bf16(old1), d1.count, size_t(HEAD_ROWS), d1.count ? d1.first : 0u);
        ck(d1.count > 0u, "mutation of token1 last x word changes head0 x");

        // Unused guard words after token1 must not affect either token.
        const u16 oldg = f.X[2u * D + 5u];
        f.X[2u * D + 5u] = other_bf16(oldg);
        const ProjOut g0 = project_head0(f.W.data(), D, x0, 0u);
        const ProjOut g1 = project_head0(f.W.data(), D, x1, 0u);
        f.X[2u * D + 5u] = oldg;
        std::printf("MUT_GUARD_X index=%zu T1_diff=%zu T2_diff=%zu\n", size_t(2u * D + 5u),
                    diff_u16(s0.bf, g0.bf).count, diff_u16(s1.bf, g1.bf).count);
        ck(diff_u16(s0.bf, g0.bf).count == 0u && diff_u16(s1.bf, g1.bf).count == 0u,
           "unused guard x words do not affect output");

        // Future token isolation: mutate token1 word while projecting token0.
        const u16 oldf = f.X[D];
        f.X[D] = other_bf16(oldf);
        const ProjOut fut = project_head0(f.W.data(), D, x0, 0u);
        const Conv0 c0f = conv0({0.f, 0.f, 0.f}, expand(fut.bf[0]), f.taps);
        f.X[D] = oldf;
        std::printf("MUT_FUTURE_X T1_diff=%zu T1_conv0_narrow=%04x/%04x\n",
                    diff_u16(s0.bf, fut.bf).count, c0.narrow, c0f.narrow);
        ck(diff_u16(s0.bf, fut.bf).count == 0u && c0f.narrow == c0.narrow,
           "future token mutation does not affect token0");

        // Past dependence of token1 conv channel 0 on token0 x[0].
        const u16 oldp = f.X[0];
        f.X[0] = other_bf16(oldp);
        const ProjOut pastp = project_head0(f.W.data(), D, x0, 0u);
        const Conv0 c1p = conv0({0.f, 0.f, expand(pastp.bf[0])}, expand(s1.bf[0]), f.taps);
        f.X[0] = oldp;
        std::printf("MUT_PAST_X T2_conv0_narrow=%04x/%04x T2_conv0_u=%08x/%08x\n",
                    c1.narrow, c1p.narrow, fbits(c1.u), fbits(c1p.u));
        ck(fbits(c1.u) != fbits(c1p.u), "token1 conv0 depends on token0 past x[0]");

        // Last used weight word (row0, col D-1) must be used.
        const u16 oldw = f.W[D - 1u];
        f.W[D - 1u] = other_bf16(oldw);
        const ProjOut mw = project_head0(f.W.data(), D, x0, 0u);
        const UDiff dw = diff_u16(s0.bf, mw.bf);
        f.W[D - 1u] = oldw;
        std::printf("MUT_LAST_W row=0 col=%u old=%04x new=%04x bf16_diff=%zu/%zu first=r%zu\n",
                    D - 1u, oldw, other_bf16(oldw), dw.count, size_t(HEAD_ROWS), dw.count ? dw.first : 0u);
        ck(dw.count > 0u && dw.first == 0u, "last weight word of row0 changes row0");

        // Last used head0 row word (row 703, col D-1) must be used.
        const size_t idx = size_t(HEAD_ROWS - 1u) * D + (D - 1u);
        const u16 oldl = f.W[idx];
        f.W[idx] = other_bf16(oldl);
        const ProjOut ml = project_head0(f.W.data(), D, x0, 0u);
        const UDiff dl = diff_u16(s0.bf, ml.bf);
        f.W[idx] = oldl;
        std::printf("MUT_LAST_HEAD_ROW row=%u col=%u bf16_diff=%zu first=r%zu\n",
                    HEAD_ROWS - 1u, D - 1u, dl.count, dl.count ? dl.first : 0u);
        ck(dl.count > 0u && dl.first == HEAD_ROWS - 1u, "last head0 row word changes row 703");

        // Unused guard weight rows (>=704) must not affect head0 x.
        const size_t gidx = size_t(HEAD_ROWS) * D + 7u;
        const u16 oldgw = f.W[gidx];
        f.W[gidx] = other_bf16(oldgw);
        const ProjOut mg = project_head0(f.W.data(), D, x0, 0u);
        f.W[gidx] = oldgw;
        std::printf("MUT_GUARD_W row=%u col=7 T1_diff=%zu\n", HEAD_ROWS,
                    diff_u16(s0.bf, mg.bf).count);
        ck(diff_u16(s0.bf, mg.bf).count == 0u, "unused guard weight row does not affect output");
    }

    // Oracle fixture: row0 serial/tiled512 + conv0 witnesses for independent check.
    {
        const std::string in_path = oracle_dir + "/oracle_inputs.bin";
        std::ofstream out(in_path, std::ios::binary);
        if (!out) { std::printf("FAIL oracle_inputs_open\n"); return 1; }
        const char magic[8] = {'D', '3', '0', '4', 'O', 'R', 'C', 'L'};
        const u32 hdr_D = D, hdr_T = 2u;
        out.write(magic, 8);
        out.write(reinterpret_cast<const char *>(&hdr_D), 4);
        out.write(reinterpret_cast<const char *>(&hdr_T), 4);
        out.write(reinterpret_cast<const char *>(f.taps.data()), CONV_K * 2);
        out.write(reinterpret_cast<const char *>(f.X.data()), std::streamsize(2u * D * 2u));
        out.write(reinterpret_cast<const char *>(f.W.data()), std::streamsize(D * 2u));
        out.close();
        if (!out) { std::printf("FAIL oracle_inputs_write\n"); return 1; }

        const ProjOut p0 = project_head0(f.W.data(), D, x0, 512u);
        const ProjOut p1 = project_head0(f.W.data(), D, x1, 512u);
        const ProjOut tr0 = project_head0(f.W.data(), D, x0, 0u, false, true);
        const std::string ex_path = oracle_dir + "/oracle_expected.txt";
        std::FILE *fp = std::fopen(ex_path.c_str(), "w");
        if (!fp) { std::printf("FAIL oracle_expected_open\n"); return 1; }
        std::fprintf(fp, "t0_row0_serial_fp=%08x\n", fbits(s0.fp[0]));
        std::fprintf(fp, "t0_row0_serial_bf=%04x\n", s0.bf[0]);
        std::fprintf(fp, "t0_row0_tiled512_fp=%08x\n", fbits(p0.fp[0]));
        std::fprintf(fp, "t0_row0_tiled512_bf=%04x\n", p0.bf[0]);
        std::fprintf(fp, "t0_row0_trunc_bf=%04x\n", tr0.bf[0]);
        std::fprintf(fp, "t1_row0_serial_fp=%08x\n", fbits(s1.fp[0]));
        std::fprintf(fp, "t1_row0_serial_bf=%04x\n", s1.bf[0]);
        std::fprintf(fp, "t1_row0_tiled512_fp=%08x\n", fbits(p1.fp[0]));
        std::fprintf(fp, "t1_row0_tiled512_bf=%04x\n", p1.bf[0]);
        std::fprintf(fp, "t0_conv0_u=%08x\n", fbits(c0.u));
        std::fprintf(fp, "t0_conv0_silu=%08x\n", fbits(c0.silu));
        std::fprintf(fp, "t0_conv0_narrow=%04x\n", c0.narrow);
        std::fprintf(fp, "t1_conv0_u=%08x\n", fbits(c1.u));
        std::fprintf(fp, "t1_conv0_silu=%08x\n", fbits(c1.silu));
        std::fprintf(fp, "t1_conv0_narrow=%04x\n", c1.narrow);
        std::fclose(fp);
        std::printf("ORACLE_FIXTURE inputs=%s expected=%s\n", in_path.c_str(), ex_path.c_str());
    }

    std::printf("RESULT: %s checks=%llu failures=%llu\n", fails ? "FAIL" : "PASS",
                (unsigned long long)checks, (unsigned long long)fails);
    return fails ? 1 : 0;
}
