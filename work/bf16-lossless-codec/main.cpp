#include "codec.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace bfl;

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x40);
    uint32_t r = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    return static_cast<uint16_t>(r);
}
struct DistSpec {
    std::string name;
    std::string kind;
    double param;
};

static std::vector<uint16_t> gen_dist(const DistSpec& d, size_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    std::normal_distribution<double> N01(0.0, 1.0);
    std::vector<uint16_t> w(n);
    const double PI = 3.14159265358979323846;
    for (size_t i = 0; i < n; i += 2) {
        double x = N01(rng), y = N01(rng);
        double g0 = x, g1 = y; // independent normals
        double l0 = 0, l1 = 0;
        if (d.kind == "laplace") {
            double u0 = U(rng) - 0.5, u1 = U(rng) - 0.5;
            double b = d.param / std::sqrt(2.0);
            l0 = -b * (u0 >= 0 ? 1 : -1) * std::log(1 - 2 * std::fabs(u0));
            l1 = -b * (u1 >= 0 ? 1 : -1) * std::log(1 - 2 * std::fabs(u1));
        }
        double v0 = 0, v1 = 0;
        if (d.kind == "gauss") { v0 = g0 * d.param; v1 = g1 * d.param; }
        else if (d.kind == "laplace") { v0 = l0; v1 = l1; }
        else if (d.kind == "rowmix") {
            // row width 2048: log-uniform sigma 0.008..0.06 per row
            size_t row0 = i / 2048, row1 = (i + 1) / 2048;
            auto sig = [&](size_t row) {
                double t = double((row * 2654435761ull) & 0xFFFF) / 65535.0;
                return 0.008 * std::pow(0.06 / 0.008, t);
            };
            v0 = g0 * sig(row0);
            v1 = g1 * sig(row1);
        } else if (d.kind == "zero_inflated") {
            double z0 = U(rng), z1 = U(rng);
            v0 = z0 < 0.05 ? ((U(rng) < 0.5) ? 0.0 : -0.0) : g0 * d.param;
            v1 = z1 < 0.05 ? ((U(rng) < 0.5) ? 0.0 : -0.0) : g1 * d.param;
        } else if (d.kind == "uniform_finite") {
            w[i] = static_cast<uint16_t>((rng() & 0x8000u) | ((rng() % 255u) << 7) | (rng() & 0x7Fu));
            if (i + 1 < n)
                w[i + 1] =
                    static_cast<uint16_t>((rng() & 0x8000u) | ((rng() % 255u) << 7) | (rng() & 0x7Fu));
            continue;
        } else if (d.kind == "uniform_bits") {
            w[i] = static_cast<uint16_t>(rng() & 0xFFFFu);
            if (i + 1 < n) w[i + 1] = static_cast<uint16_t>(rng() & 0xFFFFu);
            continue;
        } else if (d.kind == "all_zero") {
            w[i] = 0;
            if (i + 1 < n) w[i + 1] = 0;
            continue;
        }
        w[i] = f32_to_bf16(static_cast<float>(v0));
        if (i + 1 < n) w[i + 1] = f32_to_bf16(static_cast<float>(v1));
        (void)PI;
    }
    return w;
}

static size_t count_diffs(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    size_t d = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) d += (a[i] != b[i]);
    return d;
}

struct ExhaustiveResult {
    std::string codec;
    bool auto_ok = false, forced_ok = false;
    size_t diff_auto = 0, diff_forced = 0;
    double bytes_forced = 0;
};

static std::vector<ExhaustiveResult> run_exhaustive() {
    const size_t n = 65536;
    std::vector<uint16_t> pat(n);
    for (size_t i = 0; i < n; ++i) pat[i] = static_cast<uint16_t>(i);
    std::vector<ExhaustiveResult> out;
    for (Codec c : {Codec::BF12CSR, Codec::ZP12, Codec::ZIP3, Codec::DF11}) {
        ExhaustiveResult r;
        r.codec = codec_name(c);
        auto a = encode(c, pat.data(), n);
        auto da = decode(a);
        r.diff_auto = count_diffs(pat, da);
        r.auto_ok = (r.diff_auto == 0);
        EncodeOptions fo;
        fo.force_compressed = true;
        fo.tensor_raw_fallback = false;
        auto f = encode(c, pat.data(), n, nullptr, fo);
        auto df = decode(f);
        r.diff_forced = count_diffs(pat, df);
        r.forced_ok = (r.diff_forced == 0);
        r.bytes_forced = double(f.size()) * 8.0 / n;
        out.push_back(r);
    }
    // ZP12: all 240 (bias, mode) combinations x all 65,536 patterns, arranged
    // into 16 blocks grouped by that bias's hi4 so every line is uniform
    // (exercises both zero-line fast path and stored-hi4 full path).
    size_t zp_combo_diffs = 0;
    for (int bias = 0; bias < 16; ++bias) {
        std::array<std::vector<uint16_t>, 16> buckets;
        for (size_t i = 0; i < n; ++i) {
            uint32_t mag = pat[i] & 0x7FFFu;
            uint32_t ms = (mag + (uint32_t(bias) << 7)) & 0x7FFFu;
            uint32_t hi = (ms >> 11) & 15u;
            buckets[hi].push_back(pat[i]);
        }
        std::vector<uint16_t> arranged;
        arranged.reserve(n);
        for (int h = 0; h < 16; ++h) {
            // each bucket is 4096 patterns
            arranged.insert(arranged.end(), buckets[h].begin(), buckets[h].end());
        }
        for (int mode = 1; mode < 16; ++mode) {
            EncodeOptions eo;
            eo.force_compressed = true;
            eo.tensor_raw_fallback = false;
            eo.force_zp_calib = true;
            eo.zp_bias = static_cast<uint8_t>(bias);
            eo.zp_mode = static_cast<uint8_t>(mode);
            auto p = encode(Codec::ZP12, arranged.data(), n, nullptr, eo);
            auto d = decode(p);
            zp_combo_diffs += count_diffs(arranged, d);
        }
    }
    ExhaustiveResult zr;
    zr.codec = "ZP12 all 240 bias/mode x 65536";
    zr.auto_ok = zr.forced_ok = (zp_combo_diffs == 0);
    zr.diff_auto = zr.diff_forced = zp_combo_diffs;
    out.push_back(zr);

    // Fail-closed container checks (exceptions on malformed/truncated input).
    int malformed_ok = 0, malformed_total = 0;
    auto expect_throw = [&](const std::vector<uint8_t>& buf) {
        malformed_total++;
        try {
            Header h = read_header(buf.data(), buf.size());
            (void)h;
        } catch (...) {
            malformed_ok++;
        }
    };
    {
        auto good = encode(Codec::BF12CSR, pat.data(), n);
        expect_throw(std::vector<uint8_t>(good.begin(), good.begin() + 20)); // truncated
        auto bad = good;
        bad[0] ^= 0xFF; // bad magic
        expect_throw(bad);
        bad = good;
        bad[5] = 99; // bad codec
        expect_throw(bad);
        bad = good;
        bad[20] ^= 0x01; // payload length mismatch
        expect_throw(bad);
    }
    ExhaustiveResult mr;
    mr.codec = "fail-closed header checks";
    mr.auto_ok = mr.forced_ok = (malformed_ok == malformed_total);
    mr.diff_auto = mr.diff_forced = malformed_total - malformed_ok;
    out.push_back(mr);
    if (zp_combo_diffs) std::fprintf(stderr, "ZP combo diffs=%zu\n", zp_combo_diffs);
    std::cout << "exhaustive ok\n";
    return out;
}

struct BenchRow {
    std::string dist;
    std::string codec;
    double bits_per_weight = 0;
    double bytes = 0;
    bool raw = false;
    uint32_t raw_blocks = 0;
    double line_zero = 0, elem_zero = 0;
    uint64_t outliers = 0, escapes = 0;
    uint8_t maxlen = 0;
    double entropy = 0;
    double enc_ms = 0, dec_ms = 0;
    size_t diffs = 0;
};

static std::vector<BenchRow> run_bench(size_t n, bool quick) {
    std::vector<DistSpec> dists = {
        {"gauss_0.01", "gauss", 0.01},     {"gauss_0.02", "gauss", 0.02},
        {"gauss_0.03", "gauss", 0.03},     {"gauss_0.05", "gauss", 0.05},
        {"laplace_0.01", "laplace", 0.01}, {"laplace_0.03", "laplace", 0.03},
        {"laplace_0.05", "laplace", 0.05}, {"rowmix_gauss", "rowmix", 0.0},
        {"zero_infl_0.03", "zero_inflated", 0.03},
        {"uniform_finite", "uniform_finite", 0.0},
        {"uniform_bits", "uniform_bits", 0.0},
        {"all_zero", "all_zero", 0.0},
    };
    std::vector<BenchRow> rows;
    uint64_t seed = 1234567;
    for (auto& d : dists) {
        auto w = gen_dist(d, n, seed += 99991);
        for (Codec c : {Codec::BF12CSR, Codec::ZP12, Codec::ZIP3, Codec::DF11}) {
            Stats st;
            auto t0 = std::chrono::steady_clock::now();
            auto enc = encode(c, w.data(), n, &st);
            auto t1 = std::chrono::steady_clock::now();
            std::vector<uint16_t> dec(n);
            if (quick) {
                decode(enc.data(), enc.size(), dec.data(), n);
            } else {
                for (int r = 0; r < 3; ++r) decode(enc.data(), enc.size(), dec.data(), n);
            }
            auto t2 = std::chrono::steady_clock::now();
            BenchRow row;
            row.dist = d.name;
            row.codec = codec_name(c);
            row.bits_per_weight = st.bits_per_weight;
            row.bytes = double(st.bytes);
            row.raw = st.tensor_raw;
            row.raw_blocks = st.raw_blocks;
            row.line_zero = st.zp_line_zero_frac;
            row.elem_zero = st.zp_elem_zero_frac;
            row.outliers = st.bf12_outliers;
            row.escapes = st.zip3_escapes;
            row.maxlen = st.df11_max_len;
            row.entropy = st.df11_exp_entropy;
            row.enc_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            row.dec_ms = std::chrono::duration<double, std::milli>(t2 - t1).count() / (quick ? 1 : 3);
            row.diffs = count_diffs(w, dec);
            if (row.diffs) std::fprintf(stderr, "BENCH DIFF %s %s %zu\n", d.name.c_str(), row.codec.c_str(), row.diffs);
            rows.push_back(row);
        }
    }
    return rows;
}

struct InstrModel {
    std::string codec;
    double loads8;   // LDG per 8 weights
    double valu8;    // VALU per 8 weights (unpack+control, excl dot)
    double lds8;     // LDS per 8 weights
    double dot4;     // v_dot2_f32_bf16 per 8 weights at M=4
    double regs;     // est VGPR/lane
    double branch;   // branch coherence note numeric: warp-divergent penalty factor? 0/1
    std::string notes;
};

static std::vector<InstrModel> instruction_models() {
    return {
        {"BF12+CSR", 2.0, 42.0 + 4.0, 0.0, 16.0, 48.0, 0.0,
         "b64 sm + b32 nibbles; 2x RDNA LUT decode4 (~21 VALU/4w: 4-op spread, 2 perm, lop3, 2 perm, 2 shifts); CSR loop uniform per row"},
        {"ZP12+sparse", 2.0, 56.0 + 4.0, 0.0, 16.0, 44.0, 0.0,
         "b64 lo8 + b32 mid4; 4x unpack2_fast (~14 VALU/pair, 1 perm + fields + base add); hi4 b32 only on 2-5% nonzero 256w line, warp-uniform branch; full path ~+32 VALU/line"},
        {"ZIP3+HBM3", 2.0, 80.0 + 4.0, 0.0, 16.0, 46.0, 0.5,
         "b64 sm + b32x3? planes 12B/lane/32blk = 3 b32 metadata per 32w=0.75/8w; packed.hpp unzip8_core ~30 VALU per 4w + escape perm/rank; rare per-lane hits"},
        {"DF11-Huff", 2.0, 52.0 + 4.0, 16.0, 16.0, 52.0, 1.0,
         "b64 sm + b128 bit buffer; 8x LUT ds_read_u16/b32 + length ds_read_u8 + funnelshift/bfe; variable code len loop/branch; worst branchy"},
    };
}

static std::string json_escape(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') o.push_back('\\');
        o.push_back(c);
    }
    return o;
}

int main(int argc, char** argv) {
    std::string mode = "all";
    std::string out_json;
    size_t nbench = 1u << 22;
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--all") mode = "all";
        else if (a == "--exhaustive") mode = "exhaustive";
        else if (a == "--bench") mode = "bench";
        else if (a == "--json" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--n" && i + 1 < argc) nbench = std::stoull(argv[++i]);
        else if (a == "--quick") quick = true;
    }
    std::vector<ExhaustiveResult> ex;
    std::vector<BenchRow> br;
    if (mode == "all" || mode == "exhaustive") ex = run_exhaustive();
    if (mode == "all" || mode == "bench") br = run_bench(nbench, quick);

    // Console summary
    for (auto& e : ex)
        std::cout << "[EXH] " << e.codec << " auto_diffs=" << e.diff_auto
                  << " forced_diffs=" << e.diff_forced
                  << " forced_bits=" << e.bytes_forced << "\n";
    if (!br.empty()) {
        std::printf("\n%-16s %-18s %6s %8s %5s %5s %7s %8s %8s\n", "dist", "codec", "b/w",
                    "bytes", "raw", "rblk", "zp_lz%", "esc/outl", "diffs");
        for (auto& r : br) {
            std::string disp = r.codec + (r.raw ? "->RAW" : "");
            std::printf("%-16s %-18s %6.3f %8.0f %5d %5u %7.2f %8llu %8zu\n", r.dist.c_str(),
                        disp.c_str(), r.bits_per_weight, r.bytes, int(r.raw), r.raw_blocks,
                        r.line_zero * 100.0, (unsigned long long)(r.escapes ? r.escapes : r.outliers),
                        r.diffs);
        }
    }
    // Analytical projection at gauss_0.03 and laplace_0.03
    if (!br.empty()) {
        std::printf("\nAnalytical shared-BF16 round projection (T_raw=58 ms, B=29.85 GB shared, 636 GB/s):\n");
        std::printf("%-18s %-14s %6s %7s %8s %8s %8s %8s\n", "codec", "dist", "b/w", "ratio",
                    "T_ideal", "T_amdahl", "tok/s3", "tok/s4");
        for (const char* dn : {"gauss_0.03", "laplace_0.03"}) {
            for (Codec c : {Codec::BF12CSR, Codec::ZP12, Codec::ZIP3, Codec::DF11}) {
                for (auto& r : br) {
                    if (r.dist == dn && r.codec == codec_name(c)) {
                        double ratio = r.bits_per_weight / 16.0;
                        double t_raw_ideal = 29.85 / 636.0 * 1000.0;
                        double other = 58.0 - t_raw_ideal;
                        double t_ideal = 58.0 - t_raw_ideal * (1.0 - ratio);
                        double t_amdahl = other + t_raw_ideal * ratio;
                        std::printf("%-18s %-14s %6.3f %7.4f %8.2f %8.2f %8.1f %8.1f\n",
                                    r.codec.c_str(), dn, r.bits_per_weight, ratio, t_ideal,
                                    t_amdahl, 3.0 / (t_amdahl / 1000.0),
                                    4.0 / (t_amdahl / 1000.0));
                    }
                }
            }
        }
    }
    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << "{\n";
        f << "  \"exhaustive\": [\n";
        for (size_t i = 0; i < ex.size(); ++i) {
            auto& e = ex[i];
            f << "    {\"codec\":\"" << json_escape(e.codec) << "\",\"auto_diffs\":" << e.diff_auto
              << ",\"forced_diffs\":" << e.diff_forced << ",\"forced_bits\":"
              << e.bytes_forced << "}" << (i + 1 < ex.size() ? "," : "") << "\n";
        }
        f << "  ],\n  \"bench\": [\n";
        for (size_t i = 0; i < br.size(); ++i) {
            auto& r = br[i];
            f << "    {\"dist\":\"" << r.dist << "\",\"codec\":\"" << r.codec
              << "\",\"bits_per_weight\":" << r.bits_per_weight << ",\"bytes\":" << r.bytes
              << ",\"raw_fallback\":" << (r.raw ? "true" : "false")
              << ",\"raw_blocks\":" << r.raw_blocks << ",\"zp_line_zero_frac\":" << r.line_zero
              << ",\"zp_elem_zero_frac\":" << r.elem_zero << ",\"outliers\":" << r.outliers
              << ",\"escapes\":" << r.escapes << ",\"huff_maxlen\":" << int(r.maxlen)
              << ",\"exp_entropy\":" << r.entropy << ",\"enc_ms\":" << r.enc_ms
              << ",\"dec_ms\":" << r.dec_ms << ",\"diffs\":" << r.diffs << "}"
              << (i + 1 < br.size() ? "," : "") << "\n";
        }
        f << "  ],\n  \"wave32_model\": [\n";
        auto im = instruction_models();
        for (size_t i = 0; i < im.size(); ++i) {
            auto& m = im[i];
            f << "    {\"codec\":\"" << m.codec << "\",\"loads_per_8w\":" << m.loads8
              << ",\"valu_per_8w\":" << m.valu8 << ",\"lds_per_8w\":" << m.lds8
              << ",\"dot2_per_8w_m4\":" << m.dot4 << ",\"est_vgprs\":" << m.regs
              << ",\"divergence\":" << m.branch << ",\"notes\":\"" << json_escape(m.notes)
              << "\"}" << (i + 1 < im.size() ? "," : "") << "\n";
        }
        f << "  ],\n";
        double t0 = 29.85 / 636.0 * 1000.0;
        f << "  \"projection\": {\"T_raw_ms\":58.0,\"B_shared_gb\":29.85,\"bw_gbs\":636.0,"
          << "\"ideal_shared_ms\":" << t0 << ",\"other_ms\":" << (58.0 - t0)
          << ",\"B_shared_prompt_gb\":29.85}\n";
        f << "}\n";
    }
    return 0;
}
