#pragma once

// Host-side model/helpers for the standalone dense persistent differential.
// Mirrors the wmma15-neon dataplane: explicit --run-gfx1151, guarded buffers,
// exact raw-element equality before timing, interleaved ABBA/BAAB raw timing,
// <16 KiB JSONL stdout, <2.75 GiB device allocation cap and fail-closed CLI.

#include "halomesh_kernels.h"
#include "../hip/packed.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace dpd {

using std::array;
using std::size_t;
using std::string;
using std::string_view;
using std::vector;

// Native DeepSeek-V4.1-Flash-1214 geometry (runtime_internal.hpp / loader.cpp).
constexpr uint32_t kK = 5120u;
constexpr uint32_t kTargetWgps = 20u;
constexpr uint32_t kSeed = 1151u;
constexpr uint32_t kGuardElems = 64u;
constexpr uint8_t kGuardByte = 0xa5u;
constexpr size_t kMaxDeviceBytes = 2816ull << 20;  // strict < 2.75 GiB (2816 MiB)
constexpr size_t kMaxStdoutBytes = 16384u;         // strict < 16 KiB
constexpr double kMaxWallSeconds = 820.0;          // safety margin under 900 s
constexpr float kBandwidthCeilingGbs = 243.60f;
constexpr float kComputeCeilingTf = 50.54f;

struct NCase {
    const char *tag;
    uint32_t n;
};

// Actual K=5120 dense output widths from the native loader:
//  - attn.wq_a replicated (1280) or split32 row shards (448, 416, 416)
//  - attn.wkv replicated (512) or kv_extents shards (160, 192, 160)
//  - ffn shared w1/w3 local rank rows (2304/3 = 768; production routes via
//    grouped FP8, included as a K=5120 dimension case)
//  - vision aligner.w2 (5120x5120, native BF16)
constexpr array<NCase, 8> kActualN{{
    {"wkv_rep", 512u},
    {"wq_a_rep", 1280u},
    {"wq_a_split0", 448u},
    {"wq_a_split1", 416u},
    {"wkv_split0", 160u},
    {"wkv_split1", 192u},
    {"shared_rank", 768u},
    {"aligner_w2", 5120u},
}};

// Eligible actual row counts: prefill chunks including the 3975 tail and 4096
// canonical full slice. All other values fail closed.
constexpr array<uint32_t, 6> kActualM{{512u, 1024u, 2048u, 3584u, 3975u, 4096u}};

inline bool is_allowed_m(uint32_t m) {
    return std::find(kActualM.begin(), kActualM.end(), m) != kActualM.end();
}

inline const NCase *find_n(uint32_t n) {
    for (const auto &c : kActualN)
        if (c.n == n) return &c;
    return nullptr;
}

inline bool is_allowed_n(uint32_t n) { return find_n(n) != nullptr; }

inline bool is_full_raw(uint32_t m, uint32_t n) {
    return (m % 128u) == 0u && (n % 128u) == 0u && (kK % 64u) == 0u;
}

inline bool is_full_zip3(uint32_t m, uint32_t n) {
    return (m % 128u) == 0u && (n % 64u) == 0u && (kK % 128u) == 0u;
}

// Actual raw BF16 dispatch: hm_bf16_gemm* picks persistent_prefill_128 when
// persistent_cols(...) == 128, persistent_prefill<64> when 64. It is only
// eligible for persistent dispatch when m >= 128 and k >= 2048.
inline unsigned raw_persistent_cols(uint32_t m, uint32_t n) {
    if ((kK % 16u) != 0u) return 0u;
    return hm::persistent_cols(m, n, kK, kTargetWgps);
}

inline bool raw_persistent_eligible(uint32_t m, uint32_t n) {
    return m >= 128u && kK >= 2048u && raw_persistent_cols(m, n) != 0u;
}

// Actual compressed (HMZ3 / zipserv3b) dense prefill is supported for any
// m>16 with k multiple 32 (k=5120 here). It uses the Wide=true prefill path,
// not persistent_prefill_128.
inline bool zip3_eligible(uint32_t m, uint32_t n) {
    return m > 16u && n > 0u && (kK % 32u) == 0u && n <= uint32_t(INT32_MAX / 32);
}

inline size_t element_count(uint32_t m, uint32_t n) {
    const size_t e = size_t(m) * size_t(n);
    return e;
}

// Deterministic SplitMix64 stream.
struct Rng64 {
    uint64_t state;
    explicit constexpr Rng64(uint64_t seed) : state(seed) {}
    constexpr uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    constexpr uint32_t next32() { return uint32_t(next()); }
};

// Row-prefix deterministic activations: row r depends only on (seed,k,r) so
// standalone --m runs use the same rows as the full sweep.
inline vector<hm_bf16> generate_x(uint32_t seed, uint32_t m) {
    vector<hm_bf16> x(size_t(m) * kK);
    for (uint32_t r = 0; r < m; ++r) {
        Rng64 rng(uint64_t(seed) ^ 0x243f6a8885a308d3ull ^
                  (uint64_t(r) * 0x9e3779b97f4a7c15ull) ^ (uint64_t(kK) << 32));
        for (uint32_t g = 0; g < kK / 32u; ++g) {
            const float gain = std::ldexp(1.f, int((r + g) % 4u) - 3);
            for (uint32_t j = 0; j < 32u; ++j) {
                const int32_t q = int32_t(rng.next32() % 2049u) - 1024;
                x[size_t(r) * kK + g * 32u + j] = hm::bf16((float(q) / 1024.f) * gain);
            }
        }
    }
    if (!x.empty()) {
        x[0] = 0x8000u;  // -0.0 BF16
        if (x.size() > 1u) x[1] = 0x0000u;
    }
    return x;
}

// Deterministic finite BF16 weights with varied exponents so HMZ3 exercises
// both direct 3-bit exponent codes (120..126) and escape entries.
inline vector<hm_bf16> generate_w(uint32_t seed, uint32_t n) {
    vector<hm_bf16> w(size_t(n) * kK);
    Rng64 rng(uint64_t(seed) ^ 0x13198a2e03707344ull ^ (uint64_t(n) << 24) ^ kK);
    for (size_t i = 0; i < w.size(); ++i) {
        const uint32_t bits = rng.next32();
        const uint32_t sign = (bits >> 16) & 0x8000u;
        const uint32_t mant = (bits >> 17) & 0x007fu;
        const uint32_t exp = 116u + (bits % 12u);  // 116..127 finite normal
        w[i] = hm_bf16(sign | (exp << 7) | mant);
    }
    if (!w.empty()) {
        w[0] = 0x0000u;
        if (w.size() > 1u) w[1] = 0x8000u;
        if (w.size() > 2u) w[2] = ((rng.next32() & 1u) ? 0x8000u : 0u) | (127u << 7) | 0x7fu;
    }
    return w;
}

// Lossless HMZ3 encoder matching kernels/tests/oracle.hpp ref::Zip. Returns
// false if the weight count is not a whole number of 32-element blocks.
struct ZipHost {
    vector<uint8_t> sm, escape;
    vector<uint32_t> planes, prefix;
    uint8_t first = 120u;
};

inline bool encode_zip3(const vector<hm_bf16> &w, ZipHost &out) {
    out = {};
    if (w.empty() || (w.size() % 32u) != 0u || w.size() > SIZE_MAX / 4u) return false;
    out.sm.resize(w.size());
    out.planes.assign(3u * (w.size() / 32u), 0u);
    out.prefix.resize(w.size() / 32u);
    out.escape.reserve(w.size() / 8u + 1u);
    for (size_t i = 0; i < w.size(); ++i) {
        const unsigned e = (w[i] >> 7) & 255u;
        const unsigned code = (e >= 120u && e <= 126u) ? e - 120u : 7u;
        if ((i % 32u) == 0u) out.prefix[i / 32u] = uint32_t(out.escape.size());
        if (code == 7u) out.escape.push_back(uint8_t(e));
        out.sm[i] = uint8_t((w[i] & 127u) | ((w[i] >> 8) & 128u));
        for (unsigned j = 0; j < 3u; ++j)
            out.planes[3u * (i / 32u) + j] |= ((code >> j) & 1u) << (i % 32u);
    }
    out.escape.push_back(0u);
    return true;
}

inline hm_zip3 zip3_view(const ZipHost &z, uint8_t *sm, uint32_t *planes, uint32_t *prefix,
                         uint8_t *escape) {
    return hm_zip3{sm, planes, prefix, escape, z.first};
}

// Guard helpers use a single byte poison (0xa5) for every element type.
inline bool check_guard_region(const void *data, size_t bytes) {
    const auto *p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < bytes; ++i)
        if (p[i] != kGuardByte) return false;
    return true;
}

inline bool check_f32_guards(const vector<float> &buf, size_t used_elems) {
    if (buf.size() < used_elems + 2u * kGuardElems) return false;
    return check_guard_region(buf.data(), kGuardElems * sizeof(float)) &&
           check_guard_region(buf.data() + kGuardElems + used_elems,
                              kGuardElems * sizeof(float));
}

inline bool check_bf16_guards(const vector<hm_bf16> &buf, size_t used_elems) {
    if (buf.size() < used_elems + 2u * kGuardElems) return false;
    return check_guard_region(buf.data(), kGuardElems * sizeof(hm_bf16)) &&
           check_guard_region(buf.data() + kGuardElems + used_elems,
                              kGuardElems * sizeof(hm_bf16));
}

inline bool check_u8_guards(const uint8_t *head, const uint8_t *tail, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (head[i] != kGuardByte || tail[i] != kGuardByte) return false;
    return true;
}

// Returns the first mismatching element index or SIZE_MAX for exact finite match.
inline size_t first_bit_mismatch_f32(const float *got, const float *want, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(want[i])) return i;
        if (std::bit_cast<uint32_t>(got[i]) != std::bit_cast<uint32_t>(want[i])) return i;
    }
    return SIZE_MAX;
}

inline size_t first_bit_mismatch_bf16(const hm_bf16 *got, const hm_bf16 *want, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (got[i] != want[i]) return i;
    return SIZE_MAX;
}

inline hm_bf16 expected_bf16(float v) { return hm::bf16(v); }

// ---------------------------------------------------------------------------
// CLI, support validation and memory budget
// ---------------------------------------------------------------------------
enum class Mode { Parity, Abba };
enum class Weights { Raw, Zip3, All };

inline const char *mode_name(Mode m) { return m == Mode::Parity ? "parity" : "abba"; }
inline const char *weights_name(Weights w) {
    return w == Weights::Raw ? "raw" : w == Weights::Zip3 ? "zip3" : "all";
}
inline bool weights_has_raw(Weights w) { return w != Weights::Zip3; }
inline bool weights_has_zip(Weights w) { return w != Weights::Raw; }
inline unsigned weights_count(Weights w) { return w == Weights::All ? 2u : 1u; }

struct Options {
    bool run_gfx1151 = false;
    Mode mode = Mode::Parity;
    Weights weights = Weights::All;
    bool m_all = false;
    bool saw_m = false;
    uint32_t m = 0;
    bool saw_n = false;
    bool n_all = true;
    uint32_t n = 0;
    uint32_t cycles = 3u;   // ABBA/BAAB cycles; 3..16 (>= 3x)
    uint32_t warmups = 2u;  // interleaved ABBA warmup cycles
    string stride = "contig";
};

inline void selected_m(const Options &opt, vector<uint32_t> &out) {
    out.clear();
    if (opt.saw_m && !opt.m_all) {
        out.push_back(opt.m);
    } else if (opt.mode == Mode::Abba && !opt.saw_m) {
        out = {3975u, 4096u};
    } else {
        out.assign(kActualM.begin(), kActualM.end());
    }
}

inline void selected_n(const Options &opt, vector<uint32_t> &out) {
    out.clear();
    if (opt.saw_n && !opt.n_all) {
        out.push_back(opt.n);
    } else {
        for (const auto &c : kActualN) out.push_back(c.n);
    }
}

inline bool parse_u32(string_view s, uint32_t &out) {
    if (s.empty() || s.size() > 10u) return false;
    uint64_t v = 0u;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        v = v * 10u + uint64_t(c - '0');
        if (v > UINT32_MAX) return false;
    }
    out = uint32_t(v);
    return true;
}

inline bool parse_args(int argc, const char *const *argv, Options &opt, string &err) {
    opt = {};
    if (argc < 2 || string_view(argv[1]) != "--run-gfx1151") {
        err = "explicit --run-gfx1151 required as first argument";
        return false;
    }
    opt.run_gfx1151 = true;
    bool saw_mode = false, saw_weights = false, saw_stride = false, saw_cycles = false,
         saw_warmups = false;
    for (int i = 2; i < argc; ++i) {
        string_view arg(argv[i]);
        auto need_val = [&](string_view &v) -> bool {
            if (i + 1 >= argc) {
                err = "missing value for " + string(arg);
                return false;
            }
            v = argv[++i];
            return true;
        };
        if (arg == "--run") {
            // gpuonce13-style panel launches append --run.
            if (i + 1 != argc) {
                err = "--run must be the final argument";
                return false;
            }
            continue;
        }
        if (arg == "--mode") {
            string_view v;
            if (!need_val(v)) return false;
            if (saw_mode) {
                err = "duplicate --mode";
                return false;
            }
            saw_mode = true;
            if (v == "parity") opt.mode = Mode::Parity;
            else if (v == "abba") opt.mode = Mode::Abba;
            else {
                err = "unknown --mode (expected parity|abba)";
                return false;
            }
        } else if (arg == "--weights") {
            string_view v;
            if (!need_val(v)) return false;
            if (saw_weights) {
                err = "duplicate --weights";
                return false;
            }
            saw_weights = true;
            if (v == "raw") opt.weights = Weights::Raw;
            else if (v == "zip3") opt.weights = Weights::Zip3;
            else if (v == "all") opt.weights = Weights::All;
            else {
                err = "unknown --weights (expected raw|zip3|all)";
                return false;
            }
        } else if (arg == "--m") {
            string_view v;
            if (!need_val(v)) return false;
            if (opt.saw_m) {
                err = "duplicate --m";
                return false;
            }
            opt.saw_m = true;
            if (v == "all") {
                opt.m_all = true;
            } else {
                uint32_t m = 0;
                if (!parse_u32(v, m) || !is_allowed_m(m)) {
                    err = "invalid --m (expected all|512|1024|2048|3584|3975|4096)";
                    return false;
                }
                opt.m_all = false;
                opt.m = m;
            }
        } else if (arg == "--n") {
            string_view v;
            if (!need_val(v)) return false;
            if (opt.saw_n) {
                err = "duplicate --n";
                return false;
            }
            opt.saw_n = true;
            if (v == "all") {
                opt.n_all = true;
            } else {
                uint32_t n = 0;
                if (!parse_u32(v, n) || !is_allowed_n(n)) {
                    err = "invalid --n (expected all|160|192|416|448|512|768|1280|5120)";
                    return false;
                }
                opt.n_all = false;
                opt.n = n;
            }
        } else if (arg == "--stride") {
            string_view v;
            if (!need_val(v)) return false;
            if (saw_stride) {
                err = "duplicate --stride";
                return false;
            }
            saw_stride = true;
            if (v != "contig") {
                err = "unsupported stride mode; dense API exposes contiguous row-major "
                      "stride=K only (padded +128B row stride is not implemented)";
                return false;
            }
            opt.stride = string(v);
        } else if (arg == "--cycles") {
            string_view v;
            if (!need_val(v)) return false;
            if (saw_cycles) {
                err = "duplicate --cycles";
                return false;
            }
            saw_cycles = true;
            uint32_t c = 0;
            if (!parse_u32(v, c) || c < 3u || c > 16u) {
                err = "--cycles must be in 3..16 (>=3x ABBA/BAAB)";
                return false;
            }
            opt.cycles = c;
        } else if (arg == "--warmups") {
            string_view v;
            if (!need_val(v)) return false;
            if (saw_warmups) {
                err = "duplicate --warmups";
                return false;
            }
            saw_warmups = true;
            uint32_t w = 0;
            if (!parse_u32(v, w) || w < 1u || w > 8u) {
                err = "--warmups must be in 1..8";
                return false;
            }
            opt.warmups = w;
        } else {
            err = "unknown argument: " + string(arg);
            return false;
        }
    }
    if (opt.mode == Mode::Parity && (saw_cycles || saw_warmups)) {
        err = "--cycles/--warmups are only valid with --mode abba";
        return false;
    }
    return true;
}

inline size_t guarded_elems(size_t n, size_t elem_bytes, bool &ok) {
    if (n > (SIZE_MAX / elem_bytes) - 2u * kGuardElems) {
        ok = false;
        return 0u;
    }
    ok = true;
    return n + 2u * kGuardElems;
}

// Exact workspace device allocation for max selected M/N and weight modes.
// All buffers are reused across shapes; guard regions live inside each buffer.
inline size_t workspace_bytes(uint32_t max_m, uint32_t max_n, bool need_zip, bool &ok) {
    ok = true;
    const size_t e_x = size_t(max_m) * kK;
    const size_t e_w = size_t(max_n) * kK;
    const size_t e_y = size_t(max_m) * size_t(max_n);
    if (!max_m || !max_n || !e_x || !e_w || !e_y) {
        ok = false;
        return 0u;
    }
    size_t total = 0u;
    auto add = [&](size_t elems, size_t elem_bytes) -> bool {
        if (elems > (SIZE_MAX - total) / elem_bytes) return false;
        total += elems * elem_bytes;
        return true;
    };
    auto gadd = [&](size_t elems, size_t elem_bytes) -> bool {
        bool gok = false;
        const size_t ge = guarded_elems(elems, elem_bytes, gok);
        return gok && add(ge, elem_bytes);
    };
    if (!gadd(e_x, sizeof(hm_bf16)) || !gadd(e_w, sizeof(hm_bf16)) ||
        !gadd(e_y, sizeof(float)) || !gadd(e_y, sizeof(hm_bf16)) ||
        !gadd(1u, sizeof(uint32_t))) {
        ok = false;
        return 0u;
    }
    if (need_zip) {
        const size_t blocks = e_w / 32u;
        // sign_mantissa and sentinel-terminated escape stream (worst case one
        // escape per weight plus the trailing sentinel), planes and prefix.
        if (!gadd(e_w, sizeof(uint8_t)) || !gadd(e_w + 1u, sizeof(uint8_t)) ||
            !gadd(3u * blocks, sizeof(uint32_t)) || !gadd(blocks, sizeof(uint32_t))) {
            ok = false;
            return 0u;
        }
    }
    if (total >= kMaxDeviceBytes) ok = false;
    return total;
}

inline bool validate_options(const Options &opt, string &err) {
    if (!opt.run_gfx1151) {
        err = "explicit --run-gfx1151 required";
        return false;
    }
    if (opt.stride != "contig") {
        err = "unsupported stride mode";
        return false;
    }
    vector<uint32_t> ms, ns;
    selected_m(opt, ms);
    selected_n(opt, ns);
    if (ms.empty() || ns.empty()) {
        err = "empty shape selection";
        return false;
    }
    uint32_t max_m = 0, max_n = 0;
    for (uint32_t m : ms) {
        if (!is_allowed_m(m)) {
            err = "unsupported M";
            return false;
        }
        max_m = std::max(max_m, m);
    }
    for (uint32_t n : ns) {
        const NCase *c = find_n(n);
        if (!c) {
            err = "unsupported N";
            return false;
        }
        max_n = std::max(max_n, n);
        for (uint32_t m : ms) {
            if (opt.weights != Weights::Zip3 && !raw_persistent_eligible(m, n)) {
                err = "shape is not eligible for persistent raw dispatch";
                return false;
            }
            if (opt.weights != Weights::Raw && !zip3_eligible(m, n)) {
                err = "shape is not eligible for compressed dense prefill";
                return false;
            }
        }
    }
    bool mok = false;
    const size_t bytes = workspace_bytes(max_m, max_n, weights_has_zip(opt.weights), mok);
    if (!mok || bytes >= kMaxDeviceBytes) {
        err = "estimated device allocation would reach/exceed 2.75 GiB cap";
        return false;
    }
    (void)bytes;
    return true;
}

// ---------------------------------------------------------------------------
// Interleaved ABBA/BAAB timing and JSONL formatting
// ---------------------------------------------------------------------------
inline bool abba_is_arm_b(uint32_t cycle, uint32_t slot) {
    bool base_b = (slot == 1u || slot == 2u);
    bool flip = (cycle % 4u == 1u) || (cycle % 4u == 2u);
    return flip ? !base_b : base_b;
}

struct TimingStats {
    bool valid = false;
    uint32_t n = 0;
    double a_med_ms = 0, a_min_ms = 0, a_max_ms = 0, a_tf = 0;
    double b_med_ms = 0, b_min_ms = 0, b_max_ms = 0, b_tf = 0;
    double speedup = 0;
    double pair_med_ratio = 0;
    vector<float> a_samples, b_samples;
};

inline double median_sorted(const vector<float> &v) {
    const size_t n = v.size();
    return (n & 1u) ? double(v[n / 2u])
                    : 0.5 * (double(v[n / 2u - 1u]) + double(v[n / 2u]));
}

inline TimingStats compute_abba_stats(const vector<float> &a_in, const vector<float> &b_in,
                                      uint64_t flops) {
    TimingStats st;
    if (a_in.empty() || a_in.size() != b_in.size() || flops == 0u) return st;
    for (float v : a_in)
        if (!(v > 0.f && std::isfinite(v))) return st;
    for (float v : b_in)
        if (!(v > 0.f && std::isfinite(v))) return st;
    st.n = uint32_t(a_in.size());
    st.a_samples = a_in;
    st.b_samples = b_in;
    vector<float> sa = a_in, sb = b_in;
    std::sort(sa.begin(), sa.end());
    std::sort(sb.begin(), sb.end());
    st.a_med_ms = median_sorted(sa);
    st.a_min_ms = sa.front();
    st.a_max_ms = sa.back();
    st.b_med_ms = median_sorted(sb);
    st.b_min_ms = sb.front();
    st.b_max_ms = sb.back();
    st.a_tf = double(flops) / (st.a_med_ms * 1.0e9);
    st.b_tf = double(flops) / (st.b_med_ms * 1.0e9);
    st.speedup = st.a_med_ms / st.b_med_ms;
    vector<float> ratios(st.n);
    for (uint32_t i = 0; i < st.n; ++i) ratios[i] = a_in[i] / b_in[i];
    std::sort(ratios.begin(), ratios.end());
    st.pair_med_ratio = median_sorted(ratios);
    st.valid = std::isfinite(st.a_med_ms) && std::isfinite(st.b_med_ms) &&
               std::isfinite(st.a_tf) && std::isfinite(st.b_tf) &&
               std::isfinite(st.speedup) && std::isfinite(st.pair_med_ratio) &&
               st.a_tf > 0.0 && st.b_tf > 0.0;
    return st;
}

inline const char *n_tag(uint32_t n) {
    const NCase *c = find_n(n);
    return c ? c->tag : "custom";
}

inline bool append_samples(string &out, const char *key, const vector<float> &v) {
    char hdr[48];
    int hn = std::snprintf(hdr, sizeof(hdr), ",\"%s\":[", key);
    if (hn <= 0 || size_t(hn) >= sizeof(hdr)) return false;
    out.append(hdr, size_t(hn));
    for (size_t i = 0; i < v.size(); ++i) {
        char fb[32];
        int fn = std::snprintf(fb, sizeof(fb), "%s%.5g", i ? "," : "", double(v[i]));
        if (fn <= 0 || size_t(fn) >= sizeof(fb)) return false;
        out.append(fb, size_t(fn));
    }
    out += "]";
    return true;
}

struct ParityRecord {
    const char *weight = "raw";
    uint32_t m = 0, n = 0, cols = 0;
    const char *ntag = "";
    bool raw_full = false;
    bool zip_full = false;
};

inline bool format_parity_jsonl(const ParityRecord &r, string &out) {
    char buf[256];
    const int n = std::snprintf(
        buf, sizeof(buf),
        "{\"t\":\"par\",\"w\":\"%s\",\"m\":%u,\"n\":%u,\"nt\":\"%s\",\"cols\":%u,"
        "\"fr\":%u,\"fz\":%u,\"bd\":0,\"g\":0,\"ok\":1}\n",
        r.weight, r.m, r.n, r.ntag, r.cols, unsigned(r.raw_full), unsigned(r.zip_full));
    if (n <= 0 || size_t(n) >= sizeof(buf)) return false;
    out.assign(buf, size_t(n));
    return true;
}

struct AbbaRecord {
    const char *weight = "raw";
    const char *arm_a = "";
    const char *arm_b = "";
    uint32_t m = 0, n = 0, cols = 0;
    const char *ntag = "";
    bool raw_full = false;
    bool zip_full = false;
    bool include_samples = true;
    TimingStats timing{};
};

inline bool format_abba_jsonl(const AbbaRecord &r, string &out) {
    if (!r.timing.valid || !std::isfinite(r.timing.a_med_ms) ||
        !std::isfinite(r.timing.b_med_ms) || !std::isfinite(r.timing.a_tf) ||
        !std::isfinite(r.timing.b_tf) || !std::isfinite(r.timing.speedup) ||
        !std::isfinite(r.timing.pair_med_ratio))
        return false;
    out.clear();
    char buf[512];
    const int n = std::snprintf(
        buf, sizeof(buf),
        "{\"t\":\"p\",\"w\":\"%s\",\"a\":\"%s\",\"b\":\"%s\",\"m\":%u,\"n\":%u,"
        "\"nt\":\"%s\",\"cols\":%u,\"fr\":%u,\"fz\":%u,\"n_s\":%u,"
        "\"am\":%.5g,\"ax\":[%.5g,%.5g],\"atf\":%.5g,"
        "\"bm\":%.5g,\"bx\":[%.5g,%.5g],\"btf\":%.5g,"
        "\"sp\":%.5g,\"pr\":%.5g,\"bd\":0,\"g\":0",
        r.weight, r.arm_a, r.arm_b, r.m, r.n, r.ntag, r.cols, unsigned(r.raw_full),
        unsigned(r.zip_full), r.timing.n, r.timing.a_med_ms, r.timing.a_min_ms,
        r.timing.a_max_ms, r.timing.a_tf, r.timing.b_med_ms, r.timing.b_min_ms,
        r.timing.b_max_ms, r.timing.b_tf, r.timing.speedup, r.timing.pair_med_ratio);
    if (n <= 0 || size_t(n) >= sizeof(buf)) return false;
    out.assign(buf, size_t(n));
    if (r.include_samples) {
        if (!append_samples(out, "ams", r.timing.a_samples)) return false;
        if (!append_samples(out, "bms", r.timing.b_samples)) return false;
    }
    out += "}\n";
    return true;
}

// Conservative projected stdout length for fail-closed budget checks.
inline size_t projected_output_bytes(const Options &opt) {
    vector<uint32_t> ms, ns;
    selected_m(opt, ms);
    selected_n(opt, ns);
    const size_t lines = ms.size() * ns.size() * weights_count(opt.weights);
    const size_t reserve = 512u + 256u;  // header + footer margin
    if (opt.mode == Mode::Parity) {
        ParityRecord worst{};
        worst.weight = "zip3";
        worst.m = 4096u;
        worst.n = 5120u;
        worst.cols = 128u;
        worst.ntag = "wq_a_split0";
        worst.raw_full = true;
        worst.zip_full = true;
        string line;
        if (!format_parity_jsonl(worst, line)) return SIZE_MAX;
        return reserve + lines * line.size();
    }
    AbbaRecord worst{};
    worst.weight = "zip3";
    worst.arm_a = "fixed_prefill";
    worst.arm_b = "zip3_actual";
    worst.m = 4096u;
    worst.n = 5120u;
    worst.cols = 128u;
    worst.ntag = "wq_a_split0";
    worst.raw_full = true;
    worst.zip_full = true;
    worst.include_samples = true;
    worst.timing.valid = true;
    worst.timing.n = opt.cycles * 2u;
    worst.timing.a_med_ms = worst.timing.a_min_ms = worst.timing.a_max_ms = 1.2345e10;
    worst.timing.b_med_ms = worst.timing.b_min_ms = worst.timing.b_max_ms = 1.2345e10;
    worst.timing.a_tf = worst.timing.b_tf = 1.2345e10;
    worst.timing.speedup = worst.timing.pair_med_ratio = 1.2345e10;
    vector<float> samples(worst.timing.n, -1.2345e10f);
    worst.timing.a_samples = samples;
    worst.timing.b_samples = samples;
    string line;
    if (!format_abba_jsonl(worst, line)) return SIZE_MAX;
    return reserve + lines * line.size();
}

inline bool output_budget_ok(const Options &opt) {
    return projected_output_bytes(opt) < kMaxStdoutBytes;
}

// Fail-closed support/selection validation including stdout budget.
inline bool validate_full(const Options &opt, string &err) {
    if (!validate_options(opt, err)) return false;
    if (!output_budget_ok(opt)) {
        err = "selection would emit >= 16 KiB JSONL; narrow --m/--n/--weights or --cycles";
        return false;
    }
    return true;
}

}  // namespace dpd
