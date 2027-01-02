// D143 prototype: bounded W2-input aggregate counter tests, synthetic 1/2/4/8
// occupancy study, fault controls, overhead bench and reader-loss accounting.
// Build: g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra
#include "w2agg_spec.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

using namespace w2agg;
using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

static int g_checks = 0, g_fail = 0;
static void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("FAIL %s\n", what.c_str());
    }
}

// ---------------- RNG ----------------
struct Rng {
    u64 s;
    explicit Rng(u64 seed) : s(seed * 0x9e3779b97f4a7c15ull + 0x1234567ull) {}
    u64 next() {
        u64 z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    double uni() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
    double gauss() {
        const double u1 = std::max(uni(), 1e-300);
        const double u2 = uni();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
};

// ---------------- native W2 input pipeline ----------------
enum Mode { RAW_F32 = 0, BF16_DENSE = 1, BF16_MOE = 2, MXFP8 = 3, N_MODES = 4 };
static const char* mode_name(Mode m) {
    switch (m) {
        case RAW_F32: return "raw_f32";
        case BF16_DENSE: return "bf16_dense";
        case BF16_MOE: return "bf16_moe";
        case MXFP8: return "mxfp8_e4m3";
        default: return "?";
    }
}
static u32 f32_to_bf16_as_f32(u32 bits) {
    return bf16_bits_to_f32_bits(f32_bits_to_bf16_bits_rne(bits));
}
static u32 logit_bf16(double y) {
    // W1 output consumed by the published activation is BF16 (vllm activation
    // takes input.float()); keep logits exactly BF16-valued.
    return f32_to_bf16_as_f32(f32_to_bits(float(y)));
}
// official-mlp.txt:32-35: clamp/relu/square FP32, one BF16 cast at store.
static u32 relu2_f32_bits(u32 yb) {
    if (bits_is_nonfinite(yb) && (yb & 0x007fffffu) != 0u) return 0x7fc00000u;
    const float y = bits_to_f32(yb);
    const float cl = 16.0f * std::tanh(y * 0.0625f);
    const float r = (cl > 0.0f) ? cl : 0.0f;
    return f32_to_bits(r * r);
}
static u32 act_dense_bf16_bits(u32 yb) {
    return f32_to_bf16_as_f32(relu2_f32_bits(yb));
}
// official-moe.txt:195-199 / vllm-activation.txt:421-423: clamp cast to BF16,
// relu, square in BF16.
static u32 act_moe_bf16_bits(u32 yb) {
    if (bits_is_nonfinite(yb) && (yb & 0x007fffffu) != 0u) return 0x7fc00000u;
    const float y = bits_to_f32(yb);
    const float cl = 16.0f * std::tanh(y * 0.0625f);
    const u16 cb = f32_bits_to_bf16_bits_rne(f32_to_bits(cl));
    const u32 cbf = bf16_bits_to_f32_bits(cb);
    if (bits_is_nonfinite(cbf)) return cbf;  // NaN propagates; Inf->tanh->16 finite
    const float c = bits_to_f32(cbf);
    const float r = (c > 0.0f) ? c : 0.0f;
    return f32_to_bf16_as_f32(f32_to_bits(r * r));
}

struct Operands {
    u32 C = 0, K = 0, G = 0;
    std::vector<u32> vals;      // C*K f32 bits of the actual W2 operand
    std::vector<u8> reject_g;   // G: MXFP8 block rejected (nonfinite)
    u32 reject_blocks = 0;
    u32 nonfinite_pos = 0;
    u32 negzero_pos = 0;
};

static void transform_vals(Mode mode, const u32* logits, u32 C, u32 K,
                           u32* vals, u8* reject_g) {
    const u32 G = K / 32u;
    for (u32 g = 0u; g < G; ++g) reject_g[g] = 0u;
    if (mode == RAW_F32) {
        for (size_t i = 0, n = size_t(C) * K; i < n; ++i)
            vals[i] = relu2_f32_bits(logits[i]);
    } else if (mode == BF16_DENSE) {
        for (size_t i = 0, n = size_t(C) * K; i < n; ++i)
            vals[i] = act_dense_bf16_bits(logits[i]);
    } else if (mode == BF16_MOE) {
        for (size_t i = 0, n = size_t(C) * K; i < n; ++i)
            vals[i] = act_moe_bf16_bits(logits[i]);
    } else {  // MXFP8 per token per 32-block, prior/w2_skip_model.cpp:193-228
        for (u32 t = 0u; t < C; ++t) {
            for (u32 g = 0u; g < G; ++g) {
                u32 tmp[32];
                const u32* src = logits + size_t(t) * K + g * 32u;
                for (u32 j = 0u; j < 32u; ++j) tmp[j] = act_moe_bf16_bits(src[j]);
                if (!mxfp8_block_round32(tmp, vals + size_t(t) * K + g * 32u))
                    reject_g[g] = 1u;
            }
        }
    }
}

// Mid-buffer tap: mid holds FP32 post-activation (w1_relu2_fused_v3 writes
// a=r*r f32). Native dense rounding is bf16(mid); MXFP8 is bf16(mid) then the
// per-32 E4M3 block round. Exact MoE square-then-cast vs cast-after-square
// zero partition is tested separately (test_rounding_modes).
static void round_mid_vals(Mode mode, const u32* mid, u32 C, u32 K, u32* out,
                           u8* reject_g) {
    const u32 G = K / 32u;
    for (u32 g = 0u; g < G; ++g) reject_g[g] = 0u;
    if (mode == RAW_F32) {
        std::memcpy(out, mid, size_t(C) * K * sizeof(u32));
        return;
    }
    if (mode == BF16_DENSE || mode == BF16_MOE) {
        for (size_t i = 0, n = size_t(C) * K; i < n; ++i)
            out[i] = f32_to_bf16_as_f32(mid[i]);
        return;
    }
    for (u32 t = 0u; t < C; ++t) {
        for (u32 g = 0u; g < G; ++g) {
            u32 tmp[32];
            const u32* src = mid + size_t(t) * K + g * 32u;
            for (u32 j = 0u; j < 32u; ++j) tmp[j] = f32_to_bf16_as_f32(src[j]);
            if (!mxfp8_block_round32(tmp, out + size_t(t) * K + g * 32u))
                reject_g[g] = 1u;
        }
    }
}

static void build_operands(Mode mode, const std::vector<u32>& logits, u32 C,
                           u32 K, Operands& o) {
    o = Operands{};
    o.C = C;
    o.K = K;
    o.G = K / 32u;
    o.vals.assign(size_t(C) * K, 0u);
    o.reject_g.assign(o.G, 0u);
    transform_vals(mode, logits.data(), C, K, o.vals.data(), o.reject_g.data());
    for (u32 g = 0u; g < o.G; ++g)
        if (o.reject_g[g]) ++o.reject_blocks;
    for (u32 v : o.vals) {
        if (bits_is_negzero(v)) ++o.negzero_pos;
        if (bits_is_nonfinite(v)) ++o.nonfinite_pos;
    }
}

struct BlockWords {
    u32 act[kMaxC];
    u16 negz_n, nfin_n;
    u8 reject;
};
static inline void make_block_words(const Operands& o, u32 g, BlockWords& b) {
    for (u32 t = 0u; t < kMaxC; ++t) b.act[t] = 0u;
    b.negz_n = 0u;
    b.nfin_n = 0u;
    b.reject = o.reject_g[g];
    const u32 k0 = g * 32u;
    for (u32 t = 0u; t < o.C; ++t) {
        const u32* row = o.vals.data() + size_t(t) * o.K + k0;
        u32 w = 0u;
        for (u32 j = 0u; j < 32u; ++j) {
            const u32 v = row[j];
            if (!bits_is_zero_any_sign(v)) {
                w |= 1u << j;
                if (bits_is_nonfinite(v)) b.nfin_n = u16(b.nfin_n + 1u);
            }
            if (bits_is_negzero(v)) b.negz_n = u16(b.negz_n + 1u);
        }
        b.act[t] = w;
    }
}

static u32 count_entry_stream(W2AggEntry* dst, u32 slot, const Operands& o) {
    W2AggFoldState st;
    u32 err = entry_begin(st, slot, o.C, o.K);
    if (err) return err;
    for (u32 g = 0u; g < o.G; ++g) {
        BlockWords b;
        make_block_words(o, g, b);
        fold32_words(st, b.act, o.C, b.negz_n, b.nfin_n, b.reject);
    }
    return entry_end(st, dst);
}

// ---------------- independent oracle (per-column array + scans) ----------------
static W2AggEntry oracle_entry(u32 slot, const Operands& o) {
    W2AggEntry e;
    std::memset(&e, 0, sizeof(e));
    e.slot = u8(slot);
    e.C = u8(o.C);
    e.blocks = u16(o.G);
    std::vector<u8> col(o.K, 0u);
    u32 err = 0u;
    auto sat = [&](u16& f, u32 add) {
        const u32 s = u32(f) + add;
        if (s > 0xffffu) {
            f = 0xffffu;
            err |= kErrOverflow;
        } else {
            f = u16(s);
        }
    };
    // pass 1: per-column occupancy + negzero/nonfinite counts (raw scan)
    for (u32 t = 0u; t < o.C; ++t) {
        for (u32 k = 0u; k < o.K; ++k) {
            const u32 v = o.vals[size_t(t) * o.K + k];
            if (!bits_is_zero_any_sign(v)) ++col[k];
            if (bits_is_negzero(v)) ++e.negzero_pos;
            if (bits_is_nonfinite(v)) ++e.nonfinite_pos;
        }
    }
    // pass 2: histogram/sum/A
    std::vector<u32> oc(kMaxC + 1u, 0u);
    u32 Asum = 0u, psum = 0u;
    for (u32 k = 0u; k < o.K; ++k) {
        if (col[k] > o.C) return e;
        ++oc[col[k]];
        Asum += col[k] > 0u ? 1u : 0u;
        psum += col[k];
    }
    for (u32 r = 0u; r <= kMaxC; ++r) sat(e.occ[r], oc[r]);
    sat(e.A, Asum);
    sat(e.sumpos, psum);
    // pass 3: aligned groups
    u32 h8 = 0, f8 = 0, h16 = 0, h32 = 0, f32 = 0;
    for (u32 base = 0u; base < o.K; base += 8u) {
        bool any = false, full = true;
        for (u32 j = 0u; j < 8u; ++j) {
            const bool a = col[base + j] > 0u;
            any |= a;
            full &= a;
        }
        h8 += any;
        f8 += full;
    }
    for (u32 base = 0u; base < o.K; base += 16u) {
        bool any = false;
        for (u32 j = 0u; j < 16u; ++j) any |= col[base + j] > 0u;
        h16 += any;
    }
    for (u32 base = 0u; base < o.K; base += 32u) {
        bool any = false, full = true;
        for (u32 j = 0u; j < 32u; ++j) {
            const bool a = col[base + j] > 0u;
            any |= a;
            full &= a;
        }
        h32 += any;
        f32 += full;
    }
    sat(e.H8, h8);
    sat(e.F8, f8);
    sat(e.H16, h16);
    sat(e.H32, h32);
    sat(e.F32, f32);
    // pass 4: runs
    {
        u32 kd = 0u, ln = 0u;
        auto fl = [&](u32 kd2, u32 ln2) {
            if (ln2 == 0u) return;
            const u32 b = run_bucket(ln2);
            if (kd2 == 1u) {
                sat(e.run_act[b], 1u);
                if (ln2 > e.max_act) e.max_act = u16(std::min<u32>(ln2, 0xffffu));
            } else {
                sat(e.run_zero[b], 1u);
                if (ln2 > e.max_zero) e.max_zero = u16(std::min<u32>(ln2, 0xffffu));
            }
        };
        for (u32 k = 0u; k < o.K; ++k) {
            const u32 kd2 = col[k] ? 1u : 2u;
            if (kd2 != kd) {
                fl(kd, ln);
                if (kd2 == 1u) sat(e.runs_act, 1u);
                else sat(e.runs_zero, 1u);
                kd = kd2;
                ln = 1u;
            } else {
                ++ln;
            }
        }
        fl(kd, ln);
    }
    sat(e.reject_blocks, o.reject_blocks);
    if (err & kErrOverflow) e.flags |= kEFlagOverflow;
    if (o.reject_blocks != 0u) e.flags |= kEFlagBlockReject;
    if (o.nonfinite_pos != 0u) e.flags |= kEFlagNonFinite;
    e.reserved = 0u;
    return e;
}

static bool entry_eq(const W2AggEntry& a, const W2AggEntry& b) {
    return std::memcmp(&a, &b, sizeof(a)) == 0;
}

// ---------------- synthetic logits ----------------
struct SynthCfg {
    const char* name;
    double rho;        // cross-position correlation of logits
    double sigma;
    double bias;
    bool clustered;    // 40% of 32-blocks drive logits negative (dead blocks)
};
static void gen_logits(Rng& r, u32 C, u32 K, const SynthCfg& cfg,
                       std::vector<u32>& logits) {
    logits.assign(size_t(C) * K, 0u);
    const double a = std::sqrt(cfg.rho), b = std::sqrt(1.0 - cfg.rho);
    for (u32 k = 0u; k < K; ++k) {
        const double shared = r.gauss();
        double bias_k = cfg.bias;
        if (cfg.clustered) {
            const u64 blk = (k / 32u);
            // deterministic pseudo-random block class
            const double h = std::fmod(double(blk * 2654435761u % 1000u) * 0.001,
                                       1.0);
            if (h < 0.40) bias_k = -6.0;  // dead 32-block
        }
        for (u32 t = 0u; t < C; ++t) {
            const double z = a * shared + b * r.gauss();
            const double y = bias_k + cfg.sigma * z;
            logits[size_t(t) * K + k] = logit_bf16(y);
        }
    }
}

// ---------------- tests ----------------
static void test_sizes_privacy() {
    std::printf("LAYOUT sizeof_entry=%zu sizeof_dispatch=%zu slots=%u\n",
                sizeof(W2AggEntry), sizeof(W2AggDispatch), kMaxSlots);
    check(sizeof(W2AggEntry) == 86u, "entry 86B");
    check(sizeof(W2AggDispatch) <= 3840u, "dispatch <=3.75KiB");
    check(std::is_trivially_copyable<W2AggDispatch>::value, "dispatch trivially copyable");
    check(std::is_standard_layout<W2AggDispatch>::value, "dispatch standard layout");
}

static void test_oracle_parity() {
    const u32 Ks[] = {64u, 160u, 2400u, 7552u};
    const u32 Cs[] = {1u, 2u, 4u, 8u};
    const SynthCfg cfgs[] = {
        {"iid", 0.0, 1.6, -0.2, false},
        {"clump", 0.5, 1.4, -0.1, true},
    };
    u64 seed = 1000;
    for (u32 K : Ks) {
        for (u32 C : Cs) {
            for (int m = 0; m < N_MODES; ++m) {
                for (const SynthCfg& cfg : cfgs) {
                    Rng r(seed++);
                    std::vector<u32> logits;
                    gen_logits(r, C, K, cfg, logits);
                    Operands o;
                    build_operands(Mode(m), logits, C, K, o);
                    // poison output entry to catch unwritten bytes
                    W2AggEntry got;
                    std::memset(&got, 0xA5, sizeof(got));
                    const u32 err = count_entry_stream(&got, 3u, o);
                    const W2AggEntry want = oracle_entry(3u, o);
                    bool ok = (err == 0u) && entry_eq(got, want);
                    if (!ok) {
                        std::printf(
                            "  mismatch K=%u C=%u mode=%s cfg=%s err=%u "
                            "A=%u/%u H32=%u/%u runs=%u/%u flags=%u/%u\n",
                            K, C, mode_name(Mode(m)), cfg.name, err, got.A,
                            want.A, got.H32, want.H32, got.runs_act,
                            want.runs_act, got.flags, want.flags);
                    }
                    check(ok, "oracle parity");
                }
            }
        }
    }
    // small fuzz: G=1..4, C=1..8, raw direct finite words
    for (u32 i = 0u; i < 200u; ++i) {
        Rng r(5000u + i);
        const u32 C = u32(1 + (r.next() % 8u));
        const u32 G = u32(1 + (r.next() % 4u));
        const u32 K = G * 32u;
        Operands o;
        o.C = C;
        o.K = K;
        o.G = G;
        o.vals.assign(size_t(C) * K, 0u);
        o.reject_g.assign(G, 0u);
        for (size_t q = 0; q < o.vals.size(); ++q) {
            const u32 pick = u32(r.next() % 10u);
            if (pick < 5u) o.vals[q] = 0u;
            else if (pick == 5u) o.vals[q] = 0x80000000u;
            else o.vals[q] = f32_to_bits(float(0.01 * double(1 + (r.next() % 500u))));
        }
        for (u32 g = 0u; g < G; ++g) o.reject_g[g] = u8(r.next() & 1u);
        o.reject_blocks = 0;
        for (u32 g = 0u; g < G; ++g) o.reject_blocks += o.reject_g[g];
        o.negzero_pos = 0;
        o.nonfinite_pos = 0;
        for (u32 v : o.vals) {
            if (bits_is_negzero(v)) ++o.negzero_pos;
            if (bits_is_nonfinite(v)) ++o.nonfinite_pos;
        }
        W2AggEntry got;
        const u32 err = count_entry_stream(&got, 0u, o);
        const W2AggEntry want = oracle_entry(0u, o);
        check(err == 0u && entry_eq(got, want), "fuzz oracle parity");
    }
    std::printf("TEST oracle_parity done checks=%d fails=%d\n", g_checks, g_fail);
}

static Operands direct_operands(u32 C, u32 K, const std::vector<u32>& vals) {
    Operands o;
    o.C = C;
    o.K = K;
    o.G = K / 32u;
    o.vals = vals;
    o.reject_g.assign(o.G, 0u);
    for (u32 v : vals) {
        if (bits_is_negzero(v)) ++o.negzero_pos;
        if (bits_is_nonfinite(v)) ++o.nonfinite_pos;
    }
    return o;
}

static void test_signed_zero() {
    const u32 K = 128u, C = 4u;
    std::vector<u32> plus(size_t(C) * K, 0u), minus = plus;
    Rng r(77);
    for (size_t i = 0; i < plus.size(); ++i) {
        if ((r.next() % 3u) != 0u) {
            const u32 v = f32_to_bits(float(0.25 + 0.25 * double(r.next() % 8u)));
            plus[i] = v;
            // some positions same col make union runs/groups
            minus[i] = v;
        } else if ((r.next() & 1u) == 0u) {
            minus[i] = 0x80000000u;  // negative zero
        }
    }
    // force an all-negzero col and mixed col
    for (u32 t = 0u; t < C; ++t) {
        minus[size_t(t) * K + 5u] = 0x80000000u;
        plus[size_t(t) * K + 5u] = 0u;
        minus[size_t(t) * K + 6u] = (t & 1u) ? 0x80000000u : f32_to_bits(1.0f);
        plus[size_t(t) * K + 6u] = (t & 1u) ? 0u : f32_to_bits(1.0f);
    }
    Operands oa = direct_operands(C, K, plus), ob = direct_operands(C, K, minus);
    W2AggEntry ea, eb;
    check(count_entry_stream(&ea, 0u, oa) == 0u, "signedzero plus build");
    check(count_entry_stream(&eb, 0u, ob) == 0u, "signedzero minus build");
    check(entry_eq(ea, oracle_entry(0u, oa)), "signedzero plus oracle");
    check(entry_eq(eb, oracle_entry(0u, ob)), "signedzero minus oracle");
    W2AggEntry want_ab = ea;
    want_ab.negzero_pos = ob.negzero_pos > 0xffff ? 0xffff : u16(ob.negzero_pos);
    want_ab.flags = eb.flags;
    check(entry_eq(eb, want_ab), "signedzero only negzero field changes");
    check(eb.negzero_pos > 0u && eb.A == ea.A && eb.H32 == ea.H32 &&
              eb.runs_act == ea.runs_act,
          "negzero inactive, counted separately");
    // negative control: positive-zero-only predicate (bits==0) must differ
    u32 bad_A = 0u;
    for (u32 k = 0u; k < K; ++k) {
        bool act = false;
        for (u32 t = 0u; t < C; ++t)
            if (ob.vals[size_t(t) * K + k] != 0u) act = true;
        bad_A += act;
    }
    check(bad_A > eb.A, "neg control bits==0 predicate overcounts -0");
    // direct BF16 mode tiny positive/negative underflow -> +0
    check(act_moe_bf16_bits(logit_bf16(-1e-30)) == 0u, "moe tiny neg -> +0");
    check(act_moe_bf16_bits(logit_bf16(1e-30)) == 0u ||
              !bits_is_zero_any_sign(act_moe_bf16_bits(logit_bf16(1e-30))),
          "moe tiny pos either subnormal or 0");
    std::printf("TEST signed_zero done checks=%d fails=%d negzero_pos=%u "
                "bad_A=%u good_A=%u\n",
                g_checks, g_fail, eb.negzero_pos, bad_A, eb.A);
}

static void test_nonfinite() {
    const u32 K = 96u, C = 3u;
    std::vector<u32> vals(size_t(C) * K, 0u);
    vals[0] = 0x7fc00000u;               // qNaN
    vals[1] = 0x7f800000u;               // +Inf
    vals[2] = 0xff800000u;               // -Inf
    vals[K + 4] = 0x7fa00000u;           // signaling NaN bits
    vals[2 * K + 33] = 0x7f800000u;      // +Inf in block 1
    vals[2 * K + 34] = f32_to_bits(0.5f);
    Operands o = direct_operands(C, K, vals);
    W2AggEntry got;
    check(count_entry_stream(&got, 1u, o) == 0u, "nonfinite build");
    check(entry_eq(got, oracle_entry(1u, o)), "nonfinite oracle");
    check(got.nonfinite_pos == o.nonfinite_pos && got.nonfinite_pos > 0u,
          "nonfinite count exact");
    check((got.flags & kEFlagNonFinite) != 0u, "nonfinite flag set");
    check(got.A == 6u, "nonfinite active not suppressed");
    // negative control: NaN treated as zero hides active/nonfinite
    u32 zero_pred_A = 0u;
    for (u32 k = 0u; k < K; ++k) {
        bool act = false;
        for (u32 t = 0u; t < C; ++t) {
            const u32 v = o.vals[size_t(t) * K + k];
            const bool isz = bits_is_zero_any_sign(v) || bits_is_nonfinite(v);
            if (!isz) act = true;
        }
        zero_pred_A += act;
    }
    check(zero_pred_A < got.A, "neg control NaN-as-zero undercounts");
    // logits: NaN block reject in MXFP8, never silently zero
    Rng r(88);
    SynthCfg cfg{"nonfin", 0.0, 1.5, 0.0, false};
    std::vector<u32> logits;
    gen_logits(r, 2u, K, cfg, logits);
    logits[0] = 0x7fc00000u;
    logits[K + 40] = 0x7f800000u;  // +Inf W1 logit -> tanh->16->256 finite
    logits[K + 70] = 0xff800000u;  // -Inf -> 0
    Operands om;
    build_operands(MXFP8, logits, 2u, K, om);
    check(om.reject_g[0] == 1u && om.reject_blocks == 1u,
          "mxfp8 NaN block rejected");
    W2AggEntry em;
    check(count_entry_stream(&em, 0u, om) == 0u, "mxfp8 reject build");
    check(entry_eq(em, oracle_entry(0u, om)), "mxfp8 reject oracle");
    check((em.flags & kEFlagBlockReject) != 0u &&
              (em.flags & kEFlagNonFinite) != 0u && em.reject_blocks == 1u,
          "mxfp8 reject/nonfinite flags");
    check(em.nonfinite_pos >= 1u, "mxfp8 reject nonfinite counted");
    // +Inf logit finite 256 (official tanh clamp); -Inf -> 0; NaN -> NaN
    const u32 p_inf = act_moe_bf16_bits(0x7f800000u);
    const u32 n_inf = act_moe_bf16_bits(0xff800000u);
    check(p_inf == f32_to_bits(256.0f), "+Inf logit -> 256 finite");
    check(n_inf == 0u, "-Inf logit -> +0");
    check(bits_is_nonfinite(act_moe_bf16_bits(0x7fc00000u)), "NaN logit -> NaN");
    std::printf("TEST nonfinite done checks=%d fails=%d A=%u nf=%u rej=%u\n",
                g_checks, g_fail, got.A, got.nonfinite_pos, em.reject_blocks);
}

static void build_dispatch_sample(W2AggDispatch* d, u32 epoch, u32 seq, u32 K,
                                  u32 U, const std::vector<Operands>& os) {
    std::memset(d, 0xAB, sizeof(*d));
    check(dispatch_begin(d, epoch, seq, K) == 0u, "dispatch_begin");
    for (u32 z = 0u; z < U; ++z) {
        check(entry_register(d, z, os[z].C) == 0u, "entry_register");
        W2AggEntry e;
        check(count_entry_stream(&e, z, os[z]) == 0u, "stream build");
        check(entry_commit(d, z, e) == 0u, "entry_commit");
    }
    check(dispatch_seal(d, U) == 0u, "dispatch_seal");
}

static void test_rounding_modes() {
    // Exhaustive BF16 logit sweep: dense store-cast vs MoE clamp-cast+square.
    u32 z_diff = 0u, v_diff = 0u, mid_z_diff = 0u;
    for (u32 raw = 0u; raw < 65536u; ++raw) {
        const u32 y = u32(raw) << 16u;
        const u32 d = act_dense_bf16_bits(y);
        const u32 m = act_moe_bf16_bits(y);
        if (bits_is_zero_any_sign(d) != bits_is_zero_any_sign(m)) ++z_diff;
        if (d != m) ++v_diff;
        const u32 mid = relu2_f32_bits(y);
        const u32 cm = f32_to_bf16_as_f32(mid);
        if (bits_is_zero_any_sign(cm) != bits_is_zero_any_sign(m)) ++mid_z_diff;
    }
    std::printf("ROUND_SWEEP bf16_inputs=65536 zero_partition_diff=%u "
                "value_diff=%u mid_cast_zero_diff=%u\n",
                z_diff, v_diff, mid_z_diff);
    check(z_diff == 0u, "dense/moe bf16 zero partition identical over all BF16");
    check(mid_z_diff == 0u, "mid-cast zero partition identical over all BF16");
    // MXFP8 block: exact MoE activation path vs mid cast path
    u32 val_diff = 0u, zero_word_diff = 0u, union_diff = 0u, block_total = 0u;
    Rng r(31337);
    for (u32 i = 0u; i < 400u; ++i) {
        std::vector<u32> logits(32);
        for (u32 j = 0u; j < 32u; ++j) {
            const double y = -1.0 + 3.0 * r.uni();
            logits[j] = logit_bf16(y);
        }
        u32 a[32], b[32], tmp[32];
        for (u32 j = 0u; j < 32u; ++j) tmp[j] = act_moe_bf16_bits(logits[j]);
        const bool oka = mxfp8_block_round32(tmp, a);
        for (u32 j = 0u; j < 32u; ++j)
            tmp[j] = f32_to_bf16_as_f32(relu2_f32_bits(logits[j]));
        const bool okb = mxfp8_block_round32(tmp, b);
        u32 za = 0u, zb = 0u;
        for (u32 j = 0u; j < 32u; ++j) {
            if (!bits_is_zero_any_sign(a[j])) za |= 1u << j;
            if (!bits_is_zero_any_sign(b[j])) zb |= 1u << j;
        }
        ++block_total;
        if (oka != okb || std::memcmp(a, b, sizeof(a)) != 0) ++val_diff;
        if (za != zb) ++zero_word_diff;
        if ((za != 0u) != (zb != 0u)) ++union_diff;
    }
    std::printf("ROUND_MXFP8 blocks=%u value_diff=%u zero_word_diff=%u "
                "block_union_diff=%u\n",
                block_total, val_diff, zero_word_diff, union_diff);
    check(zero_word_diff == 0u, "mxfp8 block zero word identical mid vs moe");
    // Counter parity: mid-buffer tap vs logits-exact tap over K=2400 C=4
    u32 entry_diff = 0u;
    SynthCfg cfg{"round", 0.4, 1.5, -0.15, false};
    for (u32 i = 0u; i < 16u; ++i) {
        Rng rr(21000u + i);
        std::vector<u32> logits;
        gen_logits(rr, 4u, 2400u, cfg, logits);
        std::vector<u32> mid(logits.size());
        for (size_t q = 0; q < logits.size(); ++q)
            mid[q] = relu2_f32_bits(logits[q]);
        Operands oa, ob;
        build_operands(MXFP8, logits, 4u, 2400u, oa);
        ob = Operands{};
        ob.C = 4u;
        ob.K = 2400u;
        ob.G = 75u;
        ob.vals.assign(4u * 2400u, 0u);
        ob.reject_g.assign(75u, 0u);
        round_mid_vals(MXFP8, mid.data(), 4u, 2400u, ob.vals.data(),
                       ob.reject_g.data());
        W2AggEntry ea{}, eb{};
        count_entry_stream(&ea, 0u, oa);
        count_entry_stream(&eb, 0u, ob);
        if (!entry_eq(ea, eb)) ++entry_diff;
    }
    std::printf("ROUND_MXFP8_ENTRY K=2400 C=4 seeds=16 mid_cast_vs_exact_diff=%u\n",
                entry_diff);
    check(entry_diff == 0u, "mid tap equals exact MoE activation on synthetic");
    std::printf("TEST rounding_modes done checks=%d fails=%d\n", g_checks,
                g_fail);
}

static void test_stale_faults() {
    const u32 K = 64u, U = 4u;
    Rng r(301);
    SynthCfg cfg{"stale", 0.3, 1.5, -0.1, false};
    std::vector<Operands> os(U);
    for (u32 z = 0u; z < U; ++z) {
        std::vector<u32> logits;
        gen_logits(r, 1u + (z % 4u), K, cfg, logits);
        build_operands(MXFP8, logits, 1u + (z % 4u), K, os[z]);
    }
    W2AggDispatch d;
    build_dispatch_sample(&d, 7u, 1u, K, U, os);
    check(dispatch_verify(&d) == 0u, "sealed verifies");

    // 1. unopened 0xAA buffer -> stale/magic reject
    W2AggDispatch stale;
    std::memset(&stale, 0xAA, sizeof(stale));
    check(entry_register(&stale, 0u, 1u) == kErrBadMagic, "0xAA unopened bad magic");
    check(entry_commit(&stale, 0u, W2AggEntry{}) == kErrBadMagic,
          "0xAA commit rejected");
    check(dispatch_verify(&stale) != 0u, "0xAA verify rejected");

    // 2. sealed reuse without begin -> stale
    check(entry_register(&d, 0u, 1u) == kErrStale, "sealed entry_register stale");
    check(dispatch_seal(&d, U) == kErrStale, "sealed reseal stale");
    check(dispatch_verify(&d) == 0u, "failed stale ops did not mutate sealed");

    // 3. double begin / end without begin / wrong slot / wrong C / wrong K
    W2AggDispatch d2;
    check(dispatch_begin(&d2, 9u, 2u, K) == 0u, "begin d2");
    check(entry_register(&d2, 0u, 2u) == 0u, "register slot0");
    check(entry_register(&d2, 0u, 2u) == kErrInProgress, "double register");
    check(entry_commit(&d2, 1u, W2AggEntry{}) == kErrStale, "commit unstarted");
    check(entry_register(&d2, 0u, 9u) == kErrC, "C>8 rejected");
    check(dispatch_seal(&d2, 1u) == kErrInProgress, "seal with open slot");
    W2AggEntry e0;
    std::memset(&e0, 0, sizeof(e0));
    e0.slot = 0u;
    e0.C = 2u;
    check(entry_commit(&d2, 0u, e0) == 0u, "commit slot0");
    check(dispatch_seal(&d2, 2u) == kErrMissingSlot, "missing slot1");
    check(dispatch_verify(&d2) != 0u, "open dispatch unsealed");

    // 4. short block count / order
    {
        W2AggFoldState st{};
        W2AggEntry e{};
        check(entry_end(st, &e) == kErrStale, "end without begin stale");
        check(entry_begin(st, 0u, 1u, K) == 0u, "begin state");
        BlockWords b{};
        fold32_words(st, b.act, 1u, 0u, 0u, 0u);  // only 1 of 2 blocks
        const u32 err = entry_end(st, &e);
        check((err & kErrBlockCount) != 0u, "short blocks rejected");
        check((e.flags & kEFlagShape) != 0u, "short blocks shape flag");
        // extra fold past expected
        check(entry_begin(st, 0u, 1u, K) == 0u, "begin state2");
        for (int i = 0; i < 3; ++i) fold32_words(st, b.act, 1u, 0u, 0u, 0u);
        const u32 err2 = entry_end(st, &e);
        check((err2 & kErrBlockOrder) != 0u || (err2 & kErrBlockCount) != 0u,
              "extra block rejected");
    }

    // 5. stale carry leak: reuse fold state without begin must error, not drift
    {
        W2AggFoldState st{};
        W2AggEntry e{};
        check(entry_begin(st, 0u, 2u, K) == 0u, "carry begin");
        BlockWords b{};
        b.act[0] = 0xffffffffu;  // ends active -> open carry len 32
        fold32_words(st, b.act, 2u, 0u, 0u, 0u);
        fold32_words(st, b.act, 2u, 0u, 0u, 0u);
        check(entry_end(st, &e) == 0u, "carry entry A");
        check(e.max_act == 64u && e.runs_act == 1u, "carry merged 64");
        // controller forgets entry_begin for next entry: next fold rejected
        fold32_words(st, b.act, 2u, 0u, 0u, 0u);
        check((st.err & kErrBlockOrder) != 0u, "unreset state block rejected");
    }

    // 6. stale tail slot after shrink U: old bytes invalidate verify
    {
        W2AggDispatch ds;
        std::vector<Operands> more(U);
        for (u32 z = 0u; z < U; ++z) {
            std::vector<u32> logits;
            gen_logits(r, 1u, K, cfg, logits);
            build_operands(BF16_MOE, logits, 1u, K, more[z]);
        }
        build_dispatch_sample(&ds, 11u, 3u, K, U, more);
        check(dispatch_verify(&ds) == 0u, "U=4 sample verify");
        // new smaller dispatch in same buffer: begin zeroes tail
        check(dispatch_begin(&ds, 12u, 4u, K) == 0u, "shrink begin");
        check(entry_register(&ds, 0u, more[0].C) == 0u, "shrink reg0");
        W2AggEntry e;
        count_entry_stream(&e, 0u, more[0]);
        entry_commit(&ds, 0u, e);
        check(dispatch_seal(&ds, 1u) == 0u, "shrink seal");
        check(dispatch_verify(&ds) == 0u, "shrink verify zero tail");
        W2AggDispatch corrupt = ds;
        reinterpret_cast<u8*>(&corrupt.e[2])[3] ^= 0x5Au;
        check(dispatch_verify(&corrupt) == kErrChecksum, "tail corruption checksum");
        corrupt = ds;
        corrupt.e[2].C = 1u;
        corrupt.checksum = dispatch_hash(&corrupt);
        check(dispatch_verify(&corrupt) == kErrZeroBytes,
              "rehash stale tail still rejected");
    }

    // 7. exhaustive single-byte flips all rejected; semantic corruptions with
    // recomputed checksum rejected by invariants.
    {
        W2AggDispatch keep = d;
        size_t rejected = 0u, total = 0u;
        u8* base = reinterpret_cast<u8*>(&keep);
        for (size_t i = 0; i < sizeof(W2AggDispatch); ++i) {
            for (u8 x : {u8(0x01), u8(0x80), u8(0xff)}) {
                W2AggDispatch t = d;
                reinterpret_cast<u8*>(&t)[i] ^= x;
                ++total;
                if (dispatch_verify(&t) != 0u) ++rejected;
            }
        }
        (void)base;
        check(rejected == total, "all single-byte flips rejected");
        // semantic corruptions + recomputed checksum
        W2AggDispatch s = d;
        s.C_hist[1] ^= 1u;
        s.checksum = dispatch_hash(&s);
        check(dispatch_verify(&s) != 0u, "C_hist corruption invariant");
        s = d;
        s.union_A_sum += 1u;
        s.checksum = dispatch_hash(&s);
        check(dispatch_verify(&s) != 0u, "total corruption invariant");
        s = d;
        s.e[0].run_act[0] ^= 1u;
        s.checksum = dispatch_hash(&s);
        check(dispatch_verify(&s) != 0u, "run bucket sum invariant");
        s = d;
        s.e[0].flags |= kEFlagShape;
        s.checksum = dispatch_hash(&s);
        check(dispatch_verify(&s) != 0u, "shape flag invariant");
        std::printf(
            "TEST stale_faults done checks=%d fails=%d flips_rejected=%zu/%zu\n",
            g_checks, g_fail, rejected, total);
    }
}

static void test_reader_loss() {
    // (a) mask-loss witness: two 8-active patterns mirror-symmetric in zero
    // runs and identically aligned -> identical stored aggregate, different masks
    const u32 K = 512u;
    std::vector<u32> va(size_t(K), 0u), vb(size_t(K), 0u);
    for (u32 j = 0u; j < 8u; ++j) {
        va[128u + j] = f32_to_bits(1.0f);  // leading 128, trailing 376
        vb[376u + j] = f32_to_bits(1.0f);  // leading 376, trailing 128
    }
    Operands oa = direct_operands(1u, K, va), ob = direct_operands(1u, K, vb);
    W2AggDispatch da, db;
    // manual build U=1
    auto one = [&](W2AggDispatch* d, const Operands& o) {
        dispatch_begin(d, 1u, 1u, K);
        entry_register(d, 0u, o.C);
        W2AggEntry e;
        count_entry_stream(&e, 0u, o);
        entry_commit(d, 0u, e);
        dispatch_seal(d, 1u);
        return dispatch_verify(d);
    };
    check(one(&da, oa) == 0u && one(&db, ob) == 0u, "reader witness verifies");
    check(std::memcmp(&da, &db, sizeof(da)) == 0,
          "different columns -> identical stored aggregate");
    check(va != vb, "columns actually differ");
    // privacy: same zero pattern, different magnitudes -> identical payload
    {
        std::vector<u32> vc(size_t(K), 0u);
        for (u32 j = 0u; j < 8u; ++j) vc[128u + j] = f32_to_bits(7.25f);
        Operands oc = direct_operands(1u, K, vc);
        W2AggDispatch dc;
        check(one(&dc, oc) == 0u && std::memcmp(&da, &dc, sizeof(da)) == 0,
              "magnitudes/identity not persisted");
    }
    // (b) run bucket quantization loss: runs 100,50,20,10,5,2,1
    {
        std::vector<u32> lens = {100, 50, 20, 10, 5, 2, 1};
        u32 total = 0;
        for (u32 l : lens) total += l + 1u;
        total = ((total + 31u) / 32u) * 32u;
        std::vector<u32> v(total, 0u);
        u32 p = 0u;
        double abs_err = 0.0;
        static const double mids[8] = {1.0, 2.0, 3.0, 5.5, 11.5, 23.5, 47.5, 96.0};
        // 64+ midpoint using actual max for one run is optimistic; use 64 lower
        // bound for unbounded bucket -> underestimate 36.
        for (u32 l : lens) {
            for (u32 j = 0u; j < l; ++j) v[p + j] = f32_to_bits(1.0f);
            const u32 b = run_bucket(l);
            const double est = (b == 7u) ? 64.0 : mids[b];
            abs_err += std::fabs(est - double(l));
            p += l + 1u;
        }
        Operands o = direct_operands(1u, total, v);
        W2AggEntry e;
        count_entry_stream(&e, 0u, o);
        const W2AggEntry want = oracle_entry(0u, o);
        check(entry_eq(e, want), "run buckets oracle");
        u32 bucket_runs = 0u;
        for (u32 b = 0u; b < 8u; ++b) bucket_runs += e.run_act[b];
        check(bucket_runs == lens.size() && e.max_act == 100u,
              "buckets count runs, max exact");
        check(e.run_act[7] == 1u, "100 in 64+ bucket");
        std::printf("READER_LOSS run_bucket_mae=%.3f n=%zu exact_max=%u "
                    "bucket64=%u\n",
                    abs_err / double(lens.size()), lens.size(), e.max_act,
                    e.run_act[7]);
    }
    // (c) saturation loss at K*C > 65535: K=8192 C=8 all active
    {
        const u32 K2 = 8192u, C2 = 8u;
        Operands o;
        o.C = C2;
        o.K = K2;
        o.G = K2 / 32u;
        o.vals.assign(size_t(C2) * K2, f32_to_bits(1.0f));
        o.reject_g.assign(o.G, 0u);
        W2AggDispatch d;
        dispatch_begin(&d, 5u, 1u, K2);
        entry_register(&d, 0u, C2);
        W2AggEntry e;
        const u32 err = count_entry_stream(&e, 0u, o);
        entry_commit(&d, 0u, e);
        const u32 se = dispatch_seal(&d, 1u);
        const u32 ve = dispatch_verify(&d);
        check(err == 0u && se == 0u && ve == 0u, "overflow entry seals/verifies");
        check(e.flags & kEFlagOverflow && d.flags & kDFlagAnyOverflow,
              "overflow flagged");
        check(e.sumpos == 65535u, "sumpos saturates 65535");
        const u64 true_sum = u64(K2) * C2;
        check(true_sum == 65536u && true_sum - e.sumpos == 1u,
              "saturation reader loss == 1");
        check(entry_eq(e, oracle_entry(0u, o)), "overflow oracle exact");
        std::printf("READER_LOSS saturation K=%u C=%u stored_sumpos=%u true=%llu "
                    "loss=%llu flag=%u\n",
                    K2, C2, e.sumpos, (unsigned long long)true_sum,
                    (unsigned long long)(true_sum - e.sumpos),
                    unsigned(e.flags & kEFlagOverflow));
        // safe envelope: K*C<=65535
        const u32 ksafe = 65535u / C2;  // 8191
        const u32 Ksafe = (ksafe / 32u) * 32u;
        Operands ok;
        ok.C = C2;
        ok.K = Ksafe;
        ok.G = Ksafe / 32u;
        ok.vals.assign(size_t(C2) * Ksafe, f32_to_bits(1.0f));
        ok.reject_g.assign(ok.G, 0u);
        W2AggEntry ek;
        check(count_entry_stream(&ek, 0u, ok) == 0u &&
                  !(ek.flags & kEFlagOverflow) && ek.sumpos == Ksafe * C2,
              "safe K*C no overflow");
        std::printf("READER_LOSS safe_K=%u C=%u sumpos=%u no_overflow\n", Ksafe,
                    C2, ek.sumpos);
    }
    // (d) mask re-read charge
    const u32 U = 40u, K2 = 2400u, G = K2 / 32u;
    const size_t masks = size_t(U) * G * 4u;
    const size_t glists = size_t(U) * 32u * G;
    const size_t counts = size_t(U) * 32u * 2u;
    const size_t order = size_t(U) * 16u;
    std::printf("READER_LOSS mask_meta_bytes=%zu (masks=%zu glists=%zu "
                "counts=%zu order=%zu) counter_bytes=%zu reread_C1=%zu "
                "reread_C4=%zu reread_C8=%zu\n",
                masks + glists + counts + order, masks, glists, counts, order,
                sizeof(W2AggDispatch), size_t(K2) * 4u, size_t(K2) * 4u * 4u,
                size_t(K2) * 4u * 8u);
    check(sizeof(W2AggDispatch) * 30u < masks + glists + counts + order,
          "counter smaller than meta");
    std::printf("TEST reader_loss done checks=%d fails=%d\n", g_checks, g_fail);
}

static void synthetic_table() {
    const u32 K = 2400u;
    const u32 experts = 8u;
    const SynthCfg cfgs[] = {
        {"iid_rho0", 0.0, 1.6, -0.25, false},
        {"corr_rho.5", 0.5, 1.6, -0.25, false},
        {"clustered", 0.5, 1.5, -0.1, true},
    };
    const Mode modes[] = {BF16_MOE, MXFP8};
    std::printf(
        "SYNTH cols: C cfg mode perpos_act union_act/K overlap/sumpos "
        "occ1..C(frac) H8/K8 H16/K16 H32/K32 F32/K32 runs_act runs0 max_a "
        "max0 A_min A_max analytic_union_K analytic_H32\n");
    // paired: identical logits per (cfg,C,expert) across modes
    for (Mode mode : modes) {
        for (size_t ci = 0u; ci < sizeof(cfgs) / sizeof(cfgs[0]); ++ci) {
            const SynthCfg& cfg = cfgs[ci];
            for (u32 C : {1u, 2u, 4u, 8u}) {
                double perpos = 0, union_f = 0, overlap = 0;
                double occ_f[kMaxC + 1u] = {};
                double h8f = 0, h16f = 0, h32f = 0, f32f = 0;
                double ra = 0, rz = 0, ma = 0, mz = 0;
                u32 amin = 0xffffffffu, amax = 0u, Asum = 0u, H32sum = 0u;
                std::vector<Operands> os(experts);
                for (u32 z = 0u; z < experts; ++z) {
                    Rng r(900000u + u64(ci) * 100000u + u64(C) * 1000u + z);
                    std::vector<u32> logits;
                    gen_logits(r, C, K, cfg, logits);
                    build_operands(mode, logits, C, K, os[z]);
                    W2AggEntry e;
                    count_entry_stream(&e, z, os[z]);
                    check(entry_eq(e, oracle_entry(z, os[z])), "synth oracle");
                    const double Kd = double(K);
                    perpos += double(e.sumpos) / (Kd * C);
                    union_f += double(e.A) / Kd;
                    overlap += double(e.sumpos - e.A) / std::max<double>(1.0, double(e.sumpos));
                    for (u32 q = 1u; q <= C; ++q) occ_f[q] += double(e.occ[q]) / Kd;
                    h8f += double(e.H8) / (Kd / 8.0);
                    h16f += double(e.H16) / (Kd / 16.0);
                    h32f += double(e.H32) / (Kd / 32.0);
                    f32f += double(e.F32) / (Kd / 32.0);
                    ra += e.runs_act;
                    rz += e.runs_zero;
                    ma += e.max_act;
                    mz += e.max_zero;
                    amin = std::min<u32>(amin, e.A);
                    amax = std::max<u32>(amax, e.A);
                    Asum += e.A;
                    H32sum += e.H32;
                }
                const double n = double(experts);
                const double p = perpos / n;
                const double q = 1.0 - std::pow(1.0 - p, double(C));
                const double zdead = 1.0 - p;
                const double pred_A = double(K) * q;
                const double pred_H32 =
                    double(K / 32u) * (1.0 - std::pow(zdead, 32.0 * C));
                std::printf(
                    "SYNTH %u %s %s %.4f %.4f %.4f",
                    C, cfg.name, mode_name(mode), p, union_f / n, overlap / n);
                for (u32 r = 1u; r <= C; ++r)
                    std::printf(" %.4f", occ_f[r] / n);
                std::printf(
                    " %.4f %.4f %.4f %.4f %.2f %.2f %.1f %.1f %u %u %.1f %.1f\n",
                    h8f / n, h16f / n, h32f / n, f32f / n, ra / n, rz / n,
                    ma / n, mz / n, amin, amax, pred_A, pred_H32);
                // verify dispatch totals across 8 entries
                W2AggDispatch d;
                dispatch_begin(&d, 1u, 1u, K);
                for (u32 z = 0u; z < experts; ++z) {
                    entry_register(&d, z, C);
                    W2AggEntry e;
                    count_entry_stream(&e, z, os[z]);
                    entry_commit(&d, z, e);
                }
                check(dispatch_seal(&d, experts) == 0u &&
                          dispatch_verify(&d) == 0u,
                      "synth dispatch seal/verify");
                check(d.union_A_sum == Asum && d.H32_sum == H32sum &&
                          d.C_hist[C] == experts,
                      "synth dispatch totals");
            }
        }
    }
    // mixed C batch: 8 slots with C = 8,4,4,2,2,2,1,1 -> C_hist + totals
    {
        std::vector<Operands> mixed;
        const u32 Cs[] = {8u, 4u, 4u, 2u, 2u, 2u, 1u, 1u};
        for (u32 z = 0u; z < 8u; ++z) {
            Rng r(12345u + z);
            SynthCfg cfg{"mix", 0.4, 1.5, -0.2, false};
            std::vector<u32> logits;
            gen_logits(r, Cs[z], K, cfg, logits);
            Operands o;
            build_operands(MXFP8, logits, Cs[z], K, o);
            mixed.push_back(o);
        }
        W2AggDispatch d;
        build_dispatch_sample(&d, 42u, 1u, K, 8u, mixed);
        check(dispatch_verify(&d) == 0u, "mixed verify");
        check(d.C_hist[1] == 2u && d.C_hist[2] == 3u && d.C_hist[4] == 2u &&
                  d.C_hist[8] == 1u && d.C_hist[0] == 0u,
              "mixed C_hist");
        std::printf(
            "MIXED U=8 C_hist=[%u,%u,%u,%u,%u,%u,%u,%u,%u] A_sum=%u "
            "sumpos=%u H32_sum=%u runs_a=%u runs_z=%u\n",
            d.C_hist[0], d.C_hist[1], d.C_hist[2], d.C_hist[3], d.C_hist[4],
            d.C_hist[5], d.C_hist[6], d.C_hist[7], d.C_hist[8],
            d.union_A_sum, d.sumpos_sum, d.H32_sum, d.runs_act_sum,
            d.runs_zero_sum);
    }
    std::printf("TEST synthetic done checks=%d fails=%d\n", g_checks, g_fail);
}

// ---------------- overhead bench ----------------
using Clock = std::chrono::steady_clock;
template <class F>
static double bench_ns(F&& f, int reps, int trials = 5) {
    std::vector<double> v;
    for (int tr = 0; tr < trials; ++tr) {
        auto t0 = Clock::now();
        for (int i = 0; i < reps; ++i) f();
        auto t1 = Clock::now();
        v.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() /
                    double(reps));
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static volatile u64 g_bsink = 0u;
__attribute__((noinline)) static void bw_pack(const Operands& o) {
    u64 a = 0u;
    for (u32 g = 0u; g < o.G; ++g) {
        BlockWords b;
        make_block_words(o, g, b);
        a ^= u64(b.act[0]) + b.negz_n * 3u + b.nfin_n;
    }
    g_bsink += a;
}
__attribute__((noinline)) static void bw_fold(const BlockWords* blocks, u32 G,
                                              u32 C, u32 K) {
    W2AggFoldState st;
    W2AggEntry e{};
    entry_begin(st, 0u, C, K);
    for (u32 g = 0u; g < G; ++g)
        fold32_words(st, blocks[g].act, C, blocks[g].negz_n, blocks[g].nfin_n,
                     blocks[g].reject);
    entry_end(st, &e);
    g_bsink += u64(e.A) + e.H32;
}
__attribute__((noinline)) static void bw_stream(const Operands& o) {
    W2AggEntry e;
    count_entry_stream(&e, 0u, o);
    g_bsink += u64(e.A) + e.runs_act;
}
__attribute__((noinline)) static void bw_oracle(const Operands& o) {
    const W2AggEntry q = oracle_entry(0u, o);
    g_bsink += q.A;
}
__attribute__((noinline)) static void bw_act(Mode mode, const u32* logits,
                                             u32 C, u32 K, u32* vals,
                                             u8* rej) {
    transform_vals(mode, logits, C, K, vals, rej);
    g_bsink += vals[0] + rej[0];
}
__attribute__((noinline)) static void bw_midround(Mode mode, const u32* mid,
                                                  u32 C, u32 K, u32* vals,
                                                  u8* rej) {
    round_mid_vals(mode, mid, C, K, vals, rej);
    g_bsink += vals[0] + rej[0];
}
__attribute__((noinline)) static void bw_reset(W2AggDispatch* d, u32 K) {
    g_bsink += dispatch_begin(d, 1u, 1u, K);
}
__attribute__((noinline)) static void bw_seal(W2AggDispatch* d, u32 U) {
    d->state = 1u;
    d->flags &= ~kDFlagSealed;
    g_bsink += dispatch_seal(d, U);
}
__attribute__((noinline)) static void bw_verify(const W2AggDispatch* d) {
    g_bsink += dispatch_verify(d);
}

static void bench() {
    const u32 K = 2400u, G = K / 32u;
    std::printf("BENCH core=dev_cpu ns_per_entry (median of 5 trials)\n");
    std::printf("BENCH cols_C mode act_round mid_round pack fold stream oracle "
                "fold/stream dram_read_B/entry\n");
    for (u32 C : {1u, 2u, 4u, 8u}) {
        SynthCfg cfg{"bench", 0.5, 1.6, -0.2, false};
        Rng r(4242u + C);
        std::vector<u32> logits;
        gen_logits(r, C, K, cfg, logits);
        Operands o;
        build_operands(MXFP8, logits, C, K, o);
        std::vector<u32> mid(logits.size());
        for (size_t q = 0; q < logits.size(); ++q)
            mid[q] = relu2_f32_bits(logits[q]);
        std::vector<u32> vals(size_t(C) * K);
        std::vector<u8> rej(G);
        std::vector<BlockWords> blocks(G);
        for (u32 g = 0u; g < G; ++g) make_block_words(o, g, blocks[g]);
        // full activation transform from logits vs rounding from mid buffer
        const double t_act = bench_ns(
            [&] { bw_act(MXFP8, logits.data(), C, K, vals.data(), rej.data()); },
            50, 3);
        const double t_mid = bench_ns(
            [&] { bw_midround(MXFP8, mid.data(), C, K, vals.data(), rej.data()); },
            100, 3);
        const double t_pack = bench_ns([&] { bw_pack(o); }, 500);
        const double t_fold =
            bench_ns([&] { bw_fold(blocks.data(), G, C, K); }, 500);
        const double t_stream = bench_ns([&] { bw_stream(o); }, 300);
        const double t_oracle = bench_ns([&] { bw_oracle(o); }, 50, 3);
        std::printf("BENCH %u mxfp8 %.0f %.0f %.0f %.0f %.0f %.0f %.3f %zu\n", C,
                    t_act, t_mid, t_pack, t_fold, t_stream, t_oracle,
                    t_fold / std::max(1.0, t_stream), size_t(C) * K * 4u);
    }
    // BF16_MOE cheaper pass, C=4
    {
        const u32 C = 4u;
        SynthCfg cfg{"bench", 0.5, 1.6, -0.2, false};
        Rng r(999u);
        std::vector<u32> logits;
        gen_logits(r, C, K, cfg, logits);
        Operands o;
        build_operands(BF16_MOE, logits, C, K, o);
        std::vector<u32> vals(size_t(C) * K);
        std::vector<u8> rej(G);
        std::vector<u32> mid(logits.size());
        for (size_t q = 0; q < logits.size(); ++q)
            mid[q] = relu2_f32_bits(logits[q]);
        const double t_act = bench_ns(
            [&] { bw_act(BF16_MOE, logits.data(), C, K, vals.data(), rej.data()); },
            100, 3);
        const double t_mid = bench_ns(
            [&] { bw_midround(BF16_MOE, mid.data(), C, K, vals.data(), rej.data()); },
            200, 3);
        const double t_stream = bench_ns([&] { bw_stream(o); }, 300);
        std::printf("BENCH %u bf16_moe %.0f %.0f - - %.0f - - %zu\n", C, t_act,
                    t_mid, t_stream, size_t(C) * K * 4u);
    }
    // fixed dispatch reset/seal/verify U=40
    {
        static W2AggDispatch d;
        const double t_reset = bench_ns([&] { bw_reset(&d, K); }, 1000);
        std::vector<Operands> os(40);
        for (u32 z = 0u; z < 40u; ++z) {
            Rng r(700u + z);
            SynthCfg cfg{"f", 0.2, 1.5, -0.2, false};
            std::vector<u32> logits;
            gen_logits(r, 1u, K, cfg, logits);
            build_operands(MXFP8, logits, 1u, K, os[z]);
        }
        std::memset(&d, 0, sizeof(d));
        dispatch_begin(&d, 1u, 1u, K);
        for (u32 z = 0u; z < 40u; ++z) {
            entry_register(&d, z, 1u);
            W2AggEntry e;
            count_entry_stream(&e, z, os[z]);
            entry_commit(&d, z, e);
        }
        const double t_seal = bench_ns([&] { bw_seal(&d, 40u); }, 500);
        const u32 ve = dispatch_verify(&d);
        if (ve != 0u) std::printf("  bench verify err=%u state=%u U=%u\n", ve, d.state, d.U);
        check(ve == 0u, "bench seal valid");
        const double t_verify = bench_ns([&] { bw_verify(&d); }, 500);
        std::printf("BENCH_FIXED reset_ns=%.0f seal_ns=%.0f verify_ns=%.0f "
                    "dispatch_bytes=%zu meta_U40_K2400_bytes=%zu\n",
                    t_reset, t_seal, t_verify, sizeof(W2AggDispatch),
                    size_t(40) * (K / 32u) * 4u + size_t(40) * 32u * (K / 32u) +
                        size_t(40) * 32u * 2u + size_t(40) * 16u);
    }
}

int main() {
    test_sizes_privacy();
    test_oracle_parity();
    test_signed_zero();
    test_nonfinite();
    test_rounding_modes();
    test_stale_faults();
    test_reader_loss();
    synthetic_table();
    bench();
    std::printf("RESULT: %s checks=%d failures=%d\n",
                g_fail == 0 ? "PASS" : "FAIL", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
