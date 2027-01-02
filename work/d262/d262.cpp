// D262: bind the 3 x 5632 wide-residual READ to the supplied upstream
// operations in cycle/neurons/official-wide_residual.txt, exercise the actual
// ME14 output -> reader -> next RMSNorm for T=1,2,4,8, compare plausible
// separate vs fused paths bitwise, and stop at the first irreducible
// unsupported operation with an exact counterexample.
//
// No upstream code is executed. All arithmetic here is strict IEEE host code
// (-fno-fast-math -ffp-contract=off). Evidence L1 math/ordering + L3 host only;
// native device arithmetic parity is NOT established.
#include "matched.cpp"
#include "me14_bridge.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace d262 {

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using f32 = float;

constexpr u32 kH = me14::kHidden;        // 5632, P/params.json dim
constexpr u32 kS = me14::kStreams;       // 3, residual.wide_residual.num_residuals
constexpr u32 kN = matched::N, kG = matched::G, kK = matched::K;
constexpr u32 kBlock = 8192u;            // triton.next_power_of_2(5632)
constexpr f32 kEps = 1e-5f;              // P/params.json norm_eps
constexpr f32 kMaxForget = 0.1f;         // residual.wide_residual.retention.max_forget
constexpr u32 kEpoch = 7u;
constexpr size_t kRec = matched::rec, kRaw = matched::raw;

u64 checks = 0, fails = 0;
void dcheck(bool ok, const std::string& name, const std::string& detail = std::string()) {
    ++checks;
    if (!ok) {
        ++fails;
        std::printf("FAIL %s %s\n", name.c_str(), detail.c_str());
    }
}

inline u32 fbits(f32 x) { u32 u; std::memcpy(&u, &x, 4); return u; }
inline f32 ffrom(u32 u) { f32 x; std::memcpy(&x, &u, 4); return x; }
inline f32 canon(f32 x) {
    const u32 u = fbits(x);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u)
        return ffrom(0x7FC00000u);
    return x;
}
inline f32 fadd(f32 a, f32 b) { return canon(a + b); }
inline f32 fmul(f32 a, f32 b) { return canon(a * b); }
inline f32 fdiv(f32 a, f32 b) { return canon(a / b); }
inline f32 ffma(f32 a, f32 b, f32 c) { return canon(std::fmaf(a, b, c)); }
inline f32 expand(u16 h) { return ffrom(u32(h) << 16u); }
inline u16 rne(f32 x) {
    const u32 u = fbits(x);
    const u32 e = (u >> 23) & 0xFFu;
    const u32 frac = u & 0x7FFFFFu;
    if (e == 0xFFu) return frac ? u16(0x7FC0u) : u16(u >> 16);
    const u32 lsb = (u >> 16) & 1u;
    return u16(((u + 0x7FFFu + lsb) >> 16) & 0xFFFFu);
}
inline u16 trunc_bf16(f32 x) {
    const u32 u = fbits(x);
    if (((u >> 23) & 0xFFu) == 0xFFu && (u & 0x7FFFFFu)) return u16(0x7FC0u);
    return u16(u >> 16);
}
inline u16 rhu_bf16(f32 x) {  // round-half-away (tie-to-even discriminator)
    const u32 u = fbits(x);
    if (((u >> 23) & 0xFFu) == 0xFFu) return (u & 0x7FFFFFu) ? u16(0x7FC0u) : u16(u >> 16);
    return u16(((u + 0x8000u) >> 16) & 0xFFFFu);
}
inline f32 exp_cr(f32 x) { return canon(f32(std::exp(double(x)))); }
inline f32 exp_libm_f(f32 x) { return canon(std::expf(x)); }
inline f32 exp_v(f32 x, int kind) { return kind == 0 ? exp_cr(x) : exp_libm_f(x); }
// official read factor: tldevice.div_rn(1.0, 1.0 + tldevice.exp(-logit))
inline f32 sigmoid_v(f32 x, int expkind = 0) {
    return fdiv(1.0f, fadd(1.0f, exp_v(-x, expkind)));
}
inline f32 rsqrt_double(f32 v) { return canon(f32(1.0 / std::sqrt(double(v)))); }
inline f32 rsqrt_float(f32 v) { return fdiv(1.0f, canon(std::sqrt(v))); }
inline f32 rsqrt_v(f32 v, int kind) { return kind == 0 ? rsqrt_double(v) : rsqrt_float(v); }

// ---------------- variance reduction orders --------------------------------
f32 sum_sq_seq(const f32* x, u32 n) {
    f32 acc = 0.0f;
    for (u32 i = 0; i < n; ++i) acc = fadd(acc, fmul(x[i], x[i]));
    return acc;
}
f32 sum_sq_pair(const f32* x, u32 n) {
    std::vector<f32> v(n);
    for (u32 i = 0; i < n; ++i) v[i] = fmul(x[i], x[i]);
    u32 c = n;
    while (c > 1u) {
        const u32 pairs = c / 2u;
        for (u32 i = 0; i < pairs; ++i) v[i] = fadd(v[2u * i], v[2u * i + 1u]);
        if (c & 1u) v[pairs] = v[c - 1u];
        c = (c + 1u) / 2u;
    }
    return v[0];
}
f32 sum_sq_tree_block(const f32* x, u32 n, u32 block) {
    std::vector<f32> v(block, 0.0f);
    for (u32 i = 0; i < n; ++i) v[i] = fmul(x[i], x[i]);
    for (u32 c = block; c > 1u; c /= 2u)
        for (u32 i = 0; i < c / 2u; ++i) v[i] = fadd(v[2u * i], v[2u * i + 1u]);
    return v[0];
}
// plausible block reduction: 512 accumulators (16 warps of 32) each reduce
// 16 strided lanes, then a 512-way adjacent-pair tree.
f32 sum_sq_warp512(const f32* x, u32 n, u32 block) {
    std::vector<f32> acc(512, 0.0f);
    for (u32 k = 0; k < block / 512u; ++k)
        for (u32 t = 0; t < 512u; ++t) {
            const u32 i = t + 512u * k;
            const f32 sq = i < n ? fmul(x[i], x[i]) : 0.0f;
            acc[t] = fadd(acc[t], sq);
        }
    for (u32 c = 512u; c > 1u; c /= 2u)
        for (u32 i = 0; i < c / 2u; ++i) acc[i] = fadd(acc[2u * i], acc[2u * i + 1u]);
    return acc[0];
}
f32 sum_sq_variant(const f32* x, u32 n, int sumk) {
    switch (sumk) {
        case 0: return sum_sq_seq(x, n);
        case 1: return sum_sq_tree_block(x, n, kBlock);
        case 2: return sum_sq_pair(x, n);
        default: return sum_sq_warp512(x, n, kBlock);
    }
}

struct Cfg {
    int expk = 0;        // 0 double exp rounded once, 1 expf
    int sumk = 0;        // 0 seq H, 1 tree 8192, 2 pair H, 3 warp512
    int rsqk = 0;        // 0 1/sqrt(double), 1 1/sqrtf
    int mixk = 0;        // 0 fma, 1 separate mul+add
    int factor_cast = 0; // 0 RNE BF16, 1 trunc BF16, 2 none (f32)
    int mix_cast = 0;    // 0 RNE BF16, 1 trunc BF16, 2 none (f32)
    u32 divisor = kH;
    f32 eps = kEps;
    int norm_mul_fma = 0; // 0 separate muls (official), 1 fma probe (not used primary)
};

struct ReadSpec {
    const f32* read_logit = nullptr; // [S] f32 model parameter (BF16 checkpoint expanded)
    const u16* norm_w = nullptr;     // [H] BF16 norm weight
    f32 eps = kEps;
};

struct Out {
    std::vector<u16> normed;  // [T][H]
    std::vector<u16> mix_bf16; // [T][H] mix after the pinned mix BF16 cast
    std::vector<f32> mix_f32;  // [T][H] pre-cast f32 mix
    std::vector<f32> variance; // [T]
    std::vector<f32> inv;      // [T]
};

void read_norm_single(const u16* streams, u32 T, u32 S, u32 H, const ReadSpec& r,
                      const Cfg& c, Out& out) {
    out.normed.assign(size_t(T) * H, 0u);
    out.mix_bf16.assign(size_t(T) * H, 0u);
    out.mix_f32.assign(size_t(T) * H, 0.0f);
    out.variance.assign(T, 0.0f);
    out.inv.assign(T, 0.0f);
    std::vector<f32> xnorm(H);
    for (u32 t = 0; t < T; ++t) {
        std::vector<f32> mix(H, 0.0f);
        for (u32 s = 0; s < S; ++s) {
            const f32 logit = r.read_logit[s];
            const f32 factor = sigmoid_v(logit, c.expk);
            const f32 factor_q = c.factor_cast == 0
                                     ? expand(rne(factor))
                                     : c.factor_cast == 1 ? expand(trunc_bf16(factor))
                                     : c.factor_cast == 3 ? expand(rhu_bf16(factor))
                                                          : factor;
            for (u32 i = 0; i < H; ++i) {
                const f32 x = expand(streams[(size_t(t) * S + s) * H + i]);
                mix[i] = c.mixk == 0 ? ffma(factor_q, x, mix[i])
                                     : fadd(mix[i], fmul(factor_q, x));
            }
        }
        for (u32 i = 0; i < H; ++i) {
            out.mix_f32[size_t(t) * H + i] = mix[i];
            const u16 mb = c.mix_cast == 0 ? rne(mix[i])
                           : c.mix_cast == 1 ? trunc_bf16(mix[i])
                                             : u16(0);
            out.mix_bf16[size_t(t) * H + i] =
                c.mix_cast == 2 ? u16(0) : mb;
            xnorm[i] = c.mix_cast == 2 ? mix[i] : expand(mb);
        }
        const f32 sum = sum_sq_variant(xnorm.data(), H, c.sumk);
        const f32 var = fdiv(sum, f32(c.divisor));
        const f32 inv = rsqrt_v(fadd(var, r.eps), c.rsqk);
        out.variance[t] = var;
        out.inv[t] = inv;
        for (u32 i = 0; i < H; ++i) {
            const f32 w = expand(r.norm_w[i]);
            const f32 p = fmul(xnorm[i], inv);
            const f32 q = fmul(p, w);
            out.normed[size_t(t) * H + i] = rne(q);
        }
    }
}

// Dual-read fused kernel loop: load each stream element once, update both
// mixes in the same s loop, then two _rms_norm_store calls.
void read_norm_dual(const u16* streams, u32 T, u32 S, u32 H, const ReadSpec& r1,
                    const ReadSpec& r2, const Cfg& c, Out& o1, Out& o2) {
    o1.normed.assign(size_t(T) * H, 0u);
    o2.normed.assign(size_t(T) * H, 0u);
    o1.mix_bf16.assign(size_t(T) * H, 0u);
    o2.mix_bf16.assign(size_t(T) * H, 0u);
    o1.mix_f32.assign(size_t(T) * H, 0.0f);
    o2.mix_f32.assign(size_t(T) * H, 0.0f);
    o1.variance.assign(T, 0.0f);
    o2.variance.assign(T, 0.0f);
    o1.inv.assign(T, 0.0f);
    o2.inv.assign(T, 0.0f);
    std::vector<f32> xn1(H), xn2(H);
    for (u32 t = 0; t < T; ++t) {
        std::vector<f32> m1(H, 0.0f), m2(H, 0.0f);
        for (u32 s = 0; s < S; ++s) {
            const f32 f1 = sigmoid_v(r1.read_logit[s], c.expk);
            const f32 f2 = sigmoid_v(r2.read_logit[s], c.expk);
            const f32 fq1 = c.factor_cast == 0 ? expand(rne(f1))
                                               : c.factor_cast == 1 ? expand(trunc_bf16(f1)) : f1;
            const f32 fq2 = c.factor_cast == 0 ? expand(rne(f2))
                                               : c.factor_cast == 1 ? expand(trunc_bf16(f2)) : f2;
            for (u32 i = 0; i < H; ++i) {
                const f32 x = expand(streams[(size_t(t) * S + s) * H + i]);
                if (c.mixk == 0) {
                    m1[i] = ffma(fq1, x, m1[i]);
                    m2[i] = ffma(fq2, x, m2[i]);
                } else {
                    m1[i] = fadd(m1[i], fmul(fq1, x));
                    m2[i] = fadd(m2[i], fmul(fq2, x));
                }
            }
        }
        for (u32 i = 0; i < H; ++i) {
            o1.mix_f32[size_t(t) * H + i] = m1[i];
            o2.mix_f32[size_t(t) * H + i] = m2[i];
            const u16 b1 = rne(m1[i]), b2 = rne(m2[i]);
            o1.mix_bf16[size_t(t) * H + i] = b1;
            o2.mix_bf16[size_t(t) * H + i] = b2;
            xn1[i] = expand(b1);
            xn2[i] = expand(b2);
        }
        for (u32 which = 0; which < 2u; ++which) {
            const ReadSpec& r = which == 0 ? r1 : r2;
            Out& o = which == 0 ? o1 : o2;
            const std::vector<f32>& xn = which == 0 ? xn1 : xn2;
            const f32 var = fdiv(sum_sq_variant(xn.data(), H, c.sumk), f32(c.divisor));
            const f32 inv = rsqrt_v(fadd(var, r.eps), c.rsqk);
            o.variance[t] = var;
            o.inv[t] = inv;
            for (u32 i = 0; i < H; ++i) {
                const f32 p = fmul(xn[i], inv);
                const f32 q = fmul(p, expand(r.norm_w[i]));
                o.normed[size_t(t) * H + i] = rne(q);
            }
        }
    }
}

// ---------------- independent transcription (shares no read/norm code) -----
namespace indep {
using u16 = uint16_t;
using u32 = uint32_t;
using f32 = float;
inline u32 bits(f32 x) { u32 u; std::memcpy(&u, &x, 4); return u; }
inline f32 from_bits(u32 u) { f32 x; std::memcpy(&x, &u, 4); return x; }
inline f32 nan_canon(f32 x) {
    const u32 u = bits(x);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu)) return from_bits(0x7FC00000u);
    return x;
}
inline f32 ad(f32 a, f32 b) { return nan_canon(a + b); }
inline f32 ml(f32 a, f32 b) { return nan_canon(a * b); }
inline f32 dv(f32 a, f32 b) { return nan_canon(a / b); }
inline f32 fm(f32 a, f32 b, f32 c) { return nan_canon(std::fmaf(a, b, c)); }
inline f32 ex(u16 h) { return from_bits(u32(h) << 16u); }
inline u16 bf(f32 x) {
    const u32 u = bits(x);
    if (((u >> 23) & 0xFFu) == 0xFFu)
        return (u & 0x7FFFFFu) ? u16(0x7FC0u) : u16(u >> 16);
    const u32 odd = (u >> 16) & 1u;
    return u16(((u + 0x7FFFu + odd) >> 16) & 0xFFFFu);
}
void run(const u16* streams, u32 T, u32 S, u32 H, const f32* logit, const u16* w,
         f32 eps, u16* out) {
    for (u32 t = 0; t < T; ++t) {
        f32 acc[8192];
        for (u32 i = 0; i < H; ++i) acc[i] = 0.0f;
        for (u32 s = 0; s < S; ++s) {
            const f32 e = f32(std::exp(double(-logit[s])));
            const f32 sig = dv(1.0f, ad(1.0f, e));
            const f32 sig_q = ex(bf(sig));
            for (u32 i = 0; i < H; ++i) {
                const f32 x = ex(streams[(size_t(t) * S + s) * H + i]);
                acc[i] = fm(sig_q, x, acc[i]);
            }
        }
        f32 sq[8192];
        for (u32 i = 0; i < H; ++i) {
            const f32 x = ex(bf(acc[i]));
            sq[i] = ml(x, x);
        }
        f32 sum = 0.0f;
        for (u32 i = 0; i < H; ++i) sum = ad(sum, sq[i]);
        const f32 var = dv(sum, f32(H));
        const f32 inv = f32(1.0 / std::sqrt(double(ad(var, eps))));
        for (u32 i = 0; i < H; ++i) {
            const f32 x = ex(bf(acc[i]));
            const f32 y = ml(ml(x, inv), ex(w[i]));
            out[size_t(t) * H + i] = bf(y);
        }
    }
}
}  // namespace indep

// ---------------- write / retention transcriptions -------------------------
void fused_write_ref(const u16* streams_in, const u16* primary, const u16* extra,
                     u32 T, u32 S, u32 H, const f32* write_logit,
                     const f32* retention_logit, f32 max_forget, u16* out,
                     int expk = 0, int fma_retention = 0) {
    for (u32 t = 0; t < T; ++t) {
        for (u32 s = 0; s < S; ++s) {
            const f32 write = fmul(2.0f, sigmoid_v(write_logit[s], expk));
            const f32 sr = sigmoid_v(-retention_logit[s], expk);
            const f32 retention = fma_retention == 0
                                      ? ffma(sr, -max_forget, 1.0f)
                                      : fadd(1.0f, fmul(-max_forget, sr));
            for (u32 i = 0; i < H; ++i) {
                const size_t idx = size_t(t) * H + i;
                f32 upd = expand(primary[idx]);
                if (extra != nullptr) upd = fadd(upd, expand(extra[idx]));
                const f32 x = expand(streams_in[(size_t(t) * S + s) * H + i]);
                const f32 xr = fmul(x, retention);
                out[(size_t(t) * S + s) * H + i] = rne(ffma(upd, write, xr));
            }
        }
    }
}

void eager_write_ref(const u16* streams_in, const u16* shared, const u16* routed,
                     u32 T, u32 S, u32 H, const f32* write_logit,
                     const f32* retention_logit, f32 max_forget, u16* out) {
    for (u32 t = 0; t < T; ++t) {
        for (u32 s = 0; s < S; ++s) {
            const f32 gate_f = fmul(2.0f, sigmoid_v(write_logit[s], 0));
            const f32 keep_f = fadd(1.0f, fmul(-max_forget, sigmoid_v(-retention_logit[s], 0)));
            const f32 gate = expand(rne(gate_f));
            const f32 keep = expand(rne(keep_f));
            for (u32 i = 0; i < H; ++i) {
                const size_t idx = size_t(t) * H + i;
                const u16 upd = rne(fadd(expand(shared[idx]), expand(routed[idx])));
                const f32 x = expand(streams_in[(size_t(t) * S + s) * H + i]);
                const u16 kept = rne(fmul(x, keep));
                const f32 term = fmul(gate, expand(upd));
                out[(size_t(t) * S + s) * H + i] = rne(fadd(expand(kept), term));
            }
        }
    }
}

// ---------------- plausible eager read_normed path -------------------------
// wide_reads non-CUDA branch: factors = sigmoid(read_logit.float());
// torch.matmul(factors.to(residuals.dtype), residuals); then RMSNorm class.
void eager_read_norm(const u16* streams, u32 T, u32 S, u32 H, const f32* logit,
                     const u16* w, f32 eps, u16* out, int matmul_mode,
                     int norm_mode) {
    for (u32 t = 0; t < T; ++t) {
        std::vector<f32> mix(H, 0.0f);
        for (u32 s = 0; s < S; ++s) {
            const f32 f = expand(rne(sigmoid_v(logit[s], 0)));
            for (u32 i = 0; i < H; ++i) {
                const f32 x = expand(streams[(size_t(t) * S + s) * H + i]);
                mix[i] = matmul_mode == 0 ? ffma(f, x, mix[i]) : fadd(mix[i], fmul(f, x));
            }
        }
        std::vector<f32> xn(H);
        for (u32 i = 0; i < H; ++i) xn[i] = expand(rne(mix[i]));
        const f32 sum = norm_mode == 0 ? sum_sq_seq(xn.data(), H)
                                       : sum_sq_tree_block(xn.data(), H, kBlock);
        const f32 var = fdiv(sum, f32(H));
        const f32 inv = rsqrt_double(fadd(var, eps));
        for (u32 i = 0; i < H; ++i) {
            const f32 y = fmul(fmul(xn[i], inv), expand(w[i]));
            out[size_t(t) * H + i] = rne(y);
        }
    }
}

// ---------------- ME15 conjectural read (2*sigmoid, no factor cast, mul+add)
void me15_read_ref(const u16* streams, const u16* read_logit_bf16, u32 T, u32 S,
                   u32 H, u16* out_mix) {
    f32 w[8];
    for (u32 s = 0; s < S; ++s)
        w[s] = fmul(2.0f, sigmoid_v(expand(read_logit_bf16[s]), 0));
    for (u32 t = 0; t < T; ++t)
        for (u32 i = 0; i < H; ++i) {
            f32 acc = 0.0f;
            for (u32 s = 0; s < S; ++s) {
                const f32 x = expand(streams[(size_t(t) * S + s) * H + i]);
                acc = fadd(acc, fmul(w[s], x));
            }
            out_mix[size_t(t) * H + i] = rne(acc);
        }
}

struct Diff {
    size_t count = 0;
    size_t first = size_t(-1);
    u16 a = 0, b = 0;
};
Diff diff_u16(const std::vector<u16>& a, const std::vector<u16>& b) {
    Diff d;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i)
        if (a[i] != b[i]) {
            if (d.count == 0) { d.first = i; d.a = a[i]; d.b = b[i]; }
            ++d.count;
        }
    if (a.size() != b.size()) d.count += (a.size() > b.size() ? a.size() - b.size()
                                                              : b.size() - a.size());
    return d;
}
u64 fnv64(const void* p, size_t n) {
    const u8* q = static_cast<const u8*>(p);
    u64 h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= q[i]; h *= 1099511628211ull; }
    return h;
}

// ---------------- ME14 fixture producer (same pinned recipe as ME15) --------
u16 gen_bf16(u64& s, u32 denom) {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    const int32_t q = int32_t((s >> 33) % 2048u) - 1024;
    return rne(f32(q) / f32(denom));
}

struct Fixtures {
    std::vector<u16> norm_w, up, streams;
    std::vector<f32> write_logit, retention_logit;
    explicit Fixtures(u32 T) {
        u64 s = 0x4d453134u;
        norm_w.resize(kN);
        for (auto& v : norm_w) v = gen_bf16(s, 512u);
        up.resize(size_t(kH) * kN);
        for (auto& v : up) v = gen_bf16(s, 4096u);
        streams.resize(size_t(T) * kS * kH);
        for (auto& v : streams) v = gen_bf16(s, 1024u);
        write_logit = {0.25f, -0.75f, 1.5f};
        retention_logit = {1.25f, -0.5f, 0.125f};
    }
};

std::vector<std::vector<f32>> gen_shared(u32 T, u32 S, u64 seed) {
    std::vector<std::vector<f32>> out(3);
    u64 s = seed;
    for (u32 r = 0; r < 3; ++r) {
        out[r].resize(size_t(S) * T * kH);
        for (auto& v : out[r]) {
            s = s * 6364136223846793005ull + 1442695040888963407ull;
            v = f32(int32_t((s >> 33) % 4096u) - 2048) / 512.0f;
        }
    }
    return out;
}

struct Scenario {
    std::string name;
    u32 T = 1, topk = 1, S = 1;
    std::vector<std::vector<int32_t>> ids;
    std::vector<std::vector<f32>> w;
    std::vector<bool> padding;
};

Scenario make_scenario(const std::string& name, u32 T, u32 topk, u32 S,
                       const std::vector<std::vector<int32_t>>& ids) {
    Scenario sc;
    sc.name = name; sc.T = T; sc.topk = topk; sc.S = S; sc.ids = ids;
    sc.padding.assign(T, false);
    sc.w.assign(T, std::vector<f32>(topk, 0.0f));
    for (u32 m = 0; m < T; ++m) {
        f32 sum = 0.0f;
        for (u32 k = 0; k < topk; ++k) sum += f32(k + 1);
        for (u32 k = 0; k < topk; ++k) sc.w[m][k] = me14::kRoutedScale * f32(k + 1) / sum;
    }
    return sc;
}

d187::Plan build_plan(const Scenario& sc) {
    d187::PlanCfg cfg;
    cfg.S = sc.T; cfg.top_k = sc.topk; cfg.num_experts = me14::kExperts; cfg.ranks = 3;
    cfg.window_tokens = 4; cfg.N = me14::kLatent; cfg.K = me14::kInter;
    std::vector<d187::TokenRoute> routes;
    for (u32 m = 0; m < sc.T; ++m)
        routes.push_back(d187::explicit_route(m, sc.ids[m], sc.w[m], sc.padding[m]));
    d187::Plan p;
    const u32 err = d187::build_plan(routes, cfg, p);
    dcheck(err == d187::kErrNone, "plan " + sc.name, std::to_string(err));
    return p;
}

struct RunResult {
    std::vector<u32> gslots;
    std::vector<f32> y;
    u32 err = 0;
    size_t oracle_diff = 0;
};

RunResult run_one_expert(const d187::WindowPlan& w, u32 z, u32 run_id, unsigned pattern) {
    const d187::ExpertRun& run = w.experts[z];
    const u32 C = run.C;
    RunResult rr;
    rr.gslots.resize(C);
    rr.y.assign(size_t(C) * kN, 0.0f);
    matched::Batch b(C);
    matched::init(b, pattern);
    Synth src = make_synth(kN, kG, 0x5a17eedull + 1000ull * run_id + 7ull, false);
    src.scale[0] = 0;
    matched::pack(b, 0, src);
    for (u32 s = 1; s < C; ++s) {
        std::memcpy(b.panel.data() + kRec * s, b.panel.data(), kRec);
        std::memcpy(b.tiled.data() + kRaw * s, b.tiled.data(), kRaw);
    }
    for (u32 s = 0; s < C; ++s)
        for (u32 n = 0; n < kN; ++n)
            b.expected[size_t(s) * kN + n] =
                bits_of(matched::reference(src, n, b.x.data() + size_t(s) * kK,
                                           b.scale.data() + size_t(s) * kG));
    std::vector<u32> uni(kG, 0u);
    for (u32 s = 0; s < C; ++s)
        for (u32 g = 0; g < kG; ++g) uni[g] |= b.masks[size_t(s) * kG + g];
    for (u32 s = 0; s < C; ++s)
        std::memcpy(b.masks.data() + size_t(s) * kG, uni.data(), size_t(kG) * 4u);
    rr.err = matched::launch(b, matched::Path::masked);
    rr.oracle_diff = matched::mismatch(b);
    for (u32 s = 0; s < C; ++s) {
        rr.gslots[s] = run.entries[s].gslot;
        std::memcpy(rr.y.data() + size_t(s) * kN, replay_y.data() + 1 + size_t(s) * kN,
                    size_t(kN) * 4u);
    }
    return rr;
}

struct Joined {
    d187::Plan plan;
    std::vector<me14::SlotIdentity> ids;
    std::vector<f32> y;
    u32 producer_err = 0;
    u64 matched_slots = 0, oracle_diff = 0, runs = 0;
    u32 distinct_experts = 0;
};

Joined produce(const Scenario& sc) {
    Joined j;
    j.plan = build_plan(sc);
    j.ids.assign(size_t(sc.T) * sc.topk, me14::SlotIdentity{});
    j.y.assign(size_t(sc.T) * sc.topk * kN, 0.0f);
    u32 run_id = 0;
    std::vector<bool> seen(me14::kExperts, false);
    for (const d187::WindowPlan& w : j.plan.windows) {
        for (u32 z = 0; z < w.U(); ++z) {
            const d187::ExpertRun& run = w.experts[z];
            const RunResult rr = run_one_expert(w, z, run_id, unsigned(run_id % 3u));
            ++j.runs;
            j.oracle_diff += rr.oracle_diff;
            j.matched_slots += run.C;
            j.producer_err |= rr.err;
            if (!seen[run.expert]) { seen[run.expert] = true; ++j.distinct_experts; }
            for (u32 s = 0; s < run.C; ++s) {
                const u32 g = rr.gslots[s];
                j.ids[g] = me14::SlotIdentity{g, d169::rec_pack(run.local_rec, run.z),
                                              kEpoch, run.rank, run.expert};
                std::memcpy(j.y.data() + size_t(g) * kN, rr.y.data() + size_t(s) * kN,
                            size_t(kN) * 4u);
            }
            ++run_id;
        }
    }
    return j;
}

std::vector<u16> bf16_triple(f32 a, f32 b, f32 c) {
    return {rne(a), rne(b), rne(c)};
}
std::vector<f32> expand_vec(const std::vector<u16>& v) {
    std::vector<f32> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) o[i] = expand(v[i]);
    return o;
}
void var_stats(const char* name, const std::vector<f32>& v) {
    double mean = 0.0;
    for (f32 x : v) mean += double(x);
    mean /= double(v.size());
    double var = 0.0;
    for (f32 x : v) { const double d = double(x) - mean; var += d * d; }
    var /= double(v.size());
    std::printf("READLOGIT %s n=%zu mean=%.9g var=%.9g values=%.9g,%.9g,%.9g\n", name,
                v.size(), mean, var, double(v[0]), double(v[1]), double(v[2]));
}

// bytes and arithmetic for the bound read + next RMSNorm (read-only path).
struct Cost {
    u64 stream_load = 0, logit_load = 0, weight_load = 0, out_store = 0;
    u64 fma = 0, muls = 0, adds = 0, divs = 0, exps = 0, casts_bf16 = 0, rsqrt = 0;
};
void add_read_cost(Cost& c, u32 T, u32 S, u32 H, u32 reads = 1u) {
    c.stream_load += u64(T) * S * H * 2u;               // loaded once, shared by reads
    c.logit_load += u64(reads) * T * S * 4u;            // per row per stream per read
    c.weight_load += u64(reads) * T * H * 2u;           // logical row loads
    c.out_store += u64(reads) * T * H * 2u;
    c.fma += u64(reads) * T * S * H;
    c.exps += u64(reads) * T * S;
    c.divs += u64(reads) * T * S;
    c.adds += u64(reads) * T * S;                       // 1 + exp(-logit)
    c.casts_bf16 += u64(reads) * T * S + u64(reads) * T * H + u64(reads) * T * H;
    c.muls += u64(reads) * T * H;                       // x*x
    c.adds += u64(reads) * T * H;                       // reduction adds
    c.divs += u64(reads) * T;                           // / H
    c.adds += u64(reads) * T;                           // + eps
    c.rsqrt += u64(reads) * T;
    c.muls += u64(reads) * T * H * 2u;                  // x*inv, *w
}
void print_cost(const char* tag, const Cost& c) {
    std::printf("COST %s stream_load=%llu logit_load=%llu weight_load=%llu out_store=%llu "
                "total_global=%llu fma=%llu muls=%llu adds=%llu divs=%llu exps=%llu "
                "rsqrt=%llu bf16_casts=%llu\n",
                tag, (unsigned long long)c.stream_load,
                (unsigned long long)c.logit_load, (unsigned long long)c.weight_load,
                (unsigned long long)c.out_store,
                (unsigned long long)(c.stream_load + c.logit_load + c.weight_load + c.out_store),
                (unsigned long long)c.fma, (unsigned long long)c.muls,
                (unsigned long long)c.adds, (unsigned long long)c.divs,
                (unsigned long long)c.exps, (unsigned long long)c.rsqrt,
                (unsigned long long)c.casts_bf16);
}

}  // namespace d262

int d262_entry() {
    using namespace d262;
    std::printf("D262 bind wide-residual READ to supplied upstream operations\n");
    std::printf("PARAMS H=%u S=%u eps=%.9g max_forget=%.9g BLOCK=%u\n", kH, kS,
                double(kEps), double(kMaxForget), kBlock);

    // ---------------- upstream equation summary (read from source) ---------
    const std::vector<u16> rl_main_bf = {0xbfe8u, 0xbff3u, 0xbff3u};  // ME15 deliberate
    const std::vector<f32> rl_main = expand_vec(rl_main_bf);
    const std::vector<u16> rl_probe_bf = bf16_triple(0.5f, -1.0f, 2.0f);
    const std::vector<f32> rl_probe = expand_vec(rl_probe_bf);
    const std::vector<u16> rl_eq_bf = bf16_triple(0.5f, 0.5f, 0.5f);
    const std::vector<f32> rl_eq = expand_vec(rl_eq_bf);
    const std::vector<u16> rl_ext_bf = bf16_triple(100.0f, -100.0f, 0.0f);
    const std::vector<f32> rl_ext = expand_vec(rl_ext_bf);
    var_stats("main", rl_main);
    var_stats("probe", rl_probe);
    var_stats("equal", rl_eq);
    var_stats("extreme", rl_ext);
    {
        f32 f_main[3], f_probe[3];
        for (u32 s = 0; s < 3; ++s) {
            f_main[s] = sigmoid_v(rl_main[s], 0);
            f_probe[s] = sigmoid_v(rl_probe[s], 0);
        }
        std::printf("READ_FACTORS main sigmoid=%.9g,%.9g,%.9g bf16=%04x,%04x,%04x\n",
                    double(f_main[0]), double(f_main[1]), double(f_main[2]),
                    rne(f_main[0]), rne(f_main[1]), rne(f_main[2]));
        std::printf("READ_FACTORS probe sigmoid=%.9g,%.9g,%.9g bf16=%04x,%04x,%04x\n",
                    double(f_probe[0]), double(f_probe[1]), double(f_probe[2]),
                    rne(f_probe[0]), rne(f_probe[1]), rne(f_probe[2]));
    }

    // deterministic synthetic next RMSNorm weights [5632] BF16.
    std::vector<u16> norm_w1(kH), norm_w2(kH);
    {
        u64 s = 0xd2620001ull;
        for (auto& v : norm_w1) v = gen_bf16(s, 512u);
        s = 0xd2620002ull;
        for (auto& v : norm_w2) v = gen_bf16(s, 512u);
    }

    Cfg primary;
    ReadSpec spec1{rl_main.data(), norm_w1.data(), kEps};

    // ---------------- actual ME14 output -> reader -> next RMSNorm ----------
    const u32 Ts[4] = {1u, 2u, 4u, 8u};
    Cost total_cost{};
    u64 total_words = 0, total_indep_diff = 0, total_me15_diff = 0,
        total_sep_diff = 0, total_eager_diff = 0, total_write_diff = 0,
        total_eager_write_diff = 0;
    std::vector<u16> t2_streams, t2_bound_out;  // for later swizzle probes
    u32 t2_T = 0;
    for (u32 ti = 0; ti < 4; ++ti) {
        const u32 T = Ts[ti];
        std::vector<std::vector<int32_t>> ids(T, std::vector<int32_t>{170, 342});
        const Scenario sc = make_scenario("t" + std::to_string(T), T, 2u, 1u, ids);
        const Joined j = produce(sc);
        dcheck(j.producer_err == 0u, "producer clean t" + std::to_string(T));
        dcheck(j.oracle_diff == 0u, "pinned W2 oracle t" + std::to_string(T));
        dcheck(j.distinct_experts == 2u, "two distinct experts t" + std::to_string(T),
              std::to_string(j.distinct_experts));

        Fixtures fx(T);
        const std::vector<std::vector<f32>> shared = gen_shared(T, sc.S, 0x51edull + T);
        me14::JoinIn in;
        in.plan = j.plan;
        in.ids = j.ids;
        in.y_slots = j.y.data();
        in.producer_epoch = kEpoch;
        in.producer_err = j.producer_err;
        in.latent_norm_w = fx.norm_w.data();
        in.up_proj = fx.up.data();
        in.shared_partials = &shared;
        in.shared_splits = sc.S;
        in.streams = fx.streams.data();
        in.write_logit = fx.write_logit.data();
        in.retention_logit = fx.retention_logit.data();
        in.pol = me14::Policy{};
        me14::JoinOut out;
        const u32 je = me14::join(in, out);
        dcheck(je == me14::kOk, "ME14 join t" + std::to_string(T), std::to_string(je));
        if (je != me14::kOk) continue;

        // 1. ME14 streams_out must equal the upstream fused write/retention
        // equation (write=2*sigmoid f32, retention=fma(sigmoid(-r),-0.1,1) f32).
        std::vector<u16> wref(out.streams_out.size());
        fused_write_ref(fx.streams.data(), out.shared_out.data(), out.routed_full.data(),
                        T, kS, kH, fx.write_logit.data(), fx.retention_logit.data(),
                        kMaxForget, wref.data());
        const Diff wd = diff_u16(wref, out.streams_out);
        total_write_diff += wd.count;
        std::printf("WRITE_FUSED_VS_ME14 t%-2u diff=%zu of %zu first=%zu a=%04x b=%04x\n",
                    T, wd.count, wref.size(), wd.first, wd.a, wd.b);
        dcheck(wd.count == 0u, "ME14 streams_out equals fused write equation t" +
                                   std::to_string(T));

        // eager write (BF16 write/retention coefficients, BF16 kept, addcmul)
        std::vector<u16> ewref(out.streams_out.size());
        eager_write_ref(fx.streams.data(), out.shared_out.data(), out.routed_full.data(),
                        T, kS, kH, fx.write_logit.data(), fx.retention_logit.data(),
                        kMaxForget, ewref.data());
        const Diff ewd = diff_u16(ewref, out.streams_out);
        total_eager_write_diff += ewd.count;
        std::printf("WRITE_EAGER_VS_ME14 t%-2u diff=%zu of %zu first=%zu fused=%04x eager=%04x\n",
                    T, ewd.count, ewref.size(), ewd.first, out.streams_out[ewd.first],
                    ewref[ewd.first]);

        // 2. bound read + next RMSNorm on actual ME14 bytes
        Out bound;
        read_norm_single(out.streams_out.data(), T, kS, kH, spec1, primary, bound);
        Out ind;
        ind.normed.assign(size_t(T) * kH, 0u);
        indep::run(out.streams_out.data(), T, kS, kH, rl_main.data(), norm_w1.data(),
                   kEps, ind.normed.data());
        const Diff idiff = diff_u16(bound.normed, ind.normed);
        total_indep_diff += idiff.count;
        dcheck(idiff.count == 0u, "bound equals independent transcription t" + std::to_string(T));

        // ME15 conjectural read: compare pre-norm mix and full normed output.
        std::vector<u16> me15_mix(size_t(T) * kH, 0u);
        me15_read_ref(out.streams_out.data(), rl_main_bf.data(), T, kS, kH, me15_mix.data());
        std::vector<u16> bound_mix_bf16 = bound.mix_bf16;
        const Diff m15_mix_diff = diff_u16(me15_mix, bound_mix_bf16);
        Out m15_out;
        {
            // apply the bound next RMSNorm to the ME15 conjectural mix
            m15_out.normed.assign(size_t(T) * kH, 0u);
            std::vector<f32> xn(kH);
            for (u32 t = 0; t < T; ++t) {
                for (u32 i = 0; i < kH; ++i)
                    xn[i] = expand(me15_mix[size_t(t) * kH + i]);
                const f32 var = fdiv(sum_sq_seq(xn.data(), kH), f32(kH));
                const f32 inv = rsqrt_double(fadd(var, kEps));
                for (u32 i = 0; i < kH; ++i)
                    m15_out.normed[size_t(t) * kH + i] =
                        rne(fmul(fmul(xn[i], inv), expand(norm_w1[i])));
            }
        }
        const Diff m15_out_diff = diff_u16(bound.normed, m15_out.normed);
        total_me15_diff += m15_out_diff.count;

        // separate mul+add vs fused FMA
        Cfg sep = primary;
        sep.mixk = 1;
        Out sep_out;
        read_norm_single(out.streams_out.data(), T, kS, kH, spec1, sep, sep_out);
        const Diff sdiff = diff_u16(bound.normed, sep_out.normed);
        total_sep_diff += sdiff.count;

        // plausible eager read_normed path vs fused kernel path
        Out eager;
        eager.normed.assign(size_t(T) * kH, 0u);
        eager_read_norm(out.streams_out.data(), T, kS, kH, rl_main.data(), norm_w1.data(),
                        kEps, eager.normed.data(), 0, 0);
        const Diff ediff = diff_u16(bound.normed, eager.normed);
        total_eager_diff += ediff.count;

        const size_t words = size_t(T) * kH;
        total_words += words;
        std::printf("CASE t%-2u T=%u runs=%llu slots=%llu words=%zu streams_fnv=%016llx "
                    "bound_fnv=%016llx indep_diff=%zu\n",
                    T, T, (unsigned long long)j.runs,
                    (unsigned long long)j.matched_slots, words,
                    (unsigned long long)fnv64(out.streams_out.data(), words * kS * 2u),
                    (unsigned long long)fnv64(bound.normed.data(), words * 2u),
                    idiff.count);
        std::printf("  ME15_VS_BOUND t%-2u mix_diff=%zu of %zu first=%zu me15=%04x bound=%04x ; "
                    "normed_diff=%zu first=%zu me15=%04x bound=%04x\n",
                    T, m15_mix_diff.count, words, m15_mix_diff.first, m15_mix_diff.a,
                    m15_mix_diff.b, m15_out_diff.count, m15_out_diff.first,
                    m15_out_diff.a, m15_out_diff.b);
        std::printf("  SEP_MULADD_VS_FMA t%-2u diff=%zu of %zu first=%zu a=%04x b=%04x ; "
                    "EAGER_VS_FUSED t%-2u diff=%zu first=%zu eager=%04x fused=%04x\n",
                    T, sdiff.count, words, sdiff.first, sdiff.a, sdiff.b,
                    T, ediff.count, ediff.first, ediff.a, ediff.b);

        // dual reads: mixer read + shortcut read share the streams load.
        const std::vector<u16> rl2_bf = bf16_triple(1.5f, -0.5f, 0.25f);
        const std::vector<f32> rl2 = expand_vec(rl2_bf);
        ReadSpec spec2{rl2.data(), norm_w2.data(), kEps};
        Out dual1, dual2, single2;
        read_norm_dual(out.streams_out.data(), T, kS, kH, spec1, spec2, primary, dual1, dual2);
        Out single1;
        read_norm_single(out.streams_out.data(), T, kS, kH, spec1, primary, single1);
        read_norm_single(out.streams_out.data(), T, kS, kH, spec2, primary, single2);
        const Diff d1 = diff_u16(dual1.normed, single1.normed);
        const Diff d2 = diff_u16(dual2.normed, single2.normed);
        dcheck(d1.count == 0u && d2.count == 0u,
              "dual fused equals two single reads t" + std::to_string(T));
        // wrong pairing control: read2 logits with norm weight 1
        ReadSpec wrong2{rl2.data(), norm_w1.data(), kEps};
        Out wrong_out;
        read_norm_single(out.streams_out.data(), T, kS, kH, wrong2, primary, wrong_out);
        const Diff wp = diff_u16(single2.normed, wrong_out.normed);
        std::printf("  DUAL t%-2u fused_vs_two_singles diff=%zu/%zu wrong_pair_diff=%zu "
                    "stream_load_bytes_shared=%llu saved_vs_two_passes=%llu\n",
                    T, d1.count + d2.count, words * 2u, wp.count,
                    (unsigned long long)(u64(T) * kS * kH * 2u),
                    (unsigned long long)(u64(T) * kS * kH * 2u));
        dcheck(wp.count > 0u, "dual wrong pairing changes bits t" + std::to_string(T));

        add_read_cost(total_cost, T, kS, kH, 1u);
        if (T == 2u) {
            t2_streams = out.streams_out;
            t2_bound_out = bound.normed;
            t2_T = T;
        }
    }

    std::printf("ACTUAL_ME14_TOTALS words=%llu indep_diff=%llu me15_normed_diff=%llu "
                "sep_muladd_diff=%llu eager_diff=%llu write_fused_diff=%llu "
                "write_eager_diff=%llu\n",
                (unsigned long long)total_words, (unsigned long long)total_indep_diff,
                (unsigned long long)total_me15_diff, (unsigned long long)total_sep_diff,
                (unsigned long long)total_eager_diff, (unsigned long long)total_write_diff,
                (unsigned long long)total_eager_write_diff);
    dcheck(total_indep_diff == 0u, "bound equals independent transcription all T");
    dcheck(total_write_diff == 0u, "ME14 streams_out equals fused write all T");
    dcheck(total_me15_diff > 0u, "ME15 conjectural read differs from bound all T");
    dcheck(total_eager_write_diff > 0u, "eager write differs from fused write all T");
    dcheck(total_sep_diff == 0u,
           "read separate mul+add equals FMA on actual bytes (BF16 product exact)");
    std::printf("MIX_FMA_NOTE factor_q and x are BF16; their product has <=16 significand "
                "bits and is exact in f32, so fma(factor_q,x,mix) and mix+(factor_q*x) "
                "coincide for finite non-overflow products; observed actual_diff=0 across T=1,2,4,8. "
                "Eager_vs_fused_diff=%llu on actual bytes under the same matmul/RMSNorm order; "
                "eager matmul/RMSNorm order is not supplied.\n",
                (unsigned long long)total_eager_diff);
    print_cost("read+norm T=1,2,4,8 total (single read)", total_cost);
    // per-T cost table
    for (u32 ti = 0; ti < 4; ++ti) {
        Cost c{};
        add_read_cost(c, Ts[ti], kS, kH, 1u);
        char tag[32];
        std::snprintf(tag, sizeof tag, "read+norm T=%u", Ts[ti]);
        print_cost(tag, c);
    }
    {
        Cost c{};
        add_read_cost(c, 8u, kS, kH, 2u);
        print_cost("dual-read+2norm T=8", c);
    }

    // ---------------- all-BF16-logit exp/cast scan -------------------------
    {
        size_t exp_factor_diff = 0, exp_write_diff = 0, cast_rne_vs_trunc = 0;
        u16 first_u = 0, first_ef_cr = 0, first_ef_f = 0;
        u16 first_cu = 0, first_cr = 0, first_ct = 0;
        for (u32 u = 0; u <= 0xFFFFu; ++u) {
            const u16 h = u16(u);
            const f32 logit = expand(h);
            const f32 fcr = sigmoid_v(logit, 0);
            const f32 ff = sigmoid_v(logit, 1);
            const u16 bcr = rne(fcr), bf = rne(ff);
            if (bcr != bf) {
                if (exp_factor_diff == 0) {
                    first_u = h; first_ef_cr = bcr; first_ef_f = bf;
                }
                ++exp_factor_diff;
            }
            const u16 bt = trunc_bf16(fcr);
            if (bcr != bt) {
                if (cast_rne_vs_trunc == 0) {
                    first_cu = h; first_cr = bcr; first_ct = bt;
                }
                ++cast_rne_vs_trunc;
            }
            // write gate has no BF16 cast in the fused kernel: 2*sigmoid f32
            const f32 wcr = fmul(2.0f, fcr), wf = fmul(2.0f, ff);
            if (fbits(wcr) != fbits(wf)) {
                if (exp_write_diff == 0) first_u = h;
                ++exp_write_diff;
            }
        }
        std::printf("EXP_SCAN bf16_logits=65536 read_factor_bf16_diff=%zu first_logit=%04x "
                    "factor_bf16_cr=%04x expf=%04x ; write_f32_diff=%zu first_logit=%04x ; "
                    "factor_cast_rne_vs_trunc=%zu first_logit=%04x rne=%04x trunc=%04x\n",
                    exp_factor_diff, first_u, first_ef_cr, first_ef_f, exp_write_diff,
                    first_u, cast_rne_vs_trunc, first_cu, first_cr, first_ct);
    }

    // ---------------- midpoint probes --------------------------------------
    {
        // Find an f32 logit whose f32 sigmoid is a BF16 midpoint between an odd
        // and an even BF16 value (tie-to-even discriminator).
        const f32 targets[2] = {0.501953125f, 0.505859375f};
        for (int ti = 0; ti < 2; ++ti) {
            const f32 p = targets[ti];
            const f32 l0 = f32(std::log(double(p) / double(1.0 - double(p))));
            u32 found = 0;
            f32 found_f = 0.0f;
            for (int step = -200000; step <= 200000 && !found; ++step) {
                const u32 ub = fbits(l0) + u32(int32_t(step));
                const f32 l = ffrom(ub);
                const f32 f = sigmoid_v(l, 0);
                if (fbits(f) == fbits(p)) {
                    found = ub;
                    found_f = f;
                }
            }
            if (found) {
                const f32 l = ffrom(found);
                // s1 and s2 factors are exactly BF16 (0.5 and 1.0), so only s0
                // exposes the midpoint cast rule.
                const int alt_cast = ti == 0 ? 3 : 1;  // rhu for even tie, trunc for odd tie
                std::printf("MIDPOINT_FACTOR target=%.9g logit_f32=%08x (%.9g) sigmoid=%08x "
                            "rne=%04x rhu=%04x trunc=%04x\n",
                            double(p), found, double(l), fbits(found_f),
                            rne(found_f), rhu_bf16(found_f), trunc_bf16(found_f));
                // probe through the full read+norm with a non-constant stream row
                std::vector<u16> st(size_t(kS) * kH, 0u);
                for (u32 i = 0; i < kH; ++i) {
                    st[0 * kH + i] = rne(1.0f + f32(i % 7) * 0.125f);
                    st[1 * kH + i] = rne(-0.5f + f32(i % 5) * 0.25f);
                    st[2 * kH + i] = rne(0.25f * f32(i % 3));
                }
                std::vector<f32> lv = {l, 0.0f, 100.0f};
                ReadSpec rs{lv.data(), norm_w1.data(), kEps};
                Out o_rne, o_tr;
                Cfg cr = primary;
                read_norm_single(st.data(), 1u, kS, kH, rs, cr, o_rne);
                cr.factor_cast = alt_cast;
                read_norm_single(st.data(), 1u, kS, kH, rs, cr, o_tr);
                const Diff dd = diff_u16(o_rne.normed, o_tr.normed);
                std::printf("  MIDPOINT_FACTOR_PROBE alt=%d normed_diff=%zu first=%zu "
                            "rne=%04x alt=%04x\n",
                            alt_cast, dd.count, dd.first, dd.a, dd.b);
                dcheck(dd.count > 0u, "factor BF16 midpoint cast changes output");
            } else {
                std::printf("MIDPOINT_FACTOR target=%.9g NOT_FOUND_IN_RANGE\n", double(p));
            }
        }
        // mix BF16 midpoint: factor=1 (logit huge positive), streams sum to a
        // midpoint between odd 0x3F81 and even 0x3F82 (1.01171875).
        std::vector<u16> st(size_t(kS) * kH, 0u);
        for (u32 i = 0; i < kH; ++i) {
            // varying odd BF16 base + 2^-8 (half ulp at 1..2) = exact midpoint
            st[0 * kH + i] = u16(0x3F81u + 2u * (i % 8u));
            st[1 * kH + i] = 0x3B80u;
            st[2 * kH + i] = 0u;
        }
        std::vector<f32> lv = {100.0f, 100.0f, 100.0f};
        ReadSpec rs{lv.data(), norm_w1.data(), kEps};
        Out o_rne, o_tr;
        Cfg cr = primary;
        read_norm_single(st.data(), 1u, kS, kH, rs, cr, o_rne);
        cr.mix_cast = 1;
        read_norm_single(st.data(), 1u, kS, kH, rs, cr, o_tr);
        const Diff dd = diff_u16(o_rne.normed, o_tr.normed);
        std::printf("MIDPOINT_MIX mix_f32=%08x mix_bf16_rne=%04x trunc=%04x "
                    "normed_diff=%zu first=%zu rne=%04x trunc=%04x\n",
                    fbits(o_rne.mix_f32[0]), o_rne.mix_bf16[0], o_tr.mix_bf16[0],
                    dd.count, dd.first, dd.a, dd.b);
        dcheck(o_rne.mix_f32[0] == 1.01171875f, "mix midpoint probe reaches midpoint");
        dcheck(o_rne.mix_bf16[0] == 0x3F82u && o_tr.mix_bf16[0] == 0x3F81u,
              "mix midpoint RNE vs trunc differs");
        dcheck(dd.count > 0u, "mix BF16 midpoint cast changes output");
    }

    // ---------------- epsilon / divisor / mix-cast probes -------------------
    {
        // small values so variance ~1e-8; eps dominates.
        std::vector<u16> st(size_t(kS) * kH, 0u);
        for (u32 i = 0; i < kH; ++i) {
            const f32 v = 1e-4f * f32(1 + (i % 5));
            st[0 * kH + i] = rne(v);
            st[1 * kH + i] = rne(-0.5f * v);
            st[2 * kH + i] = rne(0.25f * v);
        }
        std::vector<f32> lv = {0.5f, -1.0f, 2.0f};
        ReadSpec rs1{lv.data(), norm_w1.data(), kEps};
        ReadSpec rs2{lv.data(), norm_w1.data(), 1e-6f};
        ReadSpec rs0{lv.data(), norm_w1.data(), 0.0f};
        Out e1, e2, e0;
        Cfg c1 = primary;
        read_norm_single(st.data(), 1u, kS, kH, rs1, c1, e1);
        read_norm_single(st.data(), 1u, kS, kH, rs2, c1, e2);
        read_norm_single(st.data(), 1u, kS, kH, rs0, c1, e0);
        const Diff d2 = diff_u16(e1.normed, e2.normed);
        const Diff d0 = diff_u16(e1.normed, e0.normed);
        std::printf("EPS_PROBE eps=1e-5 vs 1e-6 diff=%zu first=%zu a=%04x b=%04x ; "
                    "eps=0 diff=%zu first=%zu a=%04x b=%04x\n",
                    d2.count, d2.first, d2.a, d2.b, d0.count, d0.first, d0.a, d0.b);
        dcheck(d2.count > 0u && d0.count > 0u, "epsilon pin changes output bits");
        // dual-read independent eps2: same streams, read2 eps 1e-5 vs 1e-6.
        {
            ReadSpec q1{lv.data(), norm_w1.data(), kEps};
            ReadSpec q2a{lv.data(), norm_w2.data(), kEps};
            ReadSpec q2b{lv.data(), norm_w2.data(), 1e-6f};
            Out a1, a2, b1, b2;
            read_norm_dual(st.data(), 1u, kS, kH, q1, q2a, primary, a1, a2);
            read_norm_dual(st.data(), 1u, kS, kH, q1, q2b, primary, b1, b2);
            const Diff d1 = diff_u16(a1.normed, b1.normed);
            const Diff d2b = diff_u16(a2.normed, b2.normed);
            std::printf("DUAL_EPS2_PROBE read1_diff=%zu read2_eps2_diff=%zu first=%zu "
                        "a=%04x b=%04x\n",
                        d1.count, d2b.count, d2b.first, d2b.a, d2b.b);
            dcheck(d1.count == 0u && d2b.count > 0u,
                   "dual read eps2 is independent and pinned");
        }

        // divisor probe: all streams = 1, factor=1 => xnorm=1, var=5632/5632=1
        // vs 5632/8192=0.6875.
        std::vector<u16> ones(size_t(kS) * kH, 0x3F80u);
        std::vector<f32> lvh = {100.0f, 100.0f, 100.0f};
        ReadSpec rsh{lvh.data(), norm_w1.data(), kEps};
        Out dh, db;
        Cfg ch = primary, cb = primary;
        cb.divisor = kBlock;
        read_norm_single(ones.data(), 1u, kS, kH, rsh, ch, dh);
        read_norm_single(ones.data(), 1u, kS, kH, rsh, cb, db);
        const Diff dd = diff_u16(dh.normed, db.normed);
        std::printf("DIVISOR_PROBE H=5632 var=%08x inv=%08x ; BLOCK=8192 var=%08x inv=%08x ; "
                    "diff=%zu first=%zu a=%04x b=%04x\n",
                    fbits(dh.variance[0]), fbits(dh.inv[0]), fbits(db.variance[0]),
                    fbits(db.inv[0]), dd.count, dd.first, dd.a, dd.b);
        dcheck(dd.count > 0u, "HIDDEN_SIZE divisor pin changes output bits");

        // missing mix BF16 cast probe (use f32 mix in RMSNorm)
        std::vector<u16> stm(size_t(kS) * kH, 0u);
        for (u32 i = 0; i < kH; ++i) {
            stm[0 * kH + i] = u16(0x3F81u + 2u * (i % 8u));
            stm[1 * kH + i] = 0x3B80u;
            stm[2 * kH + i] = 0u;
        }
        Out nc, rc;
        Cfg cnc = primary, crc = primary;
        cnc.mix_cast = 2;
        read_norm_single(stm.data(), 1u, kS, kH, rsh, cnc, nc);
        read_norm_single(stm.data(), 1u, kS, kH, rsh, crc, rc);
        const Diff dn = diff_u16(nc.normed, rc.normed);
        std::printf("NO_MIX_CAST_PROBE diff=%zu first=%zu nocast=%04x cast=%04x\n",
                    dn.count, dn.first, dn.a, dn.b);
        dcheck(dn.count > 0u, "mix BF16 cast pin changes output bits");
    }

    // ---------------- residual stream swizzles / layout ---------------------
    if (t2_T == 2u) {
        const u32 T = t2_T;
        std::vector<u16> base_out;
        Out base;
        read_norm_single(t2_streams.data(), T, kS, kH, spec1, primary, base);
        base_out = base.normed;
        const char* names[4] = {"identity", "reverse", "cyclic", "swap01"};
        const u32 perms[4][3] = {{0, 1, 2}, {2, 1, 0}, {1, 2, 0}, {1, 0, 2}};
        for (int pi = 0; pi < 4; ++pi) {
            std::vector<u16> sw(t2_streams.size());
            for (u32 t = 0; t < T; ++t)
                for (u32 s = 0; s < kS; ++s)
                    for (u32 i = 0; i < kH; ++i)
                        sw[(size_t(t) * kS + s) * kH + i] =
                            t2_streams[(size_t(t) * kS + perms[pi][s]) * kH + i];
            Out o;
            read_norm_single(sw.data(), T, kS, kH, spec1, primary, o);
            const Diff dd = diff_u16(base_out, o.normed);
            std::printf("SWIZZLE actual_t2 perm=%s diff=%zu of %zu first=%zu base=%04x sw=%04x\n",
                        names[pi], dd.count, base_out.size(), dd.first, dd.a, dd.b);
            if (pi > 0) dcheck(dd.count > 0u, std::string("stream swizzle changes bits ") + names[pi]);
        }
        // equal-read-logit control: does permutation still change bits?
        ReadSpec seq{rl_eq.data(), norm_w1.data(), kEps};
        Out eq_base, eq_rev;
        read_norm_single(t2_streams.data(), T, kS, kH, seq, primary, eq_base);
        std::vector<u16> swrev(t2_streams.size());
        for (u32 t = 0; t < T; ++t)
            for (u32 s = 0; s < kS; ++s)
                for (u32 i = 0; i < kH; ++i)
                    swrev[(size_t(t) * kS + s) * kH + i] =
                        t2_streams[(size_t(t) * kS + 2u - s) * kH + i];
        read_norm_single(swrev.data(), T, kS, kH, seq, primary, eq_rev);
        const Diff eqd = diff_u16(eq_base.normed, eq_rev.normed);
        std::printf("SWIZZLE equal_logit reverse diff=%zu of %zu first=%zu a=%04x b=%04x\n",
                    eqd.count, eq_base.normed.size(), eqd.first, eqd.a, eqd.b);

        // layout probe: interpret the same bytes as stream-major [S][T][H]
        std::vector<u16> trans(t2_streams.size());
        for (u32 t = 0; t < T; ++t)
            for (u32 s = 0; s < kS; ++s)
                for (u32 i = 0; i < kH; ++i)
                    trans[(size_t(s) * T + t) * kH + i] =
                        t2_streams[(size_t(t) * kS + s) * kH + i];
        Out tr;
        read_norm_single(trans.data(), T, kS, kH, spec1, primary, tr);
        const Diff td = diff_u16(base_out, tr.normed);
        std::printf("LAYOUT stream_major_vs_token_major diff=%zu of %zu first=%zu a=%04x b=%04x\n",
                    td.count, base_out.size(), td.first, td.a, td.b);
        dcheck(td.count > 0u, "token-major [T][S][H] layout pin changes bits");
    }

    // ---------------- sign / extreme / nonfinite probes ---------------------
    {
        const u16 vals[] = {0x0000u, 0x8000u, 0x3F80u, 0xBF80u, 0x7F7Fu, 0xFF7Fu,
                            0x0001u, 0x8001u, 0x0080u, 0x8080u};
        std::vector<u16> st(size_t(kS) * kH, 0u);
        for (u32 i = 0; i < kH; ++i) {
            st[0 * kH + i] = vals[i % 10u];
            st[1 * kH + i] = vals[(i + 3u) % 10u];
            st[2 * kH + i] = vals[(i + 6u) % 10u];
        }
        std::vector<f32> lv = {0.5f, -1.0f, 2.0f};
        ReadSpec rs{lv.data(), norm_w1.data(), kEps};
        Out o;
        read_norm_single(st.data(), 1u, kS, kH, rs, primary, o);
        size_t nonfinite = 0, first_nf = size_t(-1);
        for (size_t i = 0; i < o.normed.size(); ++i)
            if (((o.normed[i] >> 7) & 0xFFu) == 0xFFu) {
                if (nonfinite == 0) first_nf = i;
                ++nonfinite;
            }
        std::printf("SIGN_EXTREME_PROBE normed_fnv=%016llx var=%08x inv=%08x nonfinite=%zu "
                    "first_nf=%zu first_words=%04x,%04x,%04x\n",
                    (unsigned long long)fnv64(o.normed.data(), o.normed.size() * 2u),
                    fbits(o.variance[0]), fbits(o.inv[0]), nonfinite, first_nf,
                    o.normed[0], o.normed[1], o.normed[2]);

        // nonfinite read_logit probe (BF16 +inf, -inf, NaN)
        const std::vector<u16> nf_bf = {0x7F80u, 0xFF80u, 0x7FC0u};
        const std::vector<f32> nf = expand_vec(nf_bf);
        ReadSpec rsnf{nf.data(), norm_w1.data(), kEps};
        Out onf;
        read_norm_single(st.data(), 1u, kS, kH, rsnf, primary, onf);
        size_t nf_count = 0, first_nf2 = size_t(-1);
        for (size_t i = 0; i < onf.normed.size(); ++i)
            if (((onf.normed[i] >> 7) & 0xFFu) == 0xFFu) {
                if (nf_count == 0) first_nf2 = i;
                ++nf_count;
            }
        std::printf("NONFINITE_LOGIT_PROBE factors_bf16=%04x,%04x,%04x normed_nonfinite=%zu "
                    "first=%zu first_words=%04x,%04x\n",
                    rne(sigmoid_v(nf[0], 0)), rne(sigmoid_v(nf[1], 0)),
                    rne(sigmoid_v(nf[2], 0)), nf_count, first_nf2, onf.normed[0],
                    onf.normed[1]);

        // extreme finite logits {100,-100,0}: factors {1,0,0.5} exactly BF16
        ReadSpec rse{rl_ext.data(), norm_w1.data(), kEps};
        Out oe;
        read_norm_single(st.data(), 1u, kS, kH, rse, primary, oe);
        std::printf("EXTREME_LOGIT_PROBE logits=%.9g,%.9g,%.9g factors_bf16=%04x,%04x,%04x "
                    "normed_fnv=%016llx var=%08x inv=%08x first_words=%04x,%04x\n",
                    double(rl_ext[0]), double(rl_ext[1]), double(rl_ext[2]),
                    rne(sigmoid_v(rl_ext[0], 0)), rne(sigmoid_v(rl_ext[1], 0)),
                    rne(sigmoid_v(rl_ext[2], 0)),
                    (unsigned long long)fnv64(oe.normed.data(), oe.normed.size() * 2u),
                    fbits(oe.variance[0]), fbits(oe.inv[0]), oe.normed[0], oe.normed[1]);
    }

    // ---------------- retention / write cast-order probes ------------------
    {
        // On the actual T=1 ME14 fixture, compare fused write with fma retention
        // vs separate 1 - max_forget*sigmoid (probe), and fused vs eager.
        // Small synthetic probe: write_logit=0.5, retention_logit=0 (BF16 exact),
        // streams = x, update = u. Find a BF16 x/u where eager BF16 retention
        // cast changes the BF16 output vs fused f32 retention.
        const f32 wl = 0.5f, rl = 0.0f;
        const f32 wr = fmul(2.0f, sigmoid_v(wl, 0));
        const f32 sr = sigmoid_v(-rl, 0);
        const f32 ret_fma = ffma(sr, -kMaxForget, 1.0f);
        const f32 ret_sep = fadd(1.0f, fmul(-kMaxForget, sr));
        std::printf("RETENTION formula fma=%08x (%.9g) sep=%08x (%.9g) bf16=%04x "
                    "write=%08x (%.9g) write_bf16=%04x\n",
                    fbits(ret_fma), double(ret_fma), fbits(ret_sep), double(ret_sep),
                    rne(ret_fma), fbits(wr), double(wr), rne(wr));
        bool found = false;
        u16 fx_h = 0, f_out = 0, e_out = 0;
        for (u32 u = 1; u <= 0xFFFFu && !found; ++u) {
            const u16 xh = u16(u);
            if (((xh >> 7) & 0xFFu) == 0xFFu) continue;
            // single element probe using the write reference on H=1, S=1
            u16 s_in[1] = {xh}, prim[1] = {0x3F80u}, extra[1] = {0u};
            f32 wlv[1] = {wl}, rlv[1] = {rl};
            u16 fo[1], eo[1];
            fused_write_ref(s_in, prim, extra, 1u, 1u, 1u, wlv, rlv, kMaxForget, fo);
            eager_write_ref(s_in, prim, extra, 1u, 1u, 1u, wlv, rlv, kMaxForget, eo);
            if (fo[0] != eo[0]) {
                found = true; fx_h = xh; f_out = fo[0]; e_out = eo[0];
            }
        }
        std::printf("RETENTION_CAST_PROBE found=%d stream_bf16=%04x fused=%04x eager=%04x\n",
                    int(found), fx_h, f_out, e_out);
        if (found) dcheck(true, "retention BF16 cast probe found counterexample");

        // retention fma vs separate probe: find BF16 retention_logit where
        // fma(sigmoid(-r),-0.1,1) != 1-0.1*sigmoid(-r) in f32.
        size_t ret_sep_diff = 0;
        u16 first_ret_u = 0;
        u32 first_ret_a = 0, first_ret_b = 0;
        for (u32 u = 0; u <= 0xFFFFu; ++u) {
            const u16 h = u16(u);
            const f32 x = expand(h);
            const f32 sr = sigmoid_v(-x, 0);
            const f32 a = ffma(sr, -kMaxForget, 1.0f);
            const f32 b = fadd(1.0f, fmul(-kMaxForget, sr));
            if (fbits(a) != fbits(b)) {
                if (ret_sep_diff == 0) {
                    first_ret_u = h; first_ret_a = fbits(a); first_ret_b = fbits(b);
                }
                ++ret_sep_diff;
            }
        }
        std::printf("RETENTION_FMA_VS_SEP bf16_logits=65536 diff=%zu first_logit=%04x "
                    "fma_f32=%08x sep_f32=%08x\n",
                    ret_sep_diff, first_ret_u, first_ret_a, first_ret_b);
        // output counterexample for retention fma vs separate (H=1,S=1):
        // use retention_logit=0x3530 (first f32 retention difference) and scan
        // BF16 stream values with update=1, write_logit=0.5.
        bool ret_out_found = false;
        u16 ret_out_x = 0, ret_out_fma = 0, ret_out_sep = 0;
        const u16 ret_l = first_ret_u;
        for (u32 u = 0; u <= 0xFFFFu && !ret_out_found; ++u) {
            const u16 xh = u16(u);
            if (((xh >> 7) & 0xFFu) == 0xFFu) continue;
            const u16 s_in[1] = {xh}, upd[1] = {0x3F80u}, zero[1] = {0u};
            const f32 wlv[1] = {0.5f}, rlv[1] = {expand(ret_l)};
            u16 fo[1], so[1];
            fused_write_ref(s_in, upd, zero, 1u, 1u, 1u, wlv, rlv, kMaxForget, fo, 0, 0);
            fused_write_ref(s_in, upd, zero, 1u, 1u, 1u, wlv, rlv, kMaxForget, so, 0, 1);
            if (fo[0] != so[0]) {
                ret_out_found = true; ret_out_x = xh;
                ret_out_fma = fo[0]; ret_out_sep = so[0];
            }
        }
        std::printf("RETENTION_FMA_OUTPUT_PROBE found=%d retention_logit=%04x "
                    "stream_bf16=%04x fma_out=%04x sep_out=%04x\n",
                    int(ret_out_found), ret_l, ret_out_x, ret_out_fma, ret_out_sep);

        // write gate BF16 cast: retention fixed to exactly 1.0 (logit 100), vary
        // BF16 write_logit and BF16 update; fused uses f32 write, eager casts
        // write to BF16 before addcmul.
        bool wgate_found = false;
        u16 wg_logit = 0, wg_upd = 0, wg_fused = 0, wg_eager = 0;
        u32 wg_write = 0, wg_gate = 0;
        const f32 ret_exact_logit = 100.0f;
        for (u32 u = 0; u <= 0xFFFFu && !wgate_found; ++u) {
            const u16 h = u16(u);
            if (((h >> 7) & 0xFFu) == 0xFFu) continue;
            const f32 wl = expand(h);
            const f32 wf = fmul(2.0f, sigmoid_v(wl, 0));
            const u16 wb = rne(wf);
            if (fbits(wf) == fbits(expand(wb))) continue;
            for (u32 ui = 0; ui < 16u && !wgate_found; ++ui) {
                const u16 uh = u16(0x3F81u + ui * 0x0011u);
                const u16 s_in[1] = {0x0000u}, upd[1] = {uh}, zero[1] = {0u};
                const f32 wlv[1] = {wl}, rlv[1] = {ret_exact_logit};
                u16 fo[1], eo[1];
                fused_write_ref(s_in, upd, zero, 1u, 1u, 1u, wlv, rlv, kMaxForget, fo);
                eager_write_ref(s_in, upd, zero, 1u, 1u, 1u, wlv, rlv, kMaxForget, eo);
                if (fo[0] != eo[0]) {
                    wgate_found = true; wg_logit = h; wg_upd = uh;
                    wg_fused = fo[0]; wg_eager = eo[0];
                    wg_write = fbits(wf); wg_gate = wb;
                }
            }
        }
        std::printf("WRITE_GATE_CAST_PROBE found=%d write_logit=%04x write_f32=%08x "
                    "gate_bf16=%04x update_bf16=%04x fused=%04x eager=%04x\n",
                    int(wgate_found), wg_logit, wg_write, wg_gate, wg_upd,
                    wg_fused, wg_eager);
        dcheck(wgate_found, "write gate BF16 cast probe found counterexample");
    }

    // ---------------- first irreducible unsupported operation --------------
    // 1. tl.sum(x*x, axis=0) over BLOCK_SIZE=8192: reduction order is not in
    // the supplied source. Exact counterexample: BF16 xnorm vector with one
    // large element and 5631 varied small elements; sequential vs balanced tree
    // over 8192 lanes changes variance/rsqrt and at least one BF16 output word.
    {
        bool found = false;
        size_t diff_seq_tree = 0;
        u16 first_a = 0, first_b = 0, found_x0 = 0, found_small = 0, found_trial = 0;
        u32 found_first_i = 0;
        f32 vseq = 0, vtree = 0, vpair = 0, vwarp = 0;
        f32 iseq = 0, itree = 0, ipair = 0, iwarp = 0;
        for (u32 trial = 0; trial < 256u && !found; ++trial) {
            std::vector<u16> xvec(kH, 0u);
            xvec[0] = 0x4080u;  // 4.0, square 16
            for (u32 i = 1; i < kH; ++i)
                xvec[i] = u16(0x3A00u + ((i * 7u + trial * 13u) % 64u));
            std::vector<f32> xf(kH);
            for (u32 i = 0; i < kH; ++i) xf[i] = expand(xvec[i]);
            vseq = fdiv(sum_sq_seq(xf.data(), kH), f32(kH));
            vtree = fdiv(sum_sq_tree_block(xf.data(), kH, kBlock), f32(kH));
            vpair = fdiv(sum_sq_pair(xf.data(), kH), f32(kH));
            vwarp = fdiv(sum_sq_warp512(xf.data(), kH, kBlock), f32(kH));
            iseq = rsqrt_double(fadd(vseq, kEps));
            itree = rsqrt_double(fadd(vtree, kEps));
            ipair = rsqrt_double(fadd(vpair, kEps));
            iwarp = rsqrt_double(fadd(vwarp, kEps));
            for (u32 i = 0; i < kH; ++i) {
                const u16 a = rne(fmul(fmul(xf[i], iseq), 1.0f));
                const u16 b = rne(fmul(fmul(xf[i], itree), 1.0f));
                if (a != b) {
                    if (!found) {
                        found = true; first_a = a; first_b = b;
                        found_x0 = xvec[0]; found_small = xvec[1];
                        found_trial = u16(trial); found_first_i = i;
                    }
                    ++diff_seq_tree;
                }
            }
        }
        std::printf("SUM_ORDER_COUNTEREXAMPLE found=%d trial=%u x0=%04x(%.9g) x1=%04x(%.9g) "
                    "x_i=0x3A00+((i*7+trial*13)%%64) H=%u var_seq=%08x var_tree8192=%08x "
                    "var_pair=%08x var_warp512=%08x inv_seq=%08x inv_tree=%08x "
                    "inv_pair=%08x inv_warp=%08x out_seq_vs_tree_diff=%zu first=%u "
                    "seq=%04x tree=%04x\n",
                    int(found), unsigned(found_trial), found_x0, double(expand(found_x0)),
                    found_small, double(expand(found_small)), kH,
                    fbits(vseq), fbits(vtree), fbits(vpair), fbits(vwarp),
                    fbits(iseq), fbits(itree), fbits(ipair), fbits(iwarp),
                    diff_seq_tree, found_first_i, first_a, first_b);

        // Also test whether the actual ME14 T=2 bytes are sensitive to order.
        size_t actual_diff = 0;
        if (t2_T == 2u) {
            Out os, ot;
            Cfg cs = primary, ct = primary;
            ct.sumk = 1;
            read_norm_single(t2_streams.data(), t2_T, kS, kH, spec1, cs, os);
            read_norm_single(t2_streams.data(), t2_T, kS, kH, spec1, ct, ot);
            const Diff d = diff_u16(os.normed, ot.normed);
            actual_diff = d.count;
            std::printf("SUM_ORDER_ON_ACTUAL_T2 seq_vs_tree8192 normed_diff=%zu of %zu "
                        "first=%zu a=%04x b=%04x var0=%08x/%08x\n",
                        d.count, os.normed.size(), d.first, d.a, d.b,
                        fbits(os.variance[0]), fbits(ot.variance[0]));
        }
        dcheck(found && diff_seq_tree > 0u,
               "tl.sum reduction order exact counterexample exists");
        dcheck(actual_diff > 0u, "tl.sum reduction order changes actual ME14 T=2 bits");
    }

    // 2. tldevice.rsqrt precision: exact counterexample by scanning varied
    // BF16 vectors x and norm weights w so that 1/sqrt(double) and 1/sqrtf
    // give different BF16 output bits.
    {
        bool found = false;
        u16 fx = 0, fw = 0, fout_d = 0, fout_f = 0;
        u32 ftrial = 0, fi = 0;
        f32 fvar = 0.0f, finv_d = 0.0f, finv_f = 0.0f;
        for (u32 trial = 0; trial < 4000u && !found; ++trial) {
            std::vector<f32> xf(kH);
            for (u32 i = 0; i < kH; ++i) {
                const f32 raw = 1.0f + 0.01f * f32((i * 13u + trial * 7u) % 997u);
                const u16 xh = rne(raw);
                xf[i] = expand(xh);
            }
            const f32 var = fdiv(sum_sq_seq(xf.data(), kH), f32(kH));
            const f32 id = rsqrt_double(fadd(var, kEps));
            const f32 iff = rsqrt_float(fadd(var, kEps));
            if (fbits(id) == fbits(iff)) continue;
            for (u32 i = 0; i < kH; ++i) {
                const f32 w = expand(norm_w1[i]);
                const u16 a = rne(fmul(fmul(xf[i], id), w));
                const u16 b = rne(fmul(fmul(xf[i], iff), w));
                if (a != b) {
                    found = true; ftrial = trial; fi = i;
                    fx = rne(1.0f + 0.01f * f32((i * 13u + trial * 7u) % 997u));
                    fw = norm_w1[i]; fout_d = a; fout_f = b;
                    fvar = var; finv_d = id; finv_f = iff;
                    break;
                }
            }
        }
        std::printf("RSQRT_COUNTEREXAMPLE found=%d trial=%u i=%u x_bf16=%04x(%.9g) "
                    "w_bf16=%04x(%.9g) var=%08x inv_double=%08x inv_float=%08x "
                    "out_double=%04x out_float=%04x\n",
                    int(found), ftrial, fi, fx, double(expand(fx)), fw, double(expand(fw)),
                    fbits(fvar), fbits(finv_d), fbits(finv_f), fout_d, fout_f);
        dcheck(found, "tldevice.rsqrt precision exact counterexample exists");

        // actual ME14 T=2 sensitivity to rsqrt precision
        if (t2_T == 2u) {
            Out rd, rf;
            Cfg cd = primary, cf = primary;
            cf.rsqk = 1;
            read_norm_single(t2_streams.data(), t2_T, kS, kH, spec1, cd, rd);
            read_norm_single(t2_streams.data(), t2_T, kS, kH, spec1, cf, rf);
            const Diff d = diff_u16(rd.normed, rf.normed);
            std::printf("RSQRT_ON_ACTUAL_T2 double_vs_float normed_diff=%zu of %zu "
                        "first=%zu a=%04x b=%04x\n",
                        d.count, rd.normed.size(), d.first, d.a, d.b);
        }
    }

    // ---------------- eager read path variants ------------------------------
    {
        // Show the eager path's unsupported torch.matmul reduction/cast order:
        // on actual T=2 bytes, compare matmul sequential FMA vs separate mul+add
        // vs tree-order variance in the RMSNorm class.
        if (t2_T == 2u) {
            Out e_fma, e_sep, e_tree, fused;
            e_fma.normed.assign(size_t(t2_T) * kH, 0u);
            e_sep.normed.assign(size_t(t2_T) * kH, 0u);
            e_tree.normed.assign(size_t(t2_T) * kH, 0u);
            eager_read_norm(t2_streams.data(), t2_T, kS, kH, rl_main.data(),
                            norm_w1.data(), kEps, e_fma.normed.data(), 0, 0);
            eager_read_norm(t2_streams.data(), t2_T, kS, kH, rl_main.data(),
                            norm_w1.data(), kEps, e_sep.normed.data(), 1, 0);
            eager_read_norm(t2_streams.data(), t2_T, kS, kH, rl_main.data(),
                            norm_w1.data(), kEps, e_tree.normed.data(), 0, 1);
            read_norm_single(t2_streams.data(), t2_T, kS, kH, spec1, primary, fused);
            const Diff d1 = diff_u16(e_fma.normed, fused.normed);
            const Diff d2 = diff_u16(e_fma.normed, e_sep.normed);
            const Diff d3 = diff_u16(e_fma.normed, e_tree.normed);
            std::printf("EAGER_VARIANTS actual_t2 fma_vs_fused=%zu first=%zu(%04x/%04x) "
                        "eager_fma_vs_sep=%zu first=%zu(%04x/%04x) "
                        "eager_seq_vs_tree=%zu first=%zu(%04x/%04x)\n",
                        d1.count, d1.first, d1.a, d1.b, d2.count, d2.first, d2.a, d2.b,
                        d3.count, d3.first, d3.a, d3.b);
        }
    }

    std::printf("TOTAL words_compared=%llu\n", (unsigned long long)total_words);
    std::printf("RESULT: %s checks=%llu failures=%llu\n", fails == 0 ? "PASS" : "FAIL",
                (unsigned long long)checks, (unsigned long long)fails);
    return fails == 0 ? 0 : 1;
}
