// D281: join ME16 actual rank partials -> ME14 affine 5632 + shared -> ME14
// fused wide write -> D262 read+next RMSNorm. Dev CPU strict FP, no weights.
#include "d262.cpp"      // frozen D262 read+norm + independent transcription + fixtures
#include "d243_bridge.hpp"  // frozen D243 whole-expert W2 oracle
#include "me16_agg.hpp"  // frozen ME16 transport reduce
#include "me14_bridge.hpp"  // frozen ME14 norm/up/shared/write
#include "d187_router.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace d281 {

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using f32 = float;

const char* kQ = "/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1";
const char* kP = "/tmp/hm-delivery-study.CoKUaGGX/review/cycle/public";
constexpr u32 kN = 1536u, kK = 7168u, kG = 224u, kH = 5632u, kS = 3u, kR = 3u;
constexpr u32 kTopK = 10u, kEpoch = 7u;

u64 checks = 0, fails = 0;
void ck(bool ok, const char* why) {
    ++checks;
    if (!ok) { ++fails; std::printf("FAIL %s\n", why); }
}
inline u32 fb(f32 x) { u32 u; std::memcpy(&u, &x, 4); return u; }
inline f32 bf(u32 u) { f32 x; std::memcpy(&x, &u, 4); return x; }

u64 fnv_bytes(const void* p, size_t n) {
    const u8* q = static_cast<const u8*>(p);
    u64 h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= q[i]; h *= 1099511628211ull; }
    return h;
}
u64 fnv_f32(const std::vector<f32>& v) {
    std::vector<u32> w(v.size());
    for (size_t i = 0; i < v.size(); ++i) w[i] = fb(v[i]);
    return fnv_bytes(w.data(), w.size() * 4u);
}
u64 fnv_u16(const std::vector<u16>& v) {
    return fnv_bytes(v.data(), v.size() * 2u);
}

u64 h32(u64 a, u64 b, u64 c, u64 d) {
    u64 h = 0x9e3779b97f4a7c15ull;
    h = (h ^ a) * 0xff51afd7ed558ccdull;
    h = (h ^ b) * 0xc4ceb9fe1a85ec53ull;
    h = (h ^ c) * 0x165667b19e3779f9ull;
    h = (h ^ d) * 0x9e3779b97f4a7c15ull;
    h ^= h >> 29; h *= 0xbf58476d1ce4e5b9ull; h ^= h >> 32;
    return h;
}

struct DF { size_t count = 0, first = 0; u32 a = 0, b = 0; };
DF diff_f32(const std::vector<f32>& x, const std::vector<f32>& y) {
    DF d;
    const size_t n = std::min(x.size(), y.size());
    for (size_t i = 0; i < n; ++i)
        if (fb(x[i]) != fb(y[i])) {
            if (!d.count) { d.first = i; d.a = fb(x[i]); d.b = fb(y[i]); }
            ++d.count;
        }
    d.count += x.size() > y.size() ? x.size() - y.size() : y.size() - x.size();
    return d;
}
d262::Diff diff_u16(const std::vector<u16>& x, const std::vector<u16>& y) {
    return d262::diff_u16(x, y);
}
struct D32 { size_t count = 0, first = 0; u32 a = 0, b = 0; };
D32 diff_u32(const std::vector<u32>& x, const std::vector<u32>& y) {
    D32 d;
    const size_t n = std::min(x.size(), y.size());
    for (size_t i = 0; i < n; ++i)
        if (x[i] != y[i]) {
            if (!d.count) { d.first = i; d.a = x[i]; d.b = y[i]; }
            ++d.count;
        }
    d.count += x.size() > y.size() ? x.size() - y.size() : y.size() - x.size();
    return d;
}

// compact "count@earliest_row" printers
std::string f_1536(const DF& d, const char* tag) {
    char b[160];
    if (!d.count) std::snprintf(b, sizeof b, "%s=0", tag);
    else std::snprintf(b, sizeof b, "%s=%zu@t%zu/n%zu(%08x/%08x)", tag, d.count,
                       d.first / kN, d.first % kN, d.a, d.b);
    return b;
}
std::string u_1536(const d262::Diff& d, const char* tag) {
    char b[160];
    if (!d.count) std::snprintf(b, sizeof b, "%s=0", tag);
    else std::snprintf(b, sizeof b, "%s=%zu@t%zu/n%zu(%04x/%04x)", tag, d.count,
                       d.first / kN, d.first % kN, d.a, d.b);
    return b;
}
std::string u_H(const d262::Diff& d, const char* tag) {
    char b[160];
    if (!d.count) std::snprintf(b, sizeof b, "%s=0", tag);
    else std::snprintf(b, sizeof b, "%s=%zu@t%zu/n%zu(%04x/%04x)", tag, d.count,
                       d.first / kH, d.first % kH, d.a, d.b);
    return b;
}
std::string u_streams(const d262::Diff& d, const char* tag) {
    char b[160];
    if (!d.count) std::snprintf(b, sizeof b, "%s=0", tag);
    else {
        const size_t t = d.first / (kS * kH), rem = d.first % (kS * kH);
        std::snprintf(b, sizeof b, "%s=%zu@t%zu/s%zu/n%zu(%04x/%04x)", tag, d.count,
                      t, rem / kH, rem % kH, d.a, d.b);
    }
    return b;
}

// ---- ME16 in-process row generation (same pinned recipe as Q/me16) ---------
struct Expert { d243::NativeExpert ne; };
const std::vector<u32> kActive = {0u, 1u, 3u, 4u, 5u, 170u, 171u, 172u, 173u, 174u,
                                  175u, 200u, 341u, 342u, 400u, 510u, 511u};
void build_expert(Expert& e, u32 id) {
    e.ne.id = id;
    e.ne.w.assign(size_t(kN) * kG * 16u, 0u);
    e.ne.s.assign(size_t(kN) * kG, 0u);
    for (size_t i = 0; i < e.ne.w.size(); ++i)
        e.ne.w[i] = u8(h32(id, i, 0x243u, 0x16u) & 0xffu);
    for (size_t i = 0; i < e.ne.s.size(); ++i)
        e.ne.s[i] = u8(110u + (h32(id, i, 0x5cu, 0x16u) % 30u));
}
const d243::NativeExpert& expert_of(const std::vector<Expert>& ex, u32 id) {
    for (size_t i = 0; i < kActive.size(); ++i)
        if (kActive[i] == id) return ex[i].ne;
    std::printf("FATAL missing active expert %u\n", id);
    std::exit(2);
}

void slot_act_asc(u32 m, u32 k, std::vector<f32>& act, std::vector<f32>& asc) {
    act.resize(kK); asc.resize(kG);
    for (u32 j = 0; j < kK; ++j)
        act[j] = f32(int(h32(m, k, j, 0xac7u) % 2001u) - 1000) / 256.0f;
    for (u32 j = 0; j < kG; ++j)
        asc[j] = d243::e8m0_weight(u8(120u + (h32(m, k, j, 0xa5cu) % 15u)));
}

struct CaseData {
    std::string name, hexpath;
    u32 T = 0, slots = 0;
    std::vector<d187::TokenRoute> routes;
    d187::Plan plan;
    std::vector<me14::SlotIdentity> ids;
    std::vector<f32> y;      // [slots][N]
    std::vector<f32> part;   // [R][T][N]
    std::vector<f32> merged; // base F32_F32 Asc
    std::unique_ptr<d262::Fixtures> fx;
};

void build_partials(const d187::Plan& plan, const std::vector<d187::TokenRoute>& routes,
                    const std::vector<f32>& y, u32 T, std::vector<f32>& part) {
    const u32 R = plan.ranks, TK = plan.top_k;
    part.assign(size_t(R) * T * kN, 0.f);
    for (u32 m = 0; m < T; ++m) {
        if (routes[m].padding) continue;
        for (u32 k = 0; k < TK; ++k) {
            const u32 g = m * TK + k;
            const u32 r = plan.inv_rank[g];
            if (r >= R) continue;
            const f32 w = plan.inv_weight[g];
            const f32* yr = y.data() + size_t(g) * kN;
            f32* dst = part.data() + (size_t(r) * T + m) * kN;
            for (u32 n = 0; n < kN; ++n)
                dst[n] = d187::fadd(dst[n], d187::fmul(w, yr[n]));
        }
    }
}
void reduce_base(const std::vector<f32>& part, u32 T, std::vector<f32>& out) {
    out.assign(size_t(T) * kN, 0.f);
    me16::Operand op[kR];
    for (u32 r = 0; r < kR; ++r)
        op[r] = me16::Operand{part.data() + size_t(r) * T * kN, r};
    ck(me16::validate_operands(op, kR) == me16::ReduceErr::Ok, "ME16 operands validate");
    me16::reduce_span(op, 0, u64(T) * kN, out.data(), me16::Mode::F32_F32);
}

// Generic rank-order/type variant; Asc F32_F32 must equal me16::reduce_span.
enum class RankOrder : u32 { Asc = 0, Rot = 1, Desc = 2 };
void reduce_variant(const std::vector<f32>& part, u32 T, me16::Mode mode,
                    RankOrder order, std::vector<f32>& out) {
    out.assign(size_t(T) * kN, 0.f);
    const me16::Operand op[kR] = {
        {part.data() + 0 * size_t(T) * kN, 0u},
        {part.data() + 1 * size_t(T) * kN, 1u},
        {part.data() + 2 * size_t(T) * kN, 2u},
    };
    for (u64 i = 0; i < u64(T) * kN; ++i) {
        f32 p[3];
        for (u32 r = 0; r < 3; ++r) {
            const f32 v = op[r].p[i];
            p[r] = me16::bf16_in(mode)
                       ? me16::widen(me16::f32_to_bf16_rne(v)) : me16::widen(v);
        }
        f32 a, b, c;
        if (order == RankOrder::Asc) { a = p[0]; b = p[1]; c = p[2]; }
        else if (order == RankOrder::Rot) { a = p[1]; b = p[2]; c = p[0]; }
        else { a = p[2]; b = p[1]; c = p[0]; }
        const f32 s = me16::rank_add(me16::rank_add(a, b), c);
        out[i] = me16::bf16_out(mode) ? me16::widen(me16::f32_to_bf16_rne(s)) : s;
    }
}

CaseData build_case(const std::string& name, u32 T, bool pad_token3,
                    const std::vector<Expert>& ex) {
    CaseData c;
    c.name = name;
    c.T = T;
    c.slots = T * kTopK;
    c.hexpath = std::string(kQ) + "/me16/d262_input_" + name + ".hex";
    const std::vector<std::vector<int32_t>> ids2 = {
        {0, 170, 171, 341, 342, 511, 200, 400, 1, 172},
        {0, 170, 171, 341, 342, 511, 200, 400, 1, 172},
        {0, 1, 3, 4, 5, 170, 171, 172, 173, 174},
        {0, 1, 3, 4, 5, 170, 171, 172, 173, 174},
        {0, 170, 171, 341, 342, 511, 200, 400, 1, 172},
        {171, 172, 173, 174, 175, 200, 341, 342, 400, 511},
        {0, 170, 171, 341, 342, 511, 200, 400, 1, 172},
        {0, 1, 3, 4, 5, 170, 171, 172, 173, 174},
    };
    c.routes.resize(T);
    for (u32 m = 0; m < T; ++m) {
        d187::TokenRoute r;
        r.token = m;
        r.padding = pad_token3 && m == 3u;
        r.id.assign(kTopK, -1);
        r.w.assign(kTopK, 0.f);
        if (!r.padding) {
            f32 sum = 0.f;
            for (u32 k = 0; k < kTopK; ++k) {
                const u32 id = u32(ids2[(T == 1 ? 0u : m)][k]);
                const f32 lg = f32(int(h32(m, k, id, 0x1e16u) % 2001u) - 1000) / 256.0f;
                const f32 s = d187::sigmoid_decl(lg);
                r.id[k] = int32_t(id);
                r.w[k] = s;
                sum = d187::fadd(sum, s);
            }
            for (u32 k = 0; k < kTopK; ++k)
                r.w[k] = d187::fmul(d187::fdiv(r.w[k], sum), d187::kRoutedScale);
        }
        c.routes[m] = r;
    }
    d187::PlanCfg cfg;
    cfg.S = T; cfg.top_k = kTopK; cfg.num_experts = 512u; cfg.ranks = kR;
    cfg.window_tokens = 4u; cfg.N = kN; cfg.K = kK;
    const u32 perr = d187::build_plan(c.routes, cfg, c.plan);
    ck(perr == 0u, "build_plan ok");
    ck(c.plan.total_slots == c.slots, "plan slots");

    c.y.assign(size_t(c.slots) * kN, 0.f);
    std::vector<f32> act, asc;
    u32 oerr = 0;
    for (u32 g = 0; g < c.slots; ++g) {
        const u32 m = g / kTopK, k = g % kTopK;
        if (c.routes[m].padding) continue;
        slot_act_asc(m, k, act, asc);
        oerr |= d243::oracle_w2_row(expert_of(ex, u32(c.routes[m].id[k])), act.data(),
                                    asc.data(), c.y.data() + size_t(g) * kN);
    }
    ck(oerr == 0u, "D243 W2 oracle clean");

    build_partials(c.plan, c.routes, c.y, T, c.part);
    reduce_base(c.part, T, c.merged);

    c.ids.assign(c.slots, me14::SlotIdentity{});
    for (u32 m = 0; m < T; ++m) {
        for (u32 k = 0; k < kTopK; ++k) {
            const u32 g = m * kTopK + k;
            if (c.routes[m].padding) {
                c.ids[g] = me14::SlotIdentity{g, d169::kRecInactive, kEpoch, 0u,
                                              0xFFFFFFFFu};
                continue;
            }
            const u32 expert = u32(c.routes[m].id[k]);
            const u32 wi = m / c.plan.window_tokens;
            const d187::WindowPlan& w = c.plan.windows[wi];
            const u32 q = (m - w.token0) * kTopK + k;
            c.ids[g] = me14::SlotIdentity{
                g, w.rec[q], kEpoch,
                d187::expert_rank(expert, c.plan.num_experts, c.plan.ranks), expert};
        }
    }
    c.fx = std::make_unique<d262::Fixtures>(T);
    return c;
}

// ---- ME14 affine / shared / fused write stages -----------------------------
struct AffineOut { std::vector<u16> normed, routed; };

AffineOut affine_5632(const std::vector<f32>& latent, const d262::Fixtures& fx, u32 T) {
    AffineOut a;
    a.normed.assign(size_t(T) * kN, 0u);
    a.routed.assign(size_t(T) * kH, 0u);
    me14::latent_norm(latent.data(), fx.norm_w.data(), T, kN, me14::kNormEps,
                      me14::NormSqrt::kHostDouble, a.normed.data());
    const d199::Ownership own = d199::Ownership::production();
    std::vector<u16> slice;
    for (u32 r = 0; r < own.ranks; ++r) {
        const u32 r0 = own.row_own.begin[r], nr = own.row_own.count[r];
        slice.assign(size_t(T) * nr, 0u);
        me14::up_proj_rows(a.normed.data(), fx.up.data(), T, kN, r0, nr, slice.data());
        for (u32 t = 0; t < T; ++t)
            std::memcpy(a.routed.data() + size_t(t) * kH + r0,
                        slice.data() + size_t(t) * nr, size_t(nr) * 2u);
    }
    return a;
}

std::vector<u16> shared_out_s(u32 T, u32 S,
                              const std::vector<std::vector<f32>>& partials) {
    const d199::Ownership own = d199::Ownership::production();
    std::vector<u16> out(size_t(T) * kH, 0u);
    const u32 e = d199::shared_reduce(own, T, kH, S, partials, out.data(), nullptr);
    ck(e == d199::kOk, "shared_reduce ok");
    return out;
}

std::vector<u16> write_fused(u32 T, const d262::Fixtures& fx,
                             const std::vector<u16>& routed,
                             const std::vector<u16>& shared_out, bool reduce_update = true) {
    const d199::Ownership own = d199::Ownership::production();
    std::vector<u16> streams(size_t(T) * kS * kH, 0u);
    std::vector<u16> slice, local;
    for (u32 r = 0; r < own.ranks; ++r) {
        const u32 r0 = own.row_own.begin[r], nr = own.row_own.count[r];
        slice.assign(size_t(T) * nr, 0u);
        for (u32 t = 0; t < T; ++t)
            std::memcpy(slice.data() + size_t(t) * nr,
                        routed.data() + size_t(t) * kH + r0, size_t(nr) * 2u);
        local.assign(size_t(T) * kS * nr, 0u);
        const d199::BranchView sv = d199::make_shared_view(own, shared_out.data(), T);
        const d199::BranchView rv = d199::make_routed_view(own, r, slice.data(), T);
        const u32 ce = d199::combine_rank_fused(
            own, r, T, kS, fx.streams.data(), sv, rv, reduce_update,
            fx.write_logit.data(), fx.retention_logit.data(), me14::kMaxForget,
            local.data(), nullptr);
        ck(ce == d199::kOk, "combine_rank_fused ok");
        for (u32 t = 0; t < T; ++t)
            for (u32 s = 0; s < kS; ++s)
                std::memcpy(streams.data() + (size_t(t) * kS + s) * kH + r0,
                            local.data() + (size_t(t) * kS + s) * nr, size_t(nr) * 2u);
    }
    return streams;
}

d262::Out read_bound(const std::vector<u16>& streams, u32 T, const d262::ReadSpec& spec,
                     const d262::Cfg& cfg) {
    d262::Out o;
    d262::read_norm_single(streams.data(), T, kS, kH, spec, cfg, o);
    return o;
}

// ---- hex parser (ME16 token-major fp32 bits, 8 words/line) ------------------
bool load_hex(const std::string& path, std::vector<f32>& out, u32* T_hdr,
              std::string* case_hdr, std::string& err) {
    std::ifstream fh(path);
    if (!fh) { err = "open failed"; return false; }
    std::string line;
    out.clear();
    u32 hdr_t = 0;
    std::string hdr_case;
    while (std::getline(fh, line)) {
        if (line.empty()) continue;
        if (line[0] == '#') {
            const size_t p = line.find(" T=");
            if (p != std::string::npos) hdr_t = u32(std::strtoul(line.c_str() + p + 3, nullptr, 10));
            const size_t pc = line.find("case=");
            if (pc != std::string::npos) {
                size_t e = line.find(' ', pc);
                hdr_case = line.substr(pc + 5, e == std::string::npos ? std::string::npos : e - pc - 5);
            }
            continue;
        }
        std::istringstream ss(line);
        std::string tok;
        while (ss >> tok) {
            if (tok.size() != 8) { err = "bad word width"; return false; }
            char* end = nullptr;
            const unsigned long v = std::strtoul(tok.c_str(), &end, 16);
            if (!end || *end != '\0' || v > 0xfffffffful) { err = "bad hex"; return false; }
            out.push_back(bf(u32(v)));
        }
    }
    if (T_hdr) *T_hdr = hdr_t;
    if (case_hdr) *case_hdr = hdr_case;
    return true;
}

struct Specs {
    std::vector<u16> rl_main_bf, norm_w1;
    std::vector<f32> rl_main;
    d262::ReadSpec spec1;
    d262::Cfg primary;
};
Specs make_specs() {
    Specs s;
    s.rl_main_bf = {0xbfe8u, 0xbff3u, 0xbff3u};
    s.rl_main = d262::expand_vec(s.rl_main_bf);
    s.norm_w1.resize(kH);
    u64 seed = 0xd2620001ull;
    for (auto& v : s.norm_w1) v = d262::gen_bf16(seed, 512u);
    s.spec1 = d262::ReadSpec{s.rl_main.data(), s.norm_w1.data(), d262::kEps};
    s.primary = d262::Cfg{};
    return s;
}

std::vector<f32> gen_shared_partials(u32 T, u32 S) {
    // same recipe as ME14/D262: 3 ranks x S splits x T x H f32
    std::vector<f32> flat;
    const std::vector<std::vector<f32>> p = d262::gen_shared(T, S, 0x51edull + T);
    for (u32 r = 0; r < kR; ++r) flat.insert(flat.end(), p[r].begin(), p[r].end());
    return flat;
}
std::vector<std::vector<f32>> unflatten_shared(const std::vector<f32>& flat, u32 T, u32 S) {
    std::vector<std::vector<f32>> out(kR);
    const size_t n = size_t(S) * T * kH;
    for (u32 r = 0; r < kR; ++r)
        out[r].assign(flat.begin() + std::ptrdiff_t(size_t(r) * n),
                      flat.begin() + std::ptrdiff_t(size_t(r + 1) * n));
    return out;
}

// ---- masked W2 oracle control (same body as D243, group mask skip) ---------
u32 oracle_mask(const d243::NativeExpert& ex, const f32* act, const f32* asc,
                const std::vector<u32>& mask, f32* y) {
    u32 err = 0;
    for (u32 n = 0; n < kN; ++n) {
        f32 partial[8]{};
        for (u32 w = 0; w < 8u; ++w) {
            f32 sum = 0.f;
            for (u32 g = w; g < kG; g += 8u) {
                if (!((mask[g >> 5] >> (g & 31u)) & 1u)) continue;
                const u8* blk = ex.w.data() + (size_t(n) * kG + g) * 16u;
                const u8 sc = ex.s[size_t(n) * kG + g];
                if (sc == 255u) err |= 4u;
                const f32 ws = d243::e8m0_weight(sc);
                const f32 a = asc[g];
                f32 p[4]{};
                for (u32 j = 0; j < 32u; ++j) {
                    const u8 byte = blk[j >> 1u];
                    const u8 nib = (j & 1u) ? u8(byte >> 4u) : u8(byte & 0x0fu);
                    const f32 x = act[g * 32u + j];
                    p[(j >> 1u) & 3u] = std::fma(x, d243::e2m1_code(nib), p[(j >> 1u) & 3u]);
                }
                const f32 v = (p[0] + p[1]) + (p[2] + p[3]);
                sum += (v * a) * ws;
            }
            partial[w] = sum;
        }
        f32 v[4];
        for (u32 i = 0; i < 4u; ++i) v[i] = partial[i] + partial[i + 4u];
        y[n] = (v[0] + v[2]) + (v[1] + v[3]);
    }
    return err;
}

// ---- from-hex replay mode ---------------------------------------------------
int run_from_hex(const std::string& path) {
    std::vector<f32> lat;
    u32 Th = 0;
    std::string ch;
    std::string er;
    if (!load_hex(path, lat, &Th, &ch, er)) {
        std::printf("REPLAY_HEX FAIL file=%s err=%s\n", path.c_str(), er.c_str());
        return 2;
    }
    if (lat.size() % kN != 0u) { std::printf("REPLAY_HEX FAIL size=%zu\n", lat.size()); return 2; }
    const u32 T = u32(lat.size() / kN);
    if (T != 1u && T != 8u) { std::printf("REPLAY_HEX FAIL unsupported T=%u\n", T); return 2; }
    if (Th && Th != T) { std::printf("REPLAY_HEX FAIL header T=%u words T=%u\n", Th, T); return 2; }
    const Specs sp = make_specs();
    d262::Fixtures fx(T);
    const auto shared_flat = gen_shared_partials(T, 1u);
    const auto shared_p = unflatten_shared(shared_flat, T, 1u);
    const auto sh = shared_out_s(T, 1u, shared_p);
    const AffineOut a = affine_5632(lat, fx, T);
    const auto st = write_fused(T, fx, a.routed, sh, true);
    const auto rd = read_bound(st, T, sp.spec1, sp.primary);
    std::printf("REPLAY_HEX file=%s case=%s T=%u words=%zu latent_fnv=%016llx "
                "normed_fnv=%016llx routed_fnv=%016llx shared_fnv=%016llx "
                "streams_fnv=%016llx read_fnv=%016llx\n",
                path.c_str(), ch.c_str(), T, lat.size(),
                (unsigned long long)fnv_f32(lat), (unsigned long long)fnv_u16(a.normed),
                (unsigned long long)fnv_u16(a.routed), (unsigned long long)fnv_u16(sh),
                (unsigned long long)fnv_u16(st), (unsigned long long)fnv_u16(rd.normed));
    return 0;
}

}  // namespace d281

int d281_entry(int argc, char** argv) {
    using namespace d281;
    if (argc >= 3 && std::string(argv[1]) == "--from-hex") return run_from_hex(argv[2]);
    std::printf("D281 join ME16 rank partials -> affine 5632 -> ME14 write -> D262 read\n");
    std::printf("ENV lock=5 core=5 strict_fp dev_cpu_only no_device_claim\n");

    // params pin
    {
        std::ifstream fh(std::string(kP) + "/params.json");
        std::stringstream ss; ss << fh.rdbuf();
        const std::string s = ss.str();
        auto has = [&](const char* k) { return s.find(k) != std::string::npos; };
        ck(has("\"dim\"") && has("5632") && has("\"expert_latent_dim\"") &&
           has("\"num_experts_per_tok\"") && has("\"num_experts\""), "params.json pinned keys");
    }
    ck(me14::kHidden == kH && me14::kLatent == kN && me14::kInter == kK &&
       me14::kStreams == kS && me14::kGroups == kG && me14::kTopK == kTopK,
       "ME14 constants match D281 geometry");

    std::vector<Expert> ex(kActive.size());
    for (size_t i = 0; i < kActive.size(); ++i) build_expert(ex[i], kActive[i]);
    const u64 rec_body = u64(kN) * kG * 16u + u64(kN) * kG;
    ck(rec_body == 5849088ull, "native record body 5,849,088 B");

    const Specs sp = make_specs();
    bool any_rms_diff = false;
    std::string rms_summary_t1, rms_summary_t8;
    std::string wire_summary, order_summary;
    const char* kWireNames[4] = {"F32_F32", "BF16_F32", "F32_BF16", "BF16_BF16"};

    for (u32 ci = 0; ci < 2; ++ci) {
        const u32 T = ci == 0 ? 1u : 8u;
        const std::string name = ci == 0 ? "t1-k10" : "t8-k10";
        CaseData c = build_case(name, T, ci == 1, ex);
        d262::Fixtures& fx = *c.fx;
        const auto shared1_flat = gen_shared_partials(T, 1u);
        const auto shared1 = unflatten_shared(shared1_flat, T, 1u);
        const auto shared8_flat = gen_shared_partials(T, 8u);
        const auto shared8 = unflatten_shared(shared8_flat, T, 8u);
        const auto sh1 = shared_out_s(T, 1u, shared1);
        const auto sh8 = shared_out_s(T, 8u, shared8);

        std::printf("CASE %s T=%u topk=%u slots=%u windows=%zu\n", name.c_str(), T,
                    kTopK, c.slots, c.plan.windows.size());
        std::printf("INPUT_CONTRACT case=%s T=%u topk=%u ranks=3 N=%u K=%u G=%u H=%u "
                    "streams=%u shared_S={1,8} eps=1e-5 max_forget=0.1 routed_scale=3.16 "
                    "gslot=token*topk+k y=[slots][N]f32 partial=[R][T][N]f32 latent=[T][N]f32 "
                    "up=[H][N]bf16 split=1878/1877/1877 shared=[R][S*T*H]f32 "
                    "streams=[T][3][H]bf16 read_norm=[T][H]bf16 hex=token_major_word_be32\n",
                    name.c_str(), T, kTopK, kN, kK, kG, kH, kS);

        // ---- frozen ME16 hex check + replay --------------------------------
        {
            std::vector<f32> hexlat;
            u32 Th = 0;
            std::string ch, er;
            const bool ok = load_hex(c.hexpath, hexlat, &Th, &ch, er);
            ck(ok, "ME16 hex loads");
            ck(Th == T && ch == name && hexlat.size() == size_t(T) * kN, "ME16 hex header");
            const DF dh = diff_f32(c.merged, hexlat);
            ck(dh.count == 0u, "in-process ME16 merged == frozen hex");
            std::printf("STAGE me16_hex case=%s diff=%zu words=%zu merged_fnv=%016llx\n",
                        name.c_str(), dh.count, c.merged.size(),
                        (unsigned long long)fnv_f32(c.merged));
            // full tail+read from the hex file (replay path)
            const AffineOut ha = affine_5632(hexlat, fx, T);
            const auto hst = write_fused(T, fx, ha.routed, sh1, true);
            const auto hrd = read_bound(hst, T, sp.spec1, sp.primary);
            const AffineOut ba = affine_5632(c.merged, fx, T);
            const auto bst1 = write_fused(T, fx, ba.routed, sh1, true);
            ck(diff_u16(ha.normed, ba.normed).count == 0u &&
               diff_u16(ha.routed, ba.routed).count == 0u &&
               diff_u16(hst, bst1).count == 0u &&
               diff_u16(hrd.normed, read_bound(bst1, T, sp.spec1, sp.primary).normed).count == 0u,
               "hex replay tail+read == in-process");
            std::printf("REPLAY_HEX_CHECK case=%s file=%s latent_diff=0 normed_diff=0 "
                        "routed_diff=0 streams_diff=0 read_diff=0 executable='d281-host "
                        "--from-hex %s'\n", name.c_str(), c.hexpath.c_str(), c.hexpath.c_str());
        }

        // ---- base chain ----------------------------------------------------
        const AffineOut baseA = affine_5632(c.merged, fx, T);
        const auto baseSt1 = write_fused(T, fx, baseA.routed, sh1, true);
        const auto baseSt8 = write_fused(T, fx, baseA.routed, sh8, true);
        const auto baseRd1 = read_bound(baseSt1, T, sp.spec1, sp.primary);
        const auto baseRd8 = read_bound(baseSt8, T, sp.spec1, sp.primary);
        std::printf("BASE case=%s S=1 latent_fnv=%016llx normed_fnv=%016llx "
                    "routed_fnv=%016llx shared_fnv=%016llx streams_fnv=%016llx "
                    "read_fnv=%016llx\n", name.c_str(),
                    (unsigned long long)fnv_f32(c.merged),
                    (unsigned long long)fnv_u16(baseA.normed),
                    (unsigned long long)fnv_u16(baseA.routed),
                    (unsigned long long)fnv_u16(sh1),
                    (unsigned long long)fnv_u16(baseSt1),
                    (unsigned long long)fnv_u16(baseRd1.normed));
        std::printf("BASE case=%s S=8 latent_fnv=%016llx normed_fnv=%016llx "
                    "routed_fnv=%016llx shared_fnv=%016llx streams_fnv=%016llx "
                    "read_fnv=%016llx\n", name.c_str(),
                    (unsigned long long)fnv_f32(c.merged),
                    (unsigned long long)fnv_u16(baseA.normed),
                    (unsigned long long)fnv_u16(baseA.routed),
                    (unsigned long long)fnv_u16(sh8),
                    (unsigned long long)fnv_u16(baseSt8),
                    (unsigned long long)fnv_u16(baseRd8.normed));

        // ---- exact stage bits vs frozen ME14 join (rank-partial + F32 latent) --
        {
            me14::Policy pol;
            pol.residual = me14::Residual::kFused;
            pol.latent = me14::LatentCast::kF32;
            pol.norm_sqrt = me14::NormSqrt::kHostDouble;
            pol.reduce_update = true;
            pol.home_mode = 0;
            pol.inverse = d187::kRankPartialOrder;
            for (u32 si = 0; si < 2; ++si) {
                const u32 S = si == 0 ? 1u : 8u;
                const auto& spv = si == 0 ? shared1 : shared8;
                const auto& shx = si == 0 ? sh1 : sh8;
                const auto& stx = si == 0 ? baseSt1 : baseSt8;
                me14::JoinIn in;
                in.plan = c.plan; in.ids = c.ids; in.y_slots = c.y.data();
                in.producer_epoch = kEpoch; in.producer_err = 0u;
                in.latent_norm_w = fx.norm_w.data();
                in.up_proj = fx.up.data();
                in.shared_partials = &spv; in.shared_splits = S;
                in.streams = fx.streams.data();
                in.write_logit = fx.write_logit.data();
                in.retention_logit = fx.retention_logit.data();
                in.pol = pol;
                me14::JoinOut ref;
                const u32 je = me14::join(in, ref);
                ck(je == me14::kOk, "frozen ME14 join ok");
                const DF dl = diff_f32(ref.latent, c.merged);
                const d262::Diff dn = diff_u16(ref.normed, baseA.normed);
                const d262::Diff dr = diff_u16(ref.routed_full, baseA.routed);
                const d262::Diff dsh = diff_u16(ref.shared_out, shx);
                const d262::Diff ds = diff_u16(ref.streams_out, stx);
                ck(dl.count == 0u && dn.count == 0u && dr.count == 0u &&
                   dsh.count == 0u && ds.count == 0u, "stage bits == frozen ME14 join");
                std::printf("STAGE me14_join case=%s S=%u latent=%zu normed=%zu "
                            "routed=%zu shared=%zu streams=%zu (all word-exact)\n",
                            name.c_str(), S, dl.count, dn.count, dr.count, dsh.count,
                            ds.count);
            }
        }
        // ---- write equation + independent D262 transcription ----------------
        {
            std::vector<u16> wref(baseSt1.size());
            d262::fused_write_ref(fx.streams.data(), sh1.data(), baseA.routed.data(), T,
                                  kS, kH, fx.write_logit.data(),
                                  fx.retention_logit.data(), me14::kMaxForget,
                                  wref.data());
            const d262::Diff dw = diff_u16(wref, baseSt1);
            ck(dw.count == 0u, "ME14 streams_out == D262 fused_write_ref");
            std::vector<u16> ind(baseRd1.normed.size());
            d262::indep::run(baseSt1.data(), T, kS, kH, sp.rl_main.data(),
                             sp.norm_w1.data(), d262::kEps, ind.data());
            const d262::Diff di = diff_u16(ind, baseRd1.normed);
            ck(di.count == 0u, "D262 bound read == independent transcription");
            std::printf("STAGE d262_read case=%s write_fused_diff=%zu indep_diff=%zu "
                        "read_fnv=%016llx\n", name.c_str(), dw.count, di.count,
                        (unsigned long long)fnv_u16(baseRd1.normed));
        }

        // ---- shared branch controls ----------------------------------------
        {
            const d262::Diff dsh18 = diff_u16(sh1, sh8);
            const d262::Diff dst18 = diff_u16(baseSt1, baseSt8);
            const d262::Diff drd18 = diff_u16(baseRd1.normed, baseRd8.normed);
            std::printf("SHARED S=1_vs_S=8 shared=%s streams=%s read=%s\n",
                        u_H(dsh18, "d").c_str(), u_streams(dst18, "d").c_str(),
                        u_H(drd18, "d").c_str());
            // drop shared branch
            std::vector<u16> zero(size_t(T) * kH, 0u);
            const auto st0 = write_fused(T, fx, baseA.routed, zero, true);
            const auto rd0 = read_bound(st0, T, sp.spec1, sp.primary);
            const d262::Diff ds0 = diff_u16(baseSt1, st0);
            const d262::Diff dr0 = diff_u16(baseRd1.normed, rd0.normed);
            ck(ds0.count > 0u && dr0.count > 0u, "dropping shared changes streams+read");
            std::printf("CONTROL shared_drop case=%s streams=%s read=%s\n", name.c_str(),
                        u_streams(ds0, "d").c_str(), u_H(dr0, "d").c_str());
            // reduce_update swapped (f32_add commutative)
            const auto stf = write_fused(T, fx, baseA.routed, sh1, false);
            const d262::Diff drf = diff_u16(baseSt1, stf);
            std::printf("SHARED reduce_update=true_vs_false streams=%s\n",
                        u_streams(drf, "d").c_str());
        }

        // ---- frozen ME14 default competitor (slot order + BF16 latent) ------
        {
            me14::Policy pd;
            me14::JoinIn in;
            in.plan = c.plan; in.ids = c.ids; in.y_slots = c.y.data();
            in.producer_epoch = kEpoch; in.producer_err = 0u;
            in.latent_norm_w = fx.norm_w.data();
            in.up_proj = fx.up.data();
            in.shared_partials = &shared1; in.shared_splits = 1u;
            in.streams = fx.streams.data();
            in.write_logit = fx.write_logit.data();
            in.retention_logit = fx.retention_logit.data();
            in.pol = pd;
            me14::JoinOut refd;
            const u32 jed = me14::join(in, refd);
            ck(jed == me14::kOk, "ME14 default join ok");
            const auto rdd = read_bound(refd.streams_out, T, sp.spec1, sp.primary);
            const DF dl = diff_f32(refd.latent, c.merged);
            const d262::Diff dn = diff_u16(refd.normed, baseA.normed);
            const d262::Diff dr = diff_u16(refd.routed_full, baseA.routed);
            const d262::Diff dsh = diff_u16(refd.shared_out, sh1);
            const d262::Diff ds = diff_u16(refd.streams_out, baseSt1);
            const d262::Diff drd = diff_u16(rdd.normed, baseRd1.normed);
            std::printf("ABLATE case=%s label=me14_default_slot_bf16 %s %s %s "
                        "shared=%zu %s %s\n", name.c_str(),
                        f_1536(dl, "latent").c_str(), u_1536(dn, "normed").c_str(),
                        u_H(dr, "routed").c_str(), dsh.count,
                        u_streams(ds, "streams").c_str(),
                        u_H(drd, "read").c_str());
        }

        // ---- ablation helper ------------------------------------------------
        struct Chain {
            DF lat; d262::Diff normed, routed, streams, read;
        };
        auto chain = [&](const std::vector<f32>& lat) -> Chain {
            Chain r;
            r.lat = diff_f32(lat, c.merged);
            const AffineOut a = affine_5632(lat, fx, T);
            r.normed = diff_u16(a.normed, baseA.normed);
            r.routed = diff_u16(a.routed, baseA.routed);
            const auto st = write_fused(T, fx, a.routed, sh1, true);
            r.streams = diff_u16(st, baseSt1);
            const auto rd = read_bound(st, T, sp.spec1, sp.primary);
            r.read = diff_u16(rd.normed, baseRd1.normed);
            return r;
        };
        auto print_ablate = [&](const char* label, const Chain& r) {
            std::printf("ABLATE case=%s label=%s %s %s %s %s %s\n", name.c_str(), label,
                        f_1536(r.lat, "latent").c_str(), u_1536(r.normed, "normed").c_str(),
                        u_H(r.routed, "routed").c_str(), u_streams(r.streams, "streams").c_str(),
                        u_H(r.read, "read").c_str());
        };

        // ---- rank order -----------------------------------------------------
        {
            // sanity: generic Asc/F32 == me16::reduce_span
            std::vector<f32> chkmerge;
            reduce_variant(c.part, T, me16::Mode::F32_F32, RankOrder::Asc, chkmerge);
            ck(diff_f32(chkmerge, c.merged).count == 0u, "reduce_variant Asc == me16::reduce_span");
            // slot order (D187 kSlotOrder) on the same actual y rows
            std::vector<f32> slot(size_t(T) * kN, 0.f);
            d187::Counters cc{};
            d187::scatter_inverse(c.plan, c.y.data(), slot.data(), cc, d187::kSlotOrder);
            const Chain rs = chain(slot);
            print_ablate("rank=slot", rs);
            ck(rs.lat.count == (T == 1u ? 964u : 5746u), "slot order diff count 964/5746");
            order_summary += " " + name + ":slot=" + std::to_string(rs.lat.count) +
                             "@t" + std::to_string(rs.lat.first / kN) + "/n" +
                             std::to_string(rs.lat.first % kN);
            for (u32 oi = 1; oi < 3; ++oi) {
                std::vector<f32> lv;
                reduce_variant(c.part, T, me16::Mode::F32_F32, RankOrder(oi), lv);
                const Chain r = chain(lv);
                print_ablate(oi == 1 ? "rank=rotated" : "rank=descending", r);
                ck(r.lat.count > 0u, "rank order actually changes bits");
            }
        }

        // ---- wire precision (fabric 4 modes, separately) --------------------
        for (u32 mi = 1; mi < 4; ++mi) {
            std::vector<f32> lv;
            reduce_variant(c.part, T, me16::Mode(mi), RankOrder::Asc, lv);
            const Chain r = chain(lv);
            const std::string lab = std::string("wire=") + kWireNames[mi];
            print_ablate(lab.c_str(), r);
            ck(r.lat.count > 0u, "wire precision changes bits");
            wire_summary += " " + name + ":" + kWireNames[mi] + "=" +
                            std::to_string(r.read.count) + "@t" +
                            std::to_string(r.read.first / kH) + "/n" +
                            std::to_string(r.read.first % kH);
        }

        // ---- RMS reduction separate (D262 variants on the joined streams) ---
        {
            const char* rnames[4] = {"seq", "tree8192", "pairH", "warp512"};
            for (u32 ski = 1; ski < 4; ++ski) {
                d262::Cfg cf = sp.primary;
                cf.sumk = int(ski);
                const auto o = read_bound(baseSt1, T, sp.spec1, cf);
                const d262::Diff dm = diff_u16(o.mix_bf16, baseRd1.mix_bf16);
                const d262::Diff dn = diff_u16(o.normed, baseRd1.normed);
                const size_t vfirst = [&]() {
                    for (u32 t = 0; t < T; ++t)
                        if (fb(o.variance[t]) != fb(baseRd1.variance[t])) return size_t(t);
                    return size_t(-1);
                }();
                ck(dm.count == 0u, "RMS sum order leaves mix unchanged");
                if (dn.count) any_rms_diff = true;
                char vbuf[128];
                if (vfirst == size_t(-1)) std::snprintf(vbuf, sizeof vbuf, "var_t=none");
                else std::snprintf(vbuf, sizeof vbuf, "var_t=%zu(%08x/%08x)", vfirst,
                                   fb(baseRd1.variance[vfirst]), fb(o.variance[vfirst]));
                std::printf("RMS case=%s S=1 variant=%s mix_diff=%zu %s %s\n",
                            name.c_str(), rnames[ski], dm.count,
                            u_H(dn, "normed").c_str(), vbuf);
                auto rowdiff = [](const d262::Diff& d) {
                    if (!d.count) return std::string("0");
                    return std::to_string(d.count) + "@t" + std::to_string(d.first / kH) +
                           "/n" + std::to_string(d.first % kH);
                };
                std::string ssum = std::string(rnames[ski]) + "=" + rowdiff(dn);
                if (T == 1u) rms_summary_t1 += " " + ssum; else rms_summary_t8 += " " + ssum;
            }
            // rsqrt double vs float
            d262::Cfg cf = sp.primary;
            cf.rsqk = 1;
            const auto o = read_bound(baseSt1, T, sp.spec1, cf);
            const d262::Diff dn = diff_u16(o.normed, baseRd1.normed);
            size_t ifirst = size_t(-1);
            for (u32 t = 0; t < T; ++t)
                if (fb(o.inv[t]) != fb(baseRd1.inv[t])) { ifirst = t; break; }
            char ibuf[128];
            if (ifirst == size_t(-1)) std::snprintf(ibuf, sizeof ibuf, "inv_t=none");
            else std::snprintf(ibuf, sizeof ibuf, "inv_t=%zu(%08x/%08x)", ifirst,
                               fb(baseRd1.inv[ifirst]), fb(o.inv[ifirst]));
            std::printf("RMS case=%s S=1 variant=rsqrt_float %s %s\n", name.c_str(),
                        u_H(dn, "normed").c_str(), ibuf);
        }

        // ---- scale control (E8M0 weight scale byte + 255 fault) -------------
        {
            u32 g0 = 0;
            while (g0 < c.slots) {
                const u32 m = g0 / kTopK;
                if (!c.routes[m].padding) break;
                ++g0;
            }
            const u32 m = g0 / kTopK, k = g0 % kTopK;
            const u32 eid = u32(c.routes[m].id[k]);
            d243::NativeExpert ne = expert_of(ex, eid);
            std::vector<f32> act, asc;
            slot_act_asc(m, k, act, asc);
            std::vector<f32> row0(kN), rowm(kN);
            const u32 e0 = d243::oracle_w2_row(ne, act.data(), asc.data(), row0.data());
            ne.s[0] ^= 1u;
            const u32 em = d243::oracle_w2_row(ne, act.data(), asc.data(), rowm.data());
            const DF dry = diff_f32(row0, rowm);
            std::vector<f32> y2 = c.y, part2, merged2;
            std::memcpy(y2.data() + size_t(g0) * kN, rowm.data(), kN * 4u);
            build_partials(c.plan, c.routes, y2, T, part2);
            reduce_base(part2, T, merged2);
            const DF dlat = diff_f32(merged2, c.merged);
            ck(e0 == 0u && em == 0u && dry.count > 0u && dlat.count > 0u,
               "weight scale mutation propagates");
            d243::NativeExpert neb = expert_of(ex, eid);
            neb.s[0] = 255u;
            std::vector<f32> rowb(kN);
            const u32 eb = d243::oracle_w2_row(neb, act.data(), asc.data(), rowb.data());
            ck((eb & 4u) != 0u, "scale 255 sets oracle scale fault");
            std::printf("CONTROL scale case=%s slot=%u expert=%u y_row_diff=%zu@n%zu "
                        "latent=%s invalid255_err=%u\n", name.c_str(), g0, eid,
                        dry.count, dry.first, f_1536(dlat, "d").c_str(), eb);
        }

        // ---- mask control (D187 union + live group drop) --------------------
        {
            const d187::WindowPlan& w0 = c.plan.windows[0];
            std::vector<u32> sm(size_t(w0.slots) * kG);
            for (u32 q = 0; q < w0.slots; ++q)
                for (u32 g = 0; g < kG; ++g)
                    sm[size_t(q) * kG + g] = u32(h32(q, g, 0x3a5cu, 0x281u) & 0xffffu);
            d187::WindowPlan cp = w0;
            d187::build_union_masks(cp, sm.data(), kG);
            size_t mism = 0;
            for (u32 z = 0; z < w0.U(); ++z)
                for (u32 g = 0; g < kG; ++g) {
                    u32 acc = 0;
                    for (u32 q = 0; q < w0.slots; ++q)
                        if (w0.slot_z[q] == z) acc |= sm[size_t(q) * kG + g];
                    if (acc != cp.union_mask[size_t(z) * kG + g]) ++mism;
                }
            ck(mism == 0u, "union mask == independent OR");
            // drop one live slot mask word and check union changes
            size_t drop_q = 0, drop_g = 0;
            bool found_drop = false;
            for (u32 q = 0; q < w0.slots && !found_drop; ++q) {
                if (w0.slot_z[q] == 0xffffffffu) continue;
                for (u32 g = 0; g < kG; ++g)
                    if (sm[size_t(q) * kG + g]) {
                        drop_q = q; drop_g = g; found_drop = true; break;
                    }
            }
            ck(found_drop, "live mask bit exists");
            std::vector<u32> sm2 = sm;
            sm2[drop_q * kG + drop_g] = 0u;
            d187::WindowPlan cp2 = w0;
            d187::build_union_masks(cp2, sm2.data(), kG);
            const D32 du = diff_u32(cp.union_mask, cp2.union_mask);
            ck(du.count > 0u, "dropping live slot mask bit changes union");
            // masked W2 oracle: all-live == dense; drop one live group changes row
            const u32 q0 = drop_q;
            const u32 z0 = w0.slot_z[q0];
            const u32 eid = w0.experts[z0].expert;
            const d243::NativeExpert& ne = expert_of(ex, eid);
            const u32 wq = w0.token0 + q0 / kTopK, kq = q0 % kTopK;
            std::vector<f32> act, asc;
            slot_act_asc(wq, kq, act, asc);
            const u32 mw = (kG + 31u) / 32u;
            std::vector<u32> mask(mw, 0xffffffffu);
            std::vector<f32> yfull(kN), yref(kN);
            oracle_mask(ne, act.data(), asc.data(), mask, yfull.data());
            d243::oracle_w2_row(ne, act.data(), asc.data(), yref.data());
            const DF dself = diff_f32(yfull, yref);
            ck(dself.count == 0u, "masked oracle all-live == dense oracle");
            size_t dg = 0, dn_first = 0, dcount = 0;
            u32 da = 0, db = 0;
            for (u32 g = 0; g < kG; ++g) {
                std::vector<u32> m2 = mask;
                m2[g >> 5] &= ~(1u << (g & 31u));
                std::vector<f32> yd(kN);
                oracle_mask(ne, act.data(), asc.data(), m2, yd.data());
                const DF dd = diff_f32(yd, yref);
                if (dd.count) { dg = g; dn_first = dd.first; dcount = dd.count;
                                da = dd.a; db = dd.b; break; }
            }
            ck(dcount > 0u, "dropping live group changes masked W2 row");
            std::printf("CONTROL mask case=%s union_exact=%zu dropped_union_bit=%zu@z%zu/g%zu "
                        "slot=%zu group=%zu y_diff=%zu@n%zu(%08x/%08x) all_live_vs_dense=%zu\n",
                        name.c_str(), mism, du.count, du.first / kG, du.first % kG,
                        drop_q, dg, dcount, dn_first, da, db, dself.count);
        }

        // ---- layout control (stream-major vs token-major reinterpret) -------
        {
            std::vector<u16> alt(baseSt1.size());
            for (u32 t = 0; t < T; ++t)
                for (u32 s = 0; s < kS; ++s)
                    for (u32 i = 0; i < kH; ++i)
                        alt[(size_t(t) * kS + s) * kH + i] =
                            baseSt1[(size_t(s) * T + t) * kH + i];
            const auto rdalt = read_bound(alt, T, sp.spec1, sp.primary);
            const d262::Diff dl = diff_u16(rdalt.normed, baseRd1.normed);
            if (T > 1u) ck(dl.count > 0u, "stream layout reinterpretation changes read");
            std::printf("CONTROL layout case=%s T=%u stream_major_vs_token_major read=%s\n",
                        name.c_str(), T, u_H(dl, "d").c_str());
        }
    }

    // ---- summary + native refusal ------------------------------------------
    std::printf("SUMMARY order_slot:%s\n", order_summary.c_str());
    std::printf("SUMMARY wire_read_diffs:%s\n", wire_summary.c_str());
    std::printf("SUMMARY rms_normed_diffs T=1:%s T=8:%s any_diff=%d\n",
                rms_summary_t1.c_str(), rms_summary_t8.c_str(), int(any_rms_diff));
    std::printf("NATIVE_QUALIFICATION: REFUSED unresolved=wire_mode(4 modes), "
                "rmsnorm_variance_reduction_order(seq vs tree8192/pair/warp; D262 T2 3/11264), "
                "device_exp_rsqrt, routed_expert_up_proj_gemm_order\n");
    std::printf("EARLIEST_UNRESOLVED wire=see ABLATE wire=* read rows; "
                "rms=see RMS tree8192/pairH/warp512 rows; order=see ABLATE rank=slot\n");
    std::printf("RESULT: %s checks=%llu failures=%llu\n",
                fails ? "FAIL" : "PASS", (unsigned long long)checks,
                (unsigned long long)fails);
    return fails ? 1 : 0;
}
