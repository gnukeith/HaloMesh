#include "hm_ml5_loader.h"
#include "me10_w2.hpp"
#include "gdp.hpp"
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <cstdio>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace hml5;
using me10::expand;
using Words = std::vector<uint16_t>;
using Bytes = std::vector<uint8_t>;
using F = std::vector<float>;

constexpr unsigned T = 6, D = 64, R = 3, RANKS = 3;
constexpr unsigned SH = 32, SV = 256, SI = 128, SN = 8;
constexpr unsigned GH_MAX = 40, GQK = 128, GV = 64, GSL = 3, GC = 4;
constexpr std::array<unsigned, RANKS> kHeadStart40 = {0, 14, 27};
constexpr std::array<unsigned, RANKS> kHeadCnt40 = {14, 13, 13};
constexpr unsigned C = GQK + GSL * (GQK + GV);
constexpr unsigned kExperts = 8, kTopK = 3;
constexpr float kClamp = 16.f, kRoutedScale = 3.16f, kMaxForget = 0.1f;

void require(bool ok, const std::string &msg) {
    if (!ok) throw std::runtime_error(msg);
}

uint16_t bf16(float x) {
    auto y = me10::bf16(x);
    require(std::isfinite(expand(y)), "nonfinite BF16");
    return y;
}

float sigmoid_decl(float x) { return float(1.0 / (1.0 + std::exp(-(double)x))); }
float sigmoid_host_f32(float x) {
    float e = float(std::exp(-(double)x));
    float s = 1.0f + e;
    return float(1.0 / (double)s);
}

struct TRec { std::string label; size_t off = 0, len = 0, elem = 0; };
struct TokenTrace {
    Bytes b;
    std::vector<TRec> recs;
    template <class X> void save(const std::string &label, const X &v) {
        TRec r{label, b.size(), v.size() * sizeof(v[0]), sizeof(v[0])};
        recs.push_back(r);
        auto p = reinterpret_cast<const uint8_t *>(v.data());
        b.insert(b.end(), p, p + r.len);
    }
    const TRec *find(const std::string &label) const {
        for (auto &r : recs) if (r.label == label) return &r;
        return nullptr;
    }
};

Words rounded(const F &x) {
    Words y;
    y.reserve(x.size());
    for (float a : x) y.push_back(bf16(a));
    return y;
}
F values(const Words &x) {
    F v;
    v.reserve(x.size());
    for (auto a : x) v.push_back(expand(a));
    return v;
}
Words slice(const Words &x, size_t off, size_t n) {
    require(off + n <= x.size(), "slice bounds");
    return Words(x.begin() + long(off), x.begin() + long(off + n));
}

Words project(const Words &w, const Words &x) {
    require(x.size() == D && w.size() % D == 0, "projection");
    Words y(w.size() / D);
    for (size_t i = 0; i < y.size(); ++i) {
        float acc = 0;
        for (unsigned j = 0; j < D; ++j) acc += expand(w[i * D + j]) * expand(x[j]);
        y[i] = bf16(acc);
    }
    return y;
}

Words norm(Words x, const F &w, const F &bias) {
    require(x.size() == w.size() && w.size() == bias.size(), "index norm");
    float avg = 0, var = 0;
    for (auto a : x) avg += expand(a);
    avg /= x.size();
    for (auto a : x) {
        float d = expand(a) - avg;
        var += d * d;
    }
    float inv = float(1. / std::sqrt(double(var / x.size()) + double(1.e-6f)));
    for (unsigned i = 0; i < x.size(); ++i)
        x[i] = bf16((expand(x[i]) - avg) * inv * w[i] + bias[i]);
    return x;
}

struct Block {
    float scale = 0.f;
    std::array<uint8_t, SI> codes{};
    float at(unsigned j) const {
        int c = codes[j] & 127;
        float r = std::ldexp(float(c < 8 ? c : 8 + (c & 7)), std::max(1, c >> 3) - 10);
        return (codes[j] & 128 ? -r : r) * scale;
    }
};
using Pair = std::array<Block, 2>;
struct Row { Block key; Pair k, v; };
static_assert(sizeof(Row) == 660, "cache row");

Block encode_block(const uint16_t *x) {
    float peak = 0;
    for (unsigned i = 0; i < SI; ++i) peak = std::max(peak, std::abs(expand(x[i])));
    Block b{};
    b.scale = peak == 0 ? 1.f : peak / 448.f;
    require(std::isfinite(b.scale) && b.scale > 0, "cache scale");
    for (unsigned i = 0; i < SI; ++i) {
        float a = std::abs(expand(x[i])) / b.scale;
        int e = a < 0.015625f ? 1 : std::ilogb(a) + 7;
        int u = int(std::nearbyint(std::ldexp(a, 10 - e))) + (e - 1) * 8;
        b.codes[i] = std::min(u, 126) | ((x[i] >> 8) & 128);
    }
    return b;
}
void save_block(TokenTrace *tr, const std::string &label, const Block &b) {
    std::array<float, 1> s{b.scale};
    tr->save(label + ".scale", s);
    tr->save(label + ".codes", b.codes);
}
std::vector<uint32_t> select_prefix(const F &scores, unsigned limit) {
    std::vector<unsigned> ids(scores.size());
    std::iota(ids.begin(), ids.end(), 0u);
    for (float x : scores) require(std::isfinite(x), "nonfinite index score");
    std::stable_sort(ids.begin(), ids.end(), [&](unsigned i, unsigned j) {
        return scores[i] > scores[j];
    });
    ids.resize(std::min<size_t>(limit, ids.size()));
    std::sort(ids.begin(), ids.end());
    return std::vector<uint32_t>(ids.begin(), ids.end());
}

struct Route { std::vector<uint32_t> ids; std::vector<float> w; };
Route route_official(const float *logits, const float *bias) {
    std::vector<float> keys(kExperts);
    for (uint32_t e = 0; e < kExperts; e++) keys[e] = logits[e] + bias[e];
    std::vector<uint32_t> ord(kExperts);
    for (uint32_t e = 0; e < kExperts; e++) ord[e] = e;
    std::stable_sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
        if (keys[a] != keys[b]) return keys[a] > keys[b];
        return a < b;
    });
    Route r;
    for (uint32_t i = 0; i < kTopK; i++) r.ids.push_back(ord[i]);
    r.w.resize(kTopK);
    float sum = 0.f;
    for (uint32_t i = 0; i < kTopK; i++) { r.w[i] = sigmoid_decl(logits[r.ids[i]]); sum += r.w[i]; }
    for (uint32_t i = 0; i < kTopK; i++) r.w[i] = r.w[i] / sum * kRoutedScale;
    return r;
}
uint16_t act_routed(float a) {
    const float clamped = float((double)kClamp * std::tanh((double)a / (double)kClamp));
    float relu = expand(bf16(clamped));
    if (!(relu > 0.f)) relu = (relu != relu) ? relu : 0.f;
    return bf16(relu * relu);
}
uint16_t act_shared(float a) {
    const float clamped = float((double)kClamp * std::tanh((double)a / (double)kClamp));
    float relu = clamped;
    if (!(relu > 0.f)) relu = (relu != relu) ? relu : 0.f;
    return bf16(relu * relu);
}

struct Layer {
    std::map<std::string, Words> w;
    std::vector<me10::DenseRowMajor> w1, w2;
    F bias;
};
struct Model { Layer l5, l7; unsigned gh = 8; };

Layer load_layer(const Loader &l, uint32_t layer, uint32_t group, size_t want_tensors) {
    Layer L;
    std::map<std::string, Bytes> packed;
    std::string prefix = "layers." + std::to_string(layer) + ".";
    size_t seen = 0;
    std::set<uint32_t> distinct;
    for (unsigned i = 0; i < l.spans.size(); ++i) {
        auto &s = l.spans[i];
        if (s.layer != layer) continue;
        require(s.group == group, "layer group mismatch");
        std::string full(l.tensor_name(s.tensor));
        require(full.substr(0, prefix.size()) == prefix, "layer ownership");
        std::string name = full.substr(prefix.size());
        Bytes raw(s.total_bytes);
        uint64_t got = 0;
        require(l.fetch(i, raw.data(), raw.size(), &got) == ST_OK && got == raw.size(), name);
        distinct.insert(s.tensor);
        if (s.dtype == DT_U8) {
            require(s.expert < kExperts &&
                    s.rank == (s.expert < 3 ? 0u : s.expert < 6 ? 1u : 2u) &&
                    packed.emplace(name, std::move(raw)).second, "whole expert");
        } else if (s.dtype == DT_F32) {
            require(name == "router_biases" && raw.size() == 4 * kExperts, "router bias");
            L.bias.resize(kExperts);
            if (s.rank) require(!std::memcmp(L.bias.data(), raw.data(), raw.size()), "bias replica");
            else std::memcpy(L.bias.data(), raw.data(), raw.size());
        } else {
            require(s.dtype == DT_BF16 && (s.ndim == 1 || s.ndim == 2), name);
            unsigned cols = s.ndim == 2 ? s.shape[1] : 1;
            unsigned part = s.ndim == 2 ? s.lshape[1] : 1;
            auto &dst = L.w[name];
            size_t need = size_t(s.shape[0]) * cols;
            if (dst.empty()) dst.assign(need, 0);
            require(dst.size() == need, name);
            require(raw.size() == 2 * size_t(part) * s.lshape[0] &&
                    s.start[0] + s.lshape[0] <= s.shape[0] &&
                    (s.ndim == 1 || s.start[1] + part <= cols), name);
            for (unsigned j = 0; j < s.lshape[0]; ++j) {
                auto out = dst.data() + size_t(s.start[0] + j) * cols + s.start[1];
                auto src = raw.data() + 2 * size_t(j) * part;
                if (s.rank && (s.flags & SP_REPLICATED))
                    require(!std::memcmp(src, out, 2 * part), "BF16 replica");
                else std::memcpy(out, src, 2 * part);
            }
        }
        ++seen;
    }
    require(L.bias.size() == kExperts && packed.size() == 4 * kExperts, "missing MoE");
    require(distinct.size() == want_tensors, "layer tensor count");
    for (unsigned e = 0; e < kExperts; ++e) {
        auto matrix = [&](std::string op) {
            auto key = "experts." + std::to_string(e) + "." + op + ".weight";
            auto &data = packed.at(key), &sc = packed.at(key + "_scale");
            require(data.size() == D * D / 2 && sc.size() == D * D / 32, "MX shape");
            require(std::find(sc.begin(), sc.end(), 255) == sc.end(), "E8M0 255");
            return me10::DenseRowMajor(D, D, std::move(data), std::move(sc));
        };
        L.w1.emplace_back(matrix("w1"));
        L.w2.emplace_back(matrix("w2"));
    }
    (void)seen;
    return L;
}

Words rms(const Words &x, const Words &g) {
    require(x.size() == D && g.size() == D, "rms size");
    float ss = 0;
    for (auto a : x) ss += expand(a) * expand(a);
    float inv = float(1. / std::sqrt(double(ss / D) + double(1.e-5f)));
    Words y(D);
    for (unsigned j = 0; j < D; ++j) y[j] = bf16(expand(x[j]) * inv * expand(g[j]));
    return y;
}

Words read_norm(const Layer &L, const Words &x, const std::string &site) {
    std::string rn, nn;
    if (site == "shortcut") { rn = "shortcut_moe_reader.read_logit"; nn = "shortcut_moe_pre_norm.weight"; }
    else if (site == "attention") { rn = "attention_connection.reader.read_logit"; nn = "attention_norm.weight"; }
    else { require(site == "ffn", "site"); rn = "ffn_connection.reader.read_logit"; nn = "ffn_norm.weight"; }
    auto &r = L.w.at(rn);
    require(r.size() == R && x.size() == R * D, "read size");
    F mix(D, 0.f);
    for (unsigned s = 0; s < R; ++s) {
        float g = expand(bf16(sigmoid_decl(expand(r[s]))));
        for (unsigned j = 0; j < D; ++j) mix[j] += g * expand(x[s * D + j]);
    }
    return rms(rounded(mix), L.w.at(nn));
}

Words write_eager(const Layer &L, const Words &x, const Words &u, const std::string &site) {
    auto name = site + "_connection.writer.";
    auto &w = L.w.at(name + "write_logit"), &r = L.w.at(name + "discount.retention_logit");
    require(w.size() == R && r.size() == R && x.size() == R * D && u.size() == D, "write size");
    Words out = x;
    for (unsigned s = 0; s < R; ++s) {
        float keep = expand(bf16(1.f - .1f * sigmoid_decl(-expand(r[s]))));
        float gate = expand(bf16(2.f * sigmoid_decl(expand(w[s]))));
        for (unsigned j = 0; j < D; ++j) {
            auto &v = out[s * D + j];
            v = bf16(expand(bf16(expand(v) * keep)) + gate * expand(u[j]));
        }
    }
    return out;
}

Words write_fused_two(const Layer &L, const Words &x, const Words &primary,
                      const Words &extra, const std::string &site) {
    auto name = site + "_connection.writer.";
    auto &wl = L.w.at(name + "write_logit"), &rl = L.w.at(name + "discount.retention_logit");
    require(wl.size() == R && rl.size() == R && x.size() == R * D &&
            primary.size() == D && extra.size() == D, "fused write size");
    Words out(x.size());
    for (unsigned s = 0; s < R; ++s) {
        const float write = 2.0f * sigmoid_host_f32(expand(wl[s]));
        const float retention = std::fma(sigmoid_host_f32(-expand(rl[s])), -kMaxForget, 1.0f);
        for (unsigned j = 0; j < D; ++j) {
            float upd = expand(primary[j]);
            upd = upd + expand(extra[j]);
            const float xv = expand(x[s * D + j]);
            const float y = std::fma(upd, write, xv * retention);
            out[s * D + j] = bf16(y);
        }
    }
    return out;
}

Words write_fused_one(const Layer &L, const Words &x, const Words &u, const std::string &site) {
    auto name = site + "_connection.writer.";
    auto &wl = L.w.at(name + "write_logit"), &rl = L.w.at(name + "discount.retention_logit");
    require(wl.size() == R && rl.size() == R && x.size() == R * D && u.size() == D, "fused1 size");
    Words out(x.size());
    for (unsigned s = 0; s < R; ++s) {
        const float write = 2.0f * sigmoid_host_f32(expand(wl[s]));
        const float retention = std::fma(sigmoid_host_f32(-expand(rl[s])), -kMaxForget, 1.0f);
        for (unsigned j = 0; j < D; ++j) {
            const float xv = expand(x[s * D + j]);
            out[s * D + j] = bf16(std::fma(expand(u[j]), write, xv * retention));
        }
    }
    return out;
}

Words reduce(const Words &w, const Words &x, unsigned units) {
    require(w.size() == D * x.size() && x.size() % units == 0, "reduce shape");
    F y(D, 0.f);
    unsigned start = 0;
    for (unsigned rank = 0; rank < RANKS; ++rank) {
        unsigned end = start + (units / RANKS + (rank < units % RANKS)) * (x.size() / units);
        for (unsigned i = 0; i < D; ++i) {
            float p = 0;
            for (unsigned j = start; j < end; ++j) p += expand(w[i * x.size() + j]) * expand(x[j]);
            y[i] += p;
        }
        start = end;
    }
    return rounded(y);
}

F mx_product(const me10::DenseRowMajor &w, const Words &x, TokenTrace *tr, const std::string &label) {
    require(x.size() == D, "MX input");
    me10::Mid a;
    a.rows = 1;
    a.K = D;
    me10::quant_mxfp8(x, 1, D, 0, &a.a, &a.sc);
    std::string err;
    F y;
    require(me10::validate_mid(a, &err) && me10::w2_read(w, a, {}, &y, nullptr, &err), err);
    if (tr) {
        tr->save(label + ".sc", a.sc);
        tr->save(label + ".a", a.a);
        tr->save(label + ".y", y);
    }
    return y;
}

struct Flags {
    int write_mode = 0;
    bool swap_reads = false;
    bool swap_moe_inputs = false;
    bool late_shortcut6 = false;
    int gdp_var = 0;   // bit0 no_narrow_conv, bit1 slot_reverse, bit2 clamp_inverse
    bool attn_fused7 = false;
    bool ffn_fused7 = false;
    bool dist_arm = false;
    bool head_swap = false;
    std::array<unsigned, RANKS> fold_order = {0, 1, 2};
};

inline gdp_fixture::Step candidate_v(const gdp_fixture::Params &p,
                                     const gdp_fixture::Projected &in,
                                     const gdp_fixture::State &prev,
                                     std::uint32_t pos, int var) {
    using gdp_fixture::K; using gdp_fixture::V; using gdp_fixture::slots;
    if (pos != prev.next || pos >= 1048576) throw std::invalid_argument("position");
    gdp_fixture::Step result{};
    result.state.next = pos + 1;
    result.state.past = {prev.past[1], prev.past[2], in.x};
    std::array<float, gdp_fixture::C> conv;
    for (unsigned c = 0; c < gdp_fixture::C; ++c) {
        float u = 0;
        for (int t = 0; t < 3; ++t)
            u += gdp_fixture::expand(prev.past[t][c]) * gdp_fixture::expand(p.taps[c][t]);
        u += gdp_fixture::expand(in.x[c]) * gdp_fixture::expand(p.taps[c][3]);
        float yy = gdp_fixture::checked(u) * gdp_fixture::sigmoid(u);
        conv[c] = (var & 1) ? yy : gdp_fixture::expand(gdp_fixture::narrow(yy));
    }
    gdp_fixture::normalize(conv.data());
    const float scale = float(1.0 / std::sqrt(double(K)));
    for (int i = 0; i < K; ++i) conv[i] *= scale;
    float a;
    if (var & 4) {
        const float loga = gdp_fixture::expand(p.log_a);
        const float e_neg = float(std::exp(-double(loga)));
        const float prod = float(20.0f * e_neg);
        const float bound = float(std::expm1(double(prod)));
        const float logb = float(std::log(std::max(bound, std::numeric_limits<float>::min())));
        const float upper = float(logb - gdp_fixture::expand(p.bias));
        a = gdp_fixture::checked(gdp_fixture::expand(gdp_fixture::narrow(std::min(gdp_fixture::expand(in.a), upper))) + gdp_fixture::expand(p.bias));
    } else {
        a = gdp_fixture::checked(gdp_fixture::expand(in.a) + gdp_fixture::expand(p.bias));
    }
    const float dt = float(std::max(0.f, a) + std::log1p(std::exp(-std::abs(double(a)))));
    const float g = gdp_fixture::checked(-gdp_fixture::checked(float(std::exp(double(gdp_fixture::expand(p.log_a))))) * dt);
    const float decay = float(std::exp(std::max(-20., double(g))));
    auto &m = result.state.memory;
    for (int i = 0; i < K; ++i)
        for (int j = 0; j < V; ++j) m[i][j] = gdp_fixture::checked(prev.memory[i][j]) * decay;
    for (int si = 0; si < slots; ++si) {
        const int ss = (var & 2) ? (slots - 1 - si) : si;
        auto *k = conv.data() + (ss + 1) * K;
        const auto *v = conv.data() + (slots + 1) * K + ss * V;
        gdp_fixture::normalize(k);
        const float beta = gdp_fixture::sigmoid(gdp_fixture::expand(in.b[ss]));
        std::array<float, V> delta{};
        for (int i = 0; i < K; ++i)
            for (int j = 0; j < V; ++j) delta[j] += k[i] * m[i][j];
        for (int j = 0; j < V; ++j) delta[j] = beta * (v[j] - delta[j]);
        for (int i = 0; i < K; ++i)
            for (int j = 0; j < V; ++j) m[i][j] = gdp_fixture::checked(m[i][j] + k[i] * delta[j]);
    }
    std::array<float, V> y{};
    for (int i = 0; i < K; ++i)
        for (int j = 0; j < V; ++j) y[j] += conv[i] * m[i][j];
    float sum = 0;
    for (int j = 0; j < V; ++j) {
        const float z = gdp_fixture::expand(in.z[j]);
        y[j] = gdp_fixture::expand(gdp_fixture::narrow(y[j])) * (z * gdp_fixture::sigmoid(z));
        sum += y[j] * y[j];
    }
    const float gain = float(1.0 / std::sqrt(gdp_fixture::checked(sum) / V + 1e-5));
    for (int j = 0; j < V; ++j)
        result.output[j] = gdp_fixture::narrow(y[j] * gain * gdp_fixture::expand(p.weight[j]));
    return result;
}

Words moe_step(const Layer &L, const Words &shortcut, const Words &ffn_in,
               const Words &post_attn, const Flags &fl, TokenTrace *tr) {
    F logits(kExperts, 0.f);
    auto &gate = L.w.at("gate.weight");
    for (unsigned i = 0; i < kExperts; ++i)
        for (unsigned j = 0; j < D; ++j) logits[i] += expand(gate[i * D + j]) * expand(shortcut[j]);
    tr->save("logits", logits);
    auto down = project(L.w.at("routed_expert_down_proj.weight"), shortcut);
    tr->save("down", down);
    auto route = route_official(logits.data(), L.bias.data());
    tr->save("route_ids", route.ids);
    tr->save("route_w", route.w);
    F sum(D, 0.f);
    for (unsigned e = 0; e < kExperts; ++e) {
        auto pos = std::find(route.ids.begin(), route.ids.end(), e);
        if (pos == route.ids.end()) continue;
        auto y = mx_product(L.w1[e], down, tr, "expert" + std::to_string(e) + ".w1");
        Words mid;
        for (float a : y) mid.push_back(act_routed(a));
        tr->save("expert" + std::to_string(e) + ".mid", mid);
        auto out = rounded(mx_product(L.w2[e], mid, tr, "expert" + std::to_string(e) + ".w2"));
        tr->save("expert" + std::to_string(e) + ".out", out);
        float weight = route.w[size_t(pos - route.ids.begin())];
        for (unsigned i = 0; i < D; ++i) sum[i] += weight * expand(out[i]);
    }
    tr->save("sum", sum);
    auto normed = rms(rounded(sum), L.w.at("routed_expert_norm.weight"));
    tr->save("latent_norm", normed);
    auto up = project(L.w.at("routed_expert_up_proj.weight"), normed);
    tr->save("up", up);
    auto pre = project(L.w.at("shared_experts.w1.weight"), ffn_in);
    tr->save("shared_pre", pre);
    Words mid_sh;
    for (uint16_t a : pre) mid_sh.push_back(act_shared(expand(a)));
    tr->save("shared_mid", mid_sh);
    auto shared = reduce(L.w.at("shared_experts.w2.weight"), mid_sh, D);
    tr->save("shared", shared);
    Words update(D);
    for (unsigned j = 0; j < D; ++j) update[j] = bf16(expand(up[j]) + expand(shared[j]));
    tr->save("update", update);
    Words post;
    if (fl.write_mode == 0) post = write_eager(L, post_attn, update, "ffn");
    else if (fl.write_mode == 1) post = write_fused_two(L, post_attn, up, shared, "ffn");
    else post = write_fused_two(L, post_attn, shared, up, "ffn");
    tr->save("post", post);
    return post;
}

Words run_l5_token(const Layer &l5, const Words &x, std::vector<Row> &rows,
                   const Flags &fl, TokenTrace *tr) {
    require(x.size() == R * D, "l5 input size");
    auto input = read_norm(l5, x, "attention");
    tr->save("input", input);
    auto q = project(l5.w.at("attention.wq.weight"), input);
    auto k = project(l5.w.at("attention.wk.weight"), input);
    auto v = project(l5.w.at("attention.wv.weight"), input);
    auto norm_q = norm(input, values(l5.w.at("attention.indexer.q_input_norm.weight")),
                       values(l5.w.at("attention.indexer.q_input_norm.bias")));
    auto iq = project(l5.w.at("attention.indexer.wq_b.weight"), norm_q);
    auto ik = norm(project(l5.w.at("attention.indexer.wk.weight"), input),
                   values(l5.w.at("attention.indexer.k_norm.weight")),
                   values(l5.w.at("attention.indexer.k_norm.bias")));
    auto weights = project(l5.w.at("attention.indexer.weights_proj.weight"), input);
    tr->save("q", q);
    tr->save("k", k);
    tr->save("v", v);
    tr->save("iq", iq);
    tr->save("ik", ik);
    tr->save("weights", weights);
    require(q.size() == SH * SV && k.size() == SV && v.size() == SV &&
            iq.size() == SN * SI && ik.size() == SI && weights.size() == SN, "MQA shape");
    Row row{};
    row.key = encode_block(ik.data());
    save_block(tr, "key", row.key);
    for (unsigned i = 0; i < 2; ++i) {
        row.k[i] = encode_block(k.data() + i * SI);
        save_block(tr, "k" + std::to_string(i), row.k[i]);
    }
    for (unsigned i = 0; i < 2; ++i) {
        row.v[i] = encode_block(v.data() + i * SI);
        save_block(tr, "v" + std::to_string(i), row.v[i]);
    }
    rows.push_back(std::move(row));
    F scores(rows.size(), 0.f);
    for (unsigned h = 0; h < SN; ++h) {
        auto query = encode_block(iq.data() + h * SI);
        for (unsigned r = 0; r < rows.size(); ++r) {
            float dot = 0;
            for (unsigned j = 0; j < SI; ++j) dot += query.at(j) * rows[r].key.at(j);
            scores[r] += std::max(0.f, dot) * expand(weights[h]) * (1.f / 32);
        }
    }
    auto ids = select_prefix(scores, 2048);
    tr->save("scores", scores);
    tr->save("ids", ids);
    Words heads;
    for (unsigned h = 0; h < SH; ++h) {
        F logits;
        for (auto r : ids) {
            float dot = 0;
            for (unsigned j = 0; j < SV; ++j)
                dot += expand(q[h * SV + j]) * rows[r].k[j / SI].at(j % SI);
            logits.push_back(dot * (1.f / 16));
        }
        float peak = *std::max_element(logits.begin(), logits.end()), ssum = 0;
        for (float &z : logits) {
            z = float(std::exp(double(z - peak)));
            ssum += z;
        }
        for (unsigned j = 0; j < SV; ++j) {
            float val = 0;
            for (unsigned b = 0; b < ids.size(); ++b)
                val += (logits[b] / ssum) * rows[ids[b]].v[j / SI].at(j % SI);
            heads.push_back(bf16(val));
        }
    }
    tr->save("heads", heads);
    auto wo = reduce(l5.w.at("attention.wo.weight"), heads, SH);
    auto post_attn = write_eager(l5, x, wo, "attention");
    auto ffn_in = read_norm(l5, post_attn, "ffn");
    auto shortcut = read_norm(l5, x, "shortcut");
    tr->save("wo", wo);
    tr->save("post_attn", post_attn);
    tr->save("ffn_in", ffn_in);
    tr->save("shortcut", shortcut);
    return moe_step(l5, shortcut, ffn_in, post_attn, fl, tr);
}

struct GdpParams { unsigned gh = 8; std::array<gdp_fixture::Params, GH_MAX> p; };

GdpParams make_gdp_params(const Layer &l7, unsigned gh, bool taps_reverse) {
    GdpParams gp{};
    gp.gh = gh;
    auto &qconv = l7.w.at("attention.q_conv1d.weight");
    auto &kconv = l7.w.at("attention.k_conv1d.weight");
    auto &vconv = l7.w.at("attention.v_conv1d.weight");
    auto &onorm = l7.w.at("attention.o_norm.weight");
    auto &alog = l7.w.at("attention.decay.A_log");
    auto &dtb = l7.w.at("attention.decay.dt_bias");
    require(qconv.size() == gh * GQK * GC && kconv.size() == gh * GSL * GQK * GC &&
            vconv.size() == gh * GSL * GV * GC && onorm.size() == gh * GV &&
            alog.size() == gh && dtb.size() == gh, "gdp param shapes");
    auto tap = [&](const Words &w, size_t row, size_t k) {
        return w[row * GC + (taps_reverse ? (GC - 1 - k) : k)];
    };
    for (unsigned h = 0; h < gh; ++h) {
        auto &p = gp.p[h];
        for (unsigned i = 0; i < GQK; ++i)
            for (unsigned k = 0; k < GC; ++k) p.taps[i][k] = tap(qconv, size_t(h) * GQK + i, k);
        for (unsigned s = 0; s < GSL; ++s)
            for (unsigned i = 0; i < GQK; ++i)
                for (unsigned k = 0; k < GC; ++k)
                    p.taps[GQK + s * GQK + i][k] =
                        tap(kconv, (size_t(h) * GSL + s) * GQK + i, k);
        for (unsigned s = 0; s < GSL; ++s)
            for (unsigned j = 0; j < GV; ++j)
                for (unsigned k = 0; k < GC; ++k)
                    p.taps[GQK + GSL * GQK + s * GV + j][k] =
                        tap(vconv, (size_t(h) * GSL + s) * GV + j, k);
        for (unsigned j = 0; j < GV; ++j) p.weight[j] = onorm[h * GV + j];
        p.log_a = alog[h];
        p.bias = dtb[h];
    }
    return gp;
}

struct HeadRec {
    gdp_fixture::Projected pr{};
    gdp_fixture::Values out{};
};

static unsigned head_start(unsigned gh, unsigned r) {
    unsigned base = gh / RANKS, rem = gh % RANKS, cur = 0;
    for (unsigned i = 0; i < r; ++i) cur += base + (i < rem ? 1u : 0u);
    return cur;
}
static unsigned head_count(unsigned gh, unsigned r) {
    return gh / RANKS + (r < gh % RANKS ? 1u : 0u);
}

Words run_l6_token(const Layer &l7, const GdpParams &gp, const Words &post5,
                   std::array<gdp_fixture::State, GH_MAX> &states, unsigned pos,
                   const Flags &fl, TokenTrace *tr) {
    const unsigned gh = gp.gh;
    require(post5.size() == R * D, "l6 input size");
    Words normed, shortcut;
    if (!fl.swap_reads) normed = read_norm(l7, post5, "attention");
    else normed = read_norm(l7, post5, "shortcut");
    auto q = project(l7.w.at("attention.wq.weight"), normed);
    auto k = project(l7.w.at("attention.wk.weight"), normed);
    auto v = project(l7.w.at("attention.wv.weight"), normed);
    auto gate = project(l7.w.at("attention.wo_gate.weight"), normed);
    auto beta = project(l7.w.at("attention.w_beta.weight"), normed);
    auto decay = project(l7.w.at("attention.w_decay.weight"), normed);
    require(q.size() == gh * GQK && k.size() == gh * GSL * GQK &&
            v.size() == gh * GSL * GV && gate.size() == gh * GV &&
            beta.size() == gh * GSL && decay.size() == gh, "gdp projection shapes");
    std::vector<HeadRec> recs(gh);
    Words heads(gh * GV);
    Words wo;
    if (!fl.dist_arm) {
        for (unsigned h = 0; h < gh; ++h) {
            auto &pr = recs[h].pr;
            for (unsigned i = 0; i < GQK; ++i) pr.x[i] = q[h * GQK + i];
            for (unsigned s = 0; s < GSL; ++s)
                for (unsigned i = 0; i < GQK; ++i)
                    pr.x[GQK + s * GQK + i] = k[(h * GSL + s) * GQK + i];
            for (unsigned s = 0; s < GSL; ++s)
                for (unsigned j = 0; j < GV; ++j)
                    pr.x[GQK + GSL * GQK + s * GV + j] = v[(h * GSL + s) * GV + j];
            for (unsigned j = 0; j < GV; ++j) pr.z[j] = gate[h * GV + j];
            for (unsigned s = 0; s < GSL; ++s) pr.b[s] = beta[h * GSL + s];
            pr.a = decay[h];
            auto step = fl.gdp_var ? candidate_v(gp.p[h], pr, states[h], pos, fl.gdp_var)
                                   : gdp_fixture::candidate(gp.p[h], pr, states[h], pos);
            states[h] = step.state;
            recs[h].out = step.output;
            for (unsigned j = 0; j < GV; ++j) heads[h * GV + j] = step.output[j];
        }
        wo = reduce(l7.w.at("attention.wo.weight"), heads, gh);
    } else {
        auto &wq = l7.w.at("attention.wq.weight");
        auto &wk = l7.w.at("attention.wk.weight");
        auto &wv = l7.w.at("attention.wv.weight");
        auto &wog = l7.w.at("attention.wo_gate.weight");
        auto &wb = l7.w.at("attention.w_beta.weight");
        auto &wd = l7.w.at("attention.w_decay.weight");
        auto &wwo = l7.w.at("attention.wo.weight");
        std::array<F, RANKS> part;
        for (auto &x : part) x.assign(D, 0.f);
        for (unsigned r = 0; r < RANKS; ++r) {
            const unsigned h0 = head_start(gh, r), nh = head_count(gh, r);
            auto prj_local = [&](const Words &w, unsigned rows, const Words &ref, unsigned roff) {
                Words wl = slice(w, size_t(roff) * D, size_t(rows) * D);
                Words yy = project(wl, normed);
                Words rl = slice(ref, size_t(roff), rows);
                require(yy == rl, "rank projection mismatch");
                return yy;
            };
            auto qr = prj_local(wq, nh * GQK, q, h0 * GQK);
            auto kr = prj_local(wk, nh * GSL * GQK, k, h0 * GSL * GQK);
            auto vr = prj_local(wv, nh * GSL * GV, v, h0 * GSL * GV);
            auto gr = prj_local(wog, nh * GV, gate, h0 * GV);
            auto br = prj_local(wb, nh * GSL, beta, h0 * GSL);
            auto dr = prj_local(wd, nh, decay, h0);
            for (unsigned hh = 0; hh < nh; ++hh) {
                unsigned h = h0 + hh;
                auto &pr = recs[h].pr;
                for (unsigned i = 0; i < GQK; ++i) pr.x[i] = qr[hh * GQK + i];
                for (unsigned s = 0; s < GSL; ++s)
                    for (unsigned i = 0; i < GQK; ++i)
                        pr.x[GQK + s * GQK + i] = kr[(hh * GSL + s) * GQK + i];
                for (unsigned s = 0; s < GSL; ++s)
                    for (unsigned j = 0; j < GV; ++j)
                        pr.x[GQK + GSL * GQK + s * GV + j] = vr[(hh * GSL + s) * GV + j];
                for (unsigned j = 0; j < GV; ++j) pr.z[j] = gr[hh * GV + j];
                for (unsigned s = 0; s < GSL; ++s) pr.b[s] = br[hh * GSL + s];
                pr.a = dr[hh];
                auto step = gdp_fixture::candidate(gp.p[h], pr, states[h], pos);
                states[h] = step.state;
                recs[h].out = step.output;
                for (unsigned j = 0; j < GV; ++j) heads[h * GV + j] = step.output[j];
            }
            for (unsigned i = 0; i < D; ++i) {
                float accp = 0.f;
                for (unsigned hh = 0; hh < nh; ++hh) {
                    unsigned h = h0 + hh;
                    for (unsigned j = 0; j < GV; ++j)
                        accp += expand(wwo[i * gh * GV + h * GV + j]) *
                                expand(heads[h * GV + j]);
                }
                part[r][i] = accp;
            }
        }
        if (fl.head_swap) {
            unsigned a0 = head_start(gh, 1), b0 = head_start(gh, 2);
            unsigned na = head_count(gh, 1), nb = head_count(gh, 2);
            require(na == nb, "head swap equal");
            for (unsigned k = 0; k < na; ++k) {
                std::swap(recs[a0 + k], recs[b0 + k]);
                for (unsigned j = 0; j < GV; ++j)
                    std::swap(heads[(a0 + k) * GV + j], heads[(b0 + k) * GV + j]);
            }
        }
        F y(D, 0.f);
        for (unsigned idx = 0; idx < RANKS; ++idx) {
            unsigned r = fl.fold_order[idx];
            for (unsigned i = 0; i < D; ++i) y[i] += part[r][i];
        }
        wo = rounded(y);
    }
    auto post_attn = fl.attn_fused7 ? write_fused_one(l7, post5, wo, "attention")
                                    : write_eager(l7, post5, wo, "attention");
    auto ffn_in = read_norm(l7, post_attn, "ffn");
    if (fl.late_shortcut6) shortcut = read_norm(l7, post_attn, "shortcut");
    else if (fl.swap_reads) shortcut = read_norm(l7, post5, "attention");
    else shortcut = read_norm(l7, post5, "shortcut");
    tr->save("normed", normed);
    tr->save("shortcut", shortcut);
    for (unsigned h = 0; h < gh; ++h) {
        std::string lab = "h" + std::to_string(h);
        tr->save(lab + ".x", recs[h].pr.x);
        tr->save(lab + ".z", recs[h].pr.z);
        tr->save(lab + ".b", recs[h].pr.b);
        std::array<uint16_t, 1> aw{recs[h].pr.a};
        tr->save(lab + ".a", aw);
        tr->save(lab + ".out", recs[h].out);
    }
    tr->save("wo", wo);
    tr->save("post_attn", post_attn);
    tr->save("ffn_in", ffn_in);
    Flags mf;
    if (fl.ffn_fused7) mf.write_mode = 1;
    if (fl.swap_moe_inputs) return moe_step(l7, ffn_in, shortcut, post_attn, mf, tr);
    return moe_step(l7, shortcut, ffn_in, post_attn, mf, tr);
}

struct CacheId {
    const Model *model = nullptr;
    unsigned mode = 0, limit = 2048, stream = 1;
    unsigned s1_layer = 5, s1_group = 5;
    unsigned s2_layer = 7, s2_group = 6;
    unsigned format = 1;
};
bool operator==(const CacheId &a, const CacheId &b) {
    return a.model == b.model && a.mode == b.mode && a.limit == b.limit &&
           a.stream == b.stream && a.s1_layer == b.s1_layer && a.s1_group == b.s1_group &&
           a.s2_layer == b.s2_layer && a.s2_group == b.s2_group && a.format == b.format;
}

struct State {
    CacheId id;
    Words input_history;
    Words post5_history;
    std::vector<Row> rows;
    std::array<gdp_fixture::State, GH_MAX> gdp;
    unsigned tokens = 0;
};

struct RunResult {
    std::vector<TokenTrace> t5, t6;
    Words post5, post6;
    std::array<gdp_fixture::State, GH_MAX> gdp;
};

State fresh_state(const CacheId &id) {
    State st{};
    st.id = id;
    for (auto &g : st.gdp) g = gdp_fixture::State{};
    return st;
}

void append_chunk(State &st, const CacheId &cid, const GdpParams &gp,
                  const Words &prefix_input, const Words &chunk_input, const Flags &fl,
                  unsigned token_start, std::vector<TokenTrace> *out5,
                  std::vector<TokenTrace> *out6, Words *out_post5, Words *out_post6) {
    require(cid == st.id, "resume mismatch");
    size_t ntok = st.tokens;
    require(st.rows.size() == ntok && st.input_history.size() == ntok * R * D &&
            st.post5_history.size() == ntok * R * D, "resume mismatch");
    require(cid.model != nullptr, "model");
    const unsigned gh = cid.model->gh;
    for (unsigned h = 0; h < gh; ++h) require(st.gdp[h].next == ntok, "resume mismatch");
    require(prefix_input.size() == ntok * R * D && st.input_history == prefix_input,
            "resume mismatch");
    require(token_start == ntok, "resume mismatch");
    require(!chunk_input.empty() && chunk_input.size() % (R * D) == 0 &&
            ntok + chunk_input.size() / (R * D) <= T, "chunk bounds");
    unsigned n = unsigned(chunk_input.size() / (R * D));
    std::vector<Words> post5rows(n);
    for (unsigned i = 0; i < n; ++i) {
        Words xtoken = slice(chunk_input, size_t(i) * R * D, R * D);
        TokenTrace tr;
        Words post5 = run_l5_token(cid.model->l5, xtoken, st.rows, fl, &tr);
        post5rows[i] = post5;
        st.input_history.insert(st.input_history.end(), xtoken.begin(), xtoken.end());
        (*out5)[token_start + i] = std::move(tr);
        std::copy(post5.begin(), post5.end(),
                  out_post5->begin() + size_t(token_start + i) * R * D);
    }
    for (unsigned i = 0; i < n; ++i) {
        TokenTrace tr;
        unsigned pos = token_start + i;
        Words post6 = run_l6_token(cid.model->l7, gp, post5rows[i], st.gdp, pos, fl, &tr);
        st.post5_history.insert(st.post5_history.end(), post5rows[i].begin(), post5rows[i].end());
        (*out6)[token_start + i] = std::move(tr);
        std::copy(post6.begin(), post6.end(),
                  out_post6->begin() + size_t(token_start + i) * R * D);
    }
    st.tokens += n;
}

RunResult run_mask(const Model &model, const GdpParams &gp, const Words &input,
                   unsigned mask, const Flags &fl) {
    require(input.size() == T * R * D, "input geometry");
    CacheId id;
    id.model = &model;
    State st = fresh_state(id);
    RunResult res;
    res.t5.resize(T);
    res.t6.resize(T);
    res.post5.assign(T * R * D, 0);
    res.post6.assign(T * R * D, 0);
    unsigned begin = 0;
    for (unsigned t = 1; t <= T; ++t) {
        if (t < T && !(mask & (1u << (t - 1)))) continue;
        Words prefix(input.begin(), input.begin() + long(size_t(begin) * R * D));
        Words chunk(input.begin() + long(size_t(begin) * R * D),
                    input.begin() + long(size_t(t) * R * D));
        append_chunk(st, id, gp, prefix, chunk, fl, begin, &res.t5, &res.t6,
                     &res.post5, &res.post6);
        begin = t;
    }
    res.gdp = st.gdp;
    return res;
}

bool same_trace(const TokenTrace &a, const TokenTrace &b) { return a.b == b.b; }
bool same_run(const RunResult &a, const RunResult &b) {
    for (unsigned t = 0; t < T; ++t) {
        if (!same_trace(a.t5[t], b.t5[t]) || !same_trace(a.t6[t], b.t6[t])) return false;
    }
    if (a.post5 != b.post5 || a.post6 != b.post6) return false;
    return !std::memcmp(a.gdp.data(), b.gdp.data(), sizeof(a.gdp));
}

struct Diff {
    bool any = false;
    int token = -1, stage = 0;
    std::string label;
    size_t elem = 0, elem_size = 0;
    uint64_t a = 0, b = 0;
};

uint64_t read_le(const uint8_t *p, size_t n) {
    uint64_t v = 0;
    for (size_t i = 0; i < n; ++i) v |= uint64_t(p[i]) << (8 * i);
    return v;
}

Diff first_diff(const RunResult &a, const RunResult &b) {
    Diff d;
    for (unsigned t = 0; t < T; ++t) {
        for (int stage = 0; stage < 2; ++stage) {
            const TokenTrace &ta = stage == 0 ? a.t5[t] : a.t6[t];
            const TokenTrace &tb = stage == 0 ? b.t5[t] : b.t6[t];
            size_t n = std::min(ta.b.size(), tb.b.size());
            size_t off = 0;
            while (off < n && ta.b[off] == tb.b[off]) ++off;
            if (off == n && ta.b.size() == tb.b.size()) continue;
            d.any = true;
            d.token = int(t);
            d.stage = stage == 0 ? 5 : 7;
            for (auto &r : ta.recs) {
                if (off >= r.off && off < r.off + r.len) {
                    d.label = r.label;
                    d.elem_size = r.elem;
                    d.elem = (off - r.off) / r.elem;
                    size_t at = r.off + d.elem * r.elem;
                    d.a = read_le(ta.b.data() + at, r.elem);
                    d.b = read_le(tb.b.data() + at, r.elem);
                    return d;
                }
            }
            d.label = "?";
            return d;
        }
    }
    return d;
}

void print_diff(const std::string &name, const Diff &d) {
    require(d.any, name + " produced no difference");
    std::ostringstream o;
    o << name << " first_diff token=" << d.token << " stage=" << d.stage
      << " label=" << d.label << " elem=" << d.elem << " a=0x" << std::hex
      << std::setfill('0') << std::setw(int(2 * d.elem_size)) << d.a << " b=0x"
      << std::setw(int(2 * d.elem_size)) << d.b;
    std::cout << o.str() << "\n";
}

std::string hex_bits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    std::ostringstream o;
    o << "0x" << std::hex << std::setfill('0') << std::setw(8) << u;
    return o.str();
}
std::string hex_word(uint16_t w) {
    std::ostringstream o;
    o << "0x" << std::hex << std::setfill('0') << std::setw(4) << w;
    return o.str();
}

size_t count_layer(const Loader &l, unsigned layer) {
    std::set<uint32_t> ids;
    for (auto &s : l.spans) if (s.layer == layer) ids.insert(s.tensor);
    return ids.size();
}

uint32_t get_group(const Loader &l, size_t idx) {
    if (idx >= l.groups.size()) throw std::runtime_error("group index out of range");
    return l.groups[idx];
}

void write_words(const std::string &path, const Words &w) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(w.data()), std::streamsize(w.size() * 2));
    out.close();
    require(bool(out), "write " + path);
}

uint16_t conv0_word(const gdp_fixture::Params &p, const gdp_fixture::Projected &in,
                    const gdp_fixture::State &prev) {
    float u = 0;
    for (int t = 0; t < 3; ++t) u += gdp_fixture::expand(prev.past[t][0]) * gdp_fixture::expand(p.taps[0][t]);
    u += gdp_fixture::expand(in.x[0]) * gdp_fixture::expand(p.taps[0][3]);
    float sg = float(1.0 / (1.0 + std::exp(-(double)u)));
    return bf16(u * sg);
}


struct HeaderAudit {
    uint64_t names = 0, header_bytes = 0;
};

void verify_headers(const std::string &cycle) {
    Loader l;
    require(l.load_spec_file(cycle + "/public/params.json") == ST_OK &&
            l.build_expected() == ST_OK, l.err);
    for (unsigned s = 1; s <= 13; ++s) {
        std::string path = cycle + "/public/flash/consolidated-";
        char buf[32];
        std::snprintf(buf, sizeof buf, "%05u-header.bin", s);
        path += buf;
        require(l.add_shard(path) == ST_OK, l.err);
    }
    require(l.parse_all() == ST_OK && l.bind_all() == ST_OK &&
            l.verify_completeness() == ST_OK && l.shard_ranks(3) == ST_OK &&
            l.verify_spans() == ST_OK, l.err);
    auto pattern = l.spec.pattern;
    std::vector<uint32_t> leaders;
    std::map<std::string, unsigned> kinds;
    for (size_t i = 0; i < pattern.size();) {
        char c = pattern[i];
        unsigned m = 1;
        if (c == 'M' || c == '*') {
            if (i + 1 < pattern.size() && pattern[i + 1] == 'E') m = 2;
            leaders.push_back(unsigned(i));
            kinds[std::string(1, c) + (m == 2 ? "E" : "")]++;
            i += m;
        } else if (c == '-') {
            leaders.push_back(unsigned(i));
            kinds["-"]++;
            i++;
        } else {
            throw std::runtime_error("standalone E in full pattern");
        }
    }
    require(l.groups == leaders && leaders.size() == 56, "full group leaders");
    require(kinds["M"] == 16 && kinds["*E"] == 12 &&
            kinds["ME"] == 24 && kinds["-"] == 4, "full kind counts");
    std::set<uint32_t> layers_seen;
    std::map<uint32_t, std::set<std::string>> layer_ops;
    unsigned seen_names = 0;
    for (unsigned i = 0; i < l.tensors.size(); ++i) {
        if (!l.tensors[i].seen) continue;
        ++seen_names;
        std::string n(l.tensor_name(i));
        if (n.rfind("layers.", 0) == 0) {
            size_t dot = n.find('.', 7);
            uint32_t li = uint32_t(std::stoul(n.substr(7, dot - 7)));
            layers_seen.insert(li);
            layer_ops[li].insert(n.substr(dot + 1));
        }
    }
    require(layers_seen.size() == leaders.size(), "leader layer coverage");
    for (uint32_t li : layers_seen)
        require(std::find(leaders.begin(), leaders.end(), li) != leaders.end(), "E leader");
    for (size_t i = 0; i < pattern.size(); ++i)
        if (pattern[i] == 'E') require(!layers_seen.count(uint32_t(i)), "E has tensors");
    // Every M layer: 13 GDP ops, 14/13/13 head spans and shapes.
    const std::vector<std::string> gdp_ops = {
        "attention.wq.weight", "attention.wk.weight", "attention.wv.weight",
        "attention.wo.weight", "attention.wo_gate.weight", "attention.w_beta.weight",
        "attention.w_decay.weight", "attention.q_conv1d.weight", "attention.k_conv1d.weight",
        "attention.v_conv1d.weight", "attention.o_norm.weight",
        "attention.decay.A_log", "attention.decay.dt_bias"};
    unsigned m_layers = 0, gdp_tensors = 0, gdp_spans = 0;
    std::array<uint64_t, RANKS> gdp_span_bytes = {0, 0, 0};
    for (uint32_t li : leaders) {
        if (pattern[li] != 'M') continue;
        ++m_layers;
        require(layer_ops[li].count(gdp_ops[0]) == 1 &&
                layer_ops[li].count(gdp_ops[12]) == 1, "M gdp ops");
        for (unsigned r = 0; r < RANKS; ++r) {
            unsigned h0 = kHeadStart40[r], nh = kHeadCnt40[r];
            for (const auto &op : gdp_ops) {
                std::string full = "layers." + std::to_string(li) + "." + op;
                bool found = false;
                for (const auto &s : l.spans) {
                    if (s.layer != li || s.rank != r ||
                        l.tensor_name(s.tensor) != full) continue;
                    found = true;
                    require(s.head_first == h0 && s.head_count == nh, "gdp head span");
                    uint32_t e0 = s.lshape[0];
                    if (op == "attention.wq.weight") require(e0 == nh * GQK && s.shape[1] == 5632, op);
                    else if (op == "attention.wk.weight") require(e0 == nh * 3 * GQK, op);
                    else if (op == "attention.wv.weight") require(e0 == nh * 3 * GV, op);
                    else if (op == "attention.wo.weight")
                        require(s.shape[0] == 5632 && s.lshape[1] == nh * GV && s.start[1] == h0 * GV, op);
                    else if (op == "attention.wo_gate.weight") require(e0 == nh * GV, op);
                    else if (op == "attention.w_beta.weight") require(e0 == nh * 3, op);
                    else if (op == "attention.w_decay.weight") require(e0 == nh, op);
                    else if (op == "attention.q_conv1d.weight") require(e0 == nh * GQK, op);
                    else if (op == "attention.k_conv1d.weight") require(e0 == nh * 3 * GQK, op);
                    else if (op == "attention.v_conv1d.weight") require(e0 == nh * 3 * GV, op);
                    else if (op == "attention.o_norm.weight") require(e0 == nh * GV, op);
                    else if (op == "attention.decay.A_log" || op == "attention.decay.dt_bias")
                        require(e0 == nh, op);
                    gdp_span_bytes[r] += s.total_bytes;
                    ++gdp_spans;
                }
                require(found, "missing gdp span");
                if (r == 0) ++gdp_tensors;
            }
        }
    }
    require(m_layers == 40, "M layer count");
    std::cout << "full_headers shards=13 header_bytes=" << l.census.header_bytes_read
              << " published_tensors=" << seen_names
              << " expected_tensors=" << l.tensors.size()
              << " published_bytes=" << l.census.published_bytes << "\n";
    std::cout << "full_groups n=" << leaders.size() << " mixers=52"
              << " kinds=M-:" << kinds["M-"] << ",M:" << kinds["M"]
              << ",*E:" << kinds["*E"] << ",ME:" << kinds["ME"] << ",-:" << kinds["-"]
              << " layers=0.." << leaders.back() << " e_consumed=1\n";
    std::cout << "full_gdp m_layers=" << m_layers << " gdp_tensors=" << gdp_tensors
              << " gdp_spans=" << gdp_spans << " heads=40 split=14/13/13"
              << " span_bytes_r0=" << gdp_span_bytes[0]
              << " r1=" << gdp_span_bytes[1] << " r2=" << gdp_span_bytes[2]
              << " layer7_group=6 layer7_tensors=" << layer_ops[7].size() << "\n";
    std::cout << "wrong_group_increment layer6_tensors=" << layer_ops[6].size()
              << " layer8_tensors=" << layer_ops[8].size()
              << " expected_leaders=" << leaders.size() << " e_not_leader=1\n";
    std::cout << "headers PASS\n";
}

void extract_rank_shards(const Loader &l, const Layer &l7, uint32_t layer,
                         uint32_t group, unsigned gh) {
    (void)group;
    const std::vector<std::string> gdp_ops = {
        "attention.wq.weight", "attention.wk.weight", "attention.wv.weight",
        "attention.wo.weight", "attention.wo_gate.weight", "attention.w_beta.weight",
        "attention.w_decay.weight", "attention.q_conv1d.weight", "attention.k_conv1d.weight",
        "attention.v_conv1d.weight", "attention.o_norm.weight",
        "attention.decay.A_log", "attention.decay.dt_bias"};
    for (unsigned r = 0; r < RANKS; ++r) {
        unsigned h0 = head_start(gh, r), nh = head_count(gh, r);
        Bytes out;
        for (const auto &op : gdp_ops) {
            std::string full = "layers." + std::to_string(layer) + "." + op;
            const Span *sp = nullptr;
            for (const auto &s : l.spans)
                if (s.layer == layer && s.rank == r && l.tensor_name(s.tensor) == full) {
                    sp = &s;
                    break;
                }
            require(sp != nullptr, "gdp span lookup " + full);
            require(sp->head_first == h0 && sp->head_count == nh, "gdp shard head");
            Bytes raw(sp->total_bytes);
            uint64_t got = 0;
            require(l.fetch(uint32_t(sp - l.spans.data()), raw.data(), raw.size(), &got) == ST_OK &&
                    got == raw.size(), "fetch shard");
            // Compare fetched local bytes against full reconstructed tensor slice.
            const Words &fw = l7.w.at(op);
            unsigned cols = sp->ndim == 2 ? sp->shape[1] : 1;
            auto rw = [&](size_t k) {
                uint16_t v;
                std::memcpy(&v, raw.data() + 2 * k, 2);
                return v;
            };
            if (sp->ndim == 1) {
                for (uint32_t k = 0; k < sp->lshape[0]; ++k)
                    require(rw(k) == fw[sp->start[0] + k], "1d rank slice");
            } else if (sp->split_axis == 1) {
                for (uint32_t i = 0; i < sp->lshape[0]; ++i)
                    for (unsigned j = 0; j < cols; ++j)
                        require(rw(size_t(i) * cols + j) ==
                                fw[size_t(sp->start[0] + i) * cols + j], "row rank slice");
            } else {
                require(sp->split_axis == 2, "split axis");
                for (uint32_t i = 0; i < sp->lshape[0]; ++i)
                    for (unsigned j = 0; j < sp->lshape[1]; ++j)
                        require(rw(size_t(i) * sp->lshape[1] + j) ==
                                fw[size_t(i) * cols + sp->start[1] + j], "col rank slice");
            }
            out.insert(out.end(), raw.begin(), raw.end());
        }
        std::ofstream f("rank" + std::to_string(r) + ".shard", std::ios::binary);
        f.write(reinterpret_cast<const char *>(out.data()), std::streamsize(out.size()));
        f.close();
        require(bool(f), "rank shard write");
        std::cout << "rank" << r << "_shard heads=" << nh << " bytes=" << out.size() << "\n";
    }
}

void run_tag(const std::string &cycle, const std::string &tag, unsigned gh) {
    (void)cycle;
    Loader l;
    require(l.load_spec_file("mini" + tag + ".json") == ST_OK &&
            l.build_expected() == ST_OK, l.err);
    require(l.groups == std::vector<uint32_t>({0, 1, 2, 3, 4, 5, 7}), "loader groups");
    if (tag == "8") require(l.add_shard("mini8.safetensors") == ST_OK, l.err);
    else for (unsigned k = 0; k < 3; ++k)
        require(l.add_shard("mini40-" + std::to_string(k) + ".safetensors") == ST_OK, l.err);
    require(l.parse_all() == ST_OK && l.bind_all() == ST_OK &&
            l.verify_completeness() == ST_OK && l.shard_ranks(RANKS) == ST_OK &&
            l.verify_spans() == ST_OK, l.err);
    require(count_layer(l, 6) == 0 && count_layer(l, 8) == 0 &&
            count_layer(l, 5) == 60 && count_layer(l, 7) == 62, "layer counts");
    std::cout << "tag=" << tag << " gh=" << gh
              << " groups=0,1,2,3,4,5,7 layer5_tensors=60 layer7_tensors=62"
              << " whole_experts=3/3/2\n";
    Model model;
    model.gh = gh;
    model.l5 = load_layer(l, 5, 5, 60);
    model.l7 = load_layer(l, 7, 6, 62);
    extract_rank_shards(l, model.l7, 7, 6, gh);
    Words input(T * R * D);
    {
        std::ifstream in("streams", std::ios::binary);
        require(bool(in.read(reinterpret_cast<char *>(input.data()), 2 * input.size())) &&
                in.peek() == EOF, "input streams");
    }
    GdpParams gp = make_gdp_params(model.l7, gh, false);
    Flags base_flags;
    RunResult base = run_mask(model, gp, input, 31, base_flags);
    RunResult serial = run_mask(model, gp, input, 0, base_flags);
    require(same_run(base, serial), "two-stage serial drift");
    size_t trace_bytes = 0;
    for (unsigned t = 0; t < T; ++t)
        trace_bytes += base.t5[t].b.size() + base.t6[t].b.size();
    for (unsigned mask = 0; mask < (1u << (T - 1)); ++mask) {
        RunResult alt = run_mask(model, gp, input, mask, base_flags);
        require(same_run(base, alt), "chunked drift mask " + std::to_string(mask));
    }
    std::cout << "schedules masks=32 interleaved_eq_two_stage_serial=1 all_equal=1"
              << " trace_bytes=" << trace_bytes << "\n";
    // Distributed rank-local heads 14/13/13 (or 3/3/2) equals full serial.
    {
        Flags df = base_flags;
        df.dist_arm = true;
        RunResult d31 = run_mask(model, gp, input, 31, df);
        RunResult d0 = run_mask(model, gp, input, 0, df);
        require(same_run(base, d31) && same_run(base, d0), "distributed rank drift");
        for (unsigned mask : {1u, 2u, 4u, 8u, 16u, 24u}) {
            RunResult dd = run_mask(model, gp, input, mask, df);
            require(same_run(base, dd), "distributed chunk drift");
        }
        std::cout << "dist_heads=" << (gh == 8 ? "3/3/2" : "14/13/13") << " dist_masks=8 dist_eq_serial=1\n";
        const std::array<std::array<unsigned, RANKS>, 5> perms = {{
            {1, 0, 2}, {0, 2, 1}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}}};
        for (const auto &po : perms) {
            Flags pf = df;
            pf.fold_order = po;
            RunResult perm = run_mask(model, gp, input, 31, pf);
            Diff pd = first_diff(base, perm);
            std::string nm = "rank_fold_perm" + std::to_string(po[0]) +
                             std::to_string(po[1]) + std::to_string(po[2]);
            if (pd.any) print_diff(nm, pd);
            else std::cout << nm << " first_diff=none trace_equal=1\n";
        }
        if (gh == 40) {
            Flags hf = df;
            hf.head_swap = true;
            RunResult hswap = run_mask(model, gp, input, 31, hf);
            Diff hd = first_diff(base, hswap);
            if (hd.any) print_diff("rank_block_swap", hd);
            else std::cout << "rank_block_swap first_diff=none\n";
        } else {
            std::cout << "rank_block_swap skipped=8head_counts_3_3_2\n";
        }
    }
    // Future isolation + tail chunk masks + tail past state.
    {
        Words fut = input;
        for (auto pp = fut.end() - long(R * D); pp != fut.end(); ++pp) *pp ^= 0x8000;
        RunResult alt = run_mask(model, gp, fut, 31, base_flags);
        for (unsigned t = 0; t + 1 < T; ++t) {
            require(same_trace(base.t5[t], alt.t5[t]) && same_trace(base.t6[t], alt.t6[t]),
                    "future trace");
            require(std::equal(base.post5.begin() + long(t * R * D),
                               base.post5.begin() + long((t + 1) * R * D),
                               alt.post5.begin() + long(t * R * D)) &&
                    std::equal(base.post6.begin() + long(t * R * D),
                               base.post6.begin() + long((t + 1) * R * D),
                               alt.post6.begin() + long(t * R * D)), "future stream");
        }
        require(!same_trace(base.t6[T - 1], alt.t6[T - 1]), "future last unchanged");
        std::cout << "tail_future tokens0_4_equal=1 token5_changed=1\n";
        for (unsigned tailmask : {8u, 16u, 24u, 28u, 30u}) {
            RunResult tm = run_mask(model, gp, input, tailmask, base_flags);
            require(same_run(base, tm), "tail mask");
        }
        // last 3 projected token vectors == final h0 past tail
        std::array<gdp_fixture::Channels, 3> want_past{};
        for (unsigned k = 0; k < 3; ++k) {
            const TRec *rx = base.t6[3 + k].find("h0.x");
            require(rx && rx->len == C * 2, "h0.x tail");
            std::memcpy(want_past[k].data(), base.t6[3 + k].b.data() + rx->off, C * 2);
        }
        require(std::memcmp(want_past[0].data(), base.gdp[0].past[0].data(), C * 2) == 0 &&
                std::memcmp(want_past[1].data(), base.gdp[0].past[1].data(), C * 2) == 0 &&
                std::memcmp(want_past[2].data(), base.gdp[0].past[2].data(), C * 2) == 0, "past tail");
        std::cout << "tail_state_past3_ok=1 tail_chunks=1,2,3,4,5 equal=1\n";
    }
    // Extra-E increment controls.
    {
        bool gthrew = false;
        try { (void)get_group(l, 5); }
        catch (const std::runtime_error &) { gthrew = true; }
        require(!gthrew, "group5 lookup");
        bool threw = false;
        try { (void)get_group(l, 7); }
        catch (const std::runtime_error &e) {
            require(std::string(e.what()) == "group index out of range", "extra e group");
            threw = true;
        }
        require(threw, "extra e group not refused");
        gdp_fixture::Params pz{};
        gdp_fixture::Projected prz{};
        gdp_fixture::State sz{};
        bool pthrew = false;
        try { (void)gdp_fixture::candidate(pz, prz, sz, 1); }
        catch (const std::invalid_argument &e) {
            require(std::string(e.what()) == "position", "extra e pos");
            pthrew = true;
        }
        require(pthrew, "extra e pos not refused");
        std::array<gdp_fixture::State, GH_MAX> shifted{};
        for (unsigned h = 0; h < gh; ++h) {
            shifted[h] = gdp_fixture::State{};
            shifted[h].next = 1;
        }
        bool eq = true;
        for (unsigned t = 0; t < T; ++t) {
            TokenTrace dummy;
            Words p5 = slice(base.post5, size_t(t) * R * D, R * D);
            Words p6 = run_l6_token(model.l7, gp, p5, shifted, 1 + t, Flags{}, &dummy);
            Words ref6 = slice(base.post6, size_t(t) * R * D, R * D);
            if (p6 != ref6) eq = false;
        }
        require(eq && shifted[0].next == T + 1 && base.gdp[0].next == T, "aligned cursor");
        std::cout << "wrong_group group5=ok extra_e_prefix=refused extra_e_group=refused"
                  << " extra_e_position=refused aligned_cursor_eq=1 cursor_base=" << base.gdp[0].next
                  << " shifted=" << shifted[0].next << "\n";
    }
    // Resume refusals (includes cross-session + rank local head tamper).
    {
        CacheId id;
        id.model = &model;
        State st0 = fresh_state(id);
        std::vector<TokenTrace> dummy5(T), dummy6(T);
        Words q5(T * R * D, 0), q6(T * R * D, 0);
        Words tok0 = slice(input, 0, R * D), tok1 = slice(input, R * D, R * D), empty;
        append_chunk(st0, id, gp, empty, tok0, base_flags, 0, &dummy5, &dummy6, &q5, &q6);
        Model other = model;
        unsigned refused = 0;
        auto reject = [&](const CacheId &cid2, const Words &prefix, const Words &chunk,
                          const std::string &want) {
            State copy = st0;
            std::vector<TokenTrace> a5(T), a6(T);
            Words r5(T * R * D, 0), r6(T * R * D, 0);
            try {
                append_chunk(copy, cid2, gp, prefix, chunk, base_flags, unsigned(copy.tokens),
                             &a5, &a6, &r5, &r6);
            } catch (const std::runtime_error &e) {
                require(std::string(e.what()) == want, "wrong refusal: " + std::string(e.what()));
                return;
            }
            throw std::logic_error("accepted stale state");
        };
        auto reject_cid = [&](auto mutate, const Words &chunk, const std::string &want) {
            CacheId c = id;
            mutate(c);
            reject(c, tok0, chunk, want);
            ++refused;
        };
        reject_cid([&](CacheId &c) { c.model = &other; }, tok1, "resume mismatch");
        reject_cid([&](CacheId &c) { c.mode = 1; }, tok1, "resume mismatch");
        reject_cid([&](CacheId &c) { c.limit = 3; }, tok1, "resume mismatch");
        reject_cid([&](CacheId &c) { c.stream = 2; }, tok1, "resume mismatch");
        reject_cid([&](CacheId &c) { c.s1_layer = 6; }, tok1, "resume mismatch");
        reject_cid([&](CacheId &c) { c.s2_layer = 8; }, tok1, "resume mismatch");
        reject_cid([&](CacheId &c) { c.s2_group = 7; }, tok1, "resume mismatch");
        Words badprefix = tok0;
        badprefix[0] ^= 1;
        reject(id, badprefix, tok1, "resume mismatch");
        ++refused;
        reject(id, empty, tok1, "resume mismatch");
        ++refused;
        reject(id, tok0, empty, "chunk bounds");
        ++refused;
        reject(id, tok0, Words{1}, "chunk bounds");
        ++refused;
        reject(id, tok0, input, "chunk bounds");
        ++refused;
        for (unsigned hi : {0u, gh - 1}) {
            State tampered = st0;
            tampered.gdp[hi].next = 0;
            std::vector<TokenTrace> a5(T), a6(T);
            Words r5(T * R * D, 0), r6(T * R * D, 0);
            bool threw = false;
            try {
                append_chunk(tampered, id, gp, tok0, tok1, base_flags, 1, &a5, &a6, &r5, &r6);
            } catch (const std::runtime_error &e) {
                require(std::string(e.what()) == "resume mismatch", "cursor refusal");
                threw = true;
            }
            require(threw, "accepted tampered cursor");
            ++refused;
        }
        {
            State tampered = st0;
            tampered.post5_history.pop_back();
            std::vector<TokenTrace> a5(T), a6(T);
            Words r5(T * R * D, 0), r6(T * R * D, 0);
            bool threw = false;
            try {
                append_chunk(tampered, id, gp, tok0, tok1, base_flags, 1, &a5, &a6, &r5, &r6);
            } catch (const std::runtime_error &e) {
                require(std::string(e.what()) == "resume mismatch", "history refusal");
                threw = true;
            }
            require(threw, "accepted history tamper");
            ++refused;
        }
        std::cout << "resume refused " << refused << " invalid restores\n";
    }
    // Cross-session isolation: two streams interleaved token by token.
    {
        CacheId idA, idB;
        idA.model = &model;
        idB = idA;
        idB.stream = 2;
        State sA = fresh_state(idA), sB = fresh_state(idB);
        std::vector<TokenTrace> a5(T), a6(T), b5(T), b6(T);
        Words pa5(T * R * D, 0), pa6(T * R * D, 0), pb5(T * R * D, 0), pb6(T * R * D, 0);
        for (unsigned t = 0; t < T; ++t) {
            Words prefix = slice(input, 0, size_t(t) * R * D);
            Words tok = slice(input, size_t(t) * R * D, R * D);
            append_chunk(sA, idA, gp, prefix, tok, base_flags, t, &a5, &a6, &pa5, &pa6);
            append_chunk(sB, idB, gp, prefix, tok, base_flags, t, &b5, &b6, &pb5, &pb6);
            require(same_trace(base.t5[t], a5[t]) && same_trace(base.t6[t], a6[t]) &&
                    same_trace(base.t5[t], b5[t]) && same_trace(base.t6[t], b6[t]),
                    "cross-session trace");
            require(std::equal(pa6.begin() + long(t * R * D), pa6.begin() + long((t + 1) * R * D),
                               pb6.begin() + long(t * R * D)) &&
                    std::equal(pa6.begin() + long(t * R * D), pa6.begin() + long((t + 1) * R * D),
                               base.post6.begin() + long(t * R * D)), "cross-session output");
        }
        require(!std::memcmp(sA.gdp.data(), sB.gdp.data(), sizeof(sA.gdp)) &&
                !std::memcmp(sA.gdp.data(), base.gdp.data(), sizeof(sA.gdp)), "cross gdp");
        // Swap session histories/ids must refuse and leave state intact.
        State copy = sA;
        State before = copy;
        bool threw = false;
        try {
            append_chunk(copy, idB, gp, slice(input, 0, 2 * R * D),
                         slice(input, 2 * R * D, R * D), base_flags, 2, &a5, &a6, &pa5, &pa6);
        } catch (const std::runtime_error &e) {
            require(std::string(e.what()) == "resume mismatch", "cross session id");
            threw = true;
        }
        require(threw, "cross-session swapped id accepted");
        require(!std::memcmp(before.input_history.data(), copy.input_history.data(),
                             copy.input_history.size() * 2) &&
                copy.tokens == before.tokens && copy.rows.size() == before.rows.size(),
                "cross-session state untouched");
        std::cout << "cross_session interleaved_equal=1 gdp_state_equal=1 swapped_id_refused=1\n";
    }
    // No-event controls: empty chunk refused state untouched; zero-input token advances cleanly.
    {
        CacheId id;
        id.model = &model;
        State st = fresh_state(id);
        State before = st;
        std::vector<TokenTrace> a5(T), a6(T);
        Words p5(T * R * D, 0), p6(T * R * D, 0), empty;
        bool threw = false;
        try {
            append_chunk(st, id, gp, empty, empty, base_flags, 0, &a5, &a6, &p5, &p6);
        } catch (const std::runtime_error &e) {
            require(std::string(e.what()) == "chunk bounds", "empty chunk");
            threw = true;
        }
        require(threw && st.tokens == before.tokens && st.rows.empty(), "empty chunk state");
        bool gap = false;
        try {
            append_chunk(st, id, gp, empty, slice(input, 0, R * D), base_flags, 1,
                         &a5, &a6, &p5, &p6);
        } catch (const std::runtime_error &e) {
            require(std::string(e.what()) == "resume mismatch", "cursor gap");
            gap = true;
        }
        require(gap, "cursor gap not refused");
        Words zero(R * D, 0);
        Words z5(T * R * D, 0), z6(T * R * D, 0);
        append_chunk(st, id, gp, empty, zero, base_flags, 0, &a5, &a6, &z5, &z6);
        require(st.tokens == 1 && st.gdp[0].next == 1, "zero cursor");
        require(std::all_of(z6.begin(), z6.begin() + R * D, [](uint16_t w) { return w == 0; }),
                "zero output");
        require(std::all_of(st.gdp[0].memory[0].begin(), st.gdp[0].memory[0].end(),
                            [](float v) { return v == 0.f; }), "zero memory");
        std::cout << "no_event empty_chunk_refused=1 state_unchanged=1 cursor_gap_refused=1"
                  << " zero_token_cursor=1 zero_output=1 zero_memory=1\n";
    }
    // First disagreement table + conv/clamp channel0 at token 0 head 0.
    {
        GdpParams gp_rev = make_gdp_params(model.l7, gh, true);
        RunResult rev = run_mask(model, gp_rev, input, 31, base_flags);
        Diff d = first_diff(base, rev);
        print_diff("conv_taps_reverse", d);
        const TRec *rx = base.t6[0].find("h0.x");
        require(rx && rx->len == C * 2, "h0.x rec");
        gdp_fixture::Projected pr{};
        std::memcpy(pr.x.data(), base.t6[0].b.data() + rx->off, C * 2);
        gdp_fixture::State prev{};
        uint16_t w0 = conv0_word(gp.p[0], pr, prev);
        uint16_t w1 = conv0_word(gp_rev.p[0], pr, prev);
        require(w0 != w1, "tap channel0 witness");
        float u0 = expand(pr.x[0]) * expand(gp.p[0].taps[0][3]);
        float silu = u0 * float(1.0 / (1.0 + std::exp(-double(u0))));
        uint16_t wn = bf16(silu);
        require(wn == w0, "conv0 baseline");
        std::cout << "channel0_token0_head0 base=" << hex_word(w0)
                  << " taps_reverse=" << hex_word(w1)
                  << " no_bf16_bits=" << hex_bits(silu) << " u_bits=" << hex_bits(u0)
                  << " bf16_narrow_eq=" << (bf16(silu) == wn ? 1 : 0) << "\n";
        struct Arm { const char *name; int var; bool attn; bool ffn; };
        const Arm arms[] = {
            {"conv_no_bf16", 1, false, false},
            {"slot_write_reverse", 2, false, false},
            {"clamp_inverse_normal", 4, false, false},
            {"attn7_write_fused", 0, true, false},
            {"ffn7_combine_fused", 0, false, true}};
        for (const auto &a : arms) {
            Flags f;
            f.gdp_var = a.var;
            f.attn_fused7 = a.attn;
            f.ffn_fused7 = a.ffn;
            RunResult arm = run_mask(model, gp, input, 31, f);
            Diff ad = first_diff(base, arm);
            if (!ad.any) std::cout << a.name << " first_diff=none trace_equal=1\n";
            else print_diff(a.name, ad);
        }
        // Clamp witness A120: inverse bound vs direct clamp, token0 same (mem zero),
        // token1 state head0 memory[0][0] and out[0] first differ.
        gdp_fixture::Params pv = gp.p[0];
        pv.log_a = bf16(0.75f);
        pv.bias = bf16(0.125f);
        gdp_fixture::Projected p25 = pr;
        p25.a = bf16(25.0f);
        gdp_fixture::State z{};
        auto s0a = gdp_fixture::candidate(pv, p25, z, 0);
        auto s0b = candidate_v(pv, p25, z, 0, 4);
        require(s0a.output == s0b.output, "clamp token0 out");
        // token1 zero conv: state memory = decay * token0 memory exposes clamp alone.
        gdp_fixture::Projected zp{};
        zp.a = bf16(25.0f);
        auto carryA = s0a.state, carryB = s0b.state;
        carryA.past = {};
        carryB.past = {};
        auto s1a = gdp_fixture::candidate(pv, zp, carryA, 1);
        auto s1b = candidate_v(pv, zp, carryB, 1, 4);
        const float loga = expand(bf16(0.75f)), bias = expand(bf16(0.125f));
        const float e_neg = float(std::exp(-double(loga)));
        const float prod = float(20.0f * e_neg);
        const float upper = float(std::log(std::max(float(std::expm1(double(prod))),
            std::numeric_limits<float>::min())) - bias);
        const float a_inv = expand(bf16(std::min(expand(p25.a), upper))) + bias;
        const float a_dir = expand(p25.a) + bias;
        auto dtof = [](float a) {
            return float(std::max(0.f, a) + std::log1p(std::exp(-std::abs(double(a)))));
        };
        const float g_inv = -float(std::exp(double(loga))) * dtof(a_inv);
        const float g_dir = std::max(-20.f, -float(std::exp(double(loga))) * dtof(a_dir));
        std::cout << "clamp_witness upper=" << hex_bits(upper)
                  << " g_inverse=" << hex_bits(g_inv) << " g_direct=-20=" << hex_bits(g_dir)
                  << " token0_out_equal=1 token0_mem_equal="
                  << (std::memcmp(s0a.state.memory.data(), s0b.state.memory.data(),
                                  sizeof(s0a.state.memory)) == 0 ? 1 : 0)
                  << " decay_inv=" << hex_bits(float(std::exp(double(g_inv))))
                  << " decay_dir=" << hex_bits(float(std::exp(double(g_dir))))
                  << " token1_head0_mem00_a=" << hex_bits(s1a.state.memory[0][0])
                  << " b=" << hex_bits(s1b.state.memory[0][0])
                  << " token1_mem_differ=" << (std::memcmp(s1a.state.memory.data(),
                        s1b.state.memory.data(), sizeof(s1a.state.memory)) != 0 ? 1 : 0)
                  << " token1_out_equal=" << (s1a.output == s1b.output ? 1 : 0) << "\n";
    }
    // d199 transition + write dispatch witnesses (reuse d209 scalars).
    {
        const float wl = 0.5f, rl = -20.0f;
        const float write = 2.0f * sigmoid_host_f32(wl);
        const float retention = std::fma(sigmoid_host_f32(-rl), -kMaxForget, 1.0f);
        const uint16_t a = bf16(1.0f), bw = bf16(0.00390625f);
        const float upd_f = expand(a) + expand(bw);
        const uint16_t pin = bf16(std::fma(upd_f, write, 0.0f * retention));
        const uint16_t pre = bf16(std::fma(expand(bf16(expand(a) + expand(bw))), write, 0.0f));
        require(pin == 0x3fa0 && pre == 0x3f9f, "d199 witness");
        std::cout << "d199_preadd pin=" << hex_word(pin) << " preadd=" << hex_word(pre) << "\n";
    }
    // Write oracle outputs for Python.
    {
        auto trace_of = [&](const RunResult &r) {
            Bytes b;
            for (unsigned t = 0; t < T; ++t) {
                b.insert(b.end(), r.t5[t].b.begin(), r.t5[t].b.end());
                b.insert(b.end(), r.t6[t].b.begin(), r.t6[t].b.end());
            }
            return b;
        };
        Bytes tr = trace_of(base);
        std::ofstream tf("trace" + tag + ".bin", std::ios::binary);
        tf.write(reinterpret_cast<const char *>(tr.data()), std::streamsize(tr.size()));
        tf.close();
        require(bool(tf), "trace write");
        write_words("layer5_" + tag + ".bin", base.post5);
        write_words("output" + tag + ".bin", base.post6);
        std::ofstream st("state" + tag + ".bin", std::ios::binary);
        for (unsigned h = 0; h < gh; ++h)
            st.write(reinterpret_cast<const char *>(&base.gdp[h]), sizeof(base.gdp[h]));
        st.close();
        require(bool(st), "state write");
        static_assert(sizeof(gdp_fixture::State) == 4 + 3 * C * 2 + GQK * GV * 4, "state layout");
        std::cout << "tag=" << tag << " outputs trace=" << tr.size()
                  << " layer5=" << base.post5.size() * 2
                  << " output=" << base.post6.size() * 2
                  << " state=" << gh * sizeof(gdp_fixture::State) << "\n";
    }
    std::cout << "tag=" << tag << " C++ PASS\n";
}

int main(int argc, char **argv) try {
    require(argc >= 2 && std::fegetround() == FE_TONEAREST, "mode or rounding");
    std::string mode = argv[1];
    if (mode == "headers") {
        require(argc == 3, "headers cycle");
        verify_headers(argv[2]);
        return 0;
    }
    if (mode == "badspec") {
        require(argc == 2, "badspec");
        Loader l;
        require(l.load_spec_file("bad.json") == ST_OK && l.build_expected() == ST_ERR_SPEC,
                "bad spec");
        require(l.err == "pattern position 7 is 'E' with no preceding mixer sublayer",
                "bad spec msg");
        std::cout << "standalone E rejected: " << l.err << "\n";
        return 0;
    }
    if (mode == "declare8" || mode == "declare40") {
        Loader l;
        std::string tag = mode.substr(7);
        require(l.load_spec_file("mini" + tag + ".json") == ST_OK &&
                l.build_expected() == ST_OK, l.err);
        for (unsigned i = 0; i < l.tensors.size(); ++i) {
            auto &t = l.tensors[i];
            std::cout << l.tensor_name(i) << " " << dtype_name(t.dtype);
            for (unsigned j = 0; j < t.rank; ++j) std::cout << " " << t.shape[j];
            std::cout << "\n";
        }
        return 0;
    }
    if (mode == "runs8") {
        run_tag("", "8", 8);
        return 0;
    }
    if (mode == "runs40") {
        run_tag("", "40", 40);
        return 0;
    }
    throw std::runtime_error("unknown mode");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
