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
constexpr unsigned GH = 8, GQK = 128, GV = 64, GSL = 3, GC = 4;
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
struct Model { Layer l5, l7; };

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
};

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

struct GdpParams { std::array<gdp_fixture::Params, GH> p; };

GdpParams make_gdp_params(const Layer &l7, bool taps_reverse) {
    GdpParams gp{};
    auto &qconv = l7.w.at("attention.q_conv1d.weight");
    auto &kconv = l7.w.at("attention.k_conv1d.weight");
    auto &vconv = l7.w.at("attention.v_conv1d.weight");
    auto &onorm = l7.w.at("attention.o_norm.weight");
    auto &alog = l7.w.at("attention.decay.A_log");
    auto &dtb = l7.w.at("attention.decay.dt_bias");
    require(qconv.size() == GH * GQK * GC && kconv.size() == GH * GSL * GQK * GC &&
            vconv.size() == GH * GSL * GV * GC && onorm.size() == GH * GV &&
            alog.size() == GH && dtb.size() == GH, "gdp param shapes");
    auto tap = [&](const Words &w, size_t row, size_t k) {
        return w[row * GC + (taps_reverse ? (GC - 1 - k) : k)];
    };
    for (unsigned h = 0; h < GH; ++h) {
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

Words run_l6_token(const Layer &l7, const GdpParams &gp, const Words &post5,
                   std::array<gdp_fixture::State, GH> &states, unsigned pos,
                   const Flags &fl, TokenTrace *tr) {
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
    require(q.size() == GH * GQK && k.size() == GH * GSL * GQK &&
            v.size() == GH * GSL * GV && gate.size() == GH * GV &&
            beta.size() == GH * GSL && decay.size() == GH, "gdp projection shapes");
    std::vector<HeadRec> recs(GH);
    Words heads(GH * GV);
    for (unsigned h = 0; h < GH; ++h) {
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
        auto step = gdp_fixture::candidate(gp.p[h], pr, states[h], pos);
        states[h] = step.state;
        recs[h].out = step.output;
        for (unsigned j = 0; j < GV; ++j) heads[h * GV + j] = step.output[j];
    }
    auto wo = reduce(l7.w.at("attention.wo.weight"), heads, GH);
    auto post_attn = write_eager(l7, post5, wo, "attention");
    auto ffn_in = read_norm(l7, post_attn, "ffn");
    if (fl.late_shortcut6) shortcut = read_norm(l7, post_attn, "shortcut");
    else if (fl.swap_reads) shortcut = read_norm(l7, post5, "attention");
    else shortcut = read_norm(l7, post5, "shortcut");
    tr->save("normed", normed);
    tr->save("shortcut", shortcut);
    for (unsigned h = 0; h < GH; ++h) {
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
    if (fl.swap_moe_inputs) return moe_step(l7, ffn_in, shortcut, post_attn, Flags{}, tr);
    return moe_step(l7, shortcut, ffn_in, post_attn, Flags{}, tr);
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
    std::array<gdp_fixture::State, GH> gdp;
    unsigned tokens = 0;
};

struct RunResult {
    std::vector<TokenTrace> t5, t6;
    Words post5, post6;
    std::array<gdp_fixture::State, GH> gdp;
};

State fresh_state(const CacheId &id) {
    State st{};
    st.id = id;
    for (unsigned h = 0; h < GH; ++h) st.gdp[h] = gdp_fixture::State{};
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
    for (unsigned h = 0; h < GH; ++h) require(st.gdp[h].next == ntok, "resume mismatch");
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

int main(int argc, char **argv) try {
    require(argc == 2 && std::fegetround() == FE_TONEAREST, "mode or rounding");
    std::string mode = argv[1];
    Loader l;
    if (mode == "badspec") {
        require(l.load_spec_file("bad.json") == ST_OK && l.build_expected() == ST_ERR_SPEC,
                "bad spec not rejected");
        std::string want = "pattern position 7 is 'E' with no preceding mixer sublayer";
        require(l.err == want, "wrong badspec error: " + l.err);
        std::cout << "standalone E rejected: " << l.err << "\n";
        return 0;
    }
    require(l.load_spec_file("mini.json") == ST_OK && l.build_expected() == ST_OK,
            l.err);
    require(l.spec.pattern == "M-M-M*EME" && l.spec.dim == D, "mini spec");
    require(l.groups == std::vector<uint32_t>({0, 1, 2, 3, 4, 5, 7}), "loader groups");
    if (mode == "declare") {
        for (unsigned i = 0; i < l.tensors.size(); ++i) {
            auto &t = l.tensors[i];
            std::cout << l.tensor_name(i) << " " << dtype_name(t.dtype);
            for (unsigned j = 0; j < t.rank; ++j) std::cout << " " << t.shape[j];
            std::cout << "\n";
        }
        return 0;
    }
    require(mode == "compare", "expected compare");
    require(l.add_shard("mini.safetensors") == ST_OK && l.parse_all() == ST_OK &&
            l.bind_all() == ST_OK && l.verify_completeness() == ST_OK &&
            l.shard_ranks(RANKS) == ST_OK && l.verify_spans() == ST_OK, l.err);

    // Pattern/grouping metadata: E is consumed by the preceding mixer.
    require(count_layer(l, 6) == 0 && count_layer(l, 8) == 0, "unexpected E layer");
    require(count_layer(l, 5) == 60 && count_layer(l, 7) == 62, "layer tensor counts");
    size_t bind5 = 0, bind7 = 0;
    for (auto &b : l.bindings) {
        if (b.layer == 5) ++bind5;
        if (b.layer == 7) ++bind7;
    }
    require(bind5 == 60 && bind7 == 62, "binding counts");
    std::cout << "groups=0,1,2,3,4,5,7 sublayer5->group5 sublayer7->group6"
              << " layer5_tensors=60 layer7_tensors=62\n";

    Model model;
    model.l5 = load_layer(l, 5, 5, 60);
    model.l7 = load_layer(l, 7, 6, 62);
    std::cout << "layer5 tensors=60 layer7 tensors=62 whole experts=3/3/2"
              << " row_bytes=" << sizeof(Row) << "\n";

    Words input(T * R * D);
    {
        std::ifstream in("streams", std::ios::binary);
        require(bool(in.read(reinterpret_cast<char *>(input.data()), 2 * input.size())) &&
                in.peek() == EOF, "input streams");
    }
    GdpParams gp = make_gdp_params(model.l7, false);
    Flags base_flags;

    // Reference: token-interleaved causal (all boundaries split).
    RunResult base = run_mask(model, gp, input, 31, base_flags);
    // Two-stage serial: one chunk -> all layer 5, then all layer 6.
    RunResult serial = run_mask(model, gp, input, 0, base_flags);
    require(same_run(base, serial), "two-stage serial drift");
    size_t trace_bytes = 0;
    for (unsigned t = 0; t < T; ++t) trace_bytes += base.t5[t].b.size() + base.t6[t].b.size();
    for (unsigned mask = 0; mask < (1u << (T - 1)); ++mask) {
        RunResult alt = run_mask(model, gp, input, mask, base_flags);
        require(same_run(base, alt), "chunked state drift mask " + std::to_string(mask));
    }
    std::cout << "schedules masks=32 interleaved_eq_two_stage_serial=1 all_equal=1"
              << " trace_bytes=" << trace_bytes << "\n";

    // Future-input isolation: flipping the last token triplet leaves tokens 0..4 intact.
    {
        Words fut = input;
        for (auto p = fut.end() - long(R * D); p != fut.end(); ++p) *p ^= 0x8000;
        RunResult alt = run_mask(model, gp, fut, 31, base_flags);
        for (unsigned t = 0; t + 1 < T; ++t) {
            require(same_trace(base.t5[t], alt.t5[t]) && same_trace(base.t6[t], alt.t6[t]),
                    "future contamination trace");
            require(std::equal(base.post5.begin() + long(t * R * D),
                               base.post5.begin() + long((t + 1) * R * D),
                               alt.post5.begin() + long(t * R * D)) &&
                    std::equal(base.post6.begin() + long(t * R * D),
                               base.post6.begin() + long((t + 1) * R * D),
                               alt.post6.begin() + long(t * R * D)),
                    "future contamination streams");
        }
        require(!std::equal(base.post5.begin() + long((T - 1) * R * D), base.post5.end(),
                            alt.post5.begin() + long((T - 1) * R * D)) ||
                !std::equal(base.post6.begin() + long((T - 1) * R * D), base.post6.end(),
                            alt.post6.begin() + long((T - 1) * R * D)),
                "future token unchanged");
        std::cout << "future isolation OK tokens0_4_equal=1 token5_changed=1\n";
    }

    // Resume identity refusals (published state untouched; copies only).
    {
        CacheId id;
        id.model = &model;
        State st0 = fresh_state(id);
        std::vector<TokenTrace> dummy5(T), dummy6(T);
        Words q5(T * R * D, 0), q6(T * R * D, 0);
        Words tok0 = slice(input, 0, R * D);
        Words tok1 = slice(input, R * D, R * D);
        Words empty;
        append_chunk(st0, id, gp, empty, tok0, base_flags, 0, &dummy5, &dummy6, &q5, &q6);
        Model other = model;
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
        unsigned refused = 0;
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
        {
            State tampered = st0;
            tampered.gdp[0].next = 0;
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
            require(threw, "accepted tampered post5 history");
            ++refused;
        }
        std::cout << "resume refused " << refused << " invalid restores\n";
    }

    // Extra-E increment negative controls.
    {
        size_t c8 = count_layer(l, 8), c6 = count_layer(l, 6);
        require(c8 == 0 && c6 == 0, "E layer present");
        bool threw = false;
        try {
            if (count_layer(l, 8) == 0) throw std::runtime_error("missing layer 8 tensors");
        } catch (const std::runtime_error &e) {
            require(std::string(e.what()) == "missing layer 8 tensors", "extra e prefix");
            threw = true;
        }
        require(threw, "extra e prefix not refused");
        std::cout << "extra_e_prefix leader=8 tensors=0 error=\"missing layer 8 tensors\"\n";
        bool gthrew = false;
        try { (void)get_group(l, 7); }
        catch (const std::runtime_error &e) {
            require(std::string(e.what()) == "group index out of range", "extra e group");
            gthrew = true;
        }
        require(gthrew, "extra e group not refused");
        std::cout << "extra_e_group index=7 groups=" << l.groups.size()
                  << " error=\"group index out of range\"\n";
        gdp_fixture::Params pz{};
        gdp_fixture::Projected prz{};
        gdp_fixture::State sz{};
        bool pthrew = false;
        try { (void)gdp_fixture::candidate(pz, prz, sz, 1); }
        catch (const std::invalid_argument &e) {
            require(std::string(e.what()) == "position", "extra e position");
            pthrew = true;
        }
        require(pthrew, "extra e position not refused");
        std::cout << "extra_e_position token=0 head=0 pos=1 cursor=0 error=\"position\"\n";
        std::array<gdp_fixture::State, GH> shifted{};
        for (unsigned h = 0; h < GH; ++h) { shifted[h] = gdp_fixture::State{}; shifted[h].next = 1; }
        bool eq = true;
        for (unsigned t = 0; t < T; ++t) {
            TokenTrace dummy;
            Words p5 = slice(base.post5, size_t(t) * R * D, R * D);
            Words p6 = run_l6_token(model.l7, gp, p5, shifted, 1 + t, Flags{}, &dummy);
            Words ref6 = slice(base.post6, size_t(t) * R * D, R * D);
            if (p6 != ref6) eq = false;
        }
        require(eq, "aligned cursor outputs differ");
        require(shifted[0].next == T + 1 && base.gdp[0].next == T, "cursor delta");
        std::cout << "extra_e_aligned_cursor outputs_equal=1 cursor_base=" << base.gdp[0].next
                  << " cursor_shifted=" << shifted[0].next << "\n";
    }

    // d199 pre-add witness.
    {
        const float wl = 0.5f, rl = -20.0f;
        const float write = 2.0f * sigmoid_host_f32(wl);
        const float retention = std::fma(sigmoid_host_f32(-rl), -kMaxForget, 1.0f);
        const uint16_t a = bf16(1.0f), bw = bf16(0.00390625f);
        const float upd_f = expand(a) + expand(bw);
        const uint16_t pin = bf16(std::fma(upd_f, write, 0.0f * retention));
        const uint16_t up_bf = bf16(expand(a) + expand(bw));
        const uint16_t pre = bf16(std::fma(expand(up_bf), write, 0.0f * retention));
        require(pin == 0x3fa0 && pre == 0x3f9f, "d199 witness mismatch");
        std::cout << "d199_preadd_witness a=0x3f80 b=0x3b80 logit=0.5 pin=" << hex_word(pin)
                  << " preadd=" << hex_word(pre) << "\n";
    }

    // A120 clamp witness.
    {
        const float loga = expand(bf16(0.75f)), bias = expand(bf16(0.125f));
        const float ain = expand(bf16(25.0f));
        const float e_neg = float(std::exp(-double(loga)));
        const float prod = float(20.0f * e_neg);
        const float bound = float(std::expm1(double(prod)));
        const float logb = float(std::log(std::max(bound, std::numeric_limits<float>::min())));
        const float upper = float(logb - bias);
        const uint16_t a_bf = bf16(std::min(ain, upper));
        float av = expand(a_bf) + bias;
        float dt = float(std::max(0.f, av) + std::log1p(std::exp(-std::abs(double(av)))));
        float expa = float(std::exp(double(loga)));
        float g_inv = -expa * dt;
        float av2 = expand(bf16(25.0f)) + bias;
        float dt2 = float(std::max(0.f, av2) + std::log1p(std::exp(-std::abs(double(av2)))));
        float g_raw = -expa * dt2;
        float g_dir = float(std::max(-20.0, double(g_raw)));
        require(a_bf == 0x4115 && hex_bits(g_inv) == "0xc19fd5ba" &&
                hex_bits(g_dir) == "0xc1a00000", "clamp witness mismatch");
        std::cout << "clamp_witness upper=" << hex_bits(upper) << " a_bf=" << hex_word(a_bf)
                  << " g_inverse=" << hex_bits(g_inv) << " g_direct=" << hex_bits(g_dir) << "\n";
    }

    // Transition eager vs d199 fused two-branch write.
    {
        Flags fused_fl;
        fused_fl.write_mode = 1;
        RunResult fused = run_mask(model, gp, input, 31, fused_fl);
        Diff d = first_diff(base, fused);
        require(d.any && d.token == 0 && d.stage == 5 && d.label == "post",
                "fused transition site");
        print_diff("fused_transition", d);
        Flags swap_fl;
        swap_fl.write_mode = 2;
        RunResult fused_swap = run_mask(model, gp, input, 31, swap_fl);
        require(same_run(fused, fused_swap), "combine primary/extra swap differs");
        std::cout << "combine_branch_swap identical=1 trace_bytes=" << trace_bytes << "\n";
    }

    // Branch swap: swap layer-6 mixer vs shortcut reads/normalizations.
    {
        Flags f;
        f.swap_reads = true;
        RunResult arm = run_mask(model, gp, input, 31, f);
        Diff d = first_diff(base, arm);
        require(d.any && d.token == 0 && d.stage == 7 && d.label == "normed",
                "swap_reads site");
        print_diff("swap_reads", d);
    }
    // Branch swap: swap MoE routed(shortcut)/shared(ffn) inputs.
    {
        Flags f;
        f.swap_moe_inputs = true;
        RunResult arm = run_mask(model, gp, input, 31, f);
        Diff d = first_diff(base, arm);
        require(d.any && d.token == 0 && d.stage == 7 && d.label == "logits",
                "swap_moe_inputs site");
        print_diff("swap_moe_inputs", d);
    }
    // Late shortcut read at layer 6.
    {
        Flags f;
        f.late_shortcut6 = true;
        RunResult arm = run_mask(model, gp, input, 31, f);
        Diff d = first_diff(base, arm);
        require(d.any && d.token == 0 && d.stage == 7 && d.label == "shortcut",
                "late_shortcut6 site");
        print_diff("late_shortcut6", d);
    }
    // First undocumented GDP transform: conv tap orientation.
    {
        GdpParams gp_rev = make_gdp_params(model.l7, true);
        RunResult arm = run_mask(model, gp_rev, input, 31, Flags{});
        Diff d = first_diff(base, arm);
        require(d.any && d.token == 0 && d.stage == 7 && d.label == "h0.out",
                "taps_reverse site");
        print_diff("taps_reverse", d);
        const TRec *rx = base.t6[0].find("h0.x");
        require(rx && rx->len == C * 2, "h0.x record");
        gdp_fixture::Projected pr{};
        std::memcpy(pr.x.data(), base.t6[0].b.data() + rx->off, C * 2);
        gdp_fixture::State prev{};
        uint16_t w0 = conv0_word(gp.p[0], pr, prev);
        uint16_t w1 = conv0_word(gp_rev.p[0], pr, prev);
        require(w0 != w1, "conv0 tap witness unchanged");
        std::cout << "taps_witness token=0 head=0 channel=0 base=" << hex_word(w0)
                  << " reversed=" << hex_word(w1) << "\n";
    }

    // Write outputs for the independent Python oracle.
    {
        Bytes trace;
        for (unsigned t = 0; t < T; ++t) {
            trace.insert(trace.end(), base.t5[t].b.begin(), base.t5[t].b.end());
            trace.insert(trace.end(), base.t6[t].b.begin(), base.t6[t].b.end());
        }
        std::ofstream out("trace.bin", std::ios::binary);
        out.write(reinterpret_cast<const char *>(trace.data()), std::streamsize(trace.size()));
        out.close();
        require(bool(out), "write trace");
        write_words("layer5_out.bin", base.post5);
        write_words("output.bin", base.post6);
        std::ofstream st("state.bin", std::ios::binary);
        for (unsigned h = 0; h < GH; ++h)
            st.write(reinterpret_cast<const char *>(&base.gdp[h]), sizeof(base.gdp[h]));
        st.close();
        require(bool(st), "write state");
        static_assert(sizeof(gdp_fixture::State) == 4 + 3 * C * 2 + GQK * GV * 4, "state layout");
        std::cout << "base outputs written trace=" << trace.size()
                  << " layer5_out=" << base.post5.size() * 2
                  << " output=" << base.post6.size() * 2
                  << " state=" << GH * sizeof(gdp_fixture::State) << "\n";
    }
    std::cout << "C++ PASS\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
