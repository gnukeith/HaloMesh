#include "graph_rows.hpp"
#include "graph_package.hpp"
#include "ctc_spec.hpp"
#include "session.hpp"
#include "../src/graph_internal.hpp"
#include "../kernels/rowops/rowops.cc"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace hm::audio::xdna2;
using namespace hm::audio::xdna2::rowops;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); \
    std::abort(); } } while (false)

namespace {

struct Fake final : RowTransport {
    int fault = 0;
    hm_audio_status_t read(uint64_t, uint64_t, std::span<uint16_t>, std::string &) override {
        std::abort();
    }
    hm_audio_status_t submit(const Input &a, const Aux &b, Output &c, std::string &) override {
        CHECK(valid_command(a.command) && !a.x[16383] && !b.y[8191]);
        c.reply = {Status::Ok, a.command.op, output_count(a.command), 0, {}};
        c.data[0] = 0x3f80;
        if (fault == 1) c.reply.op = Op::Bias;
        if (fault == 2) c.reply.count++;
        if (fault == 3) c.reply.status = Status::Domain;
        if (fault == 4) c.reply.reserved[11] = 1;
        if (fault == 5) c.data[0] = 0x7f80;
        if (fault == 6) c.reply.argmax_id = a.command.width;
        return fault == 7 ? HM_AUDIO_ERR_BACKEND : HM_AUDIO_OK;
    }
};

uint16_t ref_bf16(float x) {
    const uint32_t u = std::bit_cast<uint32_t>(x);
    if ((u & 0x7f800000u) == 0x7f800000u) return uint16_t(u >> 16);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float ref_f32(uint16_t b) { return std::bit_cast<float>(uint32_t(b) << 16); }
bool ref_finite(uint16_t b) { return (b & 0x7f80u) != 0x7f80u; }

struct VerifiedTables {
    std::vector<uint16_t> rope96, rope128, silu, sigmoid;
    GraphTables view() const { return {rope96, rope128, silu, sigmoid}; }
};

VerifiedTables build_independent_tables() {
    VerifiedTables t;
    t.silu.resize(4096);
    t.sigmoid.resize(8192);
    for (int s = 0; s < 2; ++s) {
        const long double sign = s ? -1.0L : 1.0L;
        for (unsigned code = 0x3b00; code < 0x4300; ++code) {
            const unsigned idx = s * 2048u + (code - 0x3b00u);
            const long double x = sign * static_cast<long double>(ref_f32(uint16_t(code)));
            const long double sig = 1.0L / (1.0L + std::exp(-x));
            const uint32_t sb = std::bit_cast<uint32_t>(static_cast<float>(sig));
            t.sigmoid[2 * idx] = uint16_t(sb & 0xffffu);
            t.sigmoid[2 * idx + 1] = uint16_t(sb >> 16);
            t.silu[idx] = ref_bf16(static_cast<float>(x * sig));
        }
    }
    auto make_rope = [](unsigned d, unsigned length, std::vector<uint16_t> &out) {
        out.resize(size_t(length) * 2 * d);
        std::vector<float> rates(d / 2);
        for (unsigned i = 0; i < d; i += 2) {
            const long double denom = std::pow(10000.0L, static_cast<long double>(float(i) / float(d)));
            rates[i / 2] = static_cast<float>(1.0L / static_cast<long double>(static_cast<float>(denom)));
        }
        for (unsigned pos = 0; pos < length; ++pos) {
            uint16_t *row = out.data() + size_t(pos) * 2 * d;
            for (unsigned i = 0; i < d / 2; ++i) {
                const float angle = float(pos) * rates[i];
                row[i] = row[i + d / 2] = ref_bf16(static_cast<float>(std::cos(static_cast<long double>(angle))));
                row[d + i] = row[d + i + d / 2] = ref_bf16(static_cast<float>(std::sin(static_cast<long double>(angle))));
            }
        }
    };
    make_rope(96, 438, t.rope96);
    make_rope(128, 4096, t.rope128);
    return t;
}

void test_tables_and_rowops_bf16_math(const VerifiedTables &tables) {
    if (const char *dir = std::getenv("HALOMESH_RESIDENT_FINAL_DIR"); dir && *dir) {
        auto load_bin = [&](const std::string &path, size_t words) {
            std::ifstream f(path, std::ios::binary | std::ios::ate);
            CHECK(f.good() && size_t(f.tellg()) == words * 2);
            f.seekg(0);
            std::vector<uint16_t> out(words);
            CHECK(bool(f.read(reinterpret_cast<char *>(out.data()), std::streamsize(words * 2))));
            return out;
        };
        const std::string base = std::string(dir) + "/resident/";
        CHECK(load_bin(base + "silu.bf16", 4096) == tables.silu);
        CHECK(load_bin(base + "sigmoid.f32", 8192) == tables.sigmoid);
        CHECK(load_bin(base + "rope96.bf16", 438 * 192) == tables.rope96);
        CHECK(load_bin(base + "rope128.bf16", 4096 * 256) == tables.rope128);
    }

    // Single-rounding LinearBias (1.0 + 2^-8 + 2^-8 = 0x3f81) vs double-rounding Dot (0x3f80).
    Input in{};
    Aux aux{};
    Output out{};
    in.command = {kVersion, Op::LinearBias, 2, 1, 0, {}};
    in.x[0] = ref_bf16(1.0f);
    in.x[1] = in.x[2] = ref_bf16(1.0f / 256.0f);
    aux.y[0] = aux.y[1] = ref_bf16(1.0f);
    hm_rowops(&in, &aux, &out);
    CHECK(out.reply.status == Status::Ok && out.data[0] == 0x3f81u);
    in.command = {kVersion, Op::Dot, 2, 1, 0, {}};
    hm_rowops(&in, &aux, &out);
    CHECK(out.reply.status == Status::Ok && out.data[0] == 0x3f80u);

    // BF16 subnormal SiLU odd-to-even halving & signed zero preservation.
    in = {}; aux = {};
    in.command = {kVersion, Op::Silu, 8, 8, 0, {}};
    std::copy(tables.silu.begin(), tables.silu.end(), aux.y + 4096);
    const uint16_t vals[8] = {0x0000, 0x8000, 0x0001, 0x0002, 0x0003, 0x0005, 0x0007, 0x00ff};
    const uint16_t want[8] = {0x0000, 0x8000, 0x0000, 0x0001, 0x0002, 0x0002, 0x0004, 0x0080};
    std::copy_n(vals, 8, in.x);
    hm_rowops(&in, &aux, &out);
    CHECK(out.reply.status == Status::Ok);
    for (int i = 0; i < 8; ++i) CHECK(out.data[i] == want[i]);

    // Softmax valid-prefix mask with NaN/+Inf tail poison & extreme spread.
    in = {}; aux = {};
    in.command = {kVersion, Op::Softmax, 8, 3, 0, {}};
    in.x[0] = in.x[2] = ref_bf16(100.0f);
    in.x[1] = ref_bf16(-100.0f);
    in.x[3] = 0x7fc0;
    in.x[4] = 0x7f80;
    hm_rowops(&in, &aux, &out);
    CHECK(out.reply.status == Status::Ok && out.data[0] == ref_bf16(0.5f) &&
          out.data[1] == 0 && out.data[2] == ref_bf16(0.5f));
    for (int i = 3; i < 8; ++i) CHECK(out.data[i] == 0);
    in.x[1] = 0x7fc0;
    hm_rowops(&in, &aux, &out);
    CHECK(out.reply.status == Status::NonFinite && out.reply.count == 0);

    // HalfResidual subnormal tie & Argmax -0/+0 first-maximum tie with out-of-width NaN.
    in = {}; aux = {};
    in.command = {kVersion, Op::HalfResidual, 2, 2, 0, {}};
    in.x[0] = ref_bf16(1.0f); aux.y[0] = ref_bf16(3.0f);
    in.x[1] = 0x0000;         aux.y[1] = 0x0003;
    hm_rowops(&in, &aux, &out);
    CHECK(out.reply.status == Status::Ok && out.data[0] == ref_bf16(2.5f) && out.data[1] == 0x0002u);

    in = {}; aux = {};
    in.command = {kVersion, Op::Argmax, 14965, 14965, 0, {}};
    std::fill_n(in.x, 14965, ref_bf16(-4.0f));
    in.x[7] = 0x8000;
    in.x[14964] = 0x0000;
    in.x[14965] = 0x7fc0;
    hm_rowops(&in, &aux, &out);
    CHECK(out.reply.status == Status::Ok && out.reply.argmax_id == 7u);
}

struct SyntheticWeights {
    CohereWeightPlan plan;
    struct Entry { const PlannedTensor *t; uint32_t id, k, n; };
    std::map<std::string_view, Entry> by_name;
    std::array<std::vector<Entry>, kWeightBoCount> by_bo;
    bool inject_neg_bn_var = false;
    bool ctc_target_mode = false;
    std::vector<uint32_t> ctc_frame_targets, lm_token_bias_ids;

    SyntheticWeights() {
        std::string err;
        CHECK(build_cohere_weight_plan(true, plan, err));
        uint32_t id = 1;
        for (const auto *t : resident_tensors(plan)) {
            const uint32_t n = t->rank ? t->shape[0] : 1;
            const uint32_t k = n ? uint32_t(t->bytes / (2ull * n)) : 1;
            Entry e{t, id++, k, n};
            by_name.emplace(t->name, e);
            by_bo[size_t(t->bo)].push_back(e);
        }
        for (auto &vec : by_bo)
            std::sort(vec.begin(), vec.end(),
                      [](const Entry &a, const Entry &b) { return a.t->bo_offset < b.t->bo_offset; });
    }

    static uint32_t hash32(uint32_t a, uint32_t b, uint32_t c) {
        uint32_t x = a * 0x9e3779b1u ^ b * 0x85ebca77u ^ c * 0xc2b2ae3du;
        x ^= x >> 16; x *= 0x7feb352du;
        x ^= x >> 15; x *= 0x846ca68bu;
        return x ^ (x >> 16);
    }

    static bool active_channel(uint32_t idx, uint32_t dim) {
        if (dim <= 32) return true;
        return idx < 8 || idx >= dim - 8 || (idx % 96 == 0) || (idx % 128 == 1);
    }

    uint16_t elem(const Entry &e, size_t flat) const {
        const std::string_view nm = e.t->name;
        if (nm.ends_with(".running_var")) {
            if (inject_neg_bn_var && flat == 7 && nm.find("layers.0.") != std::string_view::npos)
                return ref_bf16(-0.5f);
            return ref_bf16(0.5f + float(hash32(e.id, uint32_t(flat), 1) & 31u) / 32.0f);
        }
        if (nm.ends_with(".running_mean"))
            return ref_bf16((int(hash32(e.id, uint32_t(flat), 2) & 31u) - 16) / 64.0f);
        if (nm.ends_with("norm.weight") || nm.ends_with("norm_conv.weight") ||
            nm.ends_with("norm_self_att.weight") || nm.ends_with("norm_feed_forward1.weight") ||
            nm.ends_with("norm_feed_forward2.weight") || nm.ends_with("batch_norm.weight"))
            return ref_bf16(0.75f + float(hash32(e.id, uint32_t(flat), 3) & 31u) / 64.0f);
        if (nm.ends_with(".bias")) {
            const uint32_t h = hash32(e.id, uint32_t(flat), 4);
            float v = (int(h & 31u) - 16) / 128.0f;
            if (ctc_target_mode && nm == "aux_ctc.heads.8.net.1.bias") {
                v = -1.0f + float(h & 15u) / 256.0f;
                for (uint32_t cid : ctc_frame_targets) if (flat == cid) v = 2.0f;
            }
            return ref_bf16(v);
        }
        if (nm == "transf_decoder._decoder.embedding.token_embedding.weight") {
            const uint32_t tok = uint32_t(flat / 1024), col = uint32_t(flat % 1024);
            if (!active_channel(col, 1024)) return 0;
            float v = (int(hash32(e.id, tok, col) & 31u) - 16) / 64.0f;
            if (ctc_target_mode)
                for (size_t i = 0; i < lm_token_bias_ids.size(); ++i)
                    if (tok == lm_token_bias_ids[i] && col == i) v = 2.5f;
            return ref_bf16(v);
        }
        if (nm.ends_with(".depthwise_conv.weight") ||
            nm == "encoder.pre_encode.conv.0.weight" ||
            nm == "encoder.pre_encode.conv.2.weight" ||
            nm == "encoder.pre_encode.conv.5.weight")
            return ref_bf16((int(hash32(e.id, uint32_t(flat), 5) & 31u) - 16) / 64.0f);
        const uint32_t row = uint32_t(flat / e.k), col = uint32_t(flat % e.k);
        if (!active_channel(col, e.k)) return 0;
        if (e.n > 2048 && !active_channel(row, e.n)) {
            bool special = false;
            if (ctc_target_mode && nm == "aux_ctc.heads.8.net.1.weight")
                for (uint32_t cid : ctc_frame_targets) if (row == cid) special = true;
            if (!special) return 0;
        }
        const float scale = (e.k >= 2048) ? 1.0f / 256.0f : 1.0f / 128.0f;
        return ref_bf16((int(hash32(e.id, row, col) & 31u) - 16) * scale);
    }

    void read_bo(unsigned bo_idx, uint64_t byte_off, std::span<uint16_t> dst) const {
        const auto &vec = by_bo.at(bo_idx);
        auto it = std::upper_bound(vec.begin(), vec.end(), byte_off,
                                   [](uint64_t off, const Entry &e) { return off < e.t->bo_offset; });
        CHECK(it != vec.begin());
        --it;
        CHECK(byte_off >= it->t->bo_offset &&
              byte_off + dst.size_bytes() <= it->t->bo_offset + it->t->bytes);
        const size_t start = size_t((byte_off - it->t->bo_offset) / 2);
        for (size_t i = 0; i < dst.size(); ++i) dst[i] = elem(*it, start + i);
    }

    void gemm(std::string_view wname, std::span<const uint16_t> x, std::span<uint16_t> y,
              bool with_bias) const {
        const Entry &w = by_name.at(wname);
        const Entry *b = with_bias
            ? &by_name.at(std::string(wname.substr(0, wname.size() - 6)) + "bias")
            : nullptr;
        const uint32_t m = uint32_t(x.size() / w.k);
        CHECK(x.size() == size_t(m) * w.k && y.size() == size_t(m) * w.n);
        for (uint16_t xv : x) CHECK(ref_finite(xv));

        std::vector<uint32_t> active_k;
        active_k.reserve(w.k);
        for (uint32_t k = 0; k < w.k; ++k)
            if (wname == "encoder.pre_encode.conv.0.weight" || active_channel(k, w.k))
                active_k.push_back(k);

        std::vector<float> bf(w.n, 0.0f);
        if (b) for (uint32_t j = 0; j < w.n; ++j) bf[j] = ref_f32(elem(*b, j));

        const bool is_lm = (wname == "transf_decoder._decoder.embedding.token_embedding.weight");
        const bool sparse_n = (w.n > 2048) && !is_lm;
        std::vector<uint8_t> row_active;
        if (sparse_n) {
            row_active.assign(w.n, 0);
            for (uint32_t j = 0; j < w.n; ++j) if (active_channel(j, w.n)) row_active[j] = 1;
            if (ctc_target_mode && wname == "aux_ctc.heads.8.net.1.weight")
                for (uint32_t cid : ctc_frame_targets) if (cid < w.n) row_active[cid] = 1;
        }
        std::vector<float> wrow(active_k.size());
        for (uint32_t j = 0; j < w.n; ++j) {
            if (sparse_n && !row_active[j]) {
                const uint16_t bval = b ? ref_bf16(bf[j]) : 0x0000u;
                for (uint32_t i = 0; i < m; ++i) y[size_t(i) * w.n + j] = bval;
                continue;
            }
            for (size_t ak = 0; ak < active_k.size(); ++ak)
                wrow[ak] = ref_f32(elem(w, size_t(j) * w.k + active_k[ak]));
            for (uint32_t i = 0; i < m; ++i) {
                float acc = 0.0f;
                const uint16_t *xr = x.data() + size_t(i) * w.k;
                for (size_t ak = 0; ak < active_k.size(); ++ak)
                    acc += ref_f32(xr[active_k[ak]]) * wrow[ak];
                if (b) acc += bf[j];
                y[size_t(i) * w.n + j] = ref_bf16(acc);
            }
        }
    }
};

struct CapturedIntermediates {
    std::vector<uint16_t> pre_encode_out, layer8_hidden, enc_final_norm, enc_bridge;
    std::array<std::vector<uint16_t>, 4> cross_k_raw, cross_v;
    std::vector<uint16_t> dec_final_norm, dec_logits;
};

struct RealMathTransport final : RowTransport {
    const SyntheticWeights &weights;
    ResidentBos bos{1, 2, 3, 4, 0};
    bool inject_nonfinite_bias = false, inject_nonfinite_unbiased = false;
    size_t bias_calls = 0, unbiased_calls = 0, row_calls = 0;
    CapturedIntermediates *capture = nullptr;

    explicit RealMathTransport(const SyntheticWeights &w) : weights(w) {}

    hm_audio_status_t read(uint64_t handle, uint64_t byte_offset, std::span<uint16_t> dst,
                           std::string &err) override {
        for (unsigned i = 0; i < 4; ++i) {
            if (bos[i] == handle) {
                weights.read_bo(i, byte_offset, dst);
                return HM_AUDIO_OK;
            }
        }
        err = "unknown canonical BO handle";
        return HM_AUDIO_ERR_INVALID;
    }

    hm_audio_status_t project_bias(std::string_view name, std::span<const uint16_t> x,
                                   std::span<uint16_t> y, std::string &err) override {
        ++bias_calls;
        for (uint16_t v : x) if (!ref_finite(v)) { err = "non-finite input"; return HM_AUDIO_ERR_BACKEND; }
        weights.gemm(name, x, y, true);
        if (inject_nonfinite_bias) y[0] = 0x7fc0;
        if (capture) {
            if (name == "encoder.pre_encode.out.weight") capture->pre_encode_out.assign(y.begin(), y.end());
            else if (name == "aux_ctc.heads.8.net.1.weight") capture->layer8_hidden.assign(x.begin(), x.end());
        }
        return HM_AUDIO_OK;
    }

    hm_audio_status_t submit(const Input &in, const Aux &aux, Output &out, std::string &) override {
        ++row_calls;
        hm_rowops(&in, &aux, &out);
        return HM_AUDIO_OK;
    }

    graph::Chunk::Project make_project() {
        return [this](std::string_view name, const OperationBudgetRequest &, uint32_t m,
                      std::span<const uint16_t> x, std::vector<uint16_t> &out,
                      std::string &err) -> hm_audio_status_t {
            ++unbiased_calls;
            for (uint16_t v : x) if (!ref_finite(v)) { err = "non-finite input"; return HM_AUDIO_ERR_BACKEND; }
            const auto &w = weights.by_name.at(name);
            out.resize(size_t(m) * w.n);
            weights.gemm(name, x, out, false);
            if (inject_nonfinite_unbiased) out[0] = 0x7f80;
            if (capture) {
                if (name == "transf_decoder._decoder.encoder_bridge.weight") {
                    capture->enc_final_norm.assign(x.begin(), x.end());
                    capture->enc_bridge = out;
                } else if (name == "transf_decoder._decoder.embedding.token_embedding.weight") {
                    capture->dec_final_norm.assign(x.begin(), x.end());
                    capture->dec_logits = out;
                } else if (name.find(".cross_attention.k_proj.weight") != std::string_view::npos) {
                    const unsigned l = unsigned(name[31] - '0');
                    capture->cross_k_raw[l] = out;
                } else if (name.find(".cross_attention.v_proj.weight") != std::string_view::npos) {
                    const unsigned l = unsigned(name[31] - '0');
                    capture->cross_v[l] = out;
                }
            }
            return HM_AUDIO_OK;
        };
    }
};

struct RefModel {
    const SyntheticWeights &w;
    const VerifiedTables &tables;
    uint32_t enc_frames = 0;
    std::array<std::vector<uint16_t>, 4> cross_k, cross_v, self_k, self_v;
    CapturedIntermediates inter;

    RefModel(const SyntheticWeights &weights, const VerifiedTables &tbl) : w(weights), tables(tbl) {}

    std::vector<uint16_t> read_tensor(std::string_view name) const {
        const auto &e = w.by_name.at(name);
        std::vector<uint16_t> out(e.t->bytes / 2);
        for (size_t i = 0; i < out.size(); ++i) out[i] = w.elem(e, i);
        return out;
    }

    static uint16_t ref_silu(uint16_t x, const std::vector<uint16_t> &lut) {
        const unsigned a = x & 0x7fffu;
        if (a >= 0x4300u) return (x & 0x8000u) ? 0x8000u : x;
        if (a >= 0x3b00u) return lut[((x >> 15) << 11) + (a - 0x3b00u)];
        if (a < 256u) return uint16_t((x & 0x8000u) | ((a + ((a >> 1) & 1u)) >> 1));
        return uint16_t(x - 128u);
    }

    static float ref_sigmoid(uint16_t x, const std::vector<uint16_t> &lut) {
        const unsigned a = x & 0x7fffu;
        if (a >= 0x4300u) return (x >> 15) ? 0.0f : 1.0f;
        if (a >= 0x3b00u) {
            const unsigned idx = 2u * (((x >> 15) << 11) + (a - 0x3b00u));
            return std::bit_cast<float>(uint32_t(lut[idx]) | (uint32_t(lut[idx + 1]) << 16));
        }
        return static_cast<float>(1.0L / (1.0L + std::exp(-static_cast<long double>(ref_f32(x)))));
    }

    std::vector<uint16_t> rms_norm(const std::vector<uint16_t> &x, unsigned width,
                                   std::string_view gname) const {
        const auto g = read_tensor(gname);
        std::vector<uint16_t> y(x.size());
        for (size_t off = 0; off < x.size(); off += width) {
            float sum = 0.0f;
            for (unsigned i = 0; i < width; ++i) {
                const float v = ref_f32(x[off + i]);
                sum += v * v;
            }
            const float scale = static_cast<float>(
                1.0L / std::sqrt(static_cast<long double>(sum / float(width) + 2.44140625e-10f)));
            for (unsigned i = 0; i < width; ++i)
                y[off + i] = ref_bf16(ref_f32(ref_bf16(ref_f32(x[off + i]) * scale)) * ref_f32(g[i]));
        }
        return y;
    }

    std::vector<uint16_t> linear(std::string_view base, const std::vector<uint16_t> &x, bool bias) const {
        const std::string wname = std::string(base) + ".weight";
        const auto &e = w.by_name.at(wname);
        std::vector<uint16_t> y((x.size() / e.k) * e.n);
        w.gemm(wname, x, y, bias);
        return y;
    }

    void rope_inplace(std::vector<uint16_t> &x, unsigned d, unsigned heads, unsigned start) const {
        const auto &tbl = (d == 96) ? tables.rope96 : tables.rope128;
        const size_t stride = size_t(d) * heads;
        std::vector<uint16_t> orig(d);
        for (size_t t = 0; t < x.size() / stride; ++t) {
            const uint16_t *row = tbl.data() + (start + t) * 2 * d;
            for (unsigned h = 0; h < heads; ++h) {
                uint16_t *vec = x.data() + t * stride + h * d;
                std::copy_n(vec, d, orig.begin());
                for (unsigned i = 0; i < d; ++i) {
                    const float rot = (i < d / 2) ? -ref_f32(orig[i + d / 2]) : ref_f32(orig[i - d / 2]);
                    vec[i] = ref_bf16(ref_f32(ref_bf16(ref_f32(orig[i]) * ref_f32(row[i]))) +
                                      ref_f32(ref_bf16(rot * ref_f32(row[d + i]))));
                }
            }
        }
    }

    std::vector<uint16_t> attend(const std::vector<uint16_t> &q, const std::vector<uint16_t> &k,
                                 const std::vector<uint16_t> &v, unsigned d, unsigned kv_heads,
                                 bool causal) const {
        const unsigned q_stride = 8 * d, kv_stride = kv_heads * d;
        const unsigned m = uint32_t(q.size() / q_stride), n = uint32_t(k.size() / kv_stride);
        const float inv_sqrt = (d == 96) ? 0x1.a20bd8p-4f : 0x1.6a09e6p-4f;
        std::vector<uint16_t> out(q.size(), 0);
        std::vector<float> kf(size_t(n) * d), vf(size_t(n) * d), qf(d), exps(n), sf(n);
        std::vector<uint16_t> s(n);
        for (unsigned h = 0; h < 8; ++h) {
            const unsigned kv = (h / (8 / kv_heads)) * d;
            for (unsigned t = 0; t < n; ++t) {
                for (unsigned u = 0; u < d; ++u) {
                    kf[size_t(t) * d + u] = ref_f32(k[size_t(t) * kv_stride + kv + u]);
                    vf[size_t(t) * d + u] = ref_f32(v[size_t(t) * kv_stride + kv + u]);
                }
            }
            for (unsigned i = 0; i < m; ++i) {
                const unsigned len = causal ? (n - m + i + 1) : n;
                for (unsigned u = 0; u < d; ++u) qf[u] = ref_f32(q[size_t(i) * q_stride + h * d + u]);
                for (unsigned t = 0; t < len; ++t) {
                    float dot = 0.0f;
                    const float *kr = kf.data() + size_t(t) * d;
                    for (unsigned u = 0; u < d; ++u) dot += qf[u] * kr[u];
                    s[t] = ref_bf16(ref_f32(ref_bf16(dot)) * inv_sqrt);
                }
                float mx = ref_f32(s[0]);
                for (unsigned t = 1; t < len; ++t) mx = std::max(mx, ref_f32(s[t]));
                float denom = 0.0f;
                for (unsigned t = 0; t < len; ++t) {
                    const float diff = mx - ref_f32(s[t]);
                    exps[t] = (diff >= 104.0f) ? 0.0f
                              : (diff <= 0x1p-25f) ? 1.0f
                              : static_cast<float>(std::exp(-static_cast<long double>(diff)));
                    denom += exps[t];
                }
                const float inv_denom = 1.0f / denom;
                for (unsigned t = 0; t < len; ++t) sf[t] = ref_f32(ref_bf16(exps[t] * inv_denom));
                for (unsigned u = 0; u < d; ++u) {
                    float acc = 0.0f;
                    for (unsigned t = 0; t < len; ++t) acc += sf[t] * vf[size_t(t) * d + u];
                    out[size_t(i) * q_stride + h * d + u] = ref_bf16(acc);
                }
            }
        }
        return out;
    }

    void ffn(std::vector<uint16_t> &x, const std::string &norm, const std::string &name, bool enc) const {
        auto a = rms_norm(x, enc ? 768 : 1024, norm + ".weight");
        auto gate = linear(name + ".gate_proj", a, enc);
        auto up = linear(name + ".up_proj", a, enc);
        for (size_t i = 0; i < gate.size(); ++i)
            gate[i] = ref_bf16(ref_f32(ref_silu(gate[i], tables.silu)) * ref_f32(up[i]));
        auto down = linear(name + ".down_proj", gate, enc);
        for (size_t i = 0; i < x.size(); ++i)
            x[i] = ref_bf16(ref_f32(x[i]) + ref_f32(enc ? ref_bf16(0.5f * ref_f32(down[i])) : down[i]));
    }

    static uint32_t argmax_row(const uint16_t *row, unsigned width) {
        auto ord = [](uint16_t b) -> uint32_t {
            if (!(b & 0x7fffu)) return 0x8000u;
            return (b >> 15) ? (0xffffu - b) : (b + 0x8000u);
        };
        uint32_t best = 0;
        for (uint32_t i = 1; i < width; ++i) if (ord(row[i]) > ord(row[best])) best = i;
        return best;
    }

    std::vector<uint32_t> encode(const std::vector<uint16_t> &mel_valid, uint32_t valid_frames) {
        unsigned time = valid_frames, freq = 128, ch = 1;
        std::vector<uint16_t> cur = mel_valid;
        for (unsigned stage : {0u, 2u, 5u}) {
            const std::string base = "encoder.pre_encode.conv." + std::to_string(stage);
            const auto wt = read_tensor(base + ".weight"), bs = read_tensor(base + ".bias");
            const unsigned t2 = (time + 1) / 2, f2 = freq / 2;
            std::vector<uint16_t> dst(size_t(t2) * f2 * 256, 0);
            for (unsigned t = 0; t < t2; ++t) {
                for (unsigned f = 0; f < f2; ++f) {
                    for (unsigned c = 0; c < 256; ++c) {
                        float acc = 0.0f;
                        for (int tap = 0; tap < 9; ++tap) {
                            const int a = 2 * int(t) + tap / 3 - 1, z = 2 * int(f) + tap % 3 - 1;
                            if (a < 0 || z < 0 || unsigned(a) >= time || unsigned(z) >= freq) continue;
                            const uint16_t xv = (stage == 0)
                                ? cur[size_t(a) * freq + size_t(z)]
                                : cur[(size_t(a) * freq + size_t(z)) * 256 + c];
                            acc += ref_f32(xv) * ref_f32(wt[c * 9 + tap]);
                        }
                        dst[(size_t(t) * f2 + f) * 256 + c] = ref_bf16(acc + ref_f32(bs[c]));
                    }
                }
            }
            if (stage) dst = linear("encoder.pre_encode.conv." + std::to_string(stage + 1), dst, true);
            for (auto &v : dst) v = ref_silu(v, tables.silu);
            time = t2; freq = f2; ch = 256;
            cur = std::move(dst);
        }
        enc_frames = time;
        std::vector<uint16_t> flat(cur.size());
        for (unsigned t = 0; t < time; ++t)
            for (unsigned f = 0; f < freq; ++f)
                for (unsigned c = 0; c < ch; ++c)
                    flat[(t * ch + c) * freq + f] = cur[(t * freq + f) * ch + c];
        auto x = linear("encoder.pre_encode.out", flat, true);
        inter.pre_encode_out = x;

        std::vector<uint32_t> ctc_ids(enc_frames);
        for (unsigned l = 0; l < 24; ++l) {
            const std::string p = "encoder.layers." + std::to_string(l) + ".";
            ffn(x, p + "norm_feed_forward1", p + "feed_forward1", true);
            auto a = rms_norm(x, 768, p + "norm_self_att.weight");
            auto q = rms_norm(linear(p + "self_attn.linear_q", a, false), 96, p + "self_attn.q_norm.weight");
            auto k = rms_norm(linear(p + "self_attn.linear_k", a, false), 96, p + "self_attn.k_norm.weight");
            auto v = linear(p + "self_attn.linear_v", a, false);
            rope_inplace(q, 96, 8, 0);
            rope_inplace(k, 96, 8, 0);
            auto att_out = linear(p + "self_attn.linear_out", attend(q, k, v, 96, 8, false), true);
            for (size_t i = 0; i < x.size(); ++i) x[i] = ref_bf16(ref_f32(x[i]) + ref_f32(att_out[i]));

            auto both = linear(p + "conv.pointwise_conv1", rms_norm(x, 768, p + "norm_conv.weight"), true);
            std::vector<uint16_t> glu(x.size()), conv_out(x.size());
            for (unsigned t = 0; t < enc_frames; ++t)
                for (unsigned c = 0; c < 768; ++c)
                    glu[t * 768 + c] = ref_bf16(ref_f32(both[t * 1536 + c]) *
                                                ref_sigmoid(both[t * 1536 + 768 + c], tables.sigmoid));
            const auto dw = read_tensor(p + "conv.depthwise_conv.weight"),
                       db = read_tensor(p + "conv.depthwise_conv.bias"),
                       bg = read_tensor(p + "conv.batch_norm.weight"),
                       bb = read_tensor(p + "conv.batch_norm.bias"),
                       bm = read_tensor(p + "conv.batch_norm.running_mean"),
                       bv = read_tensor(p + "conv.batch_norm.running_var");
            for (unsigned t = 0; t < enc_frames; ++t) {
                for (unsigned c = 0; c < 768; ++c) {
                    float acc = 0.0f;
                    for (int tap = 0; tap < 9; ++tap) {
                        const int st = int(t) + tap - 4;
                        if (st >= 0 && unsigned(st) < enc_frames)
                            acc += ref_f32(glu[size_t(st) * 768 + c]) * ref_f32(dw[c * 9 + tap]);
                    }
                    const float inv = static_cast<float>(
                        1.0L / std::sqrt(static_cast<long double>(ref_f32(bv[c]) + 1e-5f)));
                    const float bn = (ref_f32(ref_bf16(acc + ref_f32(db[c]))) - ref_f32(bm[c])) *
                                         inv * ref_f32(bg[c]) + ref_f32(bb[c]);
                    conv_out[t * 768 + c] = ref_silu(ref_bf16(bn), tables.silu);
                }
            }
            auto pw2 = linear(p + "conv.pointwise_conv2", conv_out, true);
            for (size_t i = 0; i < x.size(); ++i) x[i] = ref_bf16(ref_f32(x[i]) + ref_f32(pw2[i]));
            ffn(x, p + "norm_feed_forward2", p + "feed_forward2", true);

            if (l == 8) {
                inter.layer8_hidden = x;
                auto logits = linear("aux_ctc.heads.8.net.1", x, true);
                for (unsigned t = 0; t < enc_frames; ++t)
                    ctc_ids[t] = argmax_row(logits.data() + size_t(t) * 14965, 14965);
            }
        }
        x = rms_norm(x, 768, "encoder.final_norm.weight");
        inter.enc_final_norm = x;
        auto bridge = linear("transf_decoder._decoder.encoder_bridge", x, false);
        inter.enc_bridge = bridge;
        for (unsigned l = 0; l < 4; ++l) {
            const std::string p = "transf_decoder._decoder.layers." + std::to_string(l) + ".cross_attention.";
            inter.cross_k_raw[l] = linear(p + "k_proj", bridge, false);
            cross_k[l] = rms_norm(inter.cross_k_raw[l], 128, p + "k_norm.weight");
            cross_v[l] = linear(p + "v_proj", bridge, false);
            inter.cross_v[l] = cross_v[l];
            self_k[l].clear();
            self_v[l].clear();
        }
        return ctc_ids;
    }

    std::vector<uint32_t> decode(uint32_t start, std::span<const uint32_t> tokens) {
        const size_t m = tokens.size();
        const auto &emb = w.by_name.at("transf_decoder._decoder.embedding.token_embedding.weight");
        std::vector<uint16_t> x(m * 1024);
        for (size_t i = 0; i < m; ++i)
            for (unsigned c = 0; c < 1024; ++c)
                x[i * 1024 + c] = w.elem(emb, size_t(tokens[i]) * 1024 + c);
        for (unsigned l = 0; l < 4; ++l) {
            const std::string p = "transf_decoder._decoder.layers." + std::to_string(l) + ".";
            auto a = rms_norm(x, 1024, p + "self_norm.weight");
            auto q = rms_norm(linear(p + "self_attention.q_proj", a, false), 128, p + "self_attention.q_norm.weight");
            auto k = rms_norm(linear(p + "self_attention.k_proj", a, false), 128, p + "self_attention.k_norm.weight");
            auto v = linear(p + "self_attention.v_proj", a, false);
            rope_inplace(q, 128, 8, start);
            rope_inplace(k, 128, 4, start);
            self_k[l].resize((start + m) * 512);
            self_v[l].resize((start + m) * 512);
            std::copy(k.begin(), k.end(), self_k[l].begin() + start * 512);
            std::copy(v.begin(), v.end(), self_v[l].begin() + start * 512);
            auto o = linear(p + "self_attention.o_proj", attend(q, self_k[l], self_v[l], 128, 4, true), false);
            for (size_t i = 0; i < x.size(); ++i) x[i] = ref_bf16(ref_f32(x[i]) + ref_f32(o[i]));

            a = rms_norm(x, 1024, p + "cross_norm.weight");
            q = rms_norm(linear(p + "cross_attention.q_proj", a, false), 128, p + "cross_attention.q_norm.weight");
            o = linear(p + "cross_attention.o_proj", attend(q, cross_k[l], cross_v[l], 128, 8, false), false);
            for (size_t i = 0; i < x.size(); ++i) x[i] = ref_bf16(ref_f32(x[i]) + ref_f32(o[i]));
            ffn(x, p + "ffn_norm", p + "ffn", false);
        }
        x = rms_norm(x, 1024, "transf_decoder._decoder.final_norm.weight");
        inter.dec_final_norm = x;
        inter.dec_logits = linear("transf_decoder._decoder.embedding.token_embedding", x, false);
        std::vector<uint32_t> ids(m);
        for (size_t i = 0; i < m; ++i) ids[i] = argmax_row(inter.dec_logits.data() + i * 16384, 16384);
        return ids;
    }
};

std::vector<uint16_t> make_mel(uint32_t valid_frames, uint32_t seed) {
    std::vector<uint16_t> mel(size_t(valid_frames) * 128);
    for (size_t i = 0; i < mel.size(); ++i)
        mel[i] = ref_bf16((int(SyntheticWeights::hash32(seed, uint32_t(i), 99) & 63u) - 32) / 16.0f);
    return mel;
}

void verify_intermediates(const CapturedIntermediates &got, const CapturedIntermediates &ref,
                          bool check_dec) {
    CHECK(got.pre_encode_out == ref.pre_encode_out);
    CHECK(got.layer8_hidden == ref.layer8_hidden);
    CHECK(got.enc_final_norm == ref.enc_final_norm);
    CHECK(got.enc_bridge == ref.enc_bridge);
    for (unsigned l = 0; l < 4; ++l) {
        CHECK(got.cross_k_raw[l] == ref.cross_k_raw[l]);
        CHECK(got.cross_v[l] == ref.cross_v[l]);
    }
    if (check_dec) {
        CHECK(got.dec_final_norm == ref.dec_final_norm);
        CHECK(got.dec_logits == ref.dec_logits);
    }
}

void test_graph_end_to_end_math_parity(const VerifiedTables &tables) {
    SyntheticWeights sw;
    std::unique_ptr<void, decltype(&std::free)> mem(
        std::aligned_alloc(64, kActivationKvRingBytes), std::free);
    CHECK(mem);
    GraphRing ring({static_cast<uint16_t *>(mem.get()), kActivationKvRingBytes / 2});

    GemmBank fused_bank, rowops_bank;
    std::string err;
    CHECK(plan_bias_pairs(sw.plan, fused_bank.fused, err));

    // 1. Odd lengths + full 35s (valid_frames=3500 -> T_enc=438, bucket 5) real shapes,
    // masked-tail NaN/+Inf poison, unfused vs fused parity, and full intermediate checks.
    for (uint32_t valid_frames : {1u, 3u, 5u, 9u, 17u, 3500u}) {
        BucketSelection sel{};
        CHECK(select_bucket(valid_frames + 1, valid_frames, 64, sel, err));
        if (valid_frames == 3500u) CHECK(sel.bucket.index == 5u && sel.valid_enc_frames == 438u);
        const auto valid_mel = make_mel(valid_frames, 100 + valid_frames);

        RefModel ref(sw, tables);
        const auto ref_ctc = ref.encode(valid_mel, valid_frames);
        CHECK(ref_ctc.size() == sel.valid_enc_frames);
        const std::array<uint32_t, 6> prompt{0, 1, 2, 4, 5, 7};
        const auto ref_p = ref.decode(0, prompt);

        for (bool fused : {true, false}) {
            if (!fused && valid_frames != 1) continue;
            std::vector<uint16_t> padded_mel(size_t(sel.bucket.mel_frames_cap) * 128, 0x7fc0);
            std::copy(valid_mel.begin(), valid_mel.end(), padded_mel.begin());
            padded_mel[size_t(valid_frames) * 128] = 0x7f80;
            if (padded_mel.size() > size_t(valid_frames) * 128 + 1)
                padded_mel[size_t(valid_frames) * 128 + 1] = 0x4300;

            RealMathTransport transport(sw);
            CapturedIntermediates captured;
            transport.capture = &captured;
            auto lease = ring.acquire();
            CHECK(lease);
            graph::Chunk chunk(sw.plan, fused ? fused_bank : rowops_bank, transport.bos,
                               std::move(lease), transport, tables.view(), transport.make_project());
            std::vector<uint32_t> got_ctc(sel.valid_enc_frames, kInvalidTokenId);
            CHECK(chunk.encode(sel, padded_mel, got_ctc, err) == HM_AUDIO_OK);
            CHECK(got_ctc == ref_ctc);

            std::array<uint32_t, 6> got_p{};
            CHECK(chunk.decode(0, prompt, got_p, err) == HM_AUDIO_OK);
            CHECK(std::equal(got_p.begin(), got_p.end(), ref_p.begin()));
            if (fused) verify_intermediates(captured, ref.inter, true);

            // Causal masking & speculative KV rollback on both T_enc=3 (17) and 35s T_enc=438 (3500).
            if (fused && (valid_frames == 17u || valid_frames == 3500u)) {
                const std::array<uint32_t, 8> bad_spec{ref_p[5], 100, 200, 300, 400, 500, 600, 700};
                std::array<uint32_t, 8> spec_out{};
                CHECK(chunk.decode(6, bad_spec, spec_out, err) == HM_AUDIO_OK);
                const uint32_t t0 = ref_p[5];
                const auto ref_s0 = ref.decode(6, std::span(&t0, 1));
                CHECK(spec_out[0] == ref_s0[0]);

                const std::array<uint32_t, 2> clean_pair{ref_s0[0], 12u};
                std::array<uint32_t, 2> rolled_out{};
                CHECK(chunk.decode(7, clean_pair, rolled_out, err) == HM_AUDIO_OK);
                const auto ref_s1 = ref.decode(7, std::span(&clean_pair[0], 1));
                const auto ref_s2 = ref.decode(8, std::span(&clean_pair[1], 1));
                CHECK(rolled_out[0] == ref_s1[0] && rolled_out[1] == ref_s2[0]);
                CHECK(std::equal(ref.inter.dec_logits.begin(), ref.inter.dec_logits.end(),
                                 captured.dec_logits.begin() + 16384));
            }
        }
    }
    std::printf("35s (438-frame) + odd-length BF16 graph & intermediate parity: 0-ULP exact\n");

    // 2. True bidirectional encoder check: mutating mel frame 16 alters enc frame 0 Cross-KV.
    {
        const auto mel_a = make_mel(17, 777);
        auto mel_b = mel_a;
        for (size_t c = 0; c < 128; ++c) mel_b[16 * 128 + c] = ref_bf16(-ref_f32(mel_b[16 * 128 + c]) + 1.5f);
        RefModel ref_a(sw, tables), ref_b(sw, tables);
        ref_a.encode(mel_a, 17);
        ref_b.encode(mel_b, 17);
        CHECK(!std::equal(ref_a.cross_k[0].begin(), ref_a.cross_k[0].begin() + 1024, ref_b.cross_k[0].begin()));
    }

    // 3. Forced rejection / fail-closed negative checks.
    BucketSelection sel{};
    CHECK(select_bucket(10, 9, 64, sel, err));
    std::vector<uint16_t> padded_mel(size_t(sel.bucket.mel_frames_cap) * 128, 0);
    const auto vm = make_mel(9, 321);
    std::copy(vm.begin(), vm.end(), padded_mel.begin());

    for (bool fused : {true, false}) {
        for (uint16_t bad_bits : {uint16_t(0x7fc0), uint16_t(0x7f80), uint16_t(0xff80)}) {
            auto bad_mel = padded_mel;
            bad_mel[4 * 128 + 13] = bad_bits;
            RealMathTransport transport(sw);
            auto lease = ring.acquire();
            CHECK(lease);
            graph::Chunk chunk(sw.plan, fused ? fused_bank : rowops_bank, transport.bos,
                               std::move(lease), transport, tables.view(), transport.make_project());
            std::vector<uint32_t> ctc(sel.valid_enc_frames);
            CHECK(chunk.encode(sel, bad_mel, ctc, err) == HM_AUDIO_ERR_INVALID);
            CHECK(!transport.bias_calls && !transport.unbiased_calls && !transport.row_calls);
        }
    }
    for (bool inject_bias : {true, false}) {
        RealMathTransport transport(sw);
        transport.inject_nonfinite_bias = inject_bias;
        transport.inject_nonfinite_unbiased = !inject_bias;
        auto lease = ring.acquire();
        CHECK(lease);
        graph::Chunk chunk(sw.plan, fused_bank, transport.bos, std::move(lease), transport,
                           tables.view(), transport.make_project());
        std::vector<uint32_t> ctc(sel.valid_enc_frames);
        CHECK(chunk.encode(sel, padded_mel, ctc, err) == HM_AUDIO_ERR_BACKEND);
        CHECK(inject_bias ? transport.bias_calls == 1 : transport.unbiased_calls == 1);
    }
    {
        SyntheticWeights bad_bn;
        bad_bn.inject_neg_bn_var = true;
        RealMathTransport transport(bad_bn);
        auto lease = ring.acquire();
        CHECK(lease);
        graph::Chunk chunk(bad_bn.plan, fused_bank, transport.bos, std::move(lease), transport,
                           tables.view(), transport.make_project());
        std::vector<uint32_t> ctc(sel.valid_enc_frames);
        CHECK(chunk.encode(sel, padded_mel, ctc, err) == HM_AUDIO_ERR_BACKEND);
        uint32_t tok = 1, out_tok = 0;
        CHECK(chunk.decode(0, {&tok, 1}, {&out_tok, 1}, err) == HM_AUDIO_ERR_INVALID);
    }
}

void test_ctc_resync_and_session_parity(const VerifiedTables &tables) {
    char tmpl[] = "/tmp/hm_xdna2_math_tok_XXXXXX";
    char *mk = ::mkdtemp(tmpl);
    CHECK(mk != nullptr);
    const std::string dir(mk);
    struct Cleanup {
        std::string d;
        ~Cleanup() { std::error_code ec; std::filesystem::remove_all(d, ec); }
    } cleanup{dir};

    std::ofstream(dir + "/processor_config.json")
        << R"({"prompt_slots":{"language":{"values":["en","fr"],"auto":"en"}}})";
    std::filesystem::create_directory(dir + "/alignment_tokenizer");
    std::ofstream(dir + "/alignment_tokenizer/tokenizer.json")
        << R"({"model":{"vocab":{"▁cat":20,"▁dog":21,"▁fish":22,"▁bird":23,"▁tree":24,)"
        << R"("▁mr":25,"▁smith":26,"▁went":27,"▁home":28,"▁i":29,"▁um":30,"▁uh":31,)"
        << R"("▁hey":32,"▁dont":33,"▁think":34,"▁we":35,"▁should":36,"▁deploy":37,)"
        << R"("▁that":38,"▁change":39,"▁today":40,"▁go":41,"▁now":42}}})";
    {
        std::ofstream vocab(dir + "/tokenizer.json");
        vocab << R"({"model":{"vocab":{"▁":0,"<|startofcontext|>":1,"<|startoftranscript|>":2,)"
              << R"("<|endoftext|>":3,"<|pnc|>":4,"<|verbatim|>":5,"<|clean|>":6,)"
              << R"("<|en|>":7,"<|fr|>":8,"v9":9,)"
              << R"("▁cat":10,"▁Cat":11,"▁cats":12,"▁Cats":13,"▁dog":14,"▁fish":15,)"
              << R"("▁bird":16,"▁tree":17,"▁mr":18,"▁mister":19,"▁smith":20,)"
              << R"("▁went":21,"▁home":22,"▁i":23,"▁I":24,"▁um":25,"▁uh":26,)"
              << R"(",":27,".":28,"▁hey":29,"▁Hey":30,"▁don":31,"'":32,"t":33,"▁dont":34,)"
              << R"("▁think":35,"▁we":36,"▁should":37,"▁deploy":38,"▁that":39,)"
              << R"("▁change":40,"▁today":41,"▁go":42,"▁Go":43,"▁goes":44,"▁now":45)";
        for (unsigned i = 46; i < kDecoderVocabSize; ++i) vocab << ",\"v" << i << "\":" << i;
        vocab << R"(}},"added_tokens":[{"id":1,"special":true},{"id":2,"special":true},)"
              << R"({"id":3,"special":true},{"id":4,"special":true},{"id":5,"special":true},)"
              << R"({"id":6,"special":true},{"id":7,"special":true},{"id":8,"special":true}]})";
    }

    CohereTokenizer tok;
    std::string err;
    CHECK(tok.load(dir, err));

    auto run_causal_sim = [&](const std::vector<uint32_t> &target, const CtcDraftSequence &draft,
                              CtcSpecConfig cfg, uint32_t &passes, bool &still_on) {
        CtcSpecSession sess(cfg);
        std::vector<uint32_t> emitted;
        uint32_t kv = 6;
        size_t pos = 0;
        while (pos < target.size()) {
            std::vector<uint32_t> prop;
            sess.propose_draft(draft, tok, prop);
            std::vector<uint32_t> out(prop.size() + 1, tok.eos_token_id());
            out[0] = target[pos];
            bool ok = true;
            for (size_t j = 0; j < prop.size(); ++j) {
                if (ok && target[pos + j] != tok.eos_token_id() && prop[j] == target[pos + j])
                    out[j + 1] = (pos + j + 1 < target.size()) ? target[pos + j + 1] : tok.eos_token_id();
                else { ok = false; out[j + 1] = 999u; }
            }
            CtcVerifyResult vr;
            CHECK(sess.verify_greedy_step(prop, out.data(), out.size(), kv, tok, vr, err));
            CHECK(vr.kv_len_after == kv + vr.emitted_tokens.size());
            kv = vr.kv_len_after;
            for (uint32_t id : vr.emitted_tokens) emitted.push_back(id);
            pos += vr.emitted_tokens.size();
            if (vr.hit_eos) break;
        }
        passes = sess.total_passes();
        still_on = sess.spec_enabled();
        return emitted;
    };

    // B2 cross-check 1: exact B2 contraction+punctuation sentence
    // "Hey, I don't think we should deploy that change today." vs CTC "hey i dont think..."
    {
        const std::vector<uint32_t> ctc_ids = {29, 23, 34, 35, 36, 37, 38, 39, 40, 41};
        const std::vector<uint32_t> target = {30, 27, 24, 31, 32, 33, 35, 36, 37, 38, 39, 40, 41, 28, 3};
        CtcDraftSequence draft;
        build_ctc_draft_from_dec_ids(ctc_ids.data(), ctc_ids.size(), tok, draft);
        uint32_t passes = 0; bool on = false;
        CHECK(run_causal_sim(target, draft, CtcSpecConfig{}, passes, on) == target);
        CHECK(passes <= 6u && on); // 15 tokens in <=6 passes (resyncs after "don't" -> "think..today.")
    }

    // B2 cross-check 2: repeated-phrase disambiguation ("Go home, go home, now.") must advance
    // to "now" after second "go home" instead of jumping back to the first "go home"!
    {
        const std::vector<uint32_t> ctc_ids = {42, 22, 42, 22, 45}; // go home go home now
        const std::vector<uint32_t> target = {43, 22, 27, 42, 22, 27, 45, 28, 3};
        CtcDraftSequence draft;
        build_ctc_draft_from_dec_ids(ctc_ids.data(), ctc_ids.size(), tok, draft);
        uint32_t passes = 0; bool on = false;
        CHECK(run_causal_sim(target, draft, CtcSpecConfig{}, passes, on) == target);
        CHECK(passes <= 4u && on);
    }

    // B2 cross-check 3: backward resync on plural ("Cats" vs "cat") & expansion ("mister" vs "mr").
    {
        const std::vector<uint32_t> ctc1 = {10, 14, 15, 16, 17};
        const std::vector<uint32_t> tgt1 = {13, 14, 15, 16, 17, 28, 3};
        CtcDraftSequence d1;
        build_ctc_draft_from_dec_ids(ctc1.data(), ctc1.size(), tok, d1);
        uint32_t p1 = 0; bool on1 = false;
        CHECK(run_causal_sim(tgt1, d1, CtcSpecConfig{}, p1, on1) == tgt1 && p1 <= 5u && on1);

        const std::vector<uint32_t> ctc2 = {18, 20, 21, 22};
        const std::vector<uint32_t> tgt2 = {19, 20, 21, 22, 3};
        CtcDraftSequence d2;
        build_ctc_draft_from_dec_ids(ctc2.data(), ctc2.size(), tok, d2);
        uint32_t p2 = 0; bool on2 = false;
        CHECK(run_causal_sim(tgt2, d2, CtcSpecConfig{}, p2, on2) == tgt2 && p2 <= 3u && on2);
    }

    // B2 cross-check 4: HM_AUDIO_CLEAN dropped fillers ("um", "uh") forward resync + <|nopnc|> & non-EN gating.
    {
        const std::vector<uint32_t> ctc_clean = {25, 29, 26, 23, 35, 36, 37, 38, 39, 40, 41};
        const std::vector<uint32_t> tgt_clean = {30, 27, 24, 35, 36, 37, 38, 39, 40, 41, 28, 3};
        CtcDraftSequence dc;
        build_ctc_draft_from_dec_ids(ctc_clean.data(), ctc_clean.size(), tok, dc);
        uint32_t pc = 0; bool onc = false;
        CHECK(run_causal_sim(tgt_clean, dc, CtcSpecConfig{}, pc, onc) == tgt_clean && pc <= 6u && onc);

        const std::vector<uint32_t> cap_ids = {10, 23, 21, 22}; // cat i went home
        CtcDraftSequence dcap;
        build_ctc_draft_from_dec_ids(cap_ids.data(), cap_ids.size(), tok, dcap);
        CtcSpecConfig nopnc{}; nopnc.pnc_enabled = false;
        std::vector<uint32_t> prop;
        CtcSpecSession(nopnc).propose_draft(dcap, tok, prop);
        CHECK(prop == cap_ids);
        CtcSpecConfig non_en{}; non_en.pnc_enabled = true; non_en.english_cap_i = false;
        CtcSpecSession(non_en).propose_draft(dcap, tok, prop);
        CHECK(prop == (std::vector<uint32_t>{11u, 23u, 21u, 22u})); // "Cat" capped, "i" NOT capped

        // Rolling tau shutoff: sustained 0-accept passes must disable speculation automatically.
        CtcSpecConfig gate_cfg{};
        gate_cfg.min_passes_for_gate = 4;
        gate_cfg.min_rolling_tau = 1.5;
        uint32_t pg = 0; bool ong = true;
        const std::vector<uint32_t> miss_tgt = {15, 16, 17, 18, 19, 3}; // mismatches "cat i went home"
        CHECK(run_causal_sim(miss_tgt, dcap, gate_cfg, pg, ong) == miss_tgt && !ong && pg == 6u);
    }

    // End-to-end real-arithmetic start_chunk + decode_step parity (K=1 AR vs K=8 real CTC vs forced reject).
    SyntheticWeights sw;
    sw.ctc_target_mode = true;
    sw.ctc_frame_targets = {20u, 21u};
    sw.lm_token_bias_ids = {10u, 14u, 15u, 3u};

    std::unique_ptr<void, decltype(&std::free)> mem(
        std::aligned_alloc(64, kActivationKvRingBytes), std::free);
    CHECK(mem);
    GraphRing ring({static_cast<uint16_t *>(mem.get()), kActivationKvRingBytes / 2});
    GemmBank fused_bank;
    CHECK(plan_bias_pairs(sw.plan, fused_bank.fused, err));

    BucketSelection sel{};
    CHECK(select_bucket(10, 9, 16, sel, err));
    const auto valid_mel = make_mel(9, 555);
    std::vector<uint16_t> mel_input(10 * 128, 0x7fc0);
    std::copy(valid_mel.begin(), valid_mel.end(), mel_input.begin());

    struct LocalGraph final : NpuGraph {
        const SyntheticWeights &sw;
        const GemmBank &bank;
        GraphRing &ring;
        RealMathTransport &transport;
        const VerifiedTables &tables;
        LocalGraph(const SyntheticWeights &sw, const GemmBank &bank, GraphRing &ring,
                   RealMathTransport &transport, const VerifiedTables &tables)
            : sw(sw), bank(bank), ring(ring), transport(transport), tables(tables) {}
        std::unique_ptr<NpuChunk> open(std::string &open_err) override {
            auto lease = ring.acquire();
            if (!lease) { open_err = "ring busy"; return {}; }
            return std::make_unique<graph::Chunk>(sw.plan, bank, transport.bos, std::move(lease),
                                                  transport, tables.view(), transport.make_project());
        }
    };

    auto run_session = [&](int mode_kind) -> std::vector<uint32_t> {
        RealMathTransport transport(sw);
        PluginContext ctx;
        CHECK(ctx.tokenizer.load(dir, err));
        ctx.graph = std::make_unique<LocalGraph>(sw, fused_bank, ring, transport, tables);
        SessionState s;
        std::array<uint32_t, 6> prompt{};
        CHECK(ctx.tokenizer.build_prompt_ids("en", HM_AUDIO_VERBATIM, prompt, err));
        s.prompt_ids.assign(prompt.begin(), prompt.end());
        s.max_decoder_tokens = 6;
        CHECK(start_chunk(ctx, s, sel, mel_input.data(), HM_AUDIO_BO_KIND_MEL_BF16, err) == HM_AUDIO_OK);
        CHECK(s.chunk && !s.draft.dec_ids.empty());
        std::vector<uint32_t> emitted;
        for (int step = 0; step < 6 && s.chunk; ++step) {
            std::vector<uint32_t> draft;
            if (mode_kind == 1) s.ctc_spec.propose_draft(s.draft, ctx.tokenizer, draft);
            else if (mode_kind == 2) draft = (step == 0) ? std::vector<uint32_t>{999u, 998u, 997u}
                                                         : std::vector<uint32_t>{888u, 777u};
            const size_t rem = s.max_decoder_tokens - emitted.size();
            if (draft.size() >= rem) draft.resize(rem - 1);
            CtcVerifyResult vr;
            CHECK(decode_step(ctx, s, draft, vr, err) == HM_AUDIO_OK);
            emitted.insert(emitted.end(), vr.emitted_tokens.begin(), vr.emitted_tokens.end());
        }
        return emitted;
    };

    const auto ar_tokens = run_session(0);
    const auto ctc_tokens = run_session(1);
    const auto reject_tokens = run_session(2);
    CHECK(ar_tokens.size() >= 4 && ctc_tokens == ar_tokens && reject_tokens == ar_tokens);
    std::printf("Session real-arithmetic parity: %zu tokens exact across K=1 AR, K=8 CTC-Spec, "
                "and forced rejection\n", ar_tokens.size());
}

} // namespace

int main(int argc, char **argv) {
    CHECK(argc == 1 || argc == 2);
    if (argc == 2) {
        RowPackage package;
        std::string reason;
        if (!load_row_package(argv[1], RowManifest::Fragment, package, reason)) {
            CHECK(package.switches.empty() && package.binary_path.empty());
            std::fprintf(stderr, "%s\n", reason.c_str());
            return 1;
        }
        CHECK(package.switches.size() && package.switches.size() % 4 == 0);
        CHECK(package.rope96.size() == 438 * 192 && package.rope128.size() == 4096 * 256);
    }
    Fake backend;
    RowMachine row(backend);
    std::string err;
    std::array<uint16_t, 96> out{};
    auto cmd = Command{kVersion, Op::RmsNorm, 96, 96, 0, {}};
    for (int fault : {0, 1, 2, 3, 4, 5, 7}) {
        backend.fault = fault;
        row.clear();
        out[0] = 0;
        CHECK((row.run(cmd, out, nullptr, err) == HM_AUDIO_OK) == (fault == 0));
        CHECK(out[0] == (fault ? 0 : 0x3f80));
        row.input.x[16383] = row.aux.y[8191] = 1;
    }
    row.clear();
    CHECK(row.run(cmd, {}, nullptr, err) == HM_AUDIO_ERR_INVALID);
    uint32_t token = 123;
    cmd = {kVersion, Op::Argmax, 14965, 14965, 0, {}};
    backend.fault = 6;
    CHECK(row.run(cmd, {}, &token, err) == HM_AUDIO_ERR_BACKEND && token == 123);
    backend.fault = 0;
    CHECK(row.run(cmd, {}, &token, err) == HM_AUDIO_OK && token == 0);
    CHECK(row.run(cmd, {}, nullptr, err) == HM_AUDIO_ERR_INVALID);

    const auto tables = build_independent_tables();
    test_tables_and_rowops_bf16_math(tables);
    test_graph_end_to_end_math_parity(tables);
    test_ctc_resync_and_session_parity(tables);
    std::printf("xdna2_graph_rows: real-arithmetic BF16 graph parity passed\n");
}
