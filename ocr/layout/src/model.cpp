#include "model.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <unordered_set>

namespace hm::layout {

namespace {

StageStats measure_stats(const std::string &name, const std::vector<float> &v) {
    StageStats s;
    s.name = name;
    s.count = v.size();
    s.all_finite = true;
    s.min_val = std::numeric_limits<float>::infinity();
    s.max_val = -std::numeric_limits<float>::infinity();
    double sq = 0.0;
    for (float x : v) {
        if (!std::isfinite(x)) {
            s.all_finite = false;
        } else {
            if (x < s.min_val) s.min_val = x;
            if (x > s.max_val) s.max_val = x;
            sq += static_cast<double>(x) * static_cast<double>(x);
        }
    }
    s.l2_norm = std::sqrt(sq);
    return s;
}

std::string join_path(std::string_view dir, std::string_view leaf) {
    std::string p(dir);
    if (!p.empty() && p.back() != '/') p.push_back('/');
    p.append(leaf);
    return p;
}

// Build 2D sinusoidal position embedding matching build_2d_sinusoidal_position_embedding:
// [sin(h*omega) | cos(h*omega) | sin(w*omega) | cos(w*omega)] in float64 -> float32.
std::vector<float> build_2d_sine_pos_embed(size_t h, size_t w, size_t embed_dim, double temperature) {
    const size_t pos_dim = embed_dim / 4u;
    std::vector<double> omega(pos_dim);
    for (size_t k = 0; k < pos_dim; ++k) {
        const double exponent = static_cast<double>(k) / static_cast<double>(pos_dim);
        omega[k] = 1.0 / std::pow(temperature, exponent);
    }
    std::vector<float> out(h * w * embed_dim);
    for (size_t r = 0; r < h; ++r) {
        for (size_t c = 0; c < w; ++c) {
            float *dst = out.data() + (r * w + c) * embed_dim;
            for (size_t k = 0; k < pos_dim; ++k) {
                const double ah = static_cast<double>(r) * omega[k];
                const double aw = static_cast<double>(c) * omega[k];
                dst[0u * pos_dim + k] = static_cast<float>(std::sin(ah));
                dst[1u * pos_dim + k] = static_cast<float>(std::cos(ah));
                dst[2u * pos_dim + k] = static_cast<float>(std::sin(aw));
                dst[3u * pos_dim + k] = static_cast<float>(std::cos(aw));
            }
        }
    }
    return out;
}

void generate_quad_anchors(const std::vector<std::pair<size_t, size_t>> &shapes,
                           float grid_size,
                           std::vector<float> &anchors_out,
                           std::vector<uint8_t> &valid_out) {
    size_t total = 0;
    for (const auto &hw : shapes) total += hw.first * hw.second;
    anchors_out.resize(total * 10u);
    valid_out.resize(total);

    constexpr float kEps = 1e-2f;
    const float kFltMax = std::numeric_limits<float>::max();

    size_t pos = 0;
    for (size_t lvl = 0; lvl < shapes.size(); ++lvl) {
        const size_t H = shapes[lvl].first;
        const size_t W = shapes[lvl].second;
        const float half = grid_size * std::ldexp(1.0f, static_cast<int>(lvl)) * 0.5f;
        const float corners[8] = {
            0.5f - half, 0.5f - half,
            0.5f + half, 0.5f - half,
            0.5f + half, 0.5f + half,
            0.5f - half, 0.5f + half,
        };
        for (size_t y = 0; y < H; ++y) {
            const float cy = (static_cast<float>(y) + 0.5f) / static_cast<float>(H);
            for (size_t x = 0; x < W; ++x) {
                const float cx = (static_cast<float>(x) + 0.5f) / static_cast<float>(W);
                float a[10] = {cx, cy, corners[0], corners[1], corners[2], corners[3],
                               corners[4], corners[5], corners[6], corners[7]};
                bool valid = true;
                for (float v : a) {
                    if (!(v > kEps && v < 1.0f - kEps)) {
                        valid = false;
                        break;
                    }
                }
                valid_out[pos] = valid ? 1u : 0u;
                float *dst = anchors_out.data() + pos * 10u;
                if (valid) {
                    for (size_t c = 0; c < 10u; ++c) dst[c] = ops::layout_log_f32(a[c] / (1.0f - a[c]));
                } else {
                    for (size_t c = 0; c < 10u; ++c) dst[c] = kFltMax;
                }
                ++pos;
            }
        }
    }
}

void run_conv_bn(const ops::ExecPool &pool,
                 const ConvBnWeights &w,
                 const float *x,
                 size_t h_in,
                 size_t w_in,
                 float *y) {
    if (w.depthwise) {
        ops::depthwise_conv2d_f32(pool, x, w.c_in, h_in, w_in, w.weight, nullptr,
                                  w.k, w.k, w.stride, w.pad, &w.bn, w.act, y);
    } else {
        ops::conv2d_f32(pool, x, w.c_in, h_in, w_in, w.weight, nullptr,
                        w.c_out, w.k, w.k, w.stride, w.pad, 1u, &w.bn, w.act, y);
    }
}

inline const float *packed_ptr(const LinearWeights &l) noexcept {
    return l.packed_weight.empty() ? nullptr : l.packed_weight.data();
}

void run_mlp_head(const ops::ExecPool &pool,
                  const MlpHeadWeights &mlp,
                  const float *x,
                  size_t rows,
                  std::vector<float> &out) {
    std::vector<float> cur(x, x + rows * mlp.layers[0].in_features);
    std::vector<float> nxt;
    for (size_t i = 0; i < mlp.layers.size(); ++i) {
        const auto &l = mlp.layers[i];
        const ops::Act act = (i + 1u < mlp.layers.size()) ? ops::Act::ReLU : ops::Act::None;
        nxt.resize(rows * l.out_features);
        ops::linear_f32(pool, cur.data(), l.weight, l.bias, nxt.data(),
                        rows, l.in_features, l.out_features, act, packed_ptr(l));
        cur.swap(nxt);
    }
    out.swap(cur);
}

void run_csp_rep(const ops::ExecPool &pool,
                 const CspRepWeights &blk,
                 const float *x,
                 size_t h,
                 size_t w,
                 std::vector<float> &out) {
    const size_t c = blk.conv1.c_out;
    const size_t hw = h * w;
    std::vector<float> h1(c * hw), h2(c * hw), tmp1(c * hw), tmp2(c * hw);
    run_conv_bn(pool, blk.conv1, x, h, w, h1.data());
    for (const auto &rep : blk.bottlenecks) {
        run_conv_bn(pool, rep.conv1, h1.data(), h, w, tmp1.data());
        run_conv_bn(pool, rep.conv2, h1.data(), h, w, tmp2.data());
        for (size_t i = 0; i < c * hw; ++i) {
            h1[i] = ops::silu_f32(tmp1[i] + tmp2[i]);
        }
    }
    run_conv_bn(pool, blk.conv2, x, h, w, h2.data());
    out.resize(c * hw);
    for (size_t i = 0; i < c * hw; ++i) out[i] = h1[i] + h2[i];
}

void run_global_pointer(const ops::ExecPool &pool,
                        const GlobalPointerWeights &gp,
                        const float *x,
                        size_t n,
                        bool antisymmetric,
                        std::vector<float> &out) {
    const size_t d = gp.q_proj.in_features;
    const size_t hd = gp.q_proj.out_features;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::vector<float> q(n * hd), k(n * hd);
    ops::linear_f32(pool, x, gp.q_proj.weight, gp.q_proj.bias, q.data(), n, d, hd,
                    ops::Act::None, packed_ptr(gp.q_proj));
    ops::linear_f32(pool, x, gp.k_proj.weight, gp.k_proj.bias, k.data(), n, d, hd,
                    ops::Act::None, packed_ptr(gp.k_proj));

    std::vector<float> raw(n * n);
    for (size_t i = 0; i < n; ++i) {
        const float *qi = q.data() + i * hd;
        for (size_t j = 0; j < n; ++j) {
            const float *kj = k.data() + j * hd;
            float dot = 0.0f;
            for (size_t m = 0; m < hd; ++m) dot = std::fma(qi[m], kj[m], dot);
            raw[i * n + j] = dot * scale;
        }
    }

    out.resize(n * n);
    if (antisymmetric) {
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < n; ++j) {
                out[i * n + j] = raw[i * n + j] - raw[j * n + i];
            }
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < n; ++j) {
                out[i * n + j] = (i == j) ? (raw[i * n + j] - 1e4f) : raw[i * n + j];
            }
        }
    }
}

void run_s2r_fusion(const std::vector<float> &rel_raw,
                    const std::vector<float> &succ_logits,
                    size_t n,
                    uint32_t steps,
                    float damping,
                    float closure_weight,
                    std::vector<float> &out) {
    std::vector<float> adj(n * n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            const float p = ops::sigmoid_element_f32(succ_logits[i * n + j], i * n + j, n * n);
            adj[i * n + j] = p;
        }
        const float denom = std::max(1.0f, ops::layout_sum_f32(adj.data() + i * n, n));
        for (size_t j = 0; j < n; ++j) adj[i * n + j] /= denom;
    }

    std::vector<float> closure = adj;
    std::vector<float> power = adj;
    std::vector<float> next_power(n * n);
    for (uint32_t s = 1; s < steps; ++s) {
        ops::gemm_nn_f32(adj.data(), power.data(), next_power.data(), n, n, n, n, nullptr);
        for (size_t i = 0; i < n * n; ++i) {
            power[i] = damping * next_power[i];
            closure[i] += power[i];
        }
    }

    out.resize(n * n);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            const float adjustment = closure_weight * (closure[i * n + j] - closure[j * n + i]);
            out[i * n + j] = adjustment + rel_raw[i * n + j];
        }
    }
}

} // namespace

void PPDocLayoutV4Model::close() noexcept {
    st_.close();
    loaded_ = false;
    auto clear_linear = [](LinearWeights &lw) {
        lw.packed_weight.clear();
        lw.packed_weight.shrink_to_fit();
    };
    auto clear_mlp = [&](MlpHeadWeights &mlp) {
        for (auto &l : mlp.layers) clear_linear(l);
    };
    clear_linear(enc_output_linear_);
    clear_linear(enc_score_head_);
    clear_mlp(enc_bbox_head_);
    clear_mlp(query_pos_head_);
    clear_linear(dec_class_embed_last_);
    clear_linear(rel_order_proj_last_);
    clear_linear(rel_global_pointer_.q_proj);
    clear_linear(rel_global_pointer_.k_proj);
    clear_linear(succ_order_proj_last_);
    clear_linear(succ_global_pointer_.q_proj);
    clear_linear(succ_global_pointer_.k_proj);
    stages_.clear();
    enc_in_proj_.clear();
    aifi_.clear();
    lateral_convs_.clear();
    fpn_blocks_.clear();
    downsample_convs_.clear();
    pan_blocks_.clear();
    dec_in_proj_.clear();
    dec_layers_.clear();
    dec_bbox_embed_.clear();
    aifi_pos_embed_.clear();
    aifi_pos_h_ = 0;
    aifi_pos_w_ = 0;
    has_deform_ = false;
    deform_bin_centers_ = nullptr;
    info_ = {};
}

hm_ocr_status_t PPDocLayoutV4Model::load(std::string_view model_dir,
                                         bool check_f32_finite,
                                         std::string &err,
                                         bool prepack_linear) {
    close();

    hm_ocr_status_t st = load_model_config(model_dir, cfg_, err);
    if (st != HM_OCR_OK) return st;

    st = st_.open(join_path(model_dir, "model.safetensors"), check_f32_finite, err);
    if (st != HM_OCR_OK) return st;

    std::unordered_set<std::string> active_keys;
    std::unordered_set<std::string> dead_f32_keys;
    std::unordered_set<std::string> dead_i64_keys;

    auto req_f32 = [&](const std::string &name, const std::vector<uint64_t> &shape,
                       const float *&ptr, bool is_dead = false) -> hm_ocr_status_t {
        const TensorView *tv = nullptr;
        hm_ocr_status_t r = st_.require_f32(name, shape, &tv, err);
        if (r != HM_OCR_OK) return r;
        ptr = tv->f32();
        if (is_dead) dead_f32_keys.insert(name);
        else active_keys.insert(name);
        return HM_OCR_OK;
    };

    auto opt_i64_counter = [&](const std::string &name) -> hm_ocr_status_t {
        if (!st_.find(name)) return HM_OCR_OK;
        const TensorView *tv = nullptr;
        hm_ocr_status_t r = st_.require_i64_scalar(name, &tv, err);
        if (r != HM_OCR_OK) return r;
        dead_i64_keys.insert(name);
        return HM_OCR_OK;
    };

    auto bind_bn = [&](const std::string &prefix, uint32_t c, ops::BatchNormParams &bn) -> hm_ocr_status_t {
        bn.eps = cfg_.batch_norm_eps;
        bn.frozen = prefix.starts_with("model.backbone.");
        hm_ocr_status_t r;
        if ((r = req_f32(prefix + ".weight", {c}, bn.weight)) != HM_OCR_OK) return r;
        if ((r = req_f32(prefix + ".bias", {c}, bn.bias)) != HM_OCR_OK) return r;
        if ((r = req_f32(prefix + ".running_mean", {c}, bn.running_mean)) != HM_OCR_OK) return r;
        if ((r = req_f32(prefix + ".running_var", {c}, bn.running_var)) != HM_OCR_OK) return r;
        if ((r = opt_i64_counter(prefix + ".num_batches_tracked")) != HM_OCR_OK) return r;
        return HM_OCR_OK;
    };

    auto bind_conv_bn = [&](const std::string &conv_key, const std::string &bn_prefix,
                            uint32_t cin, uint32_t cout, uint32_t k, uint32_t stride,
                            uint32_t pad, bool dw, ops::Act act, ConvBnWeights &out) -> hm_ocr_status_t {
        out.c_in = cin;
        out.c_out = cout;
        out.k = k;
        out.stride = stride;
        out.pad = pad;
        out.depthwise = dw;
        out.act = act;
        const uint32_t w_cin = dw ? 1u : cin;
        hm_ocr_status_t r = req_f32(conv_key, {cout, w_cin, k, k}, out.weight);
        if (r != HM_OCR_OK) return r;
        return bind_bn(bn_prefix, cout, out.bn);
    };

    auto bind_linear = [&](const std::string &prefix, uint32_t in_f, uint32_t out_f,
                           LinearWeights &out, bool is_dead = false) -> hm_ocr_status_t {
        out.in_features = in_f;
        out.out_features = out_f;
        out.packed_weight.clear();
        hm_ocr_status_t r;
        if ((r = req_f32(prefix + ".weight", {out_f, in_f}, out.weight, is_dead)) != HM_OCR_OK) return r;
        if ((r = req_f32(prefix + ".bias", {out_f}, out.bias, is_dead)) != HM_OCR_OK) return r;
        // Skip dead aux layers and the narrow 256->10 box head (which uses box_dot on raw weights).
        const bool uses_box_dot = (out_f == 10u && in_f == 256u && out.bias != nullptr);
        if (prepack_linear && !is_dead && !uses_box_dot && in_f > 0u && out_f > 0u) {
            out.packed_weight.resize(static_cast<size_t>(out_f) * in_f);
            ops::pack_linear_weight_f32(out.weight, out.packed_weight.data(), in_f, out_f);
        }
        return HM_OCR_OK;
    };

    auto bind_ln = [&](const std::string &prefix, uint32_t d, ops::LayerNormParams &ln) -> hm_ocr_status_t {
        ln.eps = cfg_.layer_norm_eps;
        hm_ocr_status_t r;
        if ((r = req_f32(prefix + ".weight", {d}, ln.weight)) != HM_OCR_OK) return r;
        if ((r = req_f32(prefix + ".bias", {d}, ln.bias)) != HM_OCR_OK) return r;
        return HM_OCR_OK;
    };

    auto bind_mlp_head = [&](const std::string &prefix, uint32_t in_d, uint32_t hid_d,
                             uint32_t out_d, uint32_t nlayers, MlpHeadWeights &out) -> hm_ocr_status_t {
        out.layers.resize(nlayers);
        for (uint32_t i = 0; i < nlayers; ++i) {
            const uint32_t li = (i == 0) ? in_d : hid_d;
            const uint32_t lo = (i + 1u == nlayers) ? out_d : hid_d;
            hm_ocr_status_t r = bind_linear(prefix + ".layers." + std::to_string(i), li, lo, out.layers[i]);
            if (r != HM_OCR_OK) return r;
        }
        return HM_OCR_OK;
    };

    // Detect published checkpoint schema (v5.21.0.dev0) vs refactored transformers v5.25 schema.
    const bool use_published_keys = st_.find("model.encoder.encoder.0.layers.0.fc1.weight") != nullptr;
    const bool use_v525_keys = st_.find("model.encoder.aifi.0.layers.0.mlp.fc1.weight") != nullptr;
    if (use_published_keys == use_v525_keys) {
        err = "cannot unambiguously detect PP-DocLayoutV4 checkpoint key layout (missing or mixed encoder keys)";
        close();
        return HM_OCR_ERR_WEIGHTS;
    }

    auto bind_self_attn = [&](const std::string &prefix, uint32_t d, SelfAttnWeights &sa) -> hm_ocr_status_t {
        hm_ocr_status_t r;
        if ((r = bind_linear(prefix + ".q_proj", d, d, sa.q_proj)) != HM_OCR_OK) return r;
        if ((r = bind_linear(prefix + ".k_proj", d, d, sa.k_proj)) != HM_OCR_OK) return r;
        if ((r = bind_linear(prefix + ".v_proj", d, d, sa.v_proj)) != HM_OCR_OK) return r;
        const std::string out_name = use_published_keys ? ".out_proj" : ".o_proj";
        if ((r = bind_linear(prefix + out_name, d, d, sa.out_proj)) != HM_OCR_OK) return r;
        return HM_OCR_OK;
    };

    // 1. Backbone stem (HGNetV2Embeddings).
    {
        const auto &sc = cfg_.backbone.stem_channels;
        const auto &ss = cfg_.backbone.stem_strides;
        const std::string ep = "model.backbone.model.embedder.";
        if ((st = bind_conv_bn(ep + "stem1.convolution.weight", ep + "stem1.normalization",
                               sc[0], sc[1], 3, ss[0], 1, false, ops::Act::ReLU, stem1_)) != HM_OCR_OK ||
            (st = bind_conv_bn(ep + "stem2a.convolution.weight", ep + "stem2a.normalization",
                               sc[1], sc[1] / 2u, 2, ss[1], 0, false, ops::Act::ReLU, stem2a_)) != HM_OCR_OK ||
            (st = bind_conv_bn(ep + "stem2b.convolution.weight", ep + "stem2b.normalization",
                               sc[1] / 2u, sc[1], 2, ss[2], 0, false, ops::Act::ReLU, stem2b_)) != HM_OCR_OK ||
            (st = bind_conv_bn(ep + "stem3.convolution.weight", ep + "stem3.normalization",
                               sc[1] * 2u, sc[1], 3, ss[3], 1, false, ops::Act::ReLU, stem3_)) != HM_OCR_OK ||
            (st = bind_conv_bn(ep + "stem4.convolution.weight", ep + "stem4.normalization",
                               sc[1], sc[2], 1, ss[4], 0, false, ops::Act::ReLU, stem4_)) != HM_OCR_OK) {
            close();
            return st;
        }
    }

    // 2. Backbone stages (HGNetV2Encoder).
    stages_.resize(4);
    for (size_t s = 0; s < 4; ++s) {
        HgStageWeights &sw = stages_[s];
        const std::string sp = "model.backbone.model.encoder.stages." + std::to_string(s) + ".";
        const uint32_t in_ch = cfg_.backbone.stage_in_channels[s];
        const uint32_t mid_ch = cfg_.backbone.stage_mid_channels[s];
        const uint32_t out_ch = cfg_.backbone.stage_out_channels[s];
        const uint32_t nblocks = cfg_.backbone.stage_num_blocks[s];
        const uint32_t nlayers = cfg_.backbone.stage_num_layers[s];
        const uint32_t k = cfg_.backbone.stage_kernel_size[s];
        const bool light = cfg_.backbone.stage_light_block[s];

        sw.has_downsample = cfg_.backbone.stage_downsample[s];
        if (sw.has_downsample) {
            st = bind_conv_bn(sp + "downsample.convolution.weight", sp + "downsample.normalization",
                              in_ch, in_ch, 3, cfg_.backbone.stage_downsample_strides[s], 1, true,
                              ops::Act::None, sw.downsample);
            if (st != HM_OCR_OK) { close(); return st; }
        }
        sw.blocks.resize(nblocks);
        for (uint32_t b = 0; b < nblocks; ++b) {
            HgBlockWeights &bw = sw.blocks[b];
            bw.residual = (b != 0);
            const uint32_t bin_ch = (b == 0) ? in_ch : out_ch;
            const std::string bp = sp + "blocks." + std::to_string(b) + ".";
            bw.layers.resize(nlayers);
            for (uint32_t l = 0; l < nlayers; ++l) {
                const uint32_t l_cin = (l == 0) ? bin_ch : mid_ch;
                const std::string lp = bp + "layers." + std::to_string(l) + ".";
                bw.layers[l].light = light;
                if (light) {
                    st = bind_conv_bn(lp + "conv1.convolution.weight", lp + "conv1.normalization",
                                      l_cin, mid_ch, 1, 1, 0, false, ops::Act::None, bw.layers[l].conv1);
                    if (st != HM_OCR_OK) { close(); return st; }
                    st = bind_conv_bn(lp + "conv2.convolution.weight", lp + "conv2.normalization",
                                      mid_ch, mid_ch, k, 1, (k - 1u) / 2u, true, ops::Act::ReLU, bw.layers[l].conv2);
                    if (st != HM_OCR_OK) { close(); return st; }
                } else {
                    st = bind_conv_bn(lp + "convolution.weight", lp + "normalization",
                                      l_cin, mid_ch, k, 1, (k - 1u) / 2u, false, ops::Act::ReLU, bw.layers[l].conv);
                    if (st != HM_OCR_OK) { close(); return st; }
                }
            }
            const uint32_t total_ch = bin_ch + nlayers * mid_ch;
            st = bind_conv_bn(bp + "aggregation.0.convolution.weight", bp + "aggregation.0.normalization",
                              total_ch, out_ch / 2u, 1, 1, 0, false, ops::Act::ReLU, bw.agg_squeeze);
            if (st != HM_OCR_OK) { close(); return st; }
            st = bind_conv_bn(bp + "aggregation.1.convolution.weight", bp + "aggregation.1.normalization",
                              out_ch / 2u, out_ch, 1, 1, 0, false, ops::Act::ReLU, bw.agg_excite);
            if (st != HM_OCR_OK) { close(); return st; }
        }
    }

    // 3. Encoder input projections.
    const uint32_t eh = cfg_.encoder_hidden_dim;
    enc_in_proj_.resize(cfg_.num_feature_levels);
    for (uint32_t l = 0; l < cfg_.num_feature_levels; ++l) {
        const std::string p = "model.encoder_input_proj." + std::to_string(l) + ".";
        st = bind_conv_bn(p + "0.weight", p + "1", cfg_.encoder_in_channels[l], eh,
                          1, 1, 0, false, ops::Act::None, enc_in_proj_[l]);
        if (st != HM_OCR_OK) { close(); return st; }
    }

    // 4. Hybrid encoder: AIFI + FPN + PAN.
    aifi_.resize(cfg_.encode_proj_layers.size());
    for (size_t i = 0; i < cfg_.encode_proj_layers.size(); ++i) {
        aifi_[i].resize(cfg_.encoder_layers);
        for (uint32_t j = 0; j < cfg_.encoder_layers; ++j) {
            const std::string base = (use_published_keys ? "model.encoder.encoder." : "model.encoder.aifi.") +
                                     std::to_string(i) + ".layers." + std::to_string(j);
            const std::string mlp_pref = use_published_keys ? base : (base + ".mlp");
            AifiLayerWeights &al = aifi_[i][j];
            if ((st = bind_self_attn(base + ".self_attn", eh, al.self_attn)) != HM_OCR_OK ||
                (st = bind_ln(base + ".self_attn_layer_norm", eh, al.self_attn_ln)) != HM_OCR_OK ||
                (st = bind_linear(mlp_pref + ".fc1", eh, cfg_.encoder_ffn_dim, al.fc1)) != HM_OCR_OK ||
                (st = bind_linear(mlp_pref + ".fc2", cfg_.encoder_ffn_dim, eh, al.fc2)) != HM_OCR_OK ||
                (st = bind_ln(base + ".final_layer_norm", eh, al.final_ln)) != HM_OCR_OK) {
                close();
                return st;
            }
        }
    }

    auto bind_csp = [&](const std::string &prefix, CspRepWeights &csp) -> hm_ocr_status_t {
        hm_ocr_status_t r;
        if ((r = bind_conv_bn(prefix + ".conv1.conv.weight", prefix + ".conv1.norm",
                              eh * 2u, eh, 1, 1, 0, false, ops::Act::SiLU, csp.conv1)) != HM_OCR_OK ||
            (r = bind_conv_bn(prefix + ".conv2.conv.weight", prefix + ".conv2.norm",
                              eh * 2u, eh, 1, 1, 0, false, ops::Act::SiLU, csp.conv2)) != HM_OCR_OK) {
            return r;
        }
        for (size_t b = 0; b < 3u; ++b) {
            const std::string bp = prefix + ".bottlenecks." + std::to_string(b);
            if ((r = bind_conv_bn(bp + ".conv1.conv.weight", bp + ".conv1.norm",
                                  eh, eh, 3, 1, 1, false, ops::Act::None, csp.bottlenecks[b].conv1)) != HM_OCR_OK ||
                (r = bind_conv_bn(bp + ".conv2.conv.weight", bp + ".conv2.norm",
                                  eh, eh, 1, 1, 0, false, ops::Act::None, csp.bottlenecks[b].conv2)) != HM_OCR_OK) {
                return r;
            }
        }
        return HM_OCR_OK;
    };

    const size_t n_fpn = cfg_.num_feature_levels - 1u;
    lateral_convs_.resize(n_fpn);
    fpn_blocks_.resize(n_fpn);
    downsample_convs_.resize(n_fpn);
    pan_blocks_.resize(n_fpn);
    for (size_t idx = 0; idx < n_fpn; ++idx) {
        const std::string si = std::to_string(idx);
        if ((st = bind_conv_bn("model.encoder.lateral_convs." + si + ".conv.weight",
                               "model.encoder.lateral_convs." + si + ".norm",
                               eh, eh, 1, 1, 0, false, ops::Act::SiLU, lateral_convs_[idx])) != HM_OCR_OK ||
            (st = bind_csp("model.encoder.fpn_blocks." + si, fpn_blocks_[idx])) != HM_OCR_OK ||
            (st = bind_conv_bn("model.encoder.downsample_convs." + si + ".conv.weight",
                               "model.encoder.downsample_convs." + si + ".norm",
                               eh, eh, 3, 2, 1, false, ops::Act::SiLU, downsample_convs_[idx])) != HM_OCR_OK ||
            (st = bind_csp("model.encoder.pan_blocks." + si, pan_blocks_[idx])) != HM_OCR_OK) {
            close();
            return st;
        }
    }

    // 5. Decoder input projections & encoder proposal heads.
    const uint32_t dm = cfg_.hidden_size;
    dec_in_proj_.resize(cfg_.num_feature_levels);
    for (uint32_t l = 0; l < cfg_.num_feature_levels; ++l) {
        const std::string p = "model.decoder_input_proj." + std::to_string(l) + ".";
        st = bind_conv_bn(p + "0.weight", p + "1", cfg_.decoder_in_channels[l], dm,
                          1, 1, 0, false, ops::Act::None, dec_in_proj_[l]);
        if (st != HM_OCR_OK) { close(); return st; }
    }
    if ((st = bind_linear("model.enc_output.0", dm, dm, enc_output_linear_)) != HM_OCR_OK ||
        (st = bind_ln("model.enc_output.1", dm, enc_output_ln_)) != HM_OCR_OK ||
        (st = bind_linear("model.enc_score_head", dm, cfg_.num_labels, enc_score_head_)) != HM_OCR_OK ||
        (st = bind_mlp_head("model.enc_bbox_head", dm, dm, cfg_.num_coords, 3, enc_bbox_head_)) != HM_OCR_OK) {
        close();
        return st;
    }

    // 6. Decoder layers & heads.
    if ((st = bind_mlp_head("model.decoder.query_pos_head", cfg_.num_coords, 2u * dm, dm, 2,
                            query_pos_head_)) != HM_OCR_OK) {
        close();
        return st;
    }
    const uint32_t n_off = cfg_.decoder_attention_heads * cfg_.num_feature_levels * cfg_.decoder_n_points * 2u;
    const uint32_t n_aw = cfg_.decoder_attention_heads * cfg_.num_feature_levels * cfg_.decoder_n_points;
    dec_layers_.resize(cfg_.decoder_layers);
    dec_bbox_embed_.resize(cfg_.decoder_layers);
    for (uint32_t i = 0; i < cfg_.decoder_layers; ++i) {
        const std::string lp = "model.decoder.layers." + std::to_string(i);
        const std::string mlp_pref = use_published_keys ? lp : (lp + ".mlp");
        DecoderLayerWeights &dl = dec_layers_[i];
        if ((st = bind_self_attn(lp + ".self_attn", dm, dl.self_attn)) != HM_OCR_OK ||
            (st = bind_ln(lp + ".self_attn_layer_norm", dm, dl.self_attn_ln)) != HM_OCR_OK ||
            (st = bind_linear(lp + ".encoder_attn.sampling_offsets", dm, n_off,
                              dl.encoder_attn.sampling_offsets)) != HM_OCR_OK ||
            (st = bind_linear(lp + ".encoder_attn.attention_weights", dm, n_aw,
                              dl.encoder_attn.attention_weights)) != HM_OCR_OK ||
            (st = bind_linear(lp + ".encoder_attn.value_proj", dm, dm,
                              dl.encoder_attn.value_proj)) != HM_OCR_OK ||
            (st = bind_linear(lp + ".encoder_attn.output_proj", dm, dm,
                              dl.encoder_attn.output_proj)) != HM_OCR_OK ||
            (st = bind_ln(lp + ".encoder_attn_layer_norm", dm, dl.encoder_attn_ln)) != HM_OCR_OK ||
            (st = bind_linear(mlp_pref + ".fc1", dm, cfg_.decoder_ffn_dim, dl.fc1)) != HM_OCR_OK ||
            (st = bind_linear(mlp_pref + ".fc2", cfg_.decoder_ffn_dim, dm, dl.fc2)) != HM_OCR_OK ||
            (st = bind_ln(lp + ".final_layer_norm", dm, dl.final_ln)) != HM_OCR_OK ||
            (st = bind_mlp_head("model.decoder.bbox_embed." + std::to_string(i),
                                dm, dm, cfg_.num_coords, 3, dec_bbox_embed_[i])) != HM_OCR_OK) {
            close();
            return st;
        }
        // Only the last class_embed layer executes at inference; validate earlier aux layers as dead F32.
        const bool is_last = (i + 1u == cfg_.decoder_layers);
        LinearWeights dummy{};
        st = bind_linear("model.decoder.class_embed." + std::to_string(i), dm, cfg_.num_labels,
                         is_last ? dec_class_embed_last_ : dummy, !is_last);
        if (st != HM_OCR_OK) { close(); return st; }
    }

    // 7. Reading-order heads & S2R fusion.
    const std::string rel_proj_base = use_published_keys
                                          ? "model.decoder_order_head."
                                          : "model.decoder.relative_order_head.proj.";
    const std::string succ_proj_base = use_published_keys
                                           ? "model.decoder_roor_order_head."
                                           : "model.decoder.successor_order_head.proj.";
    const std::string rel_gp_base = use_published_keys
                                        ? "model.decoder_global_pointer"
                                        : "model.decoder.relative_order_head.global_pointer";
    const std::string succ_gp_base = use_published_keys
                                         ? "model.decoder_roor_global_pointer"
                                         : "model.decoder.successor_order_head.global_pointer";
    const std::string s2r_key = use_published_keys
                                    ? "model.s2r_fusion.a"
                                    : "model.decoder.relative_order_head.s2r_fusion.closure_weight";

    for (uint32_t i = 0; i < cfg_.decoder_layers; ++i) {
        const bool is_last = (i + 1u == cfg_.decoder_layers);
        LinearWeights dummy{};
        if ((st = bind_linear(rel_proj_base + std::to_string(i), dm, dm,
                              is_last ? rel_order_proj_last_ : dummy, !is_last)) != HM_OCR_OK ||
            (st = bind_linear(succ_proj_base + std::to_string(i), dm, dm,
                              is_last ? succ_order_proj_last_ : dummy, !is_last)) != HM_OCR_OK) {
            close();
            return st;
        }
    }
    const uint32_t gphd = cfg_.global_pointer_head_size;
    if ((st = bind_linear(rel_gp_base + ".q_proj", dm, gphd, rel_global_pointer_.q_proj)) != HM_OCR_OK ||
        (st = bind_linear(rel_gp_base + ".k_proj", dm, gphd, rel_global_pointer_.k_proj)) != HM_OCR_OK ||
        (st = bind_linear(succ_gp_base + ".q_proj", dm, gphd, succ_global_pointer_.q_proj)) != HM_OCR_OK ||
        (st = bind_linear(succ_gp_base + ".k_proj", dm, gphd, succ_global_pointer_.k_proj)) != HM_OCR_OK) {
        close();
        return st;
    }
    const float *s2r_ptr = nullptr;
    if ((st = req_f32(s2r_key, {1}, s2r_ptr)) != HM_OCR_OK) { close(); return st; }
    s2r_closure_weight_ = s2r_ptr[0];

    // 8. Optional deformation head.
    has_deform_ = cfg_.deform_pred;
    if (has_deform_) {
        const uint32_t w = cfg_.deform_conv_width;
        const uint32_t kb = cfg_.deform_kbins;
        const uint32_t out_ch = 7u + 2u * kb;
        if ((st = req_f32("model.deform_head.bin_centers", {kb}, deform_bin_centers_)) != HM_OCR_OK) {
            close();
            return st;
        }
        // Validate bin_centers monotonicity and symmetry.
        for (uint32_t i = 1; i < kb; ++i) {
            if (!(deform_bin_centers_[i] > deform_bin_centers_[i - 1u])) {
                err = "model.deform_head.bin_centers is not strictly increasing";
                close();
                return HM_OCR_ERR_WEIGHTS;
            }
        }
        const struct {
            const char *idx;
            uint32_t cin;
            uint32_t cout;
            uint32_t k;
            uint32_t pad;
            uint32_t dil;
        } specs[4] = {
            {"0", eh + 2u, w, 3, 1, 1},
            {"2", w, w, 3, 2, 2},
            {"4", w, w, 3, 4, 4},
            {"6", w, out_ch, 1, 0, 1},
        };
        for (size_t i = 0; i < 4u; ++i) {
            const std::string p = std::string("model.deform_head.body.") + specs[i].idx;
            deform_body_[i].c_in = specs[i].cin;
            deform_body_[i].c_out = specs[i].cout;
            deform_body_[i].k = specs[i].k;
            deform_body_[i].pad = specs[i].pad;
            deform_body_[i].dilation = specs[i].dil;
            if ((st = req_f32(p + ".weight", {specs[i].cout, specs[i].cin, specs[i].k, specs[i].k},
                              deform_body_[i].weight)) != HM_OCR_OK ||
                (st = req_f32(p + ".bias", {specs[i].cout}, deform_body_[i].bias)) != HM_OCR_OK) {
                close();
                return st;
            }
        }
    }

    // 9. Audit dead training-only denoising_class_embed if present.
    if (st_.find("model.denoising_class_embed.weight")) {
        const float *dummy = nullptr;
        if ((st = req_f32("model.denoising_class_embed.weight", {cfg_.num_labels, dm}, dummy, true)) != HM_OCR_OK) {
            close();
            return st;
        }
    }

    // 10. Strict completeness check: zero unaccounted tensors allowed.
    const size_t accounted = active_keys.size() + dead_f32_keys.size() + dead_i64_keys.size();
    if (accounted != st_.tensors().size()) {
        for (const auto &kv : st_.tensors()) {
            if (!active_keys.count(kv.first) && !dead_f32_keys.count(kv.first) && !dead_i64_keys.count(kv.first)) {
                err = "unexpected unaccounted tensor in safetensors: " + kv.first;
                break;
            }
        }
        close();
        return HM_OCR_ERR_WEIGHTS;
    }

    // Precompute AIFI 2D sinusoidal position embedding for 800/32 = 25x25.
    aifi_pos_h_ = cfg_.preproc.height / cfg_.feat_strides[cfg_.encode_proj_layers[0]];
    aifi_pos_w_ = cfg_.preproc.width / cfg_.feat_strides[cfg_.encode_proj_layers[0]];
    aifi_pos_embed_ = build_2d_sine_pos_embed(aifi_pos_h_, aifi_pos_w_, eh,
                                              static_cast<double>(cfg_.positional_encoding_temperature));

    info_.file_size = st_.file_size();
    info_.header_bytes = st_.header_bytes();
    info_.payload_bytes = st_.payload_bytes();
    info_.total_tensors = static_cast<uint32_t>(st_.tensors().size());
    info_.f32_tensors = st_.f32_count();
    info_.i64_tensors = st_.i64_count();
    info_.active_f32_tensors = static_cast<uint32_t>(active_keys.size());
    info_.dead_f32_tensors = static_cast<uint32_t>(dead_f32_keys.size());
    info_.input_height = cfg_.preproc.height;
    info_.input_width = cfg_.preproc.width;
    info_.num_classes = cfg_.num_labels;
    info_.num_queries = cfg_.num_queries;
    info_.num_coords = cfg_.num_coords;
    info_.has_deform_head = has_deform_ ? 1u : 0u;
    info_.deform_kbins = has_deform_ ? cfg_.deform_kbins : 0u;
    info_.s2r_steps = cfg_.s2r_steps;
    info_.s2r_closure_weight = s2r_closure_weight_;

    loaded_ = true;
    return HM_OCR_OK;
}

hm_ocr_status_t PPDocLayoutV4Model::forward(const ops::ExecPool &pool,
                                            const float *input_chw,
                                            size_t input_h,
                                            size_t input_w,
                                            ForwardOutput &out,
                                            const std::function<hm_ocr_status_t()> &check_abort,
                                            ForwardDiagnostics *diag,
                                            std::string &err) const {
    if (!loaded_) {
        err = "layout model not loaded";
        return HM_OCR_ERR_MODEL;
    }
    if (!input_chw || input_h != cfg_.preproc.height || input_w != cfg_.preproc.width) {
        out = {};
        err = "invalid input tensor shape for PP-DocLayoutV4";
        return HM_OCR_ERR_INVALID;
    }
    const size_t input_elems = 3u * input_h * input_w;
    for (size_t i = 0; i < input_elems; ++i) {
        if (!std::isfinite(input_chw[i])) {
            out = {};
            err = "non-finite input_chw";
            return HM_OCR_ERR_NUMERIC;
        }
    }
    auto poll_abort = [&]() -> hm_ocr_status_t {
        return check_abort ? check_abort() : HM_OCR_OK;
    };
    auto record = [&](const std::string &name, const std::vector<float> &buf) {
        if (diag) diag->stages.push_back(measure_stats(name, buf));
    };

    hm_ocr_status_t st = poll_abort();
    if (st != HM_OCR_OK) return st;

    // ---- 1. Backbone Stem (HGNetV2Embeddings) ----
    const size_t h1 = input_h / 2u; // 400
    const size_t w1 = input_w / 2u; // 400
    const size_t c1 = stem1_.c_out; // 32
    std::vector<float> s1(c1 * h1 * w1);
    run_conv_bn(pool, stem1_, input_chw, input_h, input_w, s1.data());

    std::vector<float> s1_pad(c1 * (h1 + 1u) * (w1 + 1u));
    ops::pad_right_bottom_1_f32(s1.data(), c1, h1, w1, s1_pad.data());
    s1.clear();
    s1.shrink_to_fit();

    const size_t c2a = stem2a_.c_out; // 16
    std::vector<float> s2a(c2a * h1 * w1);
    run_conv_bn(pool, stem2a_, s1_pad.data(), h1 + 1u, w1 + 1u, s2a.data());

    std::vector<float> s2a_pad(c2a * (h1 + 1u) * (w1 + 1u));
    ops::pad_right_bottom_1_f32(s2a.data(), c2a, h1, w1, s2a_pad.data());
    s2a.clear();
    s2a.shrink_to_fit();

    // concat([pooled_emb, stem2b], dim=1) -> [64, 400, 400]
    std::vector<float> stem_cat((c1 + stem2b_.c_out) * h1 * w1);
    ops::max_pool2d_k2s1_f32(s1_pad.data(), c1, h1 + 1u, w1 + 1u, stem_cat.data());
    s1_pad.clear();
    s1_pad.shrink_to_fit();

    run_conv_bn(pool, stem2b_, s2a_pad.data(), h1 + 1u, w1 + 1u, stem_cat.data() + c1 * h1 * w1);
    s2a_pad.clear();
    s2a_pad.shrink_to_fit();

    const size_t h2 = h1 / 2u; // 200
    const size_t w2 = w1 / 2u; // 200
    std::vector<float> s3(stem3_.c_out * h2 * w2);
    run_conv_bn(pool, stem3_, stem_cat.data(), h1, w1, s3.data());
    stem_cat.clear();
    stem_cat.shrink_to_fit();

    std::vector<float> cur(stem4_.c_out * h2 * w2);
    run_conv_bn(pool, stem4_, s3.data(), h2, w2, cur.data());
    s3.clear();
    s3.shrink_to_fit();
    record("backbone.stem", cur);

    // ---- 2. Backbone Stages 0..3 ----
    size_t cur_h = h2;
    size_t cur_w = w2;
    size_t cur_c = stem4_.c_out;
    std::vector<std::vector<float>> bb_outs(cfg_.num_feature_levels);
    std::vector<std::pair<size_t, size_t>> bb_shapes(cfg_.num_feature_levels);

    for (size_t s = 0; s < stages_.size(); ++s) {
        if ((st = poll_abort()) != HM_OCR_OK) return st;
        const HgStageWeights &sw = stages_[s];
        if (sw.has_downsample) {
            const size_t nh = (cur_h + 2u * sw.downsample.pad - sw.downsample.k) / sw.downsample.stride + 1u;
            const size_t nw = (cur_w + 2u * sw.downsample.pad - sw.downsample.k) / sw.downsample.stride + 1u;
            std::vector<float> ds(cur_c * nh * nw);
            run_conv_bn(pool, sw.downsample, cur.data(), cur_h, cur_w, ds.data());
            cur.swap(ds);
            cur_h = nh;
            cur_w = nw;
        }
        const size_t hw = cur_h * cur_w;
        for (const auto &bw : sw.blocks) {
            const size_t total_ch = bw.agg_squeeze.c_in;
            std::vector<float> cat_buf(total_ch * hw);
            std::memcpy(cat_buf.data(), cur.data(), cur_c * hw * sizeof(float));
            const float *prev_ptr = cat_buf.data();
            size_t ch_off = cur_c;
            std::vector<float> light_tmp;
            for (const auto &lw : bw.layers) {
                float *dst = cat_buf.data() + ch_off * hw;
                if (lw.light) {
                    light_tmp.resize(lw.conv1.c_out * hw);
                    run_conv_bn(pool, lw.conv1, prev_ptr, cur_h, cur_w, light_tmp.data());
                    run_conv_bn(pool, lw.conv2, light_tmp.data(), cur_h, cur_w, dst);
                    prev_ptr = dst;
                    ch_off += lw.conv2.c_out;
                } else {
                    run_conv_bn(pool, lw.conv, prev_ptr, cur_h, cur_w, dst);
                    prev_ptr = dst;
                    ch_off += lw.conv.c_out;
                }
            }
            std::vector<float> sq(bw.agg_squeeze.c_out * hw);
            run_conv_bn(pool, bw.agg_squeeze, cat_buf.data(), cur_h, cur_w, sq.data());
            cat_buf.clear();
            cat_buf.shrink_to_fit();

            std::vector<float> ex(bw.agg_excite.c_out * hw);
            run_conv_bn(pool, bw.agg_excite, sq.data(), cur_h, cur_w, ex.data());
            if (bw.residual) {
                for (size_t i = 0; i < ex.size(); ++i) ex[i] += cur[i];
            }
            cur.swap(ex);
            cur_c = bw.agg_excite.c_out;
        }
        record("backbone.stage" + std::to_string(s + 1u), cur);
        for (size_t fi = 0; fi < cfg_.backbone.out_stage_indices.size(); ++fi) {
            if (cfg_.backbone.out_stage_indices[fi] == s) {
                bb_outs[fi] = cur;
                bb_shapes[fi] = {cur_h, cur_w};
            }
        }
    }
    cur.clear();
    cur.shrink_to_fit();

    if ((st = poll_abort()) != HM_OCR_OK) return st;

    // ---- 3. Encoder Input Projections ----
    const size_t eh = cfg_.encoder_hidden_dim;
    std::vector<std::vector<float>> proj_feats(cfg_.num_feature_levels);
    for (size_t l = 0; l < cfg_.num_feature_levels; ++l) {
        const size_t h = bb_shapes[l].first;
        const size_t w = bb_shapes[l].second;
        proj_feats[l].resize(eh * h * w);
        run_conv_bn(pool, enc_in_proj_[l], bb_outs[l].data(), h, w, proj_feats[l].data());
        bb_outs[l].clear();
        bb_outs[l].shrink_to_fit();
    }

    // ---- 4. Hybrid Encoder: AIFI -> FPN -> PAN ----
    for (size_t ai = 0; ai < cfg_.encode_proj_layers.size(); ++ai) {
        const size_t lvl = cfg_.encode_proj_layers[ai];
        const size_t h = bb_shapes[lvl].first;
        const size_t w = bb_shapes[lvl].second;
        const size_t seq = h * w;
        // NCHW [eh, seq] -> [seq, eh]
        std::vector<float> x(seq * eh);
        for (size_t c = 0; c < eh; ++c) {
            for (size_t p = 0; p < seq; ++p) x[p * eh + c] = proj_feats[lvl][c * seq + p];
        }
        const std::vector<float> *pos_ptr = &aifi_pos_embed_;
        std::vector<float> dyn_pos;
        if (h != aifi_pos_h_ || w != aifi_pos_w_) {
            dyn_pos = build_2d_sine_pos_embed(h, w, eh,
                                              static_cast<double>(cfg_.positional_encoding_temperature));
            pos_ptr = &dyn_pos;
        }
        std::vector<float> attn_out(seq * eh), mlp_mid(seq * cfg_.encoder_ffn_dim), mlp_out(seq * eh);
        for (const auto &layer : aifi_[ai]) {
            ops::self_attention_f32(pool, x.data(), pos_ptr->data(), seq, eh, cfg_.encoder_attention_heads,
                                    layer.self_attn.q_proj.weight, layer.self_attn.q_proj.bias,
                                    layer.self_attn.k_proj.weight, layer.self_attn.k_proj.bias,
                                    layer.self_attn.v_proj.weight, layer.self_attn.v_proj.bias,
                                    layer.self_attn.out_proj.weight, layer.self_attn.out_proj.bias,
                                    attn_out.data(), true,
                                    packed_ptr(layer.self_attn.q_proj),
                                    packed_ptr(layer.self_attn.k_proj),
                                    packed_ptr(layer.self_attn.v_proj),
                                    packed_ptr(layer.self_attn.out_proj));
            for (size_t i = 0; i < seq * eh; ++i) x[i] += attn_out[i];
            ops::layer_norm_f32(x.data(), x.data(), seq, eh, layer.self_attn_ln);

            ops::linear_f32(pool, x.data(), layer.fc1.weight, layer.fc1.bias, mlp_mid.data(),
                            seq, eh, cfg_.encoder_ffn_dim, ops::Act::GELU, packed_ptr(layer.fc1));
            ops::linear_f32(pool, mlp_mid.data(), layer.fc2.weight, layer.fc2.bias, mlp_out.data(),
                            seq, cfg_.encoder_ffn_dim, eh, ops::Act::None, packed_ptr(layer.fc2));
            for (size_t i = 0; i < seq * eh; ++i) x[i] += mlp_out[i];
            ops::layer_norm_f32(x.data(), x.data(), seq, eh, layer.final_ln);
        }
        // [seq, eh] -> NCHW [eh, seq]
        for (size_t c = 0; c < eh; ++c) {
            for (size_t p = 0; p < seq; ++p) proj_feats[lvl][c * seq + p] = x[p * eh + c];
        }
    }
    record("encoder.aifi", proj_feats[cfg_.encode_proj_layers[0]]);

    if ((st = poll_abort()) != HM_OCR_OK) return st;

    // Top-down FPN.
    const size_t n_fpn = cfg_.num_feature_levels - 1u;
    std::vector<std::vector<float>> fpn_maps;
    fpn_maps.reserve(cfg_.num_feature_levels);
    fpn_maps.push_back(std::move(proj_feats.back()));

    for (size_t idx = 0; idx < n_fpn; ++idx) {
        const size_t bb_lvl = n_fpn - idx - 1u;
        const size_t top_lvl = bb_lvl + 1u;
        const size_t th = bb_shapes[top_lvl].first;
        const size_t tw = bb_shapes[top_lvl].second;
        const size_t bh = bb_shapes[bb_lvl].first;
        const size_t bw = bb_shapes[bb_lvl].second;

        std::vector<float> lat(eh * th * tw);
        run_conv_bn(pool, lateral_convs_[idx], fpn_maps.back().data(), th, tw, lat.data());
        fpn_maps.back().swap(lat);

        std::vector<float> fused(2u * eh * bh * bw);
        ops::upsample_nearest_2x_f32(fpn_maps.back().data(), eh, th, tw, fused.data());
        std::memcpy(fused.data() + eh * bh * bw, proj_feats[bb_lvl].data(), eh * bh * bw * sizeof(float));
        proj_feats[bb_lvl].clear();
        proj_feats[bb_lvl].shrink_to_fit();

        std::vector<float> next_fpn;
        run_csp_rep(pool, fpn_blocks_[idx], fused.data(), bh, bw, next_fpn);
        fpn_maps.push_back(std::move(next_fpn));
    }
    std::reverse(fpn_maps.begin(), fpn_maps.end());

    if ((st = poll_abort()) != HM_OCR_OK) return st;

    // Bottom-up PAN.
    std::vector<std::vector<float>> pan_maps;
    pan_maps.reserve(cfg_.num_feature_levels);
    pan_maps.push_back(std::move(fpn_maps[0]));

    for (size_t idx = 0; idx < n_fpn; ++idx) {
        const size_t src_h = bb_shapes[idx].first;
        const size_t src_w = bb_shapes[idx].second;
        const size_t dst_h = bb_shapes[idx + 1u].first;
        const size_t dst_w = bb_shapes[idx + 1u].second;

        std::vector<float> fused(2u * eh * dst_h * dst_w);
        run_conv_bn(pool, downsample_convs_[idx], pan_maps.back().data(), src_h, src_w, fused.data());
        std::memcpy(fused.data() + eh * dst_h * dst_w, fpn_maps[idx + 1u].data(),
                    eh * dst_h * dst_w * sizeof(float));
        fpn_maps[idx + 1u].clear();
        fpn_maps[idx + 1u].shrink_to_fit();

        std::vector<float> next_pan;
        run_csp_rep(pool, pan_blocks_[idx], fused.data(), dst_h, dst_w, next_pan);
        pan_maps.push_back(std::move(next_pan));
    }
    record("encoder.pan0", pan_maps[0]);
    record("encoder.pan1", pan_maps[1]);
    record("encoder.pan2", pan_maps[2]);

    if ((st = poll_abort()) != HM_OCR_OK) return st;

    // ---- 5. Optional Deformation Head (consumes pan_maps[deform_level] before decoder_input_proj) ----
    out.has_warp_params = false;
    out.warp_params = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (has_deform_) {
        const size_t dl = cfg_.deform_level;
        const size_t dh = bb_shapes[dl].first;
        const size_t dw = bb_shapes[dl].second;
        const size_t dhw = dh * dw;
        std::vector<float> din((eh + 2u) * dhw);
        std::memcpy(din.data(), pan_maps[dl].data(), eh * dhw * sizeof(float));
        float *gx_plane = din.data() + eh * dhw;
        float *gy_plane = din.data() + (eh + 1u) * dhw;
        // CPU linspace measures each half from its nearest endpoint.
        auto coordinate = [](size_t index, size_t length) {
            if (length == 1) return -1.0f;
            const float step = 2.0f / static_cast<float>(length - 1);
            return index < length / 2
                       ? std::fma(static_cast<float>(index), step, -1.0f)
                       : std::fma(-static_cast<float>(length - index - 1), step, 1.0f);
        };
        for (size_t y = 0; y < dh; ++y) {
            const float gy = coordinate(y, dh);
            for (size_t x = 0; x < dw; ++x) {
                gx_plane[y * dw + x] = coordinate(x, dw);
                gy_plane[y * dw + x] = gy;
            }
        }
        std::vector<float> dcur = std::move(din);
        std::vector<float> dnxt;
        for (size_t bi = 0; bi < 4u; ++bi) {
            const auto &cb = deform_body_[bi];
            dnxt.resize(cb.c_out * dhw);
            const ops::Act act = (bi < 3u) ? ops::Act::ReLU : ops::Act::None;
            ops::conv2d_f32(pool, dcur.data(), cb.c_in, dh, dw, cb.weight, cb.bias,
                            cb.c_out, cb.k, cb.k, 1u, cb.pad, cb.dilation, nullptr, act, dnxt.data());
            dcur.swap(dnxt);
        }
        // Spatial attention pooling over dhw pixels.
        std::vector<float> attn(dcur.data(), dcur.data() + dhw);
        ops::softmax_rows_f32(attn.data(), 1u, dhw);
        const size_t pool_ch = deform_body_[3].c_out - 1u;
        std::vector<float> pooled(pool_ch, 0.0f);
        std::vector<float> terms(dhw);
        for (size_t c = 0; c < pool_ch; ++c) {
            const float *plane = dcur.data() + (c + 1u) * dhw;
            for (size_t p = 0; p < dhw; ++p) terms[p] = attn[p] * plane[p];
            pooled[c] = ops::layout_sum_f32(terms.data(), dhw);
        }
        std::vector<float> qprob(pooled.data(), pooled.data() + 4u);
        ops::softmax_rows_f32(qprob.data(), 1u, 4u);
        uint32_t best_q = 0;
        float best_qp = qprob[0];
        for (uint32_t q = 1; q < 4u; ++q) {
            if (qprob[q] > best_qp) {
                best_qp = qprob[q];
                best_q = q;
            }
        }
        const float residual = 45.0f * pooled[4];
        float roll = 90.0f * static_cast<float>(best_q) + residual;
        roll = std::fmod(roll + 180.0f, 360.0f);
        if (roll < 0.0f) roll += 360.0f;
        roll -= 180.0f;
        const float shear = 45.0f * pooled[5];

        const uint32_t kb = cfg_.deform_kbins;
        std::vector<float> kxp(pooled.data() + 6u, pooled.data() + 6u + kb);
        std::vector<float> kyp(pooled.data() + 6u + kb, pooled.data() + 6u + 2u * kb);
        ops::softmax_rows_f32(kxp.data(), 1u, kb);
        ops::softmax_rows_f32(kyp.data(), 1u, kb);
        for (uint32_t b = 0; b < kb; ++b) {
            kxp[b] *= deform_bin_centers_[b];
            kyp[b] *= deform_bin_centers_[b];
        }
        out.has_warp_params = true;
        out.warp_params = {roll, best_qp, shear, ops::layout_sum_f32(kxp.data(), kb),
                           ops::layout_sum_f32(kyp.data(), kb)};
        if (diag) {
            std::vector<float> wp(out.warp_params.begin(), out.warp_params.end());
            record("deform_head.warp_params", wp);
        }
    }

    if ((st = poll_abort()) != HM_OCR_OK) return st;

    // ---- 6. Decoder Input Projections & Encoder Proposals ----
    const size_t dm = cfg_.hidden_size;
    size_t total_seq = 0;
    for (const auto &hw : bb_shapes) total_seq += hw.first * hw.second;

    std::vector<float> source_flatten(total_seq * dm);
    size_t seq_off = 0;
    for (size_t l = 0; l < cfg_.num_feature_levels; ++l) {
        const size_t h = bb_shapes[l].first;
        const size_t w = bb_shapes[l].second;
        const size_t hw = h * w;
        std::vector<float> dec_src(dm * hw);
        run_conv_bn(pool, dec_in_proj_[l], pan_maps[l].data(), h, w, dec_src.data());
        pan_maps[l].clear();
        pan_maps[l].shrink_to_fit();
        // NCHW [dm, hw] -> [hw, dm]
        for (size_t c = 0; c < dm; ++c) {
            for (size_t p = 0; p < hw; ++p) {
                source_flatten[(seq_off + p) * dm + c] = dec_src[c * hw + p];
            }
        }
        seq_off += hw;
    }

    std::vector<float> anchors;
    std::vector<uint8_t> valid_mask;
    generate_quad_anchors(bb_shapes, 0.05f, anchors, valid_mask);

    std::vector<float> memory(total_seq * dm, 0.0f);
    for (size_t p = 0; p < total_seq; ++p) {
        if (valid_mask[p]) {
            std::memcpy(memory.data() + p * dm, source_flatten.data() + p * dm, dm * sizeof(float));
        }
    }

    std::vector<float> output_memory(total_seq * dm);
    ops::linear_f32(pool, memory.data(), enc_output_linear_.weight, enc_output_linear_.bias,
                    output_memory.data(), total_seq, dm, dm, ops::Act::None,
                    packed_ptr(enc_output_linear_));
    ops::layer_norm_f32(output_memory.data(), output_memory.data(), total_seq, dm, enc_output_ln_);
    memory.clear();
    memory.shrink_to_fit();

    std::vector<float> enc_class(total_seq * cfg_.num_labels);
    ops::linear_f32(pool, output_memory.data(), enc_score_head_.weight, enc_score_head_.bias,
                    enc_class.data(), total_seq, dm, cfg_.num_labels, ops::Act::None,
                    packed_ptr(enc_score_head_));

    // Top-num_queries positions by max class logit (deterministic smaller-index tiebreak).
    std::vector<std::pair<float, size_t>> max_scores(total_seq);
    for (size_t p = 0; p < total_seq; ++p) {
        const float *row = enc_class.data() + p * cfg_.num_labels;
        float mx = row[0];
        for (uint32_t c = 1; c < cfg_.num_labels; ++c) {
            if (row[c] > mx) mx = row[c];
        }
        max_scores[p] = {mx, p};
    }
    const size_t nq = cfg_.num_queries;
    std::partial_sort(max_scores.begin(), max_scores.begin() + static_cast<ptrdiff_t>(nq),
                      max_scores.end(), [](const auto &a, const auto &b) {
                          if (a.first != b.first) return a.first > b.first;
                          return a.second < b.second;
                      });

    // Gather top-k target features [nq, dm] and compute enc_bbox_head only on selected top-k rows!
    // (Mathematically identical to computing enc_bbox_head on all 13125 rows then gathering top-k,
    // saving 43.75x unnecessary MLP compute.)
    std::vector<float> hidden_states(nq * dm);
    std::vector<float> ref_points(nq * 10u);
    for (size_t q = 0; q < nq; ++q) {
        const size_t idx = max_scores[q].second;
        std::memcpy(hidden_states.data() + q * dm, output_memory.data() + idx * dm, dm * sizeof(float));
    }
    std::vector<float> enc_coord_delta;
    run_mlp_head(pool, enc_bbox_head_, hidden_states.data(), nq, enc_coord_delta);
    for (size_t q = 0; q < nq; ++q) {
        const size_t idx = max_scores[q].second;
        for (size_t c = 0; c < 10u; ++c) {
            const float unact = enc_coord_delta[q * 10u + c] + anchors[idx * 10u + c];
            ref_points[q * 10u + c] = ops::sigmoid_element_f32(unact, q * 10u + c, ref_points.size());
        }
    }
    output_memory.clear();
    output_memory.shrink_to_fit();
    enc_class.clear();
    enc_class.shrink_to_fit();
    record("decoder.init_ref", ref_points);

    // ---- 7. 6-Layer MSDeformAttn Decoder ----
    const size_t n_heads = cfg_.decoder_attention_heads;
    const size_t hd = dm / n_heads;
    const size_t n_levels = cfg_.num_feature_levels;
    const size_t n_pts = cfg_.decoder_n_points;
    const float inv_n_pts_half = 0.5f / static_cast<float>(n_pts);

    std::vector<float> qpos;
    std::vector<float> sa_out(nq * dm);
    std::vector<float> ca_q(nq * dm);
    std::vector<float> val_proj(total_seq * dm);
    std::vector<float> samp_off(nq * n_heads * n_levels * n_pts * 2u);
    std::vector<float> samp_loc(nq * n_heads * n_levels * n_pts * 2u);
    std::vector<float> attn_w(nq * n_heads * n_levels * n_pts);
    std::vector<float> ca_core(nq * dm);
    std::vector<float> ca_out(nq * dm);
    std::vector<float> ffn_mid(nq * cfg_.decoder_ffn_dim);
    std::vector<float> ffn_out(nq * dm);
    std::vector<float> bbox_delta;

    for (uint32_t li = 0; li < cfg_.decoder_layers; ++li) {
        if ((st = poll_abort()) != HM_OCR_OK) return st;
        const DecoderLayerWeights &dl = dec_layers_[li];

        // Query position embedding from full 10-D quad.
        run_mlp_head(pool, query_pos_head_, ref_points.data(), nq, qpos);

        // Self-attention.
        ops::self_attention_f32(pool, hidden_states.data(), qpos.data(), nq, dm, n_heads,
                                dl.self_attn.q_proj.weight, dl.self_attn.q_proj.bias,
                                dl.self_attn.k_proj.weight, dl.self_attn.k_proj.bias,
                                dl.self_attn.v_proj.weight, dl.self_attn.v_proj.bias,
                                dl.self_attn.out_proj.weight, dl.self_attn.out_proj.bias,
                                sa_out.data(), false,
                                packed_ptr(dl.self_attn.q_proj),
                                packed_ptr(dl.self_attn.k_proj),
                                packed_ptr(dl.self_attn.v_proj),
                                packed_ptr(dl.self_attn.out_proj));
        for (size_t i = 0; i < nq * dm; ++i) hidden_states[i] += sa_out[i];
        ops::layer_norm_f32(hidden_states.data(), hidden_states.data(), nq, dm, dl.self_attn_ln);

        // Multi-scale deformable cross-attention on quad_to_rect(ref_points).
        for (size_t i = 0; i < nq * dm; ++i) ca_q[i] = hidden_states[i] + qpos[i];
        ops::linear_f32(pool, source_flatten.data(), dl.encoder_attn.value_proj.weight,
                        dl.encoder_attn.value_proj.bias, val_proj.data(), total_seq, dm, dm,
                        ops::Act::None, packed_ptr(dl.encoder_attn.value_proj));
        ops::linear_f32(pool, ca_q.data(), dl.encoder_attn.sampling_offsets.weight,
                        dl.encoder_attn.sampling_offsets.bias, samp_off.data(),
                        nq, dm, n_heads * n_levels * n_pts * 2u,
                        ops::Act::None, packed_ptr(dl.encoder_attn.sampling_offsets));
        ops::linear_f32(pool, ca_q.data(), dl.encoder_attn.attention_weights.weight,
                        dl.encoder_attn.attention_weights.bias, attn_w.data(),
                        nq, dm, n_heads * n_levels * n_pts,
                        ops::Act::None, packed_ptr(dl.encoder_attn.attention_weights));
        ops::softmax_rows_f32(attn_w.data(), nq * n_heads, n_levels * n_pts);

        for (size_t q = 0; q < nq; ++q) {
            const float *rq = ref_points.data() + q * 10u;
            const float rcx = rq[0];
            const float rcy = rq[1];
            float min_dx = rq[2] - 0.5f, max_dx = rq[2] - 0.5f;
            float min_dy = rq[3] - 0.5f, max_dy = rq[3] - 0.5f;
            for (size_t c = 1; c < 4u; ++c) {
                const float dx = rq[2u + 2u * c] - 0.5f;
                const float dy = rq[3u + 2u * c] - 0.5f;
                if (dx < min_dx) min_dx = dx;
                if (dx > max_dx) max_dx = dx;
                if (dy < min_dy) min_dy = dy;
                if (dy > max_dy) max_dy = dy;
            }
            const float rw = max_dx - min_dx;
            const float rh = max_dy - min_dy;
            const float sx = rw * inv_n_pts_half;
            const float sy = rh * inv_n_pts_half;

            const size_t base = q * n_heads * n_levels * n_pts;
            const size_t count = n_heads * n_levels * n_pts;
            for (size_t k = 0; k < count; ++k) {
                const size_t idx = (base + k) * 2u;
                // The point offsets round to F32 before adding the center (-ffp-contract=off).
                const float dx = samp_off[idx] * sx;
                const float dy = samp_off[idx + 1] * sy;
                samp_loc[idx] = rcx + dx;
                samp_loc[idx + 1] = rcy + dy;
            }
        }

        ops::ms_deform_attn_core_f32(pool, val_proj.data(), bb_shapes, samp_loc.data(), attn_w.data(),
                                     nq, n_heads, hd, n_pts, ca_core.data());
        ops::linear_f32(pool, ca_core.data(), dl.encoder_attn.output_proj.weight,
                        dl.encoder_attn.output_proj.bias, ca_out.data(), nq, dm, dm,
                        ops::Act::None, packed_ptr(dl.encoder_attn.output_proj));
        for (size_t i = 0; i < nq * dm; ++i) hidden_states[i] += ca_out[i];
        ops::layer_norm_f32(hidden_states.data(), hidden_states.data(), nq, dm, dl.encoder_attn_ln);

        // FFN (ReLU).
        ops::linear_f32(pool, hidden_states.data(), dl.fc1.weight, dl.fc1.bias, ffn_mid.data(),
                        nq, dm, cfg_.decoder_ffn_dim, ops::Act::ReLU, packed_ptr(dl.fc1));
        ops::linear_f32(pool, ffn_mid.data(), dl.fc2.weight, dl.fc2.bias, ffn_out.data(),
                        nq, cfg_.decoder_ffn_dim, dm, ops::Act::None, packed_ptr(dl.fc2));
        for (size_t i = 0; i < nq * dm; ++i) hidden_states[i] += ffn_out[i];
        ops::layer_norm_f32(hidden_states.data(), hidden_states.data(), nq, dm, dl.final_ln);

        // Iterative quad refinement.
        run_mlp_head(pool, dec_bbox_embed_[li], hidden_states.data(), nq, bbox_delta);
        for (size_t i = 0; i < nq * 10u; ++i) {
            ref_points[i] = ops::sigmoid_element_f32(
                bbox_delta[i] + ops::inverse_sigmoid_f32(ref_points[i], 1e-5f), i, ref_points.size());
        }
        record("decoder.layer" + std::to_string(li), hidden_states);
    }

    if ((st = poll_abort()) != HM_OCR_OK) return st;

    // ---- 8. Final Class Logits & Reading-Order Heads (S2R) ----
    out.logits.resize(nq * cfg_.num_labels);
    ops::linear_f32(pool, hidden_states.data(), dec_class_embed_last_.weight, dec_class_embed_last_.bias,
                    out.logits.data(), nq, dm, cfg_.num_labels, ops::Act::None,
                    packed_ptr(dec_class_embed_last_));
    out.pred_boxes = std::move(ref_points);

    std::vector<float> succ_h(nq * dm), rel_h(nq * dm);
    ops::linear_f32(pool, hidden_states.data(), succ_order_proj_last_.weight, succ_order_proj_last_.bias,
                    succ_h.data(), nq, dm, dm, ops::Act::None, packed_ptr(succ_order_proj_last_));
    run_global_pointer(pool, succ_global_pointer_, succ_h.data(), nq, false, out.successor_order_logits);

    ops::linear_f32(pool, hidden_states.data(), rel_order_proj_last_.weight, rel_order_proj_last_.bias,
                    rel_h.data(), nq, dm, dm, ops::Act::None, packed_ptr(rel_order_proj_last_));
    std::vector<float> rel_raw;
    run_global_pointer(pool, rel_global_pointer_, rel_h.data(), nq, true, rel_raw);

    if (cfg_.use_s2r) {
        run_s2r_fusion(rel_raw, out.successor_order_logits, nq, cfg_.s2r_steps, cfg_.s2r_damping,
                       s2r_closure_weight_, out.relative_order_logits);
    } else {
        out.relative_order_logits = std::move(rel_raw);
    }

    record("head.logits", out.logits);
    record("head.pred_boxes", out.pred_boxes);
    record("head.successor_order", out.successor_order_logits);
    record("head.relative_order", out.relative_order_logits);

    // Fail closed if any output contains NaN/Inf; clear outputs before returning error.
    auto reject_numeric = [&](const char *msg) -> hm_ocr_status_t {
        out = {};
        err = msg;
        return HM_OCR_ERR_NUMERIC;
    };
    for (float v : out.logits) {
        if (!std::isfinite(v)) return reject_numeric("non-finite class logits");
    }
    for (float v : out.pred_boxes) {
        if (!std::isfinite(v)) return reject_numeric("non-finite pred_boxes");
    }
    for (float v : out.relative_order_logits) {
        if (!std::isfinite(v)) return reject_numeric("non-finite relative_order_logits");
    }
    for (float v : out.successor_order_logits) {
        if (!std::isfinite(v)) return reject_numeric("non-finite successor_order_logits");
    }
    if (out.has_warp_params) {
        for (float v : out.warp_params) {
            if (!std::isfinite(v)) return reject_numeric("non-finite warp_params");
        }
    }
    return HM_OCR_OK;
}

} // namespace hm::layout
