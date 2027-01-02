#include "graph_internal.hpp"

namespace hm::audio::xdna2::graph {

// Keep only the valid time prefix after each convolution. Each next 3x3
// stencil sees zero outside that prefix, including the original masked frame.
void Chunk::subsample(In mel, Out hidden) {
    unsigned time = budget.bucket.valid_frames, freq = kMelBins, channels = 1;
    In src = mel.first(time * freq);
    const std::string base = "encoder.pre_encode.conv.";
    for (unsigned stage : {0, 2, 5}) {
        const auto name = base + std::to_string(stage);
        const auto &w = tensor(name + ".weight"), &b = tensor(name + ".bias");
        const unsigned t2 = (time + 1) / 2, f2 = freq / 2;
        auto dst = lease->activation(stage != 0, 0, t2 * f2 * 256);
        require(!dst.empty(), "subsample output exceeds activation bank");
        // The fused first convolution packs all patches in the opposite
        // bank. Largest legal input is 112,000 rows x 9 BF16 elements.
        auto patches = stage || bank.fused.empty() ? Out{} : lease->activation(1, 0, t2 * f2 * 9);
        if (!stage && !bank.fused.empty()) require(!patches.empty(), "patch buffer too small");
        for (unsigned t = 0; t < t2; ++t) {
            for (unsigned f = 0; f < f2; ++f) {
                uint16_t *window = row.input.x;
                if (!patches.empty()) {
                    window = patches.data() + (t * f2 + f) * 9;
                    std::fill_n(window, 9, 0);
                } else row.clear();
                for (int tap = 0; tap < 9; ++tap) {
                    const int a = 2 * int(t) + tap / 3 - 1, z = 2 * int(f) + tap % 3 - 1;
                    if (a < 0 || z < 0 || unsigned(a) >= time || unsigned(z) >= freq) continue;
                    const auto pos = (a * freq + z) * channels;
                    std::copy_n(src.data() + pos, channels, window + tap * channels);
                }
                if (!patches.empty()) continue;
                auto out = dst.subspan((t * f2 + f) * 256, 256);
                read(w, 0, {row.aux.y, 256 * 9});
                if (stage == 0) {
                    read(b, 0, {row.input.x + 9, 256});
                    run(Op::LinearBias, 9, out, 256);
                } else {
                    read(b, 0, {row.aux.y + 256 * 9, 256});
                    run(Op::Depthwise9, 256, out);
                }
            }
        }
        if (!patches.empty()) linear(name, patches, dst, true);
        if (stage) {
            auto point = lease->activation(0, 0, dst.size());
            linear(base + std::to_string(stage + 1), dst, point, true);
            dst = point;
        }
        rows(Op::Silu, dst, dst, 4096);
        time = t2;
        freq = f2;
        channels = 256;
        src = dst;
    }
    // Conv transport is [time,frequency,channel]. The published linear input
    // flattens [time,channel,frequency], with frequency varying fastest.
    auto flat = lease->activation(1, 0, src.size());
    require(time == frames && freq == 16 && !flat.empty(), "invalid subsampling extent");
    for (unsigned t = 0; t < time; ++t)
        for (unsigned f = 0; f < freq; ++f)
            for (unsigned c = 0; c < channels; ++c)
                flat[(t * channels + c) * freq + f] = src[(t * freq + f) * channels + c];
    linear("encoder.pre_encode.out", flat, hidden, true);
}

void Chunk::convolution(Out x, const std::string &base) {
    const auto p = base + "conv.";
    auto a = lane(1, x.size()), both = lane(2, 2 * x.size()), glu = lane(3, x.size());
    rows(Op::RmsNorm, x, a, 768, {}, base + "norm_conv.weight");
    linear(p + "pointwise_conv1", a, both, true);
    rows(Op::Glu, both, glu, 768);
    const auto &w = tensor(p + "depthwise_conv.weight"), &b = tensor(p + "depthwise_conv.bias");
    for (unsigned t = 0; t < frames; ++t) {
        row.clear();
        for (int tap = 0; tap < 9; ++tap) {
            const int i = int(t) + tap - 4;
            if (i >= 0 && unsigned(i) < frames)
                std::copy_n(glu.data() + i * 768, 768, row.input.x + tap * 768);
        }
        read(w, 0, {row.aux.y, 9 * 768});
        read(b, 0, {row.aux.y + 9 * 768, 768});
        auto y = a.subspan(t * 768, 768);
        run(Op::Depthwise9, 768, y);
        row.clear();
        std::copy(y.begin(), y.end(), row.input.x);
        unsigned j = 0;
        for (auto field : {"weight", "bias", "running_mean", "running_var"}) {
            read(tensor(p + "batch_norm." + field), 0, {row.aux.y + j * 768, 768});
            ++j;
        }
        run(Op::BatchNorm, 768, y);
    }
    rows(Op::Silu, a, a, 768);
    linear(p + "pointwise_conv2", a, glu, true);
    rows(Op::Residual, x, x, 768, glu);
}

void Chunk::encode_block(Out x, const std::string &base) {
    ffn(x, base + "norm_feed_forward1", base + "feed_forward1", true);
    const auto p = base + "self_attn.";
    auto a = lane(1, x.size()), q = lane(2, x.size()), k = lane(3, x.size());
    auto v = lane(4, x.size()), heads = lane(5, x.size());
    rows(Op::RmsNorm, x, a, 768, {}, base + "norm_self_att.weight");
    linear(p + "linear_q", a, q);
    linear(p + "linear_k", a, k);
    linear(p + "linear_v", a, v);
    rows(Op::RmsNorm, q, q, 96, {}, p + "q_norm.weight");
    rows(Op::RmsNorm, k, k, 96, {}, p + "k_norm.weight");
    rotate(q, 96, 8, 0);
    rotate(k, 96, 8, 0);
    attend(q, k, v, heads, 96, 8, false);
    linear(p + "linear_out", heads, a, true);
    rows(Op::Residual, x, x, 768, a);
    convolution(x, base);
    ffn(x, base + "norm_feed_forward2", base + "feed_forward2", true);
}

hm_audio_status_t Chunk::encode(const BucketSelection &sel, In mel, std::span<uint32_t> ctc,
                                std::string &err) {
    BucketSelection exact{};
    if (failed || frames || !select_bucket(sel.input_frames, sel.valid_frames, 0, exact, err) ||
        sel.bucket.index != exact.bucket.index || sel.valid_enc_frames != exact.valid_enc_frames ||
        mel.size() != exact.bucket.mel_frames_cap * kMelBins || ctc.size() != exact.valid_enc_frames ||
        std::any_of(mel.begin(), mel.begin() + exact.valid_frames * kMelBins,
                    [](uint16_t bits) { return (bits & 0x7f80u) == 0x7f80u; })) {
        err = "invalid graph mel span, CTC length or state";
        return HM_AUDIO_ERR_INVALID;
    }
    failed = true;
    try {
        budget.bucket = exact;
        frames = exact.valid_enc_frames;
        auto input = lease->mel(0, exact.bucket.mel_frames_cap);
        std::copy_n(mel.begin(), exact.valid_frames * kMelBins, input.begin());
        std::fill(input.begin() + exact.valid_frames * kMelBins, input.end(), 0);
        auto x = lane(0, frames * 768);
        subsample(input, x);
        std::array<uint32_t, 438> ids{};
        for (unsigned i = 0; i < kEncoderLayerCount; ++i) {
            encode_block(x, "encoder.layers." + std::to_string(i) + ".");
            if (i == 8) {
                auto logits = lease->activation(1, 0, frames * kAlignmentCtcClasses);
                linear("aux_ctc.heads.8.net.1", x, logits, true);
                argmax(logits, std::span(ids).first(frames), kAlignmentCtcClasses);
            }
        }
        rows(Op::RmsNorm, x, x, 768, {}, "encoder.final_norm.weight");
        auto bridge = lane(1, frames * 1024);
        linear("transf_decoder._decoder.encoder_bridge", x, bridge);
        cross_kv(bridge);
        std::copy_n(ids.begin(), frames, ctc.begin());
        failed = false;
        return HM_AUDIO_OK;
    } catch (const Failure &f) {
        err = f.reason;
        return f.code;
    } catch (const std::exception &e) {
        err = e.what();
        return HM_AUDIO_ERR_BACKEND;
    }
}

} // namespace hm::audio::xdna2::graph
