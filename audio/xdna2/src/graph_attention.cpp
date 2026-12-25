#include "graph_internal.hpp"

namespace hm::audio::xdna2::graph {

void Chunk::rotate(Out x, unsigned d, unsigned heads, unsigned start) {
    auto table = d == 96 ? tables.rope96 : tables.rope128;
    const size_t stride = d * heads;
    require(x.size() % stride == 0 && start + x.size() / stride <= table.size() / (2 * d),
            "rotary positions exceed verified table");
    for (size_t i = 0; i < x.size(); i += d) {
        row.clear();
        auto head = x.subspan(i, d);
        std::copy(head.begin(), head.end(), row.input.x);
        std::copy_n(table.data() + (start + i / stride) * 2 * d, 2 * d, row.aux.y);
        run(Op::Rope, d, head);
    }
}

// Row-major [time, heads, D]. Pack K by head and V transposed without
// rounding. Tile only the output dimension, never the dot reduction.
void Chunk::attend(In q, In k, In v, Out out, unsigned d, unsigned kv_heads, bool causal) {
    const unsigned q_stride = 8 * d, kv_stride = kv_heads * d;
    const unsigned m = q.size() / q_stride, n = k.size() / kv_stride;
    require(m && n && n <= 4096 && (!causal || n >= m) && q.size() == m * q_stride &&
            k.size() == n * kv_stride && v.size() == k.size() && out.size() == q.size(),
            "invalid attention shape");
    auto scores = lane(7, n);
    for (unsigned i = 0; i < m; ++i) {
        // Omit the masked suffix, including stale speculative KV.
        const unsigned len = causal ? n - m + i + 1 : n;
        auto s = scores.first(len);
        for (unsigned h = 0; h < 8; ++h) {
            const unsigned kv = (h / (8 / kv_heads)) * d;
            const unsigned offset = i * q_stride + h * d;
            for (unsigned j = 0; j < len;) {
                const auto count = std::min(len - j, 8192u / d);
                row.clear();
                std::copy_n(q.data() + offset, d, row.input.x);
                for (unsigned a = 0; a < count; ++a)
                    std::copy_n(k.data() + (j + a) * kv_stride + kv, d, row.aux.y + a * d);
                run(Op::Dot, d, s.subspan(j, count), count);
                j += count;
            }
            rows(d == 96 ? Op::Scale96 : Op::Scale128, s, s, len);
            rows(Op::Softmax, s, s, len);
            for (unsigned j = 0; j < d;) {
                const auto count = std::min(d - j, 8192u / len);
                row.clear();
                std::copy(s.begin(), s.end(), row.input.x);
                for (unsigned a = 0; a < count; ++a)
                    for (unsigned t = 0; t < len; ++t)
                        row.aux.y[a * len + t] = v[t * kv_stride + kv + j + a];
                run(Op::Dot, len, out.subspan(offset + j, count), count);
                j += count;
            }
        }
    }
}

void Chunk::cross_kv(In bridge) {
    for (unsigned i = 0; i < kDecoderLayerCount; ++i) {
        const auto p = "transf_decoder._decoder.layers." + std::to_string(i) + ".cross_attention.";
        auto k = lease->cross(i, false, frames);
        linear(p + "k_proj", bridge, k);
        rows(Op::RmsNorm, k, k, 128, {}, p + "k_norm.weight");
        linear(p + "v_proj", bridge, lease->cross(i, true, frames));
    }
}

void Chunk::decode_block(Out x, unsigned layer, unsigned start) {
    const auto p = "transf_decoder._decoder.layers." + std::to_string(layer) + ".";
    auto a = lane(1, x.size()), q = lane(2, x.size()), heads = lane(3, x.size());
    for (bool cross : {false, true}) {
        const auto att = p + (cross ? "cross_attention." : "self_attention.");
        rows(Op::RmsNorm, x, a, 1024, {}, p + (cross ? "cross_norm.weight" : "self_norm.weight"));
        linear(att + "q_proj", a, q);
        rows(Op::RmsNorm, q, q, 128, {}, att + "q_norm.weight");
        if (cross) {
            attend(q, lease->cross(layer, false, frames), lease->cross(layer, true, frames),
                   heads, 128, 8, false);
        } else {
            const unsigned end = start + budget.verify_k;
            auto k = lease->self(layer, false, end), v = lease->self(layer, true, end);
            auto appended = k.subspan(start * 512);
            linear(att + "k_proj", a, appended);
            linear(att + "v_proj", a, v.subspan(start * 512));
            rows(Op::RmsNorm, appended, appended, 128, {}, att + "k_norm.weight");
            rotate(q, 128, 8, start);
            rotate(appended, 128, 4, start);
            attend(q, k, v, heads, 128, 4, true);
        }
        linear(att + "o_proj", heads, a);
        rows(Op::Residual, x, x, 1024, a);
    }
    ffn(x, p + "ffn_norm", p + "ffn", false);
}

hm_audio_status_t Chunk::decode(uint32_t start, std::span<const uint32_t> input,
                                std::span<uint32_t> greedy, std::string &err) {
    if (failed || !frames || start > prefix || input.empty() || input.size() > kMaxCtcVerifyK ||
        start > rowops::kDecoderPositions - input.size() || greedy.size() != input.size() ||
        std::any_of(input.begin(), input.end(), [](auto id) { return id >= kDecoderVocabSize; })) {
        err = "invalid graph token span, KV position or state";
        return HM_AUDIO_ERR_INVALID;
    }
    failed = true; // Never reuse partly overwritten KV after a failed dispatch.
    try {
        const unsigned m = input.size();
        budget = {};
        budget.kind = OperationKind::DecoderVerify;
        budget.batch_size = 1;
        budget.verify_k = m;
        budget.cross_kv_bytes = frames * kCrossKvBytesPerEncFrame;
        budget.self_kv_bytes = (start + m) * kSelfKvBytesPerToken;
        auto x = lane(0, m * 1024);
        const std::string root = "transf_decoder._decoder.";
        const auto &embedding = tensor(root + "embedding.token_embedding.weight");
        for (unsigned i = 0; i < m; ++i) {
            row.clear();
            read(embedding, (input[i] / 8) * 8192, row.aux.y);
            run(Op::Embedding, 1024, x.subspan(i * 1024, 1024), 1024, input[i]);
        }
        for (unsigned i = 0; i < kDecoderLayerCount; ++i) decode_block(x, i, start);
        rows(Op::RmsNorm, x, x, 1024, {}, root + "final_norm.weight");
        auto logits = lease->activation(1, 0, m * kDecoderVocabSize);
        linear(root + "embedding.token_embedding", x, logits);
        std::array<uint32_t, kMaxCtcVerifyK> ids{};
        argmax(logits, std::span(ids).first(m), kDecoderVocabSize);
        std::copy_n(ids.begin(), m, greedy.begin());
        prefix = start + m;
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
