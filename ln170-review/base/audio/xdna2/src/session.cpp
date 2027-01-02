#include "session.hpp"

#include <algorithm>
#include <cstring>

namespace hm::audio::xdna2 {

hm_audio_status_t start_chunk(PluginContext &ctx, SessionState &s, const BucketSelection &sel,
                              const void *data, uint32_t kind, std::string &err) {
    if (!sel.valid_frames || sel.valid_frames >= sel.input_frames ||
        sel.input_frames > sel.bucket.mel_frames_cap || sel.bucket.mel_frames_cap > kMaxMelFrames ||
        sel.valid_enc_frames != subsample_enc_frames(sel.valid_frames) ||
        !data || s.cancelled || s.chunk || s.prompt_ids.empty() || s.prompt_ids.size() > 32 ||
        (kind != HM_AUDIO_BO_KIND_MEL_F32 && kind != HM_AUDIO_BO_KIND_MEL_BF16)) {
        err = "invalid mel input or session state";
        return HM_AUDIO_ERR_INVALID;
    }
    if ((!ctx.open_chunk && !ctx.graph) || ctx.executor.faulted()) {
        err = "NPU graph unavailable";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    // The caller may only supply valid_frames rows. Zero the entire bucket tail.
    std::vector<uint16_t> mel(size_t(sel.bucket.mel_frames_cap) * kMelBins);
    struct Scrub {
        std::vector<uint16_t> &mel;
        ~Scrub() { ::explicit_bzero(mel.data(), mel.size() * sizeof(uint16_t)); }
    } scrub{mel};
    const auto *src = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < size_t(sel.valid_frames) * kMelBins; ++i) {
        if (kind == HM_AUDIO_BO_KIND_MEL_F32) {
            uint32_t bits;
            std::memcpy(&bits, src + 4 * i, 4);
            if ((bits & 0x7f800000u) == 0x7f800000u) {
                err = "non-finite FP32 mel input";
                return HM_AUDIO_ERR_INVALID;
            }
            // IEEE round-to-nearest, ties to even, including subnormals and signed zero.
            mel[i] = uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
        } else {
            std::memcpy(&mel[i], src + 2 * i, 2);
        }
        if ((mel[i] & 0x7f80u) == 0x7f80u) {
            err = "mel value outside finite BF16 range";
            return HM_AUDIO_ERR_INVALID;
        }
    }

    auto chunk = ctx.graph ? ctx.graph->open(err) : ctx.open_chunk(ctx);
    if (!chunk) {
        if (err.empty()) err = "NPU chunk allocation failed";
        return HM_AUDIO_ERR_BACKEND;
    }
    std::vector<uint32_t> frames(sel.valid_enc_frames, kInvalidTokenId);
    auto st = chunk->encode(sel, mel, frames, err);
    if (st != HM_AUDIO_OK) return st;
    for (auto id : frames) {
        if (id >= kAlignmentCtcClasses) {
            err = "invalid CTC argmax readback";
            return HM_AUDIO_ERR_BACKEND;
        }
    }
    collapse_ctc_frames(frames.data(), frames.size(), kDefaultCtcBlankId, ctx.tokenizer, s.draft);

    std::array<uint32_t, kMaxCtcVerifyK> ids;
    const auto prompt = std::span(s.prompt_ids);
    for (size_t pos = 0; pos < prompt.size();) {
        const auto count = std::min(ids.size(), prompt.size() - pos);
        ids.fill(kInvalidTokenId);
        st = chunk->decode(uint32_t(pos), prompt.subspan(pos, count),
                           std::span(ids).first(count), err);
        if (st != HM_AUDIO_OK) return st;
        s.last_token = ids[count - 1];
        if (s.last_token >= kDecoderVocabSize) {
            err = "invalid prompt argmax readback";
            return HM_AUDIO_ERR_BACKEND;
        }
        pos += count;
    }
    s.kv_len = uint32_t(prompt.size());
    s.first = true;
    s.ctc_spec.reset();
    s.chunk = std::move(chunk);
    return HM_AUDIO_OK;
}

hm_audio_status_t decode_step(PluginContext &ctx, SessionState &s,
                              const std::vector<uint32_t> &draft, CtcVerifyResult &out,
                              std::string &err) {
    if (!s.chunk || s.cancelled || draft.size() >= kMaxCtcVerifyK ||
        s.ctc_spec.total_emitted() + draft.size() >= s.max_decoder_tokens ||
        std::any_of(draft.begin(), draft.end(), [](auto id) { return id >= kDecoderVocabSize; })) {
        err = "invalid decode state, draft, or token limit";
        return HM_AUDIO_ERR_INVALID;
    }
    // Prefill already predicted the first token. After each pass only the verified
    // inputs count toward KV, so the next pass overwrites every rejected position.
    const uint32_t before = s.kv_len - uint32_t(s.first);
    if (before + draft.size() >= 4096) {
        err = "decoder context exhausted";
        return HM_AUDIO_ERR_INVALID;
    }
    auto chunk = std::move(s.chunk);
    std::array<uint32_t, kMaxCtcVerifyK> input{}, greedy;
    greedy.fill(kInvalidTokenId);
    input[0] = s.last_token;
    std::copy(draft.begin(), draft.end(), input.begin() + 1);
    const size_t rows = draft.size() + 1;
    const size_t skip = s.first ? 1 : 0;
    if (skip) greedy[0] = s.last_token;
    if (rows > skip) {
        auto st = chunk->decode(s.kv_len, std::span(input).subspan(skip, rows - skip),
                                std::span(greedy).subspan(skip, rows - skip), err);
        if (st != HM_AUDIO_OK) return st;
    }
    for (size_t i = 0; i < rows; ++i) {
        if (greedy[i] >= kDecoderVocabSize) {
            err = "invalid decoder argmax readback";
            return HM_AUDIO_ERR_BACKEND;
        }
    }
    if (!s.ctc_spec.verify_greedy_step(draft, greedy.data(), rows, before, ctx.tokenizer, out, err))
        return HM_AUDIO_ERR_BACKEND;
    s.kv_len = out.kv_len_after;
    s.last_token = out.emitted_tokens.back();
    s.first = false;
    if (!out.hit_eos && s.ctc_spec.total_emitted() < s.max_decoder_tokens && s.kv_len < 4096)
        s.chunk = std::move(chunk);
    return HM_AUDIO_OK;
}

} // namespace hm::audio::xdna2
