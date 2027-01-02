#include "df2_capture.hpp"
#include "runtime_internal.hpp"

#include <hip/hip_runtime.h>
#include <openssl/evp.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace hmrt::df2 {

namespace {

bool set_err(std::string *err, const std::string &msg) {
    if (err) *err = msg;
    return false;
}

size_t align256(size_t bytes) { return (bytes + 255u) & ~size_t(255u); }

uint32_t rd_u32_le(const uint8_t *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) |
           (uint32_t(p[3]) << 24);
}

void wr_u32_le(uint8_t *p, uint32_t v) {
    p[0] = uint8_t(v & 0xFFu);
    p[1] = uint8_t((v >> 8) & 0xFFu);
    p[2] = uint8_t((v >> 16) & 0xFFu);
    p[3] = uint8_t((v >> 24) & 0xFFu);
}

void pack_header(const Header &h, uint8_t out[sizeof(Header)]) {
    std::memcpy(out, h.magic, 8);
    wr_u32_le(out + 8, h.version);
    wr_u32_le(out + 12, h.flags);
    wr_u32_le(out + 16, h.n);
    wr_u32_le(out + 20, h.p);
    wr_u32_le(out + 24, h.teacher_k);
    wr_u32_le(out + 28, h.n_taps);
    wr_u32_le(out + 32, h.n_stages);
    wr_u32_le(out + 36, h.reserved);
    std::memcpy(out + 40, h.target_id, 32);
    std::memcpy(out + 72, h.tokenizer_id, 32);
    std::memcpy(out + 104, h.checksum, 32);
}

Header unpack_header(const uint8_t in[sizeof(Header)]) {
    Header h{};
    std::memcpy(h.magic, in, 8);
    h.version = rd_u32_le(in + 8);
    h.flags = rd_u32_le(in + 12);
    h.n = rd_u32_le(in + 16);
    h.p = rd_u32_le(in + 20);
    h.teacher_k = rd_u32_le(in + 24);
    h.n_taps = rd_u32_le(in + 28);
    h.n_stages = rd_u32_le(in + 32);
    h.reserved = rd_u32_le(in + 36);
    std::memcpy(h.target_id, in + 40, 32);
    std::memcpy(h.tokenizer_id, in + 72, 32);
    std::memcpy(h.checksum, in + 104, 32);
    return h;
}

bool check_picks_row(const int32_t *picks, uint32_t abs_pos, std::string *err) {
    const uint32_t time_limit = abs_pos + 1u;
    const uint32_t expected_valid = std::min<uint32_t>(time_limit, uint32_t(kIndexTopK));
    std::array<int32_t, kIndexTopK> seen{};
    uint32_t n_valid = 0;
    for (int i = 0; i < kIndexTopK; ++i) {
        const int32_t v = picks[i];
        if (v < -1 || (v >= 0 && uint32_t(v) >= time_limit))
            return set_err(err, "noncausal pick detected");
        if (v >= 0) seen[n_valid++] = v;
    }
    if (n_valid != expected_valid) return set_err(err, "missing causal picks");
    std::sort(seen.begin(), seen.begin() + n_valid);
    for (uint32_t i = 1; i < n_valid; ++i) {
        if (seen[i] == seen[i - 1]) return set_err(err, "duplicate pick detected");
    }
    return true;
}

bool all_bf16_finite(const uint16_t *data, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (!bf16_isfinite(data[i])) return false;
    }
    return true;
}

bool any_u16_nonzero(const uint16_t *data, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (data[i] != 0) return true;
    }
    return false;
}

bool write_all(int fd, const uint8_t *buf, size_t n) {
    size_t off = 0;
    while (off < n) {
        ssize_t w = ::write(fd, buf + off, n - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        off += size_t(w);
    }
    return true;
}

} // namespace

size_t stage_bytes(uint32_t max_rows) {
    if (!max_rows) return 0;
    const size_t r = max_rows;
    return align256(size_t(kTaps) * r * size_t(kHidden) * 2u) +
           align256(r * size_t(kKVDim) * 2u) +
           align256(size_t(kStages) * r * size_t(kKVDim) * 2u) +
           align256(size_t(kStages) * r * size_t(kIndexTopK) * 4u);
}

bool parse_hex32(const char *hex, std::array<uint8_t, 32> &out) {
    if (!hex || std::strlen(hex) != 64) return false;
    auto nibble = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    for (size_t i = 0; i < 32; ++i) {
        int hi = nibble(hex[2 * i]), lo = nibble(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = uint8_t((hi << 4) | lo);
    }
    return true;
}

bool bf16_isfinite(uint16_t bits) { return (bits & 0x7F80u) != 0x7F80u; }

bool compute_header_payload_sha256(const Header &hdr, const uint8_t *payload, size_t payload_bytes,
                                   uint8_t out_sha[32]) {
    uint8_t raw_hdr[sizeof(Header)];
    pack_header(hdr, raw_hdr);
    EVP_MD_CTX *ctx = EVP_MD_CTX_new();
    if (!ctx) return false;
    unsigned int out_len = 0;
    bool ok = EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) == 1 &&
              EVP_DigestUpdate(ctx, raw_hdr, offsetof(Header, checksum)) == 1 &&
              (payload_bytes == 0 || EVP_DigestUpdate(ctx, payload, payload_bytes) == 1) &&
              EVP_DigestFinal_ex(ctx, out_sha, &out_len) == 1 && out_len == 32u;
    EVP_MD_CTX_free(ctx);
    return ok;
}

void CaptureSession::ensure_ids() {
    if (initialized) return;
    parse_hex32(kDefaultTargetIdHex, target_id);
    parse_hex32(kDefaultTokenizerIdHex, tokenizer_id);
    initialized = true;
}

SeqCapture &CaptureSession::get_or_create(uint32_t seq_id) {
    ensure_ids();
    auto &s = seqs[seq_id];
    s.seq_id = seq_id;
    return s;
}

bool SeqCapture::commit_host_span(const StepMasks &masks, uint32_t p0, uint32_t valid_rows,
                                  bool prefill, const uint32_t *step_tokens,
                                  const std::array<const uint16_t *, kTaps> &step_taps,
                                  const uint16_t *step_kv,
                                  const std::array<const uint16_t *, kStages> &step_win,
                                  const std::array<const int32_t *, kStages> &step_picks,
                                  std::string *err) {
    if (!masks.complete()) {
        return set_err(err, "incomplete DF2TRC2 step staging masks (refusing to synthesize)");
    }
    if (valid_rows == 0 || !step_tokens || !step_kv) {
        return set_err(err, "empty commit span or null buffer");
    }
    if (!prefill && p0 == 0) {
        return set_err(err, "decode anchor commit refused at processed == 0");
    }
    if (p0 != committed_rows()) {
        return set_err(err, "non-contiguous DF2TRC2 capture commit position");
    }
    if (uint64_t(p0) + valid_rows > kMaxSeqLen) {
        return set_err(err, "DF2TRC2 capture sequence exceeds kMaxSeqLen");
    }
    for (uint32_t t = 0; t < kTaps; ++t) {
        if (!step_taps[t]) return set_err(err, "null tap buffer");
        if (!all_bf16_finite(step_taps[t], size_t(valid_rows) * size_t(kHidden)))
            return set_err(err, "non-finite BF16 in target hidden tap");
    }
    if (!all_bf16_finite(step_kv, size_t(valid_rows) * size_t(kKVDim)))
        return set_err(err, "non-finite BF16 in Layer-20 global KV");
    for (uint32_t s = 0; s < kStages; ++s) {
        if (!step_win[s] || !step_picks[s]) return set_err(err, "null window/picks buffer");
        if (!all_bf16_finite(step_win[s], size_t(valid_rows) * size_t(kKVDim)))
            return set_err(err, "non-finite BF16 in stage window KV");
    }
    for (uint32_t r = 0; r < valid_rows; ++r) {
        if (step_tokens[r] >= uint32_t(kVocab) || step_tokens[r] == kImageToken)
            return set_err(err, "token out of text vocab range");
        for (uint32_t s = 0; s < kStages; ++s) {
            if (!check_picks_row(step_picks[s] + size_t(r) * kIndexTopK, p0 + r, err))
                return false;
        }
    }

    if (prefill) {
        if (prompt_locked) return set_err(err, "prefill commit after decode started");
        prompt = p0 + valid_rows;
    } else {
        if (prompt == 0) return set_err(err, "decode commit without prompt");
        prompt_locked = true;
    }

    for (uint32_t r = 0; r < valid_rows; ++r) tokens.push_back(int32_t(step_tokens[r]));
    for (uint32_t t = 0; t < kTaps; ++t) {
        const size_t n_el = size_t(valid_rows) * size_t(kHidden);
        taps[t].insert(taps[t].end(), step_taps[t], step_taps[t] + n_el);
    }
    const size_t kv_el = size_t(valid_rows) * size_t(kKVDim);
    global_kv.insert(global_kv.end(), step_kv, step_kv + kv_el);
    for (uint32_t s = 0; s < kStages; ++s) {
        windows[s].insert(windows[s].end(), step_win[s], step_win[s] + kv_el);
        const size_t p_el = size_t(valid_rows) * size_t(kIndexTopK);
        picks[s].insert(picks[s].end(), step_picks[s], step_picks[s] + p_el);
    }
    return true;
}

bool SeqCapture::export_trace(TraceBuffer &out, bool full_hidden, bool synthetic,
                              const std::array<uint8_t, 32> &target_id,
                              const std::array<uint8_t, 32> &tokenizer_id,
                              std::string *err) const {
    const uint32_t n = committed_rows();
    const uint32_t p = prompt;
    if (p == 0 || n < p + kMinTail || n > kMaxSeqLen) {
        return set_err(err, "insufficient committed rows for DF2TRC2 export");
    }
    const uint32_t c = n - p + 1u;
    const uint32_t h_rows = full_hidden ? n : c;
    const uint32_t h_off = full_hidden ? 0u : (p - 1u);
    const uint32_t win_origin = p > uint32_t(kWindow) ? (p - uint32_t(kWindow)) : 0u;
    const uint32_t w_len = n - win_origin;

    out = TraceBuffer{};
    out.flags = (synthetic ? kFlagSynthetic : 0u) | (full_hidden ? kFlagFullHidden : 0u);
    out.prompt = p;
    out.teacher_k = 0;
    out.target_id = target_id;
    out.tokenizer_id = tokenizer_id;
    out.tokens = tokens;

    out.taps.resize(size_t(kTaps) * size_t(h_rows) * size_t(kHidden));
    for (uint32_t t = 0; t < kTaps; ++t) {
        const uint16_t *src = taps[t].data() + size_t(h_off) * size_t(kHidden);
        uint16_t *dst = out.taps.data() + size_t(t) * size_t(h_rows) * size_t(kHidden);
        std::memcpy(dst, src, size_t(h_rows) * size_t(kHidden) * sizeof(uint16_t));
    }

    out.global_kv = global_kv;

    out.windows.resize(size_t(kStages) * size_t(w_len) * size_t(kKVDim));
    for (uint32_t s = 0; s < kStages; ++s) {
        const uint16_t *src = windows[s].data() + size_t(win_origin) * size_t(kKVDim);
        uint16_t *dst = out.windows.data() + size_t(s) * size_t(w_len) * size_t(kKVDim);
        std::memcpy(dst, src, size_t(w_len) * size_t(kKVDim) * sizeof(uint16_t));
    }

    out.picks.resize(size_t(kStages) * size_t(c) * size_t(kIndexTopK));
    for (uint32_t s = 0; s < kStages; ++s) {
        const int32_t *src = picks[s].data() + size_t(p - 1u) * size_t(kIndexTopK);
        int32_t *dst = out.picks.data() + size_t(s) * size_t(c) * size_t(kIndexTopK);
        std::memcpy(dst, src, size_t(c) * size_t(kIndexTopK) * sizeof(int32_t));
    }
    return true;
}

bool validate_trace(const TraceBuffer &buf, bool allow_synthetic, std::string *err) {
    if ((buf.flags & ~kAllFlagsMask) != 0) return set_err(err, "unknown DF2TRC2 flags");
    const bool is_synth = (buf.flags & kFlagSynthetic) != 0;
    const bool has_pre = (buf.flags & kFlagHasPreNorm) != 0;
    const bool is_full = (buf.flags & kFlagFullHidden) != 0;
    const bool has_sampled = (buf.flags & kFlagHasSampledMeta) != 0;
    if (is_synth && !allow_synthetic) return set_err(err, "synthetic trace forbidden in real mode");

    const size_t n_sz = buf.tokens.size();
    if (n_sz > kMaxSeqLen || buf.prompt < 1u || n_sz < size_t(buf.prompt) + kMinTail)
        return set_err(err, "bad DF2TRC2 sequence/prompt dimensions");
    const uint32_t n = uint32_t(n_sz);
    const uint32_t p = buf.prompt;
    const uint32_t tk = buf.teacher_k;
    if (tk > kMaxTeacherK) return set_err(err, "bad DF2TRC2 teacher_k");

    for (uint32_t i = 0; i < n; ++i) {
        int32_t tok = buf.tokens[i];
        if (tok < 0 || tok >= kVocab || uint32_t(tok) == kImageToken)
            return set_err(err, "token out of range or image token present");
        if (i >= p && i + 1u < n && uint32_t(tok) == kEosId)
            return set_err(err, "trajectory extends after EOS");
    }

    const uint32_t c = n - p + 1u;
    const uint32_t h = is_full ? n : c;
    const uint32_t win_origin = p > uint32_t(kWindow) ? (p - uint32_t(kWindow)) : 0u;
    const uint32_t w_len = n - win_origin;

    const size_t tap_plane = size_t(h) * size_t(kHidden);
    if (buf.taps.size() != size_t(kTaps) * tap_plane) return set_err(err, "invalid taps size");
    if (!all_bf16_finite(buf.taps.data(), buf.taps.size()))
        return set_err(err, "non-finite taps_bf16");

    if (has_pre) {
        if (buf.pre_norm.size() != tap_plane) return set_err(err, "invalid pre_norm size");
        if (!all_bf16_finite(buf.pre_norm.data(), buf.pre_norm.size()))
            return set_err(err, "non-finite pre_norm_bf16");
    } else if (!buf.pre_norm.empty()) {
        return set_err(err, "unexpected pre_norm data without flag");
    }

    if (buf.global_kv.size() != size_t(n) * size_t(kKVDim))
        return set_err(err, "invalid global_kv size");
    if (!all_bf16_finite(buf.global_kv.data(), buf.global_kv.size()))
        return set_err(err, "non-finite global_kv_bf16");

    const size_t win_plane = size_t(w_len) * size_t(kKVDim);
    if (buf.windows.size() != size_t(kStages) * win_plane)
        return set_err(err, "invalid windows size");
    if (!all_bf16_finite(buf.windows.data(), buf.windows.size()))
        return set_err(err, "non-finite windows_bf16");

    const size_t pick_plane = size_t(c) * size_t(kIndexTopK);
    if (buf.picks.size() != size_t(kStages) * pick_plane)
        return set_err(err, "invalid picks size");
    for (uint32_t s = 0; s < kStages; ++s) {
        for (uint32_t idx = 0; idx < c; ++idx) {
            const int32_t *row =
                buf.picks.data() + (size_t(s) * c + idx) * size_t(kIndexTopK);
            if (!check_picks_row(row, p - 1u + idx, err)) return false;
        }
    }

    if (!is_synth) {
        for (uint32_t t = 0; t < kTaps; ++t) {
            if (!any_u16_nonzero(buf.taps.data() + size_t(t) * tap_plane, tap_plane))
                return set_err(err, "real DF2TRC2 tap is identically zero (missing real feature)");
        }
        if (!any_u16_nonzero(buf.global_kv.data(), buf.global_kv.size()))
            return set_err(err, "real DF2TRC2 Layer-20 global_kv is identically zero");
        for (uint32_t s = 0; s < kStages; ++s) {
            if (!any_u16_nonzero(buf.windows.data() + size_t(s) * win_plane, win_plane))
                return set_err(err, "real DF2TRC2 stage window is identically zero");
        }
        if (tk < kMinRealTeacherK)
            return set_err(err, "real DF2TRC2 requires teacher_k >= 32");
    }

    if (tk > 0) {
        if (buf.teacher_ids.size() != size_t(n) * size_t(tk) ||
            buf.teacher_logp.size() != size_t(n) * size_t(tk + 1u))
            return set_err(err, "invalid teacher_ids/teacher_logp size");
        std::vector<int32_t> sorted_ids(tk);
        for (uint32_t r = 0; r < n; ++r) {
            const int32_t *ids = buf.teacher_ids.data() + size_t(r) * tk;
            const float *lp = buf.teacher_logp.data() + size_t(r) * (tk + 1u);
            double sum_p = 0.0;
            for (uint32_t j = 0; j < tk; ++j) {
                if (ids[j] < 0 || ids[j] >= kVocab)
                    return set_err(err, "out-of-range teacher_id");
                sorted_ids[j] = ids[j];
                if (!std::isfinite(lp[j]) || lp[j] > 1e-6f)
                    return set_err(err, "invalid teacher_logp");
                if (j > 0 && lp[j] > lp[j - 1] + 1e-6f)
                    return set_err(err, "unsorted teacher_logp");
                sum_p += std::exp(double(lp[j]));
            }
            if (!std::isfinite(lp[tk]) || lp[tk] > 1e-6f)
                return set_err(err, "invalid tail teacher_logp");
            sum_p += std::exp(double(lp[tk]));
            if (!(sum_p > 0.0) || std::abs(std::log(sum_p)) >= 2e-5)
                return set_err(err, "unnormalized teacher_logp");
            std::sort(sorted_ids.begin(), sorted_ids.end());
            for (uint32_t j = 1; j < tk; ++j) {
                if (sorted_ids[j] == sorted_ids[j - 1])
                    return set_err(err, "duplicate teacher_id");
            }
        }
        if (!is_synth && !has_sampled) {
            for (uint32_t r = p - 1u; r + 1u < n; ++r) {
                if (buf.teacher_ids[size_t(r) * tk] != buf.tokens[r + 1u])
                    return set_err(err, "greedy replay disagrees with teacher top-1");
            }
        }
    } else if (!buf.teacher_ids.empty() || !buf.teacher_logp.empty()) {
        return set_err(err, "unexpected teacher data when teacher_k == 0");
    }

    if (has_sampled) {
        if (!std::isfinite(buf.sample_temp) || !(buf.sample_temp > 0.0f))
            return set_err(err, "invalid sample_temp");
        if (!std::isfinite(buf.sample_top_p) || !(buf.sample_top_p > 0.0f) ||
            buf.sample_top_p > 1.0f)
            return set_err(err, "invalid sample_top_p");
        if (buf.sample_top_k < 0 || buf.sample_top_k > kVocab)
            return set_err(err, "invalid sample_top_k");
    }
    return true;
}

bool serialize_trace(const TraceBuffer &buf, std::vector<uint8_t> &bytes, bool allow_synthetic,
                     std::string *err) {
    if (!validate_trace(buf, allow_synthetic, err)) return false;

    const bool has_pre = (buf.flags & kFlagHasPreNorm) != 0;
    const bool has_sampled = (buf.flags & kFlagHasSampledMeta) != 0;
    const size_t payload_bytes =
        buf.tokens.size() * sizeof(int32_t) + buf.taps.size() * sizeof(uint16_t) +
        (has_pre ? buf.pre_norm.size() * sizeof(uint16_t) : 0u) +
        buf.global_kv.size() * sizeof(uint16_t) + buf.windows.size() * sizeof(uint16_t) +
        buf.picks.size() * sizeof(int32_t) +
        (buf.teacher_k ? buf.teacher_ids.size() * sizeof(int32_t) +
                             buf.teacher_logp.size() * sizeof(float)
                       : 0u) +
        (has_sampled ? sizeof(float) + sizeof(float) + sizeof(int32_t) : 0u);

    if (sizeof(Header) + payload_bytes > kMaxTraceBytes)
        return set_err(err, "DF2TRC2 trace exceeds 1 GiB limit");

    Header hdr{};
    std::memcpy(hdr.magic, kMagicV2, 8);
    hdr.version = kVersion;
    hdr.flags = buf.flags;
    hdr.n = uint32_t(buf.tokens.size());
    hdr.p = buf.prompt;
    hdr.teacher_k = buf.teacher_k;
    hdr.n_taps = kTaps;
    hdr.n_stages = kStages;
    hdr.reserved = 0;
    std::memcpy(hdr.target_id, buf.target_id.data(), 32);
    std::memcpy(hdr.tokenizer_id, buf.tokenizer_id.data(), 32);

    bytes.resize(sizeof(Header) + payload_bytes);
    uint8_t *dst = bytes.data() + sizeof(Header);
    auto append = [&](const void *src, size_t nbytes) {
        if (nbytes) {
            std::memcpy(dst, src, nbytes);
            dst += nbytes;
        }
    };
    append(buf.tokens.data(), buf.tokens.size() * sizeof(int32_t));
    append(buf.taps.data(), buf.taps.size() * sizeof(uint16_t));
    if (has_pre) append(buf.pre_norm.data(), buf.pre_norm.size() * sizeof(uint16_t));
    append(buf.global_kv.data(), buf.global_kv.size() * sizeof(uint16_t));
    append(buf.windows.data(), buf.windows.size() * sizeof(uint16_t));
    append(buf.picks.data(), buf.picks.size() * sizeof(int32_t));
    if (buf.teacher_k) {
        append(buf.teacher_ids.data(), buf.teacher_ids.size() * sizeof(int32_t));
        append(buf.teacher_logp.data(), buf.teacher_logp.size() * sizeof(float));
    }
    if (has_sampled) {
        append(&buf.sample_temp, sizeof(float));
        append(&buf.sample_top_p, sizeof(float));
        append(&buf.sample_top_k, sizeof(int32_t));
    }
    if (size_t(dst - (bytes.data() + sizeof(Header))) != payload_bytes)
        return set_err(err, "internal payload size mismatch");

    if (!compute_header_payload_sha256(hdr, bytes.data() + sizeof(Header), payload_bytes,
                                       hdr.checksum))
        return set_err(err, "OpenSSL SHA-256 failed");
    pack_header(hdr, bytes.data());
    return true;
}

bool parse_trace_bytes(const uint8_t *data, size_t size, TraceBuffer &out, bool allow_synthetic,
                       std::string *err) {
    if (!data || size <= sizeof(Header) || size > kMaxTraceBytes)
        return set_err(err, "invalid DF2TRC2 trace size");
    if (std::memcmp(data, kMagicV1, 8) == 0) {
        return set_err(err,
                       "DF2TRC1 trace lacks Layer 8/14/20 taps and Layer 24 picks; refusing to "
                       "synthesize missing real features");
    }
    const Header hdr = unpack_header(data);
    if (std::memcmp(hdr.magic, kMagicV2, 8) != 0 || hdr.version != kVersion || hdr.reserved != 0)
        return set_err(err, "bad DF2TRC2 header magic/version/reserved");
    if (hdr.n_taps != kTaps || hdr.n_stages != kStages)
        return set_err(err, "bad DF2TRC2 n_taps/n_stages");
    if ((hdr.flags & ~kAllFlagsMask) != 0) return set_err(err, "unknown DF2TRC2 flags");

    uint8_t digest[32];
    if (!compute_header_payload_sha256(hdr, data + sizeof(Header), size - sizeof(Header), digest))
        return set_err(err, "OpenSSL SHA-256 failed");
    if (std::memcmp(digest, hdr.checksum, 32) != 0)
        return set_err(err, "DF2TRC2 checksum mismatch");

    const bool has_pre = (hdr.flags & kFlagHasPreNorm) != 0;
    const bool is_full = (hdr.flags & kFlagFullHidden) != 0;
    const bool has_sampled = (hdr.flags & kFlagHasSampledMeta) != 0;
    if (hdr.n > kMaxSeqLen || hdr.p < 1u || hdr.n < hdr.p + kMinTail ||
        hdr.teacher_k > kMaxTeacherK)
        return set_err(err, "bad DF2TRC2 header dimensions");

    const uint32_t n = hdr.n;
    const uint32_t p = hdr.p;
    const uint32_t c = n - p + 1u;
    const uint32_t h = is_full ? n : c;
    const uint32_t win_origin = p > uint32_t(kWindow) ? (p - uint32_t(kWindow)) : 0u;
    const uint32_t w_len = n - win_origin;

    out = TraceBuffer{};
    out.flags = hdr.flags;
    out.prompt = p;
    out.teacher_k = hdr.teacher_k;
    std::memcpy(out.target_id.data(), hdr.target_id, 32);
    std::memcpy(out.tokenizer_id.data(), hdr.tokenizer_id, 32);

    size_t off = sizeof(Header);
    auto take = [&](void *dst, size_t nbytes) -> bool {
        if (nbytes > size - off) return false;
        if (nbytes) std::memcpy(dst, data + off, nbytes);
        off += nbytes;
        return true;
    };

    out.tokens.resize(n);
    out.taps.resize(size_t(kTaps) * size_t(h) * size_t(kHidden));
    if (has_pre) out.pre_norm.resize(size_t(h) * size_t(kHidden));
    out.global_kv.resize(size_t(n) * size_t(kKVDim));
    out.windows.resize(size_t(kStages) * size_t(w_len) * size_t(kKVDim));
    out.picks.resize(size_t(kStages) * size_t(c) * size_t(kIndexTopK));
    if (hdr.teacher_k) {
        out.teacher_ids.resize(size_t(n) * size_t(hdr.teacher_k));
        out.teacher_logp.resize(size_t(n) * size_t(hdr.teacher_k + 1u));
    }

    if (!take(out.tokens.data(), out.tokens.size() * sizeof(int32_t)) ||
        !take(out.taps.data(), out.taps.size() * sizeof(uint16_t)) ||
        (has_pre && !take(out.pre_norm.data(), out.pre_norm.size() * sizeof(uint16_t))) ||
        !take(out.global_kv.data(), out.global_kv.size() * sizeof(uint16_t)) ||
        !take(out.windows.data(), out.windows.size() * sizeof(uint16_t)) ||
        !take(out.picks.data(), out.picks.size() * sizeof(int32_t)) ||
        (hdr.teacher_k && (!take(out.teacher_ids.data(), out.teacher_ids.size() * sizeof(int32_t)) ||
                           !take(out.teacher_logp.data(), out.teacher_logp.size() * sizeof(float)))) ||
        (has_sampled && (!take(&out.sample_temp, sizeof(float)) ||
                         !take(&out.sample_top_p, sizeof(float)) ||
                         !take(&out.sample_top_k, sizeof(int32_t))))) {
        return set_err(err, "truncated DF2TRC2 payload");
    }
    if (off != size) return set_err(err, "trailing bytes in DF2TRC2 payload");
    return validate_trace(out, allow_synthetic, err);
}

bool write_trace_atomic(const std::string &path, const TraceBuffer &buf, bool allow_synthetic,
                        std::string *err) {
    if (path.empty()) return set_err(err, "empty DF2TRC2 output path");
    struct stat st{};
    if (::lstat(path.c_str(), &st) == 0 && S_ISLNK(st.st_mode))
        return set_err(err, "refusing to overwrite symlinked DF2TRC2 path");

    std::vector<uint8_t> bytes;
    if (!serialize_trace(buf, bytes, allow_synthetic, err)) return false;

    static std::atomic<uint64_t> tmp_seq{0};
    const std::string tmp =
        path + ".tmp." + std::to_string(static_cast<long long>(::getpid())) + "." +
        std::to_string(tmp_seq.fetch_add(1, std::memory_order_relaxed));
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    if (fd < 0) return set_err(err, "failed to create DF2TRC2 temp file");

    bool ok = ::fchmod(fd, 0600) == 0 && write_all(fd, bytes.data(), bytes.size()) &&
              ::fsync(fd) == 0;
    int close_rc = ::close(fd);
    if (!ok || close_rc != 0) {
        ::unlink(tmp.c_str());
        return set_err(err, "failed writing DF2TRC2 temp file");
    }
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        ::unlink(tmp.c_str());
        return set_err(err, "atomic rename failed for DF2TRC2 trace");
    }
    return true;
}

bool read_trace_verified(const std::string &path, TraceBuffer &out, bool allow_synthetic,
                         std::string *err) {
    if (path.empty()) return set_err(err, "empty DF2TRC2 input path");
    int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
    if (fd < 0) return set_err(err, "failed to open DF2TRC2 trace (or symlink refused)");
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= int64_t(sizeof(Header)) ||
        uint64_t(st.st_size) > kMaxTraceBytes) {
        ::close(fd);
        return set_err(err, "invalid DF2TRC2 file type or size");
    }
    std::vector<uint8_t> data(size_t(st.st_size));
    size_t off = 0;
    while (off < data.size()) {
        ssize_t r = ::read(fd, data.data() + off, data.size() - off);
        if (r < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            return set_err(err, "read error on DF2TRC2 trace");
        }
        if (r == 0) {
            ::close(fd);
            return set_err(err, "unexpected EOF on DF2TRC2 trace");
        }
        off += size_t(r);
    }
    ::close(fd);
    return parse_trace_bytes(data.data(), data.size(), out, allow_synthetic, err);
}

hm_engine_status_t commit_device_span(Engine &e, const SeqState &s, uint32_t row0,
                                      uint32_t valid_rows, const uint32_t *tokens, uint32_t p0,
                                      bool prefill) {
    if (!e.df2_capture_active()) return HM_ENGINE_OK;
    if (!e.df2_step.complete()) return HM_ENGINE_E_PROTOCOL;
    if (!valid_rows || row0 + valid_rows > e.df2_capture_rows || !e.df2_tap_staged ||
        !e.df2_kv_staged || !e.df2_win_staged || !e.df2_picks_staged) {
        return HM_ENGINE_E_CAPACITY;
    }
    if (e.cfg.rank != 0) return HM_ENGINE_OK;

    // Opt-in offline trace collection path only (never runs when df2_capture_rows == 0).
    // Queue all accepted-span D2H copies asynchronously and synchronize once before host commit.
    auto stream = static_cast<hipStream_t>(e.stream);
    const size_t tap_row_el = size_t(valid_rows) * size_t(kHidden);
    const size_t kv_row_el = size_t(valid_rows) * size_t(kKVDim);
    const size_t pick_row_el = size_t(valid_rows) * size_t(kIndexTopK);

    std::array<std::vector<uint16_t>, kTaps> host_taps;
    std::vector<uint16_t> host_kv(kv_row_el);
    std::array<std::vector<uint16_t>, kStages> host_win;
    std::array<std::vector<int32_t>, kStages> host_picks;

    for (uint32_t t = 0; t < kTaps; ++t) {
        host_taps[t].resize(tap_row_el);
        const uint16_t *src =
            e.df2_tap_staged + (size_t(t) * e.df2_capture_rows + row0) * size_t(kHidden);
        if (hipMemcpyAsync(host_taps[t].data(), src, tap_row_el * sizeof(uint16_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess)
            return HM_ENGINE_E_HIP;
    }
    if (hipMemcpyAsync(host_kv.data(), e.df2_kv_staged + size_t(row0) * size_t(kKVDim),
                       kv_row_el * sizeof(uint16_t), hipMemcpyDeviceToHost, stream) != hipSuccess)
        return HM_ENGINE_E_HIP;

    for (uint32_t st = 0; st < kStages; ++st) {
        host_win[st].resize(kv_row_el);
        const uint16_t *wsrc =
            e.df2_win_staged + (size_t(st) * e.df2_capture_rows + row0) * size_t(kKVDim);
        if (hipMemcpyAsync(host_win[st].data(), wsrc, kv_row_el * sizeof(uint16_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess)
            return HM_ENGINE_E_HIP;

        host_picks[st].resize(pick_row_el);
        const int32_t *psrc =
            e.df2_picks_staged + (size_t(st) * e.df2_capture_rows + row0) * size_t(kIndexTopK);
        if (hipMemcpyAsync(host_picks[st].data(), psrc, pick_row_el * sizeof(int32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess)
            return HM_ENGINE_E_HIP;
    }
    if (hipStreamSynchronize(stream) != hipSuccess) return HM_ENGINE_E_HIP;

    if (!e.df2_session) e.df2_session = std::make_unique<CaptureSession>();
    auto &cap = e.df2_session->get_or_create(s.seq_id);
    std::array<const uint16_t *, kTaps> tap_ptrs{};
    std::array<const uint16_t *, kStages> win_ptrs{};
    std::array<const int32_t *, kStages> pick_ptrs{};
    for (uint32_t t = 0; t < kTaps; ++t) tap_ptrs[t] = host_taps[t].data();
    for (uint32_t st = 0; st < kStages; ++st) {
        win_ptrs[st] = host_win[st].data();
        pick_ptrs[st] = host_picks[st].data();
    }
    std::string err;
    if (!cap.commit_host_span(e.df2_step, p0, valid_rows, prefill, tokens, tap_ptrs,
                              host_kv.data(), win_ptrs, pick_ptrs, &err)) {
        std::fprintf(stderr, "halomesh_runtime: df2 capture commit rejected: %s\n", err.c_str());
        return HM_ENGINE_E_PROTOCOL;
    }
    return HM_ENGINE_OK;
}

} // namespace hmrt::df2
