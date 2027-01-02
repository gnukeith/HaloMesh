#ifndef HM_DF2_CAPTURE_HPP
#define HM_DF2_CAPTURE_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "halomesh_runtime.h"

namespace hmrt {
struct Engine;
struct SeqState;
} // namespace hmrt

namespace hmrt::df2 {

// Fixed HaloFlash-2 A1 feature capture contract (byte-exact with haloflash2/trace_df2trc2.py).
inline constexpr char kMagicV1[8] = {'D', 'F', '2', 'T', 'R', 'C', '1', '\0'};
inline constexpr char kMagicV2[8] = {'D', 'F', '2', 'T', 'R', 'C', '2', '\0'};
inline constexpr uint32_t kVersion = 2u;
inline constexpr uint32_t kTaps = 4u;
inline constexpr uint32_t kStages = 4u;
inline constexpr int kTapLayers[kTaps] = {8, 14, 20, 39};
inline constexpr int kStageLayers[kStages] = {24, 28, 32, 36};
inline constexpr uint32_t kTapFullMask = (1u << kTaps) - 1u;     // 0xFu
inline constexpr uint32_t kStageFullMask = (1u << kStages) - 1u; // 0xFu

inline constexpr uint32_t kFlagSynthetic = 1u << 0;
inline constexpr uint32_t kFlagHasPreNorm = 1u << 1;
inline constexpr uint32_t kFlagFullHidden = 1u << 2;
inline constexpr uint32_t kFlagHasSampledMeta = 1u << 3;
inline constexpr uint32_t kAllFlagsMask =
    kFlagSynthetic | kFlagHasPreNorm | kFlagFullHidden | kFlagHasSampledMeta;

inline constexpr uint32_t kMinTail = 6u;
inline constexpr uint32_t kMaxSeqLen = 32768u;
inline constexpr uint32_t kMaxTeacherK = 512u;
inline constexpr uint32_t kMinRealTeacherK = 32u;
inline constexpr size_t kMaxTraceBytes = size_t(1024) * 1024u * 1024u;

inline constexpr const char *kDefaultTargetIdHex =
    "b6a7c0e6f72a9aa6748ab428b44f7bb2944496508309ec10cd6df4c23d85a11b";
inline constexpr const char *kDefaultTokenizerIdHex =
    "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b";

// Exact 136-byte little-endian DF2TRC2 binary header.
struct Header {
    char magic[8];
    uint32_t version;
    uint32_t flags;
    uint32_t n;
    uint32_t p;
    uint32_t teacher_k;
    uint32_t n_taps;
    uint32_t n_stages;
    uint32_t reserved;
    uint8_t target_id[32];
    uint8_t tokenizer_id[32];
    uint8_t checksum[32];
};
static_assert(sizeof(Header) == 136, "DF2TRC2 header must be exactly 136 bytes");
static_assert(offsetof(Header, checksum) == 104, "DF2TRC2 checksum offset must be 104");

// Layers {8, 14, 20} are normalized into e.x_norm at the pre-attention entry of layers {9, 15, 21}
// (none of which are Engram layers), matching both fused (n >= 64) and unfused (n < 64) paths.
// Layer 39 is captured at final post-FFN norm (layer == 39, ffn == true).
constexpr int tap_slot_for_pre_layer(int layer) {
    if (layer == 9) return 0;   // post-layer-8 tap
    if (layer == 15) return 1;  // post-layer-14 tap
    if (layer == 21) return 2;  // post-layer-20 tap
    return -1;
}

constexpr int stage_slot_for_layer(int layer) {
    if (layer == 24) return 0;
    if (layer == 28) return 1;
    if (layer == 32) return 2;
    if (layer == 36) return 3;
    return -1;
}

// Exact padded arena byte cost of the 4 DF2TRC2 device staging buffers (0 when disabled).
size_t stage_bytes(uint32_t max_rows);

// Tracks that every real feature required by DF2TRC2 was actually staged during a step.
struct StepMasks {
    uint32_t taps = 0;
    uint32_t win = 0;
    uint32_t picks = 0;
    bool has_kv = false;
    uint32_t rows = 0;

    void reset(uint32_t step_rows) {
        taps = win = picks = 0;
        has_kv = false;
        rows = step_rows;
    }

    bool complete() const {
        return taps == kTapFullMask && win == kStageFullMask && picks == kStageFullMask && has_kv;
    }
};

// Complete in-memory DF2TRC2 trace matching haloflash2/trace_df2trc2.py layout.
struct TraceBuffer {
    uint32_t flags = 0;
    uint32_t prompt = 0;
    uint32_t teacher_k = 0;
    std::array<uint8_t, 32> target_id{};
    std::array<uint8_t, 32> tokenizer_id{};
    std::vector<int32_t> tokens;         // [n]
    std::vector<uint16_t> taps;          // [4, h, 5120]
    std::vector<uint16_t> pre_norm;      // optional [h, 5120] if kFlagHasPreNorm
    std::vector<uint16_t> global_kv;     // [n, 512]
    std::vector<uint16_t> windows;       // [4, w_len, 512]
    std::vector<int32_t> picks;          // [4, c, 512]
    std::vector<int32_t> teacher_ids;    // optional [n, teacher_k]
    std::vector<float> teacher_logp;     // optional [n, teacher_k + 1]
    float sample_temp = 0.0f;
    float sample_top_p = 0.0f;
    int32_t sample_top_k = 0;
};

// Commit-gated per-sequence feature accumulator; never accepts rejected speculative rows.
struct SeqCapture {
    uint32_t seq_id = 0;
    uint32_t prompt = 0;
    bool prompt_locked = false;
    std::vector<int32_t> tokens;
    std::array<std::vector<uint16_t>, kTaps> taps;
    std::vector<uint16_t> global_kv;
    std::array<std::vector<uint16_t>, kStages> windows;
    std::array<std::vector<int32_t>, kStages> picks;

    uint32_t committed_rows() const { return uint32_t(tokens.size()); }

    // Commits ONLY [0, valid_rows) of a staged step span starting at abs_pos == p0.
    // Rejects incomplete masks, non-contiguous positions, non-finite BF16, and non-causal picks.
    bool commit_host_span(const StepMasks &masks, uint32_t p0, uint32_t valid_rows, bool prefill,
                          const uint32_t *step_tokens,
                          const std::array<const uint16_t *, kTaps> &step_taps,
                          const uint16_t *step_kv,
                          const std::array<const uint16_t *, kStages> &step_win,
                          const std::array<const int32_t *, kStages> &step_picks,
                          std::string *err = nullptr);

    // Exports committed sequence features into a canonical DF2TRC2 TraceBuffer.
    bool export_trace(TraceBuffer &out, bool full_hidden, bool synthetic,
                      const std::array<uint8_t, 32> &target_id,
                      const std::array<uint8_t, 32> &tokenizer_id,
                      std::string *err = nullptr) const;
};

struct CaptureSession {
    std::unordered_map<uint32_t, SeqCapture> seqs;
    std::array<uint8_t, 32> target_id{};
    std::array<uint8_t, 32> tokenizer_id{};
    bool initialized = false;

    void ensure_ids();
    SeqCapture &get_or_create(uint32_t seq_id);
    void erase(uint32_t seq_id) { seqs.erase(seq_id); }
};

bool parse_hex32(const char *hex, std::array<uint8_t, 32> &out);
bool bf16_isfinite(uint16_t bits);
bool compute_header_payload_sha256(const Header &hdr, const uint8_t *payload, size_t payload_bytes,
                                   uint8_t out_sha[32]);

bool validate_trace(const TraceBuffer &buf, bool allow_synthetic, std::string *err = nullptr);
bool serialize_trace(const TraceBuffer &buf, std::vector<uint8_t> &bytes, bool allow_synthetic,
                     std::string *err = nullptr);
bool parse_trace_bytes(const uint8_t *data, size_t size, TraceBuffer &out, bool allow_synthetic,
                       std::string *err = nullptr);
bool write_trace_atomic(const std::string &path, const TraceBuffer &buf, bool allow_synthetic,
                        std::string *err = nullptr);
bool read_trace_verified(const std::string &path, TraceBuffer &out, bool allow_synthetic,
                         std::string *err = nullptr);

// Device-to-host commit-gated hook called ONLY when e.df2_capture_active() is true.
hm_engine_status_t commit_device_span(Engine &e, const SeqState &s, uint32_t row0,
                                      uint32_t valid_rows, const uint32_t *tokens, uint32_t p0,
                                      bool prefill);

} // namespace hmrt::df2

#endif
