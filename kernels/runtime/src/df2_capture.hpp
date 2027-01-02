#ifndef HM_DF2_CAPTURE_HPP
#define HM_DF2_CAPTURE_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "halomesh_runtime.h"

namespace hmrt {
struct Engine;
struct SeqState;
struct StepPlan;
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
inline constexpr uint32_t kFlagFeatureOnly = 1u << 4;
inline constexpr uint32_t kFlagTeacherEnabled = 1u << 5;
inline constexpr uint32_t kAllFlagsMask = kFlagSynthetic | kFlagHasPreNorm | kFlagFullHidden |
                                          kFlagHasSampledMeta | kFlagFeatureOnly |
                                          kFlagTeacherEnabled;
inline constexpr uint32_t kAllowedSessionFlags =
    HM_DF2_SESSION_SYNTHETIC | HM_DF2_SESSION_FULL_HIDDEN | HM_DF2_SESSION_SAMPLED;

inline constexpr const char *kSuffixFeatureOnly = ".features.df2trc2";
inline constexpr const char *kSuffixTeacherEnabled = ".teacher.df2trc2";

inline constexpr uint32_t kMinTail = 6u;
inline constexpr uint32_t kMaxSeqLen = 32768u;
inline constexpr uint32_t kMaxTeacherK = 512u;
inline constexpr uint32_t kMinRealTeacherK = 32u;
inline constexpr uint32_t kMinProductionTeacherK = 64u; // A1 real capture / training minimum
inline constexpr size_t kMaxTraceBytes = size_t(1024) * 1024u * 1024u;
inline constexpr uint32_t kMaxBatchSequences = 1024u;
inline constexpr uint32_t kMaxBoundaryOrdinal = 0x3fffffffu;

inline constexpr const char *kDefaultTargetIdHex =
    "b6a7c0e6f72a9aa6748ab428b44f7bb2944496508309ec10cd6df4c23d85a11b";
inline constexpr const char *kDefaultTokenizerIdHex =
    "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b";

// Real capture prompt identity v1: SHA-256 over
//   ASCII "HALOMESH-DF2TRC2-PROMPT-V1\n" || tokenizer_id[32] ||
//   uint32_le(token_count) || token_count * int32_le(token_id).
inline constexpr char kPromptHashDomain[] = "HALOMESH-DF2TRC2-PROMPT-V1\n";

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

// Checks that out_path ends with the mode-specific suffix (.features.df2trc2 vs .teacher.df2trc2).
bool valid_trace_filename_for_mode(const std::string &path, uint32_t mode);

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
    std::vector<int32_t> tokens;      // [n]
    std::vector<uint16_t> taps;       // [4, h, 5120]
    std::vector<uint16_t> pre_norm;   // optional [h, 5120] if kFlagHasPreNorm
    std::vector<uint16_t> global_kv;  // [n, 512]
    std::vector<uint16_t> windows;    // [4, w_len, 512]
    std::vector<int32_t> picks;       // [4, c, 512]
    std::vector<int32_t> teacher_ids; // optional [n, teacher_k]
    std::vector<float> teacher_logp;  // optional [n, teacher_k + 1]
    float sample_temp = 0.0f;
    float sample_top_p = 0.0f;
    int32_t sample_top_k = 0;

    bool is_teacher_enabled() const { return teacher_k > 0; }
    bool is_feature_only() const { return teacher_k == 0; }
};

// Exact FP64 LogSumExp top-k teacher extractor from a single full-vocab FP32 logit vector.
// Breaks exact ties deterministically by lower token ID and computes a cancellation-free
// residual tail log-probability at index teacher_k. Fails closed on any non-finite logit.
bool extract_teacher_topk_row(const float *logits, uint32_t vocab, uint32_t teacher_k,
                              int32_t *ids_out, float *logp_out, std::string *err = nullptr);

bool prompt_sha256_v1(const uint32_t *tokens, size_t count,
                      const std::array<uint8_t, 32> &tokenizer_id, uint8_t out_sha256[32]);

// Validated real train-only tokenized capture input.
// The manifest is strict JSON with exactly these keys:
//   schema="halomesh-df2trc2-capture-v1", test_fixture, source_split="train",
//   owner_scope, target_id, tokenizer_sha256, approval_digest,
//   heldout_overlap_count=0, prompt={token_ids, prompt_sha256}.
// expected_manifest_sha256, expected_approval_digest, expected_owner_scope and
// the tokenizer file digest are supplied separately by the caller (never self-attested).
struct RealCaptureInput {
    bool test_fixture = false;
    std::string owner_scope;
    std::string approval_digest;
    std::string tokenizer_sha256;
    std::vector<uint32_t> prompt_tokens;
    std::array<uint8_t, 32> prompt_sha256{};
};

bool validate_real_capture_input(const std::string &manifest_path,
                                 const std::string &expected_manifest_sha256,
                                 const std::string &expected_approval_digest,
                                 const std::string &expected_owner_scope,
                                 const std::string &tokenizer_path,
                                 const std::string &expected_tokenizer_sha256,
                                 bool allow_test_fixture, RealCaptureInput &out,
                                 std::string *err = nullptr);

// Ordered real train-only batch list. Strict JSON with exactly:
//   schema="halomesh-df2trc2-real-batch-v1", test_fixture, sequences=[...]
// Each sequence item has exactly manifest_path, manifest_sha256, out_path.
// Every item manifest is validated independently with the externally supplied
// approval digest, owner scope, tokenizer file/digest and batch SHA-256.
struct RealBatchItem {
    uint32_t seq_ordinal = 0;
    uint32_t seq_id = 0;
    std::string manifest_path;
    std::string manifest_sha256;
    std::string out_path;
    RealCaptureInput input;
};

struct RealBatchInput {
    bool test_fixture = false;
    std::string owner_scope;
    std::string approval_digest;
    std::string tokenizer_sha256;
    std::vector<RealBatchItem> items;
};

bool validate_real_batch_input(const std::string &batch_path,
                               const std::string &expected_batch_sha256,
                               const std::string &expected_approval_digest,
                               const std::string &expected_owner_scope,
                               const std::string &tokenizer_path,
                               const std::string &expected_tokenizer_sha256,
                               uint32_t base_seq_id, bool allow_test_fixture,
                               RealBatchInput &out, std::string *err = nullptr);

// One isolated sequence boundary agreement state per rank. Keys are strictly
// ordered: pre(ordinal=1), post(1), pre(2), post(2), ...; pre/post must bind
// the same nonzero seq_id and no sequence may overlap another.
struct SequenceBoundaryState {
    uint32_t next_key = 2u;
    uint32_t active_seq_id = 0u;

    bool accept(uint32_t seq_ordinal, uint32_t seq_phase, uint32_t seq_id,
                std::string *err = nullptr);
};

// Commit-gated per-sequence feature + optional teacher top-k accumulator.
// Never accepts rejected speculative rows or missing features.
struct SeqCapture {
    uint32_t seq_id = 0;
    uint32_t mode = HM_DF2_MODE_FEATURE_ONLY;
    uint32_t teacher_k = 0;
    uint32_t session_flags = 0;
    float sample_temp = 0.0f;
    float sample_top_p = 0.0f;
    int32_t sample_top_k = 0;
    uint32_t prompt = 0;
    bool prompt_locked = false;

    std::vector<int32_t> tokens;
    std::array<std::vector<uint16_t>, kTaps> taps;
    std::vector<uint16_t> global_kv;
    std::array<std::vector<uint16_t>, kStages> windows;
    std::array<std::vector<int32_t>, kStages> picks;
    std::vector<int32_t> teacher_ids;
    std::vector<float> teacher_logp;

    uint32_t committed_rows() const { return uint32_t(tokens.size()); }

    void configure(uint32_t id, uint32_t cap_mode, uint32_t tk, uint32_t sflags, float temp,
                   float top_p, int32_t top_k);
    void clear();

    // Commits ONLY [0, valid_rows) of a staged step span starting at abs_pos == p0.
    // When mode == HM_DF2_MODE_TEACHER, step_teacher_ids and step_teacher_logp are mandatory;
    // when mode == HM_DF2_MODE_FEATURE_ONLY, both must be nullptr.
    bool commit_host_span(const StepMasks &masks, uint32_t p0, uint32_t valid_rows, bool prefill,
                          const uint32_t *step_tokens,
                          const std::array<const uint16_t *, kTaps> &step_taps,
                          const uint16_t *step_kv,
                          const std::array<const uint16_t *, kStages> &step_win,
                          const std::array<const int32_t *, kStages> &step_picks,
                          const int32_t *step_teacher_ids = nullptr,
                          const float *step_teacher_logp = nullptr,
                          std::string *err = nullptr);

    // Exports committed sequence features (and optional teacher top-k) into a DF2TRC2 TraceBuffer.
    bool export_trace(TraceBuffer &out, const std::array<uint8_t, 32> &target_id,
                      const std::array<uint8_t, 32> &tokenizer_id,
                      std::string *err = nullptr) const;
};

// Strictly isolated single-sequence offline capture session controller.
// Rejects all non-session serving traffic fail-closed whenever capture is armed.
struct CaptureSession {
    bool active = false;
    uint32_t bound_seq_id = 0;
    SeqCapture seq{};
    std::array<uint8_t, 32> target_id{};
    std::array<uint8_t, 32> tokenizer_id{};
    bool ids_initialized = false;

    void ensure_ids();
    bool begin(const hm_df2_session_cfg_t &cfg, uint32_t engine_teacher_k,
               std::string *err = nullptr);
    bool validate_step_isolation(const StepPlan &plan, uint32_t rank,
                                 std::string *err = nullptr) const;
    bool flush(const hm_df2_flush_req_t &req, hm_df2_flush_out_t *out,
               std::string *err = nullptr);
    bool abort(uint32_t seq_id, std::string *err = nullptr);
    void reset_all();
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
                        std::string *err = nullptr, bool refuse_existing = false,
                        uint8_t out_file_sha256[32] = nullptr,
                        uint64_t *out_bytes_written = nullptr);
bool read_trace_verified(const std::string &path, TraceBuffer &out, bool allow_synthetic,
                         std::string *err = nullptr);

// Pure-CPU end-to-end offline simulation from authorized synthetic token IDs, producing a real
// DF2TRC2 file (feature-only or teacher-enabled) and verifying zero future conditioning leakage.
struct SimConfig {
    uint64_t seed = 20260410ULL;
    uint32_t seq_id = 1u;
    uint32_t mode = HM_DF2_MODE_TEACHER;
    uint32_t teacher_k = 64u;
    uint32_t prompt_len = 8u;
    uint32_t gen_len = 12u;
    uint32_t session_flags = HM_DF2_SESSION_SYNTHETIC;
    float sample_temp = 0.0f;
    float sample_top_p = 0.0f;
    int32_t sample_top_k = 0;
    std::vector<uint32_t> prompt_tokens; // optional explicit authorized synthetic prompt IDs
    std::string out_path;
};

struct SimResult {
    hm_df2_flush_out_t flush_out{};
    bool zero_future_leakage_verified = false;
    bool speculative_rejection_excluded = false;
    std::vector<int32_t> tokens;
};

bool simulate_offline_capture(const SimConfig &cfg, SimResult &res, std::string *err = nullptr);

#if HM_ENABLE_DF2_CAPTURE
// Runtime isolation & commit-gated device hooks (compiled out completely when disabled).
hm_engine_status_t validate_runtime_step_isolation(const Engine &e, const StepPlan &plan);
hm_engine_status_t commit_device_span(Engine &e, const SeqState &s, uint32_t row0,
                                      uint32_t valid_rows, const uint32_t *tokens, uint32_t p0,
                                      bool prefill);
#endif

} // namespace hmrt::df2

#endif
