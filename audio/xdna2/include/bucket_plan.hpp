#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hm::audio::xdna2 {

// Reconciled ground-truth Cohere Transcribe 2.0 Nano BF16 memory & AIE2p SRAM constants.
inline constexpr uint32_t kNumBuckets = 6;
inline constexpr uint32_t kMaxMelFrames = 3501; // 35 s * 100 fps + 1 trailing masked frame
inline constexpr uint32_t kMinMelFrames = 2;    // at least 1 valid frame + 1 masked frame
inline constexpr uint32_t kMelBins = 128;

inline constexpr uint64_t kMemTileTotalBytes = 8ull * 512ull * 1024ull; // 4.0 MiB across 8 cols
inline constexpr uint64_t kMemTileKvBudgetBytes = 3670016ull;           // 3.5 MiB usable for KV
inline constexpr uint64_t kCrossKvBytesPerEncFrame = 4ull * 2ull * 1024ull * 2ull; // 16 KiB
inline constexpr uint64_t kSelfKvBytesPerToken = 4ull * 2ull * 512ull * 2ull;      // 8 KiB

inline constexpr uint64_t kEncoderAllBf16Bytes = 715698176ull;
inline constexpr uint64_t kDecOnceBridgeBytes = 1572864ull;
inline constexpr uint64_t kDecOnceCrossKvBytes = 16777216ull;
inline constexpr uint64_t kDecOnceChunkBytes = kDecOnceBridgeBytes + kDecOnceCrossKvBytes; // 18,350,080 B
inline constexpr uint64_t kDecStepLinearAndLmBytes = 150994944ull;
inline constexpr uint64_t kDecStepNormBytes = 30720ull;
inline constexpr uint64_t kDecStepActiveBytes = kDecStepLinearAndLmBytes + kDecStepNormBytes; // 151,025,664 B
inline constexpr uint64_t kDecTotalBytes = kDecStepActiveBytes + kDecOnceChunkBytes; // 169,375,744 B
inline constexpr uint64_t kAuxCtcHeadBytes = 23016170ull;

// Pinned FastFlowLM v1.0.17 MIT toolchain contract.
inline constexpr const char *kPinnedFlmVersion = "1.0.17";
inline constexpr const char *kPinnedFlmCommit = "4ea2b6c71d697e6b8514b27a2c655684e220766f";
inline constexpr const char *kPinnedFlmLicense = "MIT";
inline constexpr const char *kPinnedAieBuildImage =
    "ghcr.io/rocm/fastflowlm/aie-build@sha256:"
    "1a97324957a81178be1882570e40228aba1934e07fad8cfc2b12220a6908fc4c";
inline constexpr const char *kPinnedXrtVersion = "2.25.0";
inline constexpr const char *kPinnedMlirAieCommit = "4143812c93bf205250a9b762fb09147410e87558";
inline constexpr const char *kPinnedPeanoVersion = "22.0.0.2026090201+a36c62b9";
inline constexpr const char *kPureBf16PrecisionId = "bf16_mac_elem_64";

enum class PrecisionMode : uint32_t {
    PureBf16MacElem64 = 0, // [Same-Contract 100% Lossless] default
};

struct BucketSpec {
    uint32_t index = 0;
    uint32_t duration_s = 0;
    uint32_t mel_frames_cap = 0;
    uint32_t enc_frames = 0;
    uint64_t mel_bf16_bytes = 0;
    uint64_t cross_kv_bytes = 0;
    bool cross_kv_fits_memtile = false;
};

struct BucketSelection {
    BucketSpec bucket{};
    uint32_t input_frames = 0;
    uint32_t valid_frames = 0;
    uint32_t valid_enc_frames = 0;
    uint64_t estimated_self_kv_bytes = 0;
    bool kv_fits_memtile_l2 = false;
};

struct PacingPolicy {
    double dram_cap_gbs_when_gpu_active = 2.436; // 1% linear displacement bound of 243.60 GB/s
    uint32_t max_cols_when_gpu_active = 2;       // DPM0 1-2 col (2-4 W) thermal protection
    uint32_t max_cols_when_gpu_idle = 8;
    bool gpu_active = true;                      // conservative default until signaled idle
};

// Token-bucket DRAM pacer with injectable monotonic clock (zero sleeps inside logic).
class DramPacer {
public:
    explicit DramPacer(PacingPolicy policy = {});

    void set_policy(const PacingPolicy &policy);
    const PacingPolicy &policy() const { return policy_; }

    // Account for `bytes` of NPU DRAM traffic at monotonic timestamp `now_ns`.
    // Returns required delay in nanoseconds before next burst to stay within cap
    // (0 when GPU is idle or within burst budget).
    uint64_t consume_bytes(uint64_t bytes, uint64_t now_ns);

    // Validates requested power_mode & active_cols against GPU-active thermal/PPT rules.
    bool validate_power_request(uint32_t power_mode, uint32_t active_cols, std::string &err) const;

    uint64_t total_bytes_accounted() const { return total_bytes_; }

private:
    PacingPolicy policy_{};
    double tokens_bytes_ = 0.0;
    uint64_t last_ns_ = 0;
    bool initialized_ = false;
    uint64_t total_bytes_ = 0;
};

struct AotArtifact {
    std::string rel_path;
    std::string sha256;
};

struct AotBucketArtifacts {
    uint32_t duration_s = 0;
    AotArtifact xclbin;
    AotArtifact switches;
};

struct AotManifest {
    std::string fastflowlm_version;
    std::string fastflowlm_commit;
    std::string fastflowlm_license;
    std::string aie_build_image;
    std::string xrt_version;
    std::string mlir_aie_commit;
    std::string peano_version;
    std::string precision;
    std::array<AotBucketArtifacts, kNumBuckets> buckets;
    AotArtifact dec_one_xclbin;
    AotArtifact dec_one_switches;
};

// Exact 3x stride-2 subsampling length matching Cohere encoder pre_encode:
// s1 = ceil(mel/2), s2 = ceil(s1/2), s3 = ceil(s2/2).
uint32_t subsample_enc_frames(uint32_t mel_frames);

const std::array<BucketSpec, kNumBuckets> &bucket_table();

// Selects the smallest bucket in {1, 2, 4, 8, 16, 35}s that fits `frames`.
// Fails closed if frames or valid_frames are out of contract.
bool select_bucket(uint32_t frames, uint32_t valid_frames, uint32_t expected_dec_tokens,
                   BucketSelection &out, std::string &err);

// Estimates exact Pure BF16 DRAM traffic for one chunk execution.
uint64_t estimate_chunk_bf16_bytes(const BucketSelection &sel, uint32_t verify_passes,
                                   bool use_ctc_head, uint32_t batch_m);

// Strict precision environment parser: accepts only pure native BF16 ("bf16" / "bf16_mac_elem_64").
// Rejects bfp16/int8/w4a8/unknown values fail-closed.
bool parse_precision_mode(const char *env_val, PrecisionMode &out, std::string &err);

// Loads and verifies an AOT xclbin/switches manifest and checks every SHA-256 digest on disk.
// Rejects path traversal, toolchain mismatches, non-BF16 precision, or missing/corrupted files.
bool load_and_verify_aot_manifest(const std::string &aot_dir, AotManifest &out, std::string &err);

} // namespace hm::audio::xdna2
