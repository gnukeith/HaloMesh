#ifndef HM_NEMO_GGUF_HPP
#define HM_NEMO_GGUF_HPP

// Compile-time model profile. HM_NEMO_NANO=0 (default) is the native
// OBLITERATUS NemoChonk Flash 422B A24B GGUF (revision c6d17ad5, six target
// split parts, no MTP block); HM_NEMO_NANO=1 is the two-part Nano MXFP4
// release pinned by the constants below. CMake passes 0 or 1 explicitly.
// Pure host code so it compiles and is unit-tested without HIP.
#ifndef HM_NEMO_NANO
#define HM_NEMO_NANO 0
#endif

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace nemo {

#if HM_NEMO_NANO
// Two-part Q8_0/F16/F32/MXFP4 release. Every value here is pinned to those two
// files; parse_gguf rejects any shard that does not match it exactly.
constexpr int kD = 3072;
constexpr int kV = 262144;
constexpr int kLayers = 40;
constexpr int kHeads = 16;
constexpr int kHeadDim = 256;
constexpr int kAttnDim = kHeads * kHeadDim; // 4096, native attention width
constexpr int kIdxHeads = 4;
constexpr int kIdxDim = 128;
constexpr int kIdxProjDim = kIdxHeads * kIdxDim; // 512
constexpr int kIdxTopK = 2048;
constexpr int kHc = 3;
constexpr int kDenseF = 12288;
constexpr int kMoeF = 4096;
constexpr int kLatent = 768;
constexpr int kExperts = 512;
constexpr int kTopK = 10;
constexpr int kGdpH = 24;
constexpr int kGdpD = 128;
constexpr int kGdpV = 64;
constexpr int kGdpR = 3;
constexpr int kGdpConv = 4;
constexpr int kConvCh = kGdpH * kGdpD + kGdpR * (kGdpH * kGdpD + kGdpH * kGdpV);
constexpr int kAttnLayers = 8;
constexpr int kRecLayers = 32;
constexpr int kMoeLayers = 28;
constexpr int kDenseLayers = 4;
constexpr float kRmsEps = 1e-5f;
constexpr float kIdxEps = 1e-6f;
constexpr float kRoutedScale = 3.16f;
constexpr float kAttnScale = 1.0f / 16.0f; // 1/sqrtf(kHeadDim), exact binary
// 1/sqrtf(float(kIdxDim*kIdxHeads)) = 1/sqrtf(512): not a power of two, so this
// is the correctly rounded F32 of that single division (bits 0x3d3504f3).
constexpr float kIdxProjScale = 0x1.6a09e6p-5f;
constexpr float kExpertWeightSumMin = 6.103515625e-5f; // build_moe_ffn F16 min clamp
// The shards carry no nemochonk.ssm.decay_min, so llama.cpp keeps its 0
// default and build_gdp skips the clamp (src-models-nemochonk.cpp:16,404).
constexpr float kDecayMin = 0.0f;
constexpr float kReluClamp = 16.0f;
constexpr const char *kPattern =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
constexpr int kParts = 2;
constexpr int kTensors = 1048;
#else
constexpr int kD = 5632;
constexpr int kV = 262144;
constexpr int kLayers = 52;
constexpr int kHeads = 32;
constexpr int kHeadDim = 256;
constexpr int kAttnDim = kHeads * kHeadDim; // 8192, native attention width
constexpr int kIdxHeads = 8;
constexpr int kIdxDim = 128;
constexpr int kIdxProjDim = kIdxHeads * kIdxDim; // 1024
constexpr int kIdxTopK = 2048;
constexpr int kHc = 3;
constexpr int kDenseF = 22528;
constexpr int kMoeF = 7168;
constexpr int kLatent = 1536;
constexpr int kExperts = 512;
constexpr int kTopK = 10;
constexpr int kGdpH = 40;
constexpr int kGdpD = 128;
constexpr int kGdpV = 64;
constexpr int kGdpR = 3;
constexpr int kGdpConv = 4;
constexpr int kConvCh = kGdpH * kGdpD + kGdpR * (kGdpH * kGdpD + kGdpH * kGdpV);
constexpr int kAttnLayers = 12;
constexpr int kRecLayers = 40;
constexpr int kMoeLayers = 36;
constexpr int kDenseLayers = 4;
constexpr float kRmsEps = 1e-5f;
constexpr float kIdxEps = 1e-6f;
constexpr float kRoutedScale = 3.16f;
constexpr float kAttnScale = 1.0f / 16.0f; // 1/sqrtf(kHeadDim), exact binary
constexpr float kIdxProjScale = 1.0f / 32.0f; // 1/sqrtf(kIdxProjDim), exact binary
constexpr float kExpertWeightSumMin = 6.103515625e-5f; // build_moe_ffn F16 min clamp
constexpr float kDecayMin = -20.0f;
constexpr float kReluClamp = 16.0f;
constexpr const char *kPattern =
    "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";
constexpr int kParts = 6;
constexpr int kTensors = 1348;
#endif

// GGUF wire dtypes used by this family (both profiles).
constexpr uint32_t kGgufF32 = 0;
constexpr uint32_t kGgufF16 = 1;
constexpr uint32_t kGgufQ8_0 = 8; // 32 values per block: F16 scale + 32 int8
constexpr uint32_t kGgufBF16 = 30;
constexpr uint32_t kGgufMXFP4 = 39;

// Router selection space: llama.cpp adds the expert bias to the logits when
// nemochonk.router_bias_space is "logit" and to the sigmoid probability when
// it is "score" (src-llama-graph.cpp:2591-2595). Routed weights always use the
// unbiased probability.
constexpr bool kRouterBiasOnLogits = !HM_NEMO_NANO;
constexpr const char *kRouterBiasSpace = HM_NEMO_NANO ? "score" : "logit";

// Stored bytes of one row of `cols` values for a row-sliced dtype. Q8_0 rows
// are whole 32-value blocks, so any column slice must stay block aligned.
// Returns 0 for dtypes that are never row sliced here (3-D MXFP4 expert
// tables) or for a Q8_0 width that is not a multiple of 32; callers treat 0 as
// "no valid slice" and fail closed.
inline uint64_t row_bytes(uint32_t dtype, uint32_t cols) {
    switch (dtype) {
    case kGgufF32: return uint64_t(cols) * 4u;
    case kGgufF16:
    case kGgufBF16: return uint64_t(cols) * 2u;
    case kGgufQ8_0: return cols % 32u ? 0u : uint64_t(cols / 32u) * 34u;
    default: return 0;
    }
}

struct LayerShape {
    bool recurrent = false;
    bool attention = false;
    bool moe = false;
    bool dense = false;
    int attn_index = -1; // index among attention layers
    int rec_index = -1;  // index among recurrent layers
};
const std::array<LayerShape, kLayers> &layer_shapes();

struct TensorMeta {
    std::string name;
    uint32_t dtype = 0; // raw gguf type
    uint32_t nd = 0;
    uint64_t dims[4] = {0, 0, 0, 0}; // GGML ne order: ne0 innermost (K)
    uint64_t rel_off = 0;            // from shard data offset
    uint64_t bytes = 0;
    uint32_t shard = 0;
    uint64_t abs_off = 0; // file byte offset (data_off + rel_off)
};

struct TokenizerMeta {
    std::vector<std::string> tokens;
    std::vector<int32_t> types;
    std::vector<std::string> merges;
    std::string pre = "tekken-num3";
    std::string model = "gpt2";
    uint32_t bos = 1, eos = 2, unk = 0, pad = 11;
    bool add_bos = true, add_eos = false;
    std::string chat_template;
};

struct SplitFileStamp {
    uint64_t dev = 0, ino = 0, bytes = 0;
    int64_t mtime_s = 0, mtime_ns = 0, ctime_s = 0, ctime_ns = 0;
};

struct SplitIdentity {
    std::array<uint8_t, 32> sha256{};
    uint64_t bytes = 0;
};

struct SplitIdentities {
    std::array<SplitIdentity, kParts> part{};
    std::array<uint8_t, 32> manifest_sha256{};
};

struct ModelMeta {
    std::array<std::string, kParts> paths;
    std::array<uint64_t, kParts> file_size{};
    std::array<uint64_t, kParts> data_off{};
    std::array<uint32_t, kParts> tensor_count{};
    std::array<SplitFileStamp, kParts> split_stamp{};
    std::array<SplitIdentity, kParts> split_identity{};
    std::array<uint8_t, 32> manifest_sha256{};
    uint32_t align = 32;
    std::unordered_map<std::string, TensorMeta> tensors;
    TokenizerMeta tok;
    float rms_eps = kRmsEps, idx_eps = kIdxEps, routed_scale = kRoutedScale;
    float decay_min = kDecayMin;
    uint32_t pattern_layers = kLayers;
    std::string error;
    bool ok() const { return error.empty(); }
};

// Explicit requested bytes for loaded metadata containers and strings. Counts
// vector capacity, unordered_map bucket arrays/nodes, and libstdc++ heap string
// buffers (capacity > 15); excludes allocator headers and page rounding.
size_t nemo_tokenizer_meta_bytes(const TokenizerMeta &tok);
size_t nemo_model_meta_bytes(const ModelMeta &meta);

enum class Split : uint8_t { Full, Row32, Col32 };

struct BindSpec {
    std::string name; // owned so returned entries survive later table builds
    uint32_t expected_dtype;
    uint32_t logical_rows; // N
    uint32_t logical_cols; // K
    Split split;
};

// Full expected bind table (2-D/1-D tensors; MXFP4 experts bound separately).
std::vector<BindSpec> expected_2d_binds();

// Exact schema tensor names (all kTensors, without the internal wrap prefix).
std::vector<std::string> schema_tensor_names();

// 3-D MXFP4 routed-expert tables are loaded per owned expert, not 2-D sliced.
inline bool is_expert_table_name(const std::string &name) {
    return name.ends_with("_exps.weight");
}

// Resolve a host view inside an existing mapped arena pair at shared offset off.
// dev_ptr must be the device-side pointer at that offset; returns nullptr on
// null/out-of-bounds/mismatched views.
inline const void *host_view(const uint8_t *host, const uint8_t *dev, size_t arena_bytes,
                             uint64_t off, size_t view_bytes, const void *dev_ptr) {
    if (!host || !dev || !dev_ptr || !view_bytes || off > uint64_t(arena_bytes)) return nullptr;
    const size_t o = size_t(off);
    if (view_bytes > arena_bytes - o) return nullptr;
    const uintptr_t db = reinterpret_cast<uintptr_t>(dev);
    const uintptr_t dp = reinterpret_cast<uintptr_t>(dev_ptr);
    if (dp < db || uint64_t(dp - db) != off) return nullptr;
    return host + o;
}

// Canonical ordered split manifest: exactly kParts lines of
// "<64 lowercase hex sha256> <decimal bytes>\n" (line i = shard i), no names,
// comments, CR, blank lines, leading zeros or duplicate identities. The digest
// of the exact manifest bytes is the cross-rank identity agreement token.
bool parse_split_manifest(const std::string &text, SplitIdentities &out, std::string &err);

// Open all shards once, reject path/inode/manifest aliases, read + verify the
// canonical manifest from its own fd, then SHA-256/size-check every shard from
// these same fds. On success fds are left open for tensor upload; caller closes.
bool verify_split_files(const std::array<std::string, kParts> &paths,
                        const std::string &manifest_path, SplitIdentities &ids,
                        std::array<int, kParts> &fds,
                        std::array<SplitFileStamp, kParts> &stamps, std::string &err);

// Re-stat the still-open verified fds and fail if size/identity/timestamps moved.
bool split_fds_unchanged(const std::array<int, kParts> &fds,
                         const std::array<SplitFileStamp, kParts> &stamps);

// Parse all kParts target GGUF shards after enforcing the external manifest on
// the same fds used for upload. require_sizes=false still verifies identities.
// keep_fds transfers ownership of the open, verified fds to the caller (all -1
// on failure); otherwise parse_gguf closes them.
bool parse_gguf(const std::array<std::string, kParts> &paths,
                const std::string &manifest_path, ModelMeta &out,
                bool require_sizes, bool load_tokenizer = true,
                std::array<int, kParts> *keep_fds = nullptr);

// Per-rank plan for one 2-D tensor slice.
struct RankSlice {
    uint64_t src_off = 0;    // absolute file offset of first byte copied
    uint64_t src_row_bytes = 0;
    uint32_t src_row_stride = 1; // 1 contiguous rows, else copy row by row
    uint32_t rows = 0, cols = 0;
    uint32_t row_off = 0, col_off = 0;
    uint32_t glob_rows = 0, glob_cols = 0;
    uint64_t bytes = 0;
    uint32_t shard = 0;
    bool replicated = false;
};
RankSlice plan_slice(const TensorMeta &t, uint32_t rank, Split split);

// Exact per-rank weight arena request computed from the fixed schema, split
// rules and expert ownership. Excludes allocator headers and the small
// transient bind/expert-plan containers.
struct NemoArenaAccounting {
    uint64_t binds_bytes = 0;
    uint64_t experts_bytes = 0;
    uint64_t arena_cursor = 0;
    uint64_t arena_bytes = 0;
    uint32_t bind_count = 0;
    uint32_t expert_tables = 0;
};
// Placement is fixed by the build. Single and fully sharded layouts also
// serve as independent references for the Nano arena tests.
enum class Placement { Sharded, Single, HeadOnly };
constexpr auto kServicePlacement = HM_NEMO_NANO ? Placement::HeadOnly : Placement::Sharded;
inline Split placed_split(Placement plan, const std::string &name, Split split) {
    if (plan == Placement::Sharded) return split;
    return plan == Placement::HeadOnly && name == "output.weight" ? Split::Row32 : Split::Full;
}
bool nemo_arena_accounting(uint32_t rank, NemoArenaAccounting &out,
                           Placement plan = Placement::Sharded);
#if HM_NEMO_NANO
// Preserve the cluster's three independent Q8 dot products, including the
// shorter last slice. Only rearrange whole, unmodified blocks in host RAM.
constexpr unsigned kSharedBlocks[3] = {43, 43, 42};
static_assert(32 * (kSharedBlocks[0] + kSharedBlocks[1] + kSharedBlocks[2]) == kMoeF);
void pack_shared_down_row(uint8_t *dst, const uint8_t *row, uint32_t y);
#endif

// Expert ownership: 171/171/170 contiguous experts; layers E have up/down.
constexpr uint32_t kExpertBegin[3] = {0, 171, 342};
constexpr uint32_t kExpertEnd[3] = {171, 342, 512};
inline uint32_t expert_owner(uint32_t e) { return e < 171 ? 0 : e < 342 ? 1 : 2; }

// Exact distributed MoE aggregation layout. Each route slot is owned by the
// rank holding its expert. A rank's local weighted expert products are packed
// row-major, slot-ascending; map[r*kTopK+k] is the float offset of slot k in
// the all-gathered rank-slice buffer for a row chunk.
struct OrderedRouteLayout {
    uint32_t counts[3];
    uint32_t local_start[3];
};
inline uint32_t ordered_route_chunk_rows(size_t max_bytes) {
    const size_t per_row = size_t(kTopK) * size_t(kLatent) * sizeof(float);
    return per_row ? uint32_t(max_bytes / per_row) : 0u;
}
void ordered_route_layout(const uint32_t *ids, uint32_t total_rows, uint32_t row_start,
                          uint32_t chunk_rows, uint32_t *map, OrderedRouteLayout *layout);

// GGUF block_mxfp4: [rows][blocks_per_row] of {e8m0, 16 nibble bytes}.
// Split into device-layout [rows][16*B] nibbles then [rows][B] scales.
void deinterleave_mxfp4_rows(const uint8_t *src, uint32_t rows, uint32_t blocks_per_row,
                             uint8_t *data, uint8_t *scales);

// Host reference router: bias selects, unadjusted sigmoid weights, normalized,
// * routed_scale. Ties prefer smaller id. Out ids descending by
// router_select_f32(logit, prob, bias).
bool route_topk_ref(const float *logits, const float *bias, uint32_t *ids, float *weights,
                    float routed_scale);

// Exact scalar math shared by host tests and HIP kernels.
constexpr float kGdnL2Eps = 1e-6f;

// Pinned llama.cpp HIP wave32 warp_reduce_sum exchange order
// (ggml-cuda/common-reduce.cuh:46-75): quad_perm:[1,0,3,2] (xor 1),
// quad_perm:[2,3,0,1] (xor 2), row_half_mirror (xor 7), row_ror:8
// (xor 8), then swizzle SWAP16 (xor 16).
constexpr uint32_t kWarpSum32DppLaneXor[5] = {1u, 2u, 7u, 8u, 16u};

#ifdef __HIPCC__
#define NEMO_HD __host__ __device__ __forceinline__
#else
#define NEMO_HD inline
#endif

// Round-to-nearest-even F32 -> BF16 -> F32, matching GGML_FP32_TO_BF16 and
// ggml_cuda_cast<bf16> at operation boundaries.
NEMO_HD float bf16_round_f32(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return __builtin_bit_cast(float, 0x7fc00000u);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    return __builtin_bit_cast(float, u);
}

NEMO_HD float bf16_expand(uint16_t b) {
    return __builtin_bit_cast(float, uint32_t(b) << 16);
}

// IEEE binary16 (F16) round-to-nearest-even and exact expand. Native K/V and
// index caches use F16 (llama_context_default_params type_k/type_v, graph
// casts F32 cache inputs to F16 for flash attention).
NEMO_HD uint16_t f16_bits_from_f32(float x) {
    const uint32_t u = __builtin_bit_cast(uint32_t, x);
    const uint16_t sign = uint16_t((u >> 16) & 0x8000u);
    const uint32_t exp = (u >> 23) & 0xffu;
    const uint32_t mant = u & 0x7fffffu;
    if (exp == 0xffu) {
        if (mant != 0u) return uint16_t(sign | 0x7e00u);
        return uint16_t(sign | 0x7c00u);
    }
    if (exp == 0u) return sign; // F32 subnormals round to signed zero in F16
    if (exp >= 143u) return uint16_t(sign | 0x7c00u);
    if (exp >= 113u) {
        uint32_t h_exp = exp - 112u; // 1..30
        uint32_t base = mant >> 13;
        const uint32_t rem = mant & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (base & 1u) != 0u)) {
            ++base;
            if (base == 0x400u) {
                base = 0u;
                ++h_exp;
            }
        }
        if (h_exp >= 31u) return uint16_t(sign | 0x7c00u);
        return uint16_t(sign | (h_exp << 10) | base);
    }
    const uint32_t sig = (1u << 23) | mant;
    const int shift = 126 - int(exp); // 14..125 for exp 112..1
    if (shift >= 32) return sign;
    uint64_t q = uint64_t(sig) >> shift;
    const uint64_t rem = uint64_t(sig) & ((uint64_t(1) << shift) - 1u);
    const uint64_t half = uint64_t(1) << (shift - 1);
    if (rem > half || (rem == half && (q & 1u) != 0u)) ++q;
    if (q >= 1024u) return uint16_t(sign | 0x0400u);
    return uint16_t(sign | uint16_t(q));
}

NEMO_HD float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t(h) & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    if (exp == 0u) {
        if (mant == 0u) return __builtin_bit_cast(float, sign);
        int e = -14;
        do {
            mant <<= 1;
            --e;
        } while ((mant & 0x400u) == 0u);
        mant &= 0x3ffu;
        return __builtin_bit_cast(float, sign | (uint32_t(e + 127) << 23) | (mant << 13));
    }
    if (exp == 31u) {
        return __builtin_bit_cast(float, sign | 0x7f800000u | (mant << 13));
    }
    return __builtin_bit_cast(float, sign | ((exp + 112u) << 23) | (mant << 13));
}

NEMO_HD float f16_round_f32(float x) {
    return f16_to_f32(f16_bits_from_f32(x));
}

// LLM_FFN_RELU_SQR / build_relu_clamp: scale(tanh(scale(x, 1/limit)), limit),
// relu, then square (src-llama-graph.cpp:2281-2285,2407-2414,2842-2849).
NEMO_HD float squared_relu_clamp(float x) {
    const float v = kReluClamp * tanhf(x * (1.0f / kReluClamp));
    const float r = v > 0.0f ? v : 0.0f;
    return r * r;
}

// Expert selection value. build_moe_ffn adds the bias to the logits in logit
// space and to the sigmoid probability in score space
// (src-llama-graph.cpp:2591-2595); the routed weight never uses the bias.
NEMO_HD float router_select_f32(float logit, float prob, float bias) {
#if HM_NEMO_NANO
    (void)logit;
    return prob + bias;
#else
    (void)prob;
    return logit + bias;
#endif
}

// build_moe_ffn NORMALIZED_SIGMOID + routed_scale: clamp the selected-weight
// sum to 6.103515625e-5, divide each selected probability by that sum, then
// multiply by expert_weights_scale. Division and scale are separate graph
// ops; do not fold to prob*(scale/sum).
NEMO_HD float route_norm_weight_f32(float prob, float sum, float routed_scale) {
    const float denom = sum < kExpertWeightSumMin ? kExpertWeightSumMin : sum;
    const float normalized = prob / denom;
    return normalized * routed_scale;
}

// Lightning indexer graph: weights are scaled by 1/sqrtf(dim*heads) first,
// then score += max(qk, 0) * w (ggml-src-ggml-cpu-ops.cpp:12975-13060).
NEMO_HD float indexer_contrib_f32(float qk, float scaled_weight) {
    const float r = qk > 0.0f ? qk : 0.0f;
    return r * scaled_weight;
}

// ggml_compute_softplus_f32: (x > 20) ? x : log1pf(expf(x))
// (ggml-impl.h:133-135; CUDA gated_delta_net prologue:207).
NEMO_HD float softplus_f32(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

NEMO_HD float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

NEMO_HD float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

// GDP decay gate: clamp(softplus(alpha*x + dt_b) * ssm_a, decay_min, 0),
// where the graph clamps only for decay_min < 0 (src-models-nemochonk.cpp:402-405).
NEMO_HD float gdn_decay_gate(float alpha_plus_dt, float ssm_a, float decay_min) {
    float g = softplus_f32(alpha_plus_dt) * ssm_a;
    if (decay_min < 0.0f) {
        g = fminf(fmaxf(g, decay_min), 0.0f);
    }
    return g;
}

NEMO_HD float gdn_inv_sqrt_d() {
    return 1.0f / sqrtf(float(kGdpD));
}

// build_gdn_l2_norm: rms_norm(x, eps/n) followed by scale(1/sqrt(n)).
// Both op outputs round to T=BF16 in the CPU BF16 and CUDA prologue paths
// (src-models-models.h:14-17; ggml-src-ggml-cpu-ops.cpp:4321-4362; CUDA prologue:191-202).
NEMO_HD float gdn_l2_apply(float x, float rms_scale, float qk_scale) {
    const float y = bf16_round_f32(x * rms_scale);
    return bf16_round_f32(y * qk_scale);
}

// T=F32 path: ggml_rms_norm F32 then ggml_scale F32 (two float multiplies).
NEMO_HD float gdn_l2_apply_f32(float x, float rms_scale, float qk_scale) {
    const float y = x * rms_scale;
    return y * qk_scale;
}

// Recurrent output: ggml_rms_norm(F32) fused with mul(ssm_norm F32)
// (ggml-src-ggml-cuda-norm.cu:930-1021): r = (x*scale)*norm, stored F32.
NEMO_HD float gdp_out_f32(float x, float inv_rms, float norm) {
    const float y = x * inv_rms;
    return y * norm;
}

// LayerNorm + F32 weight + F32 bias, F32 operation boundaries
// (ggml-src-ggml-cpu-ops.cpp:4200-4250 norm, build_norm src-llama-graph.cpp:2123-2146).
NEMO_HD float layernorm_affine_f32(float x, float mean, float inv, float w, float b) {
    const float centered = (x - mean) * inv;
    const float scaled = centered * w;
    return scaled + b;
}

// CUDA norm_f32 statistics (ggml-src-ggml-cuda-norm.cu:39-52):
// mean = sum/n; var = sumsq/n - mean*mean; inv = rsqrtf(var + eps).
NEMO_HD float layernorm_mean_f32(float sum, int n) {
    return sum / float(n);
}

NEMO_HD float layernorm_var_f32(float sumsq, float mean, int n) {
    return sumsq / float(n) - mean * mean;
}

// CUDA rms_norm_f32 (ggml-src-ggml-cuda-norm.cu:208-210): mean = sumsq/n,
// scale = rsqrtf(mean + eps).
NEMO_HD float rms_mean_square_f32(float sumsq, int n) {
    return sumsq / float(n);
}

// Hyper-connection read: build_lora_mm(hc_*_read F32, streams) dot over 3 streams.
NEMO_HD float hc_read_dot(float r0, float r1, float r2, float s0, float s1, float s2) {
    float sum = r0 * s0;
    sum += r1 * s1;
    sum += r2 * s2;
    return sum;
}

// Hyper-connection write: ggml_add(lora_mm(mix,streams), lora_mm(write,u))
// (src-models-nemochonk.cpp:246-250): dot over 3 streams, w*u, then one add.
NEMO_HD float hc_stream_update(float m0, float m1, float m2, float wr,
                               float s0, float s1, float s2, float u) {
    float sum = hc_read_dot(m0, m1, m2, s0, s1, s2);
    sum += wr * u;
    return sum;
}

// ssm_conv tap order oldest->newest, sequential FP32 sum
// (ggml-src-ggml-cpu-ops.cpp:10146-10156; ggml-src-ggml-cuda-ssm-conv.cu:43-59).
NEMO_HD float conv_dot4(float h0, float h1, float h2, float x,
                        float w0, float w1, float w2, float w3) {
    float sumf = 0.0f;
    sumf += w0 * h0;
    sumf += w1 * h1;
    sumf += w2 * h2;
    sumf += w3 * x;
    return sumf;
}

// Gated delta-net state row update, state layout M[col][i] = S[i][col]
// (ggml-src-ggml-cuda-gated_delta_net.cu:231-258).
NEMO_HD float gdn_row_dot(const float *row, const float *vec, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += row[i] * vec[i];
    return sum;
}

NEMO_HD void gdn_row_update_decay(float *row, const float *k, float v, float decay,
                                  float beta, int n) {
    const float kv = gdn_row_dot(row, k, n);
    const float delta = (v - decay * kv) * beta;
    for (int i = 0; i < n; ++i) row[i] = decay * row[i] + k[i] * delta;
}

// For updates 2..3 the padded decay gate is 0 -> expf(0)=1; the CUDA source's
// multiply-by-one steps are exact identities.
NEMO_HD void gdn_row_update_plain(float *row, const float *k, float v, float beta, int n) {
    const float kv = gdn_row_dot(row, k, n);
    const float delta = (v - kv) * beta;
    for (int i = 0; i < n; ++i) row[i] = row[i] + k[i] * delta;
}

// Flash-attention online softmax scalar update
// (ggml-src-ggml-cpu-ops.cpp:9129-9155). Blocks:
// CPU source rescales VKQ when s > M and uses expf(s - M) otherwise.
NEMO_HD void flash_attn_step_f32(float score, float &m, float &denom,
                                 float &alpha, float &pv) {
    if (score > m) {
        alpha = expf(m - score);
        pv = 1.0f;
        m = score;
    } else {
        alpha = 1.0f;
        pv = expf(score - m);
    }
    denom = denom * alpha + pv;
}

// MoE expert output path separates ggml_mul(experts, weights) from ggml_add
// aggregation; keep the multiply and add as separate FP32 roundings.
NEMO_HD float expert_weighted_add_f32(float acc, float weight, float value) {
    return acc + weight * value;
}

// Ordered top-k aggregation uses separate ggml_mul and ggml_add roundings:
// each slot product is rounded once, then folded left-to-right in slot order.
NEMO_HD float expert_weighted_mul_f32(float weight, float value) {
    return weight * value;
}
NEMO_HD float expert_add_f32(float acc, float value) {
    return acc + value;
}

#if HM_NEMO_NANO
// One row in top-k order. Start at slot zero to preserve the sign of zero.
// As in the unfused path, runtime_ops is built with FP contraction disabled.
NEMO_HD float weighted_column(const float *column, const float *weights) {
    float sum = expert_weighted_mul_f32(weights[0], column[0]);
    for (int i = 1; i < kTopK; ++i)
        sum = expert_add_f32(sum, expert_weighted_mul_f32(weights[i], column[i * kLatent]));
    return sum;
}
#endif

#undef NEMO_HD

// Page layout shared by C++ forward and tests. K/V and index K are native F16
// cache entries (2 bytes per element), matching the cache copy casts.
constexpr uint32_t kPageTokens = 128;
constexpr uint32_t kAttnKvBytes = kAttnLayers * kPageTokens * kHeadDim * 2u * 2u; // F16 K+V
constexpr uint32_t kIdxKvBytes = kAttnLayers * kPageTokens * kIdxDim * 2u; // F16 index K
constexpr uint32_t kPageBytes = kAttnKvBytes + kIdxKvBytes;

// Fixed allocation sizes of the native GGUF path.
constexpr uint64_t kNemoArenaAlign = 2ull << 20;
constexpr uint64_t kNemoLoadScratchBytes =
    uint64_t(kMoeF) * uint64_t(kLatent / 32) * 17u;
static_assert(kNemoLoadScratchBytes ==
              uint64_t(kLatent) * uint64_t(kMoeF / 32) * 17u);
constexpr uint64_t kNemoConvBytes =
    uint64_t(kRecLayers) * 3u * uint64_t(kConvCh) * sizeof(float);
constexpr uint64_t kNemoStateBytes =
    uint64_t(kRecLayers) * uint64_t(kGdpH) * uint64_t(kGdpD) *
    uint64_t(kGdpD) * sizeof(float);

// Only rows past the last live position belong to a prior page owner.
template<class Zero>
void scrub_page_tail(uint8_t *page, uint32_t live, Zero zero) {
    if (live >= kPageTokens) return;
    constexpr uint32_t row = kHeadDim * sizeof(uint16_t);
    constexpr uint32_t index_row = kIdxDim * sizeof(uint16_t);
    for (unsigned i = 0; i < 2 * kAttnLayers; ++i)
        zero(page + (i * kPageTokens + live) * row, (kPageTokens - live) * row);
    for (unsigned i = 0; i < kAttnLayers; ++i)
        zero(page + kAttnKvBytes + (i * kPageTokens + live) * index_row,
             (kPageTokens - live) * index_row);
}

} // namespace nemo
#endif
