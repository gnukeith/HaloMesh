#pragma once

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace hmrt {
namespace vision_v1b {

constexpr uint32_t kVisionChunkRows = 2048u;
constexpr uint32_t kLaunchRowsMax = 16u;
constexpr uint32_t kMaxTokens = 10240u;
constexpr uint32_t kMaxLlmRows = 1024u;
constexpr uint32_t kPatchPad = 608u;
constexpr uint32_t kHidden = 1024u;
constexpr uint32_t kQkvCols = 3072u;
constexpr uint32_t kMlpInter = 2816u;
constexpr uint32_t kAlignIn = 9216u;
constexpr uint32_t kAlignHidden = 5120u;
constexpr uint32_t kBlocks = 32u;

// Baseline hm_bf16_gemm (dense.hip:617) routes m <= 16 through 4-chain GEMV
// (launch_rows) and m > 16 through K16-ordered WMMA (prefill_tile). Because
// baseline vision_forward chunks N by 2048, any final chunk with 1..16 rows ran
// launch_rows instead of WMMA. Split those exact tail rows out so every row
// retains its exact original operation order.
struct RowSplit {
    uint32_t wmma_rows;
    uint32_t tail_rows;
};

constexpr RowSplit split_vision_rows(uint32_t n_tokens) {
    if (n_tokens <= kLaunchRowsMax) return {0u, n_tokens};
    uint32_t rem = n_tokens % kVisionChunkRows;
    if (rem >= 1u && rem <= kLaunchRowsMax) return {n_tokens - rem, rem};
    return {n_tokens, 0u};
}

constexpr bool aligner_uses_wmma(uint32_t llm_rows) {
    return llm_rows > kLaunchRowsMax;
}

// Exact total kernel dispatch count for a full 32-block Vision pass.
constexpr uint32_t baseline_dispatches(uint32_t n_tokens) {
    uint32_t c = (n_tokens + kVisionChunkRows - 1u) / kVisionChunkRows;
    return 322u * c + 166u;
}

constexpr uint32_t v1b_dispatches(uint32_t n_tokens, uint32_t llm_rows) {
    auto sp = split_vision_rows(n_tokens);
    uint32_t total = 0u;
    // Patch embed
    if (sp.wmma_rows) total += 1u;
    if (sp.tail_rows) total += 2u;
    // 32 ViT blocks
    uint32_t per_block = 1u; // attention
    if (sp.wmma_rows) per_block += 4u; // norm1+wqkv+rope, wo+res+norm2, w1+silu, w2+res
    if (sp.tail_rows) per_block += 14u; // norm1, wqkv, bias, rope, wo, bias, add, norm2, w1, cast, silu, w2, cast, add
    total += kBlocks * per_block;
    // Final norm + grid + aligner w1/w2
    total += 1u; // norm_grid
    total += aligner_uses_wmma(llm_rows) ? 2u : 4u;
    return total;
}

struct ScratchLayout {
    size_t patch_dev_off;
    size_t qkv_off;
    size_t x_off;
    size_t y_off;
    size_t attn_off;
    size_t grid_off;
    size_t mid_off;
    size_t align_mid_off;
    size_t tail_f32_off;
    size_t tail_b16_off;
    size_t total_bytes;
};

constexpr size_t align256(size_t bytes) {
    return (bytes + 255u) & ~size_t(255u);
}

constexpr ScratchLayout plan_scratch(uint32_t n_tokens, uint32_t llm_rows) {
    ScratchLayout s{};
    size_t off = 0;
    auto take = [&](size_t bytes) {
        size_t p = off;
        off += align256(bytes);
        return p;
    };
    s.patch_dev_off = take(size_t(n_tokens) * kPatchPad * 2u);
    s.qkv_off = take(size_t(n_tokens) * kQkvCols * 2u);
    s.x_off = take(size_t(n_tokens) * kHidden * 2u);
    s.y_off = take(size_t(n_tokens) * kHidden * 2u);
    s.attn_off = take(size_t(n_tokens) * kHidden * 2u);
    s.grid_off = take(size_t(llm_rows) * kAlignIn * 2u);
    s.mid_off = take(size_t(n_tokens) * kMlpInter * 2u);
    s.align_mid_off = take(size_t(llm_rows) * kAlignHidden * 2u);
    // Tail scratch covers <=16 rows for ViT (5632 cols) or Aligner (5120 cols).
    s.tail_f32_off = take(size_t(kLaunchRowsMax) * (2u * kMlpInter) * 4u);
    s.tail_b16_off = take(size_t(kLaunchRowsMax) * (2u * kMlpInter) * 2u);
    s.total_bytes = off;
    return s;
}

inline bool parse_flag_01(const char *name, uint32_t &out) {
    out = 0;
    const char *v = std::getenv(name);
    if (!v) return true;
    const char *end = v + std::strlen(v);
    uint32_t parsed = 0;
    auto r = std::from_chars(v, end, parsed);
    if (r.ec != std::errc{} || r.ptr != end || parsed > 1u) return false;
    out = parsed;
    return true;
}

} // namespace vision_v1b

namespace ops {
void vision_rope_range(uint16_t *x, uint32_t row_off, uint32_t count, uint32_t n_w);
void vision_v1b_patch_embed_bias(const uint16_t *patch_dev, const uint16_t *patch_w_padded,
                                 const uint16_t *patch_b, uint16_t *x, uint32_t rows);
void vision_v1b_norm_wqkv_rope(const uint16_t *x, const uint16_t *norm1, uint16_t *y,
                               const uint16_t *wqkv_w, const uint16_t *wqkv_b, uint16_t *qkv,
                               uint32_t rows, uint32_t n_w);
void vision_v1b_wo_res_norm(const uint16_t *attn, const uint16_t *wo_w, const uint16_t *wo_b,
                            uint16_t *x, const uint16_t *norm2, uint16_t *y, uint32_t rows);
void vision_v1b_mlp_w1_silu(const uint16_t *y, const uint16_t *mlp_w1, uint16_t *mid,
                            uint32_t rows);
void vision_v1b_mlp_w2_res(const uint16_t *mid, const uint16_t *mlp_w2, uint16_t *x, uint32_t rows);
void vision_v1b_norm_grid(const uint16_t *x, const uint16_t *norm_w, uint16_t *grid,
                          uint32_t n_h, uint32_t n_w);
void vision_v1b_aligner_w1_gelu(const uint16_t *grid, const uint16_t *w1, const uint16_t *b1,
                                uint16_t *out, uint32_t llm_rows);
void vision_v1b_aligner_w2_bias(const uint16_t *mid, const uint16_t *w2, const uint16_t *b2,
                                uint16_t *out, uint32_t llm_rows);
} // namespace ops
} // namespace hmrt
